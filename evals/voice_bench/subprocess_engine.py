"""Subprocess voice engine speaking newline-separated JSON with base64 PCM over stdin/stdout."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shlex
import signal
from collections.abc import Callable, Sequence
from typing import Any

from evals.voice_bench.engine import (
    FRAME_MS,
    Abilities,
    Ask,
    Audio,
    Clock,
    CoreCall,
    EngineEvent,
    Flush,
    Heard,
    Said,
    TimesLabel,
    TurnOver,
    Yielded,
    check_frame,
)
from onmysayso_voice.transport.types import SAMPLE_RATE

MAX_MESSAGE_BYTES = 8 * 1024 * 1024
DEFAULT_READY_TIMEOUT_S = 180.0
DEFAULT_RESET_TIMEOUT_S = 30.0
DEFAULT_IO_TIMEOUT_S = 5.0


def _parse_call(raw: Any) -> CoreCall | None:
    if not isinstance(raw, dict):
        return None
    what = raw.get("what")
    which = raw.get("which")
    if not isinstance(what, str) or not isinstance(which, list) or not all(isinstance(x, str) for x in which):
        return None
    val = raw.get("value")
    if val is not None and not isinstance(val, (int, str)) or isinstance(val, bool):
        return None
    return CoreCall(what=what, which=tuple(which), value=val)


def _decode_event(msg: dict[str, Any], at_ms: float) -> EngineEvent | None:
    kind = msg.get("type")
    if kind == "ready":
        return None
    if kind == "audio":
        raw_b64 = msg.get("pcm")
        if not isinstance(raw_b64, str):
            raise ValueError("subprocess audio event missing base64 'pcm'")
        pcm = base64.b64decode(raw_b64, validate=True)
        sr = int(msg.get("sample_rate", SAMPLE_RATE))
        return Audio(at_ms, pcm, sr)
    if kind == "flush":
        return Flush(at_ms)
    if kind == "said":
        return Said(at_ms, str(msg.get("text", "")))
    if kind == "heard":
        return Heard(at_ms, str(msg.get("text", "")))
    if kind == "ask":
        cid = str(msg.get("call_id", ""))
        req = str(msg.get("request", ""))
        return Ask(at_ms, cid, req, _parse_call(msg.get("call")))
    if kind == "yielded":
        return Yielded(at_ms, str(msg.get("reason", "")))
    if kind == "turn_over":
        return TurnOver(at_ms)
    raise ValueError("subprocess emitted unknown event type")


def _kill_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


class SubprocessEngine:
    """Runs one external engine process across all cases of a suite on real wall time."""

    def __init__(
        self,
        cmd: str | Sequence[str],
        *,
        name: str = "subprocess",
        abilities: Abilities | None = None,
        ready_timeout_s: float = DEFAULT_READY_TIMEOUT_S,
        reset_timeout_s: float = DEFAULT_RESET_TIMEOUT_S,
        io_timeout_s: float = DEFAULT_IO_TIMEOUT_S,
    ) -> None:
        self._argv = shlex.split(cmd) if isinstance(cmd, str) else list(cmd)
        if not self._argv:
            raise ValueError("subprocess command must not be empty")
        self._name = name
        self._abilities = abilities or Abilities(transcript_in=False, transcript_out=False, asks_core=False, full_duplex=True)
        self._ready_timeout_s = ready_timeout_s
        self._reset_timeout_s = reset_timeout_s
        self._io_timeout_s = io_timeout_s
        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._clock: Clock | None = None
        self._on_event: Callable[[EngineEvent], None] | None = None
        self._ready = asyncio.Event()
        self._hello_seen = False
        self._hello_error: str | None = None
        self._sample_rate = SAMPLE_RATE
        self._write_lock = asyncio.Lock()
        self._reader_error: BaseException | None = None
        self._eof = False

    @property
    def name(self) -> str:
        return self._name

    @property
    def abilities(self) -> Abilities:
        return self._abilities

    @property
    def times(self) -> TimesLabel:
        return "measured"

    @property
    def realtime(self) -> bool:
        return True

    async def _send(self, obj: dict[str, Any], *, timeout_s: float | None = None) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise RuntimeError("subprocess engine is not running")
        payload = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
        if len(payload) > MAX_MESSAGE_BYTES:
            raise ValueError(f"subprocess message exceeds {MAX_MESSAGE_BYTES} bytes")
        limit = self._io_timeout_s if timeout_s is None else timeout_s

        async def _write() -> None:
            async with self._write_lock:
                assert proc.stdin is not None
                proc.stdin.write(payload)
                await proc.stdin.drain()

        await asyncio.wait_for(_write(), timeout=limit)

    def _handle_hello(self, msg: dict[str, Any]) -> None:
        name = msg.get("name")
        ab = msg.get("abilities")
        sr = msg.get("sample_rate")
        if not isinstance(name, str) or not name.strip():
            self._hello_error = "subprocess 'hello' missing non-empty 'name'"
            return
        if not isinstance(ab, dict):
            self._hello_error = "subprocess 'hello' missing 'abilities' object"
            return
        if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
            self._hello_error = "subprocess 'hello' missing positive integer 'sample_rate'"
            return
        self._name = name.strip()
        self._sample_rate = sr
        self._abilities = Abilities(
            transcript_in=bool(ab.get("transcript_in", False)),
            transcript_out=bool(ab.get("transcript_out", False)),
            asks_core=bool(ab.get("asks_core", False)),
            full_duplex=bool(ab.get("full_duplex", False)),
        )
        self._hello_seen = True

    async def _read_loop(self) -> None:
        proc = self._proc
        assert proc is not None and proc.stdout is not None
        try:
            while True:
                line = await proc.stdout.readline()
                if not line:
                    self._eof = True
                    self._ready.set()
                    break
                at_ms = self._clock.now_ms() if self._clock is not None else 0.0
                stripped = line.strip()
                if not stripped:
                    continue
                msg = json.loads(stripped.decode("utf-8"))
                if not isinstance(msg, dict):
                    raise ValueError("subprocess emitted non-object JSON line")
                kind = msg.get("type")
                if kind == "hello":
                    self._handle_hello(msg)
                    if self._hello_error is not None:
                        self._ready.set()
                    continue
                if kind == "ready":
                    self._ready.set()
                    continue
                ev = _decode_event(msg, at_ms)
                if ev is not None and self._on_event is not None:
                    self._on_event(ev)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - surface cleanly on next feed/wait without leaking content
            self._reader_error = RuntimeError(type(exc).__name__)
            self._ready.set()

    async def _wait_ready(self, timeout_s: float) -> None:
        await asyncio.wait_for(self._ready.wait(), timeout=timeout_s)
        if self._hello_error is not None:
            raise RuntimeError(self._hello_error)
        if self._reader_error is not None:
            raise self._reader_error
        if not self._hello_seen:
            raise RuntimeError("subprocess engine did not send 'hello' (expected name, abilities, and sample_rate)")
        if self._eof:
            raise RuntimeError("subprocess engine exited before sending 'ready'")

    async def start(self, clock: Clock, on_event: Callable[[EngineEvent], None]) -> None:
        self._clock, self._on_event = clock, on_event
        self._ready.clear()
        alive = self._proc is not None and self._proc.returncode is None and self._reader_error is None and not self._eof
        if alive:
            # Reuse the running process for the next case via reset.
            await self._send({"type": "reset"}, timeout_s=self._io_timeout_s)
            await self._wait_ready(self._reset_timeout_s)
            return
        if self._proc is not None:
            await self.close()
        self._hello_seen = False
        self._hello_error = None
        self._reader_error = None
        self._eof = False
        self._proc = await asyncio.create_subprocess_exec(
            *self._argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            limit=MAX_MESSAGE_BYTES,
            start_new_session=True,
        )
        self._reader_task = asyncio.create_task(self._read_loop())
        try:
            await self._send({"type": "start", "sample_rate": SAMPLE_RATE, "frame_ms": FRAME_MS}, timeout_s=self._io_timeout_s)
            await self._wait_ready(self._ready_timeout_s)
        except BaseException:
            await self.close()  # whoever could not start it has nothing to close: the program would go on running
            raise

    async def feed(self, pcm: bytes) -> None:
        check_frame(pcm)
        if self._reader_error is not None:
            raise self._reader_error
        if self._eof:
            raise RuntimeError("subprocess engine exited")
        await self._send({"type": "audio", "pcm": base64.b64encode(pcm).decode("ascii")})

    async def answer(self, call_id: str, text: str, ok: bool) -> None:
        await self._send({"type": "answer", "call_id": call_id, "text": text, "ok": ok})

    async def stop(self) -> None:
        await self.close()

    async def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            pgid = proc.pid
            try:
                if proc.stdin is not None and not proc.stdin.is_closing():
                    try:
                        proc.stdin.write(b'{"type":"stop"}\n')
                        await asyncio.wait_for(proc.stdin.drain(), timeout=min(1.0, self._io_timeout_s))
                    except (OSError, TimeoutError):
                        pass
                    proc.stdin.close()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=1.5)
                except TimeoutError:
                    pass
                # Always tear down the entire process group so grandchildren never survive.
                if pgid is not None:
                    _kill_group(pgid, signal.SIGTERM)
                    if proc.returncode is None:
                        try:
                            await asyncio.wait_for(proc.wait(), timeout=1.0)
                        except TimeoutError:
                            pass
                    elif _group_alive(pgid):
                        await asyncio.sleep(0.1)
                    if proc.returncode is None or _group_alive(pgid):
                        _kill_group(pgid, signal.SIGKILL)
                        if proc.returncode is None:
                            try:
                                await asyncio.wait_for(proc.wait(), timeout=2.0)
                            except TimeoutError:
                                pass
            except ProcessLookupError:
                pass
        if self._reader_task is not None:
            self._reader_task.cancel()
            try:
                await asyncio.wait_for(asyncio.gather(self._reader_task, return_exceptions=True), timeout=1.0)
            except TimeoutError:
                pass
            self._reader_task = None
