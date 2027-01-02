"""Per-test harness for the household conformance suite.

Owns one test's isolated world: temporary ``state_dir``, the three deterministic HTTP fakes (local LLM, hosted LLM,
Home Assistant), the ``household.json`` config, random per-test device tokens (hashed into config, never printed or
logged), and the lifecycle of the core server process under test.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import secrets
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import IO, Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "client_protocol"))
from household_fakes import FAKE_HA_TOKEN, FakeHA, FakeLLM
from ws_client import Conn, open_ws, page_origin

OFFICE_LIGHT_ENTITY = "light.office_lamp"
HOUSEHOLD_CAPS: dict[str, list[str]] = {
    "audio_in": [],
    "audio_out": [],
    "notify": ["timer", "announcement"],
}
DEVICE_SPECS: tuple[dict[str, Any], ...] = (
    {"device_id": "hh-alice", "user": "Alice", "ceiling": "adult", "default_mode": "normal"},
    {"device_id": "hh-kid", "user": "Sam", "ceiling": "child", "default_mode": "normal"},
    {"device_id": "hh-kitchen", "user": None, "ceiling": "household", "default_mode": "normal"},
)


# Environment a core under test may inherit. Everything else (HA_*, *_TOKEN, *_KEY, OPENAI_*, UV_ENV_FILE ...) is
# dropped, so a developer's real credentials and endpoints can never reach the core and make a vacuous pass or a leak.
_ENV_KEEP = ("PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "TERM", "TMPDIR", "VIRTUAL_ENV", "UV_CACHE_DIR",
             "UV_PYTHON", "UV_PYTHON_INSTALL_DIR", "UV_PYTHON_PREFERENCE")
_ENV_KEEP_PREFIXES = ("LC_",)


def core_env(environ: dict[str, str] | os._Environ[str] | None = None) -> dict[str, str]:
    """The scrubbed environment the core under test is started with (an allowlist of the caller's environment)."""
    src = os.environ if environ is None else environ
    return {k: v for k, v in src.items() if k in _ENV_KEEP or k.startswith(_ENV_KEEP_PREFIXES)}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def reserve_port() -> tuple[int, IO[bytes]]:
    """A free port that no other harness, in this process or another, is given until the returned lock file is closed.

    A port is only free until somebody binds it, and the core binds it a second or so later. Two test workers given the same
    one would both find it listening, and one of them would then talk to the other's core (which refuses its tokens)."""
    while True:
        port = free_port()
        lock = (Path(tempfile.gettempdir()) / f"onmysayso-test-port-{port}.lock").open("ab")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
        else:
            return port, lock


def wait_listening(port: int, proc: subprocess.Popen[bytes], seconds: float = 20.0) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"the server exited with {proc.returncode}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError("the server did not start listening")


class Household:
    """One test's isolated household world: fakes, config, state_dir, core process, and WebSocket helpers."""

    def __init__(
        self,
        server_cmd: str,
        root_dir: Path,
        *,
        prefer_hosted: bool = False,
        turn_deadline_s: float = 3.0,
        time_scale: float = 1.0,
    ) -> None:
        self.server_cmd = server_cmd
        self.root_dir = root_dir
        self.state_dir = root_dir / "state"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = root_dir / "household.json"
        self.prefer_hosted = prefer_hosted
        self.turn_deadline_s = turn_deadline_s
        self.time_scale = time_scale
        self.time_slack = 1.0  # multiplier on the wall-clock cancel bound; the fixture sets it from --hh-time-slack

        self.local_llm = FakeLLM("STUB-BRAIN")
        self.hosted_llm = FakeLLM("HOSTED-STUB")
        self.ha = FakeHA()
        # Random per-test device tokens; never printed, logged, or put into assertion messages.
        self._tokens: dict[str, str] = {
            spec["device_id"]: secrets.token_urlsafe(24) for spec in DEVICE_SPECS
        }
        self._fakes_started = False
        self.config: dict[str, Any] = {}
        self.port: int = 0
        self.url: str = ""
        self.origin: str = ""
        self._proc: subprocess.Popen[bytes] | None = None
        self._logfile: IO[bytes] | None = None
        self._port_lock: IO[bytes] | None = None
        self._conns: list[Conn] = []
        self._turn_seq: dict[int, int] = {}

    def _ensure_fakes_and_config(self) -> None:
        if self._fakes_started:
            return
        self.local_llm.start()
        self.hosted_llm.start()
        self.ha.start()
        self._fakes_started = True
        self.config = {
            "version": 1,
            "state_dir": str(self.state_dir),
            "turn_deadline_s": self.turn_deadline_s,
            "time_scale": self.time_scale,
            "devices": [
                {
                    "device_id": spec["device_id"],
                    "token_sha256": hashlib.sha256(self._tokens[spec["device_id"]].encode("utf-8")).hexdigest(),
                    "user": spec["user"],
                    "ceiling": spec["ceiling"],
                    "default_mode": spec["default_mode"],
                }
                for spec in DEVICE_SPECS
            ],
            "llm": {"url": f"{self.local_llm.url}/v1", "model": "stub-local"},
            "hosted": {"url": f"{self.hosted_llm.url}/v1", "model": "stub-hosted", "prefer": self.prefer_hosted},
            "ha": {"url": self.ha.url, "token": FAKE_HA_TOKEN, "dry_run": False},
        }
        self.config_path.write_text(json.dumps(self.config, indent=2) + "\n", encoding="utf-8")

    def _release_port(self) -> None:
        if self._port_lock is not None:
            self._port_lock.close()
            self._port_lock = None

    def _close_logfile(self) -> None:
        if self._logfile is not None:
            self._logfile.close()
            self._logfile = None

    def _close_conns(self) -> None:
        conns, self._conns = self._conns, []
        self._turn_seq.clear()
        for conn in conns:
            conn.close()

    def start(self) -> Household:
        """Start the fakes (if needed) and launch the core process on a fresh loopback port."""
        if self._proc is not None and self._proc.poll() is None:
            raise RuntimeError("core process is already running")
        self._ensure_fakes_and_config()
        self._release_port()  # of a core that ended by itself
        port, self._port_lock = reserve_port()
        argv = [
            arg.replace("{port}", str(port)).replace("{config}", str(self.config_path))
            for arg in shlex.split(self.server_cmd)
        ]
        log_path = self.root_dir / f"core-{port}.log"
        logfile = log_path.open("ab")
        # Own session: the core and anything a wrapper (sh -c, uv run, a script) starts form one process group that
        # stop() and kill9() signal as a whole, so no core process tree is left behind.
        proc = subprocess.Popen(argv, stdout=logfile, stderr=subprocess.STDOUT, env=core_env(), start_new_session=True)
        self._proc = proc
        self._logfile = logfile
        started = False
        try:
            wait_listening(port, proc, seconds=20.0)
            self.port = port
            self.url = f"ws://127.0.0.1:{port}/ws"
            self.origin = page_origin(self.url)
            started = True
        finally:
            if not started:
                self._signal_group(proc, signal.SIGKILL)
                proc.wait(timeout=10.0)
                self._proc = None
                self._close_logfile()
                self._release_port()
        return self

    @staticmethod
    def _signal_group(proc: subprocess.Popen[bytes], sig: int) -> None:
        """Signal the core's whole process group (the group id is the PID Popen returned)."""
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass  # the group is already gone (macOS reports EPERM for a group of only exiting processes)

    def stop(self) -> None:
        """Stop the core cleanly (SIGTERM to its process group, 10 s timeout, then SIGKILL) and sweep leftovers."""
        proc, self._proc = self._proc, None
        if proc is not None:
            if proc.poll() is None:
                self._signal_group(proc, signal.SIGTERM)
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    self._signal_group(proc, signal.SIGKILL)
                    proc.wait(timeout=10.0)
            self._signal_group(proc, signal.SIGKILL)  # grandchildren a wrapper left behind
        self._close_logfile()
        self._release_port()

    def kill9(self) -> None:
        """Kill the core and its process group immediately with SIGKILL and reap it."""
        proc, self._proc = self._proc, None
        if proc is not None:
            self._signal_group(proc, signal.SIGKILL)
            proc.wait(timeout=10.0)
        self._close_logfile()
        self._release_port()

    def restart(self) -> Household:
        """Restart the core on the same state_dir and household.json with a new free port."""
        self._close_conns()
        if self._proc is not None and self._proc.poll() is None:
            self.stop()
        return self.start()

    def teardown(self) -> None:
        """Close all connections, stop the core process, and stop all fake servers."""
        self._close_conns()
        self.stop()
        if self._fakes_started:
            self.local_llm.stop()
            self.hosted_llm.stop()
            self.ha.stop()
            self._fakes_started = False

    def __enter__(self) -> Household:
        return self

    def __exit__(self, *exc: object) -> None:
        self.teardown()

    # ------------------------------------------------------------------------------ WebSocket helpers

    def open_conn(self, *, origin: str | None = None, timeout: float = 5.0) -> Conn:
        if not self.url:
            raise RuntimeError("core process has not been started")
        conn = open_ws(self.url, origin=self.origin if origin is None else origin, timeout=timeout)
        self._conns.append(conn)
        return conn

    def hello(
        self,
        device: str,
        token: str | None = None,
        *,
        timeout: float = 5.0,
        caps: dict[str, Any] | None = None,
    ) -> tuple[Conn, dict[str, Any] | bytes | int]:
        """Open a WebSocket, send ``hello`` for ``device`` (using its real token by default), and return ``(conn, reply)``."""
        conn = self.open_conn(timeout=timeout)
        tok = self._tokens.get(device, "unknown-device-token") if token is None else token
        conn.send({
            "type": "hello",
            "protocol": 1,
            "device_id": device,
            "token": tok,
            "client_kind": "web",
            "capabilities": HOUSEHOLD_CAPS if caps is None else caps,
        })
        return conn, conn.recv(timeout=timeout)

    def connect(self, device: str, *, token: str | None = None, timeout: float = 5.0) -> Conn:
        """Open a WebSocket, complete ``hello`` for ``device``, assert ``hello.ok``, and return the ``Conn``."""
        conn, reply = self.hello(device, token=token, timeout=timeout)
        assert isinstance(reply, dict) and reply.get("type") == "hello.ok", (
            f"expected hello.ok for {device}, got {reply!r}"
        )
        return conn

    def next_turn_id(self, conn: Conn) -> str:
        n = self._turn_seq.get(id(conn), 0) + 1
        self._turn_seq[id(conn)] = n
        return f"t-{n:04d}"

    def start_text(self, conn: Conn, text: str, *, privacy_hint: str | None = None) -> str:
        turn_id = self.next_turn_id(conn)
        msg: dict[str, Any] = {
            "type": "turn.start",
            "turn_id": turn_id,
            "input": "text",
            "text": text,
        }
        if privacy_hint is not None:
            msg["privacy_hint"] = privacy_hint
        conn.send(msg)
        return turn_id

    def exchange(
        self,
        conn: Conn,
        text: str,
        privacy_hint: str | None = None,
        timeout: float = 10.0,
    ) -> list[Any]:
        """Send a text ``turn.start`` with a fresh ``turn_id`` and return all messages up to and including ``reply.done``."""
        self.start_text(conn, text, privacy_hint=privacy_hint)
        return conn.until("reply.done", timeout=timeout)

    def files_containing(self, needle: bytes) -> list[Path]:
        """Scan every file under ``root_dir`` (``state_dir``, the core's own log, anything else it wrote) for ``needle``."""
        return self._scan(self.root_dir, needle)

    def state_files_containing(self, needle: bytes) -> list[Path]:
        """Scan every file under ``state_dir`` (including SQLite -wal/-journal) for ``needle`` (case-insensitive)."""
        return self._scan(self.state_dir, needle)

    @staticmethod
    def _scan(top: Path, needle: bytes) -> list[Path]:
        target = needle.lower()
        hits: list[Path] = []
        for dirpath, _dirnames, filenames in os.walk(top):
            for fname in filenames:
                path = Path(dirpath) / fname
                try:
                    data = path.read_bytes()
                except FileNotFoundError:
                    continue
                if target in data.lower():
                    hits.append(path)
        return hits
