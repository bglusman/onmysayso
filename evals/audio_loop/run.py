"""Jitter and load benchmark of the Python real-time audio loop (``VoiceCore``), synthetic input only.

A fake transport delivers 10 ms microphone frames (the size ``LiveKitTransport`` uses) at real-time cadence into a real
``VoiceCore`` with the production policy (``BargeIn``, EnergyVad, 600 ms silence hang, wake gate, word budget). A script
talks, waits for the reply, talks OVER the reply, and repeats, so the loop segments, transcribes, asks the brain, speaks,
and is cut by barge-in over and over. Measured, per run:

* frame lateness: when the core received a frame minus when the cadence says it was due (event-loop and core backlog);
* frame gap: the interval between two frames as the core saw them (nominal 10 ms);
* frame processing: how long the core held a frame before asking for the next one;
* barge-in reaction: first speech frame over a playing reply to the transport's ``stop`` (the policy needs 600 ms of speech);
* playout underruns: the reply audio ran dry between two chunks (choppy playback), and false cuts (a cut nobody asked for);
* loop lag: an independent 5 ms heartbeat task, and the longest garbage-collection pause.

Levels: ``idle`` (sleep-only stubs: no concurrent work), ``load`` (real CoreBrain and Wyoming clients against out-of-process
fakes, plus a second concurrent STT, LLM stream, TTS and JSON churn and a turn-check thread, all in the SAME process),
``stress`` (several of each plus a pure-Python thread that holds the GIL: an upper bound, not a household), ``real`` (``load``
with the real Wyoming STT and TTS of a site). Nothing here is a live call: it shows what the Python loop does, not what
LiveKit's native audio thread does.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import gc
import json
import logging
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np

from onmysayso_voice.speakerid.policy import Tier
from onmysayso_voice.transport import Speaker, Transport, VoiceCore, access_for
from onmysayso_voice.transport.policy import BargeIn
from onmysayso_voice.transport.types import SAMPLE_RATE, SpeakerStream
from livekit_agent.config import CoreConfig
from onmysayso_client.core_brain import CoreBrain
from livekit_agent.lk_transport import FRAME_MS  # the frame size the LiveKit transport delivers
from livekit_agent.wyoming_stt import WyomingSTT
from livekit_agent.wyoming_tts import WyomingTTS

FRAME_BYTES = SAMPLE_RATE * FRAME_MS // 1000 * 2
LEVELS = ("idle", "load", "stress", "real")
POLICY_MS = 600  # production barge_in_ms (site.toml): speech needed over a reply before it is cut
WARMUP_S = 2.0
ALICE = Speaker("@alice:example.org", Tier.ADULT)
perf = time.perf_counter
REPLY = ("It is cloudy this afternoon with a light breeze from the west. The temperature is about eighteen degrees. "
         "You may want a jacket if you head out later.")


# --------------------------------------------------------------------------------------------------- statistics

def summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"n": 0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    a = np.asarray(values, dtype=float)
    return {"n": len(values), "p50": round(float(np.percentile(a, 50)), 3), "p95": round(float(np.percentile(a, 95)), 3),
            "p99": round(float(np.percentile(a, 99)), 3), "max": round(float(a.max()), 3)}


def spread(values: list[float]) -> dict[str, float]:
    """Mean, standard deviation, min and max of one number across runs."""
    return {"mean": round(statistics.fmean(values), 3), "sd": round(statistics.stdev(values), 3) if len(values) > 1 else 0.0,
            "min": round(min(values), 3), "max": round(max(values), 3)}


# --------------------------------------------------------------------------------------------------- the fake call

class PacedTransport(Transport):
    """One speaker. Frames are queued with their due time, and the core's read of each is timed. Playback is simulated: a
    queued chunk extends ``audio_end`` by its duration, so a chunk arriving after ``audio_end`` is an underrun."""

    def __init__(self) -> None:
        self._new: asyncio.Queue[SpeakerStream | None] = asyncio.Queue()
        self._mic: asyncio.Queue[tuple[bytes, float, float] | None] = asyncio.Queue()
        self.log: list[tuple[float, float, float, float]] = []  # due, queued, received by the core, processed by the core
        self.audio_end = 0.0
        self.play_started: float | None = None
        self.reply_open = False
        self.stops: list[float] = []
        self.underruns: list[float] = []  # seconds of silence inside a reply
        self.first_audio: list[float] = []
        self._stopped = asyncio.Event()

    async def join(self) -> None:
        stream = SpeakerStream(ALICE, self._frames())
        self._new.put_nowait(stream)

    async def leave(self) -> None:
        return None

    def streams(self) -> AsyncIterator[SpeakerStream]:
        async def gen() -> AsyncIterator[SpeakerStream]:
            while (s := await self._new.get()) is not None:
                yield s
        return gen()

    async def _frames(self) -> AsyncIterator[bytes]:
        while (item := await self._mic.get()) is not None:
            data, due, queued = item
            got = perf()
            yield data
            self.log.append((due, queued, got, perf()))  # resumed: the core finished with the frame and wants the next

    def push(self, frame: bytes, due: float) -> None:
        self._mic.put_nowait((frame, due, perf()))

    def end(self) -> None:
        """The speaker leaves and the call is over."""
        self._mic.put_nowait(None)
        self._new.put_nowait(None)

    def playing_at(self, t: float) -> bool:
        return self.audio_end > t

    async def play(self, pcm: bytes, sample_rate: int) -> None:
        now = perf()
        if self.audio_end <= now:
            if self.reply_open:
                self.underruns.append(now - self.audio_end)
            else:
                self.play_started, self.reply_open = now, True
                self.first_audio.append(now)
                self._stopped.clear()
            self.audio_end = now
        self.audio_end += len(pcm) / 2 / sample_rate

    async def drain(self) -> None:
        while (left := self.audio_end - perf()) > 0 and not self._stopped.is_set():
            try:
                await asyncio.wait_for(self._stopped.wait(), left)
            except TimeoutError:
                break
        self.reply_open = False

    async def stop(self) -> None:
        now = perf()
        self.stops.append(now)
        self.audio_end, self.reply_open = now, False
        self._stopped.set()


class Script:
    """The speaker: talks, waits for the reply to start, talks over it ``barge_after`` s into it, and repeats."""

    def __init__(self, transport: PacedTransport, speech: list[bytes], quiet: list[bytes], *, barge_after: float = 1.0) -> None:
        self.transport, self.speech, self.quiet, self.barge_after = transport, speech, quiet, barge_after
        self.state, self.i, self.n = "lead", 0, 0
        self.t0 = 0.0
        self.burst_start = 0.0
        self.wait_since = 0.0
        self.onsets: list[tuple[float, float]] = []  # due time of the first speech frame over a playing reply, end of burst
        self.bursts: list[tuple[float, float]] = []  # every burst of speech: start and end

    def _burst(self, due: float) -> bytes:
        """Start a burst of speech; the frame returned is its first speech frame, so ``due`` is the onset."""
        end = due + len(self.speech) * FRAME_MS / 1000
        self.bursts.append((due, end))
        # An onset counts as a barge-in only if the reply still has the policy's 600 ms of audio left to be cut.
        if self.transport.audio_end - due >= POLICY_MS / 1000 + 0.2:
            self.onsets.append((due, end))
        self.state, self.i, self.burst_start = "burst", 1, due
        return self.speech[0]

    def frame(self, due: float) -> bytes:
        t, quiet = self.transport, self.quiet[self.n % len(self.quiet)]
        self.n += 1
        if self.state == "lead":
            return self._burst(due) if due - self.t0 >= 0.5 else quiet
        if self.state == "burst":
            if self.i < len(self.speech):
                self.i += 1
                return self.speech[self.i - 1]
            self.state, self.wait_since = "wait", due
            return quiet
        if self.state == "wait":
            if t.play_started is not None and t.play_started > self.burst_start:
                self.state = "playing"
            elif due - self.wait_since > 8.0:
                return self._burst(due)
            return quiet
        if t.play_started is not None and due - t.play_started >= self.barge_after:
            return self._burst(due)  # over the playing reply (a barge-in), or after it ended (an ordinary turn)
        return quiet


def noise_pool(rms: float, count: int, seed: int) -> list[bytes]:
    rnd = np.random.default_rng(seed)
    n = SAMPLE_RATE * FRAME_MS // 1000
    return [np.clip(rnd.normal(0, rms, n), -32000, 32000).astype("<i2").tobytes() for _ in range(count)]


# --------------------------------------------------------------------------------------------------- components

class SleepSTT:
    def __init__(self) -> None:
        self.n = 0

    async def transcribe(self, pcm: bytes) -> str:
        self.n += 1
        await asyncio.sleep(0.28)
        return f"what is the weather like number {self.n}"


class SleepBrain:
    accepts_voice_context = True

    async def reply(self, text: str, history: list[dict[str, str]], access: Any, **kwargs: Any) -> str:
        await asyncio.sleep(0.3 + 55 / 30)  # first token, then 55 tokens at 30 per second
        return REPLY


class SleepTTS:
    sample_rate = 24000

    async def synthesize_pcm(self, text: str) -> AsyncIterator[bytes]:
        await asyncio.sleep(0.38)
        for _ in range(20):
            yield b"\x10\x00" * 4800  # 200 ms
            await asyncio.sleep(0.04)


@dataclasses.dataclass
class Level:
    real_clients: bool
    bg_stt: int = 0  # concurrent background STT callers (each one call per ``bg_period`` s)
    bg_llm: int = 0  # concurrent background LLM streams, back to back
    bg_tts: int = 0
    bg_period: float = 1.0
    json_kb: int = 0
    json_hz: float = 20.0
    check_thread: str = "none"  # "periodic": 20 ms of Python plus 80 ms of numpy every 2 s; "spin": pure Python, always


LEVEL_SPECS = {
    "idle": Level(real_clients=False),
    "load": Level(real_clients=True, bg_stt=1, bg_llm=1, bg_tts=1, json_kb=20, check_thread="periodic"),
    "stress": Level(real_clients=True, bg_stt=3, bg_llm=3, bg_tts=3, bg_period=0.4, json_kb=300, json_hz=50, check_thread="spin"),
    "real": Level(real_clients=True, bg_stt=1, bg_llm=1, bg_tts=1, bg_period=3.0, json_kb=20, check_thread="periodic"),
}


def _payload(kb: int) -> Any:
    rnd = random.Random(1)
    rows = [{"entity_id": f"light.room_{i}", "state": rnd.choice(["on", "off"]), "attributes": {"brightness": rnd.randint(0, 255),
             "friendly_name": f"Room {i} light", "rgb": [rnd.randint(0, 255) for _ in range(3)]}} for i in range(kb * 6)]
    return {"states": rows}


def _spin(ms: float) -> None:
    end = perf() + ms / 1000
    while perf() < end:
        sum(i * i for i in range(2000))


def _numpy_work(ms: float) -> None:
    a = np.random.default_rng(0).random((512, 512))
    end = perf() + ms / 1000
    while perf() < end:
        a @ a


async def background(level: Level, stop: asyncio.Event, endpoints: dict[str, Any], json_cost: list[float]) -> list[asyncio.Task[None]]:
    """The work that shares the process with the audio loop in a real call: other callers' STT, LLM streams and TTS, JSON,
    and the speaker check thread."""
    pcm = noise_pool(3000, 200, 7)
    audio = b"".join(pcm)  # 2 s
    tasks: list[asyncio.Task[None]] = []

    async def loop_every(period: float, fn: Any) -> None:
        while not stop.is_set():
            started = perf()
            try:
                await fn()
            except Exception as exc:  # noqa: BLE001 - a failed background call is a lost data point, not a failed run
                endpoints["bg_errors"].append(type(exc).__name__)
            await asyncio.sleep(max(0.0, period - (perf() - started)))

    async def stt_call() -> None:
        await endpoints["stt"].transcribe(audio)

    async def tts_call() -> None:
        async for _ in endpoints["tts"].synthesize_pcm("The kitchen light is on."):
            pass

    async def llm_call() -> None:
        access = dataclasses.replace(access_for(Tier.ADULT, None), person="@bg:example.org")
        await endpoints["bg_brain"].reply("what is the weather", [], access)

    for _ in range(level.bg_stt):
        tasks.append(asyncio.create_task(loop_every(level.bg_period, stt_call)))
    for _ in range(level.bg_tts):
        tasks.append(asyncio.create_task(loop_every(level.bg_period, tts_call)))
    for _ in range(level.bg_llm):
        tasks.append(asyncio.create_task(loop_every(0.0, llm_call)))
    if level.json_kb:
        payload = _payload(level.json_kb)

        async def churn() -> None:
            started = perf()
            json.loads(json.dumps(payload))
            json_cost.append((perf() - started) * 1000)

        tasks.append(asyncio.create_task(loop_every(1 / level.json_hz, churn)))
    if level.check_thread != "none":
        async def check() -> None:
            await asyncio.to_thread(_spin, 20)
            await asyncio.to_thread(_numpy_work, 80)

        async def spinning() -> None:
            await asyncio.to_thread(_spin, 200)

        tasks.append(asyncio.create_task(loop_every(2.0 if level.check_thread == "periodic" else 0.0,
                                                    check if level.check_thread == "periodic" else spinning)))
    return tasks


class TurnLog(logging.Handler):
    """Collects the core's ``voice_turn`` metadata lines (timings and outcome only, never text)."""

    def __init__(self) -> None:
        super().__init__()
        self.turns: list[dict[str, Any]] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if msg.startswith("voice_turn "):
            self.turns.append(json.loads(msg[len("voice_turn "):]))


# --------------------------------------------------------------------------------------------------- one run

async def one_run(level_name: str, duration: float, ports: dict[str, Any], *, stream_first_sentence: bool,
                  speech: list[bytes] | None) -> dict[str, Any]:
    level = LEVEL_SPECS[level_name]
    bg_errors: list[str] = []
    endpoints: dict[str, Any] = {"bg_errors": bg_errors}
    if level.real_clients:
        stt = WyomingSTT(ports["stt_host"], ports["stt"], timeout=30)
        tts = WyomingTTS(ports["tts_host"], ports["tts"], voice=ports.get("voice"), sample_rate=24000, timeout=30)
        cfg = CoreConfig(url=f"ws://127.0.0.1:{ports['core']}/ws", device_id="matrix-gw", token_env="SIM_TOKEN",
                         connect_timeout_s=5, turn_timeout_s=60, voice_check="off")
        brain: Any = CoreBrain(cfg, "bench-token", room="bench")
        endpoints.update(stt=stt, tts=tts, bg_brain=CoreBrain(cfg, "bench-token", room="bench-bg"))
    else:
        stt, tts, brain = SleepSTT(), SleepTTS(), SleepBrain()
    transport = PacedTransport()
    core = VoiceCore(transcriber=stt, synthesizer=tts, brain=brain, policy=BargeIn(min_speech_ms=POLICY_MS), guard_s=0.3,
                     keep_history=False, game_timeout_s=0, reply_target_words=40, stream_first_sentence=stream_first_sentence,
                     clock=perf)
    script = Script(transport, speech or noise_pool(4000, 150, 3), noise_pool(100, 50, 5))
    turns = TurnLog()
    voice_log = logging.getLogger("onmysayso_voice.transport")
    previous_level = voice_log.level
    voice_log.setLevel(logging.INFO)  # the core's voice_turn timing line is an INFO record
    voice_log.addHandler(turns)
    stop, lags, gc_pauses, json_cost = asyncio.Event(), [], [], []
    gc_start = [0.0]

    def on_gc(phase: str, info: dict[str, int]) -> None:
        if phase == "start":
            gc_start[0] = perf()
        elif info["generation"] >= 0:
            gc_pauses.append((perf() - gc_start[0]) * 1000)

    async def heartbeat() -> None:
        while not stop.is_set():
            started = perf()
            await asyncio.sleep(0.005)
            lags.append((perf() - started - 0.005) * 1000)

    async def feed() -> None:
        started = perf()
        script.t0 = started
        n = 0
        while n * FRAME_MS / 1000 < duration:
            if (delay := started + n * FRAME_MS / 1000 - perf()) > 0:
                await asyncio.sleep(delay)
            now = perf()
            while n * FRAME_MS / 1000 < duration and started + n * FRAME_MS / 1000 <= now:  # catch up on frames due
                due = started + n * FRAME_MS / 1000
                transport.push(script.frame(due), due)
                n += 1

    gc.callbacks.append(on_gc)
    cpu0, wall0 = time.process_time(), perf()
    core_task = asyncio.create_task(core.run(transport))
    helpers = [asyncio.create_task(heartbeat())]
    helpers += await background(level, stop, endpoints, json_cost)
    try:
        await feed()
        t_end = perf()
        transport.end()
        await asyncio.wait_for(core_task, 20)
    finally:
        stop.set()
        for h in helpers:
            h.cancel()
        await asyncio.gather(*helpers, return_exceptions=True)
        gc.callbacks.remove(on_gc)
        voice_log.removeHandler(turns)
        voice_log.setLevel(previous_level)
        for client in (brain, endpoints.get("bg_brain")):
            if client is not None and hasattr(client, "close"):
                await client.close()
    cpu, wall = time.process_time() - cpu0, perf() - wall0
    return report(transport, script, turns.turns, lags, gc_pauses, json_cost, bg_errors, t_end, cpu / wall,
                  t0=script.t0)


def report(transport: PacedTransport, script: Script, turns: list[dict[str, Any]], lags: list[float], gc_pauses: list[float],
           json_cost: list[float], bg_errors: list[str], t_end: float, cpu: float, *, t0: float) -> dict[str, Any]:
    rows = [r for r in transport.log if r[0] - t0 >= WARMUP_S]
    late = [(r[2] - r[0]) * 1000 for r in rows]
    gaps = [(b[2] - a[2]) * 1000 for a, b in zip(rows, rows[1:], strict=False)]
    held = [(r[3] - r[2]) * 1000 for r in rows]
    queued = [(r[2] - r[1]) * 1000 for r in rows]
    reactions: list[float] = []
    missed = 0
    for onset, burst_end in script.onsets:
        if onset - t0 < WARMUP_S or burst_end + 1.0 > t_end:
            continue
        cut = next((s for s in transport.stops if onset <= s <= burst_end + 1.0), None)
        if cut is None:
            missed += 1
        else:
            reactions.append((cut - onset) * 1000)
    # A cut is false when nobody was speaking: it falls outside every burst of speech (and the second after it).
    false_cuts = sum(1 for s in transport.stops if s < t_end and s - t0 >= WARMUP_S
                     and not any(a <= s <= b + 1.0 for a, b in script.bursts))
    gaps_ms = [u * 1000 for u in transport.underruns]
    # Any turn that reached first audio counts, cut later by a barge-in or not: the cut does not move the first audio.
    heard = [t for t in turns if t["outcome"] in ("heard", "cut") and "tts_first_audio" in t["timestamps_ms"]]
    first_audio = [t["timestamps_ms"]["tts_first_audio"] for t in heard]
    after_endpoint = [t["timestamps_ms"]["tts_first_audio"] - t["timestamps_ms"]["vad_end"] for t in heard]
    brain_end = [t["timestamps_ms"]["brain_end"] for t in heard if "brain_end" in t["timestamps_ms"]]
    tts_wait = [t["timestamps_ms"]["tts_first_audio"] - t["timestamps_ms"]["tts_start"] for t in heard
                if "tts_start" in t["timestamps_ms"]]
    outcomes: dict[str, int] = {}
    for t in turns:
        outcomes[t["outcome"]] = outcomes.get(t["outcome"], 0) + 1
    return {
        "frames": len(rows),
        "lateness_ms": summary(late), "gap_ms": summary(gaps), "held_ms": summary(held), "backlog_ms": summary(queued),
        "frames_over_20ms_late": sum(1 for v in late if v > 20.0),
        "heartbeat_lag_ms": summary(lags), "gc_pause_ms": summary(gc_pauses), "json_call_ms": summary(json_cost),
        "barge_in": {"events": len(reactions) + missed, "missed": missed, "false_cuts": false_cuts,
                     "reaction_ms": summary(reactions), "over_policy_ms": summary([r - POLICY_MS for r in reactions])},
        "playout": {"replies": len(transport.first_audio), "underruns": len(gaps_ms),
                    "underruns_over_20ms": sum(1 for g in gaps_ms if g > 20.0), "underrun_total_ms": round(sum(gaps_ms), 1),
                    "underrun_max_ms": round(max(gaps_ms, default=0.0), 1)},
        "turns": {"outcomes": outcomes, "speech_end_to_first_audio_ms": summary(first_audio),
                  "endpoint_to_first_audio_ms": summary(after_endpoint),
                  "brain_end_ms": summary(brain_end), "tts_start_to_first_audio_ms": summary(tts_wait)},
        "cpu_share": round(cpu, 3), "background_errors": sorted(set(bg_errors)),
    }


# --------------------------------------------------------------------------------------------------- driver

def resample_24k_to_16k(pcm: bytes) -> bytes:
    samples = np.frombuffer(pcm, dtype="<i2")
    n = round(len(samples) * 16000 / 24000)
    return np.interp(np.arange(n) * 1.5, np.arange(len(samples)), samples).astype("<i2").tobytes()


async def recorded_phrase(host: str, port: int, voice: str | None) -> list[bytes]:
    """A real spoken question (from the site's TTS) as 10 ms frames, so a real STT has something to transcribe."""
    tts = WyomingTTS(host, port, voice=voice, sample_rate=24000, timeout=30)
    pcm = resample_24k_to_16k(b"".join([c async for c in tts.synthesize_pcm("What is the weather like today?")]))
    return [pcm[i:i + FRAME_BYTES] for i in range(0, len(pcm) - FRAME_BYTES + 1, FRAME_BYTES)]


def start_fakes(timing: dict[str, float] | None = None) -> tuple[subprocess.Popen[str], dict[str, Any]]:
    proc = subprocess.Popen([sys.executable, "-m", "evals.audio_loop.fakes"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, env={**os.environ, "BENCH_TIMING": json.dumps(timing or {})})
    assert proc.stdout is not None
    ports = json.loads(proc.stdout.readline())
    ports.update(stt_host="127.0.0.1", tts_host="127.0.0.1")
    return proc, ports


def aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-run statistics, then their spread over the runs."""
    def over(path: tuple[str, ...]) -> dict[str, float]:
        vals = []
        for r in runs:
            v: Any = r
            for key in path:
                v = v[key]
            if path[0] == "barge_in" and r["barge_in"]["reaction_ms"]["n"] == 0:
                continue  # a run with no barge-in has no reaction time: it must not pull the mean down as a 0
            vals.append(float(v))
        return spread(vals) if vals else {"mean": 0.0, "sd": 0.0, "min": 0.0, "max": 0.0}

    keys = ("p50", "p95", "p99", "max")
    return {
        "runs": len(runs),
        "lateness_ms": {k: over(("lateness_ms", k)) for k in keys},
        "gap_ms": {k: over(("gap_ms", k)) for k in keys},
        "held_ms": {k: over(("held_ms", k)) for k in keys},
        "heartbeat_lag_ms": {k: over(("heartbeat_lag_ms", k)) for k in keys},
        "frames_over_20ms_late": over(("frames_over_20ms_late",)),
        "barge_in_reaction_ms": {k: over(("barge_in", "reaction_ms", k)) for k in keys},
        "barge_in_over_policy_ms": {k: over(("barge_in", "over_policy_ms", k)) for k in keys},
        "barge_in_events": sum(r["barge_in"]["events"] for r in runs),
        "barge_in_missed": sum(r["barge_in"]["missed"] for r in runs),
        "false_cuts": sum(r["barge_in"]["false_cuts"] for r in runs),
        "underruns": sum(r["playout"]["underruns"] for r in runs),
        "underruns_over_20ms": sum(r["playout"]["underruns_over_20ms"] for r in runs),
        "speech_end_to_first_audio_ms": {k: over(("turns", "speech_end_to_first_audio_ms", k)) for k in ("p50", "p95")},
        "endpoint_to_first_audio_ms": {k: over(("turns", "endpoint_to_first_audio_ms", k)) for k in ("p50", "p95")},
        "cpu_share": over(("cpu_share",)),
    }


def render(name: str, agg: dict[str, Any]) -> str:
    def cell(d: dict[str, float]) -> str:
        return f"{d['mean']:7.2f} +-{d['sd']:5.2f} (max {d['max']:.2f})"

    lines = [f"== {name}: {agg['runs']} runs", "   metric                     p50                          p99                          max"]
    for label, key in (("frame lateness ms", "lateness_ms"), ("frame gap ms", "gap_ms"), ("frame held ms", "held_ms"),
                       ("heartbeat lag ms", "heartbeat_lag_ms"), ("barge-in reaction ms", "barge_in_reaction_ms"),
                       ("barge-in over policy ms", "barge_in_over_policy_ms")):
        d = agg[key]
        lines.append(f"   {label:24s} {cell(d['p50'])}  {cell(d['p99'])}  {cell(d['max'])}")
    lines.append(f"   frames >20 ms late (per run) {cell(agg['frames_over_20ms_late'])}; barge-in events {agg['barge_in_events']} "
                 f"missed {agg['barge_in_missed']}; false cuts {agg['false_cuts']}; underruns {agg['underruns']} "
                 f"(>20 ms: {agg['underruns_over_20ms']}); cpu share {agg['cpu_share']['mean']:.2f}")
    return "\n".join(lines)


async def main_async(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {"env": {"platform": platform.platform(), "python": platform.python_version(),
                                   "cpus": os.cpu_count(), "loadavg_at_start": [round(x, 2) for x in os.getloadavg()],
                                   "frame_ms": FRAME_MS, "policy_ms": POLICY_MS, "duration_s": args.duration,
                                   "stream_first_sentence": args.stream_first_sentence,
                                   "switch_interval_ms": round(sys.getswitchinterval() * 1000, 3)},
                           "levels": {}}
    fakes: subprocess.Popen[str] | None = None
    ports: dict[str, Any] = {}
    timing = {k: v for k, v in (("token_first_s", args.model_first_token_s), ("tokens_per_s", args.model_tokens_per_s)) if v}
    out["env"]["fake_model_timing"] = timing or "default (first token 0.3 s, 30 tokens/s)"
    for level in args.levels:
        speech = None
        level_ports = ports
        if level == "real":
            host_stt, port_stt = args.wyoming_stt.rsplit(":", 1)
            host_tts, port_tts = args.wyoming_tts.rsplit(":", 1)
            if fakes is None:
                fakes, ports = start_fakes(timing)
            level_ports = {**ports, "stt_host": host_stt, "stt": int(port_stt), "tts_host": host_tts, "tts": int(port_tts),
                           "voice": args.voice or None}
            speech = await recorded_phrase(host_tts, int(port_tts), args.voice or None)
        elif LEVEL_SPECS[level].real_clients:
            if fakes is None:
                fakes, ports = start_fakes(timing)
            level_ports = ports
        runs = []
        for index in range(args.runs):
            runs.append(await one_run(level, args.duration, level_ports, stream_first_sentence=args.stream_first_sentence,
                                      speech=speech))
            await asyncio.sleep(1.0)
            print(f"{level} run {index + 1}/{args.runs}: late p99 {runs[-1]['lateness_ms']['p99']} ms, "
                  f"cut reaction p50 {runs[-1]['barge_in']['reaction_ms']['p50']} ms", file=sys.stderr, flush=True)
        out["levels"][level] = {"aggregate": aggregate(runs), "runs": runs}
        print(render(level, out["levels"][level]["aggregate"]), flush=True)
    if fakes is not None:
        assert fakes.stdin is not None
        fakes.stdin.close()
        fakes.wait(10)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--levels", nargs="+", choices=LEVELS, default=["idle", "load"])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--duration", type=float, default=60.0, help="seconds of audio per run")
    parser.add_argument("--stream-first-sentence", action="store_true")
    parser.add_argument("--wyoming-stt", default="", help="HOST:PORT of a real Wyoming STT (level real)")
    parser.add_argument("--wyoming-tts", default="", help="HOST:PORT of a real Wyoming TTS (level real)")
    parser.add_argument("--voice", default="")
    parser.add_argument("--model-first-token-s", type=float, default=0.0, help="fake core: model time to first token")
    parser.add_argument("--model-tokens-per-s", type=float, default=0.0, help="fake core: model decode speed")
    parser.add_argument("--switch-interval-ms", type=float, default=0.0,
                        help="sys.setswitchinterval for the run (default: Python's 5 ms): the cheap GIL mitigation to try")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if "real" in args.levels and not (args.wyoming_stt and args.wyoming_tts):
        parser.error("level real needs --wyoming-stt and --wyoming-tts")
    if args.runs < 1 or args.duration < WARMUP_S + 5:
        parser.error("use at least one run of at least 7 seconds")
    if args.switch_interval_ms > 0:
        sys.setswitchinterval(args.switch_interval_ms / 1000)
    result = asyncio.run(main_async(args))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
