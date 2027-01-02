"""Time per stage and peak memory of a spoken request, with fake models, so that what is left is this code.

Three processes: the real core (``core-py/endpoint.py``), the real ``local_satellite`` session, and this one, which
holds the fakes (language model, Home Assistant, Wyoming speech-to-text and text-to-speech; all answer at once).
The stage times are the product's own ``voice_turn`` and ``core_turn`` log records.

    uv run --all-packages python -m evals.perf.run                   measure and print
    uv run --all-packages python -m evals.perf.run --write-baseline  store the result in evals/perf/baseline.json
    uv run --all-packages python -m evals.perf.run --record          also append a row with onmysayso_bench

Not measured: real models and their memory (speech-to-text, voice recognition, voice activity, wake word, router,
language model), real sound devices, a network between the machines. The endpoint stage is almost entirely the
configured silence that ends a turn.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

from onmysayso_bench import results
from wyoming.asr import Transcript
from wyoming.audio import AudioStop
from wyoming.event import Event
from wyoming.server import AsyncEventHandler, AsyncTcpServer

from evals.audio_loop.fakes import Timing, TtsHandler
from evals.latency.report import parse_line

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINE = HERE / "baseline.json"
# The LiveKit agent's fake model, fake Home Assistant and real core process. Off the path again at once: that folder
# has a conftest.py, which would otherwise be the ``conftest`` that other tests import.
_FIXTURES = str(ROOT / "apps" / "livekit-agent" / "tests")
sys.path.insert(0, _FIXTURES)
try:
    from core_fixture import ENDPOINT, CoreProcess, _wait_listening, sha256_hex
finally:
    sys.path.remove(_FIXTURES)

TOKEN = "CANARY_PERF_SATELLITE_TOKEN"
# What is said. The first reaches a tool through the model, the second is a plain question, the third the core answers itself.
REQUESTS = {"light": "Librarian, turn on the office light", "question": "Librarian, why is the sky blue",
            "no_model": "Librarian, disable the wake word"}


class _Core(CoreProcess):
    """The fixture's core with its log kept, its peak memory written, and stopped so that it can write it."""

    def start(self) -> None:
        raw = json.loads(self.cfg_path.read_text())
        raw["devices"].append({
            "device_id": "office-satellite", "token_sha256": sha256_hex(TOKEN), "user": None, "ceiling": "unknown",
            "gateway": True, "attested_accounts": {"office-owner": {"person": "Alice", "ceiling": "adult"}}})
        self.cfg_path.write_text(json.dumps(raw))
        self.log_path, self.peak_path = self.tmp_path / "core.log", self.tmp_path / "core.peak"
        with self.log_path.open("wb") as out:
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "evals.perf.peak", str(self.peak_path), str(ENDPOINT), "--port", str(self.port),
                 "--config", str(self.cfg_path), "--log-level", "info"],
                cwd=ROOT, env=_env(), stdout=out, stderr=out)
        _wait_listening(self.port, self._proc, 60.0)

    def finish(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            os.kill(self._proc.pid, signal.SIGINT)
            self._proc.wait(timeout=30)


def _env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k != "OPENCODE_API_KEY"}


class _Stt(AsyncEventHandler):
    def __init__(self, texts: Iterator[str], *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.texts = texts

    async def handle_event(self, event: Event) -> bool:
        if AudioStop.is_type(event.type):
            await self.write_event(Transcript(text=next(self.texts, "")).event())
            return False
        return True


@contextmanager
def _speech_fakes(texts: list[str]) -> Iterator[tuple[int, int]]:
    """Wyoming speech-to-text and text-to-speech on a thread of this process; yields their ports."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    timing = Timing(stt_s=0, tts_first_s=0, tts_pace_s=0, tts_audio_s=0.4)
    script = iter(texts)
    servers = [AsyncTcpServer("127.0.0.1", 0), AsyncTcpServer("127.0.0.1", 0)]

    async def start() -> None:
        await servers[0].start(lambda r, w: _Stt(script, r, w))
        await servers[1].start(lambda r, w: TtsHandler(timing, r, w))

    async def stop() -> None:
        for server in servers:
            await server.stop()

    try:
        asyncio.run_coroutine_threadsafe(start(), loop).result(30)
        yield cast("tuple[int, int]", tuple(cast(asyncio.Server, s._server).sockets[0].getsockname()[1] for s in servers))
    finally:
        asyncio.run_coroutine_threadsafe(stop(), loop).result(30)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(10)
        loop.close()


def _records(log: Path, kind: str) -> list[dict[str, Any]]:
    found = (parse_line(line) for line in log.read_text(errors="replace").splitlines())
    return [record for got in found if got is not None for name, record in [got] if name == kind]


def stages(voice: dict[str, Any], core: dict[str, Any]) -> dict[str, float]:
    """One request's stages in ms, in the order they happen. ``core_*`` and ``transport`` are parts of ``core_round_trip``."""
    t, ms = voice["timestamps_ms"], core["ms"]
    model = sum(v for k, v in ms.items() if k.startswith("llm_step"))
    tool = sum(v for k, v in ms.items() if k.startswith("tool_step"))
    return {
        "endpoint": t["vad_end"] - t["speech_end_estimate"],
        "before_stt": t["stt_start"] - t["vad_end"],
        "stt": t["stt_end"] - t["stt_start"],
        "before_brain": t["brain_start"] - t["stt_end"],
        "core_round_trip": t["brain_end"] - t["brain_start"],
        "core_policy_setup": ms["policy_setup"],
        "core_model_calls": model,
        "core_tools": tool,
        "core_own": ms["core_total"] - model - tool,
        "transport": t["brain_end"] - t["brain_start"] - ms["policy_setup"] - ms["core_total"],
        "tts": t["tts_first_audio"] - t["tts_start"],
        "to_speaker": t["tts_first_queued"] - t["tts_first_audio"],
        "response": t["tts_first_queued"] - t["vad_end"],
    }


def measure(turns: int, work: Path) -> dict[str, Any]:
    """``turns`` measured requests of each kind, after one of each that is thrown away (first-use costs)."""
    kinds = list(REQUESTS) * (turns + 1)
    core = _Core(work, turn_deadline_s=30.0)  # a first request on a loaded machine is slow, not a failure
    sat_log, sat_peak = work / "satellite.log", work / "satellite.peak"
    try:
        core.start()
        with _speech_fakes([REQUESTS[k] for k in kinds]) as (stt, tts), sat_log.open("wb") as out:
            done = subprocess.run(
                [sys.executable, "-m", "evals.perf.peak", str(sat_peak), str(HERE / "satellite.py"),
                 "--core", core.ws_url, "--token", TOKEN, "--stt", str(stt), "--tts", str(tts), "--turns", str(len(kinds))],
                cwd=ROOT, env=_env(), stdout=out, stderr=out, timeout=120 + 20 * len(kinds), check=False)
        if done.returncode:
            raise RuntimeError(f"the satellite failed ({done.returncode}):\n{sat_log.read_text(errors='replace')[-3000:]}")
        core.finish()
        voice, answered = _records(sat_log, "voice_turn"), _records(core.log_path, "core_turn")
        model_calls, home_calls = len(core.llm.requests), len(core.ha.requests)
    finally:
        core.stop()
    outcomes = [v["outcome"] for v in voice] + [c["outcome"] for c in answered]
    if len(voice) != len(kinds) or len(answered) != len(kinds) or set(outcomes) != {"heard", "complete"}:
        raise RuntimeError(f"expected {len(kinds)} requests heard and answered, got {len(voice)} and {len(answered)}: {outcomes}")
    out_kinds: dict[str, Any] = {}
    for name in REQUESTS:
        rows = [stages(v, c) for i, (v, c) in enumerate(zip(voice, answered, strict=True)) if i >= len(REQUESTS) and kinds[i] == name]
        out_kinds[name] = {stage: {"median": round(statistics.median(r[stage] for r in rows), 2),
                                   "min": round(min(r[stage] for r in rows), 2)} for stage in rows[0]}
    return {
        "turns_per_kind": turns,
        "stages_ms": out_kinds,
        # The very first request after both processes started: what the household feels after a restart.
        "first_request_response_ms": round(stages(voice[0], answered[0])["response"], 2),
        "peak_memory_mb": {"core": float(core.peak_path.read_text()), "satellite": float(sat_peak.read_text())},
        # Over the whole run, warm-up included, divided by the rounds: how often a model and Home Assistant are asked.
        "calls_per_round": {"model": model_calls / (turns + 1), "home_assistant": home_calls / (turns + 1)},
    }


def problems(now: dict[str, Any], base: dict[str, Any]) -> list[str]:
    """What is clearly worse than the baseline. The limits are wide on purpose: a loaded or slower machine must pass.
    Times are the fastest of the measured requests, which load moves far less than the middle one."""
    found = []
    for kind, stored in base["stages_ms"].items():
        for stage in ("core_policy_setup", "core_own", "response"):
            limit = max(10 * stored[stage]["min"], stored[stage]["min"] + 500)
            got = now["stages_ms"][kind][stage]["min"]
            if got > limit:
                found.append(f"{kind} {stage}: {got:.0f} ms, baseline {stored[stage]['min']:.0f}, limit {limit:.0f}")
    for process, stored_mb in base["peak_memory_mb"].items():
        got = now["peak_memory_mb"][process]
        if got > 2 * stored_mb:
            found.append(f"{process} peak memory: {got:.0f} MB, baseline {stored_mb:.0f}, limit {2 * stored_mb:.0f}")
    for what, stored_calls in base["calls_per_round"].items():
        got = now["calls_per_round"][what]
        if got > stored_calls:
            found.append(f"{what} calls per round of requests: {got}, baseline {stored_calls}")
    return found


def table(result: dict[str, Any]) -> str:
    kinds = result["stages_ms"]
    lines = ["stage (median / min ms)".ljust(26) + "".join(k.rjust(18) for k in kinds)]
    for stage in next(iter(kinds.values())):
        lines.append(stage.ljust(26) + "".join(f"{v[stage]['median']:.1f} / {v[stage]['min']:.1f}".rjust(18) for v in kinds.values()))
    lines.append(f"first request after start: {result['first_request_response_ms']:.1f} ms of response")
    lines.append("peak memory MB: " + ", ".join(f"{k} {v}" for k, v in result["peak_memory_mb"].items()))
    lines.append("calls per round: " + ", ".join(f"{k} {v:g}" for k, v in result["calls_per_round"].items()))
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--turns", type=int, default=10, help="measured requests of each kind (default 10)")
    p.add_argument("--write-baseline", action="store_true")
    p.add_argument("--record", action="store_true", help="append a row to $HA_RESULTS_DIR (default ./results)")
    a = p.parse_args()
    logging.basicConfig(level=logging.WARNING)
    with tempfile.TemporaryDirectory() as tmp:
        result = measure(a.turns, Path(tmp))
    print(table(result))
    if a.record:
        results.record("perf", "fake-models", result, machine=results.hardware_info())
    if a.write_baseline:
        commit, _ = results.git_commit(ROOT)
        stored = {"commit": commit, "python": sys.version.split()[0], "hardware": results.hardware_info(), **result}
        results.write_run(BASELINE, stored)
    elif BASELINE.exists():
        found = problems(result, json.loads(BASELINE.read_text()))
        print("\n".join(found) if found else "within the baseline's limits")
        sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
