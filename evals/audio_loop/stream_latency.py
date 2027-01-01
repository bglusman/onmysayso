"""End of speech to first audio with first-sentence streaming off and on, through the real core and a real local model.

Real: the Python core (``core-py``), a loopback OpenAI-compatible model, the site's Wyoming STT and TTS, ``CoreBrain`` and
``VoiceCore`` with the production word budget and silence hang. Synthetic: the in-memory transport, the questions (ordinary
factual ones, spoken by the site's own TTS) and Home Assistant. Each question is asked once with the flag off and once with
it on, in alternating order, in real time, so a slow model minute hits both arms. Reports numbers only: no question,
answer or transcript text is kept (word counts only).

    uv run python -m evals.audio_loop.stream_latency --site-config SITE.toml --model-url URL --model NAME \\
        --model-key-env NAME --repeats 3 --output report.json
"""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import json
import logging
import os
import statistics
import tempfile
import time
import tomllib
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from evals.audio_loop.run import FRAME_BYTES, FRAME_MS, PacedTransport, TurnLog, noise_pool, perf, resample_24k_to_16k
from evals.household.run import GW_TOKEN, CoreProcess
from onmysayso_voice.transport import VoiceCore
from onmysayso_voice.transport.policy import BargeIn
from livekit_agent.config import CoreConfig
from onmysayso_client.core_brain import CoreBrain
from livekit_agent.wyoming_stt import WyomingSTT
from livekit_agent.wyoming_tts import WyomingTTS

QUESTIONS = (
    "Why is the sky blue?",
    "How does a refrigerator keep food cold?",
    "What is the difference between baking soda and baking powder?",
    "How long should I boil an egg?",
    "Why do we have leap years?",
    "How do airplanes stay in the air?",
    "What causes the tides?",
    "How do I get a red wine stain out of a carpet?",
)


class CountingBrain:
    """Forwards to ``CoreBrain`` and keeps only counts (words, characters), never the reply."""

    accepts_check = True
    accepts_voice_context = True
    accepts_stream = True

    def __init__(self, brain: CoreBrain) -> None:
        self.brain, self.words = brain, []

    async def reply(self, text: str, history: list[dict[str, str]], access: Any, **kwargs: Any) -> str:
        out = await self.brain.reply(text, history, access, **kwargs)
        self.words.append(len(out.split()))
        return out

    def __getattr__(self, name: str) -> Any:
        return getattr(self.brain, name)


class CountingTTS:
    def __init__(self, tts: WyomingTTS) -> None:
        self.tts, self.sample_rate, self.calls = tts, tts.sample_rate, 0

    async def synthesize_pcm(self, text: str) -> AsyncIterator[bytes]:
        self.calls += 1
        async for chunk in self.tts.synthesize_pcm(text):
            yield chunk


def _local(address: str) -> None:
    ip = ipaddress.ip_address(address)
    if not (ip.is_private or ip.is_loopback):
        raise ValueError("speech services must be on a private address")


async def run(args: argparse.Namespace, directory: Path) -> dict[str, Any]:
    site = tomllib.loads(args.site_config.read_text())
    for key in ("stt", "tts"):
        _local(site[key]["host"])
    fixture = args.model_url == "fixture"  # the test fixture's canned model: checks the plumbing, not the latency
    url = urlsplit("http://127.0.0.1" if fixture else args.model_url)
    if url.hostname not in ("127.0.0.1", "localhost", "::1") or url.username or url.password:
        raise ValueError("model must be on loopback")
    if args.model_key_env and not os.environ.get(args.model_key_env):
        raise ValueError("model credential environment variable is unavailable")
    stt = WyomingSTT(site["stt"]["host"], site["stt"]["port"], language=site["stt"].get("language", "en"), timeout=90)
    tts = WyomingTTS(site["tts"]["host"], site["tts"]["port"], voice=site["tts"].get("voice") or None,
                     sample_rate=site["tts"]["sample_rate"], timeout=90)
    spoken = []
    for question in QUESTIONS:
        pcm = resample_24k_to_16k(b"".join([c async for c in tts.synthesize_pcm(question)]))
        spoken.append([pcm[i:i + FRAME_BYTES] for i in range(0, len(pcm) - FRAME_BYTES + 1, FRAME_BYTES)])
    proc = CoreProcess(directory)
    config = json.loads(proc.cfg_path.read_text())
    config["llm"] = {"url": proc.llm.url if fixture else args.model_url, "model": args.model}
    if args.model_key_env:
        config["llm"]["api_key_env"] = args.model_key_env
    config.pop("hosted", None)
    config["turn_deadline_s"] = 90
    proc.cfg_path.write_text(json.dumps(config))
    proc.start()
    quiet = noise_pool(100, 50, 5)
    turns = TurnLog()
    logging.getLogger("onmysayso_voice.transport").setLevel(logging.INFO)  # the voice_turn timing line is an INFO record
    logging.getLogger("onmysayso_voice.transport").addHandler(turns)
    arms: dict[bool, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    try:
        for flag in (False, True):
            cfg = CoreConfig(url=proc.ws_url, device_id="matrix-gw", token_env="SIM_TOKEN", connect_timeout_s=5,
                             turn_timeout_s=100, voice_check="off")
            brain = CountingBrain(CoreBrain(cfg, GW_TOKEN, room=f"latency-{flag}"))
            counting = CountingTTS(tts)
            transport = PacedTransport()
            core = VoiceCore(transcriber=stt, synthesizer=counting, brain=brain, policy=BargeIn(min_speech_ms=600),
                             guard_s=0.3, keep_history=False, game_timeout_s=0, reply_target_words=40,
                             stream_first_sentence=flag)
            arms[flag] = {"core": core, "transport": transport, "brain": brain, "tts": counting,
                          "task": asyncio.create_task(core.run(transport))}
        for repeat in range(args.repeats):
            for index, frames in enumerate(spoken):
                order = (False, True) if (index + repeat) % 2 == 0 else (True, False)
                for flag in order:
                    rows.append(await one_turn(arms[flag], flag, index, repeat, frames, quiet, turns))
    finally:
        logging.getLogger("onmysayso_voice.transport").removeHandler(turns)
        for arm in arms.values():
            arm["transport"].end()
            await asyncio.wait_for(arm["task"], 30)
            await arm["brain"].brain.close()
        proc.stop()
    return summarize(rows, args)


async def one_turn(arm: dict[str, Any], flag: bool, index: int, repeat: int, frames: list[bytes], quiet: list[bytes],
                   turns: TurnLog) -> dict[str, Any]:
    transport: PacedTransport = arm["transport"]
    before, texts, stops = len(turns.turns), arm["tts"].calls, len(transport.stops)
    started = perf()
    sequence = [*frames, *[quiet[i % len(quiet)] for i in range(int(2000 / FRAME_MS))]]  # question, then 2 s of quiet
    for n, frame in enumerate(sequence):
        if (delay := started + n * FRAME_MS / 1000 - perf()) > 0:
            await asyncio.sleep(delay)
        transport.push(frame, started + n * FRAME_MS / 1000)
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if len(turns.turns) > before and not arm["core"].playing and not transport.reply_open:
            break
        await asyncio.sleep(0.05)
    await asyncio.sleep(0.5)  # the guard after a reply
    new = turns.turns[before:]
    turn = new[-1] if new else {"outcome": "none", "timestamps_ms": {}}
    ts = turn["timestamps_ms"]
    return {"stream": flag, "question": index, "repeat": repeat, "outcome": turn["outcome"],
            "first_audio_ms": ts.get("tts_first_audio"), "brain_end_ms": ts.get("brain_end"), "stt_end_ms": ts.get("stt_end"),
            "playout_end_ms": ts.get("playout_end"), "tts_calls": arm["tts"].calls - texts,
            "reply_words": arm["brain"].words[-1] if arm["brain"].words else None,
            "cut": len(transport.stops) - stops}


def stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return {"n": len(values), "median": round(statistics.median(values), 1), "mean": round(statistics.fmean(values), 1),
            "p90": round(ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))], 1), "min": round(ordered[0], 1),
            "max": round(ordered[-1], 1)}


def summarize(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    good = [r for r in rows if r["outcome"] == "heard" and r["first_audio_ms"] is not None]
    out: dict[str, Any] = {"evidence": "TESTS ONLY: real core, real local model, real Wyoming STT and TTS; in-memory transport",
                           "model": args.model, "turns": len(rows), "usable_turns": len(good),
                           "hang_ms_included": "end of speech to first audio INCLUDES the 600 ms silence hang"}
    for flag, name in ((False, "off"), (True, "on")):
        mine = [r for r in good if r["stream"] is flag]
        out[name] = {"first_audio_ms": stats([r["first_audio_ms"] for r in mine]),
                     "brain_end_ms": stats([r["brain_end_ms"] for r in mine]),
                     "reply_words": stats([float(r["reply_words"]) for r in mine if r["reply_words"] is not None]),
                     "two_tts_calls": sum(1 for r in mine if r["tts_calls"] >= 2), "single_tts_call": sum(1 for r in mine if r["tts_calls"] == 1)}
    paired = []
    for q in range(len(QUESTIONS)):
        for rep in range(args.repeats):
            pair = {r["stream"]: r for r in good if r["question"] == q and r["repeat"] == rep}
            if len(pair) == 2:
                paired.append(pair[True]["first_audio_ms"] - pair[False]["first_audio_ms"])
    out["paired_on_minus_off_first_audio_ms"] = stats(paired)
    out["rows"] = [{k: v for k, v in r.items()} for r in rows]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--site-config", required=True, type=Path)
    parser.add_argument("--model-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-key-env")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 10:
        parser.error("use 1 to 10 repeats")
    with tempfile.TemporaryDirectory(prefix="onmysayso-stream-latency-") as tmp:
        report = asyncio.run(run(args, Path(tmp)))
    text = json.dumps(report, indent=1) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        args.output.write_text(text)
        args.output.chmod(0o600)
    summary = {k: report[k] for k in ("usable_turns", "off", "on", "paired_on_minus_off_first_audio_ms")}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
