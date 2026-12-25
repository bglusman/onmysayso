"""Exercise a local Questions game through real synthesis, recognition and the core.

The Matrix transport is in memory. No real call or Home Assistant actions are made.
Optional owner recordings stay local and are never included in the report.
"""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import json
import os
from pathlib import Path
import tempfile
import tomllib
import wave
from urllib.parse import urlsplit

import numpy as np

from evals.household.run import CoreProcess, GW_TOKEN, model_wording, until
from onmysayso_voice.speakerid.policy import Tier
from onmysayso_voice.transport import Speaker, VoiceCore
from onmysayso_voice.transport.fake import FakeTransport
from onmysayso_voice.transport.segment import Segmenter, EnergyVad
from livekit_agent.config import CoreConfig
from onmysayso_client.core_brain import CoreBrain, SPOKEN_ERRORS
from livekit_agent.wyoming_stt import WyomingSTT
from livekit_agent.wyoming_tts import WyomingTTS


def resample(pcm: bytes, rate: int) -> bytes:
    samples = np.frombuffer(pcm, dtype="<i2")
    if rate == 16000 or not len(samples):
        return pcm
    n = round(len(samples) * 16000 / rate)
    return np.interp(np.arange(n) * rate / 16000, np.arange(len(samples)), samples).astype("<i2").tobytes()


def owner_sample(root: Path, roster: Path) -> bytes | None:
    """Select only an unambiguously mapped owner's microphone track. Never return file metadata."""
    people = tomllib.loads(roster.read_text()).get("people", {})
    if len(people) != 1:
        raise ValueError("owner roster must contain exactly one person")
    accounts = set(next(iter(people.values())).get("matrix", []))
    for events in sorted(root.glob("*/events.jsonl"), reverse=True):
        for line in events.read_text().splitlines():
            event = json.loads(line)
            if event.get("event") != "microphone_start" or event.get("identity") not in accounts:
                continue
            filename = event.get("file", "")
            if not filename or Path(filename).name != filename:
                continue
            with wave.open(str(events.parent / filename), "rb") as audio:
                if audio.getnchannels() != 1 or audio.getsampwidth() != 2:
                    continue
                pcm = resample(audio.readframes(min(audio.getnframes(), audio.getframerate() * 120)),
                               audio.getframerate())
            segmenter = Segmenter(EnergyVad())
            for start in range(0, len(pcm), 960):
                segments = segmenter.push(pcm[start:start + 960])
                if segments:
                    return segments[0]
            if (last := segmenter.flush()) is not None:
                return last
    return None


class RecordingSTT:
    def __init__(self, stt: WyomingSTT) -> None:
        self.stt = stt
        self.transcripts: list[str] = []

    async def transcribe(self, pcm: bytes) -> str:
        text = await self.stt.transcribe(pcm)
        self.transcripts.append(text)
        return text


class RecordingBrain:
    accepts_check = True

    def __init__(self, brain: CoreBrain) -> None:
        self.brain = brain
        self.replies: list[str] = []

    async def reply(self, text, history, access, *, check=None):
        reply = await self.brain.reply(text, history, access, check=check)
        self.replies.append(reply)
        return reply

    def last_turn_ref(self, identity):
        return self.brain.last_turn_ref(identity)

    async def game_timeout(self, identity):
        return await self.brain.game_timeout(identity)

    async def late_check(self, turn_ref, check):
        await self.brain.late_check(turn_ref, check)

    async def speaker_left(self, identity):
        await self.brain.speaker_left(identity)

    async def close(self):
        await self.brain.close()


class RecordingTTS:
    def __init__(self, tts: WyomingTTS) -> None:
        self.tts = tts
        self.sample_rate = tts.sample_rate
        self.texts: list[str] = []

    async def synthesize_pcm(self, text: str):
        self.texts.append(text)
        async for chunk in self.tts.synthesize_pcm(text):
            yield chunk


async def run(args: argparse.Namespace, directory: Path) -> dict:
    site = tomllib.loads(args.site_config.read_text())
    for key in ("stt", "tts"):
        address = ipaddress.ip_address(site[key]["host"])
        if not (address.is_private or address.is_loopback):
            raise ValueError("speech services must be local")
    url = urlsplit(args.model_url)
    if url.hostname not in ("127.0.0.1", "localhost", "::1") or url.username or url.password:
        raise ValueError("model must be on loopback")
    if args.model_key_env and not os.environ.get(args.model_key_env):
        raise ValueError("model credential environment variable is unavailable")
    stt = WyomingSTT(site["stt"]["host"], site["stt"]["port"], language=site["stt"].get("language", "en"),
                     timeout=90)
    tts = WyomingTTS(site["tts"]["host"], site["tts"]["port"], voice=site["tts"].get("voice") or None,
                     sample_rate=site["tts"]["sample_rate"], timeout=90)
    proc = CoreProcess(directory)
    config = json.loads(proc.cfg_path.read_text())
    config["llm"] = {"url": args.model_url, "model": args.model}
    if args.model_key_env:
        config["llm"]["api_key_env"] = args.model_key_env
    config.pop("hosted", None)
    config["turn_deadline_s"] = 90
    proc.cfg_path.write_text(json.dumps(config))
    proc.start()
    brain = CoreBrain(CoreConfig(url=proc.ws_url, device_id="matrix-gw", token_env="SIM_TOKEN",
                                connect_timeout_s=5, turn_timeout_s=100, voice_check="off"), GW_TOKEN, room="simulation")
    transport = FakeTransport()
    output = RecordingTTS(tts)
    recognition, responses = RecordingSTT(stt), RecordingBrain(brain)
    voice = VoiceCore(transcriber=recognition, synthesizer=output, brain=responses, guard_s=0, game_timeout_s=0)
    speaker = Speaker("@alice:example.org", Tier.ADULT)
    transport.add_speaker(speaker)
    task = asyncio.create_task(voice.run(transport))
    results = []

    async def turn(pcm: bytes, label: str) -> str:
        count, drains, played = len(output.texts), transport.drains, len(transport.played)
        reply_count, stt_count = len(responses.replies), len(recognition.transcripts)
        transport.feed(speaker.identity, bytes(4800) + pcm + bytes(24000))
        try:
            await until(lambda: transport.drains > drains and len(output.texts) > count, seconds=120)
        except TimeoutError as exc:
            detail = (f"{label}: recognized={len(recognition.transcripts) > stt_count}, "
                      f"brain_replied={len(responses.replies) > reply_count}, "
                      f"reply_chars={len(responses.replies[-1]) if len(responses.replies) > reply_count else 0}")
            raise RuntimeError(detail) from exc
        await until(lambda: not voice.playing, seconds=120)
        reply_pcm = b"".join(resample(chunk, rate) for chunk, rate in transport.played[played:])
        heard = await stt.transcribe(reply_pcm)
        if not heard:
            raise RuntimeError("assistant audio was not transcribed")
        spoken = responses.replies[-1] if len(responses.replies) > reply_count else ""
        if not spoken or spoken in SPOKEN_ERRORS.values():
            raise RuntimeError(f"{label}: core did not complete the turn")
        if label == "invitation" and "hesitation" not in spoken.lower():
            raise RuntimeError("invitation did not start the game")
        if label == "stop" and "stopped" not in spoken.lower():
            raise RuntimeError("game did not stop")
        results.append({"case": label, "audio_reply": True, "recognition_nonempty": True,
                        "core_error": spoken in SPOKEN_ERRORS.values(),
                        "fault_announced": "fault" in spoken.lower() or "point to" in spoken.lower()})
        if not label.startswith("owner_"):
            results[-1]["recognized_input"] = " ".join(t for t in recognition.transcripts[stt_count:] if t)
            results[-1]["assistant_text"] = spoken
            results[-1]["assistant_audio_transcript"] = heard
        return heard

    async def synth(text: str) -> bytes:
        chunks = [chunk async for chunk in tts.synthesize_pcm(text)]
        return resample(b"".join(chunks), tts.sample_rate)

    try:
        previous = await turn(await synth("Would you like to play a game of questions?"), "invitation")
        for index in range(args.rounds):
            for _attempt in range(3):
                utterance = await asyncio.to_thread(
                    model_wording, args.model_url, args.model,
                    "the actual next spoken line, a single short question ending in a question mark, "
                    "in a game of questions. Reply directly to this line without explaining the game: " + previous,
                    args.model_key_env,
                )
                if utterance.rstrip().endswith("?"):
                    break
            else:
                raise RuntimeError("simulated user did not generate a question")
            previous = await turn(await synth(utterance), f"round_{index + 1}")
            results[-1]["simulated_question"] = utterance
        await turn(await synth("End the game"), "stop")
        if args.owner_audio_root and args.owner_roster:
            sample = owner_sample(args.owner_audio_root, args.owner_roster)
            if sample is None:
                results.append({"case": "owner_audio", "available": False})
            else:
                await turn(sample, "owner_audio")
    finally:
        transport.end_speaker(speaker.identity)
        transport.close()
        try:
            await asyncio.wait_for(task, 10)
        finally:
            await brain.close()
            proc.stop()
    return {"evidence": "TESTS ONLY", "speech": "real Wyoming TTS and STT, including assistant audio round trip",
            "brain": "real local model and Python core via CoreBrain", "transport": "in-memory, not Matrix network",
            "speaker_identity": "synthetic account; voice verification disabled",
            "hesitation_timeout": "NOT TESTED (disabled)", "cases": results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--site-config", required=True, type=Path)
    parser.add_argument("--model-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-key-env")
    parser.add_argument("--owner-audio-root", type=Path)
    parser.add_argument("--owner-roster", type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.owner_audio_root) != bool(args.owner_roster) or not 1 <= args.rounds <= 12:
        parser.error("provide both owner audio options and use 1–12 rounds")
    with tempfile.TemporaryDirectory(prefix="onmysayso-voice-games-") as tmp:
        report = asyncio.run(run(args, Path(tmp)))
    output = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        args.output.write_text(output)
        args.output.chmod(0o600)
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
