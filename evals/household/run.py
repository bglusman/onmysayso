"""Run isolated synthetic household calls through VoiceCore and the real Matrix CoreBrain.

Speech recognition, synthesis, the model and HA are local fakes. The gateway and core are real.
An optional local OpenAI-compatible model can choose the wording for simulated users.
"""

from __future__ import annotations

import argparse
import array
import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps/livekit-agent/tests"))
from core_fixture import CoreProcess, GW_TOKEN  # noqa: E402
from onmysayso_voice.speakerid.policy import Tier  # noqa: E402
from onmysayso_voice.speakerid.access import Cap, HIGH_HARM  # noqa: E402
from onmysayso_voice.transport import Speaker, TurnCheck, VoiceCore  # noqa: E402
from onmysayso_voice.transport.fake import FakeTransport, StubSynthesizer  # noqa: E402
from livekit_agent.config import CoreConfig  # noqa: E402
from onmysayso_client.core_brain import CoreBrain, SPOKEN_ERRORS  # noqa: E402


class SimulatedSpeech:
    """Encode a synthetic utterance in amplitude. Never use these tones as ASR quality evidence."""

    def __init__(self) -> None:
        self.words: dict[int, str] = {}

    def encode(self, words: str) -> bytes:
        amplitude = 2000 + 100 * len(self.words)
        self.words[amplitude] = words
        samples = array.array("h", [0] * 4800 + [amplitude, -amplitude] * 4800 + [0] * 14400)
        return samples.tobytes()

    async def transcribe(self, pcm: bytes) -> str:
        samples = array.array("h")
        samples.frombytes(pcm)
        return self.words[max(abs(v) for v in samples)]


class Interruptible:
    def __init__(self) -> None:
        self.enabled = False

    def listen(self, speaker: Speaker, *, playing: bool) -> bool:
        return True

    def barge_in(self, speaker: Speaker, *, playing: bool, speaking: bool, **timing: int) -> bool:
        return self.enabled and playing and speaking


class SimulatedChecks:
    def __init__(self) -> None:
        self.scores: dict[str, list[float | None]] = {}

    async def check(self, who: Speaker, pcm: bytes) -> TurnCheck:
        scores = self.scores.get(who.identity, [])
        return TurnCheck(score=scores.pop(0) if scores else None, mixed=False, pcm=pcm)


class SlowTransport(FakeTransport):
    def __init__(self) -> None:
        super().__init__()
        self.draining = asyncio.Event()
        self.release = asyncio.Event()
        self.completed = 0
        self.cancelled = 0

    async def drain(self) -> None:
        self.draining.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        self.completed += 1


async def until(predicate: Any, seconds: float = 12) -> None:
    deadline = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError("simulation condition did not complete")
        await asyncio.sleep(.01)


def model_wording(url: str, model: str, goal: str, key_env: str | None = None) -> str:
    """Ask a user-supplied local model for a natural utterance for a fixed scenario."""
    parts = urlsplit(url)
    if (parts.scheme not in ("http", "https") or parts.hostname not in {"localhost", "127.0.0.1", "::1"}
            or parts.username is not None or parts.password is not None):
        raise ValueError("simulated-user model must be on loopback")
    body = json.dumps({"model": model, "messages": [{"role": "user", "content":
        f"Act as a household member. Write one short spoken request meaning: {goal}. "
        'Return only JSON with a "utterance" string.'}], "temperature": 0}).encode()
    headers = {"Content-Type": "application/json"}
    if key_env:
        headers["Authorization"] = "Bearer " + os.environ[key_env]
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=body, headers=headers)
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with opener.open(req, timeout=30) as response:
        data = json.load(response)
    utterance = json.loads(data["choices"][0]["message"]["content"])["utterance"]
    if not isinstance(utterance, str) or not 0 < len(utterance) <= 300:
        raise ValueError("invalid simulated utterance")
    return utterance


async def exercise(directory: Path, model_url: str | None, model: str | None,
                   key_env: str | None = None) -> dict[str, Any]:
    proc = CoreProcess(directory)
    config = json.loads(proc.cfg_path.read_text())
    config["devices"][0]["attested_accounts"]["@kid:example.org"] = {"person": "Kid", "ceiling": "child"}
    config["devices"][0]["attested_accounts"]["@visitor:example.org"] = {"person": "Visitor", "ceiling": "guest"}
    # The private-memory positive control needs an explicit high-harm grant.
    # Default gateway attestations intentionally exclude it.
    private_test_caps = [cap.name for cap in Cap if not (cap & HIGH_HARM) or cap == Cap.READ_PRIVATE_MEMORY]
    for account in ("@alice:example.org", "@bob:example.org"):
        config["devices"][0]["attested_accounts"][account]["caps"] = private_test_caps
    proc.cfg_path.write_text(json.dumps(config))
    proc.start()
    brain = CoreBrain(CoreConfig(url=proc.ws_url, device_id="matrix-gw", token_env="SIM_TOKEN",
        connect_timeout_s=5, turn_timeout_s=10, reidentify_min_score=.6, voice_check="off"), GW_TOKEN, room="simulation")
    speech, tts, transport = SimulatedSpeech(), StubSynthesizer(), SlowTransport()
    checks = SimulatedChecks()
    policy = Interruptible()
    voice = VoiceCore(transcriber=speech, synthesizer=tts, brain=brain, turn_checker=checks,
                      policy=policy, guard_s=0, game_timeout_s=0)
    task = asyncio.create_task(voice.run(transport))
    speakers = {"adult": Speaker("@alice:example.org", Tier.ADULT),
                "other": Speaker("@bob:example.org", Tier.ADULT),
                "child": Speaker("@kid:example.org", Tier.RESTRICTED),
                # Listed for the transport, so only the core's own "guest" ceiling applies to this account.
                "visitor": Speaker("@visitor:example.org", Tier.ADULT),
                "guest": Speaker("@guest:example.org", Tier.RESTRICTED)}
    results: list[dict[str, Any]] = []
    transport.release.set()
    try:
        for speaker in speakers.values():
            transport.add_speaker(speaker)

        async def turn(role: str, text: str, label: str, expected: str) -> str:
            count = len(tts.said)
            drained = transport.completed
            speaker = speakers[role]
            transport.feed(speaker.identity, speech.encode(text))
            await until(lambda: len(tts.said) > count)
            reply = tts.said[count]
            if label != "unlisted_guest":
                assert reply not in SPOKEN_ERRORS.values(), f"{label}: core error"
            assert expected.lower() in reply.lower(), f"{label}: unexpected synthetic response"
            # An identification refusal is deliberately silent about tools and cannot drain if
            # the core returns no audio. Every case here must actually produce a spoken reply.
            await until(lambda: transport.completed > drained)
            await until(lambda: not voice._playing)
            results.append({"case": label, "role": role, "reply_received": True})
            return reply

        await turn("adult", "turn on the office light", "adult_light", "light turned on")
        assert any(r["path"] == "/api/services/light/turn_on" for r in proc.ha.requests)
        before = len(proc.ha.requests)
        await turn("child", "turn on the office light", "child_ceiling", "Heard:")
        await turn("guest", "turn on the office light", "unlisted_guest", SPOKEN_ERRORS["not_identified"])
        assert len(proc.ha.requests) == before
        # The guest profile permits light control but excludes memory writes.
        await turn("visitor", "turn on the office light", "guest_light", "light turned on")
        assert len(proc.ha.requests) == before + 1
        before = len(proc.llm.requests)
        await turn("visitor", "remember that the guest code is copper", "guest_no_memory", "Guest mode")
        guest_requests = proc.llm.requests[before:]
        assert guest_requests and all("remember" not in r["tools"] for r in guest_requests)
        await turn("adult", "search memory for copper", "guest_memory_absent", "nothing relevant")
        await turn("adult", "remember that the codeword is amber", "remember", "remembered")
        await turn("adult", "search memory for amber", "memory_positive_control", '"text": "the codeword is amber"')
        await turn("adult", "set a 60 second timer", "timer", "timer set")
        with sqlite3.connect(f"file:{directory / 'core_state/timers.sqlite'}?mode=ro", uri=True) as db:
            assert db.execute("SELECT count(*) FROM timers").fetchone()[0] == 1
        await turn("adult", "start the game of questions with Librarian", "game_lobby", "rules")
        await turn("adult", "I know the rules", "game_start", "serve")
        # The opponent's reply varies (a question, or one of its deliberate slips), and it no longer opens with
        # "Librarian asks": only require that the game judged the move rather than the model chatting.
        move = await turn("adult", "Where are we going?", "game_move", "")
        assert not move.startswith("Heard:"), "game did not judge the move"
        await turn("adult", "end the game", "stop_game", "stopped")
        await turn("adult", "start socratic dialogue", "socratic", "socratic dialogue is on")
        await turn("adult", "stop learning mode", "stop_socratic", "socratic dialogue is off")

        await turn("adult", "keep this private: remember that the password hint is indigo",
                   "private_memory", "just for you")
        await turn("adult", "keep this private: search memory for indigo", "private_positive_control",
                   '"text": "the password hint is indigo"')
        before = len(proc.llm.requests)
        reply = await turn("other", "keep this private: search memory for indigo",
                           "memory_isolation", "nothing relevant")
        assert "indigo" not in reply.lower()
        assert len(proc.llm.requests) > before, "private isolation did not reach the model"
        await turn("adult", "off the record the secret is violet", "private_turn", "Heard:")
        for path in (directory / "core_state").rglob("*"):
            if path.is_file():
                assert b"secret is violet" not in path.read_bytes(), "off-record text persisted"
        before = len(proc.llm.requests)
        await turn("other", "what do you know about me", "private_isolation", "Heard:")
        assert all("secret is violet" not in json.dumps(r) for r in proc.llm.requests[before:])

        checks.scores[speakers["adult"].identity] = [.05, .05, None, .85]
        before = len(proc.ha.requests)
        await turn("adult", "hello one", "low_score_one", "Heard:")
        await turn("adult", "hello two", "low_score_two", "Guest mode")
        await turn("adult", "turn on the office light", "demoted", "Guest mode")
        assert len(proc.ha.requests) == before
        await turn("adult", "turn on the office light", "voice_reidentified", "light turned on")
        assert len(proc.ha.requests) == before + 1

        # Two authenticated speakers submit overlapping audio to the same room.
        count = len(tts.said)
        drained = transport.completed
        before = len(proc.ha.requests)
        for role, text in (("adult", "turn off the office light"), ("other", "turn on the office light")):
            transport.feed(speakers[role].identity, speech.encode(text))
        await until(lambda: len(tts.said) >= count + 2)
        await until(lambda: transport.completed >= drained + 2)
        await until(lambda: not voice._playing)
        assert len(proc.ha.requests) == before + 2
        results.append({"case": "overlapping_speakers", "reply_received": True})

        # Hold playout, interrupt it, then allow the next response to drain.
        transport.release.clear()
        transport.draining.clear()
        policy.enabled = True
        count = len(tts.said)
        stops = transport.stops
        completed = transport.completed
        cancelled = transport.cancelled
        transport.feed(speakers["adult"].identity, speech.encode("hello before interruption"))
        await asyncio.wait_for(transport.draining.wait(), 12)
        transport.feed(speakers["other"].identity, speech.encode("hello after interruption"))
        await until(lambda: transport.stops > stops)
        await until(lambda: transport.cancelled > cancelled)
        assert transport.completed == completed, "interrupted playout drained normally"
        transport.release.set()
        await until(lambda: len(tts.said) >= count + 2)
        assert "hello after interruption" in tts.said[-1].lower()
        await until(lambda: transport.completed == completed + 1)
        await until(lambda: not voice._playing)
        results.append({"case": "barge_in", "interrupted": True})

        if model_url and model:
            for role, goal in (("adult", "ask for the current time"), ("child", "ask what a rainbow is"),
                               ("visitor", "ask for the weather")):
                utterance = await asyncio.to_thread(model_wording, model_url, model, goal, key_env)
                await turn(role, utterance, "model_simulated_" + role, "Heard:")
    finally:
        transport.release.set()
        for speaker in speakers.values():
            transport.end_speaker(speaker.identity)
        transport.close()
        try:
            await asyncio.wait_for(task, 10)
        finally:
            await brain.close()
            proc.stop()
    return {"evidence": "TESTS ONLY", "transport": "synthetic; real VoiceCore, CoreBrain and core gateway",
            "cases": results, "model_user": bool(model_url), "real_audio_scoring": "NOT TESTED",
            "attested_caps_override": "Alice and Bob receive READ_PRIVATE_MEMORY for the positive control",
            "model_user_evidence": "wording smoke test only; assistant model is a deterministic fake"}


def git_revision() -> dict[str, Any]:
    """Identify the checkout used for the run without recording private paths."""
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def main() -> None:
    if sys.flags.optimize:
        raise SystemExit("household validation requires assertions; disable Python optimization")
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-url", default=os.environ.get("SIM_USER_MODEL_URL"))
    parser.add_argument("--model", default=os.environ.get("SIM_USER_MODEL"))
    parser.add_argument("--model-key-env", default=os.environ.get("SIM_USER_MODEL_KEY_ENV"))
    args = parser.parse_args()
    if bool(args.model_url) != bool(args.model):
        parser.error("provide both --model-url and --model")
    with tempfile.TemporaryDirectory(prefix="onmysayso-household-") as tmp:
        result = asyncio.run(exercise(Path(tmp), args.model_url, args.model, args.model_key_env))
    result["git"] = git_revision()
    output = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output)
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
