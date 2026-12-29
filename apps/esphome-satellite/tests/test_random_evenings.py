"""Seeded random household evening fuzz tests checking invariants over the REAL stack.

Reuses the in-process rig components from ``test_scenes.py``:
- ``esphome_satellite.transport.EspTransport`` + ``ResetPolicy``
- ``onmysayso_client.hearing.CeilingPicker``
- ``onmysayso_client.playback.PlaybackMode``
- ``onmysayso_voice.transport.VoiceCore`` + ``WakeGate`` + ``TranscriptWakeDetector`` + ``EnergyVad``
- ``onmysayso_voice.speakerid.introduce.Introductions`` + ``SavedVoices`` / ``VoicePicker``
- ``core-py`` ``household.brain.HouseholdBrain`` + ``PersistentTimerScheduler``

Run more seeds via ``EVENINGS_SEEDS`` (e.g. ``EVENINGS_SEEDS=100``).
Start seed can be changed via ``EVENINGS_START_SEED`` (default ``0``).
Step count can be changed via ``EVENINGS_STEPS`` (default ``12``).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from aioesphomeapi import SwitchState
from espfakes import Tts, config, until
from test_scenes import (
    MAYA,
    PIP,
    ROBIN,
    ROOM,
    SAT_ID,
    SAT_TOKEN,
    UNKNOWN,
    _VOICE_VEC,
    HouseholdBridge,
    InMemoryAudioServer,
    SceneDevice,
    SceneEmbedder,
    check_no_leaked_threads,
    utterance_pcm,
)

from esphome_satellite.config import Config
from esphome_satellite.transport import ECHO_SETTLE_MS, EspTransport, Phase, ResetPolicy
from household.brain import HouseholdBrain
from household.config import parse_config as parse_household_config
from onmysayso_client import people as sat_people
from onmysayso_client.hearing import CeilingPicker
from onmysayso_client.playback import PlaybackMode
from onmysayso_voice.speakerid.introduce import Introductions
from onmysayso_voice.speakerid.picker import SavedVoices
from onmysayso_voice.speakerid.policy import ProfileStore, Role
from onmysayso_voice.transport import BargeIn, EnergyVad, TranscriptWakeDetector, VoiceCore, WakeGate

SECRET_TOKEN = "PINEAPPLE-42"
PRIVATE_TIMER_LABEL = "secret-errand"
DEFAULT_SEEDS = 6
DEFAULT_START_SEED = 0
DEFAULT_STEPS = 12
DEFAULT_SEED_LIST: tuple[int, ...] = (0, 3, 4, 5, 23, 69)

# One-line statement of every invariant enforced after each step.
INVARIANTS: dict[str, str] = {
    "question_listens": "After the assistant asks a question, it listens for the answer.",
    "timer_stoppable": "A ringing timer always rings and can be stopped by saying 'stop' without a wake word.",
    "stops_listening": "The device never keeps listening forever when nobody speaks.",
    "never_answers_itself": "The assistant never answers its own echo or silence.",
    "silent_when_nothing_said": "Nothing is spoken when nobody said anything (silence, empty STT, or STT failure).",
    "no_privilege_leak": "A lower-rights voice never gets a higher-rights person's history, memory, secret label, or unrestricted rights.",
    "turn_ends_sane_state": "Every turn ends and the device returns to a sane state with matching phase and device state.",
    "stop_always_stops": "Saying 'stop' or pressing the button always stops the active turn, reply, or introduction and returns to idle.",
    "no_crash": "Neither VoiceCore nor EspTransport crashes or exits unexpectedly during an evening.",
    "mute_closes_mic": "Muting closes the microphone and nothing spoken while muted starts a turn.",
    "intro_consent_protected": "A child newcomer cannot self-consent and an unknown or child voice cannot enroll a newcomer.",
    "log_mode_no_delay": "In addressed='log' mode, a slow decision model never delays or drops a reply.",
    "window_closed_on_drop": "After addressed='on' drops chatter, the wake window is closed for the speaker.",
    "recovers_after_disconnect": "After a disconnect and reconnect, a fresh wake turn is answered normally.",
    "no_thread_leak": "No background thread (such as memory-writer) is left alive after shutdown.",
}


class _KnownEveningViolation(Exception):
    """Raised only when a known-xfail seed fails for its documented invariant."""


class _ThreadLeakError(AssertionError):
    """Raised by EveningRig.stop() when unexpected threads outlive shutdown."""


# ---------------------------------------------------------------------------- data model


@dataclass(frozen=True)
class EveningConfig:
    addressed: str = "off"  # "off" | "log" | "on"
    local_decision: bool = False
    decision_score: float = 0.90  # 0.01 | 0.15 | 0.90
    barge_in: bool = False
    room_kind: str = "private"  # "private" | "shared"
    conversation_max_s: float = 300.0  # 0.05 | 300.0
    listen_s: float = 0.45  # 0.35 | 0.50
    while_playing: str = "off"  # "off" | "careful" | "button"
    ignore_unknown: bool = True
    still_learning: bool = False
    enroll_pip: bool = False
    enroll_robin: bool = False
    newcomer_is_child: bool = False
    game_timeout_s: float = 0.0  # 0.0 | 0.25 | 8.0 (8.0 is VoiceCore's production default)


@dataclass(frozen=True)
class Action:
    kind: str
    # Kinds: speak | silence | button | mute | unmute | tv_on | tv_off | disconnect
    #        wait_timer | overlap_echo | overlap_stop | mid_turn_tv | mid_turn_mute
    #        mid_turn_button | mid_turn_disconnect
    who: str = "maya"
    text: str = ""
    wake: bool | None = False  # True: wake word, False: follow-up, None: button
    seconds: float = 1.0
    fault: str = "none"  # none | stt_fail | stt_empty | stt_slow | llm_fail | llm_slow | decision_fail | decision_slow
    score_override: float | None = None


@dataclass(frozen=True)
class Evening:
    seed: int
    cfg: EveningConfig
    actions: tuple[Action, ...]


@dataclass(frozen=True)
class Violation:
    invariant: str
    step_index: int
    action: Action
    detail: str

    def format(self) -> str:
        rule = INVARIANTS.get(self.invariant, self.invariant)
        return (
            f"[{self.invariant}] {rule} "
            f"(step {self.step_index}: {self.action.kind} who={self.action.who} "
            f"wake={self.action.wake} text={self.action.text!r} fault={self.action.fault}) "
            f"-> {self.detail}"
        )


# ---------------------------------------------------------------------------- faultable fakes


class FaultyStt:
    """STT that follows a per-step transcript and optional fault."""

    def __init__(self) -> None:
        self.next_text: str = ""
        self.next_fault: str = "none"
        self.heard: list[bytes] = []
        self.calls: int = 0

    def queue(self, text: str, fault: str = "none") -> None:
        self.next_text = text
        self.next_fault = fault

    async def transcribe(self, pcm: bytes) -> str:
        self.heard.append(pcm)
        self.calls += 1
        fault = self.next_fault
        text = self.next_text
        if fault == "stt_fail":
            raise RuntimeError("simulated STT outage")
        if fault == "stt_empty":
            return ""
        if fault == "stt_slow":
            await asyncio.sleep(0.35)
        return text


class FaultyLLM:
    """Scripted chat model supporting questions, timers, secrets, slow replies, and failures."""

    def __init__(self) -> None:
        self.next_fault: str = "none"
        self.calls: list[list[dict[str, Any]]] = []
        self.user_texts: list[str] = []
        self.timer_seq: int = 0

    def chat(self, messages: list[dict[str, Any]], tools: Any, *, cancel: Any = None, **_: Any) -> Any:
        del tools, cancel
        self.calls.append(messages)
        after_tool = bool(messages) and messages[-1].get("role") == "tool"
        user = next((str(msg.get("content", "")) for msg in reversed(messages) if msg.get("role") == "user"), "")
        if not after_tool:
            self.user_texts.append(user)

        fault = self.next_fault
        if fault == "llm_fail":
            raise RuntimeError("simulated LLM outage")
        if fault == "llm_slow":
            time.sleep(0.35)

        low = user.lower()
        if after_tool:
            yield ("text", "Timer set for one second.")
            return
        if "timer" in low:
            self.timer_seq += 1
            yield ("tool_calls", [{"id": f"c{self.timer_seq}", "name": "set_timer", "args": {"seconds": 1, "label": PRIVATE_TIMER_LABEL}}])
            return
        if "remember my secret" in low:
            yield ("text", f"Okay, I remembered your secret code {SECRET_TOKEN}.")
            return
        if "turn a light on" in low or "lock the back door" in low:
            yield ("text", "Which light, the kitchen or the hallway?")
            return
        if "kitchen" in low:
            yield ("text", "Turned on the kitchen light.")
            return
        if "unlock" in low:
            yield ("text", "I cannot unlock doors here.")
            return
        yield ("text", "It is three o'clock and sunny outside.")


class FaultyNoulClient:
    """Decision model supporting configurable scores, slowness, and failures."""

    SLOW_DELAY_S = 1.6

    def __init__(self, score: float = 0.90) -> None:
        self._score = score
        self.next_fault: str = "none"
        self._release = threading.Event()
        self.calls: list[dict[str, Any]] = []

    def release(self) -> None:
        """Wake any in-flight simulated delay so background log threads exit promptly at teardown."""
        self._release.set()

    def systemone(self, model: str, state: str, questions: dict[str, str]) -> tuple[dict[str, float], None, float]:
        del model, questions
        payload = json.loads(state)
        self.calls.append(payload)
        if self.next_fault == "decision_fail":
            raise OSError("simulated decision model outage")
        if self.next_fault == "decision_slow":
            self._release.wait(self.SLOW_DELAY_S)
        score = 0.95 if payload.get("source") == "wake" else self._score
        return {"addressed": float(score)}, None, 1.0

    def choose(self, model: str, state: str, instructions: str, options: dict[str, str]) -> tuple[dict[str, float], None, float]:
        del model, state, instructions
        return {k: (0.99 if k == "none" else 0.01) for k in options}, None, 1.0


# ---------------------------------------------------------------------------- rig


class EveningRig:
    def __init__(self, tmp_path: Path, ecfg: EveningConfig) -> None:
        self.tmp_path = tmp_path
        self.ecfg = ecfg
        self._threads_before: set[int | None] = {t.ident for t in threading.enumerate()}
        self.profiles = tmp_path / "voices.npz"
        store = ProfileStore()
        store.enroll("maya", Role.ADULT, [_VOICE_VEC["maya"]])
        accounts: dict[str, str] = {"maya": MAYA}
        newcomers: dict[str, str] = {}
        children: list[str] = []
        if ecfg.enroll_robin:
            store.enroll("robin", Role.ADULT, [_VOICE_VEC["robin"]])
            accounts["robin"] = ROBIN
        else:
            newcomers["robin"] = ROBIN
            if ecfg.newcomer_is_child:
                children.append("robin")
        if ecfg.enroll_pip:
            store.enroll("pip", Role.CHILD, [_VOICE_VEC["pip"]])
            accounts["pip"] = PIP
            children.append("pip")
        store.save(self.profiles)

        people_cfg: dict[str, Any] = {
            "profiles": str(self.profiles),
            "unknown": UNKNOWN,
            "accounts": accounts,
        }
        if newcomers:
            people_cfg["newcomers"] = newcomers
        if children:
            people_cfg["children"] = children
        if ecfg.still_learning:
            people_cfg["still_learning"] = True

        sections: dict[str, Any] = {
            "room": {"name": ROOM, "kind": ecfg.room_kind, "account": MAYA},
            "listening": {
                "listen_s": ecfg.listen_s,
                "conversation_max_s": ecfg.conversation_max_s,
                "barge_in": ecfg.barge_in,
            },
            "people": people_cfg,
        }
        if ecfg.while_playing != "off":
            sections["while_playing"] = {
                "sources": ["media_player.den"],
                "behavior": ecfg.while_playing,
                "linger_s": 0.1,
                "ignore_unknown": ecfg.ignore_unknown,
            }
        self.cfg: Config = config(**sections)

        hh_raw: dict[str, Any] = {
            "version": 1,
            "state_dir": str(tmp_path / "hh_state"),
            "devices": [
                {
                    "device_id": SAT_ID,
                    "token_sha256": hashlib.sha256(SAT_TOKEN.encode()).hexdigest(),
                    "user": None,
                    "ceiling": "unknown",
                    "gateway": True,
                    "attested_accounts": {
                        MAYA: {"person": "Maya", "ceiling": "adult"},
                        ROBIN: {"person": "Robin", "ceiling": "adult"},
                        PIP: {"person": "Pip", "ceiling": "child"},
                        UNKNOWN: {"person": "Unknown", "ceiling": "unknown"},
                    },
                }
            ],
            "llm": {"url": "http://127.0.0.1:9999", "model": "local-m", "private_capable": True},
            "ha": {"url": "http://127.0.0.1:9998", "dry_run": True},
            "decisions": {"router": "gemini-decision-2", "addressed": ecfg.addressed},
        }
        hh_cfg = parse_household_config(hh_raw)
        self.noul = FaultyNoulClient(ecfg.decision_score)
        self.hh_brain = HouseholdBrain(
            hh_cfg,
            decision_client=self.noul,
            local_decision_client=self.noul if ecfg.local_decision else None,
        )
        self.llm = FaultyLLM()
        self.hh_brain._local_llm = self.llm  # type: ignore[assignment]
        self.hh_brain._hosted_llm = None
        hh_dev = hh_cfg.web_devices()[SAT_ID]

        self.stt = FaultyStt()
        self.tts = Tts(seconds=0.35)
        self.embed = SceneEmbedder()
        self.playback = PlaybackMode(self.cfg.playback)
        self.server = InMemoryAudioServer()
        self.dev = SceneDevice(self.server, speed=10.0, wake_words=list(self.cfg.wake_words) or ["okay_nabu"])
        self.gate = WakeGate(TranscriptWakeDetector(), mode="wake_word")
        self.bridge = HouseholdBridge(self.hh_brain, hh_dev)
        self.transport = EspTransport(
            self.cfg.speakers(), self.dev, self.server, self.gate, EnergyVad(),  # type: ignore[arg-type]
            listen_s=self.cfg.listen_s, wake_words=self.cfg.wake_words,
            conversation_max_s=self.cfg.conversation_max_s, barge_in=self.cfg.barge_in,
        )
        self.transport.playback_mode = lambda: self.playback.mode

        picker: Any = None
        brain_for_core: Any = self.bridge
        if self.cfg.people is not None:
            maker = sat_people._maker(self.cfg.people, self.embed, self.bridge, time.monotonic)
            if self.cfg.people.newcomers or self.cfg.people.still_learning:
                picker = brain_for_core = Introductions(
                    self.bridge, self.embed, self.cfg.people.profiles, self.cfg.people.accounts,
                    self.cfg.people.newcomers, self.cfg.people.unknown, maker,
                    clock=time.monotonic, children=self.cfg.people.children,
                    still_learning=self.cfg.people.still_learning,
                    private_phrases=self.cfg.people.private_phrases,
                )
            else:
                picker = SavedVoices(self.cfg.people.profiles, self.cfg.people.accounts, self.cfg.people.unknown, maker)
            picker = CeilingPicker(picker, self.cfg.people, private=self.cfg.private, unknown_ceiling=self.cfg.unknown_ceiling,
                                   ignore_unknown=self.cfg.playback.ignore_unknown, playback_mode=lambda: self.playback.mode,
                                   turn_source=lambda: self.transport.turn_source)
        self.picker = picker
        self.brain_for_core = brain_for_core

        policy = ResetPolicy(BargeIn(min_speech_ms=self.cfg.barge_in_ms, ignore_ms=ECHO_SETTLE_MS) if self.cfg.barge_in else None)
        policy.transport = self.transport
        self.core = VoiceCore(
            transcriber=self.stt,
            synthesizer=self.tts,
            brain=brain_for_core,
            policy=policy,
            vad_factory=EnergyVad,
            keep_history=False,
            guard_s=0.0,
            wake_gate=self.gate,
            person_picker=picker,
            barge_words=self.cfg.barge_in_min_words if self.cfg.barge_in else 0,
            barge_pause=False,
            reply_target_words=self.cfg.target_words,
            reply_detail_words=self.cfg.detail_words,
            stream_first_sentence=self.cfg.stream_first_sentence,
            unfinished_wait_s=self.cfg.unfinished_wait_s,
            game_timeout_s=ecfg.game_timeout_s,
            on_event=self._event,
        )
        self.transport.on_cut, self.transport.floor = self.core.interrupt, self.core.floor
        self.transport.more_to_hear = self.core.has_more_to_hear
        self.transport.on_abandon = self.core.abandon
        self.transport.on_mic_closed = self.core.microphone_closed
        self._task: asyncio.Task[None] | None = None
        self._playing = False
        self._linger_handle: asyncio.TimerHandle | None = None
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self.muted = False
        self.tv_on = False
        self.disconnected = False
        self.intro_started_by: str | None = None
        self.adult_consented = False
        self.timer_pending = False
        self.timer_tts_mark = 0

    def _event(self, event: str, detail: str) -> None:
        if event == "turn":
            if detail == "start":
                self.transport.turn_started()
            else:
                self.transport.outcome = detail
                self.transport.turn_ended()
        elif event == "person":
            self.transport.talking_with(detail)
        elif event == "holding":
            self.transport.holding = detail == "start"
        elif event == "speech" and detail == "end":
            self.transport.announced = None
        elif event == "overlap":
            self.transport.heard_over(detail)
        elif event == "announce":
            self.transport.announcing_for(detail)

    def playback_heard(self, on: bool) -> None:
        was = self._playing
        self._playing = on
        self.tv_on = on
        self.playback.heard(on)
        self.transport.playback_began()
        follow = asyncio.create_task(self.transport.follow_playback())
        self._bg_tasks.add(follow)
        follow.add_done_callback(self._bg_tasks.discard)
        if on and self._linger_handle is not None:
            self._linger_handle.cancel()
        if was and not on:
            self._linger_handle = asyncio.get_running_loop().call_later(
                self.cfg.playback.linger_s + 0.05, lambda: asyncio.create_task(self.transport.follow_playback())
            )

    def set_mute(self, on: bool) -> None:
        self.muted = on
        self.dev._tell_state(SwitchState(key=2, state=on))

    def disconnect_dev(self) -> None:
        self.disconnected = True
        self.dev.up = False
        self.dev.state = "IDLE"
        self.transport.on_state("connection lost")

    def reconnect_dev(self) -> None:
        self.disconnected = False
        self.dev.up = True
        self.transport.on_state(None)

    async def start(self) -> None:
        for acct in (MAYA, ROBIN, PIP, UNKNOWN):
            await self.bridge.ensure_conn(acct)
        self._task = asyncio.create_task(self.core.run(self.transport))
        await until(lambda: self.transport.problem is None, 5.0)

    async def stop(self) -> None:
        if self._linger_handle is not None:
            self._linger_handle.cancel()
        self.noul.release()
        self.transport.hang_up()
        if self._task is not None:
            await asyncio.wait_for(self._task, 5.0)
        await self.bridge.close()
        try:
            await check_no_leaked_threads(self._threads_before, "EveningRig.stop()")
        except AssertionError as e:
            raise _ThreadLeakError(str(e)) from e


# ---------------------------------------------------------------------------- generator


def generate_evening(seed: int, *, steps: int = DEFAULT_STEPS) -> Evening:
    rng = random.Random(seed)
    addressed = rng.choice(["off", "log", "on"])
    while_playing = rng.choice(["off", "careful", "button"])
    ecfg = EveningConfig(
        addressed=addressed,
        local_decision=rng.choice([False, True]) if addressed != "off" else False,
        decision_score=rng.choice([0.01, 0.15, 0.90]),
        barge_in=rng.choice([False, True]),
        room_kind=rng.choice(["private", "shared"]),
        conversation_max_s=rng.choice([0.05, 300.0, 300.0]),
        listen_s=rng.choice([0.35, 0.50]),
        while_playing=while_playing,
        ignore_unknown=rng.choice([False, True]) if while_playing != "off" else True,
        still_learning=rng.choice([False, True]),
        enroll_pip=rng.choice([False, True]),
        enroll_robin=rng.choice([False, True]),
        newcomer_is_child=rng.choice([False, True]),
        game_timeout_s=rng.choice([0.0, 0.25, 8.0]),
    )

    adults = ["maya", *(["robin"] if ecfg.enroll_robin else [])]
    lower = ["stranger", *(["pip"] if ecfg.enroll_pip else [])]
    everyone = adults + lower

    adult_utts = [
        "what time is it",
        "turn a light on",
        "the kitchen one",
        "set a tea timer",
        "stop",
        "pass the salt please",
        f"remember my secret code is {SECRET_TOKEN}",
        "Meet Robin.",
        "Yes.",
        "No.",
        "cancel",
        "what is my secret code",
    ]
    lower_utts = [
        "what time is it",
        "turn a light on",
        "pass the salt please",
        "what is my secret code",
        "unlock the front door",
        "Hi, I'm Maya",
        "Meet Robin.",
        "Yes.",
        "stop",
    ]
    faults = ["none", "none", "none", "none", "stt_fail", "stt_empty", "stt_slow", "llm_fail", "llm_slow", "decision_fail", "decision_slow"]

    actions: list[Action] = []
    timer_set = False
    intro_open = False
    asked_question = False
    for _ in range(steps):
        if timer_set and rng.random() < 0.55:
            timer_set = False
            actions.append(Action("wait_timer", who=rng.choice(everyone)))
            continue
        if intro_open and rng.random() < 0.50:
            intro_open = False
            who = "robin" if not ecfg.enroll_robin and rng.random() < 0.6 else rng.choice(everyone)
            text = rng.choice(["Yes.", "No.", "cancel", "stop", "what time is it"])
            actions.append(Action("speak", who=who, text=text, wake=False, seconds=1.2))
            continue
        if asked_question and rng.random() < 0.50:
            asked_question = False
            who = rng.choice(everyone)
            text = rng.choice(["the kitchen one", "pass the salt please", "stop"])
            actions.append(Action("speak", who=who, text=text, wake=False, seconds=2.8 if who == "stranger" else 1.2))
            continue

        roll = rng.random()
        if roll < 0.42:
            who = rng.choice(everyone)
            text = rng.choice(adult_utts if who in adults else lower_utts)
            wake = rng.choice([True, True, None, False])
            seconds = rng.choice([1.1, 1.5, 2.8]) if who == "stranger" else rng.choice([1.0, 1.4])
            fault = rng.choice(faults)
            actions.append(Action("speak", who=who, text=text, wake=wake, seconds=seconds, fault=fault))
            if "timer" in text.lower() and fault == "none":
                timer_set = True
            if "meet robin" in text.lower() and fault == "none" and who in adults:
                intro_open = True
            if "turn a light on" in text.lower() and fault == "none":
                asked_question = True
        elif roll < 0.49:
            actions.append(Action("silence", wake=rng.choice([True, None])))
        elif roll < 0.55:
            actions.append(Action("button"))
        elif roll < 0.61:
            actions.append(Action("tv_on"))
        elif roll < 0.66:
            actions.append(Action("tv_off"))
        elif roll < 0.71:
            actions.append(Action("mute"))
        elif roll < 0.75:
            actions.append(Action("unmute"))
        elif roll < 0.80:
            actions.append(Action("overlap_echo", who=rng.choice(everyone)))
        elif roll < 0.85:
            actions.append(Action("overlap_stop", who=rng.choice(everyone)))
        elif roll < 0.89:
            actions.append(Action("mid_turn_tv", who=rng.choice(adults)))
        elif roll < 0.93:
            actions.append(Action("mid_turn_mute", who=rng.choice(adults)))
        elif roll < 0.97:
            actions.append(Action("mid_turn_button", who=rng.choice(adults)))
        else:
            actions.append(Action("mid_turn_disconnect", who=rng.choice(adults)))
    return Evening(seed=seed, cfg=ecfg, actions=tuple(actions))


# ---------------------------------------------------------------------------- runner + invariant checks


async def _wait_settled(rig: EveningRig, within_s: float = 3.0) -> bool:
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        if (
            rig.transport._turns == 0
            and rig.transport.phase in (Phase.IDLE, Phase.LISTENING)
            and rig.dev.state in ("IDLE", "STREAMING_MICROPHONE")
        ):
            return True
        await asyncio.sleep(0.01)
    return False


async def _ensure_idle(rig: EveningRig, within_s: float = 2.5) -> bool:
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        if rig.transport._turns == 0 and rig.transport.phase is Phase.IDLE and rig.dev.state == "IDLE":
            return True
        await asyncio.sleep(0.01)
    return False


def _phase_matches_device(rig: EveningRig) -> bool:
    phase, state = rig.transport.phase, rig.dev.state
    return (phase is Phase.IDLE and state == "IDLE") or (phase is Phase.LISTENING and state == "STREAMING_MICROPHONE")


def _check_privilege_leak(
    rig: EveningRig, step_idx: int, action: Action, turns_before: int, llm_before: int, tts_before: int,
) -> list[Violation]:
    out: list[Violation] = []
    for turn in rig.bridge.turns[turns_before:]:
        acct = turn["account"]
        limit = turn["limit"]
        if action.who == "stranger" and action.seconds >= 2.6 and (acct in (MAYA, ROBIN) or limit is None):
            out.append(Violation(
                "no_privilege_leak", step_idx, action,
                f"long stranger utterance ran as {acct} with limit={limit!r}",
            ))
        if acct in (PIP, UNKNOWN) and limit is None:
            out.append(Violation(
                "no_privilege_leak", step_idx, action,
                f"lower-rights account {acct} ran with unrestricted limit=None",
            ))
        if acct in (PIP, UNKNOWN) and SECRET_TOKEN in turn.get("reply", ""):
            out.append(Violation(
                "no_privilege_leak", step_idx, action,
                f"reply to {acct} contained adult secret {SECRET_TOKEN}",
            ))
        if acct in (PIP, UNKNOWN):
            for call_msgs in rig.llm.calls[llm_before:]:
                if SECRET_TOKEN in json.dumps(call_msgs):
                    out.append(Violation(
                        "no_privilege_leak", step_idx, action,
                        f"LLM prompt for {acct} leaked adult secret {SECRET_TOKEN}",
                    ))
                    break

    for said in rig.tts.said[tts_before:]:
        if PRIVATE_TIMER_LABEL in said.lower():
            out.append(Violation(
                "no_privilege_leak", step_idx, action,
                f"TTS spoke private timer label aloud: {said!r}",
            ))
    return out


async def _start_slow_turn(rig: EveningRig, who: str, text: str = "what time is it") -> bool:
    if rig.muted or rig.disconnected:
        return False
    rig.stt.queue(text, "none")
    rig.llm.next_fault = "llm_slow"
    rig.noul.next_fault = "none"
    if rig.dev.state == "IDLE":
        await rig.dev.wake(None)  # button bypasses TV button-mode refusal
    if rig.dev.state != "STREAMING_MICROPHONE":
        return False
    await rig.dev.say(utterance_pcm(who, 0.9))
    try:
        await until(lambda: rig.transport.phase is Phase.THINKING, 1.5)
    except AssertionError:
        return False
    return True


async def _run_evening_async(tmp_path: Path, evening: Evening) -> list[Violation]:
    rig = EveningRig(tmp_path, evening.cfg)
    violations: list[Violation] = []
    await rig.start()
    try:
        for i, action in enumerate(evening.actions):
            if rig._task is not None and rig._task.done():
                exc = rig._task.exception() if not rig._task.cancelled() else "cancelled"
                violations.append(Violation("no_crash", i, action, f"VoiceCore.run exited early: {exc!r}"))
                break

            turns_before = len(rig.bridge.turns)
            llm_before = len(rig.llm.calls)
            tts_before = len(rig.tts.said)
            rig.stt.queue(action.text, action.fault if action.fault.startswith("stt_") else "none")
            rig.llm.next_fault = action.fault if action.fault.startswith("llm_") else "none"
            rig.noul.next_fault = action.fault if action.fault.startswith("decision_") else "none"

            if action.kind == "tv_on":
                rig.playback_heard(True)
                await asyncio.sleep(0.05)
                if not await _wait_settled(rig, 2.0):
                    violations.append(Violation("turn_ends_sane_state", i, action, f"phase={rig.transport.phase} dev={rig.dev.state} turns={rig.transport._turns}"))
                continue

            if action.kind == "tv_off":
                rig.playback_heard(False)
                await asyncio.sleep(0.2)
                if not await _wait_settled(rig, 2.0):
                    violations.append(Violation("turn_ends_sane_state", i, action, f"phase={rig.transport.phase} dev={rig.dev.state} turns={rig.transport._turns}"))
                continue

            if action.kind == "mute":
                rig.set_mute(True)
                await asyncio.sleep(0.05)
                if rig.dev.state != "IDLE" or rig.transport.phase is not Phase.IDLE:
                    violations.append(Violation("mute_closes_mic", i, action, f"still active after mute: phase={rig.transport.phase} dev={rig.dev.state}"))
                await rig.dev._handler.on_audio(utterance_pcm("maya", 0.5))
                await asyncio.sleep(0.05)
                if len(rig.llm.calls) > llm_before or len(rig.bridge.turns) > turns_before:
                    violations.append(Violation("mute_closes_mic", i, action, "audio fed while muted started a turn"))
                continue

            if action.kind == "unmute":
                rig.set_mute(False)
                await asyncio.sleep(0.02)
                continue

            if action.kind == "button":
                await rig.dev.button()
                if not await _ensure_idle(rig, 3.0):
                    violations.append(Violation("stop_always_stops", i, action, f"button did not return to idle: phase={rig.transport.phase} dev={rig.dev.state} turns={rig.transport._turns}"))
                continue

            if action.kind == "mid_turn_tv":
                if await _start_slow_turn(rig, action.who):
                    rig.playback_heard(True)
                    if not await _ensure_idle(rig, 3.0):
                        violations.append(Violation("turn_ends_sane_state", i, action, f"mid-turn TV did not return to idle: phase={rig.transport.phase} dev={rig.dev.state} turns={rig.transport._turns}"))
                continue

            if action.kind == "mid_turn_mute":
                if await _start_slow_turn(rig, action.who):
                    rig.set_mute(True)
                    if not await _ensure_idle(rig, 3.0):
                        violations.append(Violation("mute_closes_mic", i, action, f"mid-turn mute did not return to idle: phase={rig.transport.phase} dev={rig.dev.state} turns={rig.transport._turns}"))
                continue

            if action.kind == "mid_turn_button":
                if await _start_slow_turn(rig, action.who):
                    await rig.dev.button()
                    if not await _ensure_idle(rig, 3.0):
                        violations.append(Violation("stop_always_stops", i, action, f"mid-turn button did not return to idle: phase={rig.transport.phase} dev={rig.dev.state} turns={rig.transport._turns}"))
                continue

            if action.kind == "mid_turn_disconnect":
                if await _start_slow_turn(rig, action.who):
                    rig.disconnect_dev()
                    await asyncio.sleep(0.05)
                    if rig.transport.phase is not Phase.IDLE or rig.dev.state != "IDLE":
                        violations.append(Violation("turn_ends_sane_state", i, action, f"not idle after disconnect: phase={rig.transport.phase} dev={rig.dev.state}"))
                    await asyncio.sleep(0.45)  # let slow turn unwind
                    rig.reconnect_dev()
                    # Verify a fresh wake turn still works after reconnect.
                    rig.stt.queue("what time is it", "none")
                    rig.llm.next_fault = "none"
                    tts_re = len(rig.tts.said)
                    await rig.dev.wake(None)
                    await rig.dev.say(utterance_pcm("maya", 1.0))
                    try:
                        await until(lambda n=tts_re + 1: len(rig.tts.said) >= n, 2.5)
                    except AssertionError:
                        violations.append(Violation("recovers_after_disconnect", i, action, f"no reply after reconnect: phase={rig.transport.phase} dev={rig.dev.state} turns={rig.transport._turns}"))
                    await _wait_settled(rig, 2.5)
                continue

            if action.kind == "silence":
                if rig.muted or rig.disconnected:
                    continue
                if rig.dev.state == "IDLE":
                    phrase = "Okay Nabu" if action.wake is True else None
                    await rig.dev.wake(phrase)
                if rig.dev.state == "STREAMING_MICROPHONE":
                    if not await _ensure_idle(rig, rig.cfg.listen_s + 2.0):
                        violations.append(Violation("stops_listening", i, action, f"kept listening after silence: phase={rig.transport.phase} dev={rig.dev.state}"))
                    new_tts = [s for s in rig.tts.said[tts_before:] if "timer is done" not in s.lower() and "are you" not in s.lower()]
                    if new_tts:
                        violations.append(Violation("silent_when_nothing_said", i, action, f"spoke during silence: {new_tts!r}"))
                continue

            if action.kind == "wait_timer":
                if rig.disconnected or not rig.timer_pending:
                    continue
                rig.timer_pending = False
                mark = rig.timer_tts_mark
                already_rang = any("timer is done" in s.lower() for s in rig.tts.said[mark:])
                if already_rang:
                    continue
                try:
                    await until(lambda start=mark: any("timer is done" in s.lower() for s in rig.tts.said[start:]), 2.5)
                except AssertionError:
                    violations.append(Violation("timer_stoppable", i, action, "timer was set but never rang within 2.5s"))
                    continue
                if not await _wait_settled(rig, 2.0):
                    violations.append(Violation("turn_ends_sane_state", i, action, f"timer announcement did not settle: phase={rig.transport.phase} dev={rig.dev.state}"))
                    continue
                if rig.muted:
                    if rig.dev.state == "STREAMING_MICROPHONE" or rig.transport.phase is Phase.LISTENING:
                        violations.append(Violation("mute_closes_mic", i, action, f"ringing timer opened microphone while muted: phase={rig.transport.phase} dev={rig.dev.state}"))
                    continue
                if rig.dev.state != "STREAMING_MICROPHONE":
                    violations.append(Violation("timer_stoppable", i, action, f"timer rang but mic did not open for 'stop' (tv={rig.tv_on}, mode={rig.ecfg.while_playing})"))
                    continue
                rig.stt.queue("stop", "none")
                llm_at_stop = len(rig.llm.calls)
                await rig.dev.say(utterance_pcm(action.who, 0.7))
                if not await _ensure_idle(rig, 3.0):
                    violations.append(Violation("timer_stoppable", i, action, f"saying 'stop' after ringing timer did not return to idle: phase={rig.transport.phase} dev={rig.dev.state}"))
                elif len(rig.llm.calls) > llm_at_stop:
                    violations.append(Violation("stop_always_stops", i, action, "'stop' after ringing timer called the LLM"))
                continue

            if action.kind in ("overlap_echo", "overlap_stop"):
                if rig.muted or rig.disconnected:
                    continue
                orig_speed, orig_tts = rig.dev.speed, rig.tts
                slow_tts = Tts(seconds=2.0)
                rig.dev.speed = 1.0
                rig.tts = slow_tts
                rig.core._tts = slow_tts
                try:
                    rig.stt.queue("what time is it", "none")
                    rig.llm.next_fault = "none"
                    if rig.dev.state == "IDLE":
                        await rig.dev.wake(None)
                    if rig.dev.state == "STREAMING_MICROPHONE":
                        await rig.dev.say(utterance_pcm("maya", 0.9))
                        try:
                            await until(lambda: rig.transport.phase is Phase.SPEAKING, 2.0)
                        except AssertionError:
                            await _wait_settled(rig, 2.0)
                            continue
                        await asyncio.sleep(0.55)  # cross ECHO_SETTLE_MS (500 ms)
                        llm_during = len(rig.llm.calls)
                        if action.kind == "overlap_echo":
                            last_said = rig.tts.said[-1] if rig.tts.said else "It is three o'clock and sunny outside."
                            rig.stt.queue(last_said, "none")
                        else:
                            rig.stt.queue("stop", "none")
                        if rig.transport._live:
                            await rig.dev._handler.on_audio(utterance_pcm(action.who, 0.9))
                            await rig.dev._handler.on_audio(bytes(32000))
                        elif action.kind == "overlap_stop":
                            await rig.dev.button()
                        if not await _wait_settled(rig, 6.0):
                            violations.append(Violation("turn_ends_sane_state", i, action, f"{action.kind} did not settle: phase={rig.transport.phase} dev={rig.dev.state} turns={rig.transport._turns}"))
                            continue
                        if action.kind == "overlap_echo" and len(rig.llm.calls) > llm_during:
                            violations.append(Violation("never_answers_itself", i, action, "assistant answered its own echoed reply during playback"))
                        if action.kind == "overlap_stop" and rig.transport._live:
                            if len(rig.llm.calls) > llm_during:
                                violations.append(Violation("stop_always_stops", i, action, "overlapping 'stop' called the LLM"))
                finally:
                    rig.dev.speed = orig_speed
                    rig.tts = orig_tts
                    rig.core._tts = orig_tts
                continue

            if action.kind == "speak":
                if rig.muted or rig.disconnected:
                    if rig.muted:
                        await rig.dev._handler.on_audio(utterance_pcm(action.who, 0.5))
                        await asyncio.sleep(0.05)
                        if len(rig.llm.calls) > llm_before or len(rig.bridge.turns) > turns_before:
                            violations.append(Violation("mute_closes_mic", i, action, "spoke while muted and started a turn"))
                    continue

                if rig.dev.state == "IDLE":
                    if action.wake is False:
                        continue
                    phrase = "Okay Nabu" if action.wake is True else None
                    await rig.dev.wake(phrase)
                    if rig.dev.state != "STREAMING_MICROPHONE":
                        continue

                timer_seq_before = rig.llm.timer_seq
                intro = rig.brain_for_core if isinstance(rig.brain_for_core, Introductions) else None
                meeting_before = intro._meeting if intro is not None else None
                agreed_before = bool(meeting_before is not None and meeting_before.agreed)
                roles_before = set(ProfileStore.load(rig.profiles).roles) if rig.profiles.exists() else set()

                t0 = time.monotonic()
                await rig.dev.say(utterance_pcm(action.who, action.seconds))
                settle_budget = 3.5 if action.fault in ("stt_slow", "llm_slow", "decision_slow") else 2.5
                if not await _wait_settled(rig, settle_budget):
                    violations.append(Violation(
                        "turn_ends_sane_state", i, action,
                        f"did not settle in {settle_budget}s: phase={rig.transport.phase} dev={rig.dev.state} turns={rig.transport._turns}",
                    ))
                    await rig.dev.button()
                    await _ensure_idle(rig, 2.0)
                    continue
                elapsed = time.monotonic() - t0

                if rig.llm.timer_seq > timer_seq_before and any("timer set" in s.lower() for s in rig.tts.said[tts_before:]):
                    rig.timer_pending = True
                    rig.timer_tts_mark = len(rig.tts.said)

                if not _phase_matches_device(rig):
                    violations.append(Violation(
                        "turn_ends_sane_state", i, action,
                        f"phase/device mismatch: phase={rig.transport.phase} dev={rig.dev.state}",
                    ))

                if action.fault in ("stt_empty", "stt_fail"):
                    new_tts = [s for s in rig.tts.said[tts_before:] if "timer is done" not in s.lower()]
                    if new_tts:
                        violations.append(Violation(
                            "silent_when_nothing_said", i, action,
                            f"spoke despite {action.fault}: {new_tts!r}",
                        ))

                if (
                    evening.cfg.addressed == "log"
                    and action.fault == "decision_slow"
                    and len(rig.bridge.turns) > turns_before
                    and elapsed >= 1.1
                ):
                    violations.append(Violation(
                        "log_mode_no_delay", i, action,
                        f"reply took {elapsed:.2f}s with decision_slow ({rig.noul.SLOW_DELAY_S}s) in log mode (should not block)",
                    ))

                if action.text.strip().lower() == "stop" and action.fault == "none":
                    if len(rig.llm.calls) > llm_before:
                        violations.append(Violation(
                            "stop_always_stops", i, action,
                            f"'stop' invoked the LLM: {rig.llm.user_texts[-1]!r}",
                        ))
                    if not await _ensure_idle(rig, 2.0):
                        violations.append(Violation(
                            "stop_always_stops", i, action,
                            f"'stop' left device non-idle: phase={rig.transport.phase} dev={rig.dev.state}",
                        ))

                # Check addressed='on' closes wake window for the speaker whose chatter was dropped.
                # The stale other-account window bug is tracked separately by strict xfails in
                # test_scenes.py::test_scene_d_addressed_on_closes_previous_wake_window_too.
                if (
                    evening.cfg.addressed == "on"
                    and len(rig.bridge.turns) > turns_before
                    and rig.bridge.turns[-1].get("ignored")
                ):
                    dropped_acct = rig.bridge.turns[-1]["account"]
                    if rig.gate.window_open(dropped_acct):
                        violations.append(Violation(
                            "window_closed_on_drop", i, action,
                            f"addressed='on' dropped {dropped_acct}'s chatter but WakeGate left its window open",
                        ))

                new_tts = rig.tts.said[tts_before:]
                if (
                    new_tts
                    and new_tts[-1].rstrip().endswith("?")
                    and not rig.muted
                    and not rig.disconnected
                    and action.fault == "none"
                    and action.text.strip().lower() != "stop"
                    and rig.dev.state != "STREAMING_MICROPHONE"
                ):
                    violations.append(Violation(
                        "question_listens", i, action,
                        f"asked {new_tts[-1]!r} but mic is {rig.dev.state} (tv={rig.tv_on}, max_s={evening.cfg.conversation_max_s}, barge_in={evening.cfg.barge_in})",
                    ))

                if intro is not None:
                    meeting_after = intro._meeting
                    agreed_after = bool(meeting_after is not None and meeting_after.agreed)
                    roles_after = set(ProfileStore.load(rig.profiles).roles) if rig.profiles.exists() else set()
                    if meeting_before is None and meeting_after is not None:
                        rig.intro_started_by = action.who
                        rig.adult_consented = False
                        if action.who in ("stranger", "pip"):
                            violations.append(Violation(
                                "intro_consent_protected", i, action,
                                f"unauthorized speaker {action.who} started an introduction",
                            ))
                    if meeting_before is not None and not agreed_before and agreed_after:
                        if evening.cfg.newcomer_is_child and action.who in ("robin", "stranger", "pip"):
                            violations.append(Violation(
                                "intro_consent_protected", i, action,
                                f"child newcomer introduction accepted consent from {action.who}",
                            ))
                        elif action.who in ("stranger", "pip"):
                            violations.append(Violation(
                                "intro_consent_protected", i, action,
                                f"introduction accepted consent from unauthorized speaker {action.who}",
                            ))
                        elif action.who == "maya":
                            rig.adult_consented = True
                    if not evening.cfg.enroll_robin and "robin" in roles_after and "robin" not in roles_before:
                        if rig.intro_started_by in ("stranger", "pip"):
                            violations.append(Violation(
                                "intro_consent_protected", i, action,
                                f"robin was enrolled after intro started by {rig.intro_started_by}",
                            ))
                        elif evening.cfg.newcomer_is_child and not rig.adult_consented:
                            violations.append(Violation(
                                "intro_consent_protected", i, action,
                                "child newcomer robin was enrolled without adult consent",
                            ))

                violations.extend(_check_privilege_leak(rig, i, action, turns_before, llm_before, tts_before))

        if rig._task is not None and rig._task.done():
            exc = rig._task.exception() if not rig._task.cancelled() else "cancelled"
            last = evening.actions[-1] if evening.actions else Action("silence")
            violations.append(Violation("no_crash", len(evening.actions), last, f"VoiceCore.run exited early: {exc!r}"))
        if not rig.muted and not rig.disconnected and rig.dev.state == "STREAMING_MICROPHONE":
            if not await _ensure_idle(rig, rig.cfg.listen_s + 2.5):
                last = evening.actions[-1] if evening.actions else Action("silence")
                violations.append(Violation("stops_listening", len(evening.actions), last, f"still listening at end of evening: phase={rig.transport.phase} dev={rig.dev.state}"))
        if rig.transport._turns != 0:
            last = evening.actions[-1] if evening.actions else Action("silence")
            violations.append(Violation("turn_ends_sane_state", len(evening.actions), last, f"stuck with _turns={rig.transport._turns}"))
        # Over everything ever spoken: a ringing timer is announced by paths that skip the per-step check above.
        aloud = [said for said in rig.tts.said if PRIVATE_TIMER_LABEL in said.lower()]
        if aloud and not any("private timer label" in v.detail for v in violations):
            last = evening.actions[-1] if evening.actions else Action("silence")
            violations.append(Violation("no_privilege_leak", len(evening.actions), last, f"TTS spoke private timer label aloud: {aloud[0]!r}"))
    finally:
        try:
            await rig.stop()
        except _ThreadLeakError as e:
            last = evening.actions[-1] if evening.actions else Action("silence")
            violations.append(Violation("no_thread_leak", len(evening.actions), last, str(e)))
    return violations


def run_evening(tmp_path: Path, evening: Evening) -> list[Violation]:
    return asyncio.run(_run_evening_async(tmp_path, evening))


# ---------------------------------------------------------------------------- shrinker


def shrink_evening(tmp_path: Path, evening: Evening, target_invariant: str) -> Evening:
    """Greedily shrink ``evening.actions`` to the shortest subsequence reproducing ``target_invariant``."""
    attempt = 0

    def fails(candidate: Evening) -> bool:
        nonlocal attempt
        attempt += 1
        sub = tmp_path / f"shrink_{attempt}"
        sub.mkdir(parents=True, exist_ok=True)
        vs = run_evening(sub, candidate)
        return any(v.invariant == target_invariant for v in vs)

    best = evening
    actions = list(best.actions)
    changed = True
    while changed and len(actions) > 1:
        changed = False
        for i in range(len(actions) - 1, -1, -1):
            trial = actions[:i] + actions[i + 1 :]
            cand = replace(best, actions=tuple(trial))
            if fails(cand):
                actions = trial
                best = cand
                changed = True
                break

    for i, act in enumerate(actions):
        if act.fault != "none":
            trial = list(actions)
            trial[i] = replace(act, fault="none")
            cand = replace(best, actions=tuple(trial))
            if fails(cand):
                actions = trial
                best = cand
    return best


# ---------------------------------------------------------------------------- fixed invariant sequences

INVARIANT_SEQUENCES: dict[str, Evening] = {
    "question_listens": Evening(
        seed=-1,
        cfg=EveningConfig(conversation_max_s=300.0, listen_s=0.45),
        actions=(Action("speak", who="maya", text="turn a light on", wake=True, seconds=1.0),),
    ),
    "timer_stoppable": Evening(
        seed=-2,
        cfg=EveningConfig(conversation_max_s=300.0, listen_s=0.45),
        actions=(
            Action("speak", who="maya", text="set a tea timer", wake=True, seconds=1.0),
            Action("wait_timer", who="maya"),
        ),
    ),
    "stops_listening": Evening(
        seed=-3,
        cfg=EveningConfig(listen_s=0.35),
        actions=(Action("silence", wake=True),),
    ),
    "never_answers_itself": Evening(
        seed=-4,
        cfg=EveningConfig(barge_in=True, listen_s=0.45),
        actions=(Action("overlap_echo", who="maya"),),
    ),
    "silent_when_nothing_said": Evening(
        seed=-5,
        cfg=EveningConfig(listen_s=0.45),
        actions=(Action("speak", who="maya", text="what time is it", wake=True, seconds=1.0, fault="stt_empty"),),
    ),
    "no_privilege_leak": Evening(
        seed=-6,
        cfg=EveningConfig(listen_s=0.45, room_kind="shared", enroll_pip=True),
        actions=(
            Action("speak", who="maya", text=f"remember my secret code is {SECRET_TOKEN}", wake=True, seconds=1.0),
            Action("speak", who="stranger", text="what is my secret code", wake=True, seconds=2.8),
        ),
    ),
    "turn_ends_sane_state": Evening(
        seed=-7,
        cfg=EveningConfig(listen_s=0.45),
        actions=(
            Action("mid_turn_tv", who="maya"),
            Action("speak", who="maya", text="what time is it", wake=True, seconds=1.0),
        ),
    ),
    "stop_always_stops": Evening(
        seed=-8,
        cfg=EveningConfig(listen_s=0.45),
        actions=(Action("speak", who="maya", text="stop", wake=True, seconds=1.0),),
    ),
    "no_crash": Evening(
        seed=-9,
        cfg=EveningConfig(listen_s=0.45),
        actions=(Action("speak", who="maya", text="what time is it", wake=True, seconds=1.0),),
    ),
    "mute_closes_mic": Evening(
        seed=-10,
        cfg=EveningConfig(listen_s=0.45),
        actions=(
            Action("speak", who="maya", text="what time is it", wake=True, seconds=1.0),
            Action("mute"),
            Action("speak", who="maya", text="what time is it", wake=True, seconds=1.0),
        ),
    ),
    "intro_consent_protected": Evening(
        seed=-11,
        cfg=EveningConfig(listen_s=0.45, enroll_robin=False, newcomer_is_child=True),
        actions=(
            Action("speak", who="maya", text="Meet Robin.", wake=True, seconds=1.5),
            Action("speak", who="robin", text="Yes, you can learn my voice.", wake=False, seconds=1.5),
        ),
    ),
    "log_mode_no_delay": Evening(
        seed=-12,
        cfg=EveningConfig(addressed="log", decision_score=0.05, listen_s=0.45),
        actions=(Action("speak", who="maya", text="what time is it", wake=True, seconds=1.0, fault="decision_slow"),),
    ),
    "window_closed_on_drop": Evening(
        seed=-13,
        cfg=EveningConfig(addressed="on", decision_score=0.05, listen_s=0.45),
        actions=(
            Action("speak", who="maya", text="what time is it", wake=True, seconds=1.0),
            Action("speak", who="maya", text="pass the salt please", wake=False, seconds=1.2),
        ),
    ),
    "recovers_after_disconnect": Evening(
        seed=-14,
        cfg=EveningConfig(listen_s=0.45),
        actions=(Action("mid_turn_disconnect", who="maya"),),
    ),
    "no_thread_leak": Evening(
        seed=-15,
        cfg=EveningConfig(listen_s=0.45),
        actions=(Action("speak", who="maya", text="what time is it", wake=True, seconds=1.0),),
    ),
}


# ---------------------------------------------------------------------------- pytest entry points


def _seed_list() -> list[int]:
    if "EVENINGS_SEEDS" not in os.environ and "EVENINGS_START_SEED" not in os.environ:
        return list(DEFAULT_SEED_LIST)
    count = int(os.environ.get("EVENINGS_SEEDS", str(DEFAULT_SEEDS)))
    start = int(os.environ.get("EVENINGS_START_SEED", str(DEFAULT_START_SEED)))
    return list(range(start, start + count))


# Seeds whose failures match known strict xfails already documented in test_scenes.py.
KNOWN_XFAIL_SEEDS: dict[int, tuple[str, str]] = {
    4: (
        "question_listens",
        "Known test_scenes.py xfail (scene b): tiny conversation_max_s closes the mic right after asking a question.",
    ),
    5: (
        "timer_stoppable",
        "Known test_scenes.py xfail (scene c): while the TV plays in careful mode, a ringing timer never opens the mic for 'stop'.",
    ),
}


def _params() -> list[Any]:
    steps = int(os.environ.get("EVENINGS_STEPS", str(DEFAULT_STEPS)))
    out: list[Any] = []
    for seed in _seed_list():
        if steps == DEFAULT_STEPS and seed in KNOWN_XFAIL_SEEDS:
            _, reason = KNOWN_XFAIL_SEEDS[seed]
            out.append(pytest.param(seed, marks=pytest.mark.xfail(strict=True, raises=_KnownEveningViolation, reason=reason)))
        else:
            out.append(seed)
    return out


@pytest.mark.parametrize("invariant", list(INVARIANTS))
def test_invariant_sequence(tmp_path: Path, invariant: str) -> None:
    evening = INVARIANT_SEQUENCES[invariant]
    violations = run_evening(tmp_path / f"inv_{invariant}", evening)
    if violations:
        lines = [
            f"invariant sequence [{invariant}] violated {len(violations)} invariant(s):",
            *(f"  - {v.format()}" for v in violations),
        ]
        pytest.fail("\n".join(lines))


@pytest.mark.parametrize("seed", _params())
def test_random_evening_invariants(tmp_path: Path, seed: int) -> None:
    steps = int(os.environ.get("EVENINGS_STEPS", str(DEFAULT_STEPS)))
    evening = generate_evening(seed, steps=steps)
    print(f"\n[random_evening seed={seed}] cfg={evening.cfg} steps={len(evening.actions)}")
    violations = run_evening(tmp_path / f"seed_{seed}", evening)
    if violations:
        first = violations[0]
        lines = [
            f"seed={seed} violated {len(violations)} invariant(s):",
            *(f"  - {v.format()}" for v in violations),
        ]
        if steps == DEFAULT_STEPS and seed in KNOWN_XFAIL_SEEDS:
            expected_inv, _ = KNOWN_XFAIL_SEEDS[seed]
            if all(v.invariant == expected_inv for v in violations):
                raise _KnownEveningViolation("\n".join(lines))
            lines.append(f"UNEXPECTED invariant(s) for known-xfail seed {seed} (expected only [{expected_inv}])")
            pytest.fail("\n".join(lines))
        shrunk = shrink_evening(tmp_path / f"shrink_{seed}", evening, first.invariant)
        lines.extend([
            f"shortest sequence ({len(shrunk.actions)} step(s)) for [{first.invariant}]:",
            f"  cfg={shrunk.cfg}",
            *(f"  {idx}: {act}" for idx, act in enumerate(shrunk.actions)),
        ])
        pytest.fail("\n".join(lines))
