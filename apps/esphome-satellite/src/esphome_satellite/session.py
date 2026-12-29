"""Wires one device to the shared ``VoiceCore`` and ``CoreBrain``. No voice loop here."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from onmysayso_client.core_brain import CoreBrain
from onmysayso_client.playback import PlaybackMode
from onmysayso_client.recording import records_everyone
from onmysayso_client.settings import ConfigError, secret
from onmysayso_client.wyoming_client import WyomingSynthesizer, WyomingTranscriber
from onmysayso_voice.transport.core import PersonPicker
from onmysayso_voice.transport.raw_audio import expire_at_startup, recording_banner, recording_dirs, recording_env
from onmysayso_voice.transport import BargeIn, Brain, Synthesizer, Transcriber, TranscriptWakeDetector, VoiceActivity, VoiceCore, WakeGate
from onmysayso_voice.turn_config import TurnDetectorError, build_segmenter_factory
from onmysayso_voice.wakeword import StreamVad
from esphome_satellite.audio_server import AudioServer
from esphome_satellite.config import Config
from esphome_satellite.device import Device
from onmysayso_client.hearing import CeilingPicker, RecordingPicker, make_recorder
from esphome_satellite.loudspeaker import ComputerSpeaker, Loudspeaker
from onmysayso_client.people import introductions, load_picker
from esphome_satellite.transport import ECHO_SETTLE_MS, EspTransport, Phase, ResetPolicy

HEARTBEAT_S, RECONNECT_S, PRUNE_S = 20.0, 10.0, 3600.0
log = logging.getLogger(__name__)


CORE_PROBLEMS = {"core_down": "core unreachable", "core_old": "core too old", "not_identified": "core refused this device's account"}


class SileroFrames:
    """Silero as the core's ``VoiceActivity`` (one stream each)."""

    def __init__(self, cfg: Config) -> None:
        try:
            self._vad = StreamVad(model=cfg.vad_model)
            self._gain = 10 ** (cfg.vad_gain_db / 20)
        except FileNotFoundError as e:
            raise ConfigError(f"the voice activity model is not at {cfg.vad_model}") from e

    def reset(self) -> None:
        self._vad.reset()

    def is_speech(self, frame: bytes) -> bool:
        return self._vad.feed(np.clip(np.frombuffer(frame, "<i2").astype(np.float32) / 32768 * self._gain, -1, 1))


class Session:
    def __init__(self, cfg: Config, *, environ: Mapping[str, str] | None = None, stt: Transcriber | None = None,
                 tts: Synthesizer | None = None, picker: PersonPicker | None = None, brain: Brain | None = None, vad_factory: Callable[[], VoiceActivity] | None = None,
                 loudspeaker: Loudspeaker | None = None, on_change: Callable[[], None] = lambda: None, stand_in: Any = None,
                 clock: Callable[[], float] = time.monotonic, **device: Any) -> None:
        """``stand_in``: used in place of the device (a replay). ``clock``: what a recognized voice is remembered by."""
        env = recording_env(cfg.recording, os.environ if environ is None else environ)
        token = secret(cfg.core.token_env, env)
        if brain is None and token is None:
            raise ConfigError(f"set {cfg.core.token_env} in the environment (this device's own token for the core)")
        key = secret(cfg.key_env, env)
        if cfg.key_env is not None and key is None:
            raise ConfigError(f"set {cfg.key_env} in the environment (the device's encryption key)")
        self.cfg, self._on_change = cfg, on_change
        self.playback = PlaybackMode(cfg.playback, clock=clock)
        self._playback_over: asyncio.TimerHandle | None = None
        self._playing = False
        self._following: set[asyncio.Task[None]] = set()
        self._brain = brain or CoreBrain(replace(cfg.core, heartbeat_s=HEARTBEAT_S), token or "", room=cfg.room,
                                          records_all=records_everyone(env, [s.identity for s in cfg.speakers()]),
                                          watch=cfg.playback.sources, on_playback=self._playback_heard)
        vad_factory = vad_factory or (lambda: SileroFrames(cfg))
        gate = WakeGate(TranscriptWakeDetector(), mode="wake_word")
        if loudspeaker is None and cfg.speaker is not None:
            loudspeaker = ComputerSpeaker(cfg.speaker)
        server = AudioServer(loudspeaker)
        self.device = stand_in or Device(cfg.host, cfg.port, key=key, wake_words=list(cfg.wake_words),
                             on_address=lambda here, there: server.start(here, cfg.audio_port, there), **device)
        self.transport = EspTransport(cfg.speakers(), self.device, server, gate, vad_factory(), listen_s=cfg.listen_s, wake_words=cfg.wake_words,
                                      conversation_max_s=cfg.conversation_max_s, barge_in=cfg.barge_in, on_change=on_change)
        self.transport.playback_mode = lambda: self.playback.mode
        self._recordings = recording_dirs(cfg.recording, env)  # turned off, what was recorded still expires
        recorder = self.transport.recorder = make_recorder(env, [s.identity for s in cfg.speakers()], consent=cfg.recording.consent,
                                                           people=cfg.people, reply_rate=cfg.tts_sample_rate)
        log.warning("%s", recording_banner(recorder is not None, env))
        if picker is None and cfg.people is not None:
            if cfg.people.newcomers or cfg.people.still_learning:
                picker = self._brain = introductions(cfg.people, self._brain, clock=clock)
            else:
                picker = load_picker(cfg.people, self._brain, clock=clock)
        if picker is not None and recorder is not None:
            picker = RecordingPicker(picker, recorder)
        if picker is not None and cfg.people is not None:
            picker = CeilingPicker(picker, cfg.people, private=cfg.private, unknown_ceiling=cfg.unknown_ceiling,
                                   ignore_unknown=cfg.playback.ignore_unknown, playback_mode=lambda: self.playback.mode)
        policy = ResetPolicy(BargeIn(min_speech_ms=cfg.barge_in_ms, ignore_ms=ECHO_SETTLE_MS) if cfg.barge_in else None)
        policy.transport = self.transport
        try:
            segmenter_factory = build_segmenter_factory(cfg.turn_detector, preload=True)
        except TurnDetectorError as exc:
            raise ConfigError(str(exc)) from exc
        self.core = VoiceCore(
            transcriber=stt or WyomingTranscriber(cfg.stt.host, cfg.stt.port, language=cfg.stt_language),
            synthesizer=tts or WyomingSynthesizer(cfg.tts.host, cfg.tts.port, voice=cfg.tts_voice, sample_rate=cfg.tts_sample_rate),
            brain=self._brain, policy=policy, vad_factory=vad_factory, segmenter_factory=segmenter_factory, keep_history=False, guard_s=0.0, wake_gate=gate,
            person_picker=picker, barge_words=cfg.barge_in_min_words if cfg.barge_in else 0,
            barge_pause=False,  # the firmware cannot pause a reply: it plays on until there are words
            reply_target_words=cfg.target_words, reply_detail_words=cfg.detail_words,
            stream_first_sentence=cfg.stream_first_sentence, unfinished_wait_s=cfg.unfinished_wait_s, on_event=self._event)
        self.transport.on_cut, self.transport.floor = self.core.interrupt, self.core.floor
        self.transport.more_to_hear = self.core.has_more_to_hear
        self.transport.on_abandon = self.core.abandon
        self.transport.on_mic_closed = self.core.microphone_closed
        self.core_problem: str | None = "connecting to the core" if hasattr(self._brain, "ensure_connected") else None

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

    def state_line(self) -> str:
        t = self.transport
        if t.problem is not None:
            return f"NO DEVICE    {t.problem}"
        if self.device.muted:
            state = "MUTED        its microphone is off (the switch on its side)"
        else:
            state = {Phase.IDLE: "ASLEEP       say its wake word or press its button", Phase.LISTENING: "LISTENING",
                     Phase.THINKING: "THINKING", Phase.SPEAKING: "SPEAKING"}[t.phase]
        return state + (f"   [{self.core_problem}]" if self.core_problem else "") + (
            "" if t.recorder is None else "   [NOT RECORDING: it failed, see the log]" if t.recorder.failed else "   [RECORDING]") + (
            "   [NOT EVERYONE IS RECORDED while the core debugs]" if getattr(self._brain, "sound_not_saved", False) else "") + (
            "" if self.playback.mode == "off" else f"   [PLAYBACK MODE: {self.playback.mode}]")

    def quit(self) -> None:
        self.transport.hang_up()

    async def _stay_connected(self) -> None:
        connect = getattr(self._brain, "ensure_connected", None)
        while connect is not None:
            answers = [await connect(s.identity) for s in self.transport.speakers]  # all of them: a timer can be anyone's
            problem = next((a for a in answers if a), None)
            shown = CORE_PROBLEMS.get(problem, problem) if problem else None
            if shown != self.core_problem:
                self.core_problem = shown
                self._on_change()
            await asyncio.sleep(RECONNECT_S)

    def _playback_heard(self, on: bool) -> None:
        before, was = self.playback.mode, self._playing
        self._playing = on
        self.playback.heard(on)
        self.transport.playback_began()
        self._follow_playback()
        if on and self._playback_over is not None:
            self._playback_over.cancel()
        if was and not on:  # the mode ends by itself when its time is over: look again then (each connection says the same)
            self._playback_over = asyncio.get_running_loop().call_later(self.cfg.playback.linger_s + 0.1, self._follow_playback)
        log.info("playback %s: mode %s", "playing" if on else "stopped", self.playback.mode)
        if self.playback.mode != before:
            self._on_change()

    def _follow_playback(self) -> None:
        task = asyncio.create_task(self.transport.follow_playback())
        self._following.add(task)
        task.add_done_callback(self._following.discard)

    async def _expire_recordings(self) -> None:
        while True:
            for directory in self._recordings:
                await asyncio.to_thread(expire_at_startup, directory)
            await asyncio.sleep(PRUNE_S)

    async def run(self) -> None:
        keepers = [asyncio.create_task(self._stay_connected()), asyncio.create_task(self._expire_recordings())]
        try:
            await self.core.run(self.transport)
        finally:
            for keeper in keepers:
                keeper.cancel()
            await asyncio.gather(*keepers, return_exceptions=True)
            if (close := getattr(self._brain, "close", None)) is not None:
                await close()  # the keeper may have opened it again
