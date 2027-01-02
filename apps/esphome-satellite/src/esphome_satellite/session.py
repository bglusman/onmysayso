"""Wires one device to the shared ``VoiceCore`` and ``CoreBrain``. No voice loop here."""

from __future__ import annotations

import asyncio
import contextvars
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
from onmysayso_client.settings import ConfigError, secret, spoken_voice
from onmysayso_client.wyoming_client import WyomingSynthesizer, WyomingTranscriber
from onmysayso_voice.transport.core import PersonPicker
from onmysayso_voice.transport.raw_audio import expire_at_startup, recording_banner, recording_dirs, recording_env
from onmysayso_voice.transport import BargeIn, Brain, Synthesizer, Transcriber, TranscriptWakeDetector, VoiceActivity, VoiceCore, WakeGate
from onmysayso_voice.turn_config import TurnDetectorError, build_segmenter_factory, turn_patience
from onmysayso_voice.wakeword import StreamVad
from esphome_satellite.audio_server import AudioServer
from esphome_satellite.config import Config
from esphome_satellite.device import Device
from onmysayso_client.hearing import TurnSource, make_recorder
from esphome_satellite.loudspeaker import ComputerSpeaker, Loudspeaker
from onmysayso_client.people import build_people_wiring, saved_speakers_args
from esphome_satellite.transport import ECHO_SETTLE_MS, EspTransport, Phase, ResetPolicy

HEARTBEAT_S, RECONNECT_S, PLACE_REFUSED_RETRY_S, PRUNE_S = 20.0, 10.0, 3600.0, 3600.0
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
        self._last_mode = "off"
        self._button_wake_off: str | None = None
        self._button_pending_log = False
        self._turn_source_var: contextvars.ContextVar[TurnSource | None] = contextvars.ContextVar("turn_source", default=None)
        self._follow_lock = asyncio.Lock()
        self._following: set[asyncio.Task[None]] = set()
        roles, introduced = saved_speakers_args(cfg.people) if cfg.people is not None else (None, None)
        speakers = cfg.speakers(roles=roles, introduced=introduced)
        transcriber = stt or WyomingTranscriber(cfg.stt.host, cfg.stt.port, language=cfg.stt_language)
        hint_cb = getattr(transcriber, "set_hints", None)
        self._brain = brain or CoreBrain(replace(cfg.core, heartbeat_s=HEARTBEAT_S), token or "", room=cfg.room, in_house=True,
                                          satellite_kind="room_speaker",
                                          records_all=records_everyone(env, [s.identity for s in speakers]),
                                          watch=cfg.playback.sources, on_playback=self._playback_heard,
                                          is_playing=(lambda: self.playback.active) if cfg.playback.sources else None,
                                          stt_host=cfg.stt.host,
                                          on_stt_hints=hint_cb if callable(hint_cb) else None)
        vad_factory = vad_factory or (lambda: SileroFrames(cfg))
        gate = WakeGate(TranscriptWakeDetector(cfg.phrases), mode="wake_word")
        if loudspeaker is None and cfg.speaker is not None:
            loudspeaker = ComputerSpeaker(cfg.speaker)
        server = AudioServer(loudspeaker)
        self.device = stand_in or Device(cfg.host, cfg.port, key=key, wake_words=list(cfg.wake_words),
                             on_address=lambda here, there: server.start(here, cfg.audio_port, there),
                             on_change=self._device_changed, **device)
        self.transport = EspTransport(speakers, self.device, server, gate, vad_factory(), listen_s=cfg.listen_s, wake_words=cfg.wake_words,
                                      conversation_max_s=cfg.conversation_max_s, barge_in=cfg.barge_in, on_change=on_change)
        self.transport.playback_mode = lambda: self.playback.mode
        self._recordings = recording_dirs(cfg.recording, env)  # turned off, what was recorded still expires
        recorder = self.transport.recorder = make_recorder(env, [s.identity for s in speakers], consent=cfg.recording.consent,
                                                           people=cfg.people, reply_rate=cfg.tts_sample_rate)
        log.warning("%s", recording_banner(recorder is not None, env))
        if recorder is not None:
            recorder.silent = lambda: bool(getattr(self._brain, "keeps_no_sound", False))
        if cfg.people is not None:
            picker, self._brain = build_people_wiring(
                cfg.people, self._brain, private=cfg.private, unknown_ceiling=cfg.unknown_ceiling,
                recorder=recorder, picker=picker, playback_mode=lambda: self.playback.mode,
                turn_source=self._turn_source_for_picker,
                reserved_names=(cfg.core.device_id, cfg.room),
                clock=clock,
            )
        self._voice_problem: str | None = getattr(picker, "voice_problem", None)
        if self._voice_problem and recorder is not None and recorder.needs_voices:
            log.error("NOT RECORDING: recording one account needs voice recognition, which is not there")
        policy = ResetPolicy(BargeIn(min_speech_ms=cfg.barge_in_ms, ignore_ms=ECHO_SETTLE_MS) if cfg.barge_in else None)
        policy.transport = self.transport
        voices_apart = cfg.people is not None or picker is not None
        _, unfinished_wait_s = turn_patience(cfg.turn_detector, cfg.unfinished_wait_s, voices_apart=voices_apart)
        try:
            segmenter_factory = build_segmenter_factory(cfg.turn_detector, preload=True, voices_apart=voices_apart)
        except TurnDetectorError as exc:
            raise ConfigError(str(exc)) from exc
        self.core = VoiceCore(
            transcriber=transcriber,
            synthesizer=spoken_voice(tts or (None if cfg.tts is None else WyomingSynthesizer(cfg.tts.host, cfg.tts.port, voice=cfg.tts_voice, sample_rate=cfg.tts_sample_rate)),
                                     cfg.hosted_voice, env, sample_rate=cfg.tts_sample_rate),
            brain=self._brain, policy=policy, vad_factory=vad_factory, segmenter_factory=segmenter_factory, keep_history=False, guard_s=0.0, wake_gate=gate,
            person_picker=picker, open_room=True, barge_words=cfg.barge_in_min_words if cfg.barge_in else 0,
            barge_pause=False,  # the firmware cannot pause a reply: it plays on until there are words
            reply_target_words=cfg.target_words, reply_detail_words=cfg.detail_words,
            stream_first_sentence=cfg.stream_first_sentence, unfinished_wait_s=unfinished_wait_s, on_event=self._event,
            announce_wait_s=cfg.announce_wait_s)
        self.transport.on_cut, self.transport.floor = self.core.interrupt, self.core.floor
        self.transport.more_to_hear = self.core.has_more_to_hear
        self.transport.on_abandon = self.core.abandon
        self.transport.on_mic_closed = self.core.microphone_closed
        self.transport.on_listen_start = self._listen_start
        self.transport.on_listen_end = self._listen_end
        if callable(plays_here := getattr(self._brain, "plays_here", None)):
            self.transport.plays_here = lambda: bool(plays_here())
        self.core_problem: str | None = "connecting to the core" if hasattr(self._brain, "ensure_connected") else None

    def _listen_start(self, acct: str, src: str) -> None:
        if callable(fn := getattr(self._brain, "listen_start", None)):
            fn(acct, src)

    def _listen_end(self) -> None:
        if callable(fn := getattr(self._brain, "listen_end", None)):
            fn()

    def _turn_source_for_picker(self) -> TurnSource:
        # Use the source captured when this turn started, so a later button press cannot reclassify an earlier turn.
        captured = self._turn_source_var.get()
        return self.transport.turn_source if captured is None else captured

    def _event(self, event: str, detail: str) -> None:
        if event == "turn":
            if detail == "start":
                self.transport.turn_started()
                src = self.transport.turn_source
                self._turn_source_var.set(src)
                self._button_wake_off = self.wake_words_off_reason() if src is TurnSource.BUTTON else None
            else:
                self.transport.outcome = detail
                self.transport.turn_ended()
                if detail in ("heard", "cut") and self._button_wake_off is not None:
                    log.warning("button press answered while %s", self._button_wake_off)
                self._button_wake_off = None
                self._turn_source_var.set(None)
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

    def _device_changed(self) -> None:
        if self._button_pending_log and self.playback.mode == "button":
            active = getattr(self.device, "wake_words_active", None)
            if active == []:
                self._button_pending_log = False
                source = self._playback_source_label()
                if getattr(self.device, "wake_words_switched_off", False):
                    log.warning("playback mode on (button): wake words are off because of %s", source)
                else:
                    log.warning("playback mode on (button): wake words are off on the device (none active) (source: %s)", source)
        self._on_change()

    def _playback_source_label(self) -> str:
        return ", ".join(self.cfg.playback.sources) or "playback source"

    def wake_words_off_reason(self) -> str | None:
        if getattr(self.device, "wake_words_active", None) != []:
            return None
        if self.playback.mode == "button" and getattr(self.device, "wake_words_switched_off", False):
            return f"wake words are off because of {self._playback_source_label()}"
        return "wake words are off on the device (none active)"

    def state_line(self) -> str:
        t = self.transport
        if t.problem is not None:
            return f"NO DEVICE    {t.problem}"
        if self.device.muted:
            state = "MUTED        its microphone is off (the switch on its side)"
        else:
            state = {Phase.IDLE: "ASLEEP       say its wake word or press its button", Phase.LISTENING: "LISTENING",
                     Phase.THINKING: "THINKING", Phase.SPEAKING: "SPEAKING"}[t.phase]
        if self._voice_problem:
            state += "   [NO VOICE RECOGNITION: every voice is unknown, see the log]"
        reason = self.wake_words_off_reason()
        if self.playback.mode == "button":
            playback_note = f"   [PLAYBACK MODE: button - {reason}]" if reason else "   [PLAYBACK MODE: button]"
        elif self.playback.mode != "off":
            playback_note = f"   [PLAYBACK MODE: {self.playback.mode}]" + (f"   [{reason}]" if reason else "")
        else:
            playback_note = f"   [{reason}]" if reason else ""
        return state + (f"   [{self.core_problem}]" if self.core_problem else "") + (
            "" if t.recorder is None else "   [NOT RECORDING: it failed, see the log]"
            if t.recorder.failed or (self._voice_problem and t.recorder.needs_voices) else "   [RECORDING]") + (
            "   [NOT EVERYONE IS RECORDED while the core debugs]" if getattr(self._brain, "sound_not_saved", False) else "") + playback_note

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
            await asyncio.sleep(PLACE_REFUSED_RETRY_S if problem and problem.startswith("core refused:") else RECONNECT_S)

    def _transition_mode(self, mode: str) -> tuple[str, str] | None:
        if mode == self._last_mode:
            return None
        old, self._last_mode = self._last_mode, mode
        if old != "button" and mode != "button":
            source = self._playback_source_label()
            if mode != "off":
                log.info("playback mode on (%s): because of %s", mode, source)
            else:
                log.info("playback mode off (source: %s)", source)
        self._on_change()
        return (old, mode) if (old == "button" or mode == "button") else None

    def _playback_heard(self, on: bool) -> None:
        was = self._playing
        self._playing = on
        self.playback.heard(on)
        self.transport.playback_began()
        if on and self._playback_over is not None:
            self._playback_over.cancel()
            self._playback_over = None
        if was and not on:  # the mode ends by itself when its time is over: look again then (each connection says the same)
            self._playback_over = asyncio.get_running_loop().call_later(self.cfg.playback.linger_s + 0.1, self._playback_expired)
        self._follow_playback(self._transition_mode(self.playback.mode))

    def _playback_expired(self) -> None:
        self._playback_over = None
        self._follow_playback(self._transition_mode(self.playback.mode))

    def _follow_playback(self, transition: tuple[str, str] | None) -> None:
        task = asyncio.create_task(self._run_follow_playback(transition))
        self._following.add(task)
        task.add_done_callback(self._following.discard)

    async def _run_follow_playback(self, transition: tuple[str, str] | None) -> None:
        async with self._follow_lock:
            was_switched_off = bool(getattr(self.device, "wake_words_switched_off", False))
            await self.transport.follow_playback()
            if transition is None:
                return
            _old, mode = transition
            source = self._playback_source_label()
            active = getattr(self.device, "wake_words_active", None)
            switched_off = bool(getattr(self.device, "wake_words_switched_off", False))
            if mode == "button":
                if not getattr(self.device, "up", True):
                    self._button_pending_log = True
                    log.info("playback mode on (button): waiting for device to switch wake words off (source: %s)", source)
                elif switched_off and active == []:
                    self._button_pending_log = False
                    log.warning("playback mode on (button): wake words are off because of %s", source)
                elif active == []:
                    self._button_pending_log = False
                    log.warning("playback mode on (button): wake words are off on the device (none active) (source: %s)", source)
                else:
                    self._button_pending_log = False
                    log.warning("playback mode on (button): wake words were not switched off on the device (source: %s)", source)
            elif was_switched_off and not switched_off and active:
                self._button_pending_log = False
                log.warning("playback mode off: wake words are back on (source: %s)", source)
            elif was_switched_off and active == []:
                self._button_pending_log = False
                log.warning("playback mode off: wake words are still off on the device (source: %s)", source)
            else:
                self._button_pending_log = False
                log.info("playback mode off (source: %s)", source)
            self._on_change()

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
            if self._playback_over is not None:
                self._playback_over.cancel()
                self._playback_over = None
            for keeper in keepers:
                keeper.cancel()
            await asyncio.gather(*keepers, return_exceptions=True)
            if (close := getattr(self._brain, "close", None)) is not None:
                await close()  # the keeper may have opened it again
