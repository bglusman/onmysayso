"""Wires one satellite: devices, microphone gate, echo policy, and the shared ``VoiceCore`` with ``CoreBrain``. No voice loop here."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np

from onmysayso_client.core_brain import CoreBrain
from onmysayso_client.hearing import TurnSource, check_recorder_account, make_recorder
from onmysayso_client.people import build_people_wiring, saved_speakers_args
from onmysayso_client.recording import check_recording_creatable, check_recording_env, ready_recording_dir, records_everyone
from onmysayso_client.settings import ConfigError, secret, spoken_voice
from onmysayso_client.wyoming_client import WyomingSynthesizer, WyomingTranscriber
from onmysayso_voice.transport import (
    BargeIn, Brain, MuteWhilePlaying, Synthesizer, Transcriber, TranscriptWakeDetector, VoiceActivity, VoiceCore, WakeGate, WakeMatch, is_closer,
)
from onmysayso_voice.transport.core import PersonPicker
from onmysayso_voice.transport.raw_audio import ACCOUNT_ENV, DIR_ENV, EVERYONE, expire_at_startup, recording_banner, recording_dirs, recording_env
from onmysayso_voice.turn_config import TurnDetectorError, build_segmenter_factory, turn_patience
from onmysayso_voice.wakeword import KwsWake, StreamVad
from local_satellite.audio_io import Backend
from local_satellite.config import Config, RoomKind
from local_satellite.echo import SoftwareEcho
from local_satellite.mic_gate import Block, MicGate, WakeSpotter
from local_satellite.transport import GatedPolicy, LocalTransport, wake_tone

log = logging.getLogger("local_satellite")
HEARTBEAT_S = 20.0
RECONNECT_S = 10.0
PRUNE_S = 3600.0
SETTLE_MS = 500  # an echo canceller needs the start of a reply to adapt: speech in it does not cut
REFUSED_RETRY_S = 60.0
PLACE_REFUSED_RETRY_S = 3600.0
OWN_VOICE_MAX_S = 600.0  # longer than any reply, whose end is always reported: this only bounds a bug
CORE_PROBLEMS = {"core_down": "core unreachable", "core_old": "core too old", "not_identified": "core refused this device's account"}


GARBLED_WORDS, WOKEN_S = 5, 15.0  # "okay say so" written as "one might say so"


class _AfterWake(TranscriptWakeDetector):
    """With the wake model trusted: a few words right after it that are nearly a phrase were the phrase, badly written down."""

    def __init__(self, phrases: tuple[str, ...], session: Session) -> None:
        super().__init__(phrases)
        self._said, self._session = phrases, session

    def detect(self, text: str, pcm: bytes) -> WakeMatch | None:
        woken, self._session._woken = self._session._woken, 0.0
        if (match := super().detect(text, pcm)) is not None or not woken or time.monotonic() - woken > WOKEN_S:
            return match
        words = "".join(c for c in text.lower() if c.isalnum() or c.isspace()).split()
        if not words or len(words) > GARBLED_WORDS or is_closer(text):
            return None
        # "okay say so" written as "one might say so" still ends "say so". One word is not enough: "call the librarian".
        ends = any(len(phrase := p.split()) >= 2 and words[-2:] == phrase[-2:] for p in self._said)
        return WakeMatch("") if ends else None


class SileroFrames:
    """Silero as the core's ``VoiceActivity`` (one stream each)."""

    def __init__(self, model: Path) -> None:
        self._vad = StreamVad(model=model)

    def is_speech(self, frame: bytes) -> bool:
        return self._vad.feed(np.frombuffer(frame, "<i2").astype(np.float32) / 32768)


def build_spotter(cfg: Config) -> WakeSpotter | None:
    if cfg.wake != "acoustic":
        return None
    phrases = tuple(dict.fromkeys([p.upper() for p in cfg.phrases] + (["LIBRARIANS"] if "librarian" in cfg.phrases else [])))
    model = cfg.models_dir / "kws" / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
    try:
        return KwsWake(score=cfg.wake_score, threshold=cfg.wake_threshold, phrases=phrases, model_dir=model)
    except FileNotFoundError as e:
        raise ConfigError(f"the wake word model is not at {model} (see the README, Models)") from e
    except ImportError as e:
        raise ConfigError(f"[listening] phrases {', '.join(cfg.phrases)}: a phrase other than \"librarian\" or \"hey librarian\" "
                          "needs the sentencepiece package: run `uv sync --locked --extra wake`") from e


def silero_model(cfg: Config) -> Path:
    path = cfg.models_dir / "silero-vad" / "silero_vad.onnx"
    if not path.exists():
        raise ConfigError(f"the voice activity model is not at {path} (see the README, Models)")
    return path


def recording_check(cfg: Config, environ: Mapping[str, str] | None = None) -> bool:
    """The recorder's start-up rules: refuse a setup that is on but could not record what the owner expects."""
    env = recording_env(cfg.recording, os.environ if environ is None else environ)
    status = check_recording_env(env, log=log)
    if status.enabled:
        if cfg.wake != "acoustic":
            raise ConfigError("recording is on but [listening] wake is not \"acoustic\": everything said in the room would be "
                              f"recorded, all day. Unset {DIR_ENV}")
        people = getattr(cfg, "people", None)
        if people is not None:
            check_recorder_account(env.get(ACCOUNT_ENV, "").strip(), [s.identity for s in cfg.speakers()],
                                   consent=cfg.recording.consent, people=people)
        else:
            if cfg.kind is RoomKind.SHARED and env.get(ACCOUNT_ENV, "").strip() != EVERYONE:
                raise ConfigError(f"recording is on for one account in a shared room, where nobody is identified: nothing would be recorded. "
                                  f"Set {ACCOUNT_ENV} (or [recording] account) to {EVERYONE}")
            if not cfg.recording.consent:
                raise ConfigError("recording is on but [recording] consent is not true: set it once the people who can be heard have "
                                  f"agreed, or unset {DIR_ENV}")
            if (env.get(ACCOUNT_ENV) or "").strip() not in (cfg.account, EVERYONE):
                raise ConfigError(f"recording is on for another account than [room] account: nothing would be recorded. Set {ACCOUNT_ENV} "
                                  "to this device's account")
        check_recording_creatable(env[DIR_ENV].strip())  # last: a setup that is wrong is said first
    return status.enabled


class Session:
    """One running satellite. ``on_change`` is called when ``state_line`` may read differently."""

    def __init__(self, cfg: Config, backend: Backend, *, environ: Mapping[str, str] | None = None,
                 spotter: WakeSpotter | None = None, stt: Transcriber | None = None, tts: Synthesizer | None = None,
                 picker: PersonPicker | None = None, brain: Brain | None = None, vad_factory: Callable[[], VoiceActivity] | None = None,
                 on_change: Callable[[], None] = lambda: None, retry_s: float = 2.0,
                 mic_in_use: Callable[[], str | None] | None = None, call_poll_s: float = 1.0, call_tail_s: float = 5.0,
                 clock: Callable[[], float] = lambda: time.monotonic()) -> None:  # looked up at each use: tests make up time
        """``mic_in_use``: the name of another app that is using a microphone (a call); then this one is closed. None: do not look."""
        env = recording_env(cfg.recording, os.environ if environ is None else environ)
        self.recording = recording_check(cfg, env)
        if self.recording:
            ready_recording_dir(env[DIR_ENV].strip())
        log.warning("%s", recording_banner(self.recording, env))
        self.cfg, self._on_change = cfg, on_change
        roles, introduced = saved_speakers_args(cfg.people) if cfg.people is not None else (None, None)
        speakers = cfg.speakers(roles=roles, introduced=introduced)
        transcriber = stt or WyomingTranscriber(cfg.stt.host, cfg.stt.port, language=cfg.stt_language)
        hint_cb = getattr(transcriber, "set_hints", None)
        if brain is None:
            token = secret(cfg.core.token_env, env)
            if token is None:
                raise ConfigError(f"set {cfg.core.token_env} in the environment (this device's own token for the core)")
            brain = CoreBrain(replace(cfg.core, heartbeat_s=HEARTBEAT_S), token, room=cfg.room, in_house=True,
                              satellite_kind="computer",
                              records_all=records_everyone(env, [s.identity for s in speakers]),
                              stt_host=cfg.stt.host,
                              on_stt_hints=hint_cb if callable(hint_cb) else None)
        self._brain = brain
        self._recorder = (make_recorder(env, [s.identity for s in speakers], consent=cfg.recording.consent,
                                        people=cfg.people, reply_rate=cfg.tts_sample_rate)
                          if self.recording and cfg.people is not None else None)
        if cfg.people is not None:
            picker, self._brain = build_people_wiring(
                cfg.people, self._brain, private=cfg.kind is RoomKind.PRIVATE, unknown_ceiling=cfg.unknown_ceiling,
                recorder=self._recorder, picker=picker, turn_source=lambda: TurnSource.FOLLOWUP,
                reserved_names=(cfg.core.device_id, cfg.room),
                clock=clock,
            )
        self._voice_problem: str | None = getattr(picker, "voice_problem", None)
        if self._voice_problem and self._recorder is not None and self._recorder.needs_voices:
            log.error("NOT RECORDING: recording one account needs voice recognition, which is not there")
        if vad_factory is None:
            silero = silero_model(cfg)
            vad_factory = lambda: SileroFrames(silero)
        if spotter is None:
            spotter = build_spotter(cfg)
        self._woken = 0.0  # when the wake model last fired, until what was said then has been looked at
        detector = _AfterWake(cfg.phrases, self) if cfg.trust_wake else TranscriptWakeDetector(cfg.phrases)
        self.wake_gate = WakeGate(detector, mode="always" if cfg.wake == "off" else "wake_word",
                                  idle_s=cfg.idle_s, switchable=False)  # only the config file decides
        self._talking: tuple[int, float] | None = None  # (phrases heard so far, when this conversation began)
        self.gate = MicGate(spotter, vad_factory().is_speech, engaged=self.in_conversation,
                            on_wake=self._woke, on_close=self._listen_closed)
        self._cancels = cfg.echo != "mute"
        gated = GatedPolicy(BargeIn(min_speech_ms=cfg.barge_in_ms, ignore_ms=SETTLE_MS) if self._cancels else MuteWhilePlaying())
        self.transport = LocalTransport(speakers, backend, input_name=cfg.input, output_name=cfg.output, gate=self.gate,
                                        echo=SoftwareEcho() if cfg.echo == "software" else None, on_state=self._device,
                                        retry_s=retry_s)
        self.transport.recorder = self._recorder
        if self._recorder is not None:
            self._recorder.silent = lambda: bool(getattr(self._brain, "keeps_no_sound", False))
        gated.transport = self.transport
        self._tone = wake_tone() if cfg.tone else None
        # Speech over a reply is a candidate: it cuts only when the speech model calls it a voice and it holds that many words.
        checks_voice = self._cancels and cfg.barge_in_min_words > 0 and cfg.barge_in_voice_ms > 0
        voices_apart = cfg.people is not None or picker is not None
        _, unfinished_wait_s = turn_patience(cfg.turn_detector, cfg.unfinished_wait_s, voices_apart=voices_apart)
        try:  # loaded and warmed up now, so that the first speaker does not wait for it
            segmenter_factory = build_segmenter_factory(cfg.turn_detector, preload=True, voices_apart=voices_apart)
        except TurnDetectorError as exc:
            raise ConfigError(str(exc)) from exc
        if tts is None and cfg.tts is not None:
            tts = WyomingSynthesizer(cfg.tts.host, cfg.tts.port, voice=cfg.tts_voice, sample_rate=cfg.tts_sample_rate)
        voice = spoken_voice(tts, cfg.hosted_voice, env, sample_rate=cfg.tts_sample_rate)
        self.core = VoiceCore(
            transcriber=transcriber,
            synthesizer=voice, brain=self._brain, policy=gated, vad_factory=vad_factory, segmenter_factory=segmenter_factory, keep_history=False, guard_s=cfg.guard_s,
            raw_audio_dir=env.get(DIR_ENV) if self.recording and cfg.people is None else None,
            raw_audio_account=env.get(ACCOUNT_ENV) if self.recording and cfg.people is None else None, wake_gate=self.wake_gate,
            person_picker=picker, open_room=True,
            reply_target_words=cfg.target_words, reply_detail_words=cfg.detail_words,
            stream_first_sentence=cfg.stream_first_sentence, unfinished_wait_s=unfinished_wait_s, announce_wait_s=cfg.announce_wait_s, barge_words=cfg.barge_in_min_words,
            barge_verify_ms=cfg.barge_in_verify_ms, barge_voice_ms=cfg.barge_in_voice_ms, barge_pause=cfg.barge_in_pause,
            voice_gate=vad_factory if checks_voice else None, on_event=self._event)
        self.transport.more_to_hear = self.core.has_more_to_hear
        self._awaiting_until = 0.0  # the wake model or the talk key: what is said next is waited for until then
        self.transport.awaiting = lambda: not (self.muted or self.in_call or self._turns) and time.monotonic() < self._awaiting_until
        self._recordings = recording_dirs(cfg.recording, env)  # turned off, what was recorded still expires
        self._ready = asyncio.Event()  # announcements can be spoken
        self.muted = False
        self.in_call = False
        self._call_app = ""  # who is using the microphone, for the state line
        self._mic_in_use, self._call_poll_s, self._call_tail_s = mic_in_use, call_poll_s, call_tail_s
        self._calls_unknown = False
        self._mic_change = asyncio.Lock()
        self._turns = 0
        self._playing = False
        self._listening = False
        self._called_off = False  # the talk key ended a request that is still being answered: that answer is not spoken
        self._press_expiry: asyncio.TimerHandle | None = None
        self._releases: set[asyncio.Task[None]] = set()
        self._device_problem: str | None = None
        self._core_problem = "connecting to the core" if hasattr(brain, "ensure_connected") else None

    # -- what the loop tells us --------------------------------------------------------------------------------------
    def in_conversation(self) -> bool:
        """No wake phrase is needed right now. Each follow-up keeps the core's window open, so a television or a meeting could
        hold a conversation for ever: it ends ``conversation_max_s`` after the phrase was last said."""
        if self.wake_gate.mode == "always":
            return True
        if not any(self.wake_gate.window_open(s.identity) for s in self.transport.speakers):
            if self._talking is not None and not self.busy:
                self.transport.reset_ear()
            self._talking = None
            self.transport.pressed = False
            return False
        wakes, now = self.wake_gate.counts["wakes"], time.monotonic()
        if self._talking is None or self._talking[0] != wakes:
            self._talking = (wakes, now)
        if now - self._talking[1] < self.cfg.conversation_max_s:
            return True
        for s in self.transport.speakers:
            self.wake_gate.close_window(s.identity)  # also where the core alone decides, from the transcript
        self.transport.reset_ear()
        self._talking = None
        return False

    @property
    def busy(self) -> bool:
        """A turn is being answered, or something is being said."""
        return self._playing or self._turns > 0

    def _send_listen_start(self, source: str) -> None:
        self._listening = True
        if callable(fn := getattr(self._brain, "listen_start", None)):
            fn(self.transport.speaker.identity, source)

    def _send_listen_end(self) -> None:
        self._listening = False
        if callable(fn := getattr(self._brain, "listen_end", None)):
            fn()

    def _listen_on(self) -> None:
        """Nothing is being answered or said: is this still a conversation, and does somebody speak in it already?"""
        if self.wake_gate.mode != "always" and self.in_conversation():
            self._send_listen_start("speech" if self.core.hears(self.transport.speaker.identity) else "followup")
        else:
            self._send_listen_end()

    def _listen_closed(self) -> None:
        if not self._turns and not self._playing:
            self._send_listen_end()

    def _woke(self) -> None:
        self.transport.reset_ear()
        self.transport.pressed = False
        self._awaiting_until = time.monotonic() + self.cfg.idle_s
        self._send_listen_start("wake")
        if self.cfg.trust_wake:  # open the conversation now: the transcript need not repeat the phrase
            self._woken = time.monotonic()
            self.wake_gate.open_window(self.transport.speaker.identity, self.cfg.idle_s, woke=True)
        if self._tone is not None:
            self.transport.tone(self._tone)
        self._on_change()

    def _event(self, event: str, detail: str) -> None:
        if event == "ready":
            self._ready.set()
        elif event == "turn":
            if detail == "start":
                self._turns += 1
                self.gate.turn_started()
                self._answer_again()  # what was called off is over: this is a new request
            else:
                self._turns = max(0, self._turns - 1)
                self.gate.turn_ended()
                if detail not in ("empty", "echo"):  # a noise leaves it waiting for what the key was pressed for
                    self.transport.pressed = False
                    self._awaiting_until = 0.0
                if not self._turns:
                    self._answer_again()
                if detail == "window_closed":
                    for s in self.transport.speakers:
                        self.wake_gate.close_window(s.identity)
                    if not self._turns:
                        self.transport.reset_ear()
                        self._send_listen_end()
                elif not self._turns:
                    self.transport.sync_ear()
                    if not self._playing:
                        self._listen_on()
        elif event == "person":
            self.transport.talking_with(detail, active=self._turns == 1)
        elif event == "announce":
            if not self._turns:
                self.transport.announcing_for(detail)
        elif event == "holding":  # the rest of a sentence may still come: the microphone stays open for it
            (self.gate.turn_started if detail == "start" else self.gate.turn_ended)()
        elif event == "hearing":
            if self._listening and not self._turns and not self._playing:
                self._send_listen_start("speech" if detail == "start" else "followup")
        elif event == "speech":
            self._playing = detail == "start"
            self.gate.speech(self._playing)
            if self._playing:
                self.transport.pressed = False  # what is heard after something was said is a follow-up like any other
                if self._listening:
                    self._send_listen_start("speaking")
            elif not self._turns:
                self._listen_on()
            if not self._cancels:
                if self._playing:
                    self.gate.block(Block.OWN_VOICE, OWN_VOICE_MAX_S)
                else:
                    delay = self.transport.audio.delay_s
                    self.gate.unblock(Block.OWN_VOICE, self.cfg.guard_s + delay, echo_s=delay)
        self._on_change()

    def _device(self, problem: str | None) -> None:
        self._device_problem = problem
        self._on_change()

    # -- state for the owner ---------------------------------------------------------------------------------------
    def state_line(self) -> str:
        if self._device_problem is not None:
            return f"NO AUDIO     {self._device_problem}; waiting for it"
        if self.muted:
            state = "MUTED        the microphone is closed"
        elif self.in_call:
            state = f"ON A CALL    {self._call_app} is using the microphone, so this one is closed"
        elif self._playing:
            state = "SPEAKING"
        elif self._turns and not self._called_off:
            state = "THINKING"
        elif self.wake_gate.mode == "always":
            state = "OPEN         answering everything it hears"
        elif self.cfg.wake == "transcript":
            state = "LISTENING    everything is transcribed to find the wake phrase"
        elif self.gate.is_open or self.in_conversation():
            state = "LISTENING    go ahead, no wake word needed"
        else:
            state = f"ASLEEP       say \"{self.cfg.phrases[0].capitalize()}\""
        if self._calls_unknown:
            state += "   [cannot tell when a call is on: mute it yourself]"
        if self._voice_problem:
            state += "   [NO VOICE RECOGNITION: every voice is unknown, see the log]"
        if self.transport.microphone_silent and not self.muted and not self.in_call:
            state += "   [the microphone gives only silence: is it allowed for this terminal in System Settings, Privacy?]"
        rec_failed = self._recorder.failed if self._recorder is not None else self.core.recording_stopped
        rec_deaf = self._voice_problem and self._recorder is not None and self._recorder.needs_voices
        return state + (f"   [{self._core_problem}]" if self._core_problem else "") + (
            "" if not self.recording else "   [NOT RECORDING: it failed, see the log]" if rec_failed or rec_deaf else "   [RECORDING]") + (
            "   [NOT RECORDED while the core debugs]" if getattr(self._brain, "sound_not_saved", False) else "")

    # -- control -----------------------------------------------------------------------------------------------------
    async def set_mute(self, on: bool) -> None:
        self.muted = on
        await self._apply_mic()

    async def _apply_mic(self) -> None:
        """The microphone is open only when neither the owner nor a call wants it closed: the end of one does not undo the other."""
        async with self._mic_change:
            # What is said after this needs the phrase again. Also when it opens: a turn that was still being transcribed, or a
            # timer, may have opened the window meanwhile.
            for s in self.transport.speakers:
                self.wake_gate.close_window(s.identity)
            self.transport.reset_ear()
            self.transport.pressed = False
            if self.muted or self.in_call:
                self._send_listen_end()
                self.core.microphone_closed()
            await self.transport.mute(self.muted or self.in_call)
        self._on_change()

    async def _look_for_call(self) -> str | None:
        assert self._mic_in_use is not None
        try:
            found = await asyncio.to_thread(self._mic_in_use)
        except Exception as e:  # noqa: BLE001 - the satellite still works; the state line says calls are not noticed
            if not self._calls_unknown:
                log.warning("cannot tell whether another app uses the microphone: %s: %s", type(e).__name__, e)
            self._calls_unknown = True
            return None
        self._calls_unknown = False
        return found

    async def _yield_to_calls(self) -> None:
        """Close the microphone and stop talking while another app uses one; open it again a little after that ends (an app that
        changes its device lets go for a moment)."""
        last = time.monotonic()
        while True:
            await asyncio.sleep(self._call_poll_s)
            if app := await self._look_for_call():
                last = time.monotonic()
                if app != self._call_app:
                    self._call_app = app
                    self._on_change()
                if not self.in_call:
                    self.in_call = True
                    await self.core.hold_replies(True)
                    await self._apply_mic()
            elif self.in_call and time.monotonic() - last >= self._call_tail_s:
                self.in_call = False
                await self.core.hold_replies(self._called_off)  # the talk key may still hold an answer back
                await self._apply_mic()

    async def press(self) -> None:
        """The talk key, which does what the button on a room speaker does. Idle: listen without the wake phrase, as the default
        speaker of this microphone (pressing says nothing about who it is), until something is said or ``idle_s`` passes. While
        it listens, thinks or talks: end that; what was being said is dropped, and an answer still to come is not spoken. It never
        opens a microphone that is muted or closed for a call."""
        why = ("muted" if self.muted else "on a call" if self.in_call
               else "no audio" if self._device_problem is not None or not self.transport.audio.up else None)
        if why is not None:
            log.warning("the talk key does nothing now: %s", why)
            return
        listening = self.wake_gate.mode != "always" and (
            self.in_conversation() or (self.cfg.wake == "acoustic" and self.gate.is_open))
        if self._playing or (self._turns and not self._called_off) or listening:
            await self._end()
        else:
            self._start_listening()
        self._on_change()

    def _start_listening(self) -> None:
        self._talking, self._woken = None, 0.0
        self.transport.reset_ear()
        self.transport.pressed = True
        self._awaiting_until = time.monotonic() + self.cfg.idle_s
        self._send_listen_start("button")
        self.wake_gate.open_window(self.transport.speaker.identity, self.cfg.idle_s)  # which also opens the microphone gate
        if self._tone is not None:
            self.transport.tone(self._tone)
        self._forget_expiry()
        self._press_expiry = asyncio.get_running_loop().call_later(self.cfg.idle_s, self._press_expired)

    def _press_expired(self) -> None:
        """Nothing came of the key. Without an acoustic wake word the gate never closes, so nothing else would say so."""
        self._press_expiry = None
        if not self.busy and (self.wake_gate.mode == "always" or not self.in_conversation()):
            self.transport.pressed = False
            self._send_listen_end()
            self._on_change()

    def _forget_expiry(self) -> None:
        if self._press_expiry is not None:
            self._press_expiry.cancel()
            self._press_expiry = None

    async def _end(self) -> None:
        self._forget_expiry()
        for s in self.transport.speakers:
            self.wake_gate.close_window(s.identity)
        self.transport.pressed, self._talking = False, None
        self._awaiting_until = 0.0
        self.transport.drop_heard()
        self.transport.reset_ear()
        self.core.abandon()  # also a request that has not become a turn yet
        self.core.microphone_closed()  # and the unfinished sentence it may be the rest of
        if self._turns:
            self._called_off = True
            await self.core.hold_replies(True)
        await self.core.interrupt()  # also a timer, which ``hold_replies`` leaves alone
        self._send_listen_end()

    def _answer_again(self) -> None:
        """Lift what the talk key held back, unless a call holds replies too."""
        if self._called_off:
            self._called_off = False
            release = asyncio.get_running_loop().create_task(self.core.hold_replies(self.in_call))
            self._releases.add(release)
            release.add_done_callback(self._releases.discard)

    async def interrupt(self) -> None:
        """Stop talking (the keyboard's "stop", for a setup that cannot hear one)."""
        await self.core.interrupt()

    def quit(self) -> None:
        self.transport.hang_up()

    async def _stay_connected(self) -> None:
        connect = getattr(self._brain, "ensure_connected", None)
        await self._ready.wait()  # the core hands over a timer that is overdue as soon as it is connected, and only once
        while connect is not None:
            answers = [await connect(s.identity) for s in self.transport.speakers]  # all of them: a timer can be anyone's
            problem = next((a for a in answers if a), None)
            shown = CORE_PROBLEMS.get(problem, problem) if problem else None
            if shown != self._core_problem:
                self._core_problem = shown
                self._on_change()
            retry_s = (
                PLACE_REFUSED_RETRY_S if problem and problem.startswith("core refused:")
                else REFUSED_RETRY_S if problem == "not_identified"
                else RECONNECT_S
            )
            await asyncio.sleep(retry_s)

    async def _expire_recordings(self) -> None:
        while True:
            await asyncio.sleep(PRUNE_S)
            for directory in self._recordings:
                await asyncio.to_thread(expire_at_startup, directory)

    async def run(self) -> None:
        keepers = [asyncio.create_task(self._stay_connected()), asyncio.create_task(self._expire_recordings())]
        try:
            if self._mic_in_use is not None:
                if app := await self._look_for_call():  # before the microphone is opened at all
                    self.in_call, self._call_app = True, app
                    await self.core.hold_replies(True)
                    await self._apply_mic()
                keepers.append(asyncio.create_task(self._yield_to_calls()))
            await self.core.run(self.transport)
        finally:
            self._forget_expiry()
            self._send_listen_end()
            for keeper in keepers:
                keeper.cancel()
            await asyncio.gather(*keepers, return_exceptions=True)
            if self._recorder is not None:
                self._recorder.close()
                self.transport.recorder = None
            if (close := getattr(self._brain, "close", None)) is not None:
                await close()  # the voice core closed it, but the keeper may have opened it again, and a failed start never got there
