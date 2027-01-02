"""The On My Say-So voice agent: wires config, the Wyoming STT/TTS plugins and the shim's LLM into a LiveKit session."""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Callable, Mapping
from typing import Any

from livekit.agents import Agent, AgentServer, AgentSession, JobContext, TurnHandlingOptions, room_io
from livekit.agents.types import NOT_GIVEN
from livekit.plugins import openai as lk_openai
from livekit.plugins import silero
from onmysayso_voice.speakerid.policy import VoiceChannel
from onmysayso_voice.transport import BargeIn, TranscriptWakeDetector, VoiceActivity, VoiceCore, WakeGate
from onmysayso_voice.turn_config import TurnDetectorError, build_segmenter_factory, turn_patience
from onmysayso_voice.transport.raw_audio import RecordingStatus

from onmysayso_client.core_brain import CoreBrain
from onmysayso_client.people import build_people_wiring
from onmysayso_client.recording import check_recording_env, records_everyone
from onmysayso_client.settings import ConfigError, secret, spoken_voice
from livekit_agent.brain import ShimBrain
from livekit_agent.config import Config, load_config, wake_word_status_line
from livekit_agent.encryption import encryption_for
from livekit_agent.lk_transport import LiveKitTransport, directory_resolver
from livekit_agent.silero_gate import SileroVoice
from livekit_agent.wyoming_stt import WyomingSTT
from livekit_agent.wyoming_tts import WyomingTTS

log = logging.getLogger("livekit_agent")

# The persona and tools come from the shim (apps/ha-voice-shim); these instructions only frame the room.
INSTRUCTIONS = "You are Librarian, speaking in a live voice room. Keep replies to one or two short spoken sentences."


def room_options_for(enc: Any) -> Any:
    """Session room options. The shared key covers media only: transcripts published as ``lk.transcription`` text
    streams (and text input) are not encrypted by it, so an encrypted room gets neither. A plaintext room keeps the
    defaults."""
    if enc is None:
        return NOT_GIVEN
    return room_io.RoomOptions(text_output=False, text_input=False)


def serves(cfg: Config, room: str) -> bool:
    return room in cfg.rooms


def build_session(cfg: Config, vad: Any, environ: Mapping[str, str] | None = None) -> AgentSession:
    """Turn detection is VAD with barge-in. Hook a custom detector (DuplexJev) in with turn_detection="manual".

    This path uses ``AgentSession`` against the OpenAI-compatible shim endpoint (no core-py ``hello``/``hello.ok``
    handshake), so policy-gated ``stt_hints`` are not applied here. Use ``engine = "core"`` with ``brain = "core"``
    for core-managed word hints.
    """
    log.info("livekit session path: core stt_hints off (uses AgentSession/shim without core-py handshake)")
    stt = WyomingSTT(cfg.stt.host, cfg.stt.port, language=cfg.stt_language).streaming(vad)
    if cfg.tts is None:
        raise ConfigError("[tts] is required for [agent] engine = 'session'")
    tts = WyomingTTS(cfg.tts.host, cfg.tts.port, voice=cfg.tts_voice, sample_rate=cfg.tts_sample_rate)
    llm = lk_openai.LLM(model=cfg.llm_model, base_url=cfg.llm_base_url,
                        api_key=secret(cfg.llm_api_key_env, environ) or "none")
    turns: TurnHandlingOptions = {"turn_detection": "vad",
                                  "interruption": {"enabled": True, "min_duration": cfg.min_interruption_duration}}
    return AgentSession(stt=stt, tts=tts, llm=llm, vad=vad, turn_handling=turns)


def voice_gate_for(cfg: Config) -> Callable[[], VoiceActivity] | None:
    """The speech model that must call an overlap a voice before it is transcribed; None when nothing would use it."""
    if not cfg.barge_in or cfg.barge_in_min_words == 0 or cfg.barge_in_voice_ms == 0:
        return None
    try:
        SileroVoice()  # load the model now: a missing runtime must not surface in the middle of a call
    except Exception as e:  # noqa: BLE001 - the word check still stands without it; said once per call, by type
        log.warning("barge-in speech model unavailable (%s): noise is filtered by the word check only", type(e).__name__)
        return None
    return SileroVoice


def build_core(cfg: Config, environ: Mapping[str, str] | None = None, *, room: str = "",
               picker: Any | None = None, clock: Callable[[], float] | None = None) -> VoiceCore:
    """The transport-neutral core on this site's Wyoming STT/TTS and configured brain (``ShimBrain`` by default, or
    ``CoreBrain`` when ``[agent] brain = "core"``). Every transport (LiveKit room, Matrix and others) runs the same
    core; mute-while-playing is the default echo policy."""
    stt = WyomingSTT(cfg.stt.host, cfg.stt.port, language=cfg.stt_language)
    tts = None if cfg.tts is None else WyomingTTS(cfg.tts.host, cfg.tts.port, voice=cfg.tts_voice, sample_rate=cfg.tts_sample_rate)
    policy = BargeIn(min_speech_ms=cfg.barge_in_ms) if cfg.barge_in else None
    voice_gate = voice_gate_for(cfg)
    # One gate per call (build_core runs per call): the mode a voice switches it to dies with the call.
    gate = WakeGate(TranscriptWakeDetector(cfg.wake_phrases), mode=cfg.wake_mode_for(room), idle_s=cfg.wake_idle_s)
    voices_apart = picker is not None or (
        cfg.brain == "core" and (
            cfg.people is not None or (cfg.core is not None and cfg.core.voice_check != "off")
        )
    )
    _, unfinished_wait_s = turn_patience(cfg.turn_detector, 0.8, voices_apart=voices_apart)
    try:
        segmenter_factory = build_segmenter_factory(cfg.turn_detector, preload=True, voices_apart=voices_apart)
    except TurnDetectorError as exc:
        raise ConfigError(str(exc)) from exc
    if cfg.brain == "core":
        if cfg.core is None:
            raise ConfigError("[agent] brain = 'core' requires the [core] section")
        checker = None
        if cfg.core.voice_check == "windows":
            from pathlib import Path

            from onmysayso_voice.speakerid.embedders import ModelMissing, load_embedder
            from onmysayso_voice.speakerid.policy import ProfileStore, relearn_notice
            from onmysayso_voice.speakerid.turn_check import WindowTurnChecker

            if not cfg.core.voice_model or not cfg.core.voice_profiles:
                raise ConfigError("[core] voice_model and voice_profiles are required for windows")
            try:
                import numpy as np

                embed = load_embedder(cfg.core.voice_model)
                profiles = ProfileStore.load(Path(cfg.core.voice_profiles).expanduser(), reads=getattr(embed, "front_end", ""))
                if profiles.ignored:
                    raise ConfigError(f"could not load core voice checker: {relearn_notice(len(profiles.ignored))}")
                if not profiles.roles:
                    raise ValueError("no enrolled profiles")
                if any(label not in profiles.roles for label in cfg.core.voice_labels.values()):
                    raise ValueError("configured voice label is not enrolled")
                # Check model/profile compatibility at startup, before accepting calls.
                probe = np.random.default_rng(0).normal(0, .02, 32000)
                if not all(math.isfinite(score) for score in profiles.scores(embed(probe)).values()):
                    raise ValueError("invalid voice profile scores")
                checker = WindowTurnChecker(embed, profiles, voice_labels=cfg.core.voice_labels)
            except ConfigError:
                raise
            except (ModelMissing, ImportError) as exc:
                raise ConfigError(f"could not load core voice checker: {exc}") from exc
            except Exception as exc:  # fail closed if the local model or profiles cannot load
                raise ConfigError(f"could not load core voice checker ({type(exc).__name__})") from exc
        token = secret(cfg.core.token_env, environ)
        if token is None:
            raise ConfigError(f"set {cfg.core.token_env} in the environment (the core gateway device token)")
        hint_cb = getattr(stt, "set_hints", None)
        brain: Any = CoreBrain(cfg.core, token, room=room, satellite_kind="matrix_call", records_all=records_everyone(environ),
                               stt_host=cfg.stt.host,
                               on_stt_hints=hint_cb if callable(hint_cb) else None)
        person_picker: Any | None = None
        if cfg.people is not None:
            person_picker, brain = build_people_wiring(
                cfg.people, brain, private=False, unknown_ceiling=cfg.unknown_ceiling,
                picker=picker, channel=VoiceChannel.CALL, default_account_fallback=True,
                reserved_names=(cfg.core.device_id, room) if room else (cfg.core.device_id,),
                clock=clock if clock is not None else time.monotonic,
            )
        try:
            timeout_s = float((os.environ if environ is None else environ).get("ONMYSAYSO_QUESTIONS_HESITATION_S", "8"))
        except (TypeError, ValueError) as exc:
            raise ConfigError("ONMYSAYSO_QUESTIONS_HESITATION_S must be positive") from exc
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ConfigError("ONMYSAYSO_QUESTIONS_HESITATION_S must be positive")
        return VoiceCore(transcriber=stt, synthesizer=spoken_voice(tts, cfg.hosted_voice, environ, sample_rate=cfg.tts_sample_rate), brain=brain, turn_checker=checker,
                         person_picker=person_picker,
                         guard_s=cfg.echo_guard_s,
                         drain_timeout_s=cfg.playout_timeout_s, announce_wait_s=cfg.announce_wait_s, keep_history=False, segmenter_factory=segmenter_factory,
                         raw_audio_dir=(os.environ if environ is None else environ).get("ONMYSAYSO_RAW_AUDIO_DIR"),
                         raw_audio_account=(os.environ if environ is None else environ).get("ONMYSAYSO_RAW_AUDIO_ACCOUNT"),
                         game_timeout_s=timeout_s, policy=policy, wake_gate=gate,
                         reply_target_words=cfg.reply_target_max_words, reply_absolute_words=cfg.reply_absolute_max_words,
                         reply_detail_words=cfg.reply_detail_max_words, stream_first_sentence=cfg.stream_first_sentence,
                         unfinished_wait_s=unfinished_wait_s,
                         rest_min_score=cfg.core.reidentify_min_score, barge_words=cfg.barge_in_min_words,
                         barge_verify_ms=cfg.barge_in_verify_ms, voice_gate=voice_gate, barge_voice_ms=cfg.barge_in_voice_ms,
                         barge_pause=cfg.barge_in_pause,
                         on_event=lambda event, detail: brain.set_stream_duck(detail == "start") if event == "hearing" else None)
    log.info("livekit core path with brain='shim': core stt_hints off (no core-py handshake)")
    llm = lk_openai.LLM(model=cfg.llm_model, base_url=cfg.llm_base_url,
                        api_key=secret(cfg.llm_api_key_env, environ) or "none")
    if tts is None:  # the config asks for [tts] unless the core says what stays home
        raise ConfigError("[tts] is required for [agent] brain = 'shim'")
    return VoiceCore(transcriber=stt, synthesizer=tts, brain=ShimBrain(llm, INSTRUCTIONS, room), guard_s=cfg.echo_guard_s,
                     drain_timeout_s=cfg.playout_timeout_s, announce_wait_s=cfg.announce_wait_s, policy=policy, wake_gate=gate, segmenter_factory=segmenter_factory, barge_words=cfg.barge_in_min_words,
                     barge_verify_ms=cfg.barge_in_verify_ms, voice_gate=voice_gate, barge_voice_ms=cfg.barge_in_voice_ms,
                     barge_pause=cfg.barge_in_pause)


# Module level, not a closure: job processes are spawned and the entrypoint must be importable by name.
server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    cfg = load_config()  # each job reads the site config again (LIVEKIT_AGENT_CONFIG)
    room = ctx.room.name
    if not serves(cfg, room):
        log.info("ignoring room %s: not in [rooms] names", room)
        ctx.shutdown("room not served")
        return
    enc = encryption_for(cfg, room)
    log.info("joining room %s (%s)", room, "e2ee" if enc else "PLAINTEXT")
    log.info("%s", wake_word_status_line(cfg, room=room))
    await ctx.connect(encryption=enc)
    if cfg.engine == "core":  # hears every participant (the session below hears one); one reply voice
        transport = LiveKitTransport(ctx.room, directory_resolver(cfg.participants), agent_identity=ctx.room.local_participant.identity,
                                     playback_rate=cfg.tts_sample_rate)
        core = build_core(cfg, room=room)
        await core.run(transport)
        return
    session = build_session(cfg, silero.VAD.load())

    @session.on("user_input_transcribed")
    def _heard(ev: Any) -> None:  # metadata only: transcripts are household content and stay out of logs
        if getattr(ev, "is_final", False):
            log.info("heard a turn (%d chars) from %s", len(ev.transcript), getattr(ev, "speaker_id", None) or "?")

    await session.start(agent=Agent(instructions=INSTRUCTIONS), room=ctx.room, room_options=room_options_for(enc))


def export_worker_env(cfg: Config) -> None:
    """The LiveKit worker reads LIVEKIT_URL, LIVEKIT_API_KEY and LIVEKIT_API_SECRET; map ours onto them."""
    creds = {std: secret(name) for std, name in (("LIVEKIT_API_KEY", cfg.api_key_env),
                                                  ("LIVEKIT_API_SECRET", cfg.api_secret_env))}
    if missing := [name for std, name in (("LIVEKIT_API_KEY", cfg.api_key_env), ("LIVEKIT_API_SECRET", cfg.api_secret_env))
                   if creds[std] is None]:
        # never fall back to a stale LIVEKIT_API_* already in the environment
        raise ConfigError(f"set {' and '.join(missing)} in the environment (the worker credentials)")
    os.environ["LIVEKIT_URL"] = cfg.livekit_url  # the validated config wins over anything already in the environment
    os.environ.update({std: v for std, v in creds.items() if v is not None})


def check_recording(environ: Mapping[str, str] | None = None, *, require: bool = False,
                    cfg: Config | None = None, create: bool = False) -> RecordingStatus:
    """Log (and return) whether whole-call recording is on. A directory without an account (or one that exists and is not
    private 0700 / owned by this user) is a misconfiguration the process refuses to start with; ``require`` also refuses
    when recording is simply off (a trial that must be recorded). When ``create`` is True, a missing directory is created
    with mode 0700. Given the ``cfg`` about to run, a selection that cannot record (only the core engine with the core brain
    builds a recording VoiceCore) reports OFF however the environment is set: ON must mean audio is written."""
    cannot = None
    if cfg is not None and not (cfg.engine == "core" and cfg.brain == "core"):
        cannot = (f"engine={cfg.engine!r} with brain={cfg.brain!r} does not record "
                  "(only engine 'core' with brain 'core' does)")
    status = check_recording_env(environ, log=log, cannot_record=cannot, require=require)
    if status.enabled:
        from pathlib import Path
        env = os.environ if environ is None else environ
        directory = (env.get("ONMYSAYSO_RAW_AUDIO_DIR") or "").strip()
        if create and directory:
            target = Path(directory)
            try:
                target.lstat()
            except FileNotFoundError:
                try:
                    target.mkdir(mode=0o700, parents=True, exist_ok=True)
                except OSError as exc:
                    err = f"cannot create raw audio directory {directory}: {exc}"
                    log.error("call recording OFF (misconfigured): %s", err)
                    raise ConfigError(err) from exc
    return status


def main_config() -> Config:
    return load_config()
