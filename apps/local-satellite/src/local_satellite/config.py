"""Site configuration of one satellite: a TOML file outside the repo (see ``config.example.toml``), validated up front.

``load_config`` raises ``ConfigError`` listing every problem at once. The device token is never in the file: it names the
environment variable that holds it.
"""

from __future__ import annotations

import enum
import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from onmysayso_client.people import (
    PEOPLE_KEYS,
    People,
    people_section,
    people_speakers,
    people_who_line,
    unknown_ceiling_setting,
    voice_ceiling,
)
from onmysayso_voice.transport.raw_audio import RECORDING_KEYS, RecordingSettings, recording_settings
from onmysayso_client.settings import ConfigError, CoreConfig, Endpoint, HostedVoiceConfig, core_section, flag, hosted_voice_section, local_voice, number
from onmysayso_client.settings import STT_KEYS, TTS_KEYS, stt_settings
from onmysayso_voice.speakerid.policy import Role, Tier
from onmysayso_voice.transport import Speaker
from onmysayso_voice.turn_config import TurnDetectorSettings, parse_turn_detector_settings
from local_satellite.echo import ECHO_MODES

CONFIG_ENV = "LOCAL_SATELLITE_CONFIG"
DEFAULT_PATH = "~/.config/onmysayso/satellite.toml"
WAKE_MODES = ("acoustic", "transcript", "off")
DEFAULT_MODELS = "~/.local/share/onmysayso/models"
_KEYS = {
    "device": {"input", "output"},
    "room": {"name", "kind", "account"},
    "people": set(PEOPLE_KEYS),
    "recording": set(RECORDING_KEYS),
    "core": None,  # checked by ``core_section``
    "hosted_voice": None,  # checked by ``hosted_voice_section``
    "stt": set(STT_KEYS),
    "tts": set(TTS_KEYS),
    "listening": {"wake", "trust_wake_model", "allow_pre_wake_transcription", "phrases", "idle_s", "conversation_max_s", "unfinished_wait_s", "announce_wait_s", "tone", "score", "threshold", "models_dir",
                  "turn_silence_s", "turn_detector", "voxturn_model_dir", "turn_detector_eot_threshold", "turn_detector_min_silence_ms", "yield_to_calls", "ignore_apps"},
    "echo": {"mode", "barge_in_ms", "barge_in_min_words", "barge_in_verify_ms", "barge_in_voice_ms", "barge_in_pause", "guard_ms"},
    "reply": {"target_max_words", "detail_max_words", "stream_first_sentence"},
    "keys": {"talk"},
}
TAKEN_KEYS = ("m", "s", "q")  # mute, stop talking, quit


class RoomKind(enum.Enum):
    """Who may be heard. ``PRIVATE``: a room one person uses, so whoever speaks is treated as that person. ``SHARED``: nobody is
    identified, and every speaker gets at most what a guest gets."""

    PRIVATE = "private"
    SHARED = "shared"


@dataclass(frozen=True)
class Config:
    input: str
    output: str
    room: str
    kind: RoomKind
    account: str
    core: CoreConfig
    stt: Endpoint
    stt_language: str
    tts: Endpoint | None  # None: no speech server at home, only the hosted voice
    tts_voice: str | None
    tts_sample_rate: int
    wake: str
    phrases: tuple[str, ...]
    idle_s: float
    conversation_max_s: float
    unfinished_wait_s: float  # how much longer to wait for the rest of a sentence that trails off
    tone: bool
    wake_score: float
    wake_threshold: float
    models_dir: Path
    echo: str
    barge_in_ms: int
    barge_in_min_words: int
    barge_in_verify_ms: int
    barge_in_voice_ms: int
    barge_in_pause: bool
    guard_s: float
    target_words: int
    detail_words: int
    stream_first_sentence: bool
    yield_to_calls: bool  # close the microphone while another app uses one
    ignore_apps: tuple[str, ...]  # apps that may use one without that, by name
    turn_detector: TurnDetectorSettings = field(default_factory=TurnDetectorSettings)
    recording: RecordingSettings = field(default_factory=RecordingSettings)
    trust_wake: bool = False  # what follows a wake the model heard is taken, however the phrase is transcribed
    people: People | None = None
    unknown_ceiling: Tier = Tier.RESTRICTED  # with [people]: what an unclear or unknown voice may do
    hosted_voice: HostedVoiceConfig | None = None  # a hosted voice, for what need not stay home; None: never
    talk_key: str = " "  # the key that does what a room speaker's button does
    announce_wait_s: float = 30.0  # an announcement waits this long at most while something is said to the assistant (0: not at all)

    def speaker(self) -> Speaker:
        """Who this microphone stands for. The core's own device entry is the other half of the limit; this side only lowers."""
        return Speaker(self.account, Tier.ADULT if self.kind is RoomKind.PRIVATE else Tier.RESTRICTED)

    def speakers(self, roles: Mapping[str, Role] | None = None,
                 introduced: Mapping[str, str] | None = None) -> list[Speaker]:
        """Who this microphone can stand for, first the default one. The core's own device entry is the other half of the
        limit; this side only lowers."""
        if self.people is None:
            return [self.speaker()]
        return people_speakers(self.people, self.unknown_ceiling, (self.account,), roles, introduced=introduced)

    def ceiling(self, account: str, roles: Mapping[str, Role] | None, *, recognized: bool,
                introduced: Mapping[str, str] | None = None) -> Tier:
        """What a turn on ``account`` may do where voices are told apart. ``recognized``: whether this turn's voice was taken to be
        somebody's. A voice that was not gets ``unknown_ceiling``, also on an account that is somebody's."""
        assert self.people is not None
        return voice_ceiling(self.people, self.unknown_ceiling, account, roles, recognized=recognized, introduced=introduced)

    def who_line(self) -> str:
        if self.people is not None:
            return people_who_line(self.people, self.unknown_ceiling)
        if self.kind is RoomKind.PRIVATE:
            return (f"PRIVATE ROOM: anyone who speaks here is treated as {self.account!r}, with that person's memory and "
                    "permissions. Use this only in a room that is yours alone.")
        return "SHARED ROOM: nobody is identified here, so every speaker gets guest permissions only."


def _table(raw: dict[str, Any], name: str, errors: list[str]) -> dict[str, Any]:
    t = raw.get(name)
    if t is None:
        return {}
    if not isinstance(t, dict):
        errors.append(f"[{name}] must be a table")
        return {}
    allowed = _KEYS[name]
    if allowed is not None and (unknown := sorted(set(t) - allowed)):
        errors.append(f"[{name}] unknown key(s): {', '.join(unknown)}")
    return t


def _choice(t: dict[str, Any], key: str, name: str, allowed: tuple[str, ...], default: str | None, errors: list[str]) -> str:
    v = t.get(key, default)
    if v is None or str(v).strip().lower() not in allowed:
        errors.append(f"{name} must be one of {', '.join(allowed)}" + ("" if v is None else f", got {v!r}"))
        return allowed[0]
    return str(v).strip().lower()


def parse_config(raw: dict[str, Any]) -> Config:
    errors: list[str] = []
    if unknown := sorted(set(raw) - set(_KEYS)):
        errors.append(f"unknown section(s): {', '.join(unknown)}")
    dev, room, listening, echo, reply, tts, stt = (
        _table(raw, n, errors) for n in ("device", "room", "listening", "echo", "reply", "tts", "stt"))
    names = {k: str(dev.get(k) or "").strip() for k in ("input", "output")}
    for k, v in names.items():
        if not v:
            errors.append(f"[device] {k} is required: a device name from `local-satellite devices`, or \"default\"")
    # No default: whether everyone who speaks is treated as one person has to be a decision, not an accident.
    kind = RoomKind(_choice(room, "kind", "[room] kind", tuple(k.value for k in RoomKind), None, errors))
    people_table = _table(raw, "people", errors)
    people = people_section(people_table, errors) if "people" in raw else None
    unknown_ceiling = unknown_ceiling_setting(people_table, errors) if "people" in raw else Tier.RESTRICTED
    # With [people] only a voice says who somebody is: [room] account is not used.
    account = people.unknown if people is not None else str(room.get("account") or "").strip()
    if not account or account != account.lower() or len(account) > 128:
        errors.append("[room] account is required: the lowercase account name of this device's entry in the core's attested_accounts")
    name = str(room.get("name") or "").strip()
    if not name:
        errors.append("[room] name is required")
    core = core_section(raw, errors)
    if core is None and "core" not in raw:
        errors.append("[core] is required")
    hosted_voice = hosted_voice_section(raw, errors)
    hearing = stt_settings({"stt": stt}, errors)
    tts_ep, tts_voice, rate = local_voice({"tts": tts}, hosted_voice, errors)
    wake = _choice(listening, "wake", "[listening] wake", WAKE_MODES, "acoustic", errors)
    if wake == "transcript" and not flag(listening, "allow_pre_wake_transcription", "[listening] allow_pre_wake_transcription",
                                         False, errors):
        errors.append("[listening] wake = \"transcript\" sends everything said in the room to the speech-to-text server, all day, "
                      "to look for the wake phrase: set allow_pre_wake_transcription = true if that is really wanted")
    raw_phrases = listening.get("phrases", ["librarian", "hey librarian"])
    phrases = tuple(str(p).strip().lower() for p in raw_phrases if str(p).strip()) if isinstance(raw_phrases, list) else ()
    if not phrases:
        errors.append("[listening] phrases must be a list with at least one phrase")
    idle = number(listening, "idle_s", "[listening] idle_s", 20.0, float, errors, positive=True)
    longest = number(listening, "conversation_max_s", "[listening] conversation_max_s", 300.0, float, errors, positive=True)
    unfinished = number(listening, "unfinished_wait_s", "[listening] unfinished_wait_s", 0.8, float, errors, minimum=0)
    announce_wait = number(listening, "announce_wait_s", "[listening] announce_wait_s", 30.0, float, errors, minimum=0)
    score = number(listening, "score", "[listening] score", 2.0, float, errors, positive=True)
    threshold = number(listening, "threshold", "[listening] threshold", 0.15, float, errors, positive=True)
    tone = flag(listening, "tone", "[listening] tone", True, errors)
    trust = flag(listening, "trust_wake_model", "[listening] trust_wake_model", False, errors)
    turn_detector = parse_turn_detector_settings(listening, "[listening]", errors, voices_apart=people is not None)
    calls = flag(listening, "yield_to_calls", "[listening] yield_to_calls", True, errors)
    raw_ignored = listening.get("ignore_apps", [])
    if not isinstance(raw_ignored, list) or not all(isinstance(name, str) and name.strip() for name in raw_ignored):
        errors.append("[listening] ignore_apps must be a list of app names")
        raw_ignored = []
    ignored = tuple(name.strip() for name in raw_ignored)
    echo_mode = _choice(echo, "mode", "[echo] mode", ECHO_MODES, "mute", errors)
    barge = number(echo, "barge_in_ms", "[echo] barge_in_ms", 250, int, errors, positive=True)
    barge_words = number(echo, "barge_in_min_words", "[echo] barge_in_min_words", 2, int, errors, minimum=0)
    barge_verify = number(echo, "barge_in_verify_ms", "[echo] barge_in_verify_ms", 700, int, errors, positive=True)
    barge_voice = number(echo, "barge_in_voice_ms", "[echo] barge_in_voice_ms", 240, int, errors, minimum=0)
    barge_pause = flag(echo, "barge_in_pause", "[echo] barge_in_pause", True, errors)
    guard = number(echo, "guard_ms", "[echo] guard_ms", 400, int, errors, minimum=0)
    target = number(reply, "target_max_words", "[reply] target_max_words", 40, int, errors, positive=True)
    detail = number(reply, "detail_max_words", "[reply] detail_max_words", 75, int, errors, positive=True)
    for key, value in (("target_max_words", target), ("detail_max_words", detail)):
        if not 5 <= value <= 2000:  # the core refuses a turn that says anything else
            errors.append(f"[reply] {key} must be between 5 and 2000")
    stream = flag(reply, "stream_first_sentence", "[reply] stream_first_sentence", True, errors)
    recording_table = _table(raw, "recording", errors)
    if unknown_keys := sorted(set(recording_table) - RECORDING_KEYS):
        errors.append(f"[recording] unknown setting(s): {', '.join(unknown_keys)}")
    recording = recording_settings(recording_table, errors)
    talk = str(_table(raw, "keys", errors).get("talk", "space")).lower()
    talk = " " if talk == "space" else talk
    if len(talk) != 1 or not (talk.isascii() and talk.isprintable()) or talk in TAKEN_KEYS:
        errors.append(f"[keys] talk must be \"space\" or one letter, digit or sign other than {', '.join(TAKEN_KEYS)}")
    if errors or core is None:
        raise ConfigError("invalid satellite configuration:\n  - " + "\n  - ".join(errors))
    return Config(
        input=names["input"], output=names["output"], room=name, kind=kind, account=account, core=core, stt=hearing.endpoint,
        hosted_voice=hosted_voice,
        stt_language=hearing.language, tts=tts_ep, tts_voice=tts_voice,
        tts_sample_rate=rate, wake=wake, phrases=phrases, idle_s=idle, conversation_max_s=longest, unfinished_wait_s=unfinished, announce_wait_s=announce_wait, tone=tone, wake_score=score, wake_threshold=threshold,
        models_dir=Path(str(listening.get("models_dir") or DEFAULT_MODELS)).expanduser(), echo=echo_mode, barge_in_ms=barge,
        barge_in_min_words=barge_words, barge_in_verify_ms=barge_verify, barge_in_voice_ms=barge_voice, barge_in_pause=barge_pause,
        guard_s=guard / 1000, target_words=target, detail_words=detail, stream_first_sentence=stream, yield_to_calls=calls,
        ignore_apps=ignored, turn_detector=turn_detector, recording=recording, trust_wake=trust, people=people,
        unknown_ceiling=unknown_ceiling, talk_key=talk)


def load_config(path: str | Path | None = None, environ: Mapping[str, str] | None = None) -> Config:
    env = os.environ if environ is None else environ
    p = Path(path or env.get(CONFIG_ENV) or DEFAULT_PATH).expanduser()
    try:
        raw = tomllib.loads(p.read_text())
    except OSError as e:
        raise ConfigError(f"cannot read {p}: {e.strerror} (copy config.example.toml there)") from e
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{p} is not valid TOML: {e}") from e
    return parse_config(raw)
