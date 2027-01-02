"""Settings of one ESPHome satellite: a TOML file outside the repo (``config.example.toml``). Every problem is listed at once, and
secrets are named by environment variable, never written in the file."""

from __future__ import annotations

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
from onmysayso_client.settings import ConfigError, CoreConfig, Endpoint, HostedVoiceConfig, core_section, flag, hosted_voice_section, local_voice, number, on_house_network
from onmysayso_client.settings import STT_KEYS, TTS_KEYS, stt_settings
from onmysayso_voice.speakerid.embedders import vendor_dir
from onmysayso_voice.speakerid.policy import Role, Tier
from onmysayso_client.playback import PlaybackSettings, playback_settings
from onmysayso_voice.transport import Speaker
from onmysayso_voice.transport.wake_gate import DEFAULT_PHRASES
from onmysayso_voice.turn_config import TurnDetectorSettings, parse_turn_detector_settings

CONFIG_ENV = "ESPHOME_SATELLITE_CONFIG"
DEFAULT_PATH = "~/.config/onmysayso/esphome-satellite.toml"
_KEYS = {
    "device": {"host", "port", "key_env", "wake_word", "audio_port"},
    "people": set(PEOPLE_KEYS),
    "wake_words": None,  # wake word id -> account, checked below
    "room": {"name", "kind", "account"},
    "recording": set(RECORDING_KEYS),
    "core": None,  # checked by ``core_section``
    "hosted_voice": None,  # checked by ``hosted_voice_section``
    "stt": set(STT_KEYS),
    "tts": set(TTS_KEYS),
    "listening": {"listen_s", "conversation_max_s", "unfinished_wait_s", "announce_wait_s", "vad_gain_db", "models_dir",
                  "phrases", "barge_in", "barge_in_ms", "barge_in_min_words",
                  "turn_silence_s", "turn_detector", "voxturn_model_dir", "turn_detector_eot_threshold", "turn_detector_min_silence_ms"},
    "while_playing": None,  # checked by ``playback_settings``
    "reply": {"speaker", "target_max_words", "detail_max_words", "stream_first_sentence"},
}


@dataclass(frozen=True)
class Config:
    host: str
    port: int
    key_env: str | None
    wake_words: dict[str, str]  # id -> the account it speaks for; empty: leave the device's own choice alone
    audio_port: int
    room: str
    private: bool
    account: str
    core: CoreConfig
    stt: Endpoint
    stt_language: str
    tts: Endpoint | None  # None: no speech server at home, only the hosted voice
    tts_voice: str | None
    tts_sample_rate: int
    listen_s: float
    conversation_max_s: float
    unfinished_wait_s: float  # how much longer to wait for the rest of a sentence that trails off
    vad_gain_db: float  # how much louder the speech detector hears the microphone than it is
    vad_model: Path
    barge_in: bool  # talking over a reply stops it; only for a device that cancels its own echo
    barge_in_ms: int  # this much speech over a reply is looked at
    barge_in_min_words: int  # and stops it with this many words; 0: at once, whatever it is
    target_words: int
    detail_words: int
    stream_first_sentence: bool
    people: People | None
    speaker: str | None  # an output of this computer that speaks in place of the device
    turn_detector: TurnDetectorSettings = field(default_factory=TurnDetectorSettings)
    recording: RecordingSettings = field(default_factory=RecordingSettings)
    playback: PlaybackSettings = field(default_factory=PlaybackSettings)
    unknown_ceiling: Tier = Tier.RESTRICTED  # with [people]: what an unclear or unknown voice may do
    phrases: tuple[str, ...] = DEFAULT_PHRASES
    hosted_voice: HostedVoiceConfig | None = None  # a hosted voice, for what need not stay home; None: never
    announce_wait_s: float = 30.0  # an announcement waits this long at most while something is said to the assistant (0: not at all)

    def speakers(self, roles: Mapping[str, Role] | None = None,
                 introduced: Mapping[str, str] | None = None) -> list[Speaker]:
        """Who this microphone can stand for, first the one for its button. The core's own device entry is the other half of the
        limit; this side only lowers."""
        if self.people is None:
            tier = Tier.ADULT if self.private else Tier.RESTRICTED
            return [Speaker(a, tier) for a in dict.fromkeys((self.account, *self.wake_words.values()))]
        return people_speakers(self.people, self.unknown_ceiling, (self.account, *self.wake_words.values()), roles, introduced=introduced)

    def ceiling(self, account: str, roles: Mapping[str, Role] | None, *, recognized: bool,
                introduced: Mapping[str, str] | None = None) -> Tier:
        """What a turn on ``account`` may do where voices are told apart. ``recognized``: whether this turn's voice was taken to be
        somebody's. A voice that was not gets ``unknown_ceiling``, also on an account that is somebody's."""
        assert self.people is not None
        return voice_ceiling(self.people, self.unknown_ceiling, account, roles, recognized=recognized, introduced=introduced)

    def who_line(self) -> str:
        if self.people is not None:
            return people_who_line(self.people, self.unknown_ceiling)
        if self.private:
            words = "".join(f", after {w!r} as {a!r}" for w, a in self.wake_words.items() if a != self.account)
            return (f"PRIVATE ROOM: whoever speaks is treated as {self.account!r}{words}, with that person's memory and "
                    "permissions. A wake word is a label, not a lock: use this only where everyone may be each of them.")
        return "SHARED ROOM: nobody is identified here, so every speaker gets guest permissions only."


def parse_config(raw: dict[str, Any]) -> Config:
    errors: list[str] = []
    if unknown := sorted(set(raw) - set(_KEYS)):
        errors.append(f"unknown section(s): {', '.join(unknown)}")
    t: dict[str, dict[str, Any]] = {}
    for name, allowed in _KEYS.items():
        section = raw.get(name, {})
        if not isinstance(section, dict):
            errors.append(f"[{name}] must be a table")
            section = {}
        elif allowed is not None and (extra := sorted(set(section) - allowed)):
            errors.append(f"[{name}] unknown key(s): {', '.join(extra)}")
        t[name] = section
    dev, room, listening, reply = t["device"], t["room"], t["listening"], t["reply"]
    host = str(dev.get("host") or "").strip()
    if not host:
        errors.append("[device] host is required: the device's name on the network, such as home-assistant-voice-xxxxxx.local")
    elif not on_house_network(f"http://{host}"):
        errors.append("[device] host is not on the house network")
    kind = str(room.get("kind") or "").strip().lower()
    if kind not in ("private", "shared"):  # no default: whether every speaker is treated as one person must be a decision
        errors.append("[room] kind must be \"private\" (whoever speaks is treated as [room] account) or \"shared\" (guests only)")
    people = people_section(t["people"], errors) if "people" in raw else None
    unknown_ceiling = unknown_ceiling_setting(t["people"], errors) if "people" in raw else Tier.RESTRICTED
    recording = recording_settings(t["recording"], errors)
    # With [people] only a voice says who somebody is: the button and the wake words stand for nobody.
    account = people.unknown if people is not None else str(room.get("account") or "").strip()
    if not account or account != account.lower() or len(account) > 128:
        errors.append("[room] account is required: the lowercase account name of this device's entry in the core's attested_accounts")
    word = str(dev.get("wake_word") or "").strip()
    wake_words = {str(k): str(v).strip() for k, v in t["wake_words"].items()}
    if word and wake_words:
        errors.append("[device] wake_word and [wake_words] cannot both be set")
    elif word:
        wake_words = {word: account}
    if people is not None:
        wake_words = dict.fromkeys(wake_words, account)
    for w, a in wake_words.items():
        if not a or a != a.lower() or len(a) > 128:
            errors.append(f"[wake_words] {w} must be a lowercase account name from this device's entry in the core's attested_accounts")
    name = str(room.get("name") or "").strip()
    if not name:
        errors.append("[room] name is required")
    core = core_section(raw, errors)
    if core is None and "core" not in raw:
        errors.append("[core] is required")
    hosted_voice = hosted_voice_section(raw, errors)
    hearing = stt_settings(t, errors)
    tts, tts_voice, rate = local_voice(t, hosted_voice, errors)
    port = number(dev, "port", "[device] port", 6053, int, errors, positive=True)
    audio_port = number(dev, "audio_port", "[device] audio_port", 0, int, errors, minimum=0)
    raw_phrases = listening.get("phrases", list(DEFAULT_PHRASES))
    phrases = tuple(str(p).strip().lower() for p in raw_phrases if str(p).strip()) if isinstance(raw_phrases, list) else ()
    if not phrases:
        errors.append("[listening] phrases must be a list with at least one phrase")
    listen = number(listening, "listen_s", "[listening] listen_s", 7.0, float, errors, positive=True)
    longest = number(listening, "conversation_max_s", "[listening] conversation_max_s", 300.0, float, errors, positive=True)
    unfinished = number(listening, "unfinished_wait_s", "[listening] unfinished_wait_s", 0.8, float, errors, minimum=0)
    announce_wait = number(listening, "announce_wait_s", "[listening] announce_wait_s", 30.0, float, errors, minimum=0)
    gain = number(listening, "vad_gain_db", "[listening] vad_gain_db", 15.0, float, errors, minimum=0)
    if gain > 25:  # more than this clips a voice nearby so hard that the detector loses it
        errors.append("[listening] vad_gain_db must be between 0 and 25")
    barge = flag(listening, "barge_in", "[listening] barge_in", False, errors)
    if barge and str(reply.get("speaker") or "").strip():
        errors.append("[listening] barge_in cannot be used with [reply] speaker: the device cancels only the echo of its own loudspeaker, "
                      "so the reply would interrupt itself")
    barge_ms = number(listening, "barge_in_ms", "[listening] barge_in_ms", 250, int, errors, positive=True)
    barge_words = number(listening, "barge_in_min_words", "[listening] barge_in_min_words", 2, int, errors, minimum=0)
    turn_detector = parse_turn_detector_settings(listening, "[listening]", errors, voices_apart=people is not None)
    playback = playback_settings(t["while_playing"], errors, people="people" in raw)
    words = {}
    for key, default in (("target_max_words", 40), ("detail_max_words", 75)):
        words[key] = number(reply, key, f"[reply] {key}", default, int, errors, positive=True)
        if not 5 <= words[key] <= 2000:  # the core refuses a turn that says anything else
            errors.append(f"[reply] {key} must be between 5 and 2000")
    stream = flag(reply, "stream_first_sentence", "[reply] stream_first_sentence", True, errors)
    if errors or core is None:
        raise ConfigError("invalid satellite configuration:\n  - " + "\n  - ".join(errors))
    return Config(
        host=host, port=port, key_env=str(dev.get("key_env") or "") or None, wake_words=wake_words,
        audio_port=audio_port, room=name, private=kind == "private", account=account, core=core, stt=hearing.endpoint,
        stt_language=hearing.language, tts=tts, tts_voice=tts_voice,
        tts_sample_rate=rate, listen_s=listen, conversation_max_s=longest, unfinished_wait_s=unfinished, announce_wait_s=announce_wait, vad_gain_db=gain,
        vad_model=Path(str(listening.get("models_dir") or vendor_dir())).expanduser() / "silero-vad" / "silero_vad.onnx",
        barge_in=barge, barge_in_ms=barge_ms, barge_in_min_words=barge_words,
        turn_detector=turn_detector,
        target_words=words["target_max_words"], detail_words=words["detail_max_words"], stream_first_sentence=stream, people=people,
        speaker=str(reply.get("speaker") or "").strip() or None, recording=recording,
        unknown_ceiling=unknown_ceiling, playback=playback, phrases=phrases, hosted_voice=hosted_voice)


def load_config(path: str | None = None, environ: Mapping[str, str] | None = None) -> Config:
    env = os.environ if environ is None else environ
    p = Path(path or env.get(CONFIG_ENV) or DEFAULT_PATH).expanduser()
    try:
        raw = tomllib.loads(p.read_text())
    except OSError as e:
        raise ConfigError(f"cannot read {p}: {e.strerror} (copy config.example.toml there)") from e
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{p} is not valid TOML: {e}") from e
    return parse_config(raw)
