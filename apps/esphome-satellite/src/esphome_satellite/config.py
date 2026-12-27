"""Settings of one ESPHome satellite: a TOML file outside the repo (``config.example.toml``). Every problem is listed at once, and
secrets are named by environment variable, never written in the file."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from onmysayso_voice.transport.raw_audio import RECORDING_KEYS, RecordingSettings, recording_settings
from onmysayso_client.settings import ConfigError, CoreConfig, Endpoint, core_section, endpoint, flag, number, on_house_network
from onmysayso_voice.speakerid.embedders import MODELS, vendor_dir
from onmysayso_voice.speakerid.picker import SENSITIVITY
from onmysayso_voice.speakerid.policy import ROLE_TIER, Role, Tier
from onmysayso_client.playback import PlaybackSettings, playback_settings
from onmysayso_voice.transport import Speaker
from onmysayso_voice.turn_config import TurnDetectorSettings, parse_turn_detector_settings

CONFIG_ENV = "ESPHOME_SATELLITE_CONFIG"
DEFAULT_PATH = "~/.config/onmysayso/esphome-satellite.toml"
_KEYS = {
    "device": {"host", "port", "key_env", "wake_word", "audio_port"},
    "people": {"profiles", "model", "unknown", "sensitivity", "threshold", "margin", "keep_s", "short_s", "short_threshold", "joined_threshold", "joined_margin", "stay_threshold", "judge_s", "close_call_ends", "accounts", "newcomers", "children", "still_learning",
               "private_phrases", "unknown_ceiling"},
    "wake_words": None,  # wake word id -> account, checked below
    "room": {"name", "kind", "account"},
    "recording": set(RECORDING_KEYS),
    "core": None,  # checked by ``core_section``
    "stt": {"host", "port", "language"},
    "tts": {"host", "port", "voice", "sample_rate"},
    "listening": {"listen_s", "conversation_max_s", "unfinished_wait_s", "vad_gain_db", "models_dir",
                  "barge_in", "barge_in_ms", "barge_in_min_words",
                  "turn_detector", "voxturn_model_dir", "turn_detector_eot_threshold", "turn_detector_min_silence_ms"},
    "while_playing": {"sources", "behavior", "linger_s", "ignore_unknown"},
    "reply": {"speaker", "target_max_words", "detail_max_words", "stream_first_sentence"},
}


@dataclass(frozen=True)
class People:
    """Telling the people of a private room apart by voice."""

    profiles: Path
    model: str
    accounts: dict[str, str]  # enrolled voice -> account
    unknown: str  # the account of a voice that is not clearly one of them
    threshold: float
    margin: float
    keep_s: float  # after this long without a word from the person recognized last, a voice is judged anew; 0: every turn is
    stay_threshold: float = 0.15  # until then a longer turn that is less alike that person than this is not theirs
    judge_s: float = 2.5  # how long is longer, with about half a second of lead-in; 0: every turn
    short_threshold: float = 0.3  # how alike an unclear turn must be to be added to the ones before it
    joined_threshold: float = 0.5  # how alike a voice must be when an unclear turn is added to the ones before it
    joined_margin: float = 0.05
    sensitivity: str = "balanced"  # the level that the limits not set by themselves come from
    newcomers: dict[str, str] = field(default_factory=dict[str, str])  # who may be introduced by voice -> the account kept ready
    children: tuple[str, ...] = ()  # which newcomers are children: an adult agrees for them
    still_learning: bool = False  # believe a name when the voice is nearest to it, and go on learning from what people say
    private_phrases: tuple[str, ...] = ()  # what the core is set to take for private besides its own words: not learned from
    close_call_ends: bool = False  # a turn about as much like a voice with fewer rights (a child's) is not theirs either

    @property
    def own_limits(self) -> str:
        """The limits that are not those of the level."""
        level = SENSITIVITY[self.sensitivity]
        own = [f"{f.name} = {str(v).lower() if isinstance(v := getattr(self, f.name), bool) else format(v, 'g')}" for f in fields(level) if getattr(self, f.name) != getattr(level, f.name)]
        return f", with {', '.join(own)}" if own else ""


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
    tts: Endpoint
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

    def speakers(self, roles: Mapping[str, Role] | None = None) -> list[Speaker]:
        """Who this microphone can stand for, first the one for its button. The core's own device entry is the other half of the
        limit; this side only lowers."""
        if self.people is None:
            tier = Tier.ADULT if self.private else Tier.RESTRICTED
            return [Speaker(a, tier) for a in dict.fromkeys((self.account, *self.wake_words.values()))]
        people = self.people
        others = (*people.accounts.values(), *people.newcomers.values(), people.unknown)
        return [Speaker(a, self.ceiling(a, roles, recognized=a != people.unknown)) for a in dict.fromkeys((self.account, *self.wake_words.values(), *others))]

    def ceiling(self, account: str, roles: Mapping[str, Role] | None, *, recognized: bool) -> Tier:
        """What a turn on ``account`` may do where voices are told apart. ``recognized``: whether this turn's voice was taken to be
        somebody's. A voice that was not gets ``unknown_ceiling``, also on an account that is somebody's."""
        assert self.people is not None
        people = self.people
        names = [n for n, a in (*people.accounts.items(), *people.newcomers.items()) if a == account]
        if not recognized or not names:
            return self.unknown_ceiling

        def of(name: str) -> Tier:
            if name in people.children:
                return Tier.RESTRICTED
            if (role := (roles or {}).get(name)) is not None:
                return ROLE_TIER[role]
            # an enrolled voice the profiles do not say otherwise about is an adult's; a newcomer not yet learnt is nobody's
            return Tier.ADULT if name in people.accounts else Tier.RESTRICTED

        return min(of(n) for n in names)  # voices that share an account are told no more than the least of them

    def who_line(self) -> str:
        if self.people is not None:
            return (f"PEOPLE BY VOICE: {', '.join(sorted(self.people.accounts))}. Any other or unclear voice is "
                    f"{self.people.unknown!r}{', ONE OF THEM' if self.people.unknown in self.people.accounts.values() else ''}. How easily a voice is accepted: {self.people.sensitivity}{self.people.own_limits}. A voice can be imitated or mistaken: it is not a lock. An unclear or unknown voice is {self.unknown_ceiling.name.lower()}.")
        if self.private:
            words = "".join(f", after {w!r} as {a!r}" for w, a in self.wake_words.items() if a != self.account)
            return (f"PRIVATE ROOM: whoever speaks is treated as {self.account!r}{words}, with that person's memory and "
                    "permissions. A wake word is a label, not a lock: use this only where everyone may be each of them.")
        return "SHARED ROOM: nobody is identified here, so every speaker gets guest permissions only."


def _people(section: dict[str, Any], errors: list[str]) -> People:
    where = "[people]"
    accounts = section.get("accounts")
    accounts = {str(k): str(v).strip() for k, v in accounts.items()} if isinstance(accounts, dict) else {}
    unknown = str(section.get("unknown") or "").strip()
    if not accounts:
        errors.append(f"{where} accounts is required: a table of enrolled voice = account")
    newcomers = section.get("newcomers", {})
    if not isinstance(newcomers, dict) or any(not str(n).isalpha() or n != n.lower() or n in accounts for n in newcomers):
        errors.append(f"{where} newcomers must be a table of lowercase first name = account, for people not in accounts")
        newcomers = {}
    newcomers = {str(k): str(v).strip() for k, v in newcomers.items()}
    children = section.get("children", [])
    if not isinstance(children, list) or any(c not in newcomers and c not in accounts for c in children):
        errors.append(f"{where} children must be a list of names from accounts or newcomers")
        children = []
    everyone_else = [a for n, a in (*accounts.items(), *newcomers.items()) if n not in children] + [str(section.get("unknown", ""))]
    if any({**accounts, **newcomers}[c] in everyone_else for c in children):
        errors.append(f"{where} a child needs an account of their own: not another person's, and not the unknown one")
    phrases = section.get("private_phrases", [])
    if not isinstance(phrases, list) or any(not isinstance(p, str) or not p.strip() for p in phrases):
        errors.append(f"{where} private_phrases must be a list of phrases")
        phrases = []
    if len({*accounts.values(), *newcomers.values(), unknown}) < len({*accounts.values(), unknown}) + len(newcomers):
        errors.append(f"{where} each of newcomers needs an account of its own")
    for a in (*accounts.values(), *newcomers.values(), unknown):
        if not a or a != a.lower() or len(a) > 128:
            errors.append(f"{where} unknown and each of its accounts must be a lowercase account name from this device's entry in the core")
            break
    profiles, model = str(section.get("profiles") or "").strip(), str(section.get("model") or "campplus")
    if not profiles:
        errors.append(f"{where} profiles is required: the file `learn` writes")
    if model not in MODELS:
        errors.append(f"{where} model must be one of {', '.join(MODELS)}")
    # "short_s" is still allowed, for older files, and does nothing
    file = Path(profiles).expanduser()
    if file.name and file.suffix != ".npz":  # the name numpy gives it when it is written
        file = file.with_name(file.name + ".npz")
    sensitivity = section.get("sensitivity", "balanced")
    if not isinstance(sensitivity, str) or sensitivity not in SENSITIVITY:
        errors.append(f"{where} sensitivity must be one of {', '.join(SENSITIVITY)}")
        sensitivity = "balanced"
    level = SENSITIVITY[sensitivity]
    return People(file, model, accounts, unknown,
                  number(section, "threshold", f"{where} threshold", level.threshold, float, errors, positive=True),
                  number(section, "margin", f"{where} margin", level.margin, float, errors, minimum=0),
                  number(section, "keep_s", f"{where} keep_s", level.keep_s, float, errors, minimum=0),
                  number(section, "stay_threshold", f"{where} stay_threshold", level.stay_threshold, float, errors, minimum=0),
                  number(section, "judge_s", f"{where} judge_s", level.judge_s, float, errors, minimum=0),
                  number(section, "short_threshold", f"{where} short_threshold", level.short_threshold, float, errors, positive=True),
                  number(section, "joined_threshold", f"{where} joined_threshold", level.joined_threshold, float, errors, positive=True),
                  number(section, "joined_margin", f"{where} joined_margin", level.joined_margin, float, errors, minimum=0),
                  newcomers=newcomers, children=tuple(children),
                  still_learning=flag(section, "still_learning", f"{where} still_learning", False, errors), private_phrases=tuple(phrases),
                  close_call_ends=flag(section, "close_call_ends", f"{where} close_call_ends", level.close_call_ends, errors), sensitivity=sensitivity)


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
    people = _people(t["people"], errors) if "people" in raw else None
    ceiling = str(t["people"].get("unknown_ceiling") or "restricted").strip().lower()
    if ceiling not in {x.name.lower() for x in Tier}:
        errors.append("[people] unknown_ceiling must be restricted, teen or adult")
        ceiling = "restricted"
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
    stt, tts = endpoint(t, "stt", errors), endpoint(t, "tts", errors)
    port = number(dev, "port", "[device] port", 6053, int, errors, positive=True)
    audio_port = number(dev, "audio_port", "[device] audio_port", 0, int, errors, minimum=0)
    rate = number(t["tts"], "sample_rate", "[tts] sample_rate", 24000, int, errors, positive=True)
    listen = number(listening, "listen_s", "[listening] listen_s", 7.0, float, errors, positive=True)
    longest = number(listening, "conversation_max_s", "[listening] conversation_max_s", 300.0, float, errors, positive=True)
    unfinished = number(listening, "unfinished_wait_s", "[listening] unfinished_wait_s", 0.8, float, errors, minimum=0)
    gain = number(listening, "vad_gain_db", "[listening] vad_gain_db", 15.0, float, errors, minimum=0)
    if gain > 25:  # more than this clips a voice nearby so hard that the detector loses it
        errors.append("[listening] vad_gain_db must be between 0 and 25")
    barge = flag(listening, "barge_in", "[listening] barge_in", False, errors)
    if barge and str(reply.get("speaker") or "").strip():
        errors.append("[listening] barge_in cannot be used with [reply] speaker: the device cancels only the echo of its own loudspeaker, "
                      "so the reply would interrupt itself")
    barge_ms = number(listening, "barge_in_ms", "[listening] barge_in_ms", 250, int, errors, positive=True)
    barge_words = number(listening, "barge_in_min_words", "[listening] barge_in_min_words", 2, int, errors, minimum=0)
    turn_detector = parse_turn_detector_settings(listening, "[listening]", errors)
    playback = playback_settings(t["while_playing"], errors, people="people" in raw)
    if playback.ignore_unknown and "people" not in raw:
        errors.append("[while_playing] ignore_unknown needs [people]: without it no voice is recognized")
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
        audio_port=audio_port, room=name, private=kind == "private", account=account, core=core, stt=stt,
        stt_language=str(t["stt"].get("language") or "en"), tts=tts, tts_voice=str(t["tts"].get("voice") or "") or None,
        tts_sample_rate=rate, listen_s=listen, conversation_max_s=longest, unfinished_wait_s=unfinished, vad_gain_db=gain,
        vad_model=Path(str(listening.get("models_dir") or vendor_dir())).expanduser() / "silero-vad" / "silero_vad.onnx",
        barge_in=barge, barge_in_ms=barge_ms, barge_in_min_words=barge_words,
        turn_detector=turn_detector,
        target_words=words["target_max_words"], detail_words=words["detail_max_words"], stream_first_sentence=stream, people=people,
        speaker=str(reply.get("speaker") or "").strip() or None, recording=recording,
        unknown_ceiling=Tier[ceiling.upper()], playback=playback)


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
