"""Settings, enrolling and picking household voices at a shared microphone. The recordings and profiles stay on this computer."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr

from onmysayso_client.settings import ConfigError, flag, number
from onmysayso_voice.speakerid.embedders import MODELS, ModelMissing, load_embedder, vendor_dir
from onmysayso_voice.speakerid.introduce import Introductions
from onmysayso_voice.speakerid.picker import SENSITIVITY, Embed, KnownBy, SavedVoices, VoicePicker, learn
from onmysayso_voice.speakerid.policy import ROLE_TIER, Policy, ProfileStore, Role, Tier, VoiceChannel, VoiceCollision, changing, collisions_for, find_collisions, relearn_notice, newcomer_cap
from onmysayso_voice.speakerid.windows import MODEL_RATE
from onmysayso_voice.transport import Brain, Speaker

log = logging.getLogger("onmysayso_client.people")

PEOPLE_KEYS = frozenset({
    "profiles", "model", "unknown", "sensitivity", "threshold", "margin", "keep_s", "short_s", "short_threshold",
    "joined_threshold", "joined_margin", "stay_threshold", "judge_s", "close_call_ends", "accounts", "newcomers",
    "children", "still_learning", "private_phrases", "unknown_ceiling",
    "default_kind", "change_kind_s", "ask_kind", "max_new_per_day", "sounds_alike",
})


@dataclass(frozen=True)
class People:
    """Telling the people of a room apart by voice."""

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
    children: tuple[str, ...] = ()  # which newcomers or enrolled voices are children: an adult agrees for them
    still_learning: bool = False  # believe a name when the voice is nearest to it, and go on learning from what people say
    private_phrases: tuple[str, ...] = ()  # what the core is set to take for private besides its own words: not learned from
    close_call_ends: bool = False  # a turn about as much like a voice with fewer rights (a child's) is not theirs either
    default_kind: str = "adult"  # default role assigned to a brand-new name introduced aloud
    change_kind_s: float = 30.0  # seconds after saving during which the introducer may change that role by voice
    ask_kind: bool = False  # ask the introducer which role a brand-new name should have instead of assuming
    max_new_per_day: int = 3  # maximum number of brand-new names that may be added by voice per day
    sounds_alike: tuple[tuple[str, ...], ...] = ()  # people known to sound alike: one must be ahead of the other by twice the margin

    @property
    def own_limits(self) -> str:
        """The limits that are not those of the level."""
        level = SENSITIVITY[self.sensitivity]
        own = [f"{f.name} = {str(v).lower() if isinstance(v := getattr(self, f.name), bool) else format(v, 'g')}"
               for f in fields(level) if getattr(self, f.name) != getattr(level, f.name)]
        return f", with {', '.join(own)}" if own else ""


def people_section(section: dict[str, Any], errors: list[str]) -> People:
    """Validate the ``[people]`` table, appending every problem found to ``errors``."""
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
    alike = section.get("sounds_alike", [])
    if not isinstance(alike, list) or any(
            not isinstance(g, list) or any(not isinstance(n, str) or (n not in accounts and n not in newcomers) for n in g) or len(set(g)) < 2
            for g in alike):
        errors.append(f"{where} sounds_alike must be a list of groups of two or more names from accounts or newcomers, such as [[\"alex\", \"sam\"]]")
        alike = []
    if alike and unknown in accounts.values():  # a turn that is not clearly one of them would become that person's
        errors.append(f"{where} sounds_alike needs an unknown account that is nobody's: {unknown!r} is also the account of "
                      f"{' and '.join(sorted(n for n, a in accounts.items() if a == unknown))}. Give unknown an account of its own, or remove sounds_alike")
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
    default_kind = str(section.get("default_kind", "adult")).strip().lower()
    valid_kinds = {r.value for r in Role}
    if default_kind not in valid_kinds:
        errors.append(f"{where} default_kind must be one of {', '.join(sorted(valid_kinds))}")
        default_kind = "adult"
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
                  close_call_ends=flag(section, "close_call_ends", f"{where} close_call_ends", level.close_call_ends, errors), sensitivity=sensitivity,
                  default_kind=default_kind,
                  change_kind_s=number(section, "change_kind_s", f"{where} change_kind_s", 30.0, float, errors, minimum=0),
                  ask_kind=flag(section, "ask_kind", f"{where} ask_kind", False, errors),
                  max_new_per_day=int(number(section, "max_new_per_day", f"{where} max_new_per_day", 3, int, errors, minimum=0)),
                  sounds_alike=tuple(tuple(g) for g in alike))


def unknown_ceiling_setting(section: dict[str, Any], errors: list[str]) -> Tier:
    """Validate ``[people] unknown_ceiling`` (default: ``RESTRICTED``)."""
    ceiling = str(section.get("unknown_ceiling") or "restricted").strip().lower()
    if ceiling not in {x.name.lower() for x in Tier}:
        errors.append("[people] unknown_ceiling must be restricted, teen or adult")
        ceiling = "restricted"
    return Tier[ceiling.upper()]


def voice_ceiling(people: People, unknown_ceiling: Tier, account: str, roles: Mapping[str, Role] | None, *,
                  recognized: bool, between: Iterable[str] = (),
                  introduced: Mapping[str, str] | None = None) -> Tier:
    """What a turn on ``account`` may do where voices are told apart. ``recognized``: whether this turn's voice was taken to be
    somebody's. A voice that was not gets ``unknown_ceiling``, also on an account that is somebody's. When ``between`` names
    voices the turn sits between, the ceiling never exceeds the lowest of them."""
    def of(name: str) -> Tier:
        if name in people.children:
            return Tier.RESTRICTED
        if (role := (roles or {}).get(name)) is not None:
            return ROLE_TIER[role]
        # an enrolled voice the profiles do not say otherwise about is an adult's; a newcomer not yet learnt is nobody's
        return Tier.ADULT if name in people.accounts else Tier.RESTRICTED

    intro_items = tuple(introduced.items()) if introduced else ()
    names = [n for n, a in (*people.accounts.items(), *people.newcomers.items(), *intro_items) if a == account]
    ceiling = unknown_ceiling if (not recognized or not names) else min(of(n) for n in names)
    if between:
        ceiling = min(ceiling, *(of(n) for n in between))
    return ceiling


def saved_speakers_args(people: People) -> tuple[dict[str, Role], dict[str, str]]:
    """Persisted ``(roles, introduced)`` from ``people.profiles`` for startup speaker lists (empty if missing/unreadable)."""
    try:
        store = ProfileStore.load(people.profiles)
    except (OSError, ValueError, KeyError):
        return {}, {}
    used = {*people.accounts.values(), *people.newcomers.values(), people.unknown}
    introduced = {
        n: v.account
        for n, v in store.introduced.items()
        if n in store.roles and n not in people.accounts and n not in people.newcomers and v.account not in used
    }
    return dict(store.roles), introduced


def people_speakers(people: People, unknown_ceiling: Tier, base_accounts: Iterable[str],
                    roles: Mapping[str, Role] | None = None,
                    introduced: Mapping[str, str] | None = None) -> list[Speaker]:
    """Who this microphone can stand for when ``[people]`` is enabled. The core's own device entry is the other half of the
    limit; this side only lowers."""
    configured = set(base_accounts) | set(people.accounts.values()) | set(people.newcomers.values()) | {people.unknown}
    intro_clean = {
        n: a for n, a in (introduced or {}).items()
        if a not in configured and n not in people.accounts and n not in people.newcomers
    }
    others = (*people.accounts.values(), *people.newcomers.values(), people.unknown, *intro_clean.values())
    return [Speaker(a, voice_ceiling(people, unknown_ceiling, a, roles, recognized=a != people.unknown, introduced=intro_clean))
            for a in dict.fromkeys((*base_accounts, *others))]


def people_who_line(people: People, unknown_ceiling: Tier) -> str:
    return (f"PEOPLE BY VOICE: {', '.join(sorted(people.accounts))}. Any other or unclear voice is "
            f"{people.unknown!r}{', ONE OF THEM' if people.unknown in people.accounts.values() else ''}. "
            f"How easily a voice is accepted: {people.sensitivity}{people.own_limits}. "
            f"{''.join(f'Known to sound alike: {" and ".join(g)}. ' for g in people.sounds_alike)}"
            f"A voice can be imitated or mistaken: it is not a lock. "
            f"An unclear or unknown voice is {unknown_ceiling.name.lower()}.")


class NoVoiceModel(ConfigError):
    """The voice model cannot be loaded: nobody can be told apart by voice."""


_NO_CALL = ("A call agent does not start without it: in a call an unrecognized voice counts as the account holder, "
            "so a child on a parent's phone would get the parent's rights")


def _embedder(model: str) -> Embed:
    try:
        return load_embedder(model)
    except (ModelMissing, ImportError) as e:  # both say what to get
        raise NoVoiceModel(f"[people] {e}") from e
    except Exception as e:
        raise NoVoiceModel(f"[people] cannot load the voice model {model!r} ({type(e).__name__}); its files are looked for in "
                           f"{vendor_dir()} (HA_VENDOR_DIR)") from e


class _NobodyByVoice:
    """The ``PersonPicker`` of a device without a voice model: every voice is an unknown one."""

    def __init__(self, unknown: str) -> None:
        self._unknown = unknown
        self.known_by = KnownBy("none", "failed")

    async def pick(self, pcm: bytes) -> str:
        return self._unknown


def _store(path: Path, reads: str = "") -> ProfileStore:
    try:
        return ProfileStore.load(path, reads=reads)
    except (OSError, ValueError, KeyError) as e:
        raise ConfigError(f"[people] cannot read the voice profiles at {path} ({type(e).__name__})") from e


def _maker(people: People, embed: Embed, brain: Brain | None, clock: Callable[[], float],
           *, channel: VoiceChannel = VoiceChannel.HOUSE) -> Callable[[ProfileStore, dict[str, str]], VoicePicker]:
    def sessions() -> bool:
        return getattr(brain, "knows_voice_sessions", False)

    def picker(store: ProfileStore, accounts: dict[str, str]) -> VoicePicker:
        return VoicePicker(embed, store, accounts, people.unknown, policy=Policy(threshold=people.threshold, margin=people.margin),
                           keep_s=people.keep_s, stay_threshold=people.stay_threshold, judge_s=people.judge_s, close_call_ends=people.close_call_ends,
                           short_threshold=people.short_threshold,
                           joined=Policy(threshold=people.joined_threshold, margin=people.joined_margin), sessions=sessions,
                           channel=channel, newcomer_most=lambda: newcomer_cap(brain), sounds_alike=people.sounds_alike, clock=clock)
    return picker


def _all_enrolled(people: People) -> None:
    """Somebody in ``accounts`` without a voice is a mistake at the start. While a device runs, they are only not recognized."""
    missing = sorted(set(people.accounts) - set(_store(people.profiles).roles))
    if missing:
        raise ConfigError(f"[people] no enrolled voice for: {', '.join(missing)}")


def load_picker(people: People, brain: Brain | None = None, *, clock: Callable[[], float] = time.monotonic,
                channel: VoiceChannel = VoiceChannel.HOUSE) -> SavedVoices:
    _all_enrolled(people)
    embed = _embedder(people.model)
    return SavedVoices(people.profiles, people.accounts, people.unknown, _maker(people, embed, brain, clock, channel=channel),
                       reads=getattr(embed, "front_end", ""))


def introductions(people: People, brain: Brain | None, *, clock: Callable[[], float] = time.monotonic,
                  channel: VoiceChannel = VoiceChannel.HOUSE,
                  reserved_names: Iterable[str] = ()) -> Introductions:
    """The picker and the brain of a device where somebody new can be introduced."""
    _all_enrolled(people)
    embed = _embedder(people.model)
    try:
        return Introductions(brain, embed, people.profiles, people.accounts, people.newcomers, people.unknown,
                             _maker(people, embed, brain, clock, channel=channel), clock=clock,
                             children=people.children, still_learning=people.still_learning,
                             private_phrases=people.private_phrases, channel=channel,
                             default_kind=Role(people.default_kind),
                             change_kind_s=people.change_kind_s,
                             ask_kind=people.ask_kind,
                             max_new_per_day=people.max_new_per_day,
                             reserved_names=tuple(reserved_names))
    except (OSError, ValueError, KeyError) as e:
        raise ConfigError(f"[people] {e}") from e


def can_introduce(people: People) -> bool:
    """Whether ``Introductions`` can wrap this ``[people]`` table (unique accounts, or newcomers/still_learning set)."""
    everybody = [*people.accounts.values(), *people.newcomers.values(), people.unknown]
    return bool(people.newcomers or people.still_learning or len(set(everybody)) == len(everybody))


def build_people_wiring(
    people: People,
    brain: Any,
    *,
    private: bool,
    unknown_ceiling: Tier,
    recorder: Any | None = None,
    picker: Any | None = None,
    playback_mode: Callable[[], str] = lambda: "off",
    turn_source: Callable[[], Any] | None = None,
    channel: VoiceChannel = VoiceChannel.HOUSE,
    default_account_fallback: bool = False,
    reserved_names: Iterable[str] = (),
    clock: Callable[[], float] = time.monotonic,
) -> tuple[Any, Any]:
    """Shared ``[people]`` wiring for every voice satellite (house mics and calls).

    Returns ``(person_picker, brain_for_core)``. Without a loadable voice model a satellite still starts: every voice is an
    unknown one, and ``person_picker.voice_problem`` says why (``None`` otherwise). With ``default_account_fallback`` an
    unknown voice can have the account's rights, so there the missing model raises ``NoVoiceModel``.
    """
    from onmysayso_client.hearing import CallAccountPicker, CeilingPicker, RecordingPicker, TurnSource

    core_brain = brain
    problem: str | None = None
    if picker is None:
        try:
            if can_introduce(people):
                picker = brain = introductions(people, brain, clock=clock, channel=channel, reserved_names=reserved_names)
            else:
                picker = load_picker(people, brain, clock=clock, channel=channel)
        except NoVoiceModel as e:
            if default_account_fallback:
                raise NoVoiceModel(f"{e}. {_NO_CALL}") from e
            problem = str(e)
            log.error("NO VOICE RECOGNITION: %s. Until that is fixed and this program is started again, every voice is treated "
                      "as an unknown one and nobody new can be introduced", problem)
            picker = _NobodyByVoice(people.unknown)
    if recorder is not None:
        picker = RecordingPicker(picker, recorder)
    if default_account_fallback:
        picker = CallAccountPicker(picker, people, unknown_ceiling=unknown_ceiling, newcomer_most=lambda: newcomer_cap(core_brain),
                                   learn_limit=getattr(core_brain, "learn_newcomer_limit", None))
    else:
        picker = CeilingPicker(
            picker, people, private=private, unknown_ceiling=unknown_ceiling,
            playback_mode=playback_mode,
            turn_source=turn_source or (lambda: TurnSource.FOLLOWUP),
            newcomer_most=lambda: newcomer_cap(core_brain),
        )
    picker.voice_problem = problem
    if callable(set_source := getattr(core_brain, "set_introduced_role_source", None)):
        set_source(picker.introduced_role_for)
    if isinstance(brain, Introductions):
        brain.before_cap = lambda: picker.before_cap
    return picker, brain


def check_people(people: People, *, channel: VoiceChannel = VoiceChannel.HOUSE) -> str:
    """Validate ``[people]`` voice model, profiles, and introductions setup; returns a short status description."""
    try:
        picker = load_picker(people, channel=channel)
        if can_introduce(people):
            introductions(people, None, channel=channel)
    except NoVoiceModel as e:
        then = _NO_CALL if channel is VoiceChannel.CALL else "A satellite still starts without it, and treats every voice as an unknown one"
        raise ConfigError(f"{e}. {then}") from e
    known = sorted(set(people.accounts) | (set(people.newcomers) & set(picker.store.roles)))
    if ignored := picker.store.ignored:
        return f"voices of {', '.join(n for n in known if n not in ignored) or 'nobody'}. {relearn_notice(len(ignored))}"
    return f"voices of {', '.join(known)}"


def read(path: Path) -> np.ndarray:
    try:
        x, rate = sf.read(path, dtype="float32", always_2d=True)
    except (OSError, RuntimeError) as e:
        raise ConfigError(f"cannot read the recording {path}: {e}") from e
    mono = x.mean(axis=1)
    return mono if rate == MODEL_RATE else np.asarray(soxr.resample(mono, rate, MODEL_RATE), dtype=np.float32)


def learn_voice(people: People, name: str, role: str, files: list[Path], *,
                channel: VoiceChannel = VoiceChannel.HOUSE) -> str:
    new = ProfileStore()
    hits: list[VoiceCollision] = []
    try:
        embed = _embedder(people.model)
        new.reads = getattr(embed, "front_end", "")
        seconds = learn(new, name, Role(role), [read(f) for f in files], embed, channel=channel)
        with changing(people.profiles, reads=new.reads) as store:  # a satellite may be running and learning voices, too
            store.replace(name, new)
            hits = collisions_for(store, name, Policy(threshold=people.threshold, margin=people.margin), channel=channel)
    except (OSError, ValueError, KeyError) as e:
        raise ConfigError(f"cannot learn this voice: {e}") from e
    note = ""
    if hits:
        parts = []
        for c in hits:
            other = c.b if c.a == name else c.a
            parts.append(f"{other} (cannot be told apart)" if c.kind == "indistinguishable" else other)
        note = f"; sounds close to {', '.join(parts)} — when I'm not sure, I'll ask who it is"
    if ignored := store.ignored:
        note += f"; {relearn_notice(len(ignored))}"
    return f"learned {name!r} ({role}) from {seconds:.0f} s of speech" + ("" if seconds >= 30 else ": 30 s or more works much better") + note


def who(people: People, files: list[Path], *, channel: VoiceChannel = VoiceChannel.HOUSE) -> list[str]:
    embed = _embedder(people.model)
    store = _store(people.profiles, getattr(embed, "front_end", ""))
    policy = Policy(threshold=people.threshold, margin=people.margin)
    out = []
    for f in files:
        scores = sorted(store.scores(embed(read(f)), channel=channel).items(), key=lambda kv: -kv[1])
        out.append(f"{f.name}: " + ", ".join(f"{n} {s:.2f}" for n, s in scores))
    if store.ignored:
        out.append(f"note: {relearn_notice(len(store.ignored))}")
    for c in find_collisions(store, policy, channel=channel):
        label = "cannot be told apart" if c.kind == "indistinguishable" else "sound close"
        out.append(f"note: voices {c.a} and {c.b} {label} ({c.a_as_b:.0%}/{c.b_as_a:.0%} confused at threshold {policy.threshold:g})")
    return out
