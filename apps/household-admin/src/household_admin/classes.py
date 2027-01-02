"""What a change of each setting means. One list, for every key of the household file and of the satellites' files.

``MORE``: somebody may do more, or more leaves the house. ``LESS_PRIVATE``: more is heard, kept or said aloud. ``NEUTRAL``: neither.
A change in the direction that is named is always asked about first, whoever makes it. ``owner``: only the owner makes it, on the
page, because it decides where words, sound or keys go, or what the rules themselves are.

``tests/test_classes.py`` goes over every key that the core and the satellites know and demands an entry. A key that is missing here
all the same counts as ``MORE`` and is the owner's.
"""

from __future__ import annotations

import enum
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from household_admin.rules import OWNERS

NOTHING = {"__nothing__": True}  # there is no value here


class Means(enum.Enum):
    MORE = "more"
    LESS_PRIVATE = "less private"
    NEUTRAL = "neutral"


Judge = Callable[[Any, Any], bool]


@dataclass(frozen=True)
class Kind:
    means: Means
    judge: Judge  # (before, after) -> whether this change goes in that direction
    says: str = ""  # one sentence; {where}, {before}, {after}. "" with ``told``: ``words.widens`` finds better words by comparing what comes of it
    default: Any = field(default_factory=lambda: NOTHING)  # what counts when the setting is left out
    owner: bool = False
    told: bool = False


def always(before: Any, after: Any) -> bool:
    return True


def never(before: Any, after: Any) -> bool:
    return False


def _number(v: Any) -> float:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else float("nan")


def up(before: Any, after: Any) -> bool:
    return not _number(after) <= _number(before)  # what is no number counts as up


def down(before: Any, after: Any) -> bool:
    return not _number(after) >= _number(before)


def on(before: Any, after: Any) -> bool:
    return after is not False and after != before


def off(before: Any, after: Any) -> bool:
    return after is not True and after != before


def set_to_something(before: Any, after: Any) -> bool:
    return after is not False and after not in (NOTHING, None, "", [])


def fewer(before: Any, after: Any) -> bool:
    """Something was taken off a list."""
    return not (isinstance(after, list) and isinstance(before, list) and set(map(str, before)) <= set(map(str, after)))


def along(*order: str) -> Judge:
    """Further along ``order`` is more."""
    return lambda before, after: (order.index(after) if after in order else len(order)) > (order.index(before) if before in order else -1)


N = Kind(Means.NEUTRAL, never)


def more(judge: Judge, says: str = "", *, default: Any = NOTHING, owner: bool = False, told: bool = False) -> Kind:
    return Kind(Means.MORE, judge, says, default, owner, told)


def open_(judge: Judge, says: str, *, default: Any = NOTHING, owner: bool = False, told: bool = False) -> Kind:
    return Kind(Means.LESS_PRIVATE, judge, says, default, owner, told)


GOES = more(set_to_something, owner=True, told=True)  # an address or a key: ``words.widens`` says what goes where
RIGHTS = more(always, told=True)  # who may do what: worked out for everybody by the core's own rules
PRIVACY = ("off_the_record", "private", "normal")

HOUSEHOLD: dict[str, Kind] = {
    "version": N,
    "timezone": N,
    "state_dir": open_(always, "What is remembered and written down is kept in another folder.", owner=True),
    "turn_deadline_s": N, "time_scale": N, "language": N, "wait_line_after_s": N,
    "words": open_(set_to_something, "These words are sent as hints to speech recognition where your policy allows it."),
    "devices.*.device_id": RIGHTS, "devices.*.token_sha256": more(set_to_something, "Another key opens {where}.", owner=True),
    "devices.*.user": more(set_to_something, "{where} counts as {after}’s own, with that person’s memory and rights."),
    "devices.*.ceiling": RIGHTS, "devices.*.gateway": RIGHTS,
    "devices.*.default_mode": open_(along(*PRIVACY), "{where} is less private: it was {before}, and becomes {after}.", default="normal"),
    "devices.*.attested_accounts": RIGHTS,
    "devices.*.attested_accounts.*.person": more(lambda b, a: b != NOTHING and a != NOTHING, "Whoever was {before} at {where} now counts as {after}, with that person’s memory."),
    "devices.*.attested_accounts.*.ceiling": RIGHTS, "devices.*.attested_accounts.*.caps": RIGHTS,
    "gateway.attested_adult_caps": RIGHTS,
    "gateway.demote_below": more(down, "A voice that does not fit well goes on counting as the person for longer.", default=0.15),
    "gateway.demote_after_consecutive": more(up, "A voice that does not fit well goes on counting as the person for longer.", default=2),
    "gateway.demote_hard_below": more(lambda b, a: a in (NOTHING, None) or down(b if b not in (NOTHING, None) else 1, a) and b not in (NOTHING, None),
                                      "A voice that does not fit at all goes on counting as the person for longer."),
    "gateway.identify_min_score": more(down, "A voice is taken for somebody with less certainty.", default=0.0),
    "gateway.allow_voice_newcomers": more(on, "New people introduced aloud may get an account of their own without sensitive rights.", default=True, told=True),
    "gateway.voice_newcomer_default_kind": more(along("child", "teen", "adult"), "People introduced aloud may count as more than before, with more rights.", default="adult", told=True),
    "gateway.voice_newcomers_can_manage": more(on, "People introduced by voice may introduce others, change kinds or forget voices.", default=False, told=True),
    "people.*": N,
    "people.*.style": more(set_to_something, "What you write about {where} is given to the chat model as an instruction."),
    "people.*.ask_first": N, "people.*.memory": open_(on, "", default=False, told=True),
    "people.*.words": open_(set_to_something, "These private words are sent as hints to speech recognition on {where}’s own device or a room microphone with only {where}’s account (even if the room is shared) where your policy allows it."),
    "llm.url": GOES, "llm.api_key": GOES, "llm.api_key_env": GOES, "llm.headers": GOES, "llm.headers.*": GOES, "llm.model": more(always, owner=True, told=True), "llm.prefer": N,
    "llm.body": more(always, "Something is added to every request to the chat model.", owner=True), "llm.body.*": more(always, "Something is added to every request to the chat model.", owner=True),
    "llm.private_capable": open_(on, "", default=False, owner=True, told=True),
    "hosted": N, "hosted.url": GOES, "hosted.api_key": GOES, "hosted.api_key_env": GOES, "hosted.headers": GOES, "hosted.headers.*": GOES, "hosted.model": more(always, owner=True, told=True),
    "hosted.prefer": more(on, default=False, owner=True, told=True),
    "hosted.body": more(always, "Something is added to every request to the second chat model.", owner=True),
    "hosted.body.*": more(always, "Something is added to every request to the second chat model.", owner=True),
    "hosted.private_capable": open_(on, "Private things may be sent to the second chat model.", default=False, owner=True),
    "ha.url": GOES, "ha.token": GOES, "ha.token_env": GOES, "ha.dry_run": more(off, default=False, owner=True, told=True), "ha.via_curl": N, "ha.home_tool": more(on, default=False, told=True), "ha.home_refresh_s": N,
    "places": N, "places.*": N, "places.*.ha": N, "places.*.ha.url": GOES, "places.*.ha.token": GOES, "places.*.ha.token_env": GOES,
    "places.*.ha.dry_run": more(off, default=False, owner=True, told=True), "places.*.ha.via_curl": N, "places.*.ha.home_tool": more(on, default=False, told=True), "places.*.ha.home_refresh_s": N,
    "places.*.media": N, "places.*.media.*": N, "places.*.weather": N, "places.*.weather.*": N, "places.*.weather.place.*": N,
    "places.*.timezone": N, "places.*.until": N, "devices.*.place": more(always, owner=True, told=True),
    "memory": N, "memory.zones_path": open_(always, "Other rules decide what is remembered and who hears it.", owner=True), "memory.people_path": open_(always, "Another list says who is who in memory.", owner=True),
    "memory.allow_honcho": open_(on, "What is remembered may be kept by an outside service.", default=False, owner=True),
    "announce": N, "announce.mode": open_(lambda b, a: a != "ws_only", "Timers may be announced through Home Assistant, where others hear them.", default="ws_then_ha"),
    "announce.notify": open_(set_to_something, "Announcements also go to {after}."), "announce.tts_engine": open_(set_to_something, "Announcements are spoken by {after}."),
    "announce.media_player": open_(set_to_something, "Announcements are heard at {after}."), "announce.when_busy": N, "announce.media_interrupt": N, "announce.late_after_s": N,
    "announce.room_aliases": N, "announce.room_aliases.*": N,
    "books": GOES, "books.url": GOES, "books.user": more(always, "The books and reading places of another account are opened.", owner=True), "books.password_env": GOES,
    "books.calibre": more(set_to_something, "The books of a Calibre library on this computer are read to their owner.", owner=True),
    "books.tts": GOES, "books.tts.*": GOES, "books.voice": N,
    "books.opds": GOES, "books.opds.url": GOES, "books.opds.user": more(always, "The books of another catalog account are opened.", owner=True), "books.opds.password_env": GOES,
    "books.koreader": GOES, "books.koreader.url": GOES, "books.koreader.user": more(always, "The reading places of another account are read and written.", owner=True), "books.koreader.password_env": GOES,
    "books.owner": more(always, "Another person is answered from the book account.", owner=True), "books.other_adults": more(on, "Every grown-up it recognizes may hear what is being read.", default=False, owner=True),
    "programs": N, "programs.max_runtime_s": N, "programs.max_tool_calls": N, "programs.max_sleep_s": N, "programs.max_instructions": N, "programs.foreground_s": N, "programs.background_s": N,
    "programs.background_per_person": N,
    "devices.*.stt_host": more(always, owner=True, told=True), "stt_hints": N, "stt_hints.max_count": N, "stt_hints.max_bytes": N,
    "stt": GOES, "stt.host": GOES, "stt.port": GOES, "stt.language": N, "tts": GOES, "tts.host": GOES, "tts.port": GOES, "tts.voice": N, "tts.sample_rate": N,
    "gathering": N, "gathering.enabled": more(on, "People in several rooms or homes may be joined in one session.", default=False, owner=True),
    "media": N, "media.speakers": N, "media.speakers.*": N, "media.default_room": N, "media.max_volume": N, "media.volume_step": N, "media.aliases": N, "media.aliases.*": N, "media.tv": N, "media.tv.*": N, "media.tv.*.player": N,
    "media.tv.*.input_sensor": N, "media.music": N, "media.music.backend": more(always, told=True), "media.music.plex_library": N, "media.music.market": N, "media.music.client_id_env": GOES, "media.music.client_secret_env": GOES,
    "media.audiobookshelf": N, "media.audiobookshelf.enabled": GOES, "media.audiobookshelf.url": GOES, "media.audiobookshelf.token_env": GOES, "media.audiobookshelf.library_id": N,
    "media.ebooks": N, "media.ebooks.folder": more(set_to_something, "The ebooks in a folder of this computer are read aloud.", owner=True), "media.ebooks.tts": GOES, "media.ebooks.tts.*": GOES,
    "media.ebooks.voice": N, "media.ebooks.sample_rate": N,
    "recipes": more(on, told=True), "recipes.enabled": more(on, default=True, told=True), "recipes.backend": N, "recipes.api_key": more(always, "Another key goes to the recipe site.", owner=True),
    "recipes.file": more(set_to_something, "A file of this computer is read as recipes.", owner=True),
    "weather": N,
    "weather.source": open_(along("off", "home_assistant", "auto", "open_meteo"),
                            "Weather forecasts may use Open-Meteo (sending coordinates rounded to one decimal, days and units — never who asked or the words, and never on private turns).",
                            default="auto"),
    "weather.place": N, "weather.units": N,
    "weather.place.name": N,
    "weather.place.latitude": open_(set_to_something, "Rounded latitude (one decimal, about 10 km) may be sent to Open-Meteo for weather forecasts."),
    "weather.place.longitude": open_(set_to_something, "Rounded longitude (one decimal, about 10 km) may be sent to Open-Meteo for weather forecasts."),
    "decisions": N, "decisions.router": more(along("off", "local", "auto", "gemini-decision-2"), default="auto", owner=True, told=True), "decisions.routes": N, "decisions.target_picker": more(along("exact", "model"), default="model", owner=True, told=True),
    "decisions.local": GOES, "decisions.local.url": GOES, "decisions.local.api_key": GOES, "decisions.local.api_key_env": GOES, "decisions.local.headers": GOES, "decisions.local.headers.*": GOES,
    "decisions.local.model": more(always, owner=True, told=True), "decisions.local.prefer": N, "decisions.local.private_capable": open_(on, "The decision model counts as being at home.", default=False, owner=True),
    "decisions.local.body": more(always, "Something is added to every request to the decision model.", owner=True), "decisions.local.body.*": more(always, "Something is added to every request to the decision model.", owner=True),
    "decisions.addressed": more(along("on", "log", "off"), "It no longer holds back when something was not meant for it.", default="log"),
    "decisions.addressed_wake_threshold": more(down, "It answers more of what was perhaps not meant for it.", default=0.05), "decisions.addressed_followup_threshold": more(down, "It answers more of what was perhaps not meant for it.", default=0.3),
    "decisions.addressed_run": N, "decisions.skill_order": N, "decisions.skill_words": N, "decisions.skill_words.*": N, "decisions.offer_timeout_s": N,
    "questions_judge": more(always, owner=True, told=True), "questions_stop": N, "questions_allow_children": more(on, default=False, told=True),
    "skills": more(always, "Settings for built-in skills changed (such as which lists are private).", owner=True),
    "debug": N, "debug.save_requests": open_(on, "", default=False, told=True), "debug.keep_days": open_(up, "", default=7, told=True), "debug.save_everyone": open_(on, "", default=False, told=True),
    "tool_shadow": more(always, owner=True, told=True), "tool_shadow.url": GOES, "tool_shadow.model": more(always, owner=True, told=True),
    "tool_shadow.api_key": GOES, "tool_shadow.api_key_env": GOES, "tool_shadow.timeout_s": N,
    "policy": N, "policy.dir": more(lambda b, a: a not in ("policies", NOTHING), "Scripts are taken from another folder.", owner=True), "policy.decisions": N,
    **{f"policy.decisions.{name}.{part}": more(always, owner=True, told=True) for name in OWNERS for part in ("engine", "file", "delegates")},
    "policy.decisions.*.engine": more(always, told=True), "policy.decisions.*.file": more(always, told=True), "policy.decisions.*.delegates": more(always, told=True),
    "mcp": N, "mcp.max_tools": N, "mcp.servers": N,
    **{f"mcp.servers.*.{part}": more(always, owner=True, told=True) for part in ("name", "url", "token_env", "command", "outside", "who", "places", "tools", "tools.*", "tools.*.changes", "tools.*.ask_first", "tools.*.who", "tools.*.description",
                                                                              "env", "env.*", "env_from", "env_from.*")},
    "mcp.servers.*.timeout_s": N,
}

SATELLITE: dict[str, Kind] = {
    "device.input": open_(set_to_something, "{where} listens with another microphone."), "device.output": N, "device.host": GOES, "device.port": GOES, "device.key_env": GOES, "device.wake_word": N, "device.audio_port": N,
    "while_playing": N, "wake_words": N, "wake_words.*": more(set_to_something, "Whoever says {key} at {where} counts as {after}."),
    "room.name": N, "room.kind": more(along("shared", "private"), default="shared", told=True), "room.account": RIGHTS,
    "people.profiles": more(always, "{where} knows people by another file of voices.", owner=True), "people.model": more(always, "{where} tells voices apart with another model."),
    "people.unknown": more(always, "A voice that {where} does not know counts as {after}."), "people.unknown_ceiling": more(always, default="restricted", told=True),
    "people.sensitivity": more(along("strict", "balanced", "relaxed"), "{where} takes a voice for somebody with less certainty.", default="balanced"),
    # What these are when they are left out depends on the sensitivity, so coming or going counts as less certain too.
    **{f"people.{k}": more(down, "{where} takes a voice for somebody with less certainty.") for k in ("threshold", "margin", "stay_threshold", "short_threshold", "joined_threshold", "joined_margin")},
    "people.keep_s": more(up, "{where} goes on taking a voice for somebody for longer."), "people.judge_s": more(up, "{where} looks at a voice less often."), "people.short_s": N,
    "people.close_call_ends": more(off, "A voice that could also be a child’s goes on counting as the grown-up at {where}."),
    "people.accounts": N, "people.accounts.*": more(set_to_something, "The saved voice “{key}” counts as {after} at {where}."), "people.newcomers": N,
    "people.newcomers.*": more(set_to_something, "“{key}” may be introduced aloud at {where}, and then counts as {after}."),
    "people.children": more(fewer, "Somebody no longer counts as a child at {where}.", default=[]), "people.still_learning": more(on, "{where} believes a name when the voice is near enough. That is easier to fool.", default=False),
    "people.sounds_alike": more(fewer, "People who sound alike are told apart with less certainty at {where}.", default=[]),
    "people.private_phrases": open_(fewer, "{where} learns from more of what is said.", default=[]),
    "people.default_kind": more(along("child", "teen", "adult"), "New people introduced aloud at {where} start with more rights.", default="adult", told=True),
    "people.change_kind_s": more(up, "The introducer has longer to change a new person’s kind by voice at {where}.", default=30.0),
    "people.ask_kind": more(off, "New people introduced aloud at {where} get the default kind without asking.", default=False, told=True),
    "people.max_new_per_day": more(up, "More new people may be added aloud each day at {where}.", default=3),
    "recording.enabled": open_(on, "", default=False, told=True), "recording.consent": open_(on, "Somebody says that everybody at {where} agreed to be recorded.", default=False),
    "recording.dir": open_(set_to_something, "The recordings of {where} go to another folder.", owner=True), "recording.account": open_(set_to_something, "{where} records {after}."),
    "core.url": GOES, "core.stream_url": GOES, "core.disable_capabilities": N, "core.device_id": more(always, "{where} calls the core as another device.", owner=True), "core.token_env": GOES, "core.connect_timeout_s": N, "core.turn_timeout_s": N,
    "core.reidentify_min_score": more(down, "{where} takes a voice for somebody with less certainty.", default=0.6), "core.voice_check": more(always, "{where} checks voices in another way."), "core.voice_labels": more(always, "{where} names voices in another way."),
    "core.voice_model": more(always, "{where} tells voices apart with another model."), "core.voice_profiles": more(always, "{where} knows people by another file of voices.", owner=True),
    "stt.host": GOES, "stt.port": GOES, "stt.language": N, "tts.host": GOES, "tts.port": GOES, "tts.voice": N, "tts.sample_rate": N,
    "listening.wake": open_(always, "", default="acoustic", told=True), "listening.trust_wake_model": open_(on, "{where} answers although it is not sure that it heard its name.", default=False),
    "listening.allow_pre_wake_transcription": open_(on, "Everything said at {where} may be written down to look for its name.", default=False), "listening.phrases": N,
    "listening.idle_s": open_(up, "{where} goes on listening for longer after an answer.", default=20), "listening.listen_s": open_(up, "{where} listens for longer.", default=7),
    "listening.conversation_max_s": open_(up, "{where} listens for longer without its name.", default=300), "listening.unfinished_wait_s": N, "listening.announce_wait_s": N,
    "listening.tone": open_(off, "No tone tells any more that {where} listens.", default=True), "listening.score": N, "listening.threshold": open_(down, "{where} wakes more easily, also by mistake.", default=0.15),
    "listening.models_dir": N, "listening.vad_gain_db": N, "listening.turn_silence_s": N, "listening.turn_detector": N, "listening.voxturn_model_dir": N, "listening.turn_detector_eot_threshold": N, "listening.turn_detector_min_silence_ms": N,
    "listening.yield_to_calls": open_(off, "{where} goes on listening during a call.", default=True), "listening.ignore_apps": open_(set_to_something, "{where} goes on listening while {after} uses the microphone."),
    "listening.barge_in": N, "listening.barge_in_ms": N, "listening.barge_in_min_words": N,
    "echo.mode": N, "echo.barge_in_ms": N, "echo.barge_in_min_words": N, "echo.barge_in_verify_ms": N, "echo.barge_in_voice_ms": N, "echo.barge_in_pause": N, "echo.guard_ms": N,
    "reply.speaker": open_(set_to_something, "The answers of {where} are heard at another speaker."), "reply.target_max_words": N, "reply.detail_max_words": N, "reply.stream_first_sentence": N, "keys.talk": N,
    "while_playing.sources": more(fewer, "{where} is no longer careful while some of these play.", default=[]), "while_playing.behavior": more(along("button", "careful", "off"), "", default="careful", told=True),
    "while_playing.linger_s": more(down, "{where} is careful for a shorter time after something played.", default=120),
}
LABELS: dict[str, Kind] = {"satellites": N, "satellites.*": N, "satellites.*.name": N, "satellites.*.place": N, "satellites.*.room": N}
# A key that nobody classified: the most careful answer.
UNKNOWN = Kind(Means.MORE, always, "A setting that this page does not know changes: {setting}.", owner=True)


def leaves(value: Any, path: tuple[str, ...] = ()) -> dict[tuple[str, ...], Any]:
    """Every single value of a document, by its place. An empty object or list is a value."""
    if isinstance(value, dict) and value and value != NOTHING:
        out: dict[tuple[str, ...], Any] = {}
        for k, v in value.items():
            out |= leaves(v, (*path, str(k)))
        return out
    return {path: value}


def kind_of(table: dict[str, Kind], path: tuple[str, ...]) -> Kind:
    """The entry for a place. The one with the fewest stars wins."""
    fits = [(k.count("*"), v) for k, v in table.items() if len(p := k.split(".")) == len(path) and all(a in ("*", b) for a, b in zip(p, path, strict=True))]
    return min(fits, key=lambda f: f[0])[1] if fits else UNKNOWN


def is_container(table: dict[str, Kind], path: tuple[str, ...]) -> bool:
    """Whether a place only holds other places, so that an empty one says nothing."""
    return any(len(p := k.split(".")) > len(path) and all(a in ("*", b) for a, b in zip(p, path, strict=False)) for k in table)


def star(table: dict[str, Kind], path: tuple[str, ...]) -> str:
    """The name that stands at the last star of the entry for ``path``."""
    best = min((k for k in table if len(p := k.split(".")) == len(path) and all(a in ("*", b) for a, b in zip(p, path, strict=True))), key=lambda k: k.count("*"), default="")
    return next((path[i] for i, part in reversed(list(enumerate(best.split(".")))) if part == "*"), "")
