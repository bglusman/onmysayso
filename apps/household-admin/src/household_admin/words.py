"""Settings and changes in plain words. Nothing here decides anything."""

from __future__ import annotations

import tomllib
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from onmysayso_voice.speakerid.access import PROFILES, Cap

from household_admin.classes import HOUSEHOLD, NOTHING, RIGHTS, SATELLITE, Kind, is_container, kind_of, leaves, star
from household_admin.core import HouseholdConfig, at_home, caps_for, endpoint_is_private_capable
from household_admin.destinations import SERVICES, Destination, key_words
from household_admin.files import hide, show_command
from household_admin.rules import BY_NAME

if TYPE_CHECKING:
    from household_admin.store import Current, Draft

ROLES: dict[str, str] = {"adult": "adult", "teen": "teen", "child": "child", "guest": "guest", "household": "somebody of the household",
                         "unknown": "unknown voice"}
CAPS: dict[str, tuple[str, str]] = {  # right -> what somebody may do with it, and what to know about it
    "LOCAL_ANSWER": ("ask questions and talk", ""),
    "TIMERS": ("set timers", ""),
    "DEVICE_CONTROL": ("use lights, music and other devices", ""),
    "MEMORY_READ": ("hear what the household asked it to remember", ""),
    "MEMORY_WRITE": ("have things remembered", ""),
    "WEB_EGRESS": ("search the web", "The search words leave the house."),
    "HOSTED_MODELS": ("be answered by an online model", "What they say leaves the house as text."),
    "PRIVACY_OVERRIDE": ("change privacy rules by saying so", ""),
    "LOCKS": ("open locks, garage doors and blinds, and work the alarm", "A voice is a good hint and a poor password: a recording can fool it."),
    "PURCHASES": ("buy things", "No skill buys anything today."),
    "READ_PRIVATE_MEMORY": ("hear their own private notes read out", "Anybody in the room hears them too."),
    "HOSTED_AUDIO": ("have the sound of their voice sent to an online service", "No skill does this today."),
}
SENSITIVE = ("LOCKS", "PURCHASES", "READ_PRIVATE_MEMORY", "HOSTED_AUDIO")

_LABELS: dict[str, str] = {  # path of a setting, * for a name -> what it is called here
    "language": "Language of the answers",
    "turn_deadline_s": "Longest wait for an answer, in seconds",
    "wait_line_after_s": "Seconds before it says “one moment”",
    "devices.*": "Satellite {0}",
    "devices.*.token_sha256": "Key of {0}",
    "devices.*.user": "Whose device {0} is",
    "devices.*.ceiling": "The most that {0} may do",
    "devices.*.default_mode": "Privacy at {0}",
    "devices.*.attested_accounts.*": "{1} at {0}",
    "devices.*.attested_accounts.*.person": "Name of {1} at {0}",
    "devices.*.attested_accounts.*.ceiling": "What {1} counts as at {0}",
    "devices.*.attested_accounts.*.caps": "What {1} may do at {0}",
    "gateway.attested_adult_caps": "What every known adult may do",
    "gateway.allow_voice_newcomers": "Allow new people introduced by voice",
    "gateway.voice_newcomer_default_kind": "Most a voice-introduced person counts as",
    "gateway.voice_newcomers_can_manage": "Voice-introduced people may introduce, change or forget others",
    "people.*": "Preferences of {0}",
    "people.*.style": "How it talks to {0}",
    "people.*.ask_first": "Asks {0} what they think first",
    "people.*.memory": "Remembers what {0} says, for them alone",
    "people.*.words": "Private speech words of {0}",
    "llm.url": "Address of the chat model", "llm.model": "Chat model", "llm.api_key_env": "Name of the chat model's key",
    "llm.private_capable": "Chat model may hear private things",
    "hosted": "Second chat model, for known adults", "hosted.url": "Address of the second chat model", "hosted.model": "Second chat model",
    "hosted.prefer": "Second chat model answers known adults",
    "hosted.api_key_env": "Name of the second model's key",
    "decisions.router": "Who makes the quick decisions", "decisions.local": "Decision model at home",
    "decisions.local.url": "Address of the decision model", "decisions.local.model": "Decision model",
    "decisions.addressed": "Check whether it was meant at all", "decisions.skill_order": "Order of skills when several fit",
    "decisions.skill_words.*": "Your own word “{0}”", "decisions.target_picker": "Names of your devices go to the decision model",
    "ha.url": "Address of Home Assistant", "ha.home_tool": "Lights and devices", "ha.dry_run": "Practice mode (nothing is really switched)",
    "ha.token_env": "Name of the Home Assistant key",
    "media": "Music", "media.music.backend": "Music service", "media.speakers.*": "Speaker of the {0}", "media.default_room": "Usual room for music",
    "media.max_volume": "Loudest volume, in percent", "recipes": "Recipes", "recipes.enabled": "Recipes", "programs": "Several steps in one go",
    "stt_hints": "Own words for speech-to-text", "stt_hints.max_count": "Most words given as hints", "stt_hints.max_bytes": "Most text given as hints, in bytes",
    "devices.*.stt_host": "Speech-to-text server of this satellite",
    "weather": "Weather", "weather.source": "Where weather forecasts come from",
    "weather.units": "Units of the online weather", "weather.place": "Weather place", "weather.place.name": "Name of the weather place",
    "weather.place.latitude": "Latitude (sent rounded to 1 decimal)", "weather.place.longitude": "Longitude (sent rounded to 1 decimal)",
    "questions_allow_children": "Children may play the question game",
    "tool_shadow": "Small model on trial", "tool_shadow.url": "Address of the small model on trial", "tool_shadow.model": "Small model on trial",
    "tool_shadow.api_key": "Key of the small model on trial", "tool_shadow.api_key_env": "Key of the small model on trial", "tool_shadow.timeout_s": "Longest wait for the small model on trial",
    "debug.save_requests": "Record of requests", "debug.keep_days": "Days the record is kept", "debug.save_everyone": "Record guests and unknown voices too",
    "policy.dir": "Folder of the scripts", "policy.decisions.*": "Rule “{0}”", "policy.decisions.*.file": "Script of the rule “{0}”",
    "mcp.servers.*": "Add-on {0}",
    "satellites.*.name": "Name shown for {0}", "satellites.*.place": "Place of {0}",
}
_SATELLITE: dict[str, str] = {
    "room.name": "Room", "room.kind": "Kind of room", "room.account": "Who speaks here", "people.unknown_ceiling": "What an unknown voice may do",
    "people.newcomers": "Can be introduced aloud", "people.children": "Children", "people.accounts": "Known voices",
    "people.default_kind": "Default kind for new people", "people.change_kind_s": "Seconds to change a new person’s kind by voice",
    "people.sounds_alike": "People who sound alike",
    "people.ask_kind": "Ask the kind when meeting someone new", "people.max_new_per_day": "New people allowed by voice per day",
    "people.sensitivity": "How sure it must be of a voice", "listening.wake": "Waits for its name", "listening.phrases": "Names it answers to",
    "listening.idle_s": "Seconds it keeps listening after an answer", "listening.listen_s": "Seconds it waits for somebody to speak",
    "listening.conversation_max_s": "Longest conversation, in seconds", "listening.turn_silence_s": "How long it waits when you pause, in seconds", "listening.barge_in": "Can be interrupted", "echo.mode": "Can be interrupted",
    "listening.tone": "Tone when it wakes", "while_playing.behavior": "While something plays", "while_playing.sources": "What it can hear playing",
    "recording.enabled": "Records the sound", "device.wake_word": "Name it answers to",
}
_VALUES: dict[str, str] = {
    "shared": "shared, everybody is a guest", "private": "private", "careful": "careful", "button": "only the button", "off": "off",
    "gemini-decision-2": "online (opencode.ai)", "local": "at home", "auto": "automatic", "all_but_high_harm": "everything but the sensitive things",
    "all": "everything", "music_assistant": "Music Assistant", "acoustic": "yes", "transcript": "yes, by writing down everything it hears",
    "home_assistant": "Home Assistant", "open_meteo": "Open-Meteo (online)", "metric": "Celsius and kilometres", "imperial": "Fahrenheit and miles",
    **{k: v for k, v in ROLES.items() if k in ("adult", "teen", "child")}, "unknown": "as little as possible", "restricted": "as little as possible",
}


def a(noun: str) -> str:
    return f"{'an' if noun[:1] in 'aeiou' else 'a'} {noun}"


def satellite_name(labels: Mapping[str, Any], device_id: str) -> str:
    known = labels.get("satellites")
    label = known.get(device_id) if isinstance(known, dict) else None
    return str((label.get("name") if isinstance(label, dict) else "") or device_id.replace("-", " ").replace("_", " ").capitalize())


def sound_labels(labels: Any) -> dict[str, Any]:
    """Names and places as this app writes them. Whatever else stands in the file is left out: a name must never stop a screen."""
    known = labels.get("satellites") if isinstance(labels, dict) else None
    out = {str(i): {k: v for k, v in label.items() if k in ("name", "place", "room") and isinstance(v, str)} for i, label in known.items() if isinstance(label, dict)} if isinstance(known, dict) else {}
    return {"satellites": out} if out else {}


def service_words(kinds: Iterable[str]) -> str:
    return " and ".join(SERVICES[k] if k in SERVICES else k for k in sorted(kinds))


def cap_words(names: Any) -> str:
    return ", ".join(CAPS[n][0] if n in CAPS else str(n) for n in names) if names else "nothing"


def _value(value: Any, path: list[str]) -> str:
    if value == {"__nothing__": True}:
        return "not set"
    if value is None:
        return "nobody" if path[-1] == "user" else "any" if path[-1] == "language" else "not set"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if path[-1] == "caps" and isinstance(value, list):
        return cap_words(value)
    if isinstance(value, list):
        return ", ".join(str(v) for v in value) or "nothing"
    if isinstance(value, dict):
        if "person" in value:
            return f"{value['person']}, {ROLES.get(str(value.get('ceiling')), 'unknown voice')}"
        if "device_id" in value:
            return "paired"
        if "engine" in value:
            return "your own script" if value["engine"] != "builtin" else "built in"
        shown = [f"{k}: {_value(v, [*path, k])}" for k, v in value.items() if not isinstance(v, (dict, list))]
        return ", ".join(shown) or "set"
    if path[-1] == "file":
        return f"script {value}"
    text = str(value)
    return _VALUES.get(text, text) if path[-1] not in ("name", "person", "model", "style", "account") else text or "nothing"


def _label(table: dict[str, str], path: list[str], names: list[str]) -> str:
    """The longest known beginning of ``path``. ``names``: what each * stands for."""
    for n in range(len(path), 0, -1):
        for key, text in table.items():
            parts = key.split(".")
            if len(parts) == n and all(p in ("*", q) for p, q in zip(parts, path, strict=False)):
                stars = [names[i] for i, p in enumerate(parts) if p == "*"]
                rest = " › ".join(path[n:]).replace("_", " ")
                return text.format(*stars) + (f" › {rest}" if rest else "")
    return " › ".join(path).replace("_", " ")


def changes(op: dict[str, Any], before: Draft, after: Draft) -> list[dict[str, Any]]:
    """One difference as lines for a person: what, from, to; and ``setting``, where it is in the file."""
    if op["file"] == "satellite":
        return _satellite_changes(op, after if op["satellite"] in after.satellites else before)
    path = [str(p) for p in op["path"]]
    if op["file"] == "policy":
        gone, new = op["after"] == NOTHING, op["before"] == NOTHING
        there = "in use" if new and path[0] in before.policies else "new" if new else "changed"
        return [{"what": f"File policies/{path[0]}", "before": "in use" if gone else "not in use" if new else "as it was", "after": "no longer in use" if gone else there, "setting": f"policies/{path[0]}"}]
    names = list(path)
    accounts = {a: str(s.get("person")) for d in (*before.household.get("devices", []), *after.household.get("devices", [])) if isinstance(d, dict)
                for a, s in (d.get("attested_accounts") or {}).items() if isinstance(s, dict)}
    for i, part in enumerate(path):
        if i == 1 and path[0] in ("devices", "satellites"):
            names[i] = satellite_name({**before.labels, **after.labels} if path[0] == "devices" else {}, part)
        elif i == 3 and path[2] == "attested_accounts":
            names[i] = accounts.get(part, part)
        elif i == 2 and path[:2] == ["policy", "decisions"] and part in BY_NAME:
            names[i] = BY_NAME[part].title
    if path[-1] == "caps" and len(path) == 5:
        return [_caps_change(op, path, _label(_LABELS, path, names), before, after)]
    shown = [hide(op[k], tuple(path)) for k in ("before", "after")]
    return [{"what": _label(_LABELS, path, names), "before": _value(shown[0], path), "after": _value(shown[1], path), "setting": ".".join(path)}]


def together(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The same change at several satellites as one line."""
    out: list[dict[str, Any]] = []
    for line in lines:
        what, at, place = line["what"].rpartition(" at ")
        same = next((o for o in out if at and o["what"].startswith(what + at) and (o["before"], o["after"]) == (line["before"], line["after"])), None)
        if same is None:
            out.append(dict(line))
        else:
            same["what"] += f", {place}"
            same["setting"] += f", {line['setting']}"
    return out


def _caps_change(op: dict[str, Any], path: list[str], what: str, before: Draft, after: Draft) -> dict[str, Any]:
    """What somebody may do, told by the difference only: the full list is long and nobody would find it."""
    def caps(draft: Draft, value: Any) -> Cap:
        account = next((d["attested_accounts"].get(path[3]) or {} for d in draft.household["devices"] if d.get("device_id") == path[1]), {})
        default = (draft.household.get("gateway") or {}).get("attested_adult_caps", "all_but_high_harm")
        return caps_for(default if value in (None, {"__nothing__": True}) else value, str(account.get("ceiling", "unknown")))
    try:
        old, new = caps(before, op["before"]), caps(after, op["after"])
    except ValueError:
        return {"what": what, "before": _value(op["before"], path), "after": _value(op["after"], path), "setting": ".".join(path)}

    def tell(one: Cap, other: Cap) -> str:
        yes, no = [c.name for c in Cap if c in one & ~other], [c.name for c in Cap if c in other & ~one]
        return "; ".join([*([f"may {cap_words(yes)}"] if yes else []), *([f"may not {cap_words(no)}"] if no else [])]) or "the same, written differently"
    return {"what": what, "before": tell(old, new), "after": tell(new, old), "setting": ".".join(path)}


def _satellite_changes(op: dict[str, Any], names: Draft) -> list[dict[str, Any]]:
    from household_admin.store import _NOTHING, compare

    where = satellite_name(names.labels, op["satellite"])
    if op["before"] == _NOTHING or op["after"] == _NOTHING:
        gone = op["after"] == _NOTHING
        return [{"what": f"File satellites/{op['satellite']}.toml, {where}", "before": "there" if gone else "not set", "after": "removed" if gone else "new",
                 "setting": f"satellites/{op['satellite']}.toml"}]
    try:
        found = compare(tomllib.loads(op["before"]), tomllib.loads(op["after"]))
    except tomllib.TOMLDecodeError:
        found = []
    head = [{"what": f"File satellites/{op['satellite']}.toml", "before": "as it was", "after": "changed", "setting": f"satellites/{op['satellite']}.toml"}] if op.get("whole") else []
    return head + [{"what": f"{_label(_SATELLITE, d['path'], d['path'])}, {where}", "before": _value(d["before"], d["path"]), "after": _value(d["after"], d["path"]),
             "setting": f"satellites/{op['satellite']}.toml: {'.'.join(d['path'])}"} for d in found] or [
        {"what": f"Wording of the file of {where}", "before": "", "after": "", "setting": f"satellites/{op['satellite']}.toml"}]


# ------------------------------------------------------------------ what lets more happen

def rights(cfg: HouseholdConfig) -> dict[tuple[str, str], Cap]:
    """What everybody may do at each device at most, by device and person."""
    out: dict[tuple[str, str], Cap] = {}
    for d in cfg.devices:
        if d.gateway:
            for spec in d.attested_accounts.values():
                grant = spec.caps if spec.caps is not None else cfg.gateway.attested_adult_caps
                key = (d.device_id, spec.person)
                out[key] = out.get(key, Cap.NONE) | caps_for(grant, spec.ceiling)
        else:
            out[(d.device_id, d.user or "Anybody")] = PROFILES[d.ceiling]
    return out


def host_of(url: str) -> str:
    try:
        return urlsplit(url).hostname or "an unknown address"
    except ValueError:
        return "an unknown address"


def _goes_out(cfg: HouseholdConfig) -> dict[str, str]:
    """What leaves the house because of a setting: a name for each way out, and how to say it."""
    out: dict[str, str] = {}
    if not endpoint_is_private_capable(cfg.llm):
        out[f"llm {host_of(cfg.llm.url)}"] = f"Everything people say, children and guests included, goes to {host_of(cfg.llm.url)} as text."
    if cfg.hosted is not None and cfg.hosted.prefer:
        out[f"hosted {host_of(cfg.hosted.url)}"] = f"What known adults say in ordinary turns goes to {host_of(cfg.hosted.url)} as text."
    if cfg.decisions.router == "gemini-decision-2":
        out["decisions"] = "What known adults say goes to opencode.ai as text, to choose a skill."
        if cfg.decisions.target_picker == "model":
            out["targets"] = "The names of your devices go to opencode.ai with it."
    if cfg.questions_judge != "local":
        out["judge"] = "What is said in the question game goes to opencode.ai."
    if cfg.media is not None and cfg.media.config.music_backend == "spotify":
        out["spotify"] = "The names of songs people ask for go to Spotify."
    if cfg.media is not None and cfg.media.config.music_backend == "music_assistant":
        out["music"] = "The names of songs people ask for go to the services set up in Music Assistant."
    if cfg.recipes is not None:
        out["recipes"] = "The names of dishes people ask for go to TheMealDB."
    if cfg.weather.source in ("auto", "open_meteo") and cfg.weather.place is not None:
        out["weather"] = (
            "Coordinates rounded to one decimal (about 10 km), forecast days and units go to "
            "api.open-meteo.com for weather (never who asked or the words, and never on private turns)."
        )
    for s in cfg.mcp.servers if cfg.mcp else ():
        for t in s.tools:
            who = f"{t.users.who.value} {sorted(t.users.people)}"
            out[f"mcp {t.offered_as} {t.changes} {t.ask_first} {who}"] = (
                f"The add-on {s.name.replace('_', ' ')} may be used for “{t.name}”" + (", which sends words outside." if s.outside else "."))
    return out


def moved_words(there: list[Destination], agree: list[Destination], said: list[str]) -> list[str]:
    """What goes to a new address, and which key goes with it. ``said``: what was said already, so that nothing is told twice."""
    out = [f"{d.what} goes to {d.host}{'' if d.kind not in ('hearing', 'speaking', 'home', 'books', 'voice') or at_home(d.to) else ', outside your home'}." for d in there if d.kind != "addon" and not any(d.host.partition(":")[0] in s for s in said if d.kind in ("chat", "second", "decision"))]
    for d in agree:
        out += [f"{key_words(k)} is sent to {d.host if d.kind != 'addon' else d.title}." for k in d.keys]
    return out


def classed(before: Draft, after: Draft) -> tuple[list[str], list[str], list[str]]:
    """What the list of classes says about a change: a sentence for each setting that lets more happen, the settings that are the
    owner's, and plain sentences for the settings of which something better should have been said. It goes over every single value, so that nothing slips by because it came with something larger."""
    from household_admin.store import _keyed

    says, owner, plain = list[str](), list[str](), list[str]()

    def one(table: dict[str, Kind], path: tuple[str, ...], old: Any, new: Any, where: str, setting: str) -> None:
        if is_container(table, path) and all(v in ({}, [], NOTHING, None) for v in (old, new)):
            return
        kind = kind_of(table, path)
        a, b = (kind.default if v == NOTHING and kind.default != NOTHING else v for v in (old, new))
        if a == b:
            return
        if kind.owner:
            owner.append(setting)
        if not kind.judge(a, b) or kind is RIGHTS:
            return
        shown = [_value(hide(v, path), list(path)) for v in (a, b)]
        if kind.told:
            plain.append(f"{setting} changes from {shown[0]} to {shown[1]}.")
        else:
            says.append(kind.says.format(where=where, key=star(table, path), before=shown[0], after=shown[1], setting=setting))

    was, will = leaves(_keyed(before.household)), leaves(_keyed(after.household))
    devices, left = ({d.get("device_id") for d in x.household.get("devices", []) if isinstance(d, dict)} for x in (before, after))
    for path in dict.fromkeys((*was, *will)):
        old, new = was.get(path, NOTHING), will.get(path, NOTHING)
        if old == new or path == ():
            continue
        section, name = path[0], path[1] if len(path) > 1 else ""
        where = name if section == "people" else satellite_name(after.labels, name) if section == "devices" and name else ""
        if section == "devices" and name and name not in devices:
            owner.append("a new device")  # ``widens`` says what it may do
            continue
        if section == "devices" and name and name not in left:
            continue  # it is gone, and with it everything it could do
        one(HOUSEHOLD, path, old, new, where, ".".join(path))
    for name, text in after.satellites.items():
        if text == before.satellites.get(name):
            continue
        where = satellite_name(after.labels, name)
        if name not in before.satellites:
            owner.append(f"satellites/{name}.toml")
            says.append(f"The settings of {where} are new: what it hears goes where its file says.")
            continue
        try:
            a, b = leaves(tomllib.loads(before.satellites[name])), leaves(tomllib.loads(text))
        except tomllib.TOMLDecodeError:
            a, b = {}, leaves(tomllib.loads(text))  # a broken file is compared with nothing
        for path in dict.fromkeys((*a, *b)):
            if a.get(path, NOTHING) != b.get(path, NOTHING):
                one(SATELLITE, path, a.get(path, NOTHING), b.get(path, NOTHING), where, f"{where}: {'.'.join(path)}")
    return list(dict.fromkeys(says)), list(dict.fromkeys(owner)), plain


def widens(now: Current, draft: Draft, cfg: HouseholdConfig) -> list[str]:
    """Everything that lets somebody do more, or lets more leave the house or be kept. Settings that could not be read before are
    compared with nothing, so all of it is named."""
    from household_admin.store import satellite_config

    old, out = now.cfg, list[str]()

    def name(device: str) -> str:
        return satellite_name(draft.labels, device)

    before = rights(old) if old else {}
    devices_before = {d for d, _ in before}
    more_at: dict[tuple[str, str], list[str]] = {}
    for (device, person), caps in rights(cfg).items():
        if device in devices_before and (more := [c.name for c in Cap if c.name and c in caps & ~before.get((device, person), Cap.NONE)]):
            more_at.setdefault(("An unknown voice" if person == "Unknown" else person, cap_words(more)), []).append(name(device))
    out += [f"{who} may now {what} ({', '.join(places)})." for (who, what), places in more_at.items()]
    for device in sorted({d for d, _ in rights(cfg)} - devices_before):
        out.append(f"A new device, {name(device)}, may talk to the assistant.")
    ways = _goes_out(old) if old else {}
    out += [text for way, text in _goes_out(cfg).items() if way not in ways]
    if cfg.llm.private_capable and not (old and old.llm.private_capable):
        out.append(f"Private things may be sent to the chat model at {host_of(cfg.llm.url)}.")
    if cfg.debug.save_requests and not (old and old.debug.save_requests):
        out.append("What people say and what they are told is written down and kept. Tell everybody who can be heard.")
    if cfg.debug.save_everyone and not (old and old.debug.save_everyone):
        out.append("What guests and unknown voices say is written down too.")
    if cfg.debug.save_requests and old and old.debug.save_requests and cfg.debug.keep_days > old.debug.keep_days:
        out.append(f"What was said is kept for {cfg.debug.keep_days} days instead of {old.debug.keep_days}.")
    if cfg.questions_allow_children and not (old and old.questions_allow_children):
        out.append("Children may play the question game.")
    for person, p in cfg.people.items():
        if p.memory and not (old and person in old.people and old.people[person].memory):
            out.append(f"What {person} says is remembered, for them alone.")
    if old and old.ha is not None and old.ha.dry_run and cfg.ha is not None and not cfg.ha.dry_run:
        out.append("Practice mode ends: the assistant really switches things.")
    if cfg.ha is not None and cfg.ha.home_tool and not (old and old.ha is not None and old.ha.home_tool):
        out.append("People who may use devices can now switch what Home Assistant shares.")
    servers = {s.name: s for s in old.mcp.servers} if old and old.mcp else {}
    for s in cfg.mcp.servers if cfg.mcp else ():
        was = servers.get(s.name)
        if s.command and (was is None or was.command != s.command):
            out.append(f"The core starts a program for the add-on {s.name.replace('_', ' ')}: {show_command(s.command)}")
        elif was is None or was.url != s.url:
            out.append(f"The add-on {s.name.replace('_', ' ')} is at {host_of(s.url)}.")
        if was is not None and (was.env != s.env or (s.outside, s.command) != (was.outside, was.command) and s.outside != was.outside):
            out.append(f"The add-on {s.name.replace('_', ' ')} is started or treated in another way.")
    for decision, spec in cfg.policy.decisions.items():
        if spec.engine != "builtin" and not (old and old.policy.decisions.get(decision) == spec):
            out.append(f"Your own script decides “{BY_NAME[decision].title}”. It may allow more than the built-in rule.")
    if old:
        for decision, spec in old.policy.decisions.items():
            if spec.engine != "builtin" and cfg.policy.decisions.get(decision, None) != spec and (
                    decision not in cfg.policy.decisions or cfg.policy.decisions[decision].engine == "builtin"):
                out.append(f"The built-in rule decides “{BY_NAME[decision].title}” again. Your script may have been stricter.")
    for device, text in draft.satellites.items():
        if text == now.draft.satellites.get(device):
            continue
        new_raw = tomllib.loads(text)
        old_text = now.draft.satellites.get(device)
        out += _satellite_widens(name(device), satellite_config(new_raw), _read_or_none(old_text))
    return out


def _read_or_none(text: str | None) -> Any:
    from household_admin.store import satellite_config

    if text is None:
        return None
    try:
        return satellite_config(tomllib.loads(text))
    except ValueError:
        return None


def _is_private(cfg: Any) -> bool:
    return bool(getattr(cfg, "private", False)) or getattr(getattr(cfg, "kind", None), "value", "") == "private"


def _satellite_widens(name: str, new: Any, old: Any) -> list[str]:
    out = []
    if new.people is None and _is_private(new) and (old is None or not _is_private(old) or old.account != new.account or old.people is not None):
        out.append(f"Whoever speaks at {name} is treated as its owner, with that person's memory and rights.")
    if new.people is not None and (old is None or old.people is None or new.unknown_ceiling.value > old.unknown_ceiling.value):
        if new.unknown_ceiling.name != "RESTRICTED":
            out.append(f"An unknown voice at {name} may do as much as {a(ROLES[new.unknown_ceiling.name.lower()])}.")
    if new.recording.enabled and not (old is not None and old.recording.enabled):
        out.append(f"{name} records the sound of the room. Everybody who can be heard has to agree.")
    if getattr(new, "wake", "") in ("off", "transcript") and (old is None or getattr(old, "wake", "") != new.wake):
        out.append(f"{name} no longer waits for its name: it " + ("answers everything it hears." if new.wake == "off" else "has everything it hears written down."))
    was = old.playback.behavior if old is not None and hasattr(old, "playback") else "careful"
    if hasattr(new, "playback") and new.playback.sources and new.playback.behavior == "off" and was != "off":
        out.append(f"{name} is no longer careful while something plays: a voice from the television may be taken for a person.")
    return out
