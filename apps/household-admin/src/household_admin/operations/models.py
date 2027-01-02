"""Models and services: what does the thinking, the hearing and the speaking, and the keys for it."""

from __future__ import annotations

import tomllib
from dataclasses import replace
from typing import Any

from household_admin.core import at_home
from household_admin.destinations import SERVICES, Destination, key_words
from household_admin.engine import Context
from household_admin.files import hide_text, read_env, read_json, set_env, write_atomic
from household_admin.live import unseen_satellites, unseen_speech_service
from household_admin.operations import registry
from household_admin.operations.common import ADDRESS, KEY_NAME, SATELLITE, STR, plain_address, say_satellite, section
from household_admin.registry import Restart, Right
from household_admin.shapes import choice, flag, listing, number, text, thing
from household_admin.store import DECISION_KEYS, Draft, Refused, _env_names, _hosted_choice, satellite_config
from household_admin.words import host_of, satellite_name, service_words

_SLOT = thing({"id": STR, "title": STR, "what": STR, "on": flag(), "address": STR, "model": STR, "key_name": STR, "key": STR, "outside": flag(), "state": STR, "says": STR, "next": STR})
_KEY = thing({"name": STR, "set": STR, "for": listing(STR), "service": STR, "goes_to": listing(STR), "unconfirmed": listing(STR)})
_WHY = "It decides where words, sound and keys go. That is for the owner alone."
MODEL = text("the name of the model at that address", longest=120, pattern=r"[^\s\"<>]+", example="qwen3.5-9b")
SLOTS = ("chat", "second", "decision", "home", "hearing", "speaking")


def _key_state(ctx: Context, name: str) -> str:
    if not name:
        return "none"
    return "set" if ctx.ws.environ().get(name, "").strip() else "not_seen"


@registry.read("models.list", "Lists the models and services in use, where each of them is, whether it answers, and which keys are set.",
               gives=thing({"slots": listing(_SLOT), "keys": listing(_KEY), "decision": STR, "practice": flag(), "speech": listing(thing({"satellite": STR, "name": STR, "hearing": STR, "speaking": STR}))}))
def models_list(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    cfg, draft = ctx.ws.config(), ctx.ws.current().draft
    state = {s["id"]: s for s in ctx.live.services()}
    raw = draft.household

    def slot(name: str, title: str, what: str, *, on: bool, address: str, model: str, key_name: str, outside: bool) -> dict[str, Any]:
        s = state.get(name) or {"state": "unknown" if on else "off", "says": "Not checked." if on else "Not in use.", "next": ""}
        return {"id": name, "title": title, "what": what, "on": on, "address": hide_text(address), "model": model, "key_name": key_name, "key": _key_state(ctx, key_name), "outside": outside,
                "state": s["state"], "says": s["says"], "next": s["next"]}

    hosted, local = cfg.hosted, cfg.decisions.local
    online = cfg.decisions.router in ("gemini-decision-2", "auto")
    decision_key = next((k for k in DECISION_KEYS if _key_state(ctx, k) == "set"), DECISION_KEYS[0]) if online else str((raw.get("decisions") or {}).get("local", {}).get("api_key_env", "")) if local else ""
    slots = [
        slot("chat", "Chat model", "Writes the answers for everybody.", on=True, address=cfg.llm.url, model=cfg.llm.model, key_name=str(raw["llm"].get("api_key_env") or ""),
             outside=not at_home(cfg.llm.url)),
        slot("second", "Second chat model", "Answers known adults in ordinary conversations, when it is on.", on=bool(hosted and hosted.prefer), address=hosted.url if hosted else "",
             model=hosted.model if hosted else "", key_name=str((raw.get("hosted") or {}).get("api_key_env") or ""), outside=bool(hosted and not at_home(hosted.url))),
        slot("decision", "Decision model", "A small, quick one. It picks the skill and judges whether you meant the assistant at all.", on=cfg.decisions.router != "off",
             address="https://opencode.ai" if online else local.url if local else "", model="gemini-decision-2" if online else local.model if local else "", key_name=decision_key, outside=online or bool(local and cfg.decisions.router == "local" and not at_home(local.url))),
        slot("home", "Home Assistant", "Knows and switches the devices of the house.", on=cfg.ha is not None, address=cfg.ha.url if cfg.ha is not None else "", model="",
             key_name=str(((raw.get("places") or {}).get("home") or {}).get("ha", {}).get("token_env") or (raw.get("ha") or {}).get("token_env") or "") if cfg.ha is not None else "",
             outside=bool(cfg.ha is not None and not at_home(cfg.ha.url)))]
    speech = []
    for device_id, source in draft.satellites.items():
        try:
            sat = satellite_config(tomllib.loads(source))
        except ValueError:
            continue
        speech.append({"satellite": device_id, "name": satellite_name(draft.labels, device_id), "hearing": f"{sat.stt.host}:{sat.stt.port}", "speaking": f"{sat.tts.host}:{sat.tts.port}" if sat.tts else ""})
    unseen = unseen_satellites(raw, draft.satellites, draft.labels)
    for name, title, what, key in (("hearing", "Speech to text", "Turns what it hears into words.", "hearing"), ("speaking", "Voice", "Says the answers aloud.", "speaking")):
        places = sorted({s[key] for s in speech if s[key]})
        if places:
            entry = slot(name, title, what, on=True, address=", ".join(places), model="", key_name="", outside=any(not at_home(f"tcp://{p}") for p in places))
            if unseen:
                entry["next"] = f"{entry['next']} Settings of {', '.join(unseen)} are on those satellites and not seen here.".strip()
        elif unseen:
            info = unseen_speech_service(name, title, unseen)
            entry = {"id": name, "title": title, "what": what, "on": False, "address": "", "model": "", "key_name": "", "key": "none", "outside": False,
                     "state": info["state"], "says": info["says"], "next": info["next"]}
        else:
            entry = slot(name, title, what, on=False, address="", model="", key_name="", outside=False)
        slots.append(entry)
    used: dict[str, list[str]] = {}
    for s in slots:
        if s["key_name"]:
            used.setdefault(s["key_name"], []).append(s["title"])
    for name in _env_names(raw):
        used.setdefault(name, [])
    for name in read_env(ctx.ws.secrets_path):
        used.setdefault(name, [])
    there = ctx.ws.destinations(raw, draft.satellites)
    keys = [{"name": n, "set": _key_state(ctx, n), "for": f, "service": next(iter(sorted(ctx.ws.keys.owner_of(n))), ""), "goes_to": [f"{d.title}: {d.host}" for d in there if n in d.keys and d.kind != "addon"],
             "unconfirmed": [d.host if d.kind != "addon" else d.title for d in there if n in d.keys and not ctx.ws.keys.allowed(n, d)]} for n, f in sorted(used.items())]
    return {"slots": slots, "keys": keys, "decision": cfg.decisions.router, "practice": bool(cfg.ha is not None and cfg.ha.dry_run), "speech": speech}


def _endpoint(draft: Draft, where: dict[str, Any], args: dict[str, Any]) -> None:
    for ours, theirs in (("address", "url"), ("model", "model")):
        if ours in args:
            where[theirs] = plain_address(args[ours]) if ours == "address" else args[ours].strip()
    if "key_name" in args:
        where.pop("api_key", None)
        if args["key_name"]:
            where["api_key_env"] = args["key_name"]
        else:
            where.pop("api_key_env", None)


_MODEL_TAKES = {"address": ADDRESS, "model": MODEL, "key_name": {**KEY_NAME, "pattern": r"[A-Z][A-Z0-9_]+|", "description": "the name of its key, or empty for none"}}


@registry.edit("models.set_chat", "Chooses the chat model that answers everybody.", needs=(), page_only=_WHY, takes={
    **_MODEL_TAKES, "may_hear_private": flag("private things may be sent to it, although it is not on your network")})
def set_chat(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    llm = section(draft.household, "llm")
    _endpoint(draft, llm, args)
    if "may_hear_private" in args:
        llm["private_capable"] = args["may_hear_private"]
    elif "address" in args:
        llm.pop("private_capable", None)  # what was said of the old address does not hold for a new one
    return f"Chat model: {llm.get('model')} at {host_of(str(llm.get('url')))}"


@registry.edit("models.set_second", "Chooses a second chat model for known adults, or switches it off.", needs=("on",), page_only=_WHY, takes={"on": flag(), **_MODEL_TAKES})
def set_second(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    if not args["on"] and "hosted" not in draft.household:
        return "No second chat model"
    hosted = section(draft.household, "hosted")
    _endpoint(draft, hosted, args)
    hosted["prefer"] = args["on"]
    return f"Second chat model: {hosted.get('model')} at {host_of(str(hosted.get('url')))}" if args["on"] else "Switch the second chat model off"


@registry.edit("models.set_decision", "Chooses where the quick decisions are made: online, at home, or nowhere.", needs=("where",), page_only=_WHY, takes={
    "where": choice("online", "home", "off"), **_MODEL_TAKES, "send_device_names": flag("the names of your devices go with the question, which helps to find the right one")})
def set_decision(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    decisions = section(draft.household, "decisions")
    decisions["router"] = {"online": "gemini-decision-2", "home": "local", "off": "off"}[args["where"]]
    if args["where"] == "home":
        local = section(decisions, "local")
        _endpoint(draft, local, args)
        if not local.get("url") or not local.get("model"):
            raise Refused("Say the address and the name of the model.", code="bad_input", status=400)
    if "send_device_names" in args:
        decisions["target_picker"] = "model" if args["send_device_names"] else "exact"
    return {"online": "Quick decisions are made online", "home": "Quick decisions are made at home", "off": "No quick decisions: the chat model does everything"}[args["where"]]


@registry.edit("models.set_home_assistant", "Says where Home Assistant is, which key opens it, and whether things are really switched.", needs=(),
               page_only=_WHY, takes={"address": ADDRESS, "key_name": _MODEL_TAKES["key_name"], "practice": flag("practice mode: nothing is really switched")})
def set_home_assistant(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    ha = section(draft.household, "ha")
    if "address" in args:
        ha["url"] = plain_address(args["address"])
    if "key_name" in args:
        ha.pop("token", None)
        if args["key_name"]:
            ha["token_env"] = args["key_name"]
        else:
            ha.pop("token_env", None)
    if "practice" in args:
        ha["dry_run"] = args["practice"]
    return "Practice mode on" if args.get("practice") else "Change how Home Assistant is reached"


_PLACE = text("a computer and a port", longest=120, pattern=r"[A-Za-z0-9.-]+:\d{2,5}", example="speech-server.example:10300")


@registry.edit("models.set_speech", "Says which speech server a satellite uses to hear and to speak.", needs=("satellite",), restart=Restart.SATELLITE,
               page_only=_WHY, takes={"satellite": SATELLITE, "hearing": _PLACE, "speaking": _PLACE})
def set_speech(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    changes: dict[tuple[str, str], Any] = {}
    for ours, table in (("hearing", "stt"), ("speaking", "tts")):
        if ours in args:
            host, _, port = args[ours].rpartition(":")
            changes |= {(table, "host"): host, (table, "port"): int(port)}
    draft.set_satellite(args["satellite"], changes)
    return f"Change the speech servers of {say_satellite(draft, args['satellite'])}"


def _update_deleted_keys(ctx: Context, *, add: str | None = None, remove: str | None = None) -> None:
    path = ctx.ws.admin / "deleted-keys.json"
    current = read_json(path, [])
    names = {str(x) for x in current if isinstance(x, str)} if isinstance(current, list) else set()
    if add:
        names.add(add)
    if remove:
        names.discard(remove)
    import json as _json
    write_atomic(path, _json.dumps(sorted(names), indent=1) + "\n", mode=0o600)


@registry.act("models.set_key", "Stores a key for one service. It goes to that service where it is now, and nowhere else. It is never shown again.", needs=("name", "value"), takes={
    "name": KEY_NAME, "value": text("the key itself", longest=4096), "service": choice(*SERVICES, what="what the key opens; may be left out for a key that is known")}, gives=thing({"name": STR, "set": flag(), "service": STR}),
    right=Right.OWNER, restart=Restart.CORE, page_only="A key must not pass through a model or an app.")
def set_key(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    with ctx.ws.exclusive():
        name, draft = args["name"], ctx.ws.current().draft
        there = ctx.ws.destinations(draft.household, draft.satellites)
        kinds = ctx.ws.keys.owner_of(name) | {d.kind for d in there if name in d.keys}
        kind = args.get("service") or (next(iter(kinds)) if len(kinds) == 1 else "decision" if name in DECISION_KEYS else "")
        if not kind:
            raise Refused("Say which service this key opens.", code="bad_input", status=400, hint="A key only ever goes to the service it was typed for.")
        if used := {d.kind for d in there if name in d.keys} - {kind}:
            raise Refused(f"{name} is in use for {service_words(used)}.", hint="Give the new key a name of its own.")
        set_env(ctx.ws.secrets_path, name, args["value"].strip())
        _update_deleted_keys(ctx, remove=name)
        ctx.ws.keys.typed(name, kind, there)
        ctx.ws.note_change("models.set_key", f"Set the key {name}, for {service_words([kind])}", by=ctx.caller.name, restart={"core": True, "satellites": []})
    return {"name": name, "set": True, "service": kind}


def _key_places(ctx: Context, name: str) -> list[Destination]:
    """Where the settings send a key now, if that is for the service it was typed for."""
    draft = ctx.ws.current().draft
    there = [d for d in ctx.ws.destinations(draft.household, draft.satellites) if name in d.keys]
    if not there:
        raise Refused(f"The settings use {name} nowhere.")
    kinds = ctx.ws.keys.owner_of(name)
    if strange := {d.kind for d in there} - kinds if kinds else set():
        raise Refused(f"The key {name} belongs to {service_words(kinds)}, and the settings send it to {service_words(strange)}.", code="other_key", hint="Type a key of its own for that service.")
    return there


@registry.act("models.confirm_key", "Agrees that a key goes to where its service is now, after the settings were changed by hand.", needs=("name",), takes={"name": KEY_NAME}, gives=thing({"name": STR, "goes_to": listing(STR)}),
              right=Right.OWNER, page_only="Where a key goes is for the owner alone.", asks="May this key go there?", confirm="Whoever runs that computer can then use the key.",
              tells=lambda ctx, args: [f"{key_words(args['name'])} is sent to {d.title}{'' if d.kind == 'addon' else ' at ' + d.host}." for d in _key_places(ctx, args["name"])])
def confirm_key(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    with ctx.ws.exclusive():
        there = _key_places(ctx, args["name"])
        ctx.ws.keys.agree([replace(d, keys=(args["name"],)) for d in there])
        ctx.ws.note_change("models.confirm_key", f"Let the key {args['name']} go to {', '.join(d.host for d in there)}", by=ctx.caller.name)
    return {"name": args["name"], "goes_to": [d.host for d in there]}


@registry.act("models.remove_key", "Takes a stored key away.", needs=("name",), takes={"name": KEY_NAME}, gives=thing({"name": STR, "set": flag()}), right=Right.OWNER, destructive=True,
              restart=Restart.CORE, page_only="Keys are only handled by the owner.", asks="Take this key away?", confirm="The key is deleted and cannot be brought back. You need it again if you change your mind.")
def remove_key(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    with ctx.ws.exclusive():
        household = ctx.ws.current().draft.household
        needed = args["name"] in _env_names(household) or (_hosted_choice(household) and args["name"] in DECISION_KEYS and not any(
            _key_state(ctx, k) == "set" for k in DECISION_KEYS if k != args["name"]))
        if needed and args["name"] not in ctx.ws._environ:
            raise Refused(f"The settings still name {args['name']}, and the core would not start without it.", hint="Choose another model or key name first.")
        set_env(ctx.ws.secrets_path, args["name"], None)
        _update_deleted_keys(ctx, add=args["name"])
        ctx.ws.keys.forget(args["name"])
        ctx.ws.note_change("models.remove_key", f"Take the key {args['name']} away", by=ctx.caller.name, restart={"core": True, "satellites": []})
    return {"name": args["name"], "set": False}


@registry.read("models.test", "Tries whether a model or service answers now.", takes={"slot": choice(*SLOTS)}, needs=("slot",),
               gives=thing({"ok": flag(), "says": STR, "ms": number(whole=True)}))
def test(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    return ctx.live.test(args["slot"])
