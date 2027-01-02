"""Rooms and satellites: what listens where, for whom, and how."""

from __future__ import annotations

import tomllib
from typing import Any

from onmysayso_protocol.messages import room_name_problem
from onmysayso_voice.turn_config import DEFAULT_TURN_SILENCE_S, MAX_TURN_SILENCE_S, MIN_TURN_SILENCE_S

from household_admin import pairing
from household_admin.engine import Context
from household_admin.operations import registry
from household_admin.operations.common import NAME, PERSON, ROLE, ROOM, SATELLITE, STR, gateway, say_satellite, slug
from household_admin.qr import qr
from household_admin.registry import Restart, Right
from household_admin.shapes import choice, flag, listing, maybe, number, text, thing
from household_admin.store import Draft, Refused, Workspace, satellite_config
from household_admin.words import a, satellite_name

_PLACE = thing({"name": STR, "has_home_control": flag(), "has_speakers": flag(), "timezone": STR, "until": STR})
_WHO = thing({"person": STR, "role": STR, "account": STR})
_LISTENING = thing({"wake": STR, "names": listing(STR), "after_answer_s": maybe(number()), "conversation_max_s": number(), "turn_silence_s": number(), "interrupt": flag(),
                    "while_playing": STR, "hears_playing": listing(STR), "tone": maybe(flag())})
_ONE = thing({
    "id": STR, "name": STR, "kind": STR, "room": STR, "place": STR, "room_kind": STR, "owner": STR, "who": listing(_WHO), "privacy": STR,
    "unknown_may": STR, "tells_voices_apart": flag(), "records": flag(), "listening": maybe(_LISTENING), "problem": STR, "settings_here": flag(),
    "state": STR, "says": STR, "playing": STR, "last_seen": maybe(number()), "muted": maybe(flag()),
    "sound": choice("", "saved", "none", "missing", "unknown"), "last_sound": maybe(number()),
    "version_state": STR, "version_says": STR})


def _describe(draft: Draft, device: dict[str, Any], now: dict[str, Any]) -> dict[str, Any]:
    device_id = str(device["device_id"])
    label = (draft.labels.get("satellites") or {}).get(device_id) or {}
    raw = draft.satellite(device_id)
    try:
        cfg = satellite_config(raw) if raw else None
    except ValueError:
        cfg = None
    nobody = raw.get("people", {}).get("unknown") if isinstance(raw.get("people"), dict) else None
    who = [{"person": str(s.get("person")), "role": "unknown" if a == nobody or s.get("person") == "Unknown" else str(s.get("ceiling", "unknown")), "account": a}
           for a, s in (device.get("attested_accounts") or {}).items()]
    if device.get("user"):
        who = [{"person": device["user"], "role": str(device.get("ceiling", "unknown")), "account": ""}]
    out: dict[str, Any] = {
        "id": device_id, "name": satellite_name(draft.labels, device_id), "place": str(device.get("place") or label.get("place", "")), "who": who,
        "privacy": str(device.get("default_mode") or "normal"), "settings_here": device_id in draft.satellites,
        "problem": Workspace.satellite_problem(draft, device_id) if device_id in draft.satellites else "",
        "kind": "voice" if "host" in raw.get("device", {}) else "computer" if raw else "voice" if device.get("gateway") else "web",
        "room": str(raw.get("room", {}).get("name") or label.get("room", "")), "room_kind": str(raw.get("room", {}).get("kind", "")),
        "owner": "", "unknown_may": "", "tells_voices_apart": False, "records": False, "listening": None,
        "state": now["state"], "says": now["says"], "playing": now["playing"], "last_seen": now["last_seen"], "muted": now["muted"],
        "sound": "", "last_sound": None,
        "version_state": now["version_state"], "version_says": now["version_says"]}
    if cfg is None:
        return out
    voice = hasattr(cfg, "playback")
    out.update({
        "owner": next((w["person"] for w in who if w["account"] == cfg.account), "") if out["room_kind"] == "private" and cfg.people is None else "",
        "unknown_may": cfg.unknown_ceiling.name.lower() if cfg.people is not None else "",
        "tells_voices_apart": cfg.people is not None, "records": cfg.recording.enabled,
        **({"sound": now["sound"], "last_sound": now["last_sound"]} if cfg.recording.enabled else {}),
        "listening": {
            "wake": "acoustic" if voice else cfg.wake, "names": [w.replace("_", " ") for w in cfg.wake_words] if voice else list(cfg.phrases),
            "after_answer_s": cfg.listen_s if voice else cfg.idle_s, "conversation_max_s": cfg.conversation_max_s,
            "turn_silence_s": cfg.turn_detector.turn_silence_s,
            "interrupt": cfg.barge_in if voice else cfg.echo != "mute", "tone": None if voice else cfg.tone,
            "while_playing": cfg.playback.behavior if voice and cfg.playback.sources else "", "hears_playing": list(cfg.playback.sources) if voice else []}})
    return out


def _refuse_room_name(room: str) -> None:
    if problem := room_name_problem(room):
        raise Refused(f"Choose another room name, because {problem}.", code="bad_input", status=400)


@registry.read("satellites.list", "Lists every satellite: its room, who speaks there, how it listens and what is known of it now. When it last heard somebody is told only to those who may read what people said.",
               gives=thing({"satellites": listing(_ONE), "rooms": listing(STR), "places": listing(_PLACE), "gaps": thing({}, more=True)}))
def satellites_list(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    draft = ctx.ws.current().draft
    devices = [d for d in draft.household.get("devices", []) if isinstance(d, dict) and d.get("device_id")]
    now = ctx.live.satellites([str(d["device_id"]) for d in devices])
    if not (ctx.caller.owner or ctx.caller.words):  # when somebody last spoke comes from the record, and tells who is at home
        now = {i: {**s, "last_seen": None, "sound": "", "last_sound": None} for i, s in now.items()}
    rows = [_describe(draft, d, now[str(d["device_id"])]) for d in devices]
    raw_places = draft.household.get("places") if isinstance(draft.household.get("places"), dict) else None
    if raw_places:
        speakers: set[str] = set()
        places_out = []
        for pname, pspec in raw_places.items():
            ps = pspec if isinstance(pspec, dict) else {}
            pm = ps.get("media") if isinstance(ps.get("media"), dict) else None
            speakers.update((pm or {}).get("speakers") or {})
            places_out.append({"name": str(pname), "has_home_control": ps.get("ha") is not None,
                               "has_speakers": pm is not None, "timezone": str(ps.get("timezone") or ""),
                               "until": str(ps.get("until") or "")})
    else:
        speakers = set((draft.household.get("media") or {}).get("speakers") or {})
        places_out = [{"name": "home", "has_home_control": draft.household.get("ha") is not None,
                       "has_speakers": draft.household.get("media") is not None,
                       "timezone": str(draft.household.get("timezone") or ""), "until": ""}]
    return {"satellites": rows, "rooms": sorted({r["room"] for r in rows if r["room"]} | speakers), "places": places_out, "gaps": ctx.live.gaps()}


@registry.edit("satellites.rename", "Changes the name that people see for a satellite.", restart=Restart.NONE,
               takes={"satellite": SATELLITE, "name": NAME}, needs=("satellite", "name"))
def rename(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    old = say_satellite(draft, args["satellite"])
    draft.label(args["satellite"])["name"] = args["name"].strip()
    return f"Call {old} “{args['name'].strip()}”"


@registry.edit("satellites.set_place", "Notes the home or holiday place a satellite is in; only a label until the assistant knows places.",
               restart=Restart.NONE, takes={"satellite": SATELLITE, "place": text("such as Home", longest=40)}, needs=("satellite", "place"))
def set_place(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    name = say_satellite(draft, args["satellite"])
    draft.label(args["satellite"])["place"] = args["place"].strip()
    return f"{name} is at {args['place'].strip() or 'no place'}"


@registry.edit("satellites.set_room", "Puts a satellite in a room, and says whether everybody is a guest there or one person's words count.",
               restart=Restart.SATELLITE, needs=("satellite",),
               takes={"satellite": SATELLITE, "room": ROOM, "kind": choice("shared", "private", what="shared: everybody is a guest, unless it knows voices"),
                      "owner": {**PERSON, "description": "private room: whoever speaks is treated as this person"}})
def set_room(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    device_id, name = args["satellite"], say_satellite(draft, args["satellite"])
    raw = draft.satellite(device_id)
    room = str(args.get("room") or raw.get("room", {}).get("name", "")).strip().lower()
    changes: dict[tuple[str, str], Any] = {}
    if args.get("room"):
        if device_id not in draft.satellites and not draft.device(device_id).get("gateway"):
            draft.label(device_id)["room"] = room
            return f"{name} is in the {room}"
        _refuse_room_name(room)
        changes[("room", "name")] = room
    if "kind" in args:
        changes[("room", "kind")] = args["kind"]
        if "people" not in raw:
            accounts = gateway(draft, device_id)
            if args["kind"] == "private":
                account = next((a for a, s in accounts.items() if s.get("person") == args.get("owner")), None)
                if account is None:
                    raise Refused("Say whose private room this is: somebody who may speak at this satellite.", code="bad_input", status=400)
            else:
                account = next((a for a, s in accounts.items() if s.get("ceiling") == "unknown"), None)
                if account is None:
                    account = f"{device_id}-unknown"
                    accounts[account] = {"person": "Unknown", "ceiling": "unknown"}
            changes[("room", "account")] = account
    if not changes:
        raise Refused("Say which room, or what kind of room.", code="bad_input", status=400)
    draft.set_satellite(device_id, changes)
    if "kind" not in args:
        return f"{name} is in the {room}"
    return f"{name}: " + (f"private room of {args['owner']}" if args["kind"] == "private" and args.get("owner") else f"{args['kind']} room")


@registry.edit("satellites.set_unknown", "Says what a voice that a satellite does not know may do there.", restart=Restart.MAY,
               takes={"satellite": SATELLITE, "may": choice("restricted", "teen", "adult", what="restricted: ask questions and set timers")}, needs=("satellite", "may"))
def set_unknown(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    name = say_satellite(draft, args["satellite"])
    people = draft.satellite(args["satellite"]).get("people")
    if not people:
        raise Refused(f"{name} does not tell voices apart, so there is nobody it knows or does not know.",
                      hint="Saved voices are switched on in the [people] part of its settings file.")
    draft.set_satellite(args["satellite"], {("people", "unknown_ceiling"): args["may"]})
    # The satellite only lowers. What such a voice may do at most is what its account counts as in the core.
    account = gateway(draft, args["satellite"]).get(str(people.get("unknown")))
    if account is None:
        raise Refused(f"The household does not list the account that {name} uses for unknown voices.")
    account["ceiling"] = "unknown" if args["may"] == "restricted" else args["may"]
    account.pop("caps", None)
    return f"Unknown voices at {name} may do {'as little as possible' if args['may'] == 'restricted' else 'as much as ' + a(args['may'])}"


@registry.edit("satellites.set_listening", "Changes how a satellite listens: after an answer, while something plays, and whether it can be interrupted.",
               restart=Restart.SATELLITE, needs=("satellite",), takes={
                   "satellite": SATELLITE, "after_answer_s": number(1, 120, what="seconds it keeps listening after an answer"),
                   "conversation_max_s": number(10, 1800, what="after this long its name is needed again"),
                   "turn_silence_s": number(MIN_TURN_SILENCE_S, MAX_TURN_SILENCE_S, what="seconds it waits when you pause"),
                   "interrupt": flag("talking over an answer stops it"), "tone": flag("a short tone when it wakes"),
                   "while_playing": choice("careful", "button", "off", what="careful: only known voices count; button: only the button wakes it"),
                   "wake": choice("acoustic", "off", what="off: it answers everything it hears")})
def set_listening(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    device_id, name = args["satellite"], say_satellite(draft, args["satellite"])
    voice = "host" in draft.satellite(device_id).get("device", {})
    changes: dict[tuple[str, str], Any] = {}
    if "after_answer_s" in args:
        changes[("listening", "listen_s" if voice else "idle_s")] = args["after_answer_s"]
    if "conversation_max_s" in args:
        changes[("listening", "conversation_max_s")] = args["conversation_max_s"]
    if "turn_silence_s" in args:
        listening_raw = draft.satellite(device_id).get("listening")
        has_key = isinstance(listening_raw, dict) and "turn_silence_s" in listening_raw
        if args["turn_silence_s"] != DEFAULT_TURN_SILENCE_S or has_key:
            changes[("listening", "turn_silence_s")] = args["turn_silence_s"]
    if "interrupt" in args:
        changes[("listening", "barge_in") if voice else ("echo", "mode")] = args["interrupt"] if voice else ("software" if args["interrupt"] else "mute")
    only_voice, only_computer = {"while_playing"} & set(args), {"tone", "wake"} & set(args)
    if only_voice and not voice or only_computer and voice:
        raise Refused(f"{name} has no such setting: {', '.join(sorted(only_voice | only_computer)).replace('_', ' ')}.")
    if "while_playing" in args:
        changes[("while_playing", "behavior")] = args["while_playing"]
    if "tone" in args:
        changes[("listening", "tone")] = args["tone"]
    if "wake" in args:
        changes[("listening", "wake")] = args["wake"]
    draft.set_satellite(device_id, changes)
    return f"Change how {name} listens"


@registry.edit("satellites.set_privacy", "Says whether what is said at a satellite is treated as private from the start.",
               takes={"satellite": SATELLITE, "mode": choice("normal", "private", "off_the_record")}, needs=("satellite", "mode"))
def set_privacy(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    name = say_satellite(draft, args["satellite"])
    draft.device(args["satellite"])["default_mode"] = args["mode"]
    return f"{name}: " + {"normal": "ordinary conversations", "private": "everything is private", "off_the_record": "nothing is kept"}[args["mode"]]


@registry.edit("satellites.remove", "Takes a satellite away: its key stops working and its settings file here is removed.",
               takes={"satellite": SATELLITE}, needs=("satellite",), confirm="It can no longer talk to the assistant. You can undo this, and its key then works again.")
def remove(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    name = say_satellite(draft, args["satellite"])
    people_before = {str(s.get("person")) for d in draft.household["devices"] for s in (d.get("attested_accounts") or {}).values()} | {
        str(d["user"]) for d in draft.household["devices"] if d.get("user")}
    draft.household["devices"] = [d for d in draft.household["devices"] if d.get("device_id") != args["satellite"]]
    left = {str(s.get("person")) for d in draft.household["devices"] for s in (d.get("attested_accounts") or {}).values()} | {
        str(d["user"]) for d in draft.household["devices"] if d.get("user")}
    if gone := sorted((people_before - left) & set(draft.household.get("people") or {})):
        raise Refused(f"{' and '.join(gone)} can only be heard there, and would be gone from the household.", hint="Give them another satellite first, or remove them under People.")
    draft.satellites.pop(args["satellite"], None)
    return f"Remove {name}"


@registry.act("satellites.mute", "Closes or opens the microphone of a satellite.", takes={"satellite": SATELLITE, "muted": flag()}, needs=("satellite", "muted"),
              asks="Open the microphone?", confirm="It hears the room again. Somebody may have closed it on purpose.", asks_if=lambda args: not args["muted"], gives=thing({"muted": flag()}))
def mute(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    name = say_satellite(ctx.ws.current().draft, args["satellite"])
    ctx.live.mute(args["satellite"], muted=args["muted"])
    ctx.ws.note_change("satellites.mute", f"{'Mute' if args['muted'] else 'Unmute'} {name}", by=ctx.caller.name)
    return {"muted": args["muted"]}


# ------------------------------------------------------------------ adding one

_NEW = {"kind": choice("computer", "voice", "web", what="a computer's own microphone, a small voice device, or a page to type on"),
        "name": NAME, "room": ROOM, "room_kind": choice("shared", "private"), "owner": PERSON, "people": listing(thing({"name": PERSON, "role": ROLE}), most=20),
        "device_address": text("voice device: its name on the network", longest=120, pattern=r"[A-Za-z0-9.-]+", example="voice-kitchen.local")}


def _speech(draft: Draft) -> dict[str, Any]:
    """The speech servers of a satellite that is there already, as the best guess for a new one."""
    for source in draft.satellites.values():
        try:
            cfg = satellite_config(tomllib.loads(source))
        except ValueError:
            continue
        return {"stt": (cfg.stt.host, cfg.stt.port), "tts": (cfg.tts.host, cfg.tts.port)}
    return {"stt": ("127.0.0.1", 10300), "tts": ("127.0.0.1", 10210)}


def _add(ctx: Context, draft: Draft, args: dict[str, Any], digest: str) -> str:
    device_id = slug(args["name"])
    ids = {d.get("device_id") for d in draft.household.setdefault("devices", [])}
    if device_id in ids:
        raise Refused(f"There is a satellite called {device_id} already. Choose another name.", code="bad_input", status=400)
    draft.label(device_id)["name"] = args["name"].strip()
    room = str(args.get("room") or "").strip().lower()
    known = {str(s.get("person")): str(s.get("ceiling")) for d in draft.household["devices"] for s in (d.get("attested_accounts") or {}).values()}
    known |= {str(d["user"]): str(d.get("ceiling")) for d in draft.household["devices"] if d.get("user")}
    owner = str(args.get("owner") or "").strip()
    if args["kind"] == "web":
        if owner and owner not in known:
            raise Refused(f"There is nobody called {owner} yet.", hint="Add them under People first.")
        draft.household["devices"].append({"device_id": device_id, "token_sha256": digest, "user": owner or None, "ceiling": known[owner] if owner else "guest"})
        if room:
            draft.label(device_id)["room"] = room
        return f"Add {args['name'].strip()}"
    if not room:
        raise Refused("Say which room it is in.", code="bad_input", status=400)
    _refuse_room_name(room)
    private = args.get("room_kind") == "private"
    people = {p["name"].strip(): p["role"] for p in args.get("people", ())}
    if private:
        if not owner:
            raise Refused("Say whose private room this is.", code="bad_input", status=400)
        people.setdefault(owner, known.get(owner, "adult"))
    accounts = {f"{device_id}-{slug(n)}": {"person": n, "ceiling": r} for n, r in people.items()}
    accounts[f"{device_id}-unknown"] = {"person": "Unknown", "ceiling": "unknown"}
    draft.household["devices"].append({"device_id": device_id, "token_sha256": digest, "user": None, "ceiling": "unknown", "default_mode": "normal",
                                       "gateway": True, "attested_accounts": accounts})
    if args["kind"] == "voice" and not args.get("device_address"):
        raise Refused("Say what the voice device is called on your network, such as voice-kitchen.local.", code="bad_input", status=400)
    draft.satellites[device_id] = pairing.settings_file(
        kind=args["kind"], device_id=device_id, room=room, private=private, host=args.get("device_address", ""), core_url=ctx.core_url,
        account=f"{device_id}-{slug(owner)}" if private else f"{device_id}-unknown", speech=_speech(draft))
    return f"Add {args['name'].strip()}"


@registry.act("satellites.add", "Prepares a new satellite and gives a one-time code for it, which works for 15 minutes.", takes=_NEW, needs=("kind", "name"),
              gives=thing({"id": STR, "code": STR, "address": STR, "picture": listing(listing(number(whole=True))), "expires_at": number(), "reachable": flag()}),
              right=Right.OWNER, page_only="It gives a one-time code, which should only be seen by whoever holds the new device.",
              asks="Make a code for a new satellite?", confirm="As soon as the code is used, the new device may talk to the assistant with the rights you chose.")
def add(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    ctx.ws.preview("satellites.add", args, lambda d: _add(ctx, d, args, pairing.new_key()[1]))  # would the household take it?
    pending, code = ctx.pairings.start(args)
    address = f"{ctx.page_address}/pair#{code}"
    return {"id": pending.id, "code": code, "address": address, "picture": qr(address), "expires_at": pending.until,
            "reachable": not any(h in ctx.page_address for h in ("127.0.0.1", "localhost", "[::1]"))}


@registry.read("satellites.waiting", "Lists the new satellites whose one-time code has not been used yet.",
               gives=thing({"waiting": listing(thing({"id": STR, "name": STR, "expires_at": number()}))}))
def waiting(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    return {"waiting": [{"id": p.id, "name": p.args["name"], "expires_at": p.until} for p in ctx.pairings.waiting()]}


@registry.act("satellites.cancel_code", "Makes a one-time code useless.", takes={"id": text(longest=16)}, needs=("id",), gives=thing({"cancelled": flag()}))
def cancel(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    return {"cancelled": ctx.pairings.cancel(args["id"])}


@registry.act("satellites.redeem", "Gives a new device its key and settings, once, in exchange for its one-time code.", takes={"code": text(longest=20)}, needs=("code",),
              gives=thing({"id": STR, "name": STR, "kind": STR, "key": STR, "key_name": STR, "core_address": STR, "settings": STR}), right=Right.CODE,
              restart=Restart.CORE, page_only="A new device calls it with its one-time code. The key it gives must not pass through a model.")
def redeem(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    pending = ctx.pairings.take(args["code"])
    key, digest = pairing.new_key()
    with ctx.ws.exclusive():
        preview, draft, now = ctx.ws.preview("satellites.add", pending.args, lambda d: _add(ctx, d, pending.args, digest))
        ctx.ws.apply(preview, draft, now, by="a new device, with your code")
    device_id = slug(pending.args["name"])
    return {"id": device_id, "name": pending.args["name"], "kind": pending.args["kind"], "key": key, "key_name": pairing.TOKEN_ENV,
            "core_address": ctx.core_url, "settings": draft.satellites.get(device_id, "")}

