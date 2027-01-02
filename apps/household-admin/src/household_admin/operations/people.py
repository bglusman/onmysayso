"""People: who lives here, what each may do, and how it talks to them."""

from __future__ import annotations

import tomllib
from typing import Any

from onmysayso_voice.speakerid.access import HIGH_HARM, PROFILES, Cap
from onmysayso_voice.stt_hints import clean_words

from household_admin.access import GUEST, UNKNOWN, Speaker, allowed, dispatcher, has_own_rule, possible, speakers, tools_for, turn, with_memory
from household_admin.core import caps_for, newcomer_kind
from household_admin.engine import Context
from household_admin.operations import registry
from household_admin.operations.common import NAME, PERSON, ROLE, SATELLITE, STR, accounts_of, gateway, is_on, say_satellite, section, slug
from household_admin.registry import Restart
from household_admin.shapes import choice, flag, listing, text, thing
from household_admin.store import Draft, Refused
from household_admin.words import CAPS, SENSITIVE, satellite_name

_RIGHT = thing({"right": STR, "words": STR, "note": STR, "allowed": flag(), "answer": choice("yes", "no", "depends", what="what the core answers; depends: your script decides by the moment"), "setting": flag("what is set here; a script may say otherwise"), "sensitive": flag(), "possible": flag(), "where": listing(STR)})
_PERSON = thing({
    "name": STR, "role": STR, "roles": listing(STR), "where": listing(thing({"satellite": STR, "name": STR, "role": STR})), "rights": listing(_RIGHT),
    "style": STR, "ask_first": flag(), "remember": flag(), "words": listing(STR), "own_devices": listing(STR), "voice": STR, "voices": listing(thing({"satellite": STR, "voice": STR})), "to_meet": flag(), "close_to": listing(STR),
    "voice_introduced": flag(), "most": STR, "limited_from": text("the saved kind, when the household setting counts them as less; else empty")})
_ANSWER = thing({"who": STR, "role": STR, "answer": STR, "why": STR})
_PENDING_CLEAR = thing({"satellite": STR, "account": STR, "reason": STR, "says": STR})

# One sentence for each kind of thing people ask for: what it needs, and what happens when the answer is no.
ASKS: tuple[tuple[str, str, str, str], ...] = (  # sentence, skill it belongs to ("" = plain talk), right, the answer when it may
    ("Turn off the kitchen lights.", "home", "DEVICE_CONTROL", "Lights off."),
    ("Unlock the front door.", "home", "LOCKS", "Unlocking the front door."),
    ("Play some jazz.", "music", "DEVICE_CONTROL", "The music starts."),
    ("Set a timer for the eggs.", "timers", "TIMERS", "Six minutes."),
    ("What did I ask you to remember?", "memory", "MEMORY_READ", "It tells what this person asked it to keep."),
    ("When does the pool open?", "web", "WEB_EGRESS", "It looks that up."),
    ("Why does the moon change shape?", "", "LOCAL_ANSWER", "It explains."),
)
_TOOL = {"home": "home_assistant", "music": "media", "timers": "set_timer", "memory": "memory_search", "web": "web_search"}


def _voices(ctx: Context) -> dict[str, list[dict[str, str]]]:
    """Person -> the voices saved for them, by satellite."""
    draft, found = ctx.ws.current().draft, dict[str, list[dict[str, str]]]()
    intro = ctx.live.introduced_voices()
    for device_id, names in ctx.live.voices().items():
        people = tomllib.loads(draft.satellites.get(device_id, "")).get("people", {})
        accounts = {**people.get("accounts", {}), **people.get("newcomers", {})}
        who = next((d.get("attested_accounts") or {} for d in draft.household.get("devices", []) if d.get("device_id") == device_id), {})
        introduced_here = intro.get(device_id, {})
        for voice in names:
            if voice in introduced_here:
                continue
            person = str((who.get(accounts.get(voice, "")) or {}).get("person", ""))
            found.setdefault(person, []).append({"satellite": device_id, "voice": voice})
    return found


def _close_to(ctx: Context) -> dict[str, list[str]]:
    """Person -> sorted names of people whose voice sounds close to theirs on any satellite."""
    draft, found = ctx.ws.current().draft, dict[str, set[str]]()
    intro = ctx.live.introduced_voices()
    for device_id, pairs in ctx.live.close_voices().items():
        people = tomllib.loads(draft.satellites.get(device_id, "")).get("people", {})
        accounts = {**people.get("accounts", {}), **people.get("newcomers", {})}
        who = next((d.get("attested_accounts") or {} for d in draft.household.get("devices", []) if d.get("device_id") == device_id), {})
        introduced_here = intro.get(device_id, {})
        for voice, others in pairs.items():
            if voice in introduced_here:
                continue
            person = str((who.get(accounts.get(voice, "")) or {}).get("person", ""))
            if not person:
                continue
            for other in others:
                other_person = other.title() if other in introduced_here else (str((who.get(accounts.get(other, "")) or {}).get("person", "")) or other)
                found.setdefault(person, set()).add(other_person)
    return {p: sorted(o) for p, o in found.items()}


@registry.read("people.list", "Lists the people of the household: what each counts as, may do and prefers, and whose voice is saved.",
               gives=thing({"people": listing(_PERSON), "unknown": listing(thing({"satellite": STR, "name": STR, "may": STR, "rights": listing(STR), "depends": listing(STR)})), "pending_clear": listing(_PENDING_CLEAR), "voices_known": flag(), "own_rule": flag("a script of the household decides who may do what")}))
def people_list(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    cfg, draft = ctx.ws.config(), ctx.ws.current().draft
    by_name: dict[str, list[Speaker]] = {}
    rules, everybody = dispatcher(cfg), speakers(cfg, draft.satellites)
    for s in everybody:
        if s.who not in (UNKNOWN, GUEST):
            by_name.setdefault(s.who, []).append(s)
    voices = _voices(ctx)
    close_to = _close_to(ctx)
    to_meet: set[str] = set()
    for device_id, source in draft.satellites.items():
        people = tomllib.loads(source).get("people", {})
        listed = next((d.get("attested_accounts") or {} for d in draft.household["devices"] if d.get("device_id") == device_id), {})
        to_meet |= {str(listed[a].get("person")) for a in people.get("newcomers", {}).values() if a in listed}
    known = ctx.live.voices()
    rooms = {d.device_id for d in cfg.devices if d.gateway}
    rows = []
    for name, places in by_name.items():
        roles = list(dict.fromkeys(p.ceiling for p in places))
        role = max(roles, key=lambda r: ("unknown", "child", "guest", "teen", "household", "adult").index(r))
        own = [p for p in places if p.device not in rooms]
        shared = [p for p in places if p.device in rooms] or own  # rights are given in rooms; a device of one's own follows the role
        said = {p.device: allowed(cfg, rules, p) for p in shared}  # the core's own answers, never the settings

        def answer(right: str, said: dict[str, dict[str, str]] = said) -> str:
            found = {a[right] for a in said.values()}
            return "yes" if "yes" in found else "depends" if "depends" in found else "no"
        prefs = cfg.people.get(name)
        mine = voices.get(name, [])
        rows.append({
            "name": name, "role": role, "roles": roles, "where": [{"satellite": p.device, "name": satellite_name(draft.labels, p.device), "role": p.ceiling} for p in places],
            "rights": [{"right": c, "words": w, "note": note, "allowed": answer(c) == "yes", "answer": answer(c), "setting": any(Cap[c] in p.caps for p in shared), "sensitive": c in SENSITIVE,
                        "possible": possible(role, Cap[c]) and any(d.gateway and any(a.person == name for a in d.attested_accounts.values()) for d in cfg.devices),
                        "where": [satellite_name(draft.labels, p.device) for p in shared if said[p.device][c] != "no"]}
                       for c, (w, note) in CAPS.items()],
            "own_devices": [satellite_name(draft.labels, p.device) for p in own], "style": prefs.style if prefs else "", "ask_first": bool(prefs and prefs.ask_first),
            "remember": bool(prefs and prefs.memory) if role == "child" else answer("MEMORY_WRITE") != "no",
            "words": list(prefs.words) if prefs and (ctx.caller.owner or ctx.caller.words) else [],
            "voice": "saved" if mine else "not_saved" if known else "not_known", "voices": mine, "to_meet": name in to_meet and not mine, "close_to": close_to.get(name, []),
            "voice_introduced": False, "most": "adult", "limited_from": ""})
    intro_by_sat = ctx.live.introduced_voices()
    intro_people: dict[str, dict[str, Any]] = {}
    for device_id, entries in intro_by_sat.items():
        for voice, meta in entries.items():
            display = voice.title()
            if display in by_name:
                continue
            row = intro_people.setdefault(display, {"role": meta["role"], "roles": [], "where": [], "voices": []})
            if meta["role"] not in row["roles"]:
                row["roles"].append(meta["role"])
            row["where"].append({"satellite": device_id, "name": satellite_name(draft.labels, device_id), "role": meta["role"]})
            row["voices"].append({"satellite": device_id, "voice": voice})
    for display, info in sorted(intro_people.items()):
        role = max(info["roles"], key=lambda r: ("unknown", "child", "guest", "teen", "household", "adult").index(r))
        grant = cfg.gateway.attested_adult_caps
        most = cfg.gateway.voice_newcomer_default_kind
        counts_as = newcomer_kind(role, most)  # as the core does
        setting_caps = caps_for(grant, counts_as) & ~HIGH_HARM
        # Evaluate effective rights through the core's policy path (including household scripts).
        # The satellite attests the voice-introduced person's saved role; high-harm rights are never granted.
        said: dict[str, dict[str, str]] = {}
        for v_entry in info["voices"]:
            dev_id = v_entry["satellite"]
            w_row = next((w for w in info["where"] if w["satellite"] == dev_id), None)
            stored_role = w_row["role"] if w_row is not None else role
            dev = next((d for d in cfg.devices if d.device_id == dev_id), None)
            if dev is not None and dev.gateway and not cfg.gateway.allow_voice_newcomers:
                said[dev_id] = allowed(cfg, rules, None)
            elif dev is not None and dev.gateway:
                kind = newcomer_kind(stored_role, cfg.gateway.voice_newcomer_default_kind)
                eff_caps = caps_for(grant, kind) & ~HIGH_HARM
                sp = Speaker(display, dev_id, kind, eff_caps, display.lower(), limit=None, known=True)
                said[dev_id] = allowed(cfg, rules, sp)
            else:
                said[dev_id] = allowed(cfg, rules, None)

        def intro_answer(right: str, said: dict[str, dict[str, str]] = said) -> str:
            found = {a[right] for a in said.values()}
            return "yes" if "yes" in found else "depends" if "depends" in found else "no"

        rows.append({
            "name": display, "role": counts_as, "roles": list(dict.fromkeys(newcomer_kind(r, most) for r in info["roles"])),
            "where": [{**w, "role": newcomer_kind(w["role"], most)} for w in info["where"]],
            "most": most, "limited_from": role if role != counts_as else "",
            "rights": [{
                "right": c, "words": w, "note": note, "allowed": intro_answer(c) == "yes",
                "answer": intro_answer(c), "setting": Cap[c] in setting_caps,
                "sensitive": c in SENSITIVE, "possible": possible(counts_as, Cap[c]) and c not in SENSITIVE,
                "where": [w_row["name"] for w_row in info["where"] if said.get(w_row["satellite"], {}).get(c, "no") != "no"],
            } for c, (w, note) in CAPS.items()],
            "own_devices": [], "words": [], "style": "", "ask_first": False,
            "remember": intro_answer("MEMORY_WRITE") != "no", "voice": "saved", "voices": info["voices"],
            "to_meet": False, "close_to": close_to.get(display, []), "voice_introduced": True,
        })
    unknown = []
    for s in everybody:
        if s.who == UNKNOWN:
            says = allowed(cfg, rules, s)
            unknown.append({"satellite": s.device, "name": satellite_name(draft.labels, s.device), "may": s.limit or "adult" if s.ceiling != "unknown" else "restricted",
                            "rights": [CAPS[c][0] for c in CAPS if says[c] == "yes"], "depends": [CAPS[c][0] for c in CAPS if says[c] == "depends"]})
    pending_clear = [
        {**item, "satellite": satellite_name(draft.labels, item["satellite"])}
        for item in ctx.live.pending_clear()
    ]
    return {"people": rows, "unknown": unknown, "pending_clear": pending_clear, "voices_known": bool(known), "own_rule": has_own_rule(cfg)}


@registry.read("people.compare", "Shows what the same sentence gets from everybody: the answer depends on who asks.",
               takes={"satellite": SATELLITE}, gives=thing({"satellite": STR, "asks": listing(thing({"say": STR, "answers": listing(_ANSWER)}))}))
def compare(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    cfg = ctx.ws.config()
    rules, everybody = dispatcher(cfg), speakers(cfg, ctx.ws.current().draft.satellites)
    if args.get("satellite"):
        say_satellite(ctx.ws.current().draft, args["satellite"])
        everybody = [s for s in everybody if s.device == args["satellite"]]
    rooms = {d.device_id for d in cfg.devices if d.gateway}
    best: dict[str, Speaker] = {}  # everybody at the microphone of a room; at a device of their own only when there is no other
    for s in everybody:
        if s.who != UNKNOWN and (s.who not in best or (s.device in rooms, len(s.caps)) > (best[s.who].device in rooms, len(best[s.who].caps))):
            best[s.who] = s
    order = ("adult", "teen", "child", "household", "guest")
    rows: list[tuple[str, str, Any]] = [(s.who, s.ceiling, with_memory(cfg, s, turn(cfg, rules, s))) for s in sorted(best.values(), key=lambda s: order.index(s.ceiling) if s.ceiling in order else 9)]
    rows.append((UNKNOWN, "unknown", turn(cfg, rules, None)))
    offered = {who: tools_for(d) for who, _, d in rows}
    return {"satellite": args.get("satellite", ""), "asks": [
        {"say": say, "answers": [{"who": who, "role": role, **_answer(ctx, d, offered[who], skill, right, yes)} for who, role, d in rows]} for say, skill, right, yes in ASKS]}


def _answer(ctx: Context, decision: Any, offered: set[str], skill: str, right: str, yes: str) -> dict[str, str]:
    if skill and not is_on(ctx, skill):
        return {"answer": "off", "why": "Nobody can: this skill is switched off."}
    if not decision.allows(Cap[right]):
        return {"answer": "no", "why": f"May not {CAPS[right][0]}."}
    if skill and _TOOL[skill] not in offered:
        return {"answer": "no", "why": "Not for this person: the core holds it back."}
    return {"answer": "yes", "why": yes}


# ------------------------------------------------------------------ changing

@registry.edit("people.add", "Adds somebody to the household, at the satellites you choose.", restart=Restart.MAY, needs=("name", "role", "satellites"),
               takes={"name": NAME, "role": ROLE, "satellites": listing(SATELLITE, most=50), "style": text("how to talk to them", longest=1000)})
def add(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    name = args["name"].strip()
    if not args["satellites"]:
        raise Refused("Choose at least one satellite: that is where the assistant can meet them.", code="bad_input", status=400)
    if name in (UNKNOWN, GUEST, "Unknown") or any(s.get("person") == name for d in draft.household["devices"] for s in (d.get("attested_accounts") or {}).values()):
        raise Refused(f"There is somebody called {name} already.", code="bad_input", status=400)
    first = slug(name).split("-")[0]
    for device_id in dict.fromkeys(args["satellites"]):
        account = f"{device_id}-{slug(name)}"
        gateway(draft, device_id)[account] = {"person": name, "ceiling": args["role"]}
        people = draft.satellite(device_id).get("people")
        if people and first.isalpha() and first not in people.get("accounts", {}):  # may be introduced aloud there
            changes: dict[tuple[str, str], Any] = {("people", "newcomers"): {**people.get("newcomers", {}), first: account}}
            if args["role"] == "child":
                changes[("people", "children")] = [*people.get("children", []), first]
            draft.set_satellite(device_id, changes)
    if args.get("style"):
        section(draft.household, "people")[name] = {"style": args["style"]}
    return f"Add {name}"


@registry.edit("people.change", "Changes what somebody counts as, how it talks to them, their private speech words, and whether it remembers what a child says.", needs=("name",),
               restart=Restart.MAY, takes={"name": PERSON, "role": ROLE, "style": text("in your own words; it is sent to the chat model", longest=1000),
                                           "ask_first": flag("ask what they think before telling them"), "remember": flag("a child: remember what they say, for them alone"),
                                           "words": listing(text("private words for speech recognition on their own device or room; never read aloud or sent online unless you choose that service for hearing", longest=120), most=1000)})
def change(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    name = args["name"]
    accounts = accounts_of(draft, name)
    if "role" in args:
        for device_id, account, spec in accounts:
            spec["ceiling"] = args["role"]
            people = draft.satellite(device_id).get("people")
            if people:
                voice = next((v for v, a in {**people.get("accounts", {}), **people.get("newcomers", {})}.items() if a == account), None)
                children = [c for c in people.get("children", []) if c != voice] + ([voice] if voice and args["role"] == "child" else [])
                if children != people.get("children", []):
                    draft.set_satellite(device_id, {("people", "children"): children or None})
        for d in draft.household["devices"]:
            if d.get("user") == name:
                d["ceiling"] = args["role"]
    prefs = {k: args[a] for a, k in (("style", "style"), ("ask_first", "ask_first"), ("remember", "memory")) if a in args}
    if "words" in args:
        prefs["words"] = list(clean_words(args["words"]))
    if prefs:
        mine = section(draft.household, "people", name)
        for k, v in prefs.items():
            if v:
                mine[k] = v
            elif k in mine:
                mine.pop(k, None)
        if not any(mine.values()):
            draft.household["people"].pop(name)
    if set(args) == {"name", "words"}:
        return f"Change the private speech words of {name}"
    return f"{name} counts as {args['role']}" if set(args) == {"name", "role"} else f"Change how it treats {name}"


@registry.edit("people.set_right", "Allows somebody one thing or takes it away, at one satellite or at all of them.", needs=("name", "right", "allowed"),
               takes={"name": PERSON, "right": choice(*CAPS, what="what it is about"), "allowed": flag(), "satellite": SATELLITE})
def set_right(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    name, right = args["name"], Cap[args["right"]]
    accounts = [a for a in accounts_of(draft, name) if not args.get("satellite") or a[0] == args["satellite"]]
    if not accounts:
        raise Refused(f"The rights of {name} come from a device of their own, and follow from what they count as.", hint="Change what they count as instead.")
    default = (draft.household.get("gateway") or {}).get("attested_adult_caps", "all_but_high_harm")
    can = False
    for _, _, spec in accounts:
        role = str(spec.get("ceiling", "unknown"))
        if args["allowed"] and not possible(role, right):
            continue
        can = True
        now = caps_for(spec["caps"] if spec.get("caps") is not None else default, role)
        new = now | right if args["allowed"] else now & ~right
        if new == now:
            continue
        if new == caps_for(default, role):
            spec.pop("caps", None)
        elif new == PROFILES[role] & ~HIGH_HARM:
            spec["caps"] = "all_but_high_harm"
        else:
            spec["caps"] = [c.name for c in Cap if c in new]
    if not can:
        raise Refused(f"{name} counts as {accounts[0][2].get('ceiling')}, and that never may {CAPS[args['right']][0]}.", hint="Change what they count as first, if that is right.")
    return f"{name} may {'' if args['allowed'] else 'no longer '}{CAPS[args['right']][0]}"


@registry.edit("people.remove", "Removes somebody from the household. What it remembers of them stays until it is told to forget it.", takes={"name": PERSON}, needs=("name",),
               restart=Restart.MAY, confirm="They are treated as somebody it does not know. A saved voice stays in the voice file until you delete it.")
def remove(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    name = args["name"]
    gone = {(d, a) for d, a, _ in accounts_of(draft, name)}
    for device in draft.household["devices"]:
        if device.get("user") == name:
            raise Refused(f"{satellite_name(draft.labels, device['device_id'])} belongs to {name}.", hint="Remove that device first, under Rooms.")
        for account in [a for d, a in gone if d == device["device_id"]]:
            device["attested_accounts"].pop(account)
        if device.get("gateway") and not device["attested_accounts"]:
            raise Refused(f"Nobody would be left at {satellite_name(draft.labels, device['device_id'])}.", hint="Add somebody else there first, or remove the satellite.")
    for device_id in {d for d, _ in gone}:
        people = draft.satellite(device_id).get("people")
        if people:
            changes: dict[tuple[str, str], Any] = {}
            lost: set[str] = set()
            for table in ("accounts", "newcomers"):
                kept = {v: a for v, a in people.get(table, {}).items() if (device_id, a) not in gone}
                lost |= set(people.get(table, {})) - set(kept)
                if table in people and kept != people[table]:
                    changes[("people", table)] = kept
            if set(people.get("children", [])) & lost:
                changes[("people", "children")] = [c for c in people["children"] if c not in lost]
            alike = people.get("sounds_alike", [])
            if any(set(group) & lost for group in alike):
                left = [[v for v in group if v not in lost] for group in alike]
                changes[("people", "sounds_alike")] = [group for group in left if len(set(group)) > 1] or None  # one alone is no pair
            draft.set_satellite(device_id, changes)
    (draft.household.get("people") or {}).pop(name, None)
    return f"Remove {name}"


@registry.act("people.forget_voice", "Deletes the saved voice of somebody at one satellite.", takes={"satellite": SATELLITE, "voice": text(longest=60)}, needs=("satellite", "voice"),
              gives=thing({"forgotten": STR}), destructive=True, restart=Restart.SATELLITE,
              asks="Delete this voice?",
              confirm="Deletes the saved voice at this satellite right away. Memories, marked moments, alarms, reminders, and open-connection histories on the core stay until the core clears them. For a voice-introduced person, only the account name is kept in the still-to-clear list beside the voice file so the assistant can retry clearing it on the core (forgotten memories are hidden from use, not erased from the memory file).")
def forget_voice(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    name = say_satellite(ctx.ws.current().draft, args["satellite"])
    ctx.live.forget_voice(args["satellite"], args["voice"])
    ctx.ws.note_change("people.forget_voice", f"Delete a saved voice at {name}", by=ctx.caller.name, restart={"core": False, "satellites": [args["satellite"]]})
    return {"forgotten": args["voice"]}


@registry.act("people.set_voice_kind", "Changes the saved role of a voice-introduced person at one satellite.",
              takes={"satellite": SATELLITE, "voice": text(longest=60), "role": ROLE}, needs=("satellite", "voice", "role"),
              gives=thing({"voice": STR, "role": STR}), restart=Restart.SATELLITE,
              asks="Give this person these rights?", confirm="They may then do by voice what that role allows.", asks_if=lambda args: args["role"] != "child")
def set_voice_kind(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    name = say_satellite(ctx.ws.current().draft, args["satellite"])
    most = ctx.ws.config().gateway.voice_newcomer_default_kind
    if newcomer_kind(args["role"], most) != args["role"]:
        raise Refused(f"The household setting lets a person introduced by voice count as {most} at most.", code="bad_input", status=400,
                      hint="Change “Most a voice-introduced person counts as”, or add them under Add somebody.")
    ctx.live.set_voice_kind(args["satellite"], args["voice"], args["role"])
    ctx.ws.note_change("people.set_voice_kind", f"Change the role of a voice-introduced person at {name}", by=ctx.caller.name, restart={"core": False, "satellites": [args["satellite"]]})
    return {"voice": args["voice"], "role": args["role"]}


__all__ = ["ASKS"]
