"""Skills: what it can do, for whom, what leaves the house, and which one wins when two fit."""

from __future__ import annotations

from typing import Any

from onmysayso_tools.about import About, Proof, abouts
from onmysayso_tools.builtin_routes import load_builtin_routes, unconfigured_routes

from household_admin.access import UNKNOWN, dispatcher, speakers, tools_for, turn, with_memory
from household_admin.engine import Context
from household_admin.operations import registry
from household_admin.operations.common import ROOM, STR, section
from household_admin.shapes import choice, flag, listing, number, table, text, thing
from household_admin.store import Draft, Refused, not_found
from household_admin.words import host_of

_SKILL = thing({"name": STR, "title": STR, "what": STR, "examples": listing(STR), "leaves_house": STR, "proof": STR, "note": STR, "on": flag(), "can_switch": flag(),
                "why_not": STR, "needs": STR, "who": listing(thing({"name": STR, "may": flag()})), "origin": STR})
_FITS = thing({"made_up": flag(), "skills": listing(thing({"name": STR, "title": STR})), "example": STR})
SKILL = text("a skill, as skills.list names it", longest=40, pattern=r"[a-z][a-z0-9_]*", example="recipes")


def _about(name: str) -> About:
    found = next((a for a in abouts() if a.name == name), None)
    if found is None:
        raise not_found("skill of that name")
    return found


def _word_skills(ctx: Context) -> list[str]:
    """The skills a word of one's own can be tied to: those the core loads here, by the names it knows them by."""
    cfg = ctx.ws.config()
    not_set_up = unconfigured_routes(cfg.decisions.routes, cfg.skills)
    routes = [r for r in cfg.decisions.routes if (r != "books" or cfg.books is not None) and r not in not_set_up]
    return list(dict.fromkeys(s.name for s in (*load_builtin_routes(routes), *ctx.live.more_skills())))


def _on(a: About, household: dict[str, Any], routes: tuple[str, ...], router: str) -> bool:
    if a.proof is Proof.PLANNED:
        return False
    if a.name == "announce" and (household.get("announce") or {}).get("mode") == "ha_only":  # the core leaves it out then
        return False
    if a.route:
        return a.route in routes and router != "off" and not unconfigured_routes((a.route,), household.get("skills"))
    return a.switch is None or a.switch.is_on(household)


def _why_not(a: About, router: str) -> str:
    if a.switch or a.proof is Proof.PLANNED:
        return ""
    if a.route and router == "off":
        return "Routing is off (decisions.router in the settings file), so this is not offered."
    return "It is switched in the settings file, under decisions.routes." if a.route else "It is part of the assistant and cannot be switched off yet."


def _overlaps(ctx: Context) -> list[dict[str, Any]]:
    from onmysayso_tools.skill_spec import SkillRegistry

    from household_admin.core import build_clash_groups

    cfg = ctx.ws.config()
    registry_now = SkillRegistry((*load_builtin_routes(cfg.decisions.routes, target_picker=cfg.decisions.target_picker), *ctx.live.more_skills()))
    order = {n: i for i, n in enumerate(cfg.decisions.skill_order)}
    out = []
    for group in build_clash_groups(registry_now.all()):
        members = sorted(group.skills, key=lambda s: order.get(s.name, 999))
        out.append({"made_up": ctx.live.demo, "skills": [{"name": s.name, "title": s.name.replace("_", " ").capitalize()} for s in members], "example": members[0].examples[0] if members[0].examples else ""})
    return out


@registry.read("skills.list", "Lists what the assistant can do, with example sentences, who may use it, what leaves the house and how well it is tried.",
               gives=thing({"skills": listing(_SKILL), "overlaps": listing(_FITS), "words": listing(thing({"word": STR, "skill": STR})), "word_skills": listing(STR),
                            "music": thing({"service": STR, "usual_room": STR, "loudest": number(), "speakers": table(STR)})}))
def skills_list(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    cfg, household = ctx.ws.config(), ctx.ws.current().draft.household
    rules = dispatcher(cfg)
    who: dict[str, set[str]] = {}
    for s in speakers(cfg, ctx.ws.current().draft.satellites):
        if s.who != UNKNOWN:
            who[s.who] = who.get(s.who, set()) | tools_for(with_memory(cfg, s, turn(cfg, rules, s)))
    who[UNKNOWN] = tools_for(turn(cfg, rules, None))
    rows = []
    for a in abouts(planned=True):
        may = [{"name": n, "may": bool(set(a.tools) & tools)} for n, tools in who.items()] if a.tools else []
        rows.append({"name": a.name, "title": a.title, "what": a.what, "examples": list(a.examples), "leaves_house": a.leaves_house, "proof": a.proof.value,
                     "note": a.note, "on": _on(a, household, cfg.decisions.routes, cfg.decisions.router), "can_switch": a.switch is not None,
                     "why_not": _why_not(a, cfg.decisions.router),
                     "needs": a.switch.needs if a.switch else "", "who": may, "origin": "built in"})
    for server in cfg.mcp.servers if cfg.mcp else ():
        rows.append({"name": server.name, "title": server.name.replace("_", " ").capitalize(), "what": f"An add-on with {len(server.tools)} tool{'s' if len(server.tools) != 1 else ''}.",
                     "examples": [], "leaves_house": f"What is asked goes to {host_of(server.url) if server.url else 'a program that may go online'}." if server.outside else "", "proof": "tested",
                     "note": "Set up in the settings file, under mcp.", "on": bool(server.tools), "can_switch": False, "why_not": "Add-ons are changed in the settings file for now.",
                     "needs": "", "who": [], "origin": "add-on"})
    media = cfg.media.config if cfg.media else None
    return {"skills": rows, "overlaps": _overlaps(ctx), "words": [{"word": w, "skill": s} for w, s in cfg.decisions.skill_words.items()], "word_skills": _word_skills(ctx),
            "music": {"service": media.music_backend if media else "none", "usual_room": media.default_room if media else "", "loudest": media.max_volume if media else 70,
                      "speakers": dict(media.speakers) if media else {}}}


@registry.edit("skills.switch", "Switches a skill on or off for everybody.", takes={"skill": SKILL, "on": flag()}, needs=("skill", "on"))
def switch(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    about = _about(args["skill"])
    if about.switch is None:
        raise Refused(f"{about.title}: {_why_not(about, ctx.ws.config().decisions.router)}", code="not_built", hint="Take the right away from a person under People instead.")
    if args["on"] and about.switch.needs and about.switch.needs not in draft.household:
        raise Refused(f"{about.title} has to be set up first: which service, and which speaker is in which room.", code="not_set_up")
    *path, key = about.switch.path.split(".")
    if about.switch.section:
        if args["on"]:
            section(draft.household, *path).setdefault(key, {})
        else:
            draft.household.pop(key, None)
    else:
        section(draft.household, *path)[key] = about.switch.on if args["on"] else about.switch.off
    return f"Switch {about.title.lower()} {'on' if args['on'] else 'off'}"


@registry.edit("skills.set_order", "Says which skill wins when several fit the same request.", takes={"order": listing(SKILL, most=50)}, needs=("order",))
def set_order(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    order = list(dict.fromkeys(args["order"]))
    section(draft.household, "decisions")["skill_order"] = order
    return f"When several fit: first {order[0].replace('_', ' ')}" if order else "Forget the order of skills"


@registry.edit("skills.set_word", "Teaches it a word of your own for a skill, or forgets one.", needs=("word",),
               takes={"word": text("what you say", longest=60, pattern=r"[^\x00-\x1f\"<>]*\S[^\x00-\x1f\"<>]*", example="bedtime book"), "skill": {**SKILL, "description": "leave it out to forget the word"}})
def set_word(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    words, word = section(draft.household, "decisions", "skill_words"), args["word"].strip().lower()
    if "skill" not in args:
        if words.pop(word, None) is None:
            raise not_found("such word")
        return f"Forget your word “{word}”"
    names = _word_skills(ctx)
    if args["skill"] not in names:
        raise Refused(f"Words can be tied to {', '.join(sorted(names)).replace('_', ' ')}.", code="bad_input", status=400)
    words[word] = args["skill"]
    return f"“{word}” means {args['skill'].replace('_', ' ')}"


@registry.edit("skills.set_music", "Sets up music: the service, the speaker of each room, the usual room and how loud it may get.", needs=("service",),
               takes={"service": choice("music_assistant", "plex", "none"), "speakers": table(text("a media player of Home Assistant", longest=100, pattern=r"media_player\.[a-z0-9_]+")),
                      "usual_room": ROOM, "loudest": number(1, 100, whole=True)})
def set_music(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    media = section(draft.household, "media")
    if "speakers" in args:
        media["speakers"] = {k.strip().lower(): v for k, v in args["speakers"].items() if k.strip()}
    if not media.get("speakers"):
        raise Refused("Say at least one room and its speaker.", code="bad_input", status=400)
    usual = str(args.get("usual_room") or media.get("default_room") or "").strip().lower()
    media["default_room"] = usual if usual in media["speakers"] else next(iter(media["speakers"]))
    if "loudest" in args:
        media["max_volume"] = args["loudest"]
    section(media, "music")["backend"] = args["service"]
    return "Switch music off" if args["service"] == "none" else "Set up music"
