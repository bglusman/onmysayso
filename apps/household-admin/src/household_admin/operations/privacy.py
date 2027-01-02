"""Privacy: which model hears or reads what, what is kept, and how to get rid of it."""

from __future__ import annotations

import tomllib
from typing import Any

from onmysayso_voice.speakerid.access import Cap

from household_admin.access import UNKNOWN, dispatcher, hears, speakers, turn, with_memory
from household_admin.core import at_home
from household_admin.engine import Context
from household_admin.operations import registry
from household_admin.operations.common import STR
from household_admin.shapes import flag, listing, maybe, number, thing
from household_admin.store import Draft, satellite_config
from household_admin.words import host_of, satellite_name

_WAY = thing({"what": STR, "to": STR, "outside": flag(), "why": STR})
_WHO = thing({"who": STR, "says": STR, "model": STR, "outside": flag(), "kept": STR})
_KEPT = thing({"id": STR, "title": STR, "says": STR, "bytes": maybe(number()), "can_delete": flag(), "why_not": STR})


def _at(url: str) -> str:
    return f"{host_of(url)}, {'at home' if at_home(url) else 'online'}"


@registry.read("privacy.show", "Shows what goes where: which model gets the sound or the words of whom, what is kept, and for how long.",
               gives=thing({"ways": listing(_WAY), "who": listing(_WHO), "kept": listing(_KEPT), "recording": listing(thing({"satellite": STR, "name": STR, "on": flag()})),
                            "record": thing({"on": flag(), "days": number(), "everyone": flag()}), "all_at_home": flag(), "sound_at_home": flag("the sound of voices stays on your network")}))
def show(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    cfg, draft = ctx.ws.config(), ctx.ws.current().draft
    ways: list[dict[str, Any]] = []

    def way(what: str, to: str, *, outside: bool, why: str = "") -> None:
        ways.append({"what": what, "to": to, "outside": outside, "why": why})

    def to(what: str, url: str, why: str) -> None:
        """A row about an address: at home or outside follows from it, and from nothing else."""
        way(what, _at(url), outside=not at_home(url), why=why)

    recording, hearing, speaking, hosted = [], dict[str, None](), dict[str, None](), dict[str, None]()
    for device_id, source in draft.satellites.items():
        try:
            sat = satellite_config(tomllib.loads(source))
        except ValueError:
            continue
        hearing[f"tcp://{sat.stt.host}"] = None
        if sat.tts is not None:
            speaking[f"tcp://{sat.tts.host}"] = None
        if sat.hosted_voice is not None:
            hosted[sat.hosted_voice.provider] = None
        recording.append({"satellite": device_id, "name": satellite_name(draft.labels, device_id), "on": sat.recording.enabled})
    for url in hearing:
        to("The sound of your voice", url, "It is turned into text there.")
    for url in speaking:
        to("What it says aloud, as text", url, "It is turned into a voice there.")
    for provider in hosted:
        way("What it says aloud, as text", f"{provider}, online", outside=True,
            why="A rented voice says it. What was to be kept at home is said by the voice at home, where there is one.")
    to("What everybody says, as text", cfg.llm.url, f"The chat model {cfg.llm.model} writes the answers.")
    if cfg.hosted is not None and cfg.hosted.prefer:
        to("What known adults say, as text", cfg.hosted.url, f"The second chat model {cfg.hosted.model} answers them in ordinary conversations.")
    if cfg.decisions.router in ("gemini-decision-2", "auto"):
        way("What known adults say, as text", "opencode.ai, online" + (", if a key is set" if cfg.decisions.router == "auto" else ""), outside=True,
            why="A small model picks the right skill" + (", and also gets the names of your devices." if cfg.decisions.target_picker == "model" else "."))
    if cfg.decisions.local is not None:
        to("What everybody says, as text", cfg.decisions.local.url, "A small model picks the right skill.")
    for pname, pcfg in cfg.places.items():
        if pcfg.ha is not None:
            to(f"What is switched, and names of devices{' (' + pname + ')' if pname != 'home' else ''}", pcfg.ha.url, "Home Assistant switches the devices of the house.")
    way("Words to search for", "a search engine, online", outside=True, why="Only when somebody who may search the web asks for it.")
    if cfg.media is not None and cfg.media.config.music_backend != "none":
        way("Names of songs and artists", {"music_assistant": "the services set up in Music Assistant", "spotify": "Spotify, online", "plex": "your Plex server"}[cfg.media.config.music_backend],
            outside=cfg.media.config.music_backend != "plex", why="To find the music.")
    if cfg.recipes is not None:
        way("Names of dishes", "themealdb.com, online", outside=True, why="To find the recipe.")
    if cfg.weather.source in ("auto", "open_meteo") and cfg.weather.place is not None:
        way("Coordinates rounded to one decimal (about 10 km), days and units", "api.open-meteo.com, online", outside=True,
            why="Weather forecast without Home Assistant (or when it does not answer). Never sends who asked or the words, and is not called on private turns; ordinary turns of children, guests and unknown voices may still get the weather. Weather data by Open-Meteo.com (CC BY 4.0).")
    for server in cfg.mcp.servers if cfg.mcp else ():
        way(f"Questions for {server.name.replace('_', ' ')}", host_of(server.url) if server.url else "a program on the core's computer", outside=server.outside or bool(server.url and not at_home(server.url)), why="An add-on you allowed.")

    rules, mode_of = dispatcher(cfg), {d.device_id: d.default_mode for d in cfg.devices}
    seen: dict[tuple[str, str, bool, str], list[str]] = {}  # what comes of it -> where
    order: dict[str, None] = {}
    everybody = speakers(cfg, draft.satellites)
    asked = [(s, mode_of[s.device]) for s in everybody] + [(s, "private") for s in everybody[:1] if mode_of[s.device] == "normal"]
    for s, mode in asked:
        decision = with_memory(cfg, s, turn(cfg, rules, s, mode=mode))
        model = cfg.hosted if hears(cfg, decision) == "second" and cfg.hosted is not None else cfg.llm
        keeps = Cap.MEMORY_WRITE in decision.access.caps and not decision.guest and s.who != UNKNOWN
        kept = "Not kept" if not keeps or mode == "off_the_record" else "Kept, for them alone" if mode == "private" or decision.keeps_to_self else "Kept, for the household"
        name = f"{s.who}, when it is private" if mode == "private" and mode_of[s.device] == "normal" else s.who
        order.setdefault(name)
        seen.setdefault((name, f"{model.model} at {host_of(model.url)}", not at_home(model.url), kept), []).append(satellite_name(draft.labels, s.device))
    who = []
    for name in order:
        mine = [(k, places) for k, places in seen.items() if k[0] == name]
        # One line for a person, and one more for each place where it is otherwise.
        who += [{"who": name if len(mine) == 1 else f"{name}, at {', '.join(dict.fromkeys(places))}", "says": "", "model": k[1], "outside": k[2], "kept": k[3]} for k, places in mine]
    return {"ways": ways, "who": who, "kept": ctx.live.stored(), "recording": recording,
            "record": {"on": cfg.debug.save_requests, "days": cfg.debug.keep_days, "everyone": cfg.debug.save_everyone},
            "all_at_home": not any(w["outside"] for w in ways), "sound_at_home": all(at_home(u) for u in hearing)}


@registry.edit("privacy.set_record", "Switches the record of requests on or off, and says how long it is kept and whether guests are in it.", needs=(),
               takes={"on": flag(), "days": number(1, 365, whole=True), "everyone": flag("also guests and voices it does not know")})
def set_record(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    debug = draft.household.setdefault("debug", {})
    for ours, theirs in (("on", "save_requests"), ("days", "keep_days"), ("everyone", "save_everyone")):
        if ours in args:
            debug[theirs] = args[ours]
    if "on" in args:
        return f"Switch the record of requests {'on' if args['on'] else 'off'}"
    return "Change what the record of requests keeps"


@registry.act("privacy.delete_record", "Deletes everything in the record of requests, marked moments and their local scenes.", takes={}, needs=(), gives=thing({"days_deleted": number(whole=True)}), destructive=True,
              asks="Delete the whole record?", confirm="Everything that was written down about what people said and were told, along with marked moments and their local scenes, is deleted. Memory and timers stay.")
def delete_record(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    n = ctx.live.delete_activity()
    ctx.ws.note_change("privacy.delete_record", "Delete the record of requests", by=ctx.caller.name)
    return {"days_deleted": n}
