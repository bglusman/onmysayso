"""Overview: is everything well, what goes on, and what needs somebody."""

from __future__ import annotations

from typing import Any

from household_admin.engine import Context
from household_admin.live import APPLY_COMMAND
from household_admin.operations import registry
from household_admin.operations.common import STR
from household_admin.operations.satellites import satellites_list
from household_admin.operations.settings import checks, waiting
from household_admin.shapes import choice, flag, listing, maybe, number, thing

_TODO = thing({"what": STR, "next": STR, "go": STR, "weight": choice("bad", "warn", "info")})
_SAT = thing({"id": STR, "name": STR, "room": STR, "state": STR, "says": STR, "playing": STR, "last_seen": maybe(number()), "muted": maybe(flag())})


@registry.read("overview.show", "Shows whether all is well, what each satellite is doing, and what needs attention, with a next step.",
               gives=thing({"state": choice("ok", "warn", "bad"), "headline": STR, "services": listing(thing({"id": STR, "title": STR, "state": STR, "says": STR, "next": STR})), "satellites": listing(_SAT),
                            "todo": listing(_TODO), "demo": flag(), "requests_shown": flag()}))
def show(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    now = ctx.ws.current()
    found = checks(ctx, {})["checks"]
    satellites = satellites_list(ctx, {})["satellites"]
    todo: list[dict[str, Any]] = []
    where = {"settings": "/settings", "chat": "/models", "second": "/models", "decision": "/models", "hearing": "/models", "speaking": "/models", "voice": "/models", "home": "/models", "core": "/settings", "keys": "/models"}
    for c in found:
        if c["state"] in ("bad", "warn"):
            todo.append({"what": f"{c['title']}: {c['says']}", "next": c["next"], "go": "/rooms" if c["id"].startswith("satellite-") else where.get(c["id"], "/settings"), "weight": c["state"]})
    apply_state = ctx.live.apply_status()
    need = waiting(ctx, apply_state=apply_state)
    if apply_state["state"] == "draft":
        what = (
            "Settings changed outside this page."
            if apply_state["command"] != APPLY_COMMAND
            else "Your changes are saved here and not in use yet."
        )
        todo.append({"what": what, "next": f"Run on the machine: {apply_state['command']}", "go": "/settings", "weight": "warn"})
    elif apply_state["state"] == "applied":
        todo.append({"what": "Your changes are applied, waiting for the assistant to restart.", "next": need["how"] or "Restart the assistant to put them in use.", "go": "/settings", "weight": "warn"})
    elif need["core"] or need["satellites"]:
        names = (["the assistant"] if need["core"] else []) + [s["name"] for s in need["satellites"]]
        todo.append({"what": f"Your changes wait for a restart of {', '.join(names)}.", "next": need["how"] or "Restart now, when nobody is talking to it.", "go": "/settings", "weight": "warn"})
    for s in satellites:
        if s["records"]:
            todo.append({"what": f"{s['name']} records the sound of the room.", "next": "Switch it off when you no longer need it.", "go": f"/rooms/{s['id']}", "weight": "info"})
        if s["state"] == "away":
            todo.append({"what": f"{s['name']} is not connected.", "next": "Is it plugged in, and is the Wi-Fi all right there?", "go": f"/rooms/{s['id']}", "weight": "warn"})
    if now.cfg is not None and now.cfg.debug.save_requests:
        todo.append({"what": "What people say is written down.", "next": f"It is deleted after {now.cfg.debug.keep_days} days. Everybody who can be heard should know.", "go": "/privacy", "weight": "info"})
    state = next((w for w in ("bad", "warn") if any(t["weight"] == w for t in todo)), "ok")
    n = sum(t["weight"] in ("bad", "warn") for t in todo)
    headline = "All is well at home." if not n else ("One thing needs you." if n == 1 else f"{('Two', 'Three', 'Four', 'Five')[n - 2] if n < 6 else n} things need you.")
    return {"state": state, "headline": headline, "services": [{k: c[k] for k in ("id", "title", "state", "says", "next")} for c in found if c["id"] in {s["id"] for s in ctx.live.services()}],
            "satellites": [{k: s[k] for k in ("id", "name", "room", "state", "says", "playing", "last_seen", "muted")} for s in satellites], "todo": todo, "demo": ctx.live.demo,
            "requests_shown": bool(now.cfg and now.cfg.debug.save_requests)}
