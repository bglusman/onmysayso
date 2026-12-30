"""Activity: what was asked lately and what came of it, without anything private."""

from __future__ import annotations

from typing import Any

from household_admin.engine import Context
from household_admin.operations import registry
from household_admin.operations.common import PERSON, SATELLITE, STR
from household_admin.registry import Right
from household_admin.shapes import flag, listing, maybe, number, text, thing
from household_admin.store import not_found
from household_admin.words import satellite_name

REQUEST = text("the id of a request", longest=20, pattern=r"[A-Za-z0-9-]+")
_ONE = thing({"id": STR, "at": number(), "private": flag(), "satellite": STR, "place": STR, "person": STR, "heard": STR, "reply": STR, "did": STR, "skill": STR, "why": STR, "outcome": STR,
              "ms": maybe(number()), "note": maybe(thing({"at": number(), "text": STR}))})


@registry.read("activity.list", "Lists the latest requests: what was heard, who asked, what it did, why, and how long it took. Private ones are left out.", right=Right.WORDS,
               takes={"search": text("words to look for", longest=100), "person": PERSON, "satellite": SATELLITE, "wrong": flag("only those marked as wrong"), "limit": number(1, 200, whole=True)},
               gives=thing({"requests": listing(_ONE), "more": flag(), "private_ones": number(whole=True), "says": STR}))
def activity_list(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    rows, says = ctx.live.activity()
    labels, notes = ctx.ws.current().draft.labels, ctx.ws.notes()
    words = args.get("search", "").lower().split()
    narrowed = bool(words or args.get("person") or args.get("satellite") or args.get("wrong"))

    def fits(r: dict[str, Any]) -> bool:
        if r["private"]:
            return not narrowed  # what is private is neither shown nor found
        heard = f"{r['heard']} {r['reply']} {r['person']} {r['did']} {satellite_name(labels, r['satellite'])}".lower()
        return all(w in heard for w in words) and args.get("person", r["person"]) == r["person"] and args.get("satellite", r["satellite"]) == r["satellite"] and (
            not args.get("wrong") or r["id"] in notes)

    found, limit = [r for r in rows if fits(r)], int(args.get("limit", 50))
    return {"requests": [{**r, "place": satellite_name(labels, r["satellite"]) if r["satellite"] else "", "note": notes.get(r["id"])} for r in found[:limit]], "more": len(found) > limit,
            "private_ones": sum(r["private"] for r in rows), "says": says}


@registry.act("activity.mark_wrong", "Marks a request as gone wrong, with a note about what should have happened.", takes={"request": REQUEST, "note": text(longest=500)}, needs=("request",),
              gives=thing({"marked": STR}))
def mark(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    if not any(r["id"] == args["request"] and not r["private"] for r in ctx.live.activity()[0]):
        raise not_found("such request")
    ctx.ws.set_note(args["request"], args.get("note", "").strip())
    return {"marked": args["request"]}


@registry.act("activity.unmark", "Takes the mark and the note off a request.", takes={"request": REQUEST}, needs=("request",), gives=thing({"unmarked": STR}))
def unmark(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    ctx.ws.set_note(args["request"], None)
    return {"unmarked": args["request"]}
