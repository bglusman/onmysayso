"""Access to this admin side itself. All of it is for the owner on the page only."""

from __future__ import annotations

from typing import Any

from household_admin.engine import Context
from household_admin.operations import registry
from household_admin.operations.common import NAME, STR
from household_admin.registry import Right
from household_admin.shapes import flag, listing, number, text, thing
from household_admin.store import Refused

_WHY = "Who gets in is decided by the owner on the page, never by an app or a model."
_ACCESS = thing({"id": STR, "name": STR, "made": number(), "words": flag(), "groups": listing(STR)})


def _may(name: str, groups: list[str], words: bool) -> str:
    return f"The app {name} may {'change ' + ', '.join(sorted(set(groups))) if groups else 'read'}{', and read what people said' if words else ''}."


@registry.read("admin.apps", "Lists the apps that have access, and what each may do.", right=Right.OWNER, page_only=_WHY, gives=thing({"apps": listing(_ACCESS), "groups": listing(STR)}))
def apps(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    return {"apps": ctx.auth.tokens(), "groups": list(ctx.registry.groups())}


@registry.act("admin.let_in", "Gives an app access and shows its token once. Without more it may only read, and not what people said.", right=Right.OWNER, page_only=_WHY, needs=("name",), takes={
    "name": NAME, "words": flag("it may also read what people said"), "groups": listing(text(longest=30), "what it may change", most=30)}, gives=thing({"token": STR, "app": _ACCESS}),
              asks="Let this app in?", tells=lambda ctx, args: [_may(args["name"].strip(), args.get("groups", []), args.get("words", False))], confirm="Whoever has the token can do what you allow here. It is shown once.")
def let_in(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    if unknown := set(args.get("groups", ())) - set(ctx.registry.groups()):
        raise Refused(f"There is no group {', '.join(sorted(unknown))}.", code="bad_input", status=400)
    token, entry = ctx.auth.make_token(args["name"].strip(), words=args.get("words", False), groups=args.get("groups", []))
    ctx.ws.note_change("admin.let_in", f"Give {entry['name']} access", by=ctx.caller.name, widens=(_may(entry["name"], entry["groups"], entry["words"]),))
    return {"token": token, "app": entry}


@registry.act("admin.shut_out", "Takes the access of an app away at once.", right=Right.OWNER, page_only=_WHY, takes={"id": text(longest=16)}, needs=("id",), gives=thing({"name": STR}))
def shut_out(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    name = ctx.auth.revoke_token(args["id"])
    ctx.forget(f"token:{args['id']}")
    ctx.ws.note_change("admin.shut_out", f"Take the access of {name} away", by=ctx.caller.name)
    return {"name": name}


@registry.act("admin.change_password", "Changes the password of this page and signs out every other browser.", right=Right.OWNER, page_only=_WHY, needs=("old", "new"),
              takes={"old": text(longest=200), "new": text(longest=200)}, gives=thing({"changed": flag()}))
def change_password(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    ctx.auth.change_password(args["old"], args["new"], ctx.caller)
    ctx.ws.note_change("admin.change_password", "Change the password of this page", by=ctx.caller.name)
    return {"changed": True}
