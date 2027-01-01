"""Home devices: what Home Assistant offers to the assistant, and what needs a right of its own."""

from __future__ import annotations

from typing import Any

from household_admin.engine import Context
from household_admin.operations import registry
from household_admin.operations.common import STR, is_on
from household_admin.registry import Right
from household_admin.shapes import flag, listing, text, thing

_DEVICE = thing({"name": STR, "entity": STR, "kind": STR, "room": STR, "offered": flag(), "shown": flag(), "sensitive": flag(), "note": STR})
_ALL = thing({"known": flag(), "says": STR, "devices": listing(_DEVICE), "skill_on": flag(), "practice": flag(), "can_hide": STR})


def _with_state(ctx: Context, found: dict[str, Any]) -> dict[str, Any]:
    ha = ctx.ws.config().ha
    return {**found, "skill_on": is_on(ctx, "home"), "practice": bool(ha is not None and ha.dry_run), "can_hide": ctx.live.gaps().get("hide_device", "")}


@registry.read("devices.list", "Lists the devices of the house: which the assistant may use, which are hidden, and which need a right of their own.", gives=_ALL)
def devices_list(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    return _with_state(ctx, ctx.live.devices())


@registry.read("devices.look", "Asks Home Assistant again which devices there are, with its key. It only reads names and kinds.", gives=_ALL, right=Right.OWNER,
               page_only="It uses a key, and an app must not be able to make this program use one.")
def look(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    return _with_state(ctx, ctx.live.look_for_devices())


@registry.act("devices.show", "Offers a device to the assistant, or hides it.", takes={"entity": text("the id Home Assistant uses", longest=120, pattern=r"[a-z_]+\.[a-z0-9_]+"), "shown": flag()},
              needs=("entity", "shown"), asks="Offer this device?", confirm="Everybody who may use devices can then switch it.", asks_if=lambda args: args["shown"], gives=thing({"entity": STR, "shown": flag()}))
def show(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    ctx.live.show_device(args["entity"], shown=args["shown"])
    ctx.ws.note_change("devices.show", f"{'Offer' if args['shown'] else 'Hide'} {args['entity']}", by=ctx.caller.name)
    return dict(args)
