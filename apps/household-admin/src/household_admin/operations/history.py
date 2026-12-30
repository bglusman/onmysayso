"""History: every change, who made it, and the way back."""

from __future__ import annotations

from typing import Any

from household_admin.engine import Context
from household_admin.operations import registry
from household_admin.registry import CHANGE_MADE, Restart
from household_admin.shapes import listing, number, text, thing
from household_admin.store import Draft


@registry.read("history.list", "Lists the changes that were made, newest first, with who made them.", takes={"limit": number(1, 500, whole=True)}, gives=thing({"changes": listing(CHANGE_MADE)}))
def history_list(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    return {"changes": ctx.ws.history(int(args.get("limit", 100)))}


@registry.edit("history.undo", "Undoes one change, also when others were made after it.", takes={"id": text("the number of the change", longest=9, pattern=r"\d+")}, needs=("id",), restart=Restart.MAY)
def undo(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    return ctx.ws.undo(args["id"])(draft)
