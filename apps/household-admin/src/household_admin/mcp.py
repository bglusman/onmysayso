"""The same operations as tools for a program that speaks the Model Context Protocol. A thin coat over ``Engine.call``.

It speaks what the project's own client speaks (``onmysayso_tools.mcp``): 2026-07-28 without a handshake, and the ``initialize``
handshake of the versions before. That is small enough to need no further library: list the tools, call one. Over stdio one JSON
message is one line; over HTTP the server hands ``handle`` the body of a POST that carried a token.

Do not add this server to the ``mcp`` section of the household itself. The assistant would then hold the keys to its own rules,
and a sentence said in the room could reach them.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from typing import IO, Any

from onmysayso_tools.mcp import LEGACY, MODERN

from household_admin.engine import Caller, Engine
from household_admin.openapi import answer_shape, input_shape
from household_admin.registry import Kind, Operation
from household_admin.store import Refused

SERVER = {"name": "onmysayso-admin", "title": "On My Say-So, admin", "version": "1"}
_META = "io.modelcontextprotocol/protocolVersion"
HOW = ("Settings of a household's voice assistant. Something that lets a person do more, or lets more leave the house, is not done at once: the tool answers with what would change and a number. "
       "Show that to the person you work for, and call the tool again with the number as `confirm` only if they say yes. Changes count from the next restart of the assistant on.")


def tool(op: Operation) -> dict[str, Any]:
    more = " It asks first when it lets more happen: show the answer to the person, and call again with its number as confirm." if op.kind is Kind.EDIT else " It asks first." if op.confirm else ""
    return {"name": op.tool, "title": op.name, "description": op.what + (more if op.changes else ""), "inputSchema": input_shape(op), "outputSchema": answer_shape(op),
            "annotations": {"readOnlyHint": not op.changes, "destructiveHint": op.destructive, "idempotentHint": op.kind is not Kind.ACT, "openWorldHint": False}}


def _ask_text(q: dict[str, Any]) -> str:
    lines = [f"Nothing was changed yet. This would be done: {q['title']}", *([q["says"]] if q["says"] else [])]
    lines += [f"- {c['what']}: {c['before']} -> {c['after']}" for c in q["changes"]]
    lines += [f"This lets more happen: {w}" for w in q["widens"]] + q["warnings"]
    return "\n".join([*lines, f"Ask the person. If they say yes, call the same tool with the same input and confirm = {q['number']} within {q['expires_in_s'] // 60} minutes."])


class McpServer:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def tools(self, caller: Caller) -> list[Operation]:
        """What this caller may use. What is left out is refused as well, with the same words as over HTTP."""
        return [o for o in self.engine.registry.all() if not o.page_only and caller.may(o)]

    def handle(self, message: Any, caller: Caller) -> dict[str, Any] | None:
        """The answer to one message, None for one that wants none."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
            return _error(None, -32600, "Invalid request")
        number, method = message.get("id"), message["method"]
        if number is None:
            return None
        params = message.get("params") or {}
        if not isinstance(params, dict):
            return _error(number, -32602, "params must be an object")
        asked = (params.get("_meta") or {}).get(_META) if isinstance(params.get("_meta"), dict) else None
        if asked is not None and asked != MODERN:
            return _error(number, -32022, "Unsupported protocol version")
        about = {"capabilities": {"tools": {}}, "serverInfo": SERVER, "instructions": HOW}
        kind = {"resultType": "complete"} if asked else {}
        match method:
            case "server/discover":
                return _result(number, {**kind, "supportedVersions": [MODERN], **about})
            case "initialize":
                wanted = params.get("protocolVersion")
                return _result(number, {"protocolVersion": wanted if wanted in LEGACY else LEGACY[0], **about})
            case "ping":
                return _result(number, kind)
            case "tools/list":
                return _result(number, {**kind, "tools": [tool(o) for o in self.tools(caller)]})
            case "tools/call":
                return self._call(number, params, caller, kind)
            case _:
                return _error(number, -32601, "Method not found")

    def _call(self, number: Any, params: dict[str, Any], caller: Caller, kind: dict[str, Any]) -> dict[str, Any]:
        args = params.get("arguments") or {}
        op = next((o for o in self.engine.registry.all() if o.tool == params.get("name")), None)
        if op is None or not isinstance(args, dict):
            return _error(number, -32602, "Unknown tool" if op is None else "arguments must be an object")
        if op.page_only:
            return _refusal(number, Refused("This is only done on the page.", code="only_on_the_page", hint=op.page_only, status=403), kind)
        try:
            answer = call_with(self.engine, op, args, caller)
        except Refused as exc:
            return _refusal(number, exc, kind)
        said = _ask_text(answer["question"]) if answer["status"] == "ask" else json.dumps(answer["result"], ensure_ascii=False)
        return _result(number, {**kind, "content": [{"type": "text", "text": said}], "structuredContent": answer, "isError": False})


def call_with(engine: Engine, op: Operation, args: dict[str, Any], caller: Caller) -> dict[str, Any]:
    """One call as it arrives over HTTP or MCP: ``confirm`` and ``look`` travel beside the input of a changing operation."""
    given = dict(args)
    confirm, look = (given.pop("confirm", ""), given.pop("look", False)) if op.changes else ("", False)
    if not isinstance(confirm, str) or not isinstance(look, bool):
        raise Refused("Confirm must be a text and look must be true or false.", code="bad_input", status=400)
    return engine.call(op.name, given, caller, confirm=confirm, look=look).as_dict()


def _result(number: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": number, "result": result}


def _error(number: Any, code: int, text: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": number, "error": {"code": code, "message": text}}


def error_body(exc: Refused) -> dict[str, Any]:
    return {"error": {"code": exc.code, "message": str(exc), "hint": exc.hint}}


def _refusal(number: Any, exc: Refused, kind: dict[str, Any]) -> dict[str, Any]:
    return _result(number, {**kind, "content": [{"type": "text", "text": f"{exc} {exc.hint}".strip()}], "structuredContent": error_body(exc), "isError": True})


def serve_stdio(server: McpServer, who: Callable[[], Caller], inp: IO[str] | None = None, out: IO[str] | None = None) -> None:
    """Until the input ends. ``who`` is asked for every message: an access that was taken away meanwhile is gone at once."""
    source, sink = inp or sys.stdin, out or sys.stdout
    for line in source:
        if not line.strip():
            continue
        answer = _answer(server, line, who)
        if answer is not None:
            sink.write(json.dumps(answer, ensure_ascii=False) + "\n")
            sink.flush()


def _answer(server: McpServer, line: str, who: Callable[[], Caller]) -> dict[str, Any] | None:
    try:
        message = json.loads(line)
    except (ValueError, RecursionError):
        return _error(None, -32700, "Parse error")
    try:
        return server.handle(message, who())
    except Refused as exc:  # the access itself is over
        number, method = (message.get("id"), message.get("method")) if isinstance(message, dict) else (None, "")
        return None if number is None else _refusal(number, exc, {}) if method == "tools/call" else _error(number, -32001, f"{exc} {exc.hint}".strip())
