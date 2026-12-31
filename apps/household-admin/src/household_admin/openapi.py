"""The API in one machine-readable file, made from the registry. A client in another language can be written from it.

    python -m household_admin openapi > docs/interfaces/admin-api.openapi.json
"""

from __future__ import annotations

from typing import Any

from household_admin.registry import CHANGE_MADE, QUESTION, Kind, Operation, Registry, Right
from household_admin.shapes import Shape, flag, text, thing

ERROR = thing({"error": thing({"code": {"type": "string"}, "message": {"type": "string"}, "hint": {"type": "string"}})})
SESSION = thing({
    "set_up": flag(),
    "signed_in": flag(),
    "demo": flag(),
    "csrf": {"type": "string"},
    "tls": flag(),
    "tls_self_signed": flag(),
    "code_command": {"type": "string"},
})
CONFIRM = text("the number of the question that this answers with yes", longest=40)
LOOK = flag("only say what would change, and give a number to do it with")

# Doors that are not operations, because they come before one or carry them. Nothing else is served: tests/test_one_registry.py.
DOORS: dict[tuple[str, str], tuple[str, Shape, Shape, str]] = {
    ("GET", "/api/v1/session"): ("Says whether a password is set and whether you are signed in. Open to everybody.", thing({}), SESSION, "page"),
    ("POST", "/api/v1/session/set-up"): ("Sets the first password, with the one-time code from the terminal.", thing({"code": text(longest=20), "password": text(longest=200)}), SESSION, "page"),
    ("POST", "/api/v1/session/sign-in"): ("Signs in on the page and sets its cookie.", thing({"password": text(longest=200)}), SESSION, "page"),
    ("POST", "/api/v1/session/sign-out"): ("Ends the session of the page.", thing({}), SESSION, "page"),
    ("GET", "/api/v1/events"): ("Tells what changes, as server-sent events: change, beat and bye.", thing({}), thing({}, more=True), "events"),
    ("GET", "/api/v1/openapi.json"): ("This file.", thing({}), thing({}, more=True), "about"),
    ("POST", "/api/v1/mcp"): ("The same operations as tools, over the Model Context Protocol (streamable HTTP, answers as JSON). Needs a token.", thing({}, more=True), thing({}, more=True), "mcp"),
}


def answer_shape(op: Operation) -> Shape:
    """What an operation answers: its result, or a question first."""
    if op.kind is Kind.READ:
        return thing({"status": {"type": "string", "enum": ["done"]}, "result": op.gives})
    return thing({"status": {"type": "string", "enum": ["done", "ask"]}, "result": op.gives, "question": QUESTION}, needs=("status",))


def input_shape(op: Operation) -> Shape:
    """What an operation takes, with the two fields that every changing one has."""
    if op.kind is Kind.READ:
        return op.takes
    more = {"confirm": CONFIRM, **({"look": LOOK} if op.kind is Kind.EDIT or op.confirm else {})}
    return {**op.takes, "properties": {**op.takes["properties"], **more}}


def _json(shape: Shape) -> dict[str, Any]:
    return {"content": {"application/json": {"schema": shape}}}


_REFUSALS = {"400": "The input does not fit.", "401": "Not signed in, or an unknown token.", "403": "This access may not do that.", "404": "There is no such thing.",
             "409": "Something changed meanwhile, or the question is over.", "422": "It cannot be done, and says why.", "429": "Too many wrong tries."}


def _refusals() -> dict[str, Any]:
    return {code: {"$ref": f"#/components/responses/Refused{code}"} for code in _REFUSALS}


def _shared(value: Any) -> Any:
    """Shapes that come back many times, as references, so that a generated client has one type for each."""
    if value == CHANGE_MADE:
        return {"$ref": "#/components/schemas/Change"}
    if value == QUESTION:
        return {"$ref": "#/components/schemas/Question"}
    if isinstance(value, dict):
        return {k: _shared(v) for k, v in value.items()}
    return [_shared(v) for v in value] if isinstance(value, list) else value


def openapi(registry: Registry) -> dict[str, Any]:
    paths: dict[str, Any] = {}
    for op in registry.all():
        entry: dict[str, Any] = {
            "operationId": op.name, "summary": op.what, "tags": [op.group], "responses": {"200": {"description": "Done, or a question first.", **_json(answer_shape(op))}, **_refusals()},
            "security": [] if op.right is Right.CODE else [{"cookie": [], "csrf": []}] if op.right is Right.OWNER else [{"token": []}, {"cookie": [], "csrf": []}],
            "x-right": op.right.value, "x-kind": op.kind.value, "x-undo": op.undo, "x-restart": op.restart.value, "x-asks-first": bool(op.confirm) or op.kind is Kind.EDIT,
            "x-destructive": op.destructive, "x-mcp": op.tool if not op.page_only else None, **({"x-only-on-the-page": op.page_only} if op.page_only else {})}
        if op.method == "GET":
            entry["parameters"] = [{"name": n, "in": "query", "required": n in op.takes["required"], "schema": s} for n, s in op.takes["properties"].items()]
        else:
            entry["requestBody"] = {"required": True, **_json(input_shape(op))}
        paths.setdefault(op.path, {})[op.method.lower()] = entry
    for (method, path), (what, takes, gives, tag) in DOORS.items():
        kind = "text/event-stream" if path.endswith("/events") else "application/json"
        entry = {"operationId": "door." + path.removeprefix("/api/v1/").replace("/", ".").replace("-", "_"), "summary": what, "tags": [tag],
                 "responses": {"200": {"description": "Done.", "content": {kind: {"schema": gives}}}, **_refusals()},
                 "security": [{"token": []}] if tag == "mcp" else [{"token": []}, {"cookie": []}] if tag in ("events", "about") else []}
        if method == "POST":
            entry["requestBody"] = {"required": True, **_json(takes)}
        paths.setdefault(path, {})[method.lower()] = entry
    return {
        "openapi": "3.1.0",
        "info": {"title": "On My Say-So, admin API", "version": "1", "description": "Made from the registry of operations (apps/household-admin). An operation that lets somebody do more, or lets more leave "
                 "the house, first answers with a question; the same call with its number as `confirm` does it. See docs/interfaces/admin-api.md."},
        "servers": [{"url": "http://127.0.0.1:8790"}],
        "paths": _shared(dict(sorted(paths.items()))),
        "components": {"schemas": {"Error": ERROR, "Change": CHANGE_MADE, "Question": QUESTION},
                       "responses": {f"Refused{code}": {"description": why, **_json({"$ref": "#/components/schemas/Error"})} for code, why in _REFUSALS.items()}, "securitySchemes": {
            "cookie": {"type": "apiKey", "in": "cookie", "name": "sayso_admin", "description": "the session of the page"},
            "csrf": {"type": "apiKey", "in": "header", "name": "X-CSRF-Token", "description": "from GET /api/v1/session; needed for every POST with the cookie"},
            "token": {"type": "http", "scheme": "bearer", "description": "made on the page, under Settings; reading only unless more was allowed"}}}}
