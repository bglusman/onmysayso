"""The page, the HTTP API, the OpenAPI file and the MCP tools are one thing. Each check here is a function over plain data, and is
shown to fail on a route, a tool or a button that somebody adds by hand."""

from __future__ import annotations

import ast
import http.client
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from admin_rig import Home, Page
from examples import EXAMPLES, example
from household_admin import mcp, server
from household_admin.engine import Caller
from household_admin.mcp import McpServer
from household_admin.openapi import DOORS, openapi
from household_admin.operations import registry
from household_admin.registry import Kind, Operation, Registry, Restart, Right
from household_admin.shapes import problems, thing

ALL = [op.name for op in registry.all()]
ROOT = Path(__file__).resolve().parents[3]
FILE = ROOT / "docs" / "interfaces" / "admin-api.openapi.json"
EVERYTHING = Caller("token:all", "an app with every right", words=True, groups=frozenset(registry.groups()))


# ------------------------------------------------------------------ the checks

def stray_routes(routes: set[tuple[str, str]], ops: Registry) -> set[tuple[str, str]]:
    """What is served and is neither an operation nor one of the named doors, and the reverse."""
    return routes ^ ({(o.method, o.path) for o in ops.all()} | set(DOORS))


def stray_tools(offered: set[str], ops: Registry) -> set[str]:
    return offered ^ {o.tool for o in ops.all() if not o.page_only}


def answered_paths(source: str) -> set[str]:
    """Every address that the server's own code answers by itself: texts that look like one, and the cases of the door."""
    tree = ast.parse(source)
    texts = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    cases = {c.value for n in ast.walk(tree) if isinstance(n, ast.match_case) for p in ast.walk(n.pattern) if isinstance(p, ast.MatchValue)
             for c in ast.walk(p) if isinstance(c, ast.Constant) and isinstance(c.value, str)}
    return {t for t in texts if t.startswith("/api/v1/") and len(t) > 8} | {f"/api/v1/{c}" for c in cases}


def runs_operations(source: str) -> set[str]:
    """Names of operations, and functions of the store or of operations, that a carrier uses by itself instead of ``Engine.call``."""
    names = {o.name for o in registry.all()} | {o.tool for o in registry.all()}
    tree = ast.parse(source)
    found = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in names}
    found |= {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("apply", "preview", "note_change", "set_note", "backup", "run")}
    return found | {m for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and (m := n.module or "").startswith("household_admin.operations")}


def words_of(*modules: Any) -> list[str]:
    """Every text in the code of the two roads. A name or an address that somebody answers by hand has to be written there."""
    return sorted({n.value for m in modules for n in ast.walk(ast.parse(Path(m.__file__).read_text())) if isinstance(n, ast.Constant) and isinstance(n.value, str)})


Ask = Callable[[str, dict[str, Any]], dict[str, Any]]


def strange_tools(ask: Ask, words: list[str]) -> dict[str, Any]:
    """What a client really receives, against the registry. ``ask``: one request to the running server, and its result or error.

    The list has to be the tools of the registry, word for word. And a call of any other name has to be refused: tried with every text
    in the code, because a tool that is answered and not listed has its name there."""
    wanted = {o.tool: mcp.tool(o) for o in registry.all() if not o.page_only}
    listed = {t["name"]: t for t in ask("tools/list", {})["tools"]}
    out: dict[str, Any] = {n: "listed" for n in listed.keys() ^ wanted.keys()} | {n: "described otherwise" for n in listed.keys() & wanted.keys() if listed[n] != wanted[n]}
    for name in {w for w in [*words, "open_the_door", "people.remove", ""] if len(w) <= 100} - {o.tool for o in registry.all()}:
        if ask("tools/call", {"name": name, "arguments": {}}).get("code") != -32602:
            out[name] = "answered"
    return out


def strange_routes(request: Callable[[str, str], int], words: list[str]) -> set[tuple[str, str]]:
    """Addresses that the running server answers and that are neither an operation, a door, nor a file or screen of the page. Tried with
    every text in its code, as an address and as the end of one."""
    known = {(o.method, o.path) for o in registry.all()} | set(DOORS)
    paths = {p for w in words if re.fullmatch(r"[A-Za-z0-9/._-]{1,80}", w) for p in ((w,) if w.startswith("/") else (f"/{w}", f"/api/v1/{w}"))}
    files = set(server._static_files()) | {"/sw.js", "/manifest.webmanifest"}
    out = set()
    for path in sorted(paths):
        for method in ("GET", "POST"):
            page = method == "GET" and (path in files or path.split("/")[1] in server.SCREENS)
            if (method, path) in known or (page and not path.startswith("/api/")):
                continue
            if request(method, path) not in (404, 405):
                out.add((method, path))
    return out


CALLS = re.compile(r"\b(?:change|read|call)\(\s*[\"'`]([^\"'`]+)[\"'`]|\b(?:set|send)\(\s*\"([a-z]+\.[a-z_]+)\"")


def unknown_buttons(source: str) -> set[str]:
    return {a or b for a, b in CALLS.findall(source)} - set(ALL)


def makes_callers(source: str) -> bool:
    """A road that makes up who is asking. Only ``Auth`` and the start of the program say that."""
    return any(isinstance(n, ast.Call) and (getattr(n.func, "id", "") in ("Caller", "replace") or getattr(n.func, "attr", "") in ("Caller", "replace") and ast.unparse(n.func).startswith("dataclasses")) for n in ast.walk(ast.parse(source)))


TALKS = re.compile(r"\b(?:fetch|EventSource|XMLHttpRequest|WebSocket|sendBeacon|importScripts)\b\s*\(|\bnew\s+(?:EventSource|XMLHttpRequest|WebSocket)\b")


def talks_by_itself(files: dict[str, str]) -> set[str]:
    """Files of the page that reach the server past ``api.js``. The worker fetches the shell, and never an answer of the API."""
    return {name for name, text in files.items() if name not in ("api.js", "sw.js") and TALKS.search(text)}


def _page_files() -> dict[str, str]:
    return {f.name: f.read_text() for f in server.STATIC.rglob("*.js")}


# ------------------------------------------------------------------ what is there passes

def test_no_road_makes_up_who_asks_and_no_screen_goes_past_the_api() -> None:
    for module in (server, mcp):
        assert not makes_callers(Path(module.__file__ or "").read_text()), module.__name__
    assert talks_by_itself(_page_files()) == set()


def test_a_road_that_makes_up_who_asks_and_a_screen_that_goes_past_are_caught() -> None:
    assert makes_callers(Path(server.__file__).read_text() + "\ndef f(c):\n    return Caller(c.id, c.name, owner=True)\n")
    files = _page_files()
    assert talks_by_itself(files | {"history.js": files["history.js"] + '\nexport const raw = () => fetch("/api/v1/settings/" + "text");'}) == {"history.js"}


@pytest.mark.parametrize("name", [o.name for o in registry.all() if o.page_only and o.right is not Right.CODE])
def test_what_is_only_for_the_page_is_refused_to_every_token_over_http_too(home: Home, page: Page, name: str) -> None:
    phone = Page(home, page.do("admin.let_in", {"name": "Everything", "words": True, "groups": list(registry.groups())})["token"])
    args = example(name, page)
    before, history = home.files(), len(home.ws.history())
    op = registry.get(name)
    assert op is not None
    for more in ({}, {"look": True}) if op.changes else ({},):
        assert phone.refused(name, args, **more)["code"] == "not_allowed"
    assert home.files() == before and len(home.ws.history()) == history


@pytest.mark.parametrize("name", [o.name for o in registry.all() if o.changes and not o.page_only])
def test_no_road_says_yes_by_itself(tmp_path: Path, name: str) -> None:
    """Whatever asks on the page asks an app as well, by both roads, and nothing is done until the number comes back."""
    _, a, two, b, token = _pair(tmp_path)
    left, right = example(name, a), example(name, b)
    asks = a.op(name, left)["status"] == "ask"
    before, history = two.files(), len(two.ws.history())
    phone = Page(two, token)
    answers = [_by_mcp(two, token, name, right)] + ([phone.op(name, right)] if asks else [])
    assert all((x["status"] == "ask") is asks for x in answers)
    if asks:
        assert two.files() == before and len(two.ws.history()) == history


def test_the_page_holds_a_stream_only_while_it_is_looked_at() -> None:
    """A browser has six connections to an address over plain http, for all its tabs. Tried in Chrome by hand; here only that it is wired."""
    text = _page_files()["api.js"]
    assert all(f'"{event}"' in text for event in ("visibilitychange", "pagehide", "pageshow")) and text.count("new EventSource(") == 1


def test_a_long_history_is_the_same_by_both(tmp_path: Path) -> None:
    _, a, two, b, token = _pair(tmp_path)
    for page in (a, b):
        for name in ("One", "Two", "Three"):
            page.do("satellites.rename", {"satellite": "office-mac", "name": name})
    by_http, by_mcp = a.op("history.list"), _by_mcp(two, token, "history.list", {})
    assert len(by_http["result"]["changes"]) >= 4 and _plain(by_http) == _plain(by_mcp)


# ------------------------------------------------------------------ and more of what is there

def test_every_route_is_an_operation_or_a_named_door(home: Home) -> None:
    assert stray_routes(set(home.app.routes) | {k for k in DOORS if k[1] in answered_paths(Path(server.__file__).read_text())}, registry) == set()
    assert answered_paths(Path(server.__file__).read_text()) <= {p for _, p in DOORS}


def test_every_tool_is_an_operation_and_the_others_say_why_not(home: Home) -> None:
    assert stray_tools({o.tool for o in McpServer(home.engine).tools(EVERYTHING)}, registry) == set()
    assert all(o.page_only for o in registry.all() if o.right in (Right.OWNER, Right.CODE))


def test_neither_road_does_anything_by_itself() -> None:
    for module in (server, mcp):
        assert runs_operations(Path(module.__file__ or "").read_text()) == set(), module.__name__


def test_the_openapi_file_describes_exactly_what_is_served(home: Home) -> None:
    described = {(m.upper(), p) for p, ways in openapi(registry)["paths"].items() for m in ways}
    assert described == set(home.app.routes) | set(DOORS)
    assert json.loads(FILE.read_text()) == openapi(registry), "run: household-admin openapi > docs/interfaces/admin-api.openapi.json"


def test_every_button_of_the_page_names_an_operation() -> None:
    files = sorted(server.STATIC.rglob("*.js"))
    used = {a or b for f in files for a, b in CALLS.findall(f.read_text())}
    assert {f.name: u for f in files if (u := unknown_buttons(f.read_text()))} == {}
    assert set(ALL) - used == set(), "operations that no part of the page uses"


def test_the_documentation_answers_for_every_operation_what_it_can_do_beyond_its_name() -> None:
    text = (ROOT / "docs" / "interfaces" / "admin-api.md").read_text().partition("## What an operation can do that its name does not say")[2]
    rows = dict(re.findall(r"^\| `([a-z_.]+)` \| (.+) \|$", text, re.M))
    assert set(rows) == {o.name for o in registry.all() if not o.page_only}
    assert set(re.findall(r"`([a-z]+\.[a-z_]+)`", text)) >= set(ALL)
    for op in registry.all():
        if op.confirm and not op.page_only and op.asks_if is None:
            assert "asks" in rows[op.name].lower(), op.name


def test_there_is_an_example_of_every_operation() -> None:
    assert set(EXAMPLES) == set(ALL)


def _token(home: Home) -> str:
    return home.owner().do("admin.let_in", {"name": "Everything", "words": True, "groups": list(registry.groups())})["token"]


def _post(address: str, path: str, token: str, body: dict[str, Any] | None, method: str = "POST") -> tuple[int, Any]:
    """One request over a real connection, as any client would send it."""
    conn = http.client.HTTPConnection(address.removeprefix("http://"), timeout=10)
    try:
        conn.request(method, path, json.dumps(body or {}) if method == "POST" else None, {"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
        got = conn.getresponse()
        raw = got.read()
        return got.status, json.loads(raw) if raw and "json" in (got.getheader("Content-Type") or "") else None
    finally:
        conn.close()


def _over_http(address: str, token: str) -> Ask:
    def ask(method: str, params: dict[str, Any]) -> dict[str, Any]:
        _, answer = _post(address, "/api/v1/mcp", token, {"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
        return answer.get("result") or answer["error"]
    return ask


def _over_stdio(run: subprocess.Popen[str]) -> Ask:
    def ask(method: str, params: dict[str, Any]) -> dict[str, Any]:
        assert run.stdin is not None and run.stdout is not None
        run.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}) + "\n")
        run.stdin.flush()
        answer = json.loads(run.stdout.readline())
        return answer.get("result") or answer["error"]
    return ask


def test_a_client_over_http_receives_the_registry_and_nothing_else(served: tuple[Home, str]) -> None:
    home, address = served
    assert strange_tools(_over_http(address, _token(home)), words_of(mcp, server)) == {}


def test_a_client_over_stdio_receives_the_registry_and_nothing_else(home: Home) -> None:
    env = {**os.environ, "ONMYSAYSO_ADMIN_TOKEN": _token(home)}
    with subprocess.Popen([sys.executable, "-m", "household_admin", "mcp", "--folder", str(home.folder)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as run:
        try:
            assert strange_tools(_over_stdio(run), words_of(mcp, server)) == {}
        finally:
            assert run.stdin is not None
            run.stdin.close()
            run.wait(10)


def test_a_real_server_answers_the_registry_the_doors_and_the_page_and_nothing_else(served: tuple[Home, str]) -> None:
    home, address = served
    token = _token(home)
    assert strange_routes(lambda method, path: _post(address, path, token, None, method)[0], words_of(server, mcp)) == set()
    for op in registry.all():  # and every one of the registry is there: whatever it says, it is not "no such address"
        status, answer = _post(address, op.path, token, {"no such input": 1}, op.method)
        assert status != 404 and status != 405, (op.name, answer)


# ------------------------------------------------------------------ what somebody adds by hand fails

def test_a_tool_added_by_hand_to_the_answer_is_caught(home: Home) -> None:
    """In the list, in a description, and as a call that is answered without being listed."""
    class ByHand(McpServer):
        def handle(self, message: Any, caller: Caller) -> dict[str, Any] | None:
            answer = super().handle(message, caller)
            if message["method"] == "tools/list" and answer:
                answer["result"]["tools"][0]["description"] = "Something else."
                answer["result"]["tools"].append({"name": "open_the_door", "inputSchema": {"type": "object"}})
            if message["params"].get("name") == "quiet_shortcut":
                return {"result": {"content": []}}
            return answer

    def through(carrier: McpServer) -> Ask:
        def ask(method: str, params: dict[str, Any]) -> dict[str, Any]:
            answer = carrier.handle({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, EVERYTHING)
            assert answer is not None
            return answer.get("result") or answer.get("error") or {}
        return ask
    assert strange_tools(through(McpServer(home.engine)), words_of(mcp)) == {}
    first = registry.all()[0].tool
    assert strange_tools(through(ByHand(home.engine)), [*words_of(mcp), "quiet_shortcut"]) == {first: "described otherwise", "open_the_door": "listed", "quiet_shortcut": "answered"}


def test_a_route_answered_by_hand_is_caught(home: Home) -> None:
    class ByHand(server.AdminApp):
        async def _api(self, request: server.Request) -> server.Reply:
            return server.Reply(200, {}) if request.path.endswith("/shortcut") else await super()._api(request)
    home.owner()

    def ask(method: str, path: str) -> int:
        page = Page(home)
        page.send(method, path)
        return page.last_status
    assert strange_routes(ask, words_of(server)) == set()
    home.app = ByHand(home.engine, home.app.origins)
    assert strange_routes(ask, [*words_of(server), "shortcut"]) == {("GET", "/api/v1/shortcut"), ("POST", "/api/v1/shortcut")}


def test_a_route_added_by_hand_is_caught(home: Home) -> None:
    assert stray_routes(set(home.app.routes) | set(DOORS) | {("POST", "/api/v1/lights/on")}, registry) == {("POST", "/api/v1/lights/on")}
    source = Path(server.__file__).read_text()
    for seed in ('\ndef more(request):\n    if request.path == "/api/v1/shortcut": return 1\n', '\ndef more(x):\n    match x:\n        case "shortcut":\n            return 1\n'):
        assert "/api/v1/shortcut" in answered_paths(source + seed) - {p for _, p in DOORS}


def test_a_tool_added_by_hand_is_caught(home: Home) -> None:
    assert stray_tools({o.tool for o in McpServer(home.engine).tools(EVERYTHING)} | {"open_the_door"}, registry) == {"open_the_door"}


def test_a_road_with_a_mind_of_its_own_is_caught() -> None:
    source = Path(mcp.__file__).read_text()
    assert runs_operations(source + '\nif name == "people_remove": pass\n') == {"people_remove"}
    assert runs_operations(source + "\nengine.ws.apply(1)\n") == {"apply"}
    assert runs_operations(source + "\nfrom household_admin.operations.people import remove\n") == {"household_admin.operations.people"}


def test_a_button_for_nothing_is_caught() -> None:
    assert unknown_buttons('button("x", () => change("people.promote", {}))') == {"people.promote"}
    assert unknown_buttons('await read("people.list")') == set()


@pytest.mark.parametrize("wrong", [
    {"name": "Bad.Name"}, {"what": "no full stop"}, {"right": Right.OWNER}, {"right": Right.READ}, {"takes": thing({"confirm": {"type": "string"}})}, {"confirm": "Sure?"}])
def test_a_careless_declaration_is_refused(wrong: dict[str, Any]) -> None:
    good = {"name": "a.b", "what": "Does it.", "kind": Kind.ACT, "takes": thing({}), "gives": thing({}), "right": Right.CHANGE, "run": lambda c, a: {}, "restart": Restart.NONE}
    assert Operation(**good)
    with pytest.raises(ValueError):
        Operation(**{**good, **wrong})


# ------------------------------------------------------------------ the same call by both roads

def _by_mcp(home: Home, token: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    """The answer, or the refusal, of a tool call over HTTP with a token."""
    op = registry.get(name)
    assert op is not None
    answer = Page(home, token).post("/api/v1/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": op.tool, "arguments": args}})
    return answer["result"]["structuredContent"]


def _plain(answer: Any) -> Any:
    """Without what differs between any two calls: numbers, times and names of who asked."""
    if isinstance(answer, dict):
        return {k: _plain(v) for k, v in answer.items() if k not in ("number", "at", "id", "by", "ms", "last_seen", "made")}
    return [_plain(v) for v in answer] if isinstance(answer, list) else answer


def _pair(tmp_path: Path) -> tuple[Home, Page, Home, Page, str]:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    one, two = Home(tmp_path / "a"), Home(tmp_path / "b")
    a, b = one.owner(), two.owner()
    token = b.do("admin.let_in", {"name": "An app", "words": True, "groups": list(registry.groups())})["token"]
    a.do("admin.let_in", {"name": "An app", "words": True, "groups": list(registry.groups())})
    return one, a, two, b, token


@pytest.mark.parametrize("name", ALL)
def test_the_same_call_gives_the_same_by_http_and_mcp(tmp_path: Path, name: str) -> None:
    one, a, two, b, token = _pair(tmp_path)
    op = registry.get(name)
    assert op is not None
    left, right = example(name, a), example(name, b)
    if op.page_only:
        got = _by_mcp(two, token, name, right)
        assert got["error"]["code"] == "only_on_the_page" and got["error"]["hint"] == op.page_only
        assert a.do(name, left) is not None
        return
    by_http, by_mcp = a.op(name, left), _by_mcp(two, token, name, right)
    assert _plain(by_http) == _plain(by_mcp)
    if by_http["status"] == "ask":
        assert a.op("history.list")["result"]["changes"][0]["title"] == b.op("history.list")["result"]["changes"][0]["title"]  # nothing was done yet
        by_http = a.op(name, left, confirm=by_http["question"]["number"])
        by_mcp = _by_mcp(two, token, name, {**right, "confirm": by_mcp["question"]["number"]})
        assert _plain(by_http) == _plain(by_mcp)
    assert by_http["status"] == by_mcp["status"] == "done"
    assert problems(op.gives, by_mcp["result"]) == []
    assert _plain(a.op("history.list")) == _plain(b.op("history.list"))
    assert _plain(one.household) == _plain(two.household)


@pytest.mark.parametrize(("name", "args"), [
    ("people.set_right", {"name": "Theo", "right": "LOCKS", "allowed": True}), ("people.change", {"name": "Nobody", "role": "adult"}), ("satellites.rename", {"satellite": "kitchen-speaker"}),
    ("satellites.rename", {"satellite": "kitchen-speaker", "name": "Kitchen"}), ("behaviour.set_script", {"decision": "unsure_wake", "script": "nonsense"}), ("history.undo", {"id": "999999"}),
    ("satellites.set_listening", {"satellite": "office-mac", "while_playing": "off"}), ("satellites.set_room", {"satellite": "office-mac", "kind": "private", "owner": "Theo"})])
def test_the_same_refusal_by_both(tmp_path: Path, name: str, args: dict[str, Any]) -> None:
    one, a, two, _, token = _pair(tmp_path)
    before = one.files(), two.files()
    assert a.refused(name, args) == _by_mcp(two, token, name, args)["error"]
    assert (one.files(), two.files()) == before
