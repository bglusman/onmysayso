"""The MCP server, asked by the project's own client over both roads, and what a token may and may not do there."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from admin_rig import Home, Page
from household_admin.engine import Caller
from household_admin.mcp import McpServer, serve_stdio
from household_admin.operations import registry
from onmysayso_tools.mcp import HttpClient, McpError, StdioClient

HERE = {k: os.environ[k] for k in ("PATH", "PYTHONPATH") if k in os.environ}  # so that the started program is the code under test


def tool(home: Home, token: str, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    return Page(home, token).post("/api/v1/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args or {}}})["result"]


def test_the_projects_own_client_talks_to_it_over_http(served: tuple[Home, str]) -> None:
    home, address = served
    token = home.owner().do("admin.let_in", {"name": "A helper", "groups": ["satellites"]})["token"]
    client = HttpClient(f"{address}/api/v1/mcp", token)
    client.connect(5)
    tools = {t.name: t for t in client.list_tools(5)}
    assert tools["satellites_list"].annotations["readOnlyHint"] is True and tools["satellites_rename"].annotations["readOnlyHint"] is False
    assert "people_change" not in tools and "activity_list" not in tools  # it was not given these
    answer = client.call_tool("satellites_rename", {"satellite": "kitchen-speaker", "name": "Table"}, 5)
    assert not answer.failed and json.loads(answer.text)["title"].endswith("\u201cTable\u201d")
    with pytest.raises(McpError, match="refused the token"):
        HttpClient(f"{address}/api/v1/mcp", "sayso_wrong").connect(5)


@pytest.mark.parametrize("token", [False, True])
def test_the_projects_own_client_talks_to_it_over_stdio(home: Home, token: bool) -> None:
    made = home.owner().do("admin.let_in", {"name": "A helper", "groups": ["satellites"]})["token"]
    env = {**HERE, **({"ONMYSAYSO_ADMIN_TOKEN": made} if token else {})}
    client = StdioClient([sys.executable, "-m", "household_admin", "mcp", "--folder", str(home.folder)], env)
    client.connect(30)
    try:
        names = {t.name for t in client.list_tools(10)}
        assert "satellites_list" in names and ("satellites_rename" in names) is token
        answer = client.call_tool("satellites_rename", {"satellite": "kitchen-speaker", "name": "Table"}, 10)
        assert answer.failed is not token
    finally:
        client.close()
    assert (home.ws.history(1)[0]["by"] == "A helper") is token


def test_a_model_cannot_widen_rights_in_one_step(home: Home, page: Page) -> None:
    token = page.do("admin.let_in", {"name": "A helper", "groups": ["people"]})["token"]
    args = {"name": "Jonas", "right": "LOCKS", "allowed": True}
    before = home.files()
    asked = tool(home, token, "people_set_right", args)
    assert not asked["isError"] and "Nothing was changed yet" in asked["content"][0]["text"] and "Jonas may now open locks" in asked["content"][0]["text"]
    assert home.files() == before
    number = asked["structuredContent"]["question"]["number"]
    assert tool(home, token, "people_set_right", {**args, "name": "Maya", "confirm": number})["isError"]  # it stands for what was shown, and is used up
    assert home.files() == before
    number = tool(home, token, "people_set_right", args)["structuredContent"]["question"]["number"]
    assert page.refused("people.set_right", args, confirm=number)["code"] == "confirm_expired"  # and for who was asked
    number = tool(home, token, "people_set_right", args)["structuredContent"]["question"]["number"]
    home.clock.now += 301
    assert tool(home, token, "people_set_right", {**args, "confirm": number})["structuredContent"]["error"]["code"] == "confirm_expired"
    number = tool(home, token, "people_set_right", args)["structuredContent"]["question"]["number"]
    assert not tool(home, token, "people_set_right", {**args, "confirm": number})["isError"]
    assert home.ws.history(1)[0]["by"] == "A helper" and home.ws.history(1)[0]["widens"]


def test_a_token_may_only_read_unless_more_was_allowed(home: Home, page: Page) -> None:
    token = page.do("admin.let_in", {"name": "A reader"})["token"]
    offered = McpServer(home.engine).tools(home.auth.bearer(token, "x"))
    assert offered and not any(o.changes for o in offered) and "activity.list" not in {o.name for o in offered}
    assert tool(home, token, "satellites_rename", {"satellite": "kitchen-speaker", "name": "x"})["structuredContent"]["error"]["code"] == "not_allowed"
    assert tool(home, token, "activity_list")["structuredContent"]["error"]["code"] == "not_allowed"
    page.do("admin.shut_out", {"id": home.auth.tokens()[0]["id"]})
    assert Page(home, token).post("/api/v1/mcp", {})["error"]["code"] == "unknown_token"


@pytest.mark.parametrize("name", [o.tool for o in registry.all() if o.page_only])
def test_what_is_only_for_the_page_is_not_offered_and_not_done(home: Home, page: Page, name: str) -> None:
    token = page.do("admin.let_in", {"name": "All", "words": True, "groups": list(registry.groups())})["token"]
    listed = Page(home, token).post("/api/v1/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
    assert name not in {t["name"] for t in listed}
    assert tool(home, token, name)["structuredContent"]["error"]["code"] == "only_on_the_page"


def test_the_session_of_the_page_opens_no_tools_and_nobody_gets_in_without_a_token(home: Home, page: Page) -> None:
    ask = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    page.post("/api/v1/mcp", ask)
    assert page.last_status == 401
    stranger = Page(home)
    stranger.post("/api/v1/mcp", ask)
    assert stranger.last_status == 401


def test_it_speaks_the_versions_of_the_protocol_and_refuses_nonsense(home: Home) -> None:
    server, who = McpServer(home.engine), Caller("x", "x")
    hello = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}, who)
    assert hello is not None and hello["result"]["protocolVersion"] == "2025-06-18"
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}, who) is None
    for message, code in ((5, -32600), ({"jsonrpc": "2.0", "id": 1, "method": "resources/list"}, -32601), ({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "rm"}}, -32602),
                          ({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "1999-01-01"}}}, -32022)):
        got = server.handle(message, who)
        assert got is not None and got["error"]["code"] == code
    out = io.StringIO()
    serve_stdio(server, lambda: who, io.StringIO('not json\n\n{"jsonrpc":"2.0","id":7,"method":"ping"}\n'), out)
    assert [json.loads(line).get("id") for line in out.getvalue().splitlines()] == [None, 7]


def test_access_that_is_taken_away_ends_in_a_running_program_too(home: Home, page: Page) -> None:
    """Its own number, its reading and its list of tools: all of it, from the next message on."""
    token = page.do("admin.let_in", {"name": "A helper", "groups": ["people"]})["token"]
    client = StdioClient([sys.executable, "-m", "household_admin", "mcp", "--folder", str(home.folder)], {**HERE, "ONMYSAYSO_ADMIN_TOKEN": token})
    client.connect(30)
    args = {"name": "Jonas", "right": "LOCKS", "allowed": True}
    try:
        asked = client.call_tool("people_set_right", args, 10)
        number = next(w for w in asked.text.replace('"', " ").split() if len(w) == 16 and w not in ("satellites",) and any(c.isupper() or c.isdigit() or c in "-_" for c in w))
        page.do("admin.shut_out", {"id": home.auth.tokens()[0]["id"]})
        before = home.files()
        assert client.call_tool("people_set_right", {**args, "confirm": number}, 10).failed
        assert client.call_tool("people_list", {}, 10).failed and home.files() == before
        with pytest.raises(McpError):
            client.list_tools(10)
    finally:
        client.close()


def test_a_message_that_is_nothing_gets_an_answer_of_its_own(home: Home) -> None:
    out = io.StringIO()
    serve_stdio(McpServer(home.engine), lambda: Caller("x", "x"), io.StringIO('{"jsonrpc":"2.0","id":7,"method":"ping"}\nnull\n[]\n'), out)
    assert ["result" in json.loads(line) for line in out.getvalue().splitlines()] == [True, False, False]


def test_a_household_that_points_the_assistant_at_this_server_is_told_not_to() -> None:
    """The documentation says it; nothing here writes it into the settings."""
    text = (Path(__file__).resolve().parents[3] / "docs" / "interfaces" / "admin-api.md").read_text()
    assert "Never add this server to the `mcp` section of `household.json`" in text
    done = subprocess.run([sys.executable, "-m", "household_admin", "openapi"], capture_output=True, text=True, timeout=60, check=True)
    assert json.loads(done.stdout)["info"]["version"] == "1"
