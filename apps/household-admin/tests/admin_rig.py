"""The admin app in-process, on a made-up household in a temporary folder: no sockets, no threads that stay, no network."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from household_admin import demo
from household_admin.auth import Auth
from household_admin.engine import Engine
from household_admin.operations import registry
from household_admin.pairing import Pairings
from household_admin.server import AdminApp
from household_admin.store import Workspace

ORIGIN = "http://127.0.0.1:8790"
PASSWORD = "a few made up words"


class Clock:
    def __init__(self) -> None:
        self.now = 1_800_000_000.0

    def __call__(self) -> float:
        return self.now


class Home:
    """One app and what is behind it."""

    def __init__(self, folder: Path) -> None:
        self.folder = demo.make_folder(folder)
        self.clock = Clock()
        self.ws = Workspace(self.folder, environ={}, clock=self.clock)
        self.auth = Auth(self.ws.admin, clock=self.clock, device_digests=lambda: [d["token_sha256"] for d in self.household["devices"]])
        self.live = demo.DemoLive(self.ws, clock=self.clock)
        self.engine = Engine(self.ws, self.live, self.auth, Pairings(self.clock), registry, self.clock)
        self.app = AdminApp(self.engine, frozenset({ORIGIN}))

    @property
    def household(self) -> dict[str, Any]:
        return json.loads((self.folder / "household.json").read_text())

    def files(self) -> dict[str, str]:
        """Every settings file, to show that nothing changed."""
        return {str(p.relative_to(self.folder)): p.read_text() for p in sorted(self.folder.rglob("*")) if p.is_file() and "admin" not in p.relative_to(self.folder).parts}

    def owner(self) -> Page:
        page = Page(self)
        code = self.auth.setup_code
        page.post("/api/v1/session/set-up", {"code": code, "password": PASSWORD}) if code else page.post("/api/v1/session/sign-in", {"password": PASSWORD})
        assert page.last_status == 200, page.last
        page.csrf = page.last["csrf"]
        return page


class Page:
    """A browser, as far as the server can tell. ``token``: an app instead."""

    def __init__(self, home: Home, token: str = "") -> None:
        self.home, self.token = home, token
        self.cookie, self.csrf = "", ""
        self.cookies: dict[str, str] = {}
        self.last: Any = None
        self.last_status = 0
        self.last_headers: dict[str, str] = {}

    def send(self, method: str, path: str, body: Any = None, headers: dict[str, str | None] | None = None, raw: bytes | None = None, address: str = "127.0.0.1", scheme: str = "http") -> Any:
        path, _, query = path.partition("?")
        given: dict[str, str | None] = {"host": "127.0.0.1:8790"}
        if self.token:
            given["authorization"] = f"Bearer {self.token}"
        elif self.cookie:
            given["cookie"] = self.cookie
        if method == "POST":
            given["content-type"] = "application/json"
            if not self.token:
                given |= {"origin": ORIGIN, "x-csrf-token": self.csrf}
        given |= headers or {}
        scope = {"type": "http", "method": method, "path": path, "query_string": query.encode(), "scheme": scheme, "client": (address, 5000),
                 "headers": [(k.encode(), v.encode()) for k, v in given.items() if v is not None]}
        sent: list[dict[str, Any]] = []

        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": raw if raw is not None else json.dumps(body or {}).encode(), "more_body": False}

        async def send(event: Any) -> None:
            sent.append(event)

        asyncio.run(self.home.app(scope, receive, send))
        self.last_status = sent[0]["status"]
        self.last_headers = {k.decode(): v.decode() for k, v in reversed(sent[0]["headers"])}  # the first of a name counts
        for k, v in sent[0]["headers"]:
            if k == b"set-cookie":
                name, _, value = v.decode().partition(";")[0].partition("=")
                self.cookies[name] = value
        data = b"".join(e.get("body", b"") for e in sent[1:])
        self.last = json.loads(data) if "json" in self.last_headers.get("content-type", "") and data else data
        if cookie := self.last_headers.get("set-cookie"):
            self.cookie = cookie.partition(";")[0]
        return self.last

    def get(self, path: str, **kw: Any) -> Any:
        return self.send("GET", path, **kw)

    def post(self, path: str, body: Any = None, **kw: Any) -> Any:
        return self.send("POST", path, body, **kw)

    def op(self, name: str, args: dict[str, Any] | None = None, **more: Any) -> Any:
        """Call an operation as the page does."""
        op = registry.get(name)
        assert op is not None, name
        if op.method == "GET":
            from urllib.parse import urlencode
            query = urlencode({k: str(v).lower() if isinstance(v, bool) else v for k, v in (args or {}).items()})
            return self.get(op.path + (f"?{query}" if query else ""))
        return self.post(op.path, {**(args or {}), **more})

    def do(self, name: str, args: dict[str, Any] | None = None) -> Any:
        """Call it, say yes when it asks, and give its result."""
        answer = self.op(name, args)
        if self.last_status == 200 and answer["status"] == "ask":
            answer = self.op(name, args, confirm=answer["question"]["number"])
        assert self.last_status == 200, self.last
        assert answer["status"] == "done"
        return answer["result"]

    def refused(self, name: str, args: dict[str, Any] | None = None, **more: Any) -> dict[str, Any]:
        """Call it, and give the refusal."""
        answer = self.op(name, args, **more)
        assert self.last_status >= 400, answer
        return answer["error"]
