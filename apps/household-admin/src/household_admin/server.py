"""The admin API over HTTP, and the files of the page. A plain ASGI app, like the web client.

This module knows no setting and no operation by name. It finds out who asks, hands the call to ``Engine.call`` and gives back
what comes out. The order of the checks: host, then origin, then who it is, then the cross-site token, then the size of the body.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
from collections.abc import Awaitable, Callable, MutableMapping
from dataclasses import dataclass, field
from http.cookies import CookieError, SimpleCookie
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from household_admin.engine import ANYBODY, Caller, Engine
from household_admin.auth import Session
from household_admin.files import clean
from household_admin.mcp import McpServer, call_with, error_body
from household_admin.openapi import DOORS, openapi
from household_admin.registry import Operation, Right
from household_admin.store import Refused, not_found

log = logging.getLogger("household_admin")
Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]

STATIC = Path(__file__).with_name("static")
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png",
         ".webmanifest": "application/manifest+json"}
# The first part of every address that is a screen of the page. The page decides what to show: static/app.js.
SCREENS = ("", "rooms", "people", "skills", "privacy", "models", "behaviour", "activity", "devices", "settings", "history", "pair")
COOKIE = "sayso_admin"
KNOWN = "sayso_known"  # opens nothing: it only keeps strangers from using up the tries of a browser that was in before
MAX_BODY = 1_000_000
MOST_STREAMS = 20
LOOK_EVERY_S = 1.0
APPLIED_EVERY = 5  # looks: whether the draft is in use costs a little more to find out
HEADERS = [
    (b"content-security-policy", b"default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; manifest-src 'self'; worker-src 'self'; "
                                 b"form-action 'self'; base-uri 'none'; frame-ancestors 'none'"),
    (b"x-content-type-options", b"nosniff"), (b"referrer-policy", b"no-referrer"), (b"cross-origin-opener-policy", b"same-origin"), (b"cross-origin-resource-policy", b"same-origin"),
    (b"permissions-policy", b"camera=(), microphone=(self), geolocation=()"),
]


def _static_files() -> dict[str, Path]:
    """The only files served, by address. Nothing is ever joined from a request."""
    return {f"/static/{p.relative_to(STATIC).as_posix()}": p for p in STATIC.rglob("*") if p.is_file() and p.suffix in TYPES}


@dataclass
class Request:
    method: str
    path: str
    headers: dict[str, str]
    query: list[tuple[str, str]]
    address: str
    secure: bool
    cookie: str
    mark: str = ""  # says that this browser was signed in before
    body: dict[str, Any] = field(default_factory=dict)


@dataclass
class Reply:
    status: int
    body: dict[str, Any] | None
    headers: list[tuple[bytes, bytes]] = field(default_factory=list)


class AdminApp:
    def __init__(
        self,
        engine: Engine,
        origins: frozenset[str],
        *,
        tls_self_signed: bool = False,
        code_command: str = "",
    ) -> None:
        self.engine = engine
        self.origins = frozenset(o.lower() for o in origins)
        self.hosts = {urlsplit(o).netloc.lower() for o in self.origins}
        http_hosts = {urlsplit(o).netloc.lower() for o in self.origins if o.startswith("http://")}
        https_hosts = {urlsplit(o).netloc.lower() for o in self.origins if o.startswith("https://")}
        if overlap := sorted(http_hosts & https_hosts):
            log.warning("origins list both http and https for %s; refusing to drop Secure silently", ", ".join(overlap))
        self.tls_self_signed = tls_self_signed
        self.code_command = code_command
        self.mcp = McpServer(engine)
        self.routes: dict[tuple[str, str], Operation] = {(o.method, o.path): o for o in engine.registry.all()}
        self.files = _static_files()
        # The worker and the manifest sit at the top, because a worker only looks after what is below it.
        self.files |= {f"/{n}": self.files[f"/static/{n}"] for n in ("sw.js", "manifest.webmanifest") if f"/static/{n}" in self.files}
        self._streams: set[asyncio.Queue[tuple[str, dict[str, Any]]]] = set()
        self._watcher: asyncio.Task[None] | None = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._lifespan(receive, send)
        elif scope["type"] == "http":
            await self._http(scope, receive, send)
        elif scope["type"] == "websocket":  # there is none here: a satellite has nothing to connect to
            await receive()
            await send({"type": "websocket.close", "code": 1008})

    async def _lifespan(self, receive: Receive, send: Send) -> None:
        while (await receive())["type"] != "lifespan.shutdown":
            await send({"type": "lifespan.startup.complete"})
        if self._watcher is not None:
            self._watcher.cancel()
        await send({"type": "lifespan.shutdown.complete"})

    # ---------------------------------------------------------------- one request

    async def _http(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            request = self._read(scope)
            if not request.path.startswith("/api/"):
                await self._page(request, send)
                return
            if (request.method, request.path) == ("GET", "/api/v1/events"):
                await self._events(request, receive, send)
                return
            if request.method == "POST":
                request.body = await self._body(request, receive)
            reply = await self._api(request)
        except Refused as exc:
            reply = Reply(exc.status, error_body(exc))
        except Exception as exc:  # whatever went wrong, no detail of it leaves
            log.error("request failed: %s", type(exc).__name__, exc_info=log.isEnabledFor(logging.DEBUG))
            reply = Reply(500, error_body(Refused("Something went wrong in this program. Nothing more is known here.", code="broken", status=500)))
        await self._send(send, reply)

    def _read(self, scope: Scope) -> Request:
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        host = headers.get("host", "").lower()
        if host not in self.hosts:
            raise Refused("This name is not one this program answers to. Start it with --allow-origin for another name.", code="wrong_host", status=421)
        origin = headers.get("origin")
        if (origin is not None and origin.lower() not in self.origins) or (scope["path"].startswith("/api/") and headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none")):
            raise Refused("This came from another page.", code="wrong_origin", status=403)
        cookies = SimpleCookie()
        try:
            cookies.load(headers.get("cookie", ""))
        except CookieError:
            cookies = SimpleCookie()
        client = scope.get("client") or ("unknown", 0)
        # Behind a proxy that adds TLS the connection here is plain; the origin list says what the browser sees.
        secure = scope.get("scheme") == "https" or (f"https://{host}" in self.origins and f"http://{host}" not in self.origins)
        # Never accept __Host- cookie values over plain HTTP.
        found = (cookies.get(f"__Host-{COOKIE}") or cookies.get(COOKIE)) if secure else cookies.get(COOKIE)
        mark = (cookies.get(f"__Host-{KNOWN}") or cookies.get(KNOWN)) if secure else cookies.get(KNOWN)
        return Request(scope["method"], scope["path"], headers, parse_qsl(scope.get("query_string", b"").decode("latin-1"), keep_blank_values=True, max_num_fields=50),
                       str(client[0]), secure, found.value if found else "", mark.value if mark else "")

    @staticmethod
    async def _body(request: Request, receive: Receive) -> dict[str, Any]:
        if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
            raise Refused("Send JSON.", code="bad_input", status=415)
        raw, more = b"", True
        while more:
            event = await receive()
            if event["type"] == "http.disconnect":
                raise Refused("Gone.", code="gone", status=400)
            raw, more = raw + event.get("body", b""), event.get("more_body", False)
            if len(raw) > MAX_BODY:
                raise Refused("That is too much at once.", code="too_large", status=413)
        try:
            value = json.loads(raw or b"{}")
        except (ValueError, RecursionError):
            raise Refused("This is not valid JSON.", code="bad_input", status=400) from None
        if not isinstance(value, dict):
            raise Refused("Send an object.", code="bad_input", status=400)
        return value

    def _who(self, request: Request) -> tuple[Caller, Session | None]:
        """Who asks. A token counts before a cookie; a cookie counts for a POST only with the token against cross-site requests."""
        kind, _, token = request.headers.get("authorization", "").partition(" ")
        if kind:
            if kind.lower() != "bearer" or not token:
                raise Refused("Only a bearer token is understood here.", code="unknown_token", status=401)
            return self.engine.auth.bearer(token.strip(), request.address), None
        session = self.engine.auth.session(request.cookie, secure=request.secure)
        if session is None:
            return ANYBODY, None
        if request.method != "GET":
            if request.headers.get("origin") is None or not hmac.compare_digest(request.headers.get("x-csrf-token", "").encode(), session.csrf.encode()):
                raise Refused("This page is out of date. Load it again.", code="wrong_csrf", status=403)
        return session.caller, session

    async def _api(self, request: Request) -> Reply:
        key = (request.method, request.path)
        if key in DOORS:
            return await self._door(request)
        op = self.routes.get(key)
        if op is None:
            if any(p == request.path for _, p in (*self.routes, *DOORS)):
                raise Refused("Not in this way.", code="wrong_method", status=405)
            raise not_found("such address")
        if not self.engine.auth.is_set_up:
            raise Refused("Set a password first.", code="set_up_first", status=403)
        if op.right is Right.CODE:
            self.engine.auth.code_tries.begin(request.address)
            caller = ANYBODY
        else:
            caller, _ = self._who(request)
        args = self._query(op, request) if op.method == "GET" else request.body
        answer = await asyncio.to_thread(call_with, self.engine, op, args, caller)
        if op.right is Right.CODE:
            self.engine.auth.code_tries.right(request.address)
        return Reply(200, answer)

    @staticmethod
    def _query(op: Operation, request: Request) -> dict[str, Any]:
        """Words of an address as the types that the operation takes. What does not fit is left as it is, and refused by the engine."""
        out: dict[str, Any] = {}
        for name, value in request.query:
            kind = op.takes["properties"].get(name, {}).get("type")
            if kind == "boolean" and value in ("true", "false"):
                out[name] = value == "true"
            elif kind in ("integer", "number"):
                try:
                    out[name] = int(value) if value.lstrip("-").isdigit() else float(value)
                except ValueError:
                    out[name] = value
            else:
                out[name] = value
        return out

    # ---------------------------------------------------------------- the doors before and beside the operations

    async def _door(self, request: Request) -> Reply:
        auth = self.engine.auth
        match request.path.removeprefix("/api/v1/"):
            case "session":
                return self._session_reply(auth.session(request.cookie, secure=request.secure), tls=request.secure)
            case "session/set-up" | "session/sign-in" as door:
                if request.headers.get("origin") is None:
                    raise Refused("The password is typed on the page, nowhere else.", code="wrong_origin", status=403)
                password, code = request.body.get("password"), request.body.get("code", "")
                if not isinstance(password, str) or not isinstance(code, str):
                    raise Refused("Send the password as text.", code="bad_input", status=400)
                if door == "session/set-up":
                    key, session = await asyncio.to_thread(auth.set_up, code, password, request.address, secure=request.secure)
                else:
                    key, session = await asyncio.to_thread(auth.sign_in, password, request.address, request.mark, secure=request.secure)
                marks = [] if auth.knows(request.mark) else [(b"set-cookie", self._cookie(request, auth.remember(), KNOWN, "; Max-Age=31536000").encode())]
                return self._session_reply(session, [(b"set-cookie", self._cookie(request, key).encode()), *marks], tls=request.secure)
            case "session/sign-out":
                self._who(request)
                auth.sign_out(request.cookie)
                return self._session_reply(None, [(b"set-cookie", self._cookie(request, "").encode())], tls=request.secure)
            case "openapi.json":
                self._signed_in(request)
                return Reply(200, openapi(self.engine.registry))
            case "mcp":
                caller, session = self._who(request)
                if session is not None or caller.anybody:
                    raise Refused("Tools need a token of their own.", code="unknown_token", status=401, hint="Make one on the page, under Settings.")
                answer = await asyncio.to_thread(self.mcp.handle, request.body, caller)
                return Reply(202, None) if answer is None else Reply(200, answer)
            case _:
                raise not_found("such address")

    def _signed_in(self, request: Request) -> Caller:
        caller, _ = self._who(request)
        if caller.anybody:
            raise Refused("Sign in first.", code="sign_in", status=401)
        return caller

    def _session_reply(self, session: Session | None, headers: list[tuple[bytes, bytes]] | None = None, *, tls: bool = False) -> Reply:
        set_up = self.engine.auth.is_set_up
        body = {
            "set_up": set_up,
            "signed_in": session is not None,
            "demo": self.engine.live.demo,
            "csrf": session.csrf if session else "",
            "tls": tls,
            "tls_self_signed": self.tls_self_signed,
            "code_command": self.code_command if not set_up else "",
        }
        return Reply(200, body, headers or [])

    @staticmethod
    def _cookie(request: Request, key: str, called: str = COOKIE, more: str = "") -> str:
        # Over loopback plain HTTP, browsers reject Secure cookies and the __Host- prefix.
        # On the home network TLS is required, so __Host- and Secure are always set there.
        name = f"__Host-{called}" if request.secure else called
        return f"{name}={key}; Path=/; HttpOnly; SameSite=Strict{'; Secure' if request.secure else ''}{more if key else '; Max-Age=0'}"

    # ---------------------------------------------------------------- what changes, as it happens

    async def _events(self, request: Request, receive: Receive, send: Send) -> None:
        caller = self._signed_in(request)
        if len(self._streams) >= MOST_STREAMS:
            raise Refused("Too many pages are open.", code="slow_down", status=429)
        queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue(maxsize=100)
        self._streams.add(queue)
        if self._watcher is None or self._watcher.done():
            self._watcher = asyncio.create_task(self._watch())
        await send({"type": "http.response.start", "status": 200, "headers": [*HEADERS, (b"content-type", b"text/event-stream"), (b"cache-control", b"no-store")]})
        gone = asyncio.ensure_future(self._until_gone(receive))
        quiet = 0
        try:
            await send({"type": "http.response.body", "body": b": hello\n\n", "more_body": True})
            while not gone.done():
                try:
                    kind, data = await asyncio.wait_for(queue.get(), LOOK_EVERY_S)
                    if kind == "bye":
                        await send({"type": "http.response.body", "body": b"", "more_body": False})
                        return
                    line = f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
                    quiet = 0
                except TimeoutError:
                    quiet += 1
                    line = ": still here\n\n" if quiet % 15 == 0 else ""
                if not self._still_in(request, caller):
                    await send({"type": "http.response.body", "body": b"event: bye\ndata: {}\n\n", "more_body": False})
                    return
                if line:
                    await send({"type": "http.response.body", "body": line.encode(), "more_body": True})
        finally:
            self._streams.discard(queue)
            gone.cancel()

    def _still_in(self, request: Request, caller: Caller) -> bool:
        if caller.owner:
            return self.engine.auth.session(request.cookie, touch=False, secure=request.secure) is not None
        return any(f"token:{t['id']}" == caller.id for t in self.engine.auth.tokens())

    @staticmethod
    async def _until_gone(receive: Receive) -> None:
        while (await receive())["type"] != "http.disconnect":
            continue

    async def _watch(self) -> None:
        """Looks at the files once a second while a page is open, so that a change by any road shows: this page, another one, an app,
        a program on the same computer, or somebody with an editor."""
        ws, live = self.engine.ws, self.engine.live
        pulse, beat = ws.pulse(), live.beat()
        applied, looks = "", 0
        while self._streams:
            await asyncio.sleep(LOOK_EVERY_S)
            try:
                looks += 1
                if looks % APPLIED_EVERY == 1:  # applied or started outside this program: no file of the page says so
                    state = (await asyncio.to_thread(live.apply_status))["state"]
                    if applied and state != applied:
                        self._tell("apply", {})
                    applied = state
                now, tick = await asyncio.to_thread(lambda: (ws.pulse(), live.beat()))
                if now != pulse:
                    latest = await asyncio.to_thread(ws.history, 1)
                    self._tell("change", clean({k: latest[0][k] for k in ("id", "by", "title", "action")}, ws.secrets()) if latest else {})
                elif tick != beat:
                    self._tell("beat", {})
                pulse, beat = now, tick
            except (OSError, ValueError) as exc:
                log.warning("looking for changes failed: %s", type(exc).__name__)

    def close(self) -> None:
        """Let the open pages go, so that the program can stop at once. They come back by themselves."""
        for queue in self._streams:
            while queue.full():
                queue.get_nowait()
            queue.put_nowait(("bye", {}))

    def _tell(self, kind: str, data: dict[str, Any]) -> None:
        for queue in self._streams:
            if not queue.full():  # a page that does not listen asks again anyway when it comes back
                queue.put_nowait((kind, data))

    # ---------------------------------------------------------------- the page

    async def _page(self, request: Request, send: Send) -> None:
        if request.method not in ("GET", "HEAD"):
            raise Refused("Not in this way.", code="wrong_method", status=405)
        file = self.files.get(request.path)
        parts = request.path.split("/")
        if file is None and parts[1] in SCREENS and not {"..", "."} & set(parts):  # a name may have a dot in it: /people/Dr. Robin
            file = STATIC / "index.html"
        if file is None:
            raise not_found("such page")
        body = await asyncio.to_thread(file.read_bytes)
        await send({"type": "http.response.start", "status": 200, "headers": [
            *HEADERS, (b"content-type", TYPES[file.suffix].encode()), (b"content-length", str(len(body)).encode()), (b"cache-control", b"no-cache")]})
        await send({"type": "http.response.body", "body": b"" if request.method == "HEAD" else body})

    @staticmethod
    async def _send(send: Send, reply: Reply) -> None:
        body = b"" if reply.body is None else json.dumps(reply.body, ensure_ascii=False).encode()
        await send({"type": "http.response.start", "status": reply.status, "headers": [
            *HEADERS, *reply.headers, (b"content-type", b"application/json; charset=utf-8"), (b"content-length", str(len(body)).encode()), (b"cache-control", b"no-store")]})
        await send({"type": "http.response.body", "body": body})
