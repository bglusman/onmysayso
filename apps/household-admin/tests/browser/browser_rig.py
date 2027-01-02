"""A made-up household on disk, the real admin server over it, and somebody in front of it with a real browser. Everything stays on 127.0.0.1."""

from __future__ import annotations

import contextlib
import importlib.util
import json
import re
import shutil
import socket
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import uvicorn
from household_admin import demo
from household_admin.auth import Auth
from household_admin.engine import Caller, Engine
from household_admin.live import STAMP_FILE, RealLive
from household_admin.operations import registry
from household_admin.pairing import Pairings
from household_admin.server import COOKIE, AdminApp
from household_admin.store import Workspace
from playwright.sync_api import APIResponse, BrowserContext, ConsoleMessage, Locator, Page, Request, Route, expect

PASSWORD = "a few made up words"
PHONE, DESKTOP = (390, 844), (1280, 900)
CODE_COMMAND = "sudo -u onmysayso-admin /opt/onmysayso-admin-venv/bin/household-admin code --folder /var/lib/onmysayso-admin --host 127.0.0.1 --port 8790"  # as it is once installed
YES = re.compile("^(Yes, allow it|Do it)$")


def household(where: Path) -> Path:
    """The made-up household of the demo, as a real folder. Every server it names is a closed door of this machine: nothing is looked up or reached."""
    folder = demo.make_folder(where)
    for file in folder.rglob("*"):
        if file.is_file():
            text = re.sub(r"(?:[a-z-]+\.invalid|api\.example\.com)(:\d+)?", "127.0.0.1:1", file.read_text())
            file.write_text(re.sub(r'host = "[a-z.-]*(?:invalid|127\.0\.0\.1:1)"\nport = \d+', 'host = "127.0.0.1"\nport = 1', text))
    doc = json.loads((folder / "household.json").read_text())
    doc["state_dir"] = str(folder / "state")
    (folder / "household.json").write_text(json.dumps(doc, indent=2))
    return folder


def _apply_program() -> Any:
    """`onmysayso-admin-apply`, as it is installed beside the core."""
    found = importlib.util.spec_from_file_location("onmysayso_admin_apply", Path(__file__).parents[4] / "deploy/household-admin/onmysayso-admin-apply.py")
    assert found and found.loader
    program = importlib.util.module_from_spec(found)
    found.loader.exec_module(program)
    return program


def closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class Clock:
    """The time of this machine, and as much later as a test says."""

    later = 0.0

    def __call__(self) -> float:
        return time.time() + self.later


class Line:
    """The line between the browser and the server. It can be cut, and it can swallow the answer to a yes."""

    def __init__(self, to: int) -> None:
        self.to, self.up, self.swallow, self.swallowed = to, True, "", threading.Event()
        self.open = set[socket.socket]()
        self._lock = threading.Lock()
        self._door = socket.create_server(("127.0.0.1", 0))
        self.port = int(self._door.getsockname()[1])
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self) -> None:
        with contextlib.suppress(OSError):  # the door is closed at the end
            while True:
                here, _ = self._door.accept()
                if not self.up:
                    here.close()
                    continue
                there = socket.create_connection(("127.0.0.1", self.to))
                with self._lock:
                    self.open |= {here, there}
                quiet = threading.Event()  # this connection says nothing more to the browser
                threading.Thread(target=self._carry, args=(here, there, quiet, True), daemon=True).start()
                threading.Thread(target=self._carry, args=(there, here, quiet, False), daemon=True).start()

    def _carry(self, a: socket.socket, b: socket.socket, quiet: threading.Event, asks: bool) -> None:
        tail, answer = b"", b"HTTP/1.1 200"
        with contextlib.suppress(OSError):
            while data := a.recv(65536):
                seen = tail + data
                if asks and self.swallow:
                    wanted = self.swallow.encode()
                    if wanted in seen:
                        self.swallow = ""
                        quiet.set()
                        tail = b""
                    else:
                        tail = seen[-(len(wanted) - 1):] if len(wanted) > 1 else b""
                if asks or not quiet.is_set():
                    b.sendall(data)
                elif answer in seen:  # it was done, and nobody hears of it
                    self.cut()
                    self.swallowed.set()
                    tail = b""
                else:
                    tail = seen[-(len(answer) - 1):]
        for s in (a, b):
            with contextlib.suppress(OSError):
                s.shutdown(socket.SHUT_RDWR)
            s.close()

    def cut(self) -> None:
        self.up = False
        with self._lock:
            gone, self.open = self.open, set()
        for s in gone:
            with contextlib.suppress(OSError):
                s.shutdown(socket.SHUT_RDWR)

    def close(self) -> None:
        self.cut()
        self._door.close()


class House:
    """The real app with the real settings store on a real port. ``played``: with the satellites, requests and devices of the demo, at a time
    that stands still, so that every screen has something on it and none changes by itself."""

    def __init__(self, where: Path, *, played: bool = False) -> None:
        # In a thread of its own, as everything of the server is: the check by the core starts a loop, and the browser's driver has one in this.
        with ThreadPoolExecutor(1) as other:
            other.submit(self._build, where, played).result()

    def _build(self, where: Path, played: bool) -> None:
        self.folder, self.clock = household(where), Clock()
        self.ws = Workspace(self.folder, environ={})
        self.auth = Auth(self.ws.admin, clock=self.clock, device_digests=lambda: [str(d["token_sha256"]) for d in self.doc["devices"]])
        self.etc = where / "etc"  # what the core runs with
        self.etc.mkdir()
        self.core_started: tuple[str, int] | None = None
        self.apply()
        self.served = list[tuple[str, bool, int]]()
        begun = time.time()
        live = demo.DemoLive(self.ws, clock=lambda: begun + 100) if played else RealLive(self.ws, core=("127.0.0.1", 1), clock=self.clock, core_start=lambda: self.core_started, config_dir=str(self.etc))
        door = socket.create_server(("127.0.0.1", 0))  # kept open and handed over: a port that is only looked up may be taken, by the line first of all
        port = int(door.getsockname()[1])
        self.line = Line(port)
        self.address = f"http://127.0.0.1:{self.line.port}"
        self.engine = Engine(self.ws, live, self.auth, Pairings(self.clock), registry, self.clock, page_address=self.address, core_url="ws://127.0.0.1:1/ws")
        self.server = uvicorn.Server(uvicorn.Config(self._noted(AdminApp(self.engine, frozenset({self.address}), code_command=CODE_COMMAND)), host="127.0.0.1", port=port, log_level="info", lifespan="off", timeout_graceful_shutdown=1))
        self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [door]}, daemon=True)
        self.thread.start()
        wait_for(lambda: self.server.started, "the server")

    def apply(self, *, restarted: bool = True) -> None:
        """What `sudo onmysayso-admin-apply` leaves behind: the settings of the core, and the stamp, made by the program itself. ``restarted``:
        and then the core is started again."""
        text = self.ws.household_path.read_text()
        (self.etc / "household.json").write_text(text)
        policies = {p.relative_to(self.folder / "policies").as_posix(): p.read_bytes() for p in (self.folder / "policies").rglob("*.lua")}
        satellites = {p.name: p.read_bytes() for p in (self.folder / "satellites").glob("*.toml")}
        secrets = self.ws.secrets_path.read_bytes()
        stamp = _apply_program()._stamp_for(json.loads(text), policies, satellites, secrets, secrets, hh_stat=(self.etc / "household.json").lstat())
        self.applied = getattr(self, "applied", 0) + 1000
        (self.etc / STAMP_FILE).write_text(json.dumps({**stamp, "boot_id": "made-up", "monotonic_us": self.applied}))
        for marks in ("deleted-keys.json", "deleted-files.json"):
            (self.ws.admin / marks).unlink(missing_ok=True)
        if restarted:
            self.core_started = ("made-up", self.applied + 1)

    def _noted(self, app: AdminApp) -> Any:
        """The app, and beside it what was asked of it: the address, whether the cookie came along, and the status."""
        async def noted(scope: Any, receive: Any, send: Any) -> None:
            async def told(event: Any) -> None:
                if event["type"] == "http.response.start":
                    self.served.append((scope["path"], COOKIE in str(dict(scope["headers"]).get(b"cookie", b"")), event["status"]))
                await send(event)
            await app(scope, receive, told)
        return noted

    def close(self) -> None:
        self.server.should_exit = True
        self.line.close()
        self.thread.join(10)
        shutil.rmtree(self.folder, ignore_errors=True)

    @property
    def doc(self) -> dict[str, Any]:
        return json.loads((self.folder / "household.json").read_text())

    def files(self) -> dict[str, Any]:
        """Every settings file as it is on the disk. JSON by what it says, so that an undo may set its spaces anew."""
        out = {}
        for p in sorted(self.folder.rglob("*")):
            at = p.relative_to(self.folder)
            if p.is_file() and not {"admin", "state"} & set(at.parts):
                out[str(at)] = json.loads(p.read_text()) if p.suffix == ".json" else p.read_text()
        return out

    def person(self, name: str) -> dict[str, Any] | None:
        return next((p for p in self.ask("people.list")["people"] if p["name"] == name), None)

    def ask(self, name: str, /, **args: Any) -> Any:
        """What the server says, asked past the browser."""
        return self._call(name, args).result

    def elsewhere(self, name: str, /, **args: Any) -> None:
        """The owner changes something on another device."""
        answer = self._call(name, args)
        if answer.status == "ask":
            assert answer.question
            self._call(name, args, confirm=answer.question["number"])

    def _call(self, name: str, args: dict[str, Any], **more: str) -> Any:
        """In a thread of its own, as the server does it: the browser's driver has a loop in this one."""
        with ThreadPoolExecutor(1) as other:
            return other.submit(self.engine.call, name, args, Caller("page:elsewhere", "you, on another device", owner=True), **more).result()

    def key(self) -> str:
        """The cookie of somebody who signed in."""
        if self.auth.is_set_up:
            return self.auth.sign_in(PASSWORD, "127.0.0.1", "")[0]
        return self.auth.set_up(self.auth.setup_code, PASSWORD, "127.0.0.1")[0]


def wait_for(true: Callable[[], Any], what: str, seconds: float = 15) -> Any:
    """Look until it is so: no longer than it takes."""
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        if got := true():
            return got
        time.sleep(0.02)
    raise AssertionError(f"never: {what}")


class Visitor:
    """Somebody with a browser. Whatever the page does wrong on the way is written down: a script error, a word to anywhere else."""

    def __init__(self, context: BrowserContext, address: str) -> None:
        self.context, self.address = context, address
        self.wrong: list[str] = []
        self.asked: list[tuple[str, str]] = []
        self.yeses = 0  # how often a yes was sent
        context.on("request", self._request)
        context.on("weberror", lambda e: self.wrong.append(f"script error: {e.error}"))
        context.on("console", self._said)
        self.page: Page = context.new_page()
        self.page.set_default_timeout(15000)

    def _request(self, r: Request) -> None:
        self.yeses += '"confirm"' in (r.post_data or "")
        self.asked.append((r.method, r.url.removeprefix(self.address).partition("?")[0]))
        if not r.url.startswith((f"{self.address}/", "blob:", "data:")):
            self.wrong.append(f"a request to somewhere else: {r.url}")

    def _said(self, m: ConsoleMessage) -> None:
        # A browser itself notes every answer of 400 or more, and a line that is cut; that is no fault of the script.
        if m.type == "error" and not re.search(r"Failed to load resource|ERR_|NetworkError|can.t establish a connection|interrupted while the page|access control checks|Could not connect|network connection was lost", m.text):
            self.wrong.append(f"console: {m.text}")

    # ---- what somebody does

    def come(self, path: str = "/", key: str = "") -> Visitor:
        if key:
            self.context.add_cookies([{"name": COOKIE, "value": key, "url": self.address, "httpOnly": True, "sameSite": "Strict"}])
        self.page.goto(self.address + path)
        return self.here(path) if key else self

    def go(self, path: str) -> Visitor:
        """Another screen, without loading the page anew."""
        self.page.evaluate("(to) => window.SaySoPage.go(to)", path)
        return self.here(path)

    def here(self, path: str) -> Visitor:
        self.page.wait_for_function("(to) => location.pathname === to && document.querySelector('main h1') && !document.querySelector('.loading')", arg=path.partition("?")[0])
        return self

    def button(self, words: str | re.Pattern[str], *, exact: bool = True) -> Locator:
        return self.page.get_by_role("button", name=words, exact=exact)

    def key(self, name: str) -> Locator:
        return self.page.locator(f'[data-key="{name}"]')

    @property
    def sheet(self) -> Locator:
        return self.page.locator("dialog[open]")

    @property
    def yes(self) -> Locator:
        return self.sheet.get_by_role("button", name=YES)

    def agree(self) -> None:
        """Say yes, as soon as a yes counts, and wait until it is done."""
        expect(self.yes).to_be_enabled()
        with self.page.expect_response(lambda r: '"confirm"' in (r.request.post_data or "")) as answer:
            self.yes.click()
        assert answer.value.ok, answer.value.text()
        expect(self.yes).to_have_count(0)

    def until(self, true: Callable[[], Any], what: str, seconds: float = 15) -> Any:
        """``wait_for``, while the browser goes on telling what happens."""
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            if got := true():
                return got
            self.page.wait_for_timeout(20)
        raise AssertionError(f"never: {what}")

    def leave(self) -> None:
        self.sheet.get_by_role("button", name="Leave it").click()
        expect(self.sheet).to_have_count(0)

    def told(self, words: str | re.Pattern[str]) -> None:
        expect(self.page.locator("#toasts")).to_contain_text(words)

    def twice(self, target: Locator, gap: int, *, touch: bool = True) -> None:
        """Two presses at one place, as a finger or a mouse does it, wherever the second then lands."""
        target.scroll_into_view_if_needed()
        box = target.bounding_box()
        assert box
        x, y = box["x"] + min(60, box["width"] / 2), box["y"] + box["height"] / 2
        press = self.page.touchscreen.tap if touch else self.page.mouse.click
        press(x, y)
        self.page.wait_for_timeout(gap)  # not a wait for the page: this is how fast somebody taps
        press(x, y)

    def fine(self) -> None:
        assert self.wrong == []


@contextlib.contextmanager
def broken(page: Page, pattern: str) -> Iterator[None]:
    """Requests to this address never arrive."""
    def drop(route: Route) -> None:
        route.abort()
    page.route(pattern, drop)
    yield
    page.unroute(pattern, drop)


def body(answer: APIResponse) -> Any:
    return json.loads(answer.text())


SITE = Path(__file__).parents[4] / "site"
SITE_AT = "http://site.invalid/"


def serve_site(context: BrowserContext) -> None:
    """The website's folder as it is published, and nothing else: no request leaves this machine."""
    def serve(route: Any) -> None:
        url = route.request.url
        file = SITE / (url.removeprefix(SITE_AT).partition("?")[0].partition("#")[0] or "index.html")
        if url.startswith(SITE_AT) and file.is_file():
            route.fulfill(path=file)
        else:
            route.abort()
    context.route("**/*", serve)
