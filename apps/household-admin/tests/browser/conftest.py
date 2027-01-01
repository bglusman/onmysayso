"""The page in a real browser. `uv sync --package household-admin --group browser`, then `uv run playwright install chromium`.

Without Playwright or without a browser these tests are skipped and say so. With ``ADMIN_BROWSERS`` set, as in CI, whatever it names has to
be there: nothing is skipped. After a failure there is a trace in ``ADMIN_BROWSER_TRACES`` (or in the test's temporary folder):
`uv run playwright show-trace <file>`."""

from __future__ import annotations

import errno
import os
import re
import socket
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
ASKED = [b for b in os.environ.get("ADMIN_BROWSERS", "").split(",") if b]
SLOW = float(os.environ.get("ADMIN_BROWSER_SLOW", "1"))  # so many times slower than this machine is; Chromium alone can do that
EVERY = ("chromium", "firefox", "webkit")

try:
    import playwright.sync_api as pw
except ModuleNotFoundError:
    if ASKED:
        raise
    pw = None  # type: ignore[assignment]


class _NotHere(pytest.File):
    """A file of these tests on a computer without Playwright: one test that says why it did not run."""

    def collect(self) -> Iterator[pytest.Item]:
        yield _Skipped.from_parent(self, name="in_a_browser")


class _Skipped(pytest.Item):
    def runtest(self) -> None:
        pytest.skip("Playwright is not installed: uv sync --package household-admin --group browser")


def pytest_pycollect_makemodule(module_path: Path, parent: pytest.Collector) -> pytest.File | None:
    return _NotHere.from_parent(parent, path=module_path) if pw is None and module_path.parent == Path(__file__).parent else None


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "everywhere: in every browser that is asked for or installed, and not only in Chromium.")
    config.addinivalue_line("markers", "no_trace: do not record Playwright traces (for tests that display or send tokens, one-time codes or keys).")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Only what is asked for: a run for the other browsers leaves out what is tried in Chromium alone."""
    here = Path(__file__).parent
    for item in items:
        if here in item.path.parents:
            # OPEN keeps one browser process per folder; keep these tests on one worker under --dist loadgroup.
            item.add_marker(pytest.mark.xdist_group("admin-browser"))
    def in_another(item: pytest.Item) -> bool:
        ids = getattr(getattr(item, "callspec", None), "id", "").split("-")
        return bool(ASKED) and here in item.path.parents and ids[0] in EVERY and ids[0] not in ASKED
    if out := [i for i in items if in_another(i)]:
        config.hook.pytest_deselected(items=out)
        items[:] = [i for i in items if i not in out]


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "kind" in metafunc.fixturenames:
        every = [b for b in EVERY if not ASKED or b in ASKED]
        metafunc.parametrize("kind", every if metafunc.definition.get_closest_marker("everywhere") else ["chromium"], scope="package")


class _Browsers:
    """One browser for all tests after each other. Playwright keeps a loop in this thread while it runs, and tests elsewhere start one of their
    own: so it ends with the last test of this folder, and not with the last of the run as a fixture would."""

    driver: Any = None
    kind, opened = "", None

    def get(self, kind: str) -> Any:
        if self.kind != kind:
            self.close()
            pw.expect.set_options(timeout=20000)  # a wait ends as soon as it is so: this long only where much else is going on
            self.driver = self.driver or pw.sync_playwright().start()
            self.opened, self.kind = getattr(self.driver, kind).launch(), kind
        return self.opened

    def close(self) -> None:
        opened, self.opened, self.kind = self.opened, None, ""
        if opened is not None:
            opened.close()

    def stop(self) -> None:
        self.close()
        driver, self.driver = self.driver, None
        if driver is not None:
            driver.stop()


OPEN = _Browsers()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item: pytest.Item, nextitem: pytest.Item | None) -> Iterator[None]:
    try:
        return (yield)
    finally:
        if nextitem is None or Path(__file__).parent not in nextitem.path.parents:
            OPEN.stop()


@pytest.fixture
def browser(kind: str) -> Any:
    try:
        return OPEN.get(kind)
    except pw.Error as exc:
        if kind in ASKED or "Executable doesn't exist" not in str(exc):
            raise
        return pytest.skip(f"{kind} is not installed here: uv run playwright install {kind}")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]) -> Iterator[None]:
    report = yield
    if report.when == "call":
        item.stash[FAILED] = report.failed
    return report


FAILED = pytest.StashKey[bool]()


@pytest.fixture(autouse=True)
def only_this_machine(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The server runs in this process: whatever it wants from anywhere else is refused, and the test fails."""
    here, asked, look_up = {"127.0.0.1", "::1", "localhost", None, ""}, list[str](), socket.getaddrinfo
    connect, connect_ex = socket.socket.connect, socket.socket.connect_ex

    def look(host: Any, *a: Any, **k: Any) -> Any:
        name = host.decode() if isinstance(host, bytes) else host
        if name not in here:
            asked.append(str(name))
            raise socket.gaierror(8, "not from a test")
        return look_up(host, *a, **k)

    def refuse(address: Any) -> bool:
        if isinstance(address, tuple) and address[0] not in here:
            asked.append(str(address[0]))
            return True
        return False

    def to(self: socket.socket, address: Any) -> None:
        if refuse(address):
            raise OSError("not from a test")
        connect(self, address)

    def to_ex(self: socket.socket, address: Any) -> int:
        if refuse(address):
            return errno.EACCES
        return connect_ex(self, address)
    monkeypatch.setattr(socket, "getaddrinfo", look)
    monkeypatch.setattr(socket.socket, "connect", to)
    monkeypatch.setattr(socket.socket, "connect_ex", to_ex)
    yield
    assert asked == [], "the server wanted something from another machine"


@pytest.fixture
def houses(tmp_path: Path) -> Iterator[Callable[..., Any]]:
    from browser_rig import House
    made = list[House]()

    def make(**how: Any) -> House:
        where = tmp_path / f"house-{len(made)}"
        where.mkdir()
        made.append(House(where, **how))
        return made[-1]
    yield make
    for h in made:
        h.close()


@pytest.fixture
def house(houses: Callable[..., Any]) -> Any:
    return houses()


@pytest.fixture
def visit(browser: Any, kind: str, request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Callable[..., Any]]:
    """Somebody comes with a browser of their own. ``size``: of the window; a phone has a touch screen."""
    from browser_rig import DESKTOP, Visitor
    came = list[tuple[Visitor, bool]]()
    no_trace = request.node.get_closest_marker("no_trace") is not None

    def come(address: str, *, size: tuple[int, int] = DESKTOP, trace: bool = True, **more: Any) -> Visitor:
        phone = {"has_touch": True, **({} if kind == "firefox" else {"is_mobile": True})} if size[0] < 700 else {}
        context = browser.new_context(viewport={"width": size[0], "height": size[1]}, reduced_motion="reduce", locale="en-GB", **{**phone, **more})
        traced = trace and not no_trace
        if traced:
            context.tracing.start(screenshots=True, snapshots=True)
        visitor = Visitor(context, address)
        if SLOW > 1 and kind == "chromium":
            context.new_cdp_session(visitor.page).send("Emulation.setCPUThrottlingRate", {"rate": SLOW})
        came.append((visitor, traced))
        return visitor
    yield come
    failed = request.node.stash.get(FAILED, True)
    wrong = [w for v, _ in came for w in v.wrong]
    keep = Path(os.environ.get("ADMIN_BROWSER_TRACES") or tmp_path)
    for n, (v, traced) in enumerate(came):
        if traced:
            name = keep / f"{re.sub(r'[^a-z0-9]+', '-', request.node.name.lower())[:90]}-{n}.zip"
            v.context.tracing.stop(**({"path": name} if failed or wrong else {}))
            if failed or wrong:
                print(f"trace: {name}")
        v.context.close()
    assert failed or wrong == []
