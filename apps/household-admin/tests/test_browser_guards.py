"""Unit checks for the browser-test helpers, guards, and api.js recovery logic that run without Playwright or loopback sockets."""

from __future__ import annotations

import ast
import errno
import importlib.util
import json
import shutil
import socket
import subprocess
import sys
import threading
import types
from pathlib import Path
from typing import Any

import pytest

STATIC = Path(__file__).parent.parent / "src" / "household_admin" / "static"
BROWSER = Path(__file__).parent / "browser"
NODE = shutil.which("node")


@pytest.fixture(autouse=True)
def _own_search_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """The files of the browser tests put their folder in front of it when they are loaded."""
    monkeypatch.setattr(sys, "path", list(sys.path))


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _stub_playwright(monkeypatch: pytest.MonkeyPatch) -> None:
    pw = types.ModuleType("playwright")
    sync = types.ModuleType("playwright.sync_api")
    for attr in ("APIResponse", "BrowserContext", "ConsoleMessage", "Locator", "Page", "Request", "Route", "expect"):
        setattr(sync, attr, object)
    monkeypatch.setitem(sys.modules, "playwright", pw)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", sync)


def _step_js(path: Path) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "STEP" for t in node.targets):
            return str(ast.literal_eval(node.value))
    raise AssertionError(f"STEP not found in {path}")


class _FakeSocket:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = list(chunks)
        self.sent = bytearray()
        self.closed = False

    def recv(self, _size: int) -> bytes:
        return self._chunks.pop(0) if self._chunks else b""

    def sendall(self, data: bytes) -> None:
        self.sent.extend(data)

    def shutdown(self, _how: int) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def test_only_this_machine_blocks_connect_and_connect_ex(monkeypatch: pytest.MonkeyPatch) -> None:
    conftest = _load_module("browser_conftest_net", BROWSER / "conftest.py")
    gen = conftest.only_this_machine.__wrapped__(monkeypatch)
    next(gen)
    sock = socket.socket()
    try:
        assert sock.connect_ex(("198.51.100.1", 80)) == errno.EACCES
        with pytest.raises(OSError, match="not from a test"):
            sock.connect(("198.51.100.2", 80))
    finally:
        sock.close()
    with pytest.raises(AssertionError, match="another machine"):
        next(gen)


def test_line_carry_detects_split_request_and_response_markers(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_playwright(monkeypatch)
    sys.path.insert(0, str(BROWSER))
    try:
        rig = _load_module("browser_rig_under_test", BROWSER / "browser_rig.py")
    finally:
        sys.path.remove(str(BROWSER))
    line = object.__new__(rig.Line)
    line.swallow = '"confirm"'
    line.swallowed = threading.Event()
    cuts: list[bool] = []
    line.cut = lambda: cuts.append(True)  # type: ignore[method-assign]

    quiet = threading.Event()
    req_in = _FakeSocket([b'POST /api {"con', b'firm":"abc"}'])
    req_out = _FakeSocket([])
    line._carry(req_in, req_out, quiet, True)
    assert quiet.is_set()
    assert line.swallow == ""
    assert bytes(req_out.sent) == b'POST /api {"confirm":"abc"}'

    resp_in = _FakeSocket([b"HTTP/1.", b"1 200 OK\r\n\r\n{}"])
    resp_out = _FakeSocket([])
    line._carry(resp_in, resp_out, quiet, False)
    assert line.swallowed.is_set()
    assert cuts == [True]
    assert bytes(resp_out.sent) == b""


def test_visit_skips_tracing_when_marked_no_trace(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _stub_playwright(monkeypatch)
    conftest = _load_module("browser_conftest_trace", BROWSER / "conftest.py")
    events: list[tuple[str, Any]] = []

    class FakeTracing:
        def start(self, **kw: Any) -> None:
            events.append(("start", kw))

        def stop(self, **kw: Any) -> None:
            events.append(("stop", kw))

    class FakePage:
        def set_default_timeout(self, _ms: int) -> None:
            pass

    class FakeContext:
        tracing = FakeTracing()

        def on(self, _event: str, _fn: Any) -> None:
            pass

        def new_page(self) -> FakePage:
            return FakePage()

        def close(self) -> None:
            events.append(("close", None))

    class FakeBrowser:
        def new_context(self, **_kw: Any) -> FakeContext:
            return FakeContext()

    for marked in (True, False):
        events.clear()
        node = types.SimpleNamespace(
            name="test_sample",
            stash={conftest.FAILED: True},
            get_closest_marker=lambda name, m=marked: object() if m and name == "no_trace" else None,
        )
        gen = conftest.visit.__wrapped__(FakeBrowser(), "chromium", types.SimpleNamespace(node=node), tmp_path)
        come = next(gen)
        come("http://127.0.0.1:9999")
        next(gen, None)
        if marked:
            assert events == [("close", None)]
        else:
            assert [e[0] for e in events] == ["start", "stop", "close"]


@pytest.mark.skipif(NODE is None, reason="node is not installed")
@pytest.mark.parametrize(
    ("outline", "bg", "expected"),
    [
        ("rgba(0, 0, 0, 0)", "rgb(255, 255, 255)", False),
        ("rgba(0, 0, 0, 0.1)", "rgb(255, 255, 255)", False),
        ("rgba(255, 255, 255, 0)", "rgb(0, 0, 0)", False),
        ("rgba(0, 0, 0, 0.5)", "rgb(255, 255, 255)", True),
        ("rgb(0, 0, 0)", "rgb(255, 255, 255)", True),
    ],
)
def test_focus_ring_audit_checks_outline_alpha(outline: str, bg: str, expected: bool) -> None:
    step = _step_js(BROWSER / "test_for_everybody.py")
    script = f"""
const el = {{
  tagName: "BUTTON", dataset: {{}}, textContent: "Go", parentElement: null,
  closest: () => null, getAttribute: () => null, contains: (x) => x === el,
  getBoundingClientRect: () => ({{ left: 0, top: 0, width: 100, height: 40 }}),
}};
const parent = {{ parentElement: null, backgroundColor: {json.dumps(bg)} }};
el.parentElement = parent;
globalThis.document = {{ activeElement: el, body: {{}}, documentElement: {{}}, elementFromPoint: () => el }};
globalThis.getComputedStyle = (node) => node === el
  ? {{ outlineStyle: "solid", outlineWidth: "3px", outlineColor: {json.dumps(outline)}, outlineOffset: "2px", backgroundColor: "rgba(0, 0, 0, 0)" }}
  : {{ backgroundColor: node.backgroundColor }};
const out = ({step})();
process.stdout.write(JSON.stringify(out));
"""
    done = subprocess.run([NODE or "node", "-e", script], capture_output=True, text=True, timeout=15, check=False)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["ring"] is expected


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_api_keeps_offline_warning_during_recovery_debounce() -> None:
    api_url = (STATIC / "api.js").as_uri()
    script = f"""
let now = 10000, fail = false, offlineStates = [], backs = 0, poll = null;
globalThis.performance = {{ now: () => now }};
globalThis.document = {{ visibilityState: "visible", addEventListener() {{}}, removeEventListener() {{}} }};
globalThis.window = {{ addEventListener() {{}}, removeEventListener() {{}} }};
globalThis.setInterval = (fn) => {{ poll = fn; return 1; }};
globalThis.clearInterval = () => {{ poll = null; }};
globalThis.EventSource = class extends EventTarget {{
  static CLOSED = 2;
  constructor() {{ super(); EventSource.last = this; }}
  close() {{}}
}};
globalThis.fetch = async () => {{
  if (fail) throw new TypeError("offline");
  return {{ ok: true, json: async () => ({{ csrf: "x" }}) }};
}};
const api = await import({json.dumps(api_url)});
api.onTrouble({{ offline: (v) => offlineStates.push(v), back: () => {{ backs++; }}, signedOut: () => {{}} }});
api.listen({{ change() {{}}, beat() {{}}, bye() {{}} }});

// First failure and recovery sets drawn = 10000.
fail = true;
await api.session().catch(() => {{}});
fail = false;
await api.session();
const afterFirst = {{ offline: offlineStates.at(-1), backs }};

// Failure immediately after recovery, followed by a success inside the debounce window.
now = 10100;
fail = true;
await api.session().catch(() => {{}});
fail = false;
now = 10200;
await api.session();
const during = {{ offline: offlineStates.at(-1), backs, polling: Boolean(poll) }};

// After debounce expires, polling clears offline warning and calls back().
now = 13200;
await poll();
await new Promise((r) => setTimeout(r, 0));
const after = {{ offline: offlineStates.at(-1), backs, polling: Boolean(poll) }};

process.stdout.write(JSON.stringify({{ afterFirst, during, after }}));
"""
    done = subprocess.run([NODE or "node", "--input-type=module", "-e", script], capture_output=True, text=True, timeout=15, check=False)
    assert done.returncode == 0, done.stderr
    got = json.loads(done.stdout)
    assert got["afterFirst"] == {"offline": False, "backs": 1}
    assert got["during"] == {"offline": True, "backs": 1, "polling": True}
    assert got["after"] == {"offline": False, "backs": 2, "polling": False}


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_density_defaults_to_compact_on_phone_and_keeps_choice() -> None:
    ui_url = (STATIC / "ui.js").as_uri()
    script = f"""
const run = async (saved, matchesDesktop, throwStorage = false) => {{
  const store = new Map(saved ? [["sayso-density", saved]] : []);
  const dataset = {{}};
  globalThis.localStorage = {{
    getItem: (k) => {{ if (throwStorage) throw new Error("blocked"); return store.get(k) ?? null; }},
    setItem: (k, v) => {{ if (throwStorage) throw new Error("blocked"); store.set(k, v); }},
  }};
  globalThis.matchMedia = () => ({{ matches: matchesDesktop, addEventListener() {{}} }});
  const makeEl = (tag) => {{
    const attrs = {{}};
    const kids = [];
    const handlers = {{}};
    return {{
      tagName: tag.toUpperCase(), attrs, kids, dataset: {{}},
      setAttribute(k, v) {{ attrs[k] = String(v); }},
      getAttribute(k) {{ return attrs[k] ?? null; }},
      removeAttribute(k) {{ delete attrs[k]; }},
      addEventListener(k, fn) {{ handlers[k] = fn; }},
      append(...nodes) {{ kids.push(...nodes); }},
      click() {{ handlers.click?.({{ currentTarget: this }}); }},
      querySelectorAll(sel) {{
        const out = [];
        const walk = (n) => {{
          if (!n || typeof n !== "object") return;
          if (sel === "[data-density-choice]" && n.attrs?.["data-density-choice"]) out.push(n);
          for (const c of n.kids || []) walk(c);
        }};
        walk(this);
        return out;
      }},
      querySelector() {{ return null; }},
    }};
  }};
  globalThis.document = {{
    documentElement: {{ dataset }},
    body: makeEl("body"),
    createElement: makeEl,
    createElementNS: (_ns, t) => makeEl(t),
    querySelectorAll: () => [],
    querySelector: () => null,
  }};
  const ui = await import({json.dumps(ui_url)} + "?t=" + Math.random());
  const initial = ui.density();
  ui.useDensity();
  const applied = dataset.density;
  const sw = ui.densitySwitch();
  const buttons = sw.querySelectorAll("[data-density-choice]");
  const initialPressed = buttons.map((b) => [b.attrs["data-density-choice"], b.attrs["aria-pressed"]]);
  // Switching to Roomy updates dataset and saves in localStorage.
  if (!saved && !matchesDesktop && !throwStorage) {{
    buttons.find((b) => b.attrs["data-density-choice"] === "roomy").click();
  }}
  return {{ initial, applied, initialPressed, afterClick: dataset.density, stored: store.get("sayso-density") ?? null }};
}};
const phoneFresh = await run(null, false);
const phoneRoomy = await run("roomy", false);
const phoneCompact = await run("compact", false);
const phonePrivate = await run(null, false, true);
const desktopFresh = await run(null, true);
const desktopRoomy = await run("roomy", true);
process.stdout.write(JSON.stringify({{ phoneFresh, phoneRoomy, phoneCompact, phonePrivate, desktopFresh, desktopRoomy }}));
"""
    done = subprocess.run([NODE or "node", "--input-type=module", "-e", script], capture_output=True, text=True, timeout=15, check=False)
    assert done.returncode == 0, done.stderr
    got = json.loads(done.stdout)
    assert got["phoneFresh"]["initial"] == "compact"
    assert got["phoneFresh"]["applied"] == "compact"
    assert got["phoneFresh"]["initialPressed"] == [["roomy", "false"], ["compact", "true"]]
    assert got["phoneFresh"]["afterClick"] == "roomy"
    assert got["phoneFresh"]["stored"] == "roomy"
    assert got["phoneRoomy"]["initial"] == "roomy" and got["phoneRoomy"]["applied"] == "roomy"
    assert got["phoneCompact"]["initial"] == "compact" and got["phoneCompact"]["applied"] == "compact"
    assert got["phonePrivate"]["initial"] == "compact" and got["phonePrivate"]["applied"] == "compact"
    assert got["desktopFresh"]["initial"] == "compact" and got["desktopFresh"]["applied"] == "compact"
    assert got["desktopRoomy"]["initial"] == "roomy" and got["desktopRoomy"]["applied"] == "roomy"


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_models_speech_dialog_explains_remote_satellites_without_local_files() -> None:
    models_url = (STATIC / "screens" / "models.js").as_uri()
    script = f"""
const makeEl = (tag) => {{
  const attrs = {{}};
  const kids = [];
  const handlers = {{}};
  const el = {{
    tagName: tag.toUpperCase(), attrs, kids, dataset: {{}},
    setAttribute(k, v) {{ attrs[k] = String(v); }},
    getAttribute(k) {{ return attrs[k] ?? null; }},
    removeAttribute(k) {{ delete attrs[k]; }},
    addEventListener(k, fn) {{ handlers[k] = fn; }},
    append(...nodes) {{ kids.push(...nodes); }},
    click() {{ handlers.click?.({{ currentTarget: el }}); }},
    focus() {{}},
    showModal() {{ opened.push(el); }},
    close() {{}},
    remove() {{}},
    querySelector(sel) {{
      return sel === "h2" ? makeEl("h2") : null;
    }},
    querySelectorAll() {{ return []; }},
  }};
  return el;
}};
const opened = [];
globalThis.window = {{ addEventListener() {{}}, removeEventListener() {{}} }};
globalThis.localStorage = {{ getItem: () => null, setItem() {{}} }};
globalThis.matchMedia = () => ({{ matches: false, addEventListener() {{}} }});
globalThis.document = {{
  documentElement: {{ dataset: {{}} }},
  activeElement: null,
  body: makeEl("body"),
  createElement: makeEl,
  createElementNS: (_ns, t) => makeEl(t),
  addEventListener() {{}},
  querySelector: () => null,
  querySelectorAll: () => [],
  getElementById: () => makeEl("div"),
}};
const textOf = (n) => (typeof n === "string" || typeof n === "number") ? String(n) : (n?.kids || []).map(textOf).join(" ");
const findButton = (n, key) => {{
  if (!n || typeof n !== "object") return null;
  if (n.attrs?.["data-key"] === key) return n;
  for (const c of n.kids || []) {{ const hit = findButton(c, key); if (hit) return hit; }}
  return null;
}};
const models = await import({json.dumps(models_url)});
const data = {{
  slots: [
    {{ id: "hearing", title: "Speech to text", what: "Turns what it hears into words.", on: false, address: "", model: "", key_name: "", key: "none", outside: false, state: "unknown", says: "Each satellite brings its own speech to text, and this page does not see those settings. Listed: Kitchen, Living room.", next: "Check the settings file on each satellite." }},
    {{ id: "speaking", title: "Voice", what: "Says the answers aloud.", on: false, address: "", model: "", key_name: "", key: "none", outside: false, state: "unknown", says: "Each satellite brings its own voice, and this page does not see those settings. Listed: Kitchen, Living room.", next: "Check the settings file on each satellite." }},
  ],
  keys: [],
  decision: "off",
  practice: false,
  speech: [],
}};
const tree = models.view(data);
const root = makeEl("main");
root.append(...tree);
const rowText = textOf(root);
const hasTryHearing = Boolean(findButton(root, "test hearing"));
findButton(root, "edit hearing").click();
findButton(root, "edit speaking").click();
const dialogs = opened.map(textOf);
process.stdout.write(JSON.stringify({{ rowText, hasTryHearing, dialogs }}));
"""
    done = subprocess.run([NODE or "node", "--input-type=module", "-e", script], capture_output=True, text=True, timeout=15, check=False)
    assert done.returncode == 0, done.stderr
    got = json.loads(done.stdout)
    assert not got["hasTryHearing"]
    assert "Not checked" in got["rowText"]
    assert "nowhere yet" not in got["rowText"]
    assert "At home" not in got["rowText"] and "Online" not in got["rowText"]
    for dialog_text in got["dialogs"]:
        assert "Kitchen" in dialog_text and "Living room" in dialog_text
        assert "does not see those settings" in dialog_text
        assert "There is no satellite with settings in this folder yet." not in dialog_text
        assert "none" not in dialog_text.lower() and "not set" not in dialog_text.lower()
