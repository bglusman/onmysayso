"""Checks of the page's JavaScript with Node, when Node is installed (CI has it): it parses, and the sound of a reply that was
talked over stays silent (the page is run against a made-up document and audio device)."""

import json
import shutil
import subprocess

import pytest
from web_client.server import STATIC

node = shutil.which("node")


@pytest.mark.skipif(node is None, reason="node is not installed")
@pytest.mark.parametrize("name", ["app.js", "worklet.js"])
def test_page_javascript_parses(name):
    r = subprocess.run([node, "--check", str(STATIC / name)], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr[-500:]


@pytest.mark.skipif(node is None, reason="node is not installed")
def test_seeded_syntax_error_is_caught(tmp_path):
    bad = tmp_path / "bad.js"
    bad.write_text("function (")
    assert subprocess.run([node, "--check", str(bad)], capture_output=True, timeout=30).returncode != 0


BARGE_IN = r"""
const fs = require('fs'), vm = require('vm');
const el = () => ({ classList: { add() {}, remove() {}, contains() { return false; } }, setAttribute() {}, addEventListener() {},
  append() {}, scrollIntoView() {}, dataset: {}, value: 'normal' });
const els = {};
let started = 0;
const audio = { state: 'running', currentTime: 0, destination: {},
  createBuffer: (c, n, r) => ({ getChannelData: () => new Float32Array(n), duration: n / r }),
  createBufferSource: () => ({ connect() {}, start() { started++; }, stop() {} }) };
const sandbox = { document: { getElementById: (i) => els[i] || (els[i] = el()), createElement: el },
  window: { isSecureContext: true, addEventListener() {}, AudioContext: function () { return audio; } },
  localStorage: { getItem: () => null }, WebSocket: { OPEN: 1 }, setTimeout: () => 0, clearTimeout() {}, console,
  report: (x) => process.stdout.write(JSON.stringify(x)), count: () => started };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8') + `
;st.ready = true; st.ws = { readyState: 1, send() {} }; st.mic = { track: {}, node: { port: { postMessage() {} } } };
const announce = (id) => onJson(JSON.stringify({ type: 'reply.audio', turn_id: id, sample_rate: 16000 }));
const frame = () => { const before = count(); playPcm(new ArrayBuffer(320)); return count() - before; };
unlockAudio();
st.turn = { id: 'old', input: 'audio', capturing: false };
announce('old');
const played = frame();
pttStart();
const after = frame();
announce('old');
const late = frame();
const now = st.turn.id;
announce(now);
report({ played, after, late, next: frame() });
`, sandbox);
"""


@pytest.mark.skipif(node is None, reason="node is not installed")
def test_a_reply_talked_over_stays_silent_and_the_next_one_is_heard():
    r = subprocess.run([node, "-e", BARGE_IN, str(STATIC / "app.js")], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr[-800:]
    assert json.loads(r.stdout) == {"played": 1, "after": 0, "late": 0, "next": 1}


NOTIFY_WHILE_HELD = BARGE_IN.split("vm.createContext(sandbox);")[0] + r"""
audio.createOscillator = () => ({ frequency: {}, connect() {}, start() { started++; }, stop() {} });
audio.createGain = () => ({ gain: {}, connect() {} });
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8') + `
;st.ready = true; st.ws = { readyState: 1, send() {} }; st.mic = { track: {}, node: { port: { postMessage() {} } } };
unlockAudio();
const sounds = (kind) => { const b = count(); onJson(JSON.stringify({ type: 'notify', kind, notify_id: 'n', text: 'x' })); return count() - b; };
const idle = sounds('announcement');
pttStart();
const held = { announcement: sounds('announcement'), reminder: sounds('reminder'), timer: sounds('timer'), alarm: sounds('alarm') };
const b = count();
pttStop(false);
report({ idle, held, released: count() - b });
`, sandbox);
"""


@pytest.mark.skipif(node is None, reason="node is not installed")
def test_an_announcement_makes_no_sound_while_the_button_is_held():
    r = subprocess.run([node, "-e", NOTIFY_WHILE_HELD, str(STATIC / "app.js")], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr[-800:]
    assert json.loads(r.stdout) == {"idle": 1, "held": {"announcement": 0, "reminder": 0, "timer": 1, "alarm": 1}, "released": 1}
