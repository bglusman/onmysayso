// Push-to-talk and chat page for the client protocol (docs/interfaces/client-protocol.md, version 1).
// No build step, no external requests. The device token goes only into the hello message: never into a URL,
// the DOM, the console or an error line. All text from the server is shown with textContent, never as HTML.
'use strict';

const PROTOCOL = 1;
const MAX_TURN_MS = 55000;               // stay under the server's 60 s audio limit
const MODE_LABEL = { normal: 'Normal', private: 'Private', off_the_record: 'Off the record' };
const $ = (id) => document.getElementById(id);

const st = {
  ws: null, ready: false, pairing: null,
  ctx: null, unlocked: false, mic: null,
  turn: null,                            // { id, input, capturing, dropFrames }
  bubbles: new Map(),                    // `${kind}:${turnId}` -> element
  audio: null, carry: null, nextTime: 0, sources: new Set(),
  stream: null, streamId: null, streamVol: 1, streamReportAt: 0,
  n: 0, maxTimer: null,
};

// ------------------------------------------------------------------------------------------ small helpers
const newTurnId = () => `t-${Date.now().toString(36)}-${(st.n++).toString(36)}`;

function setStatus(text) { $('status').textContent = text; }

function addBubble(kind, text, turnId, ghost) {
  const li = document.createElement('li');
  li.className = `bubble ${kind}${ghost ? ' ghost' : ''}`;
  li.textContent = text;
  $('log').append(li);
  li.scrollIntoView({ block: 'end' });
  if (turnId) st.bubbles.set(`${kind}:${turnId}`, li);
  return li;
}

function bubbleFor(kind, turnId) {
  return st.bubbles.get(`${kind}:${turnId}`) || addBubble(kind, '', turnId);
}

function send(obj) {
  if (st.ws && st.ws.readyState === WebSocket.OPEN) st.ws.send(JSON.stringify(obj));
}

function setMode(mode, guest, child) {
  const badge = $('mode-badge');
  badge.dataset.mode = mode;
  badge.textContent = `Mode: ${MODE_LABEL[mode] || mode}`;
  $('guest-marker').hidden = !guest;
  $('child-marker').hidden = !child;
}

function setConnected(on) {
  st.ready = on;
  for (const id of ['text', 'send', 'mic', 'disconnect']) $(id).disabled = !on;
  $('ptt').disabled = !(on && st.mic);
  $('connect').disabled = on;
}

// ------------------------------------------------------------------------------------------------- audio out
// iOS Safari only lets an AudioContext make sound after a user gesture: every click and press calls this.
function unlockAudio() {
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!AC) return;
  if (!st.ctx) st.ctx = new AC();
  if (st.ctx.state !== 'running') st.ctx.resume().catch(() => {});
  if (!st.unlocked) {                    // a one-sample silent buffer completes the unlock on older iOS
    const s = st.ctx.createBufferSource();
    s.buffer = st.ctx.createBuffer(1, 1, 22050);
    s.connect(st.ctx.destination);
    s.start(0);
    st.unlocked = true;
  }
}

function stopStream(report) {
  if (!st.stream) return;
  const sid = st.streamId;
  const pos = Number.isFinite(st.stream.currentTime) ? st.stream.currentTime : 0;
  st.stream.pause();
  st.stream.removeAttribute('src');
  st.stream.load();
  st.stream = null;
  st.streamId = null;
  if (report && sid) send({ type: 'stream.state', stream_id: sid, state: 'stopped', position_s: pos, volume: Math.round(st.streamVol * 100) });
}

function handleStreamPlay(m) {
  stopStream(false);
  if (typeof m.url !== 'string' || !m.url.startsWith('/stream/')) return;
  const el = new Audio(m.url);
  el.preload = 'auto';
  if (typeof m.volume === 'number') st.streamVol = Math.max(0, Math.min(1, m.volume / 100));
  el.volume = st.streamVol;
  st.stream = el;
  st.streamId = m.stream_id;
  st.streamReportAt = 0;
  const report = (state) => {
    if (st.streamId !== m.stream_id) return;
    send({
      type: 'stream.state', stream_id: m.stream_id, state,
      position_s: Number.isFinite(el.currentTime) ? el.currentTime : 0,
      volume: Math.round(st.streamVol * 100),
    });
  };
  el.addEventListener('loadedmetadata', () => {
    if (typeof m.seek_s === 'number' && m.seek_s > 0) { try { el.currentTime = m.seek_s; } catch (_) {} }
  });
  el.addEventListener('playing', () => report('playing'));
  el.addEventListener('pause', () => { if (!el.ended) report('paused'); });
  el.addEventListener('ended', () => { report('ended'); st.stream = null; st.streamId = null; });
  el.addEventListener('error', () => { report('error'); st.stream = null; st.streamId = null; });
  el.addEventListener('timeupdate', () => {
    const now = Date.now();
    if (now - st.streamReportAt >= 10000) { st.streamReportAt = now; report('playing'); }
  });
  el.play().catch(() => report('error'));
}

function handleStreamControl(m) {
  if (!st.stream || (m.stream_id && st.streamId !== m.stream_id)) return;
  if (m.action === 'pause') st.stream.pause();
  else if (m.action === 'resume') st.stream.play().catch(() => {});
  else if (m.action === 'stop') stopStream(true);
  else if (m.action === 'volume' && typeof m.volume === 'number') {
    st.streamVol = Math.max(0, Math.min(1, m.volume / 100));
    st.stream.volume = st.streamVol;
    send({ type: 'stream.state', stream_id: st.streamId, state: st.stream.paused ? 'paused' : 'playing',
      position_s: st.stream.currentTime || 0, volume: Math.round(st.streamVol * 100) });
  }
}

function stopPlayback() {
  for (const s of st.sources) { try { s.stop(); } catch (_) { /* already ended */ } }
  st.sources.clear();
  st.nextTime = 0;
  st.carry = null;
  st.audio = null;                       // frames still on their way belong to what was just silenced
}

// Server frames are raw PCM16 LE mono at the rate announced by reply.audio; a frame may end mid-sample.
function playPcm(buf) {
  if (!st.ctx || !st.audio) return;
  let bytes = new Uint8Array(buf);
  if (st.carry !== null) {
    const joined = new Uint8Array(bytes.length + 1);
    joined[0] = st.carry; joined.set(bytes, 1);
    bytes = joined; st.carry = null;
  }
  const n = bytes.length >> 1;
  if (bytes.length & 1) st.carry = bytes[bytes.length - 1];
  if (n === 0) return;
  const view = new DataView(bytes.buffer, bytes.byteOffset, n * 2);
  const ab = st.ctx.createBuffer(1, n, st.audio.rate);
  const ch = ab.getChannelData(0);
  for (let i = 0; i < n; i++) ch[i] = view.getInt16(i * 2, true) / 32768;
  const src = st.ctx.createBufferSource();
  src.buffer = ab;
  src.connect(st.ctx.destination);
  const now = st.ctx.currentTime;
  if (st.nextTime < now + 0.02) st.nextTime = now + 0.06;   // small lead so the first frames do not underrun
  src.start(st.nextTime);
  st.nextTime += ab.duration;
  st.sources.add(src);
  src.onended = () => st.sources.delete(src);
}

function beep() {
  if (!st.ctx || st.ctx.state !== 'running') return;
  const o = st.ctx.createOscillator(), g = st.ctx.createGain();
  o.frequency.value = 880; g.gain.value = 0.15;
  o.connect(g); g.connect(st.ctx.destination);
  o.start(); o.stop(st.ctx.currentTime + 0.3);
}

// ------------------------------------------------------------------------------------------------ connection
function connect() {
  unlockAudio();
  const deviceId = $('device-id').value.trim();
  const token = $('token').value || (st.pairing && st.pairing.deviceId === deviceId ? st.pairing.token : '');
  if (!deviceId || !token) { setStatus('enter a device id and token'); return; }
  st.pairing = { deviceId, token };
  if ($('remember').checked) localStorage.setItem('onmysayso.pairing', JSON.stringify({ deviceId, token }));
  else localStorage.removeItem('onmysayso.pairing');
  $('token').value = '';                 // not kept in the DOM; a reconnect reuses st.pairing (memory only)

  const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
  const ws = new WebSocket(`${scheme}://${location.host}/ws`);   // no query string: the token is not in the URL
  ws.binaryType = 'arraybuffer';
  st.ws = ws;
  setStatus('connecting');
  $('connect').disabled = true;
  ws.onopen = () => send({
    type: 'hello', protocol: PROTOCOL, device_id: st.pairing.deviceId, token: st.pairing.token,
    client_kind: 'web',
    capabilities: { audio_in: ['pcm16le_16k'], audio_out: ['pcm16le', 'stream'], notify: ['timer', 'announcement', 'alarm', 'reminder'] },
  });
  ws.onmessage = (ev) => (typeof ev.data === 'string' ? onJson(ev.data) : playPcm(ev.data));
  ws.onclose = (ev) => {
    if (st.ws !== ws) return;
    endCapture(true);
    stopPlayback();
    stopStream(false);
    st.ws = null; st.turn = null; setConnected(false);
    setStatus(ev.code === 4401 ? 'refused: unknown device or wrong token' : 'disconnected');
    $('connect').disabled = false;
  };
}

function onJson(raw) {
  let m;
  try { m = JSON.parse(raw); } catch (_) { return; }
  switch (m.type) {
    case 'hello.ok':
      setMode(m.mode, m.guest, m.child);
      setConnected(true);
      setStatus(`connected${m.user ? ` as ${m.user}` : ' as a guest'}`);
      $('pairing').open = false;
      break;
    case 'mode': setMode(m.mode, m.guest, m.child); break;     // the server's word; never show less
    case 'transcript.partial': {
      const b = bubbleFor('user', m.turn_id); b.classList.add('ghost'); b.textContent = m.text; break;
    }
    case 'transcript.final': {
      const b = bubbleFor('user', m.turn_id); b.classList.remove('ghost'); b.textContent = m.text; break;
    }
    case 'reply.text': bubbleFor('assistant', m.turn_id).textContent += m.delta; break;
    case 'reply.audio':
      if (!st.turn || st.turn.id !== m.turn_id) break;   // announced before the server heard the cancel
      stopPlayback(); st.audio = { turnId: m.turn_id, rate: m.sample_rate }; break;
    case 'reply.done':
      if (st.turn && st.turn.id === m.turn_id) st.turn = null;
      st.audio = null;
      break;
    case 'notify':
      addBubble('system', m.kind === 'timer' ? `Timer: ${m.text}` : m.text);
      // The words show at once. An announcement's or reminder's sound waits while the button is held (never longer than a turn
      // may last); a timer or an alarm does not.
      if ((m.kind === 'announcement' || m.kind === 'reminder') && st.mic && st.mic.active) st.beepOwed = true;
      else beep();
      break;
    case 'stream.play': handleStreamPlay(m); break;
    case 'stream.control': handleStreamControl(m); break;
    case 'error':
      addBubble('system', `Error (${m.code}): ${m.message}`);
      if (m.turn_id) {                   // an audio turn that never got words leaves no empty bubble
        const b = st.bubbles.get(`user:${m.turn_id}`);
        if (b && b.classList.contains('ghost')) b.remove();
      }
      if (m.turn_id && st.turn && st.turn.id === m.turn_id && m.code !== 'busy') { endCapture(true); st.turn = null; }
      break;
    default: break;                      // unknown server message types are ignored (protocol rule)
  }
}

function disconnect() { if (st.ws) st.ws.close(1000); }

// ---------------------------------------------------------------------------------------------------- text
function currentHint() {
  const v = $('hint').value;
  return v === 'normal' ? undefined : v;
}

function sendText(text) {
  if (!st.ready || !text.trim()) return;
  unlockAudio();
  if (st.turn) cancelCurrent();
  const id = newTurnId();
  st.turn = { id, input: 'text' };
  addBubble('user', text, id);
  send({ type: 'turn.start', turn_id: id, input: 'text', text, privacy_hint: currentHint() });
}

function cancelCurrent() {
  if (!st.turn) return;
  endCapture(true);
  send({ type: 'turn.cancel', turn_id: st.turn.id });
  stopPlayback();
  st.turn = null;
}

// ------------------------------------------------------------------------------------------------ push to talk
async function enableMic() {
  unlockAudio();
  if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus('the microphone needs https or localhost');
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    await st.ctx.audioWorklet.addModule('/worklet.js');
    const node = new AudioWorkletNode(st.ctx, 'pcm-capture', { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] });
    const mute = st.ctx.createGain();    // the node must reach the destination to run on Safari; keep it silent
    mute.gain.value = 0;
    st.ctx.createMediaStreamSource(stream).connect(node);
    node.connect(mute); mute.connect(st.ctx.destination);
    const track = stream.getAudioTracks()[0];
    track.enabled = false;               // silent unless the button is held
    node.port.onmessage = onCapture;
    st.mic = { stream, node, track };
    $('mic').textContent = 'Turn microphone off';
    $('ptt').disabled = !st.ready;
  } catch (e) {
    setStatus(e && e.name === 'NotAllowedError' ? 'microphone permission denied' : 'microphone unavailable');
  }
}

function disableMic() {
  if (!st.mic) return;
  endCapture(true);
  st.mic.stream.getTracks().forEach((t) => t.stop());
  st.mic.node.disconnect();
  st.mic = null;
  $('mic').textContent = 'Enable microphone';
  $('ptt').disabled = true;
}

// Frames arrive in order from the worklet; the {flushed} marker follows the last one.
function onCapture(ev) {
  const t = st.turn;
  if (ev.data && ev.data.flushed) {
    if (t && t.input === 'audio' && t.ending && !t.dropFrames) send({ type: 'turn.end', turn_id: t.id });
    return;
  }
  if (t && t.input === 'audio' && !t.dropFrames && st.ws && st.ws.readyState === WebSocket.OPEN) st.ws.send(ev.data);
}

function pttStart() {
  if (!st.ready || !st.mic) return;
  unlockAudio();
  if (st.turn) cancelCurrent();          // a second press cancels the reply in progress
  stopPlayback();                        // and silences one that has arrived but is still being said
  const id = newTurnId();
  st.turn = { id, input: 'audio', capturing: true, ending: false, dropFrames: false };
  addBubble('user', '…', id, true);
  send({ type: 'turn.start', turn_id: id, input: 'audio', privacy_hint: currentHint() });
  st.mic.track.enabled = true;
  st.mic.active = true;
  st.mic.node.port.postMessage('start');
  $('ptt').classList.add('held');
  $('ptt').setAttribute('aria-pressed', 'true');
  st.maxTimer = setTimeout(() => pttStop(false), MAX_TURN_MS);
}

// cancel: drop the audio and tell the server; otherwise flush the tail, then turn.end.
function endCapture(cancel) {
  clearTimeout(st.maxTimer);
  $('ptt').classList.remove('held');
  $('ptt').setAttribute('aria-pressed', 'false');
  if (st.mic) {                          // whatever happened to the turn (a server error may have cleared it)
    if (st.mic.active) { st.mic.active = false; st.mic.node.port.postMessage('stop'); }
    st.mic.track.enabled = false;
  }
  if (st.beepOwed) { st.beepOwed = false; beep(); }
  const t = st.turn;
  if (!t || t.input !== 'audio' || !t.capturing) return false;
  t.capturing = false;
  t.dropFrames = cancel;
  t.ending = !cancel;
  return true;
}

function pttStop(cancel) {
  const t = st.turn;
  if (!endCapture(cancel)) return;
  if (cancel) { send({ type: 'turn.cancel', turn_id: t.id }); st.turn = null; }
}

// ---------------------------------------------------------------------------------------------------- wiring
function wire() {
  const ptt = $('ptt');
  // Pointer events cover mouse, touch and pen. touch-action: none (CSS) stops scroll and zoom gestures; the
  // contextmenu, selectstart and touchstart handlers stop the iOS long-press callout and text selection.
  ptt.addEventListener('pointerdown', (e) => {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    e.preventDefault();
    try { ptt.setPointerCapture(e.pointerId); } catch (_) { /* pointer already gone */ }
    pttStart();
  });
  ptt.addEventListener('pointerup', (e) => { e.preventDefault(); pttStop(false); });
  ptt.addEventListener('pointercancel', () => pttStop(true));
  ptt.addEventListener('lostpointercapture', () => pttStop(false));
  for (const ev of ['contextmenu', 'selectstart', 'dragstart']) ptt.addEventListener(ev, (e) => e.preventDefault());
  ptt.addEventListener('touchstart', (e) => e.preventDefault(), { passive: false });
  ptt.addEventListener('keydown', (e) => { if (e.code === 'Space' && !e.repeat) { e.preventDefault(); pttStart(); } });
  ptt.addEventListener('keyup', (e) => { if (e.code === 'Space') { e.preventDefault(); pttStop(false); } });
  window.addEventListener('blur', () => pttStop(true));      // lost focus mid-press: cancel, never keep recording

  $('pair-form').addEventListener('submit', (e) => { e.preventDefault(); connect(); });
  $('disconnect').addEventListener('click', disconnect);
  $('mic').addEventListener('click', () => (st.mic ? disableMic() : enableMic()));
  $('text-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const input = $('text');
    sendText(input.value);
    input.value = '';
  });

  const saved = localStorage.getItem('onmysayso.pairing');
  if (saved) {
    try {
      const p = JSON.parse(saved);
      $('device-id').value = p.deviceId || '';
      $('token').value = p.token || '';
      $('remember').checked = true;
    } catch (_) { localStorage.removeItem('onmysayso.pairing'); }
  }
  if (!window.isSecureContext) setStatus('not connected (microphone needs https or localhost)');
}

wire();
