# Client protocol (version 1)

One WebSocket contract for every way in that is a *client of the core*: the web page, the iOS app, the watch app,
satellites that speak it directly. The core sees an endpoint (a paired device), a user and a turn, never a client
kind. Types and parser: `libs/onmysayso-protocol`. `apps/web-client/` serves the WebSocket protocol and web page
(hosting `core-py/household/` via `core-py/endpoint.py --config`, or canned fixture replies standalone). Background: rows D9, D18, D26 and D29 of
[`docs/DECISIONS.md`](../DECISIONS.md).

Every `json c2s` (client to server) and `json s2c` (server to client) block below is parsed by
`tests/test_client_protocol_contract.py`, so the examples cannot drift from the code.

## Rules that matter most

1. **The server derives identity, privacy mode, guest and child from the paired device record and what was
   said.** Nothing in a client message names a user, a guest or a child.
2. **Client hints only tighten.** `privacy_hint` can raise the mode (`normal` < `private` < `off_the_record`) or
   mark a turn as guest; it can never lower anything. Extra fields a client invents (`mode`, `guest`, `child`)
   are ignored. The server's `mode` message is authoritative and a client UI never shows less than it last said.
3. **The token is a secret.** It travels only in `hello`, never in a URL, query string, header the page can read,
   log line, error message or crash report. `Hello` hides it from `repr`; servers compare it in constant time.
4. **Browsers are origin-checked; native clients are token-checked.** Everything also needs the token.

## Transport

- `wss://host/ws` (TLS is mandatory off localhost: browsers expose the mic only on a secure origin; `ws://` is
  for `localhost` and `127.0.0.1` development). The path takes **no query string**; a server refuses one so a
  token cannot end up in a URL by mistake.
- Text frames: one JSON object each, with a string `type`. Binary frames: raw audio, no header (below).
  A key repeated anywhere in a client message (at any depth) makes it invalid: `bad_message`, never "first" or "last
  one wins". Nesting deeper than the server's parser allows is `bad_message` too, not a crash.
- Web clients send an `Origin` header; the server accepts only an allowlist of exact origins (scheme, host, port)
  and refuses the upgrade with HTTP 403 otherwise. A request without `Origin` (native apps) is accepted at the
  upgrade; the token is the only authority for it. Do not allow `*`.
- One turn at a time per connection. Several connections per device are allowed (page and watch share a device
  only if the owner paired them so).

## Versioning

`hello.protocol` is an integer major version (now `1`). The server answers `hello.ok` with the same number or
`error{unsupported_protocol}` (fatal). Within a version changes are additive only: new optional
fields and new server message types. **Servers ignore unknown fields; clients ignore unknown fields and unknown
server message types.** A server rejects an unknown *client* message type (`bad_message`). Removing or
re-meaning anything bumps the version; the server may support several at once.

## Connection flow

```
client                                   server
  | -- WebSocket upgrade (Origin) ------> |  origin check; no query string
  | -- hello {token, ...} --------------> |  within hello_timeout_s, else close 4408
  | <-- hello.ok {session, mode, ...} --- |  or error{unauthorized, fatal} and close 4401
  | -- turn.start {turn_id, input} -----> |
  | <-- mode {turn_id, ...} ------------- |  server-derived; may be sent again if it tightens
  | -- audio frames (binary) ------------> |  audio turns only
  | -- turn.end {turn_id} --------------> |
  | <-- transcript.partial* / final ----- |
  | <-- reply.text* (incremental) ------- |
  | <-- reply.audio, audio frames ------- |  optional (a client without audio_out gets text only)
  | <-- reply.done {turn_id} ------------ |
  | <-- notify {...} -------------------- |  any time after hello.ok, outside turns (gateways: also while a tool runs)
```

## Client to server

### `hello`

```json c2s
{"type":"hello","protocol":1,"device_id":"web-alice","token":"<device token from pairing>","client_kind":"web","capabilities":{"audio_in":["pcm16le_16k"],"audio_out":["pcm16le"],"notify":["timer","announcement"]}}
```

```json c2s
{"type":"hello","protocol":1,"device_id":"matrix-gw","token":"<gateway device token>","client_kind":"satellite","capabilities":{},"room":"!living:example.org","version":{"commit":"8822c90e01","date":"2026-12-31"}}
```

- `device_id`: the paired device's id (1-64 of `A-Za-z0-9._-`). `token`: 1-256 chars, issued by pairing (D18).
- `client_kind`: `web | ios | watch | satellite`. Informational (metrics, UI hints); **never an input to
  authorisation, identity or mode**.
- `capabilities`: lists of short strings; unknown keys ignored. `audio_in`: upload formats the client can send
  (`pcm16le_16k`). `audio_out`: reply audio it can play (`pcm16le`); empty or absent means text-only replies.
  `notify`: kinds it can show. `speech`: `["hosted"]` when it speaks with a hosted voice.
- `room`: optional printable string of 1-128 chars (no control characters) naming the room this connection serves.
  Honoured only for gateway devices (ignored otherwise) and fixed for the connection's life.
- `in_house`: optional; `true` when `room` is a room of the house and this device speaks in it (a satellite). Household
  announcements go only to such connections: without it `room` may be a chat or a call. Gateway devices only.
- `version`: optional `{"commit": "<7-40 lowercase hex sha or 'unknown'>", "date": "<YYYY-MM-DD>"}` (`date` optional).
  Informational only: the core keeps what it last heard per device in memory and logs one line when it differs from its
  own. Nothing is spoken, nothing is blocked, and no version is sent to any other service. An older peer that omits it
  works as before.
- `stt_host`: optional ASCII hostname or IP address (including IPv6 literals, bare or bracketed) of the satellite's
  speech-to-text server (no port, path, query or credentials). Reported by the household's own authenticated satellite,
  which is also who sends audio to that recogniser. When the core's device config sets `devices[].stt_host`, the core
  uses that configured address instead (so a satellite known to use a hosted recogniser never receives hints by
  reporting a local host). Used only to evaluate the `stt_hints` policy decision when choosing which recognition hints
  to return in `hello.ok`. When omitted (and not set in core device config), the built-in rule treats the server as not
  on the house network and returns no hints.

### `turn.start`

```json c2s
{"type":"turn.start","turn_id":"t-0001","input":"text","text":"set a timer for 2 minutes","privacy_hint":"private"}
```

```json c2s
{"type":"turn.start","turn_id":"t-0002","input":"audio"}
```

```json c2s
{"type":"turn.start","turn_id":"t-0003","input":"text","text":"what time is it","speaker":{"account":"@alice:example.org","check":{"score":0.72,"mixed":false}}}
```

```json c2s
{"type":"turn.start","turn_id":"t-0004","input":"game_timeout","speaker":{"account":"@alice:example.org"}}
```

```json c2s
{"type":"turn.start","turn_id":"t-0009","input":"text","text":"when is my appointment","speaker":{"account":"@alice:example.org","others_listening":true}}
```

- `turn_id`: chosen by the client, unique per connection (same character set as `device_id`).
- `input: "text"`: `text` is required, at most `max_text_chars`; the turn is complete when the message arrives
  (no `turn.end`). `input: "audio"`: binary frames follow, then `turn.end`.
- `input: "game_timeout"`: gateway-only silence report after the voice client has waited for speech. It carries
  an attested `speaker`, no `text` and no audio. The server scores hesitation only when an active game has a human
  due to speak; otherwise the reply completes without text. A non-gateway device gets `error{bad_message}`.
- `privacy_hint` set to `private` or `off_the_record` is a setting, not something said: besides setting the mode, it keeps the
  words from the core's extra online models (the second chat model, the online decision model). The same words spoken aloud do
  not. The main chat model gets them either way.
- `privacy_hint`: optional `normal | private | off_the_record | guest | teen | restricted`. `teen` and `restricted`
  are a gateway's own ceiling for the speaker: they lower what the server grants and never raise it (on a non-gateway
  device they make a guest turn). A server that does not know a value rejects the message. See "Privacy" below. A new
  `turn.start` while a turn or reply is in flight gets `error{busy}`; send `turn.cancel` first.
- `speaker`: optional gateway-only attestation block `{account, check?: {score, mixed}}` naming the speaker slot
  and an optional inline per-turn check (`score` finite `0..1` or `null`, `mixed` boolean). Ignored on
  non-gateway devices. A device that several people share may add `voice: {how, why?, nearest?, saved?}`, how it knows whose
  turn this is: `how` is `voice` (it matches a saved voice), `session` (recognized a moment ago, and nothing since says that it is somebody else), `name`
  (said, and the voice fits it) or `none`, then with `why`: `too_short | not_alike | between_two | nobody_saved | failed`, and with
  `nearest`, the saved voice it is most like. With `session`, `nearest` is that person when this turn sounds clearly most like them, and is left out otherwise.
  Older devices also send `short_reply`. `saved` lists who has a saved voice (at most 64 names of at most 64 characters).
  The server puts it in the prompt, so that the assistant can say how it knows somebody; it never gives a turn more rights, and with a `session` without `nearest`
  nothing is forgotten before the person says a few more words, and what is said is not written to their memory. A client sends `session`
  only to a server with `voice_session` among its `features`: an older one leaves such a block out and takes the turn for the account's. A model
  outside the house and a guest get no names. A `voice` block that the server does not understand is left out; the turn goes on.
  With it, `company` (optional, an opaque identifier) names who those listeners are: it is the same only while they are the
  same, and left out when somebody there is not known. The words of a turn said in one company are repeated to the model in
  later turns of that company, and in no other.
  `others_listening: true` says that somebody else in the call hears the reply, too. For that turn the `turn_access` policy decision
  by default takes away what is private to the speaker: their private memory is not read, `forget` does not read it out, and what was said
  while they were alone and is kept for them is not repeated to the model (words the household may read still are, as on a
  shared speaker). What they say is still compared with their private memory, unseen: words about a
  private matter are kept for them alone, as when they are alone. What the speaker may do is unchanged. A call sends it for each turn; a room at home,
  where everybody present is trusted, does not.
- `listening_mode`, `reply_max_words`, `turn_source`, `spoken_question`, `playing`: optional, additive, gateway voice clients. `listening_mode` is `always | wake_word`,
  the mode the call is in **now**; the server tells the model, so it never has to guess, and `set_listening_mode` asked
  for the mode the call is already in changes nothing and says so. A client that leaves it out has a fixed mode: the
  tool is not offered. `reply_max_words` (5..2000) is the most words the
  reply may take to speak: a ceiling, never a goal. The server asks the model to stay under it; the client still cuts
  what it speaks (a client that sends neither gets today's behaviour). `turn_source` is `wake | followup` (after a wake
  word vs. an open follow-up window; omitted for a button press or non-voice client). `spoken_question` (1-200 printable
  chars, permitted **only when `turn_source` is `"followup"`**) is the last question sentence the satellite really spoke
  to the end — omitted on barge-in, truncation (`"Want me to go on?"`), or non-voice clients (Matrix, web chat). The
  server repeats only that last question sentence (never the user's prior sentence, earlier reply sentences, or who was
  asked) when `spoken_question` matches the stored last sentence after removing case and punctuation, subject to model
  privacy rules and the `open_question` policy decision.
  `playing` is a boolean: `true` while a source in
  the satellite's own `[while_playing]` list is playing (or lingering), `false` when none is. The core passes it to the
  `turn_access` policy decision and the request log; it never grants more rights.

```json c2s
{"type":"turn.start","turn_id":"t-0005","input":"text","text":"what is a heat pump","speaker":{"account":"@alice:example.org"},"listening_mode":"wake_word","reply_max_words":40,"playing":true}
```

```json c2s
{"type":"turn.start","turn_id":"t-0006","input":"text","text":"Yes.","speaker":{"account":"@alice:example.org"},"turn_source":"followup","spoken_question":"Did you mean Dashiell Hammett?"}
```

### `speaker.identify`, `speaker.check` and `speaker.remove` (gateway devices only)

```json c2s
{"type":"speaker.identify","account":"@alice:example.org","score":0.85,"method":"both"}
```

```json c2s
{"type":"speaker.identify","account":"voice-robin-a1b2c3d4","score":0.85,"method":"voice","introduced_role":"adult"}
```

```json c2s
{"type":"speaker.check","turn_id":"t-0003","account":"@alice:example.org","score":0.12,"mixed":false}
```

```json c2s
{"type":"speaker.remove","account":"voice-robin-a1b2c3d4"}
```

- Only valid on a device configured as `gateway: true` on the server (a loopback peer or an encrypted connection, no `Origin` header). On a
  non-gateway device they get `error{bad_message}` like any unknown message type.
- `speaker.identify`: primary per-connection identification for `account` (1-128 chars, matched exactly against
  lowercase config keys), `score` (`0..1` or `null`), `method` (`account | voice | both`), and optional
  `introduced_role` (`adult | teen | child`). `introduced_role` is accepted only on a gateway connection with
  `gateway.allow_voice_newcomers = true`, only for a `voice-<name>-<hex>` account that does not collide with any
  configured account, person, or device, and never for a configured account's name (`speaker.state{unknown,identify_refused}`).
  The server grants no more than the household's settings grant that role (never high-harm capabilities), and takes
  `teen` and `child` limits from policy. `gateway.voice_newcomer_default_kind` is the most an attestation can give:
  the more protective of it and `introduced_role` applies. A `voice-<name>-<hex>` account sent without `introduced_role` stays
  `unknown`. A later `speaker.identify` on the same open connection with a lower `introduced_role` or without it
  drops rights immediately (including when `score` is below `identify_min_score` or the slot is demoted). Every
  `speaker.identify` is answered with `speaker.state`.
- Conformance: a non-gateway device sending `speaker.identify` (with or without `introduced_role`) gets
  `error{bad_message}` without closing; a gateway device sending `introduced_role` for a configured account gets
  `speaker.state{unknown,identify_refused}`.
- `speaker.check`: late or mid-turn per-turn check for `turn_id` (must be one of the last 32 turns on this
  connection, else non-fatal `error{bad_message}` and no state change). Replaces any inline check for that turn.
- `speaker.remove`: requires an identified adult household member on the same connection (a voice-introduced adult only
  when `gateway.voice_newcomers_can_manage` is `true`, and never on a smoke connection). Clears that
  `voice-<name>-<hex>` account's saved memories, marked moments, alarms, reminders, timers, dynamic slot, and
  open-connection histories across all connections. Refuses configured accounts and unauthorized callers; responds with
  `speaker.removed`.

### `listen.start` and `listen.end` (gateway devices only)

```json c2s
{"type":"listen.start","source":"wake"}
```

```json c2s
{"type":"listen.start","source":"speech"}
```

```json c2s
{"type":"listen.start","source":"speaking"}
```

```json c2s
{"type":"listen.end"}
```

- Only valid on a device configured as `gateway: true` on the server. On a non-gateway device both get
  `error{bad_message}` like any unknown message type.
- `listen.start`: what goes on at the satellite's microphone now. `source` is optional:
  `wake | button | followup | speech | speaking` (defaults to `wake` on the server).
  After `wake` and `button` the server quiets at once what it plays in this room. `followup` says only that the
  microphone is open and nobody speaks (yet, or any more): nothing new is quieted, and what is quiet stays so.
  `speech` says that somebody seems to speak: what is quiet stays so as long as they do. By itself it quiets nothing,
  because the microphone also takes music and a narrator for speech (a household's `listening_media` policy may choose otherwise).
  `speaking` says that a reply has begun to be spoken: the speaker then stays quiet, however long the reply is,
  until the client sends `listen.start` with another source (it listens again) or `listen.end`. It does not quiet
  anything by itself. Carries nothing that was said.
- `listen.end`: listening, speaking and any follow-up window are over, so the server puts the speaker back.
  Carries no fields.
- When no turn, speech or speaking is in progress on this device and nothing is heard from the client for 20 seconds, or it
  disconnects, the server puts the speaker back without a `listen.end`.

### When a `notify` is heard

A client that makes sound for a `notify` of kind `announcement` or `reminder` waits while the person is saying something to the
assistant: after its wake word or button, or as the answer to its question, until that speech ends. It does not wait for a quiet
room. The wait is bounded, and what waited is then said; a `notify` with `expires_in_s` is begun before that runs out.

- The voice satellites and call adapters built on the shared voice loop (ESPHome devices, the computer satellite, LiveKit and
  Matrix calls) do this: at most `announce_wait_s` seconds (default 30; 0 turns it off; `[listening]` on a satellite, `[agent]`
  for calls).
- The web page holds back its beep while the talk button is held. It has no setting for this.
- `timer` and `alarm` do not wait. How those ring while somebody speaks is not settled (issue #186).
- What the core sends to a Home Assistant speaker instead (`announce.mode`) does not wait: nothing there says who is speaking.

### `notify.state` (gateway devices only)

```json c2s
{"type":"notify.state","notify_id":"ann-0a1b2c3d4e5f","state":"playing"}
```

```json c2s
{"type":"notify.state","notify_id":"ann-0a1b2c3d4e5f","state":"dropped"}
```

What became of a `notify` with `household: true`: `playing` once its sound has begun in the room, `dropped` when it will not be heard
there (its time had passed, or it could not be played). The person who announced it is told that a room was told only after `playing`.
On a non-gateway device it gets `error{bad_message}` like any unknown message type; an unknown `notify_id` is ignored.

### `program.state` (server to client)

```json s2c
{"type":"program.state","running":false,"here":true}
```

What a bare "stop" would be about. Sent when it changes, and after `speaker.identify` when either is true; on a new
connection both are false.

- `running`: a background program or learning mode of this account runs (as `reply.done.program_running`).
- `here`: the server plays something in this room, or an alarm rings here. A voice client then sends "stop" as a turn, whoever says it, instead
  of taking it for the end of the conversation.

### Audio frames (binary)

16 kHz, mono, signed 16-bit little endian PCM, no header, an even number of bytes, at most
`max_audio_frame_bytes` each (20-100 ms frames are typical: 640-3200 bytes). Only between an audio
`turn.start` and its `turn.end`; a frame outside that gets `error{turn_state}` and is dropped. A client resamples
(browsers capture at 44.1 or 48 kHz). Opus may be added later as a new `audio_in` capability.

### `turn.end` and `turn.cancel`

```json c2s
{"type":"turn.end","turn_id":"t-0002"}
```

```json c2s
{"type":"turn.cancel","turn_id":"t-0002"}
```

`turn.end` closes an audio turn (the release of the button). `turn.cancel` drops the turn's audio or stops its reply
(text, audio and processing); `turn_id` may be omitted to mean the current one. The server answers
`reply.done{reason: "cancelled"}`. A press that starts a new turn while a reply plays is `turn.cancel` then
`turn.start`.

## Server to client

### `hello.ok`

```json s2c
{"type":"hello.ok","protocol":1,"session":"s-3f9a1c","user":"Alice","mode":"normal","guest":false,"child":false,"limits":{"max_text_chars":2000,"max_audio_frame_bytes":65536,"max_turn_audio_s":60}}
```

```json s2c
{"type":"hello.ok","protocol":1,"session":"s-gw01","mode":"normal","guest":true,"child":false,"limits":{"max_text_chars":2000,"max_audio_frame_bytes":65536,"max_turn_audio_s":60},"features":["speaker_attestation","voice_session","smoke_check","voice_newcomers_adult"],"version":{"commit":"8822c90e01","date":"2026-12-31"}}
```

- `user`: display name, absent for a guest. `mode`, `guest`, `child`: the device's baseline state, so the UI has a
  badge before any turn. `limits`: the server's numbers (see Limits); a client obeys these over the defaults.
- `features`: optional list of at most 32 enabled server features, each at most 32 characters; `["speaker_attestation", "voice_session", "smoke_check"]` is sent only to gateway devices (`voice_session`: it knows
  what `how: "session"` of a turn's `voice` means; `smoke_check`: it honours `hello.smoke: true` so a smoke check never consumes household timers or notices), with
  `"debug_log"` added while the server saves what is said for debugging, so that a device that does not save the sound can say so,
  and `"announce_ha_only"` added when announce mode is `ha_only` (websocket timer delivery is disabled, so smoke checks skip it),
  and one of `"voice_newcomers_child"`, `"voice_newcomers_teen"` or `"voice_newcomers_adult"`: `gateway.voice_newcomer_default_kind`,
  the most a voice-introduced person counts as. It ends in `_manage` (`"voice_newcomers_teen_manage"`) when
  `gateway.voice_newcomers_can_manage` is on. A satellite counts a newcomer as no more than that when it decides and speaks. From a
  server that sends neither it limits nothing itself, and lets nobody introduced by voice introduce, change or forget others.
  `"stays_home"` is added for a client that declares a hosted voice (`capabilities.speech`): this server marks every piece and line
  that is to stay home. Until a server says it, that client speaks everything with its voice at home, where it has one, since an
  older server marks nothing.
  Until a first `hello.ok` has arrived, a satellite counts a newcomer as a child. Update satellites together with the core: an
  older one accepts at most 16 features and does not read these two-in-one names.
- `version`: optional `{"commit": "<7-40 lowercase hex sha or 'unknown'>", "date": "<YYYY-MM-DD>"}` (`date` optional).
  Informational only; an older core that omits it works as before.
- `english_replies`: optional boolean, sent as `false` when the core names an answer language other than English;
  omitted means English, or an answer in the question's language (`language: null`). A voice client then speaks a reply as written: it does not spell out times, money
  and units in English words.
- `stt_names`, `stt_terms`: optional lists of printable strings returned when the `stt_hints` policy allows sending
  recognition-bias hints to the satellite's recogniser (from core device config `stt_host` when set, otherwise the
  authenticated satellite's `hello.stt_host`). `stt_names` carries settings names (people and room; omitted on
  guest devices unless policy says otherwise, and unknown slots are omitted unless policy sets `send_unknown_names`);
  `stt_terms` carries the household word list and, only on a device or room microphone with exactly one non-guest,
  known account (even if the room is shared), that person's private words. Both lists are bounded by the core's
  `stt_hints` settings (`max_count`, `max_bytes`, names first) and trimmed to fit within the client's 16 KiB
  `max_text_frame_bytes` handshake limit. When a new connection's `hello.ok` omits hints, clients clear any previously
  applied hints. Clients also bound hints sent to Wyoming STT servers (`max_hints`, `max_hint_bytes`), and
  `mlx-stt-server` enforces matching server-side limits (`--max-hints`, `--max-hint-bytes`). The LiveKit `AgentSession`
  path (`engine = "session"`) and `brain = "shim"` do not run the core handshake and therefore omit core `stt_hints`.
  The default servers shipped today (`wyoming-faster-whisper` 3.13.0 and `mlx-stt-server` with Cohere 2) ignore
  per-request hints; Qwen3-ASR and Whisper through `mlx-stt-server` accept them as `hotwords` (read in source).
  Hints never affect identity, authority or spoken replies. Omitted when empty.

### `mode`

```json s2c
{"type":"mode","turn_id":"t-0001","mode":"private","guest":false,"child":false}
```

`mode` is `normal | private | off_the_record` (D26: private is stored and visible only to that person, local only;
off the record is the same and never stored). `guest` (D29: shared device or unknown speaker; session-only memory,
every reply carries the guest marker) and `child` (D13; local only) are separate flags. Sent after `turn.start`
and again if the final transcript tightens it ("off the record" spoken). The page shows the mode when it is not
`normal` and the guest marker **as text**, not colour alone.

### Transcript and reply

```json s2c
{"type":"transcript.partial","turn_id":"t-0002","text":"set a timer for"}
```

```json s2c
{"type":"transcript.final","turn_id":"t-0002","text":"set a timer for 2 minutes"}
```

```json s2c
{"type":"reply.text","turn_id":"t-0002","seq":0,"delta":"Timer set "}
```

```json s2c
{"type":"reply.audio","turn_id":"t-0002","format":"pcm16le","sample_rate":24000,"channels":1}
```

```json s2c
{"type":"reply.done","turn_id":"t-0002","reason":"complete"}
```

- `transcript.partial` replaces the previous partial; `transcript.final` is the authoritative text (and what
  privacy rules ran on). Text turns get a `transcript.final` equal to the text (no partials).
- `reply.text`: `delta`s in order (`seq` from 0); concatenate to show a streaming reply. The guest marker is part
  of the text the server sends.
- `reply.text.stays_home` (optional, additive): `true` when this piece is not for a hosted voice, one that sends the text
  to an outside service. Only a client that said `capabilities.speech: ["hosted"]` in `hello` is sent it. The core marks
  what it keeps from hosted models: everything from a "keep this at home" turn to the end of that conversation, a reply
  made from private context, and a reply that read a timer, alarm or reminder set while keeping things at home. The policy
  `hosted_voice` can mark more. Everything else may be spoken by a hosted voice. A client says marked pieces with its
  local voice; with none, it says them with the hosted voice and says once per reply that it could not keep it at home.
  `notify.stays_home` is the same mark for a line outside a turn (below).
- `reply.text.interim` (optional, additive): `true` on one short line the core says itself while a tool runs and nothing
  has been said yet ("Just a moment."). Sent only in a voice call (a gateway turn with `listening_mode` or
  `reply_max_words`), at most once per turn, before any other `reply.text`. It is no part of the reply: a voice client
  speaks it at once, does not count it toward its length limit, and drops it when it cannot be spoken before the reply.
  A client that does not know the field may treat it as the start of the reply.

```json s2c
{"type":"reply.text","turn_id":"t-0008","seq":0,"delta":"Just a moment. ","interim":true}
```

- `reply.audio` announces the binary frames that follow **from the server**: raw little-endian PCM16, mono, at
  `sample_rate`, until `reply.done`. Frames carry no header and belong to the announced turn (one turn at a time).
  A frame may split a sample: a player carries a leftover odd byte. Text and audio may interleave.
- `reply.done.reason`: `complete | cancelled | error`. Every accepted turn ends with exactly one `reply.done`.
- `reply.done.verbatim` (optional, additive): `true` when the reply is a game ruling or score, or says that an
  action failed ("Sorry, that didn't work", or "Oh, whoops, ..." after words that were already spoken). A voice client speaks every word of it; for any other reply it may cut what it speaks to its own length limit (see `reply_max_words`).

```json s2c
{"type":"reply.done","turn_id":"t-0007","reason":"complete","verbatim":true}
```

### `notify`

```json s2c
{"type":"notify","kind":"timer","notify_id":"n-12","text":"Your 2 minute timer is done.","label":"pasta","duration_s":120}
```

```json s2c
{"type":"notify","kind":"announcement","notify_id":"n-13","text":"Dinner is ready."}
```

```json s2c
{"type":"notify","kind":"alarm","notify_id":"alarm-7-1767094200","text":"Your 6:30 AM alarm is ringing."}
```

```json s2c
{"type":"notify","kind":"announcement","notify_id":"n-14","text":"Alice says: dinner is ready.","household":true,"expires_in_s":120}
```

Outside any turn, any time after `hello.ok`; to a voice gateway client also during a turn while the server waits for a tool,
so a slow tool does not hold a due timer back. `kind` is `timer | announcement | alarm | reminder`. The server delivers to the endpoint
where it should be heard (a registry decision, not the client's); text only in v1 (a client speaks or shows it).
An `announcement` is also how the server says that something it was doing after a turn has stopped before its end, or what it found out.
An alarm rings every minute until it is stopped, each time with a new `notify_id`. When somebody who is not an adult would hear
it too, a voice client says only that a timer is done, an alarm is ringing or there is a reminder, and nothing of `text`.
`stays_home` (optional, additive): `true` when `text` is not for a hosted voice. The core sets it on a ring of something
set while keeping things at home, on a notice or a household announcement from such a turn, and wherever the policy
`hosted_voice` says no.

`household: true` (optional) marks a room-wide household announcement already cleared for that room by the core's
`announce` policy: a voice client speaks its `text` as written (even if a child is in the room), treats any question
in it as data rather than a prompt it asked, and opens no wake-free follow-up window afterward.
`expires_in_s` (optional, with `household`): the client does not begin to speak it later than this many seconds after it arrived, however
long its own queue is; without it a client takes 120. It answers with `notify.state`.
A voice gateway client speaks a notify into its call, once per `notify_id`, after any reply that is playing.
The server has already left the label out of `text` for a guest, child or unknown owner; the client must not add it back.
The server counts any other notify as delivered once the frame is sent: only household announcements are acknowledged.

### `speaker.state`

```json s2c
{"type":"speaker.state","account":"@alice:example.org","state":"identified","reason":"identified"}
```

Sent to gateway devices in reply to every `speaker.identify` and when an account slot changes state. `state` is
`identified | unknown`; `reason` is `identified | demoted | identify_refused`.

### `speaker.removed`

```json s2c
{"type":"speaker.removed","account":"voice-robin-a1b2c3d4","removed":true,"reason":"removed"}
```

Reply to `speaker.remove`. `removed` is `true` only when the core cleared that voice-introduced account's memories,
marked moments, alarms, reminders, timers, and open-connection histories safely; `reason` is
`removed | no_memories | refused | unsupported_store`.

### `listening.mode`

```json s2c
{"type":"listening.mode","turn_id":"t-0004","mode":"wake_word"}
```

Gateway devices only, during a turn, before its `reply.done`. The household brain's `set_listening_mode` tool ran for
an identified adult and asks the client to change how it listens **for the rest of this call**: `wake_word` (a turn
counts only after a wake phrase, then a conversation window stays open) or `always` (every utterance is a turn).
It is session state held by the client in memory; the server stores nothing and a new call starts from the site
configuration. A client that does not know the type ignores it. The client still decides: a client never raises
anyone's authority on this message, and a refused request (guest, child, unknown or demoted speaker) sends nothing.

### `turn.acting`

```json s2c
{"type":"turn.acting","turn_id":"t-0004"}
```

Gateway devices only, at most once in a turn: a tool that changes something (a light, a timer, music, a reminder) has begun. A
voice client whose user speaks meanwhile lets this turn finish and tells its answer with the next one, where it would otherwise
send `turn.cancel`: a cancelled turn takes back its timers. A client that does not know the type ignores it.

### `stream.play`, `stream.control` and `stream.state`

```json s2c
{"type":"stream.play","stream_id":"st-0a1b2c3d","url":"/stream/AbCdEfGhIjKlMnOpQrStUvWx","kind":"audiobook","title":"The Quiet Harbour","volume":60}
```

```json s2c
{"type":"stream.control","stream_id":"st-0a1b2c3d","action":"pause"}
```

```json c2s
{"type":"stream.state","stream_id":"st-0a1b2c3d","state":"playing","position_s":941.5,"volume":60}
```

Sound to play on the device that asked. `url` is always a path on this server, for this connection's session only and gone with it: the
address and key of the music or book server are never sent. Only a client whose `hello` lists `stream` in `audio_out` gets it.
`kind` is `music | audiobook | ebook | radio`; `action` is `pause | resume | stop | volume`; `state` is `playing | paused | stopped | ended | error`,
sent on a change and every 10 s while it plays. `playing` means that sound comes out: "it is playing" is said only after it.
`position_s` counts from where the stream began, plus `seek_s` if there was one. A `stream.state` is never answered; one with a
`stream_id` that this connection was not given is ignored.

### `error`

```json s2c
{"type":"error","code":"busy","message":"a turn is already in progress","fatal":false,"turn_id":"t-0003"}
```

`code`: `bad_message | unsupported_protocol | unauthorized | too_large | rate_limited | busy | turn_state |
no_audio | internal`. `message` is for logs and never contains a secret or the offending payload. Before
`hello.ok` every error is fatal. After it: `bad_message`, `busy`, `turn_state`, `no_audio`, `internal` are not;
`too_large`, `rate_limited`, `unsupported_protocol`, `unauthorized` are. A fatal error is followed by a close:

| Close code | Meaning |
|---|---|
| 1000 | normal |
| 1009 | a frame over the size limit |
| 4400 | `bad_message` before hello |
| 4401 | `unauthorized` (unknown device, wrong token; the same answer for both) |
| 4408 | no `hello` within `hello_timeout_s` |
| 4426 | `unsupported_protocol` |
| 4429 | `rate_limited` |

## Privacy and identity

The effective mode of a turn is the **most restrictive** of: device default, user default, the spoken phrase on the
final transcript, and the client's `privacy_hint` (D26). `guest` is true if the device record says shared or has no
linked profile (D29) or the hint says `guest`; `child` comes only from the device record (D13). A hint of `normal`,
a missing hint, or invented fields change nothing. Because audio turns are transcribed on the server, the spoken
phrase is evaluated server-side; a client-side transcript (iOS on-device STT) is advisory only and not part of v1.

## Limits

Defaults (`onmysayso_protocol.messages.LIMITS`); the server may state stricter numbers in `hello.ok.limits`.

| Limit | Default |
|---|---|
| time from connect to `hello` | 5 s |
| text frame | 16 KiB |
| `turn.start.text` | 2000 chars |
| `turn.start.spoken_question` | 200 chars (only with `turn_source: "followup"`) |
| binary audio frame | 64 KiB |
| audio per turn | 60 s |
| JSON messages after hello | 20 per second (burst 2x) |
| sustained audio upload | 96000 bytes per second (real time is 32000) |

After ten wrong tokens for one device from one address, that address gets one try for it in six seconds (`rate_limited`, also for the right
token); the core's own machine is exempt.

Exceeding a limit: an oversize frame is `too_large`; a rate over the limit is `rate_limited`; both are fatal.
A turn that reaches `max_turn_audio_s` gets `error{too_large}` (non-fatal) and is ended as if `turn.end` came.
Servers also bound pre-hello work (one hello, nothing else) and pending bytes per connection.

## Pairing and edges (outside this protocol)

Tokens come from pairing (an admin page, QR; D18) and live in the device's secure store (Keychain on iOS;
the web page keeps its token in `localStorage` only if the user ticks "remember"). The core stores token hashes.
Reaching the core: `wss://` on the tailnet name (`tailscale cert`) or through an edge that forwards only `/ws`,
adds a short-lived signed connect ticket and rate limits, and keeps no audio or transcripts at rest (research §5).
The edge must pass `Origin` through, so the origin allowlist is still the core's.

## Not in v1

Opus uplink or downlink, on-device transcripts (`device_transcript`), hands-free state events, TTS credit and
backpressure frames, history `GET`, the multi-endpoint notify registry, token rotation. Each is additive.
