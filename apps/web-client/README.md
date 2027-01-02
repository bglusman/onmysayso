# web-client

A mock server and a static page for the client protocol (`docs/interfaces/client-protocol.md`, types in
`libs/onmysayso-protocol`). The page is a hold-to-talk button plus a chat pane; the server answers with canned
text and a generated tone. It exists so that the page and other clients have something to talk to without the real core. No models, no hosted calls, nothing stored.

## Run it (localhost)

```
uv run --package web-client web-client            # http://127.0.0.1:8765/
uv run --package web-client web-client --port 9000 --time-scale 600
```

Open `http://localhost:8765/` (`localhost` counts as a secure context, so the microphone works there). Open
"Device", enter a mock device and connect. The mock pairs three fake devices (these are not secrets):

| Device id | Token | Resolves to |
|---|---|---|
| `web-alice` | `mock-alice-token` | adult, personal: user Alice, normal |
| `web-kitchen` | `mock-kitchen-token` | shared: guest (marker on every reply) |
| `web-kid` | `mock-kid-token` | child profile: private by default, local only |

Try: type "set a timer for 2 minutes" (the timer notice arrives after 2 s: `--time-scale 60` runs timers 60x
faster); type "this is off the record" (the badge tightens when the transcript is judged); pick "private" in
"Ask for" (a hint only tightens: on `web-kid` choosing "normal" changes nothing). Click "Enable microphone"
(a user gesture, so iOS Safari allows sound and the permission prompt has its own click), then hold the big button:
the server replies with a canned transcript of how much audio it heard and a two-note chirp.

Against the real core (`core-py/endpoint.py --config`) nothing is canned: what is said is heard by the `stt` server of the
household settings and the answer is spoken by the `tts` one (see `core-py/README.md`).

The page keeps the microphone track silent unless the button is held, but the browser's recording indicator stays
on while the microphone is enabled; "Turn microphone off" stops the tracks. The device token lives in memory and
in `localStorage` only if "Remember on this device" is ticked.

## Phones and other machines

Browsers expose the microphone only on a secure origin: `https://` or `localhost`. A phone cannot use
`http://<lan-ip>:8765`. For a phone later:
- `tailscale cert <name>.<tailnet>.ts.net`, and serve it over TLS, or
- put the page behind the edge's HTTPS (Caddy forwards only `/ws` and the static files, passes `Origin` through).

The mock itself speaks plain HTTP and refuses to bind beyond loopback unless you name the page's exact origin
(`--allow-origin https://studio.example.ts.net`); put TLS in front of it with a reverse proxy.

## What it enforces (and tests)

Origin allowlist (exact origins; no `Origin` means a native client, held to the token), no query string on `/ws`,
token only in `hello` (constant-time compare, never logged), hello timeout, frame size and rate limits, one turn
at a time, server-derived mode/guest/child with hints that only tighten, security headers and a CSP with no inline
script. `tests/test_server.py` (protocol behaviour, in-process ASGI), `tests/test_static.py` (files served,
nothing else), `tests/test_rules.py` (source rules with seeded violations), `tests/test_live.py` (real uvicorn and
a real WebSocket client).

## Left for the real endpoint

The real core does pairing, TLS, STT/LLM/TTS and the memory policy. The mock has none of them, nor has it speaker-driven identity, audio credit and
backpressure for slow clients, the hands-free switch, the multi-device notify registry, and the manual iPhone and
Android check. The JavaScript is syntax-checked by Node when it is installed (`tests/test_js.py`) but is not
executed by the tests: capture, resampling and playback need a browser and a microphone, so check them by hand.
