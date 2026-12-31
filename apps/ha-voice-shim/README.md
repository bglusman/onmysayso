# ha-voice-shim

Ollama-API server (`/api/tags`, `/api/show`, `/api/chat`, `/api/pull`) so Home Assistant's stock Ollama
conversation integration can use local oMLX Qwen. HA keeps executing tools itself; the shim filters them and, on the router fast path below, runs some skills itself.

- `allowlist.py`: read-only tools (GetLiveContext, GetDateTime, todo get_items) may reach every exposed entity (GetLiveContext is then offered only to a device-basis adult, see the identity settings); state-changing tools are lights, media players and one Apple TV script. Exact sets pinned by a test. Every targeted write needs a target (name, area, floor or device_class); `HassTurnOn/Off` `domain` is forced into light and media_player.
- `translate.py`: Ollama chat <-> OpenAI chat; spoken-style persona; off-list tool calls are dropped.
- `server.py`: the HTTP handler; an upstream failure becomes a short spoken apology.

Run: `OMLX_API_KEY` from the
environment (never logged), `SHIM_HOST` `127.0.0.1` (the default) or the one address that only the voice agent reaches, `SHIM_PORT` 11500, `ONMYSAYSO_MODEL` the oMLX model id.

This is the older way in, kept for homes that already use it; the core (`core-py`) replaces it. It has no login and
does not check who sends the `user` field: see "What is not protected" in [`SECURITY.md`](../../SECURITY.md).

## Router fast path (2026-12-14)

Each new user utterance (a request whose last message is a user message) is routed by the demo's hedged router (hosted
Jev raced against the local Qwen router, 1.5 s budget, text only) before the LLM. A confident skill runs in the shim
with no LLM call: timers, weather, the clock, and lights in a named room (HA REST, same write allowlist: lights only,
a target required). Anything else, ambiguous or declined, goes to the LLM as before, with HA's tools plus the shim's own
`get_time`, `weather`, `memory_search`, `remember` and (normal turns only) `set_timer`, `query_timer`, `list_timers`
and `cancel_timer`; the system prompt carries a "what you can do" section generated from those registries. Requests that carry tool results are never routed.

- `SHIM_ROUTER_MODE`: `hedged` (default), `hosted`, `local`, or `off` (the old behaviour, the rollback switch).
- Identity tiers (off by default): `SHIM_IDENTITY_MODE` off|learn|enforce,
  `SHIM_DEVICE_PROFILE` personal|shared|child (decides alone with the mode off), `SHIM_DEGRADE_ON_NON_ADULT`,
  `SHIM_DEGRADE_ON_NON_OWNER`, `SHIM_RAISE_ON_ADULT_MATCH`, `SHIM_UNKNOWN_VOICE`, `SHIM_DEVICE_ID` (default empty, matching
  the STT step), `SHIM_IDENTITY_PROFILES` (the .npz profile store), `SHIM_IDENTITY_LOG` (decision records, no text) and
  `SHIM_IDENTITY_OWNER` (the profile label of the device owner; needed for `SHIM_DEGRADE_ON_NON_OWNER`) and
  `SHIM_IDENTITY_THRESHOLD`, `SHIM_IDENTITY_MARGIN`, `SHIM_IDENTITY_MIN_SECONDS` (default 1: a shorter clip is never an adult),
  `SHIM_IDENTITY_SHORT_SECONDS` and `SHIM_IDENTITY_SHORT_BONUS` (read by `Policy.from_env`, the single source the STT-side step must use too; a non-finite value stops startup). Applies with `SHIM_ROUTER_MODE=off` too. `SHIM_DEGRADE_ON_NON_OWNER` stops startup unless `SHIM_IDENTITY_OWNER` names a profile in `SHIM_IDENTITY_PROFILES`. Hermes is reachable only by a turn the device itself makes an adult. `device` is one constant per shim process, not per satellite. **Do not rely on:** per-satellite profiles; the second factor outside spoken directives and private `memory_search` (and not at all with the mode off); HA local intents (they never reach the shim); the HA system prompt, which passes through unchanged for every tier. **Warning:** `learn` and `enforce` need an STT-side `SpeakerIdStep` in the process feeding the shim's ledger; none ships wired yet, so with identity on and no feeder every turn resolves as an unknown voice (restricted in `enforce`). HA's `GetLiveContext` tool reads
  every exposed entity and bypasses the `onmysayso_tools` read denylist, so only a device-basis adult is offered it.
- `SHIM_DEFAULT_USER` (default `robin`): HA passes no user identity to the Ollama agent, so every utterance counts as this
  user for memory (`remember`, `memory_search`) and is logged in the `user` field.
- Credentials, from the environment and never printed: `OPENCODE_GO_API_KEY` or `OPENCODE_API_KEY` (hosted Jev),
  `HOME_ASSISTANT_TOKEN` and `HOME_ASSISTANT_URL` (skills), `OMLX_API_KEY`. `SHIM_HA_DRY_RUN=1` logs device calls, sends none.
- Decision log: `~/ha-voice/logs/route.jsonl`, one line per utterance (fields in `routelog.py`; transcripts kept for full-adult turns only: an off-the-record turn and every turn below the
  full-adult tier (child, teen, household, guest, unknown) store no text or reply, and an off-the-record turn also has no conversation id or decline note; private and off-the-record rows are never offered for labelling). Summary: `python -m ha_voice_shim.route_report` (counts, latency percentiles, skill versus LLM
  rate, low-confidence list); `--label-template FILE` then `--append-labeled FILE` feeds owner labels into `intents.jsonl`.


## Timers and announcements

Timers are kept in a stdlib sqlite3 file and survive a restart. HA's conversation API is request/response and cannot
push into the chat, so when a timer is due the shim announces it by calling HA services itself, on targets you
configure (none are built in; the examples are placeholders):

- `SHIM_TIMER_DB` (default `~/ha-voice/timers.sqlite`): the timer file.
- `SHIM_ANNOUNCE_NOTIFY`: a Home Assistant notify service for a phone push, e.g. `notify.mobile_app_example_phone`
  (the `notify.` prefix is optional).
- `SHIM_ANNOUNCE_TTS_ENGINE` and `SHIM_ANNOUNCE_MEDIA_PLAYER`, set together: speak through `tts.speak` with that engine
  entity (e.g. `tts.example_engine`) on that player (e.g. `media_player.example_speaker`).

Either target, both or neither. With neither, startup logs a warning and the timer reply says "I'll note it, but nothing
is set up to announce it." The announcement is short ("Your pasta timer is done."). A malformed value stops startup. A
timer that came due while the shim was down fires once at startup as "(late)", and a timer never fires twice (it is
claimed in the database before it is announced, so a refused announcement is logged, not retried later). An
off-the-record turn stores no label ("Your timer is done."). A timer set on a private or off-the-record turn is kept in
memory only, never written to the timer file: it still announces, but is lost if the shim restarts. When nothing can be
announced (no target, HA in dry-run or without a token), timers that came due while the shim was down are left alone
rather than marked fired, so they can still fire "(late)" after a target is configured and the shim restarts. `SHIM_HA_DRY_RUN=1` logs the announcement calls and sends none.
The service call goes through the same `HOME_ASSISTANT_TOKEN` and `HOME_ASSISTANT_URL` as the other skills.

## Hermes fall-through (opt-in)

A turn that starts "ask Hermes" (or a phrase in `HERMES_TRIGGERS`, comma-separated, which replaces the default) goes to
Hermes's voice agent over its OpenAI-style `/v1/chat/completions`, bypassing the router and the local model. Off unless
`HERMES_API_URL` is set (the agent's API root, any path prefix included; the site config supplies it). `HERMES_API_KEY`
is the bearer key, environment only and never logged. `HERMES_TIMEOUT` (default 15 s) bounds the whole call; on a timeout,
an error or an empty reply the turn continues locally with the trigger removed and the reply starts with a spoken notice.
It needs the fast path (its privacy rules): a private or off-the-record turn is never sent, and with `SHIM_ROUTER_MODE=off`
Hermes is off, and `SHIM_ROUTER_MODE=local` (local-only) never sends to it either: the turn is answered locally with a spoken
notice. A redirect from Hermes is never followed (the bearer key must not be re-sent). At most four Hermes calls can be stuck
at once; after that a turn falls back at once. The route log gains `backend` (`skill`, `qwen`, `hermes`), `hermes_ms` and `hermes_error`.

## Voice rooms: the profile in the request's `user` field

`/v1/chat/completions` (the LiveKit agent's endpoint) reads the OpenAI `user` field as the profile of the account that
spoke (`adult`, `teen`, `child`, `guest`, `household` or `unknown`). The shim may only LOWER a room turn with it: the base is
the identity layer's access (or the personal device default) intersected with the named profile and with the shared-channel
ceiling (no high-harm capability, never the device owner, never restorable by a second factor). A missing, non-string or
unknown value is `unknown`. A room turn is routed locally and private, and logged with no utterance text, no name and no
utterance-derived conversation id (a refused spoken directive included). `/v1` is not wired to Hermes.

Known limit: the endpoint does not authenticate who sends the field, so a client that can reach it can name any profile.
Only lowering is possible (a client cannot reach more than the shared-channel ceiling), but a client can claim `adult` for a turn
that the agent had at a lower tier. Keep the shim reachable from the voice agent only (bind it to the agent's network or
loopback; see `deploy/livekit`). The field is not authenticated.
