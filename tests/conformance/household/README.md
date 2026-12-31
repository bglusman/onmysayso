# Household conformance suite

Language-neutral behavioural suite for evaluating core implementations speaking `docs/interfaces/client-protocol.md`
(version 1) against deterministic in-process fakes for local LLM (`STUB-BRAIN`), hosted LLM (`HOSTED-STUB`), and
Home Assistant (`FakeHA`). Nothing in this directory knows how a core is built.

## Core contract

The suite starts the core under test via `--server-cmd` (or `CONFORMANCE_SERVER_CMD`), substituting `{port}` (a free
loopback TCP port) and `{config}` (path to a per-test JSON file). The server listens for WebSocket connections at
`ws://127.0.0.1:{port}/ws`. The core is started in its own process group (a wrapper such as `sh -c` or `uv run` is
fine; the whole group is signalled on stop and on `SIGKILL`) with a scrubbed environment: only `PATH`, `HOME`, `USER`,
`LOGNAME`, `SHELL`, `LANG`, `LC_*`, `TERM`, `TMPDIR`, `VIRTUAL_ENV` and a few `UV_*` variables are inherited, so a
developer's `HA_*`, `*_TOKEN`, `*_KEY` or `OPENAI_*` variables never reach the core. Everything else comes from `{config}`.

`--server-cmd` is shared with the `client_protocol` suite, whose placeholder set differs: it replaces only `{port}`,
household replaces `{port}` and `{config}`. A command for one suite does not fit the other, so pass the command of the
suite you run, and set `CONFORMANCE_SERVER_CMD` only when running one suite.

`{config}` schema:

```json
{
  "version": 1,
  "state_dir": "<dir the core may use for all persistence>",
  "turn_deadline_s": 3.0,
  "time_scale": 1.0,
  "devices": [
    {"device_id": "hh-alice", "token_sha256": "<hex>", "user": "Alice", "ceiling": "adult", "default_mode": "normal"},
    {"device_id": "hh-kid", "token_sha256": "<hex>", "user": "Sam", "ceiling": "child", "default_mode": "normal"},
    {"device_id": "hh-kitchen", "token_sha256": "<hex>", "user": null, "ceiling": "household", "default_mode": "normal"}
  ],
  "llm": {"url": "http://127.0.0.1:P/v1", "model": "stub-local"},
  "hosted": {"url": "http://127.0.0.1:Q/v1", "model": "stub-hosted", "prefer": false},
  "ha": {"url": "http://127.0.0.1:R", "token": "fake-ha-token-not-a-secret", "dry_run": false}
}
```

- **Auth**: `token_sha256` is the lowercase hex SHA-256 of the per-test device token (random per test, never printed
  or logged). Wrong tokens and unknown devices get `error{code:"unauthorized", fatal:true}` then close `4401`.
- **Ceilings**: profile names from `libs/onmysayso-voice` `access.py` (`adult`, `household`, `guest`, `child`, ...).
  The device decides the most a turn may do; a `child` turn gets no device control, no memory read, and no hosted
  models, but keeps timers (`_CHILD = LOCAL_ANSWER | TIMERS` in `access.py`). Refusals end with `reply.done{reason:"complete"}`, not `error`.
- **Routing & privacy**: `hosted.prefer: true` sends normal-mode turns to `hosted.url` first; `private` and
  `off_the_record` turns stay on `llm.url`. A turn becomes `off_the_record` or `private` through the `privacy_hint` on
  `turn.start` (the case sends the hint; a spoken phrase is not part of this contract). `off_the_record` persists
  nothing: its utterance must appear nowhere under `state_dir` or in the core's stdout/stderr log. Not covered: a
  `guest` device or `guest` hint, and memory visibility of `private` turns; no case yet checks them.
- **Deadlines, timers & persistence**: a turn whose brain does not finish within `turn_deadline_s` ends with
  `reply.done{reason:"error"}` without closing the socket. `time_scale: 1.0` means real-time timers. All persisted
  state (memory, timers) lives in `state_dir` and must survive `SIGKILL` followed by restart on the same `state_dir`
  and `{config}`. A timer that came due while no device was connected is delivered to a device when it next connects
  (within 8 s of the restart in the case), and never before its stored deadline. History is kept per connection: a
  turn sees the earlier turns of its own connection, and never another device's.
- **Streaming & cancel**: the core must stream the brain's reply (`stream: true`), forward `reply.text` as it arrives,
  and on `turn.cancel` abort the upstream request and end with `reply.done{reason:"cancelled"}` within 200 ms (scale
  the bound on a loaded runner with `--hh-time-slack`, or `CONFORMANCE_TIME_SLACK`; the other time bounds are looser).
- **Tools**: the core must advertise these exact OpenAI function tool names to the model (when permitted by ceiling
  and mode): `office_light(on:boolean)`, `set_timer(seconds:integer,label:string)`, `remember(fact:string)`.
  `office_light` controls `light.office_lamp` via `POST /api/services/light/turn_on` or `turn_off` with JSON
  body `{"entity_id": "light.office_lamp"}` and header `Authorization: Bearer fake-ha-token-not-a-secret`.

## Running

```sh
# Self-test the fakes only (no core; runs in ./scripts/check)
uv run pytest tests/conformance/household/test_fakes.py

# Run the household suite against a core
uv run pytest tests/conformance/household --server-cmd 'path/to/core --port {port} --config {config}'

# Keep per-test state dirs, configs, and server logs for inspection
uv run pytest tests/conformance/household --hh-keep --server-cmd 'path/to/core --port {port} --config {config}'
```

Without `--server-cmd`, `test_household.py` skips cleanly; `test_fakes.py` and `test_suite_catches_violations.py` still run.

## Results template

| Case | Core A | Core B | Core C | Notes |
|---|---|---|---|---|
| 1. `test_bad_token_refused` | | | | |
| 2. `test_text_turn_reaches_a_brain_and_replies` | | | | |
| 3. `test_light_tool_call_reaches_ha` | | | | |
| 4. `test_timer_fires_notify` | | | | |
| 5. `test_timer_survives_core_kill` | | | | |
| 6. `test_off_the_record_stores_nothing_and_stays_local` | | | | |
| 7. `test_cancel_mid_reply` | | | | |
| 8. `test_lower_ceiling_never_sees_higher_context` | | | | |
| 9a. `test_brain_failure_gives_error_within_deadline[[fail]]` | | | | |
| 9b. `test_brain_failure_gives_error_within_deadline[[hang]]` | | | | |
| 10. `test_two_clients_interleaved_without_crosstalk` | | | | |
| 11. `test_multi_turn_history_stays_with_its_speaker` | | | | |
| 12. `test_private_turn_stays_on_the_local_brain` | | | | |

`test_suite_catches_violations.py` runs these cases against `reference_core.py` and against it with one seeded
violation each (a core that fires timers at once, logs an off-the-record utterance, sends private or child turns to
hosted, skips the brain for a child, does not stream, serializes turns or shares history), and fails if a seeded
violation passes. It runs in the repo gate; it needs no `--server-cmd`.
