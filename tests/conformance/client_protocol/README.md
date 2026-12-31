# Client-protocol conformance suite

Socket-level checks of `docs/interfaces/client-protocol.md` (version 1) against any server that speaks it. They were
extracted from the in-process tests of `apps/web-client`, so any server implementation is graded by
the same cases. Needs `websockets`, `onmysayso_protocol` and (for the shared privacy-phrase vectors in `privacy_vectors.py`) `onmysayso_memory`; loopback only unless `--allow-non-loopback`.

```
uv run pytest tests/conformance/client_protocol                                  # starts the Python mock, tests it
uv run pytest tests/conformance/client_protocol --ws-url ws://127.0.0.1:8765/ws  # tests a server you started
```

`--server-cmd 'path/to/core --port {port}' [--clean-path]` starts any server itself (a packaged binary, with a clean
`PATH` for the packaged gate), tests it and stops it by PID. `--server-cmd` and `--clean-path` cannot be combined with
`--ws-url` (a usage error): either the suite starts the server or you did.

Options (or the env var in brackets): `--ws-url` [`CONFORMANCE_WS_URL`], `--origin` (default: the page origin of the
URL), `--server-log FILE` (stdout/stderr of the server, scanned for tokens after the server stops; the server must log at
its most verbose level, DEBUG/INFO, to stderr or that file, and an empty log fails; the scan runs last, and a server
started with `--server-cmd` is stopped first so buffered output is flushed, one you started yourself is not), `--slow` (the 60 s audio cap, about
30 s), `--timer-wait SECONDS` (notify of a 2 minute timer; the mock runs timers 60x faster), `-m "not canned"` to
skip cases that need the stub brain's exact replies.

The fixture devices (`web-alice`, `web-kitchen`, `web-kid`, fake tokens in `apps/web-client/README.md`) must be paired
on the server under test. Not covered at socket level (still in `apps/web-client/tests`): a fake clock for limits, the
audio transcriber hook (a spoken phrase on an audio turn), timer cancellation on disconnect, log capture in-process.

`test_suite_catches_violations.py` runs the suite against `fake_servers.py` (a server that loosens a hint, one that
accepts a query string, one that answers hello and then stays silent, one that accepts any valid token for any device, two that leak a token
to the log by logger and by buffered print); it must fail on each.
