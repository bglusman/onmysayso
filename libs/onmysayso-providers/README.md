# onmysayso-providers

Clients for the model APIs the assistant calls: hosted (OpenCode Go, Gemini Live) and on the LAN (DuplexJev
model server, oMLX/Ollama servers). Lowest-level lib: no internal dependencies. Every call here leaves the
process; callers decide whether a turn may use it (privacy modes live in onmysayso-memory).

## Public API
- `onmysayso_providers.opencode_go`: `OpenCodeGo` (`/systemone` decisions and chat in the per-model API mode),
  `api_mode`, `GO_BASE`. Billing guard: every response goes through `check_billing`; anything not billed to
  the Go subscription raises `BillingSourceError`, which callers treat as fatal.
- `onmysayso_providers.gemini_live`: `MODEL`, `URL`, `Session` (raw BidiGenerateContent websocket helpers).
- `onmysayso_providers.duplexjev`: `decide(audio, questions)`, `TURN_Q`, `BARGE_Q`, `MODEL`, `URL`.
- `onmysayso_providers.local`: `studio_key()` (from `OMLX_API_KEY`, never logged), `tcp_reachable(base)`.

## Standalone
```
git clone --filter=blob:none --sparse https://github.com/bglusman/onmysayso.git && cd onmysayso
git sparse-checkout set libs/onmysayso-providers
uv run --package onmysayso-providers pytest libs/onmysayso-providers/tests
```

From a full checkout: `./scripts/check --lib onmysayso-providers`.
