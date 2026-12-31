# onmysayso-protocol

The one WebSocket contract every client speaks (web page, iOS app, watch, satellite): typed messages, strict
parsing of what a peer sends, and the limits both sides enforce. Standard library only; no internal
dependencies, no network code (it never opens a socket). Spec with examples: `docs/interfaces/client-protocol.md`
(`tests/test_client_protocol_contract.py` parses every example in it; it lives at the repo root because a
standalone lib checkout has no `docs/`).

## Public API
- `onmysayso_protocol.messages`: `PROTOCOL_VERSION`, `Hello`, `TurnStart`, `TurnEnd`, `TurnCancel` (client to
  server); `HelloOk`, `Mode`, `TranscriptPartial`, `TranscriptFinal`, `ReplyText`, `ReplyAudio`, `ReplyDone`,
  `Notify`, `Error` (server to client).
- `parse_client(text)` / `parse_server(text)`: JSON text to a message, or `ProtocolError(code, detail)`.
  `encode(msg)`: message to JSON text. Unknown fields are ignored (additive changes keep the version).
- `MODES`, `tighten(derived, hint)`: privacy modes, least to most restrictive; a hint can only raise the mode.
- `LIMITS`, `CLOSE_CODES`, `ERROR_CODES`, `CLIENT_KINDS`: the numbers and names in the spec.

## Standalone
```
git clone --filter=blob:none --sparse https://github.com/bglusman/onmysayso.git && cd onmysayso
git sparse-checkout set libs/onmysayso-protocol
uv run --package onmysayso-protocol pytest libs/onmysayso-protocol/tests
```

From a full checkout: `./scripts/check --lib onmysayso-protocol`.
