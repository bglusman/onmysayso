# onmysayso-tools

The general agent and everything it may call. Hard limits live in code here: privacy-gated tool offers, a
fetch that refuses private and local targets, and a Home Assistant client that can only write allowlisted
entities. Depends on onmysayso-memory, -router, -voice and -providers.

## Public API
- `onmysayso_tools.agent`: `Agent` (system prompt + memory + tool loop), tool chats `GoToolChat`,
  `OpenAIToolChat`, `OllamaToolChat`, `FallbackToolChat`, `make_local_tool_chat`, `new_turn_id`.
- `onmysayso_tools.tools`: `ToolContext`, `Tool`, `offered(private, child)`, `dispatch(name, args, ctx)`,
  `guarded_get`, `check_target`, `FetchRefused`, `PrivacyRefused`, `search_provider`.
- `onmysayso_tools.ha`: `HaClient`, `check_allowed`, `check_readable`, `AllowlistError`, `HaError`.
- `onmysayso_tools.mcp`: `StdioClient`, `HttpClient` (Model Context Protocol: list and call the tools of one server), `McpError`.
- `onmysayso_tools.logic`: `plan_action`, `Action`, `TimerManager`, `is_private`, `strip_wake`,
  `describe_duration`, `describe_timers`.

Skills are declared in `skill_spec.py` and `form.py`; what to do when two overlap: `docs/interfaces/skill-offers.md`.

Architecture rules (tests/test_architecture.py) pin the fetch guard and the HA allowlist.

## Standalone
```
git clone --filter=blob:none --sparse https://github.com/bglusman/onmysayso.git && cd onmysayso
git sparse-checkout set libs/onmysayso-tools libs/onmysayso-memory libs/onmysayso-router libs/onmysayso-voice \
  libs/onmysayso-providers
uv run --package onmysayso-tools pytest libs/onmysayso-tools/tests
```

From a full checkout: `./scripts/check --lib onmysayso-tools`.
