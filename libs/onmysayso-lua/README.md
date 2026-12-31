# onmysayso-lua

Shared sandboxed Lua 5.4 VM (`lupa==2.9`) used by `onmysayso-programs` and `core-py`'s Lua policy engine.
Each VM starts with an allowlist-only environment, text-only chunk loading, instruction-count and memory
limits, and memory-safe host callbacks. No internal dependencies.

## Public API
- `onmysayso_lua.sandbox` (re-exported from `onmysayso_lua`): `create_vm`, `LuaVM`, `is_sequence_keys`,
  `load_lupa`, `INSTRUCTION_LIMIT_SENTINEL`.

`lupa` is imported lazily inside `load_lupa` / `create_vm`, so callers that never execute Lua never load it.

## Standalone
```
git clone --filter=blob:none --sparse https://github.com/bglusman/onmysayso.git && cd onmysayso
git sparse-checkout set libs/onmysayso-lua
uv run --package onmysayso-lua pytest libs/onmysayso-lua/tests
```

From a full checkout: `./scripts/check --lib onmysayso-lua`.
