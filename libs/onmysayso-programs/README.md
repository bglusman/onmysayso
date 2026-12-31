# onmysayso-programs

Sandboxed Lua 5.4 runtime (via `onmysayso-lua`) for short multi-step tool-chaining programs. Each run uses a fresh
isolated Lua 5.4 VM with an allowlist-only environment, text-only chunk loading, instruction-count and
memory limits, cancellable `sleep`, and privacy-strict structured logging. Depends on `onmysayso-lua`.

## Public API
- `onmysayso_programs.runner`: `run_program(source, host, limits, cancel_event, *, clock, wait_fn)`.
- `onmysayso_programs.types`: `HostTools`, `ProgramLimits`, `ProgramResult`, `ProgramErrorCode`, `ClockFn`,
  `WaitFn`.
- `onmysayso_programs.registry`: `ActiveProgramRegistry`.
- `onmysayso_programs.schema`: `PROGRAM_TOOL`, `program_schema`.

`lupa` is imported lazily inside `run_program`, so callers that keep programs disabled never load it.

## Standalone
```
git clone --filter=blob:none --sparse https://github.com/bglusman/onmysayso.git && cd onmysayso
git sparse-checkout set libs/onmysayso-programs libs/onmysayso-lua
uv run --package onmysayso-programs pytest libs/onmysayso-programs/tests
```

From a full checkout: `./scripts/check --lib onmysayso-programs`.
