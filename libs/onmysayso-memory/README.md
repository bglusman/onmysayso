# onmysayso-memory

Conversation memory: a pluggable `MemoryStore` behind one `MemoryPolicy`, and the privacy modes every turn is
checked against (normal, private, off the record; guests). Local only: the log backend is SQLite + FTS5 on
local disk. No internal dependencies.

## Public API
- `onmysayso_memory.memory`: `make_memory(backend, config, open_items)`, `MemoryPolicy`, `MemoryStore`
  (protocol), `LogMemory`, `NoMemory`, `Event`, `Viewer`, `load_config(path)`.
- Privacy: `Privacy`, `privacy_from_config(cfg, user, device)`, `most_restrictive(*modes)`, `mode_flags(mode)`,
  `known_users(cfg)`.
- Other stores plug in by config: `[memory] backend = "package.module:factory"`.

## Zones
Isolated memory zones (`home`, `work`, `demo`, ...): own storage, caches and writer queue per zone, reader ACLs, no
cross-zone reads. Off unless `core-py`'s `[memory]` names both `zones_path` and `people_path` (`examples/` has fake-data samples).
- `storage`, `storage_crypto`, `storage_azure`: `EventStorage` adapters (local SQLite, in-memory, Azure Blob with
  `DefaultAzureCredential` only; optional extras `azure`, `crypto`). Person-private facts never go to a remote zone.
- `zones`: `load_zones_config`, `ZoneRouter` (phrase > Matrix account > device > room/time > default), `ZoneRegistry`.
- CLIs: `python -m onmysayso_memory.honcho_import {export,import-approved}`, `python -m onmysayso_memory.seed`.

## Standalone
```
git clone --filter=blob:none --sparse https://github.com/bglusman/onmysayso.git && cd onmysayso
git sparse-checkout set libs/onmysayso-memory
uv run --package onmysayso-memory pytest libs/onmysayso-memory/tests
```

From a full checkout: `./scripts/check --lib onmysayso-memory`.
