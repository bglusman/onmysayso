# onmysayso-bench

Measurement tooling: the JSONL results recorder every bench writes to, the markdown report, the local
LLM tool-calling bench with its household case sets and scorer.

## Public API
- `onmysayso_bench.results`: `record(name, backend, metrics, ...)`, `record_blocked(...)`, `machine_info()`.
  Rows go to `$HA_RESULTS_DIR`, else `./results/`.
- `onmysayso_bench.report`: `python -m onmysayso_bench.report [RESULTS_DIR]` prints the tables.
- `onmysayso_bench.local_bench`: `python -m onmysayso_bench.local_bench --base URL --model M ...`; pure helpers
  `stream_metrics`, `parse_calls`, `wilson_ci`, `over_cap`, `reasoning_body`.
- `onmysayso_bench.eval_cases`, `.household_cases` (case sets), `.eval_score` (turn scoring).
- `onmysayso_bench.router_eval`: `python -m onmysayso_bench.router_eval --backends ...` scores routers on the
  intents test split and records rows; `onmysayso_bench.replay` re-decides stored scores at new thresholds.
- `onmysayso_bench.hardware`: `python -m onmysayso_bench.hardware --out run.json ...` and `--compare a.json b.json`
  benchmark chat, decision, STT, TTS, speaker embedding, and end-to-end with a privacy-safe report (`docs/BENCHMARKING.md`).

## Standalone
Internal dependencies: onmysayso-router, onmysayso-providers, onmysayso-client, onmysayso-voice.

```
git clone --filter=blob:none --sparse https://github.com/bglusman/onmysayso.git && cd onmysayso
git sparse-checkout set libs/onmysayso-bench libs/onmysayso-router libs/onmysayso-client libs/onmysayso-protocol libs/onmysayso-voice libs/onmysayso-providers
uv run --package onmysayso-bench pytest libs/onmysayso-bench/tests
```

From a full checkout: `./scripts/check --lib onmysayso-bench`.
