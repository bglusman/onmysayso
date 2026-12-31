# False-wake experiment (`evals/addressed`)

Compares ways to ignore an accidental wake through the core's real router code (`core-py/household/skill_router.py` and the drop-exemption logic in `core-py/household/brain.py`):

- **A (`separate`)**: addressed yes/no (`systemone` / `ADDRESSED_INSTRUCTIONS`), then skill route (`choose` / `INSTRUCTIONS`, `NONE_DESCRIPTION`). Current core behaviour.
- **B (`parallel`)**: both calls run concurrently; an ignore aborts the route via `CancelHandle`.
- **C (`integrated`)**: one `choose_option` call over permitted skills, `"none"` (`NONE_DESCRIPTION`), and `"unintentional"`.
- **C2 (`integrated`, second wording)**: same as C with an alternate `"unintentional"` description.
- **C3 (`integrated`, with context)**: same as C, also told the turn's source and the previous reply, as the separate check is.

## Cases

- `cases.jsonl`: 240 made-up, STT-style labelled cases (no real names or human first names), balanced across `tune` and `holdout`, with `hard` flags.
- `--private-cases PATH`: optional uncommitted private cases file. Private records never store utterance text or raw case IDs (IDs are hashed as `priv-<sha256[:12]>`) and reports emit **aggregates only**.
  Refuses `--backend hosted` for `--private-cases` unless `--allow-private-hosted` is explicitly set.

## Running

Hosted decision endpoint (key read strictly from env var name; default `OPENCODE_GO_API_KEY` / `OPENCODE_API_KEY`):

```sh
.venv/bin/python -m evals.addressed.run --backend hosted --model gemini-decision-2 --arms A,B,C,C2,C3 --out /tmp/addressed-runs.jsonl
```

Local systemone-compatible endpoint (optional key env var name):

```sh
.venv/bin/python -m evals.addressed.run --backend local --local-url http://127.0.0.1:8080 --local-model my-model --api-key-env LOCAL_SYSTEMONE_KEY --out /tmp/addressed-runs.jsonl
```

Re-report from an existing append-only JSONL log (latest record per `(private, model, arm, case_id)` wins):

```sh
.venv/bin/python -m evals.addressed.report /tmp/addressed-runs.jsonl
```

Any billing refusal (`BillingSourceError`, HTTP 402, payment/billing/quota error, or non-zero metered cost) stops the run immediately with exit code 3. Completed rows are flushed before exit, so `--resume` continues safely.
