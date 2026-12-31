# General-Household Scorecard

One-command view of the 8 general-household metrics from `docs/ROADMAP.md` section 1.
The default command runs nothing slow: it reads and validates JSON files in `docs/eval/scorecard/`.

## View

```sh
.venv/bin/python -m evals.scorecard
.venv/bin/python -m evals.scorecard --markdown
.venv/bin/python -m evals.scorecard --date 2027-01-05 --compare 2026-12-29
```

Each row shows the value, `n`, comparison (`↑` better, `↓` worse, `cannot tell at this n`, `no interval`, or `measured differently`), and limits.

## Add a result file

```sh
.venv/bin/python -m evals.scorecard add \
  --date 2027-01-05 --metric first_audio_s --method latency-voice-turn-v1 \
  --value 2.4 --n 200 --part ci_low=2.1 --part ci_high=2.7 \
  --limits "Voice turn speech end to first audio queued across 200 turns." \
  --source "evals/latency/report.py"
```

Writing refuses to overwrite an existing file without `--replace`, refuses to overwrite a measured value with `null`,
and requires `--date` so `2026-12-29` is never a default target.

Validation enforces:
- fixed `unit` and `better` per metric, and `n > 0` for measured values
- versioned `method` (`<id>-v<number>`) and optional `cases_hash` (12–64 hex chars)
- single named `stage` for measured multi-stage metrics (`false_wake_per_hour`, `missed_request_rate`); stages are never summed
- fixed `parts` names per metric; `ci_low`/`ci_high` must be paired and bracket `value`; bucket counts are paired `<bucket>_passed`/`<bucket>_total` whole numbers (shown as `family 1/1`, never a bare rate); hand-entered rates must fit their counts when both are present
- `source` is a repo path that exists, a repo command, or `#1`
- `commit` is a hex hash that exists in git (`show` still renders the rest of the scorecard and marks only the row whose commit is unreachable)
- `method`, `limits`, and `source` are privacy-scanned with `checks.privacy_scan` (also splitting slugs at `-` and `_`); `limits` is one sentence with no quotes, absolute paths, street addresses, or URLs/emails/IPs; without a names list, `add` and `produce` print a one-line notice that the name check was skipped

## Test-driven producers

```sh
.venv/bin/python -m evals.scorecard produce --only routing_accuracy
.venv/bin/python -m evals.scorecard produce --only false_refusal_rate
.venv/bin/python -m evals.scorecard produce --only task_completion conversation_survives
```

Pass `--write --date YYYY-MM-DD` to write files.
- `routing_accuracy`: replays `evals/router_gate/recording.jsonl` offline through `core-py/household/skill_router.py` (`router-gate-replay-v1`, with `cases_hash`); value is asked-for-a-skill-and-got-it over the skill-request subset (`n = 233`).
- `false_refusal_rate`: runs the homonym corpus in `tests/test_household_contracts.py` and keeps skipped cases counted.
- `task_completion` and `conversation_survives`: run `apps/esphome-satellite/tests/test_scenes.py` grouped per scenario (all variants must pass), reading `@pytest.mark.scorecard(kind=..., followup=..., person=...)` from JUnit XML properties. `conversation_survives` holds only contextual follow-up scenarios, never close/stop/silence scenes.

## Comparison rules

- Different `unit`, `method`, `stage`, or `cases_hash` prints `measured differently`.
- Rates require matching non-null `cases_hash` and use Wilson score 95% intervals.
- `false_wake_per_hour` uses Poisson 95% score intervals (exact upper bound at zero).
- Continuous latency metrics use `parts.ci_low` and `parts.ci_high` from the data; without them the row prints `no interval`.
- Overlapping intervals print `cannot tell at this n`.
