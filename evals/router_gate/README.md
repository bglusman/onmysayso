# Skill Router CI Gate (`evals/router_gate`)

Catches regressions in `core-py/household/skill_router.py` (through `run_routed_skill` itself: thresholds, clash groups, unsure/compound handling) in CI without API keys or network access by replaying recorded decision-model option probabilities.

## What the Numbers Actually Mean

- **Corpus split:** 510 requests total — 458 unseen utterances from MASSIVE en-US v1.1 and **52 requests made up by us** (`own_cases.jsonl`, covering timers, announcements, alarms, reminders, books and edge cases).
- **Doing nothing would score 53.3%:** **272 of 510** requests need no skill (`"none"`), so overall accuracy is misleading.
- **The two numbers that matter (and what the gate watches):**
  - **Asked for a skill and got it:** **214 of 238 (89.9%)** — this is also the `routing_accuracy` scorecard value, with `n = 238`. Of the requests we did not write ourselves: 177 of 201 (88.1%).
  - **A skill started that should not:** **0 of 272 (0.0%)**.

## Re-record (requires decision-model access)

Set `OPENCODE_GO_API_KEY` (or `OPENCODE_API_KEY`) and run without flags to refresh exactly the missing and stale rows in place:

```sh
.venv/bin/python -m evals.router_gate.record
```

- **In-place & idempotent:** refreshes only missing and stale rows (replacing them in place under the 400 KB cap) and updates `baseline.json`; running it a second time sends 0 requests.
- **Re-sample MASSIVE from scratch:** pass `--massive /path/to/massive/en-US.jsonl` (up to 25 per served intent, seed 42, plus `own_cases.jsonl`).
- **Local model:** pass `--backend local --local-url http://127.0.0.1:PORT --model MODEL`.
- **Update the scorecard row:** after recording, run:

```sh
.venv/bin/python -m evals.scorecard produce --only routing_accuracy --write --date YYYY-MM-DD
```

## Replay & Gate Rules (CI, offline)

```sh
.venv/bin/python -m evals.router_gate.replay
.venv/bin/python -m pytest tests/test_router_gate.py
```

- **Regression gate:** watches "asked for a skill and got it" and "a skill started that should not" (never the overall share), failing if either regresses by more than 1 case vs `baseline.json`. The made-up fixture in `tests/data/` is also replayed with the code's own default thresholds.
- **Identity & staleness:** every row hashes the exact request sent (`ROUTER_MODEL`, `state`/text, instructions, and options in order); another model marks every row stale. While some rows are stale, the fresh rows are still checked against the baseline for those same rows. **After a change of the wording, the options, their order or the model** CI fails until you commit the note that `.venv/bin/python -m evals.router_gate.replay --note-stale` writes (`stale_since.json`; it needs no key and no network). From that day it warns for **14 days**, then it fails until somebody with a key has recorded again. A second note gives no more time; recording removes the note. The made-up recording is never stale: its answers are taken as given to today's wording.

## What This Does Not Measure

- **Speech & ASR errors:** typed text only (see `evals/audio` and SLURP).
- **Addressed / false-wake gating:** every request is assumed addressed (see `evals/addressed`).
- **Argument parsing & device execution:** measures skill routing only, not `read_args`, light targets, or Home Assistant actions (see `evals/lights`, `evals/massive_forms`).
- **The chat model after a miss:** a miss falls through to the chat model (see `evals/models`).

## Dataset Licence & Source

Sampled utterances from [MASSIVE en-US v1.1](https://github.com/alexa/massive) (Amazon Science; mirror on [Hugging Face](https://huggingface.co/datasets/AmazonScience/massive)) are used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the sampled requests are stored in this repository.
