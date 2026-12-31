# Decision-Model Routing Comparison (MASSIVE en-US Pilot)

Published 2026-12-29. All figures are aggregates over public text; no household logs or private data were used.

Credit: **MASSIVE** en-US (Amazon, CC BY 4.0).

---

## What to pick (today)

- **Best hosted:** **`jev-1.14`** — tied on accuracy (**0.832**), lowest false-confident rate (**1.9% / 1.8%**), and shortest tail latency (**155 ms p50 / 231 ms p95**). `gemini-decision-2` (0.834, 223/470 ms) is essentially tied on accuracy and safety with ~2x slower p95.
- **Best local so far:** **`winnow:e4b`** (0.750 accuracy, **598 ms p50 / 603 ms p95**) — **not good enough to replace hosted yet** because it was confidently wrong **17.8%** of the time on withheld skills.
- **Next local test:** grouped/two-round routing (few options per call, `"none"` at any round falls through to the chat model) so smaller models stay inside option limits and don't overcommit on withheld skills.

---

## Method

- **Dataset:** MASSIVE en-US, fixed seed **42**, **452 test requests** per model.
- **Task:** 20 pretend skills with **4 deliberately withheld** (17 options offered: 16 active skills + `none`).
- **Thresholds:** tuned on dev split — all hosted models picked **0.7 confidence / 0.2 margin** (matching the core's defaults).
- **Metrics:** accuracy (with 95% CI), false-confident route rate on **withheld** skills and **uncovered** requests, end-to-end delay p50 / p95 ms.
- **Caveats / limits:** requests are **typed** (no ASR errors yet — a stage with SLURP is still to come), skills are invented, and single-run hosted latency depends on network/provider load.

---

## Results

### Hosted (through OpenCode Go, measured from the test core, 2026-12-28)

| Model | Accuracy (95% CI) | False confident: withheld / uncovered | Delay p50 / p95 (ms) | Errors |
| --- | --- | --- | --- | --- |
| **`jev-1.14`** | **0.832** (0.80–0.87) | **0.019 / 0.018** | **155 / 231** | 0 |
| `gemini-decision-2` | **0.834** (0.80–0.87) | 0.019 / 0.018 | 223 / 470 | 0 |
| `jev-1.16` | 0.827 (0.79–0.86) | 0.019 / 0.035 | 163 / 335 | 0 |

Accuracy across all three hosted models is a statistical tie; `jev-1.14` has the shortest p95 tail.

### Local (M1 Max 64 GB, measured over LAN)

| Model | Runtime | Accuracy (95% CI) | False confident: withheld / uncovered | Delay p50 / p95 (ms) | Notes |
| --- | --- | --- | --- | --- | --- |
| `winnow:e4b` | Ollaya | 0.750 (0.71–0.79) | **0.178** / 0.035 | 598 / 603 | Completed (17 options over LAN; 1 yes/no question on the same machine measured **279 ms**); high false-confident rate on withheld skills |
| `decider:2b-vision` | Ollaya | — | — | — | `422 TOO_MANY_OPTIONS` at 17 options (needs two-round/grouped selection) |
| `nemotron-3.5-decision` | Ollama 0.40.26* | — | — | ~1600 (p50) | 53 timeouts; incomplete, too slow to route with |
| `d3.1-nano` | Ollama 0.40.26* | — | — | timeout | Requests never returned (100–120 s) |
| `pplx-decider-flash` | Ollama 0.40.26* | — | — | timeout | Requests never returned (100–120 s) |

*\*Ollama 0.40.26 was run beside the installed 0.35.1 and removed afterwards; installed 0.35.1 did not load those three models.*

---

## Remaining work

1. Pretend-skills run over MASSIVE to publish a **ranked backlog of unserved requests**.
2. **SLURP** stage (real spoken audio, CC BY-NC testing only) to measure ASR-error degradation.
3. Flat vs. **grouped / batched** skill selection on the same 452-request set.
4. Router measured as a **full first stage** (share handled without a chat model, wrong confident routes, delay, cost) alongside the chat-model comparison (`docs/eval/2026-12-29-chat-models.md`).
5. More repeats and a **human-calibrated second judge** for the chat models.
