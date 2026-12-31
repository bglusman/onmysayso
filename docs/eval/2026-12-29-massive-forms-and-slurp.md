# MASSIVE Form-Filling Baseline, Grouped Routing, SLURP ASR Errors and Turn-Taking

Published 2026-12-29. All figures are aggregates over
public datasets; no household logs or audio were used.

Credits:
- **MASSIVE** en-US v1.1 (Amazon, CC BY 4.0)
- **SLURP** `test.jsonl` (CC BY-NC, testing only — no audio redistributed)

---

## 1. Key Findings

1. **Rung-0 code-alone form filling works today for `alarm` (`0.750` exact) and reaches `0.702` field recall on `lights` in ~17 ms total** (strict normalized equality; `lights` has 109 extra `device` matches that lower exact rate). Open-text skills (`media` song/artist, `calendar` event/person) need Rung-1/2 extraction.
2. **`grouped_capped10` solves small-model option limits:** flat routing over 59 intents needs **60 options/call** (breaks `decider:2b-vision` at 17 options), whereas `grouped_capped10` keeps **every call ≤10 options** at **2.64 avg calls/turn** (computed from oversized groups; vs. 10.00 calls/turn and 10 final-round options for `batched_tournament_8`).
3. **Real ASR errors hit open-text skills 3× harder (SLURP):** `lights` (**3.6%**) and `alarm` (**3.9%**) rarely lose a slot to ASR, while `weather` (**10.0%**), `media` (**10.1%**), and `calendar` (**13.3%**) suffer far higher entity error rates — and heavy WER (>0.35) corrupts entities **42.5%** of the time.
4. **Turn-taking baseline (a one-off measurement, continuous-prosody 450 ms splice):** Pipecat `LocalSmartTurnAnalyzerV3` (BSD-2, CPU ONNX, zero torch) hit **0.583** `eot_acc` at **49.7 ms p50 / 51.2 ms p95**, beating VoxTurn MPS (**0.500** at **71.2 ms p95**) and Silero silence hang (**0.500** at **0 ms**). Real clips from people who agreed remain the gate before any change in use.

---

## 2. MASSIVE en-US v1.1 — Rung-0 Code-Alone Field Scoring

Reproduce with:
```sh
python -m evals.massive_forms.run --massive /path/to/en-US.jsonl --split test
```

Scoring uses **strict normalized equality** (whitespace-collapsed, case-insensitive; substring containment does not count as an exact match).

### `dev` split (816 matched rows, 11.29 ms total)

| Skill | Rows | Exact | FieldRecall | Wrong | Missed | Extra |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lights` | 73 | 0.192 | **0.595** | 10 | 7 | 55 |
| `media` | 273 | 0.516 | 0.209 | 7 | 122 | 26 |
| `alarm` | 64 | **0.656** | 0.603 | 4 | 19 | 1 |
| `weather` | 126 | 0.540 | 0.642 | 10 | 44 | 12 |
| `calendar` | 280 | 0.346 | 0.268 | 17 | 259 | 7 |
| **OVERALL** | **816** | **0.444** | **0.369** | **48** | **451** | **101** |

### `test` split (1,198 matched rows, 17.38 ms total)

| Skill | Rows | Exact | FieldRecall | Wrong | Missed | Extra |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lights` | 130 | 0.138 | **0.702** | 12 | 13 | 109 |
| `media` | 414 | 0.488 | 0.184 | 16 | 184 | 47 |
| `alarm` | 96 | **0.750** | 0.658 | 5 | 22 | 1 |
| `weather` | 156 | 0.494 | 0.584 | 21 | 58 | 15 |
| `calendar` | 402 | 0.346 | 0.233 | 19 | 379 | 15 |
| **OVERALL** | **1,198** | **0.424** | **0.347** | **73** | **656** | **187** |

*Limit:* Rung-0 code-alone given the gold intent (zero router/decision/chat model calls). Stored at `docs/eval/massive_forms_baseline.json` (outside `docs/eval/scorecard/`) because `evals.scorecard` reserves `routing_accuracy` for intent-routing accuracy.

---

## 3. Flat vs. Grouped Routing (Option-Count Limits)

Across **59 intents** (plus `none`), computed by `evals.massive_forms.grouped_router`:

| Strategy | Max options / call | Avg calls / turn | Notes |
| --- | ---: | ---: | --- |
| `flat` | **60** | 1.00 | Exceeds small local model option limits (e.g. `decider:2b-vision` fails at 17) |
| `grouped_2round` | 14 | 2.00 | 6 top-level groups -> intent within group |
| **`grouped_capped10`** | **10** | **2.64** | Splits oversized groups into <=9 + `none` (2.63 on `dev`, 2.64 on `test`) |
| `batched_tournament_8` | 10 | 10.00 | 9 batches (size 7 + `none`) -> final round of 9 + `none` = 10 options |

---

## 4. SLURP ASR Entity-Error Sensitivity (CC BY-NC, testing only)

Reproduce with:
```sh
python -m evals.massive_forms.slurp_asr --slurp /path/to/slurp/test.jsonl
```

**2,974** utterances / **13,078** real recordings (`unknown_wer`: 0):

| WER bucket | Recordings | Entity errors | Entity error rate |
| --- | ---: | ---: | ---: |
| `clean_wer_0` | 9,253 | 0 | 0.000 |
| `mild_wer_le_0.35` | 2,937 | 859 | **0.292** |
| `heavy_wer_gt_0.35` | 888 | 377 | **0.425** |

| Skill | Rows | CodeExact (clean text) | Recordings | ASR entity error rate |
| --- | ---: | ---: | ---: | ---: |
| `lights` | 127 | 0.142 | 618 | **0.036** |
| `alarm` | 96 | 0.802 | 686 | **0.039** |
| `weather` | 152 | 0.487 | 647 | 0.100 |
| `media` | 410 | 0.490 | 2,108 | 0.101 |
| `calendar` | 399 | 0.363 | 1,639 | **0.133** |

*Limit:* SLURP recordings metadata only (`test.jsonl`, CC BY-NC); `CodeExact` is measured on clean reference text (`sentence`), not ASR transcripts. No audio files are stored or redistributed in this repo.

---

## 5. Turn-Taking Baseline (One-Off Measurement, Synthetic Clips)

Measured once with `pipecat-ai==1.19.0` (12 whole-sentence 450 ms spliced clips; the script is not in this repository):

| Detector | `eot_acc` | `false_cut` | Latency p50 / p95 (ms) | Runtime |
| --- | ---: | ---: | ---: | --- |
| `LocalSmartTurnAnalyzerV3` | **0.583** | **0.833** | **49.7 / 51.2** | CPU ONNX (BSD-2, no torch) |
| VoxTurn | 0.500 | 1.000 | — / 71.2 | MPS (PyTorch) |
| Silero silence hang (`200 ms`) | 0.500 | 1.000 | 0.0 / 0.0 | CPU |

*Limit:* synthetic continuous-prosody splice clips only — compare all three on real speech from people who agreed (with identical STT/TTS/LLM) before any live turn-detector switch.
