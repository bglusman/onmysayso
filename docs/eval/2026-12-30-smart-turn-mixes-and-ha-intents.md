# Smart Turn v3 with background noise, and the Home Assistant `intents` sample

2026-12-30. Companion to `docs/eval/2026-12-30-false-wakes.md` and `docs/eval/2026-12-29-massive-forms-and-slurp.md`.
Files only: read-only replay of public recordings (MUSAN, CC BY 4.0) with no raw audio or dataset files committed.

## Pipecat `LocalSmartTurnAnalyzerV3` on the noise mixes

Model: Pipecat `1.19.0` `LocalSmartTurnAnalyzerV3` (`smart-turn-v3.2-cpu.onnx`, BSD-2, CPU ONNX, zero torch),
gated by `SileroVADAnalyzer(stop_secs=0.2, min_volume=0.0)`, **49.5 ms p50 / 50.3 ms p95** inference latency across
970 calls (per-case p50: 49.4–49.6 ms, p95: 50.0–50.4 ms).

Dataset & mixing use `evals/audio/mix.py` on the same 48 synthetic requests (`clean-okay`), 25 MUSAN speech (`cut-speech`),
and 25 MUSAN music (`cut-music`) clips (`tv` = speech +6 dB over music), with `tail_s=10`, `late_tol_ms=300`, and
explicit overrides of `evals/audio/harness.py` defaults: `early_tol_ms=300` (harness default `150.0`), `on_clip="scale"`
(harness default `"error"`), and `seed=0` (so `item_seed = seed * 1_000_003 + idx = idx`).

| Background | Turn end by | `n` | Early | On time | Late (median delay) | Not within 10 s | Early + Never |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clean | silence | 39 | 0 | 39 (100%) | 0 | 0 (0%) | 0 (0%) |
| clean | Smart Turn v3 | 48 | 3 | 45 (94%) | 0 | 0 (0%) | 3 (6%) |
| music, 10 dB | silence | 44 | 0 | 33 (75%) | 11 (0.5 s) | 0 (0%) | 0 (0%) |
| music, 10 dB | Smart Turn v3 | 48 | 11 | 35 (73%) | 2 (0.48 s) | 0 (0%) | 11 (23%) |
| speech, 10 dB | silence | 35 | 0 | 6 (17%) | 22 (2.26 s) | 7 (20%) | 7 (20%) |
| speech, 10 dB | VoxTurn | 35 | 0 | 8 (23%) | 17 (1.65 s) | 10 (29%) | 10 (29%) |
| speech, 10 dB | Smart Turn v3 | 48 | 1 | 15 (31%) | 27 (1.51 s) | 5 (10%) | 6 (13%) |
| speech, 5 dB | silence | 31 | 0 | 1 (3%) | 22 (3.63 s) | 8 (26%) | 8 (26%) |
| speech, 5 dB | VoxTurn | 31 | 0 | 4 (13%) | 15 (2.70 s) | 12 (39%) | 12 (39%) |
| speech, 5 dB | Smart Turn v3 | 48 | 4 | 10 (21%) | 27 (1.51 s) | 7 (15%) | 11 (23%) |
| tv (speech+6 dB music), 10 dB | silence | 38 | 0 | 14 (37%) | 20 (1.78 s) | 4 (11%) | 4 (11%) |
| tv (speech+6 dB music), 10 dB | VoxTurn | 38 | 0 | 17 (45%) | 11 (1.32 s) | 10 (26%) | 10 (26%) |
| tv (speech+6 dB music), 10 dB | Smart Turn v3 | 48 | 8 | 10 (21%) | 24 (1.42 s) | 6 (13%) | 14 (29%) |
| tv (speech+6 dB music), 5 dB | silence | 34 | 0 | 6 (18%) | 24 (2.07 s) | 4 (12%) | 4 (12%) |
| tv (speech+6 dB music), 5 dB | VoxTurn | 34 | 0 | 9 (26%) | 13 (0.72 s) | 12 (35%) | 12 (35%) |
| tv (speech+6 dB music), 5 dB | Smart Turn v3 | 48 | 12 | 12 (25%) | 21 (2.04 s) | 3 (6%) | 15 (31%) |

### Key takeaways and caveats

- **Sources & wake-word gate mismatch:** `clean` and `10 dB` `silence`/`VoxTurn` rows (`n=35–44`) come from
  `docs/eval/2026-12-30-false-wakes.md`; `5 dB` `silence`/`VoxTurn` rows (`n=31–34`) come from the same unpublished
  local harness run (`--snr clean 10 5 --tail-s 10 --on-clip scale`). All `silence`/`VoxTurn` rows exclude the `4–17`
  missed-wake clips, whereas the Smart Turn v3 run measures turn-end directly on all `n=48` clips with no wake-word gate.
- **Fewer hangs, more early cuts (not apples-to-apples):** On the un-gated `n=48` run, Smart Turn v3 had lower
  `not_within_10s` than wake-gated VoxTurn across all four speech/TV conditions (`10%` vs `29%`, `15%` vs `39%`,
  `13%` vs `26%`, `6%` vs `35%`), while running CPU-only ONNX at ~50 ms with zero torch. However, early cuts mechanically
  reduce hangs: looking at combined `Early + Never`, Smart Turn v3 is better on speech-only (`13%` vs `29%` at 10 dB,
  `23%` vs `39%` at 5 dB) and **worse** on music/TV (`23%` vs `0%`, `29%` vs `11%`/`26%`, `31%` vs `12%`/`35%`).
- **Early cuts at `stop_secs=0.2`:** Unlike the wake-gated `silence` and `VoxTurn` runs (0 early cuts), Smart Turn v3
  produced early cuts (`3` clean, `11` music 10 dB, `1` speech 10 dB, `4` speech 5 dB, `8` tv 10 dB, `12` tv 5 dB) when
  `SileroVADAnalyzer(stop_secs=0.2)` triggered during brief pauses or amplitude dips. Tuning `stop_secs` / `min_volume`
  and running Smart Turn v3 inside the wake-gated harness on the exact same clip subset are required before picking a
  default.
- **Synthetic speech:** 8 synthetic voices are not many speakers; no children, no strong accents, no room reverb.

### Earlier continuous-prosody synthetic baseline (12 splice clips)

From the same Pipecat `1.19.0` scratch run (450 ms splice clips, no noise):

| Detector | `eot_acc` | `false_cut` | Latency |
| --- | --- | --- | --- |
| Silero silence hang (`hang_ms=200`) | 0.500 | 1.000 | 0 ms |
| Silero silence hang (`hang_ms=600`) | 0.667 | 0.667 | 0 ms |
| `LocalSmartTurnAnalyzerV3` (`stop_secs=0.2`) | 0.583 | 0.833 | 49.7 ms p50 / 51.2 ms p95 (CPU ONNX) |
| VoxTurn (MPS prior baseline) | 0.500 | 1.000 | 71.2 ms p95 |

## Home Assistant `intents` (CC-BY-4.0) slice & Fluent Speech Commands status

- **Home Assistant `intents` (`CC-BY-4.0`, checked 2026-12-30):** Added a static curated offline English sample in
  `evals/massive_forms/ha_intents.py` with 8 canonical examples across 7 unique `sentences/en/` subfiles (54 total
  patterns) covering `HassGetWeather`, `HassLightSet`, `HassMediaSearchAndPlay`, `HassStartTimer`, and `HassTurnOn`,
  plus 3 multi-skill `OVERLAP_CASES` for dry-run skill offers (`lights + timers`, `media + lights`,
  `lights + home_assistant`). Note: `timers` and `home_assistant` are intentionally outside `evals/massive_forms/schema.py`
  `SKILL_FORMS`. Internal invariants are tested offline by `tests/test_ha_intents.py` (no network, no vendored repo files).
- **SLURP (`CC BY-NC`, testing only):** Done (`1923df54`) — text + per-recording WER/entity-WER metadata
  only (2,974 utterances / 13,078 recordings, no raw audio). See `docs/eval/2026-12-29-massive-forms-and-slurp.md`.
- **Fluent Speech Commands (`CC BY-NC-ND 4.0`, 30,043 utterances, ~19 hrs, 1.55 GB):** Only for non-commercial
  testing, never redistributed. Not downloaded or run; a possible follow-up if spoken command-slot diversity is needed beyond MASSIVE + SLURP + HA `intents`.
