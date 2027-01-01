# Voice ID benchmark

Evaluates how well speaker-ID models tell voices apart over any public corpus laid out as `DIR/<speaker>/**/*.{wav,flac}`.

No download code and no audio live in this repo. Run against a local corpus outside the repo tree:

```sh
.venv/bin/python -m evals.voice_id run \
  --root /path/to/corpus \
  --model campplus \
  --enroll-seconds 30 \
  --norm none \
  --seed 0 \
  --out-json /tmp/voice-id.json \
  --out-md /tmp/voice-id.md
```

## Slices

1. `whole`: full utterances resampled to 16 kHz mono.
2. `crop_0.5s`, `crop_1.0s`, `crop_1.5s`, `crop_2.5s`: speech-only crops after trimming leading, trailing, and interior silence. Clips with less speech than the requested duration are skipped and counted.
3. `phone_band_8k` (300–3400 Hz band-limit plus 8 kHz round trip) and `phone_opus` (adds an Opus encode/decode round trip when `ffmpeg` with `libopus` is available; otherwise left out and reported).
4. `reverb_mild`, `reverb_heavy`, `tv_10db`, `living_room`: room reverb and TV-like babble from `scripts/voice_id/augment.py`. Babble never uses the target speaker's own clips.
5. `household_closest` and `household_random`: households built from the most similar speakers (using enrolment embeddings only) beside random households of the same size.

## Score normalization (`--norm`)

- `none` (default): raw cosine scores from `ProfileStore`. Does not import `score_norm`.
- `asnorm`: lazily imports `onmysayso_voice.speakerid.score_norm.AsNorm(cohort, top=...).score(enrolled, test)`. Cohort speakers are split out disjointly from all evaluated speakers (or loaded from `--cohort-root`, checked for zero speaker overlap).

## What is reused

- `onmysayso_voice.speakerid.embedders`: model list and loader.
- `onmysayso_voice.speakerid.policy` and `picker`: `ProfileStore`, `Policy`, `VoicePicker`, `SENSITIVITY`, and `learn`.
- `onmysayso_voice.speakerid.evaluation`: `eer`, `metrics`, `Trial`.
- `scripts/voice_id/augment.py`: reverb, babble, and living-room degradations.
- `evals.scorecard.compare.wilson_interval`: 95% Wilson confidence intervals.

## Notes and limits

- Public corpora carry no age metadata, so evaluated speakers use `Role.ADULT`.
- Each test utterance is judged alone (`keep_s=0.0`, sessions off) to report per-utterance EER, wrong person accepted, right person refused, and asked "X or Y" (`between_two`) per strictness level (`relaxed`, `balanced`, `strict`).
- `SENSITIVITY` thresholds are calibrated for cosine scores; when `--norm asnorm` is used, compare models primarily via EER.
- Enrolment splits at file boundaries (`--enroll-seconds`, default 30 s) so enrolment and test never share a recording.
- Fixed `--seed` makes partitioning, degradations, and household sampling deterministic.
- Reports record aggregate counts, intervals, and CPU time p50/p95 (ms); no audio or per-clip paths are printed.
