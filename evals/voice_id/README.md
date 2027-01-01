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
5. `household_closest` and `household_random`: households built from the most similar speakers (using enrolment embeddings only) beside random households of the same size, evaluated on `whole`, `tv_10db`, and `living_room` clips.

## Score normalization (`--norm`)

- `none` (default): raw cosine scores from `ProfileStore`. Does not import `score_norm`. Passing `--cohort-root` or `--cohort-size` with `--norm none` is an error.
- `asnorm`: lazily imports `onmysayso_voice.speakerid.score_norm.AsNorm(cohort, top=...).score(enrolled, test)`. Cohort speakers are split out disjointly from all evaluated speakers (or loaded from `--cohort-root`, checked for zero file-content overlap by hash, regardless of folder name). AS-Norm outputs z-scores, so cosine thresholds and margins are not applied and only EER is reported.

## What is reused

- `onmysayso_voice.speakerid.embedders`: model list and loader.
- `onmysayso_voice.speakerid.policy` and `picker`: `ProfileStore`, `Policy`, `VoicePicker`, `SENSITIVITY`, and `learn`.
- `onmysayso_voice.speakerid.evaluation`: `eer`, `metrics`, `Trial`.
- `scripts/voice_id/augment.py`: reverb, babble, and living-room degradations.

## Default model choice

- Default `--model campplus` reuses the repository's existing default speaker embedder (listed in `onmysayso_voice.speakerid.embedders.MODELS` and calibrated to `SENSITIVITY` in `picker.py`). This benchmark does not introduce a new model.
- Currency check status (`2027-01-01`): no live release-date check was possible in this offline environment (no network access). Run a dated release-date check comparing `MODELS` before changing the default.

## Notes and limits

- Public corpora carry no age metadata, so evaluated speakers use `Role.ADULT`.
- In cosine mode (`--norm none`), each test utterance is judged alone (`keep_s=0.0`, sessions off) to report per-utterance EER, strangers accepted, member taken for another, right person refused, and asked "X or Y" (`between_two`) per strictness level (`relaxed`, `balanced`, `strict`).
- Reported 95% confidence intervals use a deterministic speaker-cluster bootstrap over probe speakers (omitted when fewer than 2 speakers contribute) rather than independent-utterance Wilson intervals. Rates of `0/N` or `N/N` show `N` rather than a collapsed interval.
- `SENSITIVITY` thresholds are calibrated for cosine scores; when `--norm asnorm` is used, cosine thresholds and margins are not applied, so no accept/refuse or policy rows are printed (EER only).
- Enrolment and test clips come from different recording sessions where the data has them (LibriSpeech chapter — the second `-`-separated part of the filename — or subfolder under `<speaker>/`); speakers without a session-disjoint split fall back to file boundaries and the fallback count is printed.
- Reports print the cohort size actually used and the skipped-short-clip count for every slice.
- Audio clips are read on demand per slice rather than retaining the full decoded corpus in memory; unreadable files are skipped and counted.
- Fixed `--seed` makes partitioning, degradations, and household sampling deterministic.
- Reports are written atomically and record aggregate counts, intervals, and CPU time p50/p95 (ms); no audio or per-clip paths are printed.
