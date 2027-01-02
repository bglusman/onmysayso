# Hardware Benchmarking

One command produces comparable, privacy-safe numbers across Apple Silicon Macs, small PCs, and Linux `aarch64` GPU machines such as NVIDIA DGX Spark.

Published results live in [`evals/hardware/results/README.md`](../evals/hardware/results/README.md).

## Setup (fresh clone)

```sh
git clone https://github.com/bglusman/onmysayso.git
cd onmysayso
uv sync --locked
```

On a fresh clone, the default dependency groups already install `kaldi-native-fbank`, `onnxruntime`, and `sherpa-onnx` alongside `onmysayso-bench`. If you are using a sparse checkout of `onmysayso-bench` alone, include its internal dependencies (`onmysayso-router`, `onmysayso-client`, `onmysayso-protocol`, `onmysayso-voice`, `onmysayso-providers`) and install its speaker extra for `ecapa`:

```sh
uv sync --package onmysayso-bench --extra speaker
```

Run a report with no servers configured (every stage is recorded as `skipped` with a fixed reason code):

```sh
env -u OPENCODE_API_KEY uv run python -m onmysayso_bench.hardware \
  --label "my-machine" \
  --out evals/hardware/results/my-machine.json
```

Every run writes:

- One JSON file (`--out`, must not end in `.md` without a separate `--markdown-out`) containing schema/suite version, git `commit` (and `commit_dirty`), seed, per-stage `case_hash` and `fingerprint`, hardware metadata, and all six stages.
- One markdown summary (`--markdown-out`, defaulting to `--out` with a `.md` extension) and the same table on stdout.

## Stages

All six stages are optional and **always appear** in the JSON and markdown output as `ok`, `partial` (some errors), `failed` (all calls failed or crashed), or `skipped` (with a fixed reason code). Active single-call stages (`chat`, `decision`, `stt`, `tts`, `speaker_embedding`) run **one uncounted warm-up request** before timed calls; `end_to_end` runs the real core cold (`warmup: false`). `p95` is omitted (`null` / `—`) below 20 samples. No client process RSS is reported as server memory; a memory column appears only if the caller passes `--chat-mem-gb`, labelled as typed.

| Stage | Case set version | Input | Key metrics | Quality metric |
| --- | --- | --- | --- | --- |
| `chat` | `chat-core-v4` (default) / `chat-base-v1` / `chat-extended-v1` | versioned real-core snapshot `core-chat-v4.json` (19 real tools including `announce`, `lists`, `alarms`, `reminders`, `calculator`, real system prompt, 24 turns) or legacy `household_cases` + 2-sentence reply probe | TTFT p50/p95 ms, decode tok/s (when >= 8 tokens and >= 50 ms span), reply wall ms | `correct_rate` (+ 95% Wilson CI, `arg_acc_mean`, `wrong_calls`, `missed`, `invalid_json_calls`, `over_cap`) |
| `decision` | `decision-intents-v1` | `onmysayso_router.intents` test split (dev fits head if applicable) | p50/p95 ms, req/s | `skill_acc` (+ `skill_recall`, `wrong_skill_rate`, `false_fast_path_rate`, `param_exact`, `ambiguity_detection`) |
| `stt` | `stt-synthetic-v1` / `stt-dir-v1` | 4 seeded 16 kHz synthetic clips (or `--stt-cases-dir` with 16 kHz mono `manifest.jsonl`) via `onmysayso_client.wyoming_client.WyomingTranscriber` | p50/p95 ms, xRT (audio s / wall s) | none for synthetic (timing probe only); `1-wer` (Unicode-aware) with `--stt-cases-dir` |
| `tts` | `tts-phrases-v1` | 6 fixed household sentences via `onmysayso_client.wyoming_client.WyomingSynthesizer` | total & TTFA p50/p95 ms, xRT | `signal_ok_rate` (non-empty, no run of >= 3 full-scale samples, RMS >= 50) |
| `speaker_embedding` | `speaker-synthetic-v1` | 6 seeded 16 kHz synthetic waveforms (3 voices × 2 durations) via `onmysayso_voice.speakerid.embedders.load_embedder` | p50/p95 ms, xRT | `finite_rate` (+ `same_minus_diff_cosine` sanity gap, `dim`) |
| `end_to_end` | `e2e-household-v1` | real `core-py` `HouseholdBrain` with `dry_run=true` fake HA (`evals/hardware/e2e.py`, 20 synthetic cases, loopback and caller-named model servers only; all other egress stubbed and blocked) | step latencies (`policy_setup`, `router`, `home_read`, `llm_step0`, `tool_step0`, `first_delta`, `core_total`), req/s | `no_chat_model_rate` (+ `skill_handled_rate`, counting only when the expected skill ran and gave the expected result; `wrong_pick_count`/`wrong_picks`, `decision_calls`/`decision_failures`, `blocked_egress_attempts`, privacy-safe `skill_handons`) |

### Issuing a new core chat snapshot version

`core-chat-v4` replaced `v3` when the description of `fetch_url` began to say which addresses it takes; the conversations are the same.

The `chat` stage defaults to `--chat-cases core`, which loads `libs/onmysayso-bench/src/onmysayso_bench/chat_snapshots/core-chat-v4.json` (19 tools matching the routed core, including `announce`, `lists`, `alarms`, `reminders`, and `calculator`). Root test `tests/test_hardware_chat_snapshot.py` fails when what `core-py` builds drifts from the snapshot. Never overwrite an already-published snapshot file:

```sh
uv run python -m evals.hardware.snapshot \
  --write libs/onmysayso-bench/src/onmysayso_bench/chat_snapshots/core-chat-v5.json \
  --version core-chat-v5 \
  --case-set-version chat-core-v5
```

Then review/update the conversations in the new JSON for any changed tool schemas, bump `CURRENT_CHAT_SNAPSHOT` in `libs/onmysayso-bench/src/onmysayso_bench/chat_snapshot.py`, re-run `tests/test_hardware_chat_snapshot.py`, and note the new snapshot version here.

### Fingerprints and comparing older results

Every active stage records a 16-hex `fingerprint` covering its `case_set_version`, `case_hash`, `seed`, comparability settings, and normalized measuring-code hashes; every report records `commit` and `commit_dirty`. Both `--compare` and `--write-results-table` compare **only equal fingerprints** directly — older results with a missing or different fingerprint are kept in a separate **Older / different fingerprint** table and clearly marked.

> Synthetic STT probes are timing probes only and report **no** quality score. Synthetic speaker probes verify latency, throughput, and finite embeddings only — not real speaker-ID EER. Pass `--stt-cases-dir` with a public `manifest.jsonl` (`{"wav": "relative.wav", "text": "..."}`) for real Unicode-aware WER; filenames and directory paths are never written to reports or hashed into `case_hash`.

Hosted decision backends (`jev*`, `decisions_*`, `go=*`, `struct=*`, `duplexjev`, `openjev`) are refused in the hardware benchmark so runs measure local hardware only.

An error object inside an HTTP 200 SSE stream, a response with no content or tool delta (including HTML 200 pages, plain JSON errors, or non-streaming replies), a stream cut off with no `finish_reason` or `[DONE]`, empty TTS audio, or a non-finite speaker embedding counts as an error. A stage with any error is marked `partial`; a stage where all calls fail is marked `failed`.

## Exact commands

Do **not** point two different models at a single-model server (such as one `llama-server` instance). Run chat and decision against the **same** model on that server, or run separate server instances on separate ports.

Example running all six stages against local servers on `127.0.0.1` using the default real-core chat prompt (`--chat-cases core`) (replace `<server-version>` with the version reported by your binary):

```sh
env -u OPENCODE_API_KEY uv run python -m onmysayso_bench.hardware \
  --label "dgx-spark" \
  --out evals/hardware/results/dgx-spark.json \
  --chat-url http://127.0.0.1:18090/v1 \
  --chat-model Qwen3.5-0.8B-Q8_0 \
  --chat-quant Q8_0 \
  --chat-server llama-server \
  --chat-server-version "<server-version>" \
  --chat-cases core \
  --chat-reply-runs 3 \
  --decision-backend small_llm_oai=Qwen3.5-0.8B-Q8_0 \
  --decision-url http://127.0.0.1:18090/v1 \
  --decision-model Qwen3.5-0.8B-Q8_0 \
  --stt-wyoming 127.0.0.1:10300 \
  --stt-model tiny.en \
  --stt-server wyoming-faster-whisper \
  --tts-wyoming 127.0.0.1:10200 \
  --tts-voice en_US-lessac-low \
  --tts-server wyoming-piper \
  --speaker-model campplus \
  --speaker-threads 4
```

If you want to benchmark a **different** model for `decision` (for example `llama3.2:3b`), start a second OpenAI-compatible server on its own port (for example `http://127.0.0.1:18091/v1`) and pass that URL to `--decision-url`.

Compare two or more saved JSON reports (refuses fewer than two reports, malformed input, or differing `schema_version`, `suite_version`, `case_set_version`, `case_hash`, `seed`, chat `reasoning`/`cap`/`reply_runs`, or decision `limit`):

```sh
uv run python -m onmysayso_bench.hardware --compare evals/hardware/results/mac.json evals/hardware/results/dgx-spark.json
```

Regenerate the published results table after adding a JSON file under `evals/hardware/results/`:

```sh
uv run python -m onmysayso_bench.hardware --write-results-table evals/hardware/results
```

## Reference model set

Use the same model and quantization on both machines when comparing hardware speed. These match the repository's existing manifests and evals:

| Stage | Baseline (CPU / small PC) | Mid / large local |
| --- | --- | --- |
| `chat` | `ggml-org/Qwen3.5-0.8B-GGUF` (`Qwen3.5-0.8B-Q8_0.gguf`, `llama-server`) | `Qwen4-35B-A3B` 4-bit / `Q4_K_M` (see `docs/eval/2026-12-29-chat-models.md`) |
| `decision` | `small_llm_oai=<same chat model>` (same server) or a separate server on another port | `small_llm_oai=<same model>` |
| `stt` | `wyoming-faster-whisper` `tiny.en` | `whisper-large-v3-turbo` or `Qwen3-ASR-0.6B` (see `apps/mlx-stt-server/`) |
| `tts` | `wyoming-piper` `en_US-lessac-low` | Chatterbox Turbo (see `apps/ha-chatterbox-tts/`) |
| `speaker_embedding` | `campplus` (`3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx`, CPU) | `wespeaker_resnet34` or `ecapa` (`$HA_VENDOR_DIR`) |

## Speaker weights

`speaker_embedding` loads ONNX weights from `$HA_VENDOR_DIR` (default `~/onmysayso-data/vendor`):

| `--speaker-model` | Expected path under `$HA_VENDOR_DIR` |
| --- | --- |
| `campplus` | `sherpa-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx` |
| `wespeaker_resnet34` | `sherpa-models/wespeaker_en_voxceleb_resnet34.onnx` |
| `wespeaker_campp` | `sherpa-models/wespeaker_en_voxceleb_CAM++.onnx` |
| `ecapa` | `wespeaker-ecapa/voxceleb_ECAPA512.onnx` |

*Not verified here:* download URLs and SHA-256 checksums for these speaker ONNX files are **not** pinned in this repository (unlike `deploy/llama-server/component.toml`). Obtain them from the upstream `sherpa-onnx` (`speaker-recongition-models` release, spelled so upstream, for `campplus`/`wespeaker_resnet34`/`wespeaker_campp`) or WeSpeaker model distributions and place them at the paths above. Exact download URLs, checksums, and end-to-end execution against downloaded weights were not verified offline.

## Starting servers

Keep every server bound to `127.0.0.1` so no unauthenticated speech or model port is exposed on your network.

### Wyoming STT and TTS (Mac and Linux)

Using the pinned package versions from `deploy/wyoming-faster-whisper/component.toml` and `deploy/wyoming-piper/component.toml`:

```sh
# STT (in its own venv)
python3 -m venv .venv-whisper
.venv-whisper/bin/pip install wyoming-faster-whisper==3.13.0
.venv-whisper/bin/python -m wyoming_faster_whisper \
  --model tiny.en \
  --uri tcp://127.0.0.1:10300 \
  --data-dir ./wyoming-whisper-data \
  --download-dir ./wyoming-whisper-data \
  --device cpu \
  --compute-type int8

# TTS (in its own venv)
python3 -m venv .venv-piper
.venv-piper/bin/pip install wyoming-piper==2.5.7 piper-tts==1.9.2
.venv-piper/bin/python -m wyoming_piper \
  --voice en_US-lessac-low \
  --uri tcp://127.0.0.1:10200 \
  --data-dir ./wyoming-piper-data \
  --download-dir ./wyoming-piper-data
```

*Not verified here:* installing these packages from PyPI, downloading Whisper/Piper models, and running live Wyoming servers were not executed in this sandbox (no network, loopback sockets blocked).

### Mac (Apple Silicon)

- **Chat (llama.cpp):** install `llama.cpp` (for example via Homebrew) and start:
  ```sh
  llama-server -m Qwen3.5-0.8B-Q8_0.gguf --host 127.0.0.1 --port 18090 -c 4096
  ```
- **Chat (MLX / oMLX):** `mlx_lm.server` or `oMLX` serving an OpenAI-compatible `/v1/chat/completions` endpoint on `127.0.0.1:18090`.
- **STT:** `apps/mlx-stt-server` (Wyoming TCP on `127.0.0.1:10300`) or `wyoming-faster-whisper` above.
- **TTS:** `wyoming-piper` above or `apps/ha-chatterbox-tts` (Wyoming TCP on `127.0.0.1:10200`).
- **Speaker embedding:** place ONNX weights under `$HA_VENDOR_DIR` (see **Speaker weights** above).

*Not verified here:* launching live `llama-server`, `mlx_lm.server`, `oMLX`, Wyoming STT/TTS servers, or ONNX speaker models against downloaded weights was not run in this sandbox (no network, no local model weights, sockets blocked).

### DGX Spark (Linux `aarch64`, NVIDIA GPU)

- **Chat (llama.cpp arm64/CUDA):** build `llama.cpp` with `-DGGML_CUDA=ON` (or use the pinned `arm64` release in `deploy/llama-server/component.toml` for CPU-only) and run:
  ```sh
  llama-server -m Qwen3.5-0.8B-Q8_0.gguf --host 127.0.0.1 --port 18090 -c 4096 -ngl 99
  ```
  (Alternatively, run Ollama or vLLM with an OpenAI-compatible `/v1` endpoint bound to `127.0.0.1`.)
- **STT / TTS:** run the `wyoming_faster_whisper` and `wyoming_piper` commands above bound to `tcp://127.0.0.1:10300` and `tcp://127.0.0.1:10200`.
- **Speaker embedding:** `uv sync --locked` (or `uv sync --package onmysayso-bench --extra speaker` in a standalone checkout) installs `kaldi-native-fbank`, `onnxruntime` (CPU-only `CPUExecutionProvider`), and `sherpa-onnx`, all with `manylinux` `aarch64` wheels in `uv.lock`.

*Not verified here:* we have no DGX Spark hardware or network access in this environment. Server commands, CUDA builds, `nvidia-smi` driver/power parsing, `nvpmodel -q` output, and `/proc/cpuinfo`/`/proc/device-tree/model` chip naming on real DGX Spark hardware must be verified by the first contributor run.

## Linux `aarch64` wheel audit (`uv.lock`)

Checked against `uv.lock` (189 locked packages):

- **`onmysayso-bench` dependency closure** (`numpy`, `soundfile`, `cffi`, `pycparser`, `typing-extensions`, plus workspace libs): **all have `manylinux` `aarch64` or pure-Python wheels.**
- **Optional `speaker` extra** (`kaldi-native-fbank`, `onnxruntime`, `sherpa-onnx`): **all have `manylinux` `aarch64` wheels.** (`onnxruntime` is CPU-only.)
- **Core speech/eval libs** (`soxr`, `torch`, `torchaudio`, `scipy`, `wyoming`, `lupa`): **all have `manylinux` `aarch64` or pure-Python wheels.**
- **Packages in `uv.lock` without a Linux `aarch64` wheel:**
  - `praat-parselmouth` (0.4.7) — already excluded by marker on Linux `aarch64`/`arm64` in `pyproject.toml` and `onmysayso-voice`.
  - `mlx-metal` (0.32.5) — Apple Silicon (`darwin`) only.
  - `numba` (0.68.1), `llvmlite` (0.50.0), `tiktoken` (0.14.0) — pulled in only by `mlx-whisper`, which is `sys_platform == 'darwin'` in `pyproject.toml`.
  - `actionlint-py` (1.7.12.25) — `dev` group only, sdist-only (no wheels on any platform).
  - `cryptography` (48.0.1) and `aioesphomeapi` (46.28.0) appear only under the `x86_64 and darwin` resolution marker; Linux `aarch64` resolves `cryptography` 51.0.1 and `aioesphomeapi` 46.35.1, both with `manylinux` `aarch64` wheels.

## Privacy guarantees

Reports are built strictly from an allow-list of fields — never by scrubbing free text:

- Host names (`hardware_info()` never reads `gethostname()`), user names, file paths, and network addresses are omitted.
- Failure reasons are fixed reason codes plus the exception class name only — never the exception message.
- Model names are reduced to the bare file or model name with no directory component.
- Caller-supplied tags (`--label`, `--*-server`, `--*-server-version`, `--*-quant`, `--tts-voice`, `--stt-language`) must match `[A-Za-z0-9._+-]{1,64}` or the command refuses before benchmarking. Model names must match `[A-Za-z0-9._+:-]{1,80}` after stripping directories.
- Server-supplied HTTP `Server` headers are kept only if they match the strict pattern; otherwise they are dropped without losing a finished run.
- The identity check applies only to caller-supplied and server-supplied strings (never to the `hardware` block) and ignores hardware words (`apple`, `nvidia`, `linux`, `darwin`, `spark`).
- `--record-jsonl` applies the same allow-listed, validated summary and privacy check before appending.

## Submitting results

1. **Pull request (preferred):** save your sanitized `<name>.json` under `evals/hardware/results/`, regenerate the published table, run the privacy scan, and open a PR with the exact command you ran:
   ```sh
   uv run python -m onmysayso_bench.hardware --write-results-table evals/hardware/results
   .venv/bin/python -m checks.privacy_scan
   ```
   A unit test checks that [`evals/hardware/results/README.md`](../evals/hardware/results/README.md) matches the generated output.
2. **Issue form (fallback):** open a new issue using the **Hardware benchmark result** form (`.github/ISSUE_TEMPLATE/hardware-benchmark.yml`), paste the markdown summary, and attach or paste the JSON.

To stay private, you may instead email the JSON report and its markdown summary to hello@onmysayso.org. It is an ordinary email, not an anonymous one: the maintainer sees your address and what you send. Nothing from it is published or added to this repository without your permission. The email is kept, with no date set for deleting it.
