# Hardware Benchmarking

One command produces comparable, privacy-safe numbers across Apple Silicon Macs, small PCs, and Linux `aarch64` GPU machines such as NVIDIA DGX Spark.

```sh
env -u OPENCODE_API_KEY uv run python -m onmysayso_bench.hardware \
  --label "my-machine" \
  --out evals/hardware/results/my-machine.json
```

Every run writes:

- One JSON file (`--out`) containing schema/suite version, seed, hardware metadata, and all five stages.
- One markdown summary (`--markdown-out`, defaulting to `--out` with a `.md` extension) and the same table on stdout.

## Stages

All five stages are optional and **always appear** in the JSON and markdown output. Any stage without a target or whose backend/weights cannot run is recorded as `skipped` with an explicit `reason`.

| Stage | Case set version | Input | Key metrics | Quality metric |
| --- | --- | --- | --- | --- |
| `chat` | `chat-base-v1` / `chat-extended-v1` | `household_cases` (`base`: 15 turns, `extended`: 60+ turns) + 2-sentence reply probe | TTFT p50/p95 ms, decode tok/s, reply wall ms | `correct_rate` (+ 95% Wilson CI, `arg_acc_mean`, `wrong_calls`, `missed`, `invalid_json_calls`, `over_cap`) |
| `decision` | `decision-intents-v1` | `onmysayso_router.intents` test split (dev fits head if applicable) | p50/p95 ms, req/s, peak process RSS | `skill_acc` (+ `skill_recall`, `wrong_skill_rate`, `false_fast_path_rate`, `param_exact`) |
| `stt` | `stt-synthetic-v1` / `stt-dir-v1` | 4 seeded 16 kHz synthetic clips (or `--stt-cases-dir` with `manifest.jsonl`) | p50/p95 ms, xRT (audio s / wall s), peak process RSS | `synthetic_probe_ok` (or `1-wer` with `--stt-cases-dir`) |
| `tts` | `tts-phrases-v1` | 6 fixed household sentences | total & TTFA p50/p95 ms, xRT, peak process RSS | `signal_ok_rate` (non-empty, non-clipping, RMS >= 50) |
| `speaker_embedding` | `speaker-synthetic-v1` | 6 seeded 16 kHz synthetic waveforms (3 voices × 2 durations) | p50/p95 ms, xRT, peak process RSS | `finite_rate` (+ `same_minus_diff_cosine` sanity gap, `dim`) |

> Synthetic audio probes verify latency, throughput, and signal sanity only. They do **not** measure real speech WER or real speaker-ID EER. Pass `--stt-cases-dir` with a public `manifest.jsonl` (`{"wav": "relative.wav", "text": "..."}`) for real WER; filenames and directory paths are never written to reports.

Hosted decision backends (`jev*`, `decisions_*`, `go=*`, `struct=*`, `duplexjev`, `openjev`) are refused in the hardware benchmark so runs measure local hardware only.

## Exact commands

Run all configured stages (unconfigured stages are recorded as skipped):

```sh
env -u OPENCODE_API_KEY uv run python -m onmysayso_bench.hardware \
  --label "dgx-spark" \
  --out run.json \
  --chat-url http://127.0.0.1:18090/v1 \
  --chat-model Qwen3.5-0.8B-Q8_0 \
  --chat-quant Q8_0 \
  --chat-server llama-server \
  --chat-server-version b13559 \
  --chat-cases base \
  --chat-reply-runs 3 \
  --decision-backend small_llm_oai=llama3.2:3b \
  --decision-url http://127.0.0.1:18090/v1 \
  --decision-model llama3.2:3b \
  --stt-wyoming 127.0.0.1:10300 \
  --stt-model tiny.en \
  --stt-server wyoming-faster-whisper \
  --tts-wyoming 127.0.0.1:10200 \
  --tts-voice en_US-lessac-low \
  --tts-server wyoming-piper \
  --speaker-model campplus \
  --speaker-threads 4
```

Compare two or more saved JSON reports:

```sh
uv run python -m onmysayso_bench.hardware --compare evals/hardware/results/mac.json evals/hardware/results/dgx-spark.json
```

`--compare` prints one markdown table across all stages and exits non-zero if `schema_version`, `suite_version`, or any stage's `case_set_version` differs across runs.

## Reference model set

Use the same model and quantization on both machines when comparing hardware speed. These match the repository's existing manifests and evals:

| Stage | Baseline (CPU / small PC) | Mid / large local |
| --- | --- | --- |
| `chat` | `ggml-org/Qwen3.5-0.8B-GGUF` (`Qwen3.5-0.8B-Q8_0.gguf`, `llama-server` `b13559`) | `Qwen4-35B-A3B` 4-bit / `Q4_K_M` (see `docs/eval/2026-12-29-chat-models.md`) |
| `decision` | `small_llm_oai=llama3.2:3b` (OpenAI-compatible server) or `embed=nomic-embed-text` (Ollama) | `small_llm_oai=<same model>` |
| `stt` | `wyoming-faster-whisper` `tiny.en` | `whisper-large-v3-turbo` or `Qwen3-ASR-0.6B` (see `apps/mlx-stt-server/`) |
| `tts` | `wyoming-piper` `en_US-lessac-low` | Chatterbox Turbo (see `apps/ha-chatterbox-tts/`) |
| `speaker_embedding` | `campplus` (`3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx`, CPU) | `wespeaker_resnet34` or `ecapa` (`$HA_VENDOR_DIR`) |

## Starting servers

Keep every server bound to `127.0.0.1` so no unauthenticated speech or model port is exposed on your network.

### Mac (Apple Silicon)

- **Chat (llama.cpp):** install `llama.cpp` (for example via Homebrew) and start:
  ```sh
  llama-server -m Qwen3.5-0.8B-Q8_0.gguf --host 127.0.0.1 --port 18090 -c 4096
  ```
- **Chat (MLX / oMLX):** `mlx_lm.server` or `oMLX` serving an OpenAI-compatible `/v1/chat/completions` endpoint on `127.0.0.1:18090`.
- **STT:** `apps/mlx-stt-server` (Wyoming TCP on `127.0.0.1:10300`) or `wyoming-faster-whisper`.
- **TTS:** `wyoming-piper` or `apps/ha-chatterbox-tts` (Wyoming TCP on `127.0.0.1:10200`).
- **Speaker embedding:** install optional extra `onmysayso-bench[speaker]` and set `HA_VENDOR_DIR` to the folder holding `sherpa-models/` or `wespeaker-ecapa/`.

*Not verified here:* launching live `llama-server`, `mlx_lm.server`, `oMLX`, Wyoming STT/TTS servers, or ONNX speaker models against downloaded weights was not run in this sandbox (no network, no local model weights, sockets blocked).

### DGX Spark (Linux `aarch64`, NVIDIA GPU)

- **Chat (llama.cpp arm64/CUDA):** build `llama.cpp` with `-DGGML_CUDA=ON` (or use the pinned `arm64` release from `deploy/llama-server/component.toml` for CPU-only) and run:
  ```sh
  llama-server -m Qwen3.5-0.8B-Q8_0.gguf --host 127.0.0.1 --port 18090 -c 4096 -ngl 99
  ```
  (Alternatively, run Ollama or vLLM with an OpenAI-compatible `/v1` endpoint bound to `127.0.0.1`.)
- **STT:** run `wyoming-faster-whisper==3.13.0` bound to `--uri tcp://127.0.0.1:10300` (see `deploy/wyoming-faster-whisper/component.toml`).
- **TTS:** run `wyoming-piper==2.5.7` bound to `--uri tcp://127.0.0.1:10200` (see `deploy/wyoming-piper/component.toml`).
- **Speaker embedding:** `uv sync --extra speaker` (pulls `kaldi-native-fbank`, `onnxruntime`, `sherpa-onnx` — all have `manylinux` `aarch64` wheels in `uv.lock`). Note that the locked `onnxruntime` wheel is CPU-only (`CPUExecutionProvider`), not `onnxruntime-gpu`.

*Not verified here:* we have no DGX Spark hardware or network access in this environment. Server commands, CUDA builds, `nvidia-smi` driver/power parsing, and `nvpmodel -q` output on real DGX Spark hardware must be verified by the first contributor run.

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

Reports deliberately omit:

- host names (`hardware_info()` never reads `gethostname()`)
- user names
- file paths and audio filenames
- network addresses and URLs (even from CLI flags or error messages)

Every generated report includes `privacy_notice` and passes `assert_privacy_safe()` before being written. `find_private_leaks()` rejects forbidden keys (`host`, `username`, `url`, `ip`, `path`, `file`, etc.), URLs, emails, IPv4 addresses, Unix/Windows/home paths, `.local`/`.lan`/`.internal`/`.ts.net` names, the current machine's node name and username, and the raw target URLs/paths passed on the CLI.

## Submitting results

1. **Quick submission (GitHub issue):** open a new issue using the **Hardware benchmark result** form (`.github/ISSUE_TEMPLATE/hardware-benchmark.yml`), paste the markdown summary, and attach or paste the JSON.
2. **Pull request:** save your sanitized `<label>.json` and `<label>.md` under `evals/hardware/results/`, run `.venv/bin/python -m checks.privacy_scan`, and open a PR with the exact command you ran.
