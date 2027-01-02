# Repository structure

A uv workspace (one root `pyproject.toml`, one `uv.lock`). Libraries are reusable and installable on their own;
apps wire libraries together.

```
libs/<name>/              # uv workspace member: pyproject.toml, README.md, src/<package>/, tests/
apps/ptt-demo/            # the push-to-talk demo (was demo/ptt/), wiring libs together
apps/ha-voice-shim/       # Ollama-API shim: HA's conversation agent -> local oMLX Qwen, with a tool allowlist
apps/mlx-stt-server/    # Wyoming STT server for the MLX transcription models (Cohere Transcribe 2, Qwen3-ASR)
apps/ha-chatterbox-tts/ # Wyoming TTS server: HA speaks in the household Chatterbox Turbo voice (ptt-demo make_tts and voices.toml)
apps/livekit-agent/       # LiveKit room agent: Wyoming STT/TTS plugins + the shim's /v1 LLM endpoint, LiveKit transport adapter, E2EE rooms, token minting, probe
apps/esphome-satellite/   # On My Say-So on an ESPHome voice device over Wi-Fi, without Home Assistant
apps/local-satellite/     # On My Say-So on a computer's own microphone and speaker, no call platform: devices by name, acoustic wake gate, echo modes
deploy/livekit/           # compose/livekit.yaml templates and render.py for the LiveKit server + agent (one env file per service)
deploy/wyoming-stt/        # manifest only: where a Wyoming speech-to-text server must answer (no install steps; see deploy/wyoming-faster-whisper/ or apps/mlx-stt-server/)
apps/household-admin/     # the admin side: one registry of operations, and HTTP, OpenAPI, MCP tools and the page made from it (docs/interfaces/admin-api.md)
apps/web-client/          # client-protocol WebSocket server + static PTT/chat page (docs/interfaces/client-protocol.md); hosts core-py/household via Config.brain (or canned fixture replies standalone)
core-py/                  # the Python household core: endpoint.py (--config runs household/ in-process over web_client); README in core-py/; tests in core-py/tests run in the repo gate
checks/, scripts/check    # repo policy checks and the one gate
tests/                    # repo-wide tests: architecture, lib graph, docs lint, checks/
spec/                     # Dafny reference model of the permission rules, its proofs and the vectors every core must pass (spec/README.md)
tests/conformance/        # language-neutral suites that drive a running server over sockets (client_protocol/, household/)
```

## Libraries and their dependency graph

| Lib (package) | Depends on (internal) | What |
|---|---|---|
| `onmysayso-providers` (`onmysayso_providers`) | - | OpenCode Go client and billing guard, Gemini Live socket session, DuplexJev model-server client, local LLM server helpers |
| `onmysayso-policy` (`onmysayso_policy`) | - | the permission rules of `spec/dafny`, translated to Rust and compiled (needs Rust to build; see `spec/README.md`) |
| `onmysayso-memory` (`onmysayso_memory`) | policy | `MemoryStore`, log backend (SQLite + FTS5), `MemoryPolicy`, privacy modes |
| `onmysayso-protocol` (`onmysayso_protocol`) | - | client WebSocket protocol (web, iOS, watch, satellite): typed messages, strict parsing, limits; spec in `docs/interfaces/client-protocol.md` |
| `onmysayso-infra` (`onmysayso_infra`) | - | site file and component manifests (`apps/*/component.toml`, `deploy/*/component.toml`), `onmysayso doctor` (read-only checks), `onmysayso setup plan/apply/rollback` (typed install steps over local or ssh hosts), `onmysayso repair` (guided repairs with dry run and rollback), `onmysayso verify` (post-deploy smoke receipt), `onmysayso report` (an anonymized problem report to send by hand), `onmysayso site init/trust`; the role-config CLI is still to come |
| `onmysayso-lua` (`onmysayso_lua`) | - | shared sandboxed Lua 5.4 VM (`lupa`) and primitives (`create_vm`, `LuaVM`, `is_sequence_keys`, `load_lupa`, `INSTRUCTION_LIMIT_SENTINEL`) used by `onmysayso-programs` and `core-py`'s policy engine |
| `onmysayso-programs` (`onmysayso_programs`) | lua | sandboxed Lua 5.4 runtime for short multi-step tool programs (`run_program`, `HostTools`, `ProgramLimits`, `ActiveProgramRegistry`) |
| `onmysayso-router` (`onmysayso_router`) | providers | `decide()`, classifier head, param extraction, hosted (Jev) routers, `HedgedRouter`, intents dataset and its scoring |
| `onmysayso-voice` (`onmysayso_voice`) | providers | STT filter, STT backends, wake (KWS, VAD, tolerant matcher), hands-free state machine, clause chunking, voice profiles and packs, hosted voices (ElevenLabs, OpenAI, Gemini), fx, emphasis cues and scorer, speaker-ID policy, identity tiers and gate (wired into `ha-voice-shim`, `esphome-satellite`, `livekit-agent` and `core-py`; the STT-side step that feeds `ha-voice-shim`'s ledger is not yet in a process), the transport boundary and neutral voice core (`onmysayso_voice.transport`, used by `livekit-agent`, `local-satellite` and `esphome-satellite`) |
| `onmysayso-client` (`onmysayso_client`) | protocol, voice | what every voice client of the core shares: `CoreBrain` (the `Brain` over the client protocol), the `[core]` settings and house-network rule, the Wyoming STT/TTS clients, `PlaybackMode`, `verify` (post-deploy smoke receipt), the start-up rule for the raw recorder |
| `onmysayso-books` (`onmysayso_books`) | client | private EPUB-to-audiobook builder (`onmysayso-books` CLI): stdlib-only EPUB reader, resumable Wyoming TTS synthesis with exact `map.jsonl`, Audiobookshelf M4B/WAV packaging, and time/percent/chapter/phrase lookup |
| `onmysayso-bench` (`onmysayso_bench`) | router, providers, client, voice, infra | results recorder and report, local LLM bench and household cases, router eval harness and replay |
| `onmysayso-tools` (`onmysayso_tools`) | memory, protocol, router, voice, providers | agent loop, tools, guarded fetch, HA client with allowlists, MCP client, skill logic and timers |
| app `ptt-demo` (`ptt_demo`) | all libs except infra | CLI, pipeline, backend factories, Gemini Live engine, teach, hands-free runner, evals |
| app `ha-voice-shim` (`ha_voice_shim`) | memory, providers, router, tools, voice | Ollama chat API (and an OpenAI `/v1` endpoint for voice rooms) in front of oMLX; lights and media tool allowlist; routes each new utterance (hedged Jev + local) and runs confident skills itself (timers, weather, clock, room lights via HA REST), else the LLM; identity tier resolved first (tool list, context, memory user, spoken directives); decision log + report |
| app `livekit-agent` (`livekit_agent`) | client, voice, protocol | LiveKit room agent: Wyoming STT/TTS plugins, the LiveKit transport for `onmysayso_voice.transport` (multi-speaker core, `[agent] engine = "core"`), the Matrix/Element Call adapter (`livekit-agent-matrix`, `[matrix]`, no new dependency), E2EE join (`encryption_for`), token minting, config validation, spoken probe; the default core brain connects to the Python gateway for household policy, memory and tools. The legacy shim brain is available only when configured explicitly |
| app `local-satellite` (`local_satellite`) | client, protocol, voice | a satellite on this machine's own audio devices: `Transport` over `sounddevice`, a microphone gate that keeps audio in memory until the wake phrase, mute, device or software echo handling; the voice loop and the brain are `VoiceCore` and `CoreBrain` |
| app `esphome-satellite` (`esphome_satellite`) | client, protocol, voice | a satellite on an ESPHome voice device (one ESPHome-class Voice PE device in daily use; Atom Echo and others untested in live use, see its README) with no Home Assistant in between: `Transport` over the device's native protocol, a small server it fetches each reply from, and optionally a loudspeaker of this computer in its place; the voice loop and the brain are `VoiceCore` and `CoreBrain` |
| app `mlx-stt-server` (`mlx_stt_server`) | none | Wyoming STT server over an mlx-audio transcription model; fixed language; never logs words |
| app `ha-chatterbox-tts` (`ha_chatterbox_tts`) | voice, ptt-demo | Wyoming TTS server over the demo's Chatterbox backends and voice book; streams audio as generated; no HA access |
| app `household-admin` (`household_admin`) | books, client, infra, memory, programs, protocol, tools, voice, esphome-satellite, local-satellite, web-client | the admin side of a household: one registry of operations, carried out in one place (rights, asking first, check by the real core, atomic write, history, undo), and from it the HTTP API, the OpenAPI file, the MCP tools and the page; imports `core-py/household` the way `endpoint.py` does; `--demo` plays a made-up household |
| app `web-client` (`web_client`) | memory, protocol | WebSocket server for the client protocol and the static PTT + chat page; hosts `core-py/household` via `Config.brain` (`startup`, `shutdown`, `on_connect`, `on_turn_start`, `reply`, `on_turn_done`, `on_disconnect`, `on_speaker_message`, `any_playing`, `game_timeout`), and serves canned fixture replies when run standalone without `--config` |

No cycles. `tests/test_lib_graph.py` enforces this table: declared `[tool.uv.sources]` and actual imports must
match it, and no lib or app may import experiments (`spikes`), `demo` or an app (`tests/test_architecture.py`).

## Tests

Tests follow their code: a lib's tests are in `libs/<name>/tests/` and use only that lib and its deps.

## Working on one lib (sparse checkout)

Check out the lib plus its internal dependencies from the table (cone mode also gives the top-level files,
which hold the workspace root and the lock):

```
git clone --filter=blob:none --sparse https://github.com/bglusman/onmysayso.git
cd onmysayso
git sparse-checkout set libs/<name> [libs/<dep> ...]
uv run --package onmysayso-<name> pytest libs/<name>/tests
```

| Lib | `git sparse-checkout set` |
|---|---|
| providers | `libs/onmysayso-providers` |
| memory | `libs/onmysayso-memory` |
| infra | `libs/onmysayso-infra` |
| protocol | `libs/onmysayso-protocol` |
| lua | `libs/onmysayso-lua` |
| programs | `libs/onmysayso-programs libs/onmysayso-lua` |
| router | `libs/onmysayso-router libs/onmysayso-providers` |
| voice | `libs/onmysayso-voice libs/onmysayso-providers` |
| client | `libs/onmysayso-client libs/onmysayso-protocol libs/onmysayso-voice libs/onmysayso-providers` |
| books | `libs/onmysayso-books libs/onmysayso-client libs/onmysayso-protocol libs/onmysayso-voice libs/onmysayso-providers` |
| bench | `libs/onmysayso-bench libs/onmysayso-infra libs/onmysayso-router libs/onmysayso-client libs/onmysayso-protocol libs/onmysayso-voice libs/onmysayso-providers` |
| tools | `libs/onmysayso-tools libs/onmysayso-memory libs/onmysayso-protocol libs/onmysayso-router libs/onmysayso-voice libs/onmysayso-providers` |

`./scripts/check --lib <name>` does exactly this in a temporary clone; CI runs it per lib when the lib or one
of its dependencies changes.
