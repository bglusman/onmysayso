# Push-to-talk voice assistant demo (macOS terminal)

The program this project began with, kept because parts of it are still used: `apps/ha-chatterbox-tts` speaks with its voices, and its
tests guard the shared libraries. It is not the household core (`core-py`), and it has its own settings and defaults: **with an API key set,
normal turns go to hosted models.** It was built on Apple silicon Macs and expects model servers that you set up yourself.

Per turn: mic (only while the key is held) -> Qwen3-ASR 1.7B + Silero VAD hallucination filter -> strip a leading
"Librarian" -> privacy rule -> router (hosted Jev via OpenCode Go raced against local Qwen 4) -> timer /
weather / office light / LLM -> the user's TTS voice, streamed clause by clause. Each turn prints one timing line.

| stage | local | hosted |
|---|---|---|
| STT | `--stt local` Qwen3-ASR 1.7B (`--stt-size 0.6b`) | `--stt gemini` (Gemini 3.5 Flash-Lite, free tier, falls back to local) |
| router | `--router local`: a model server on this computer (`Qwen4-35B-A3B-4bit`), then a second one, then Ollama llama3.2 3B | `--router hosted` Jev 1.14 + head (Go `/systemone`); `--router hedged` (default) races both |
| LLM | `--llm local`: the same servers, then Ollama `qwen3.8:27b-q4_K_M` | `--llm hosted` (default) Go `claude-haiku-5-5` (`--llm-model qwen4-max` etc.) |
| TTS | per user from `voices.toml` (`--user`); household default `chatterbox-turbo`; also `chatterbox`, `qwen3-tts-1.7b`, `qwen3-tts` (0.6B), `ming`, `breeze-tts-2` (personal use only) | `--tts elevenlabs`, `openai`, `gemini` (reply text only, never a reference voice; private turns use the local emergency voice) |
| whole turn | - | `--engine gemini-live` |

Rules in code: a private or off-the-record turn (see Privacy modes) keeps router, params and LLM local. Hosted router or LLM errors fall back to local;
any other failure speaks a short error and the demo carries on. Home Assistant can only ever call
`light.turn_on`/`light.turn_off` on `light.office_lamp` (an example: put your own light into `ha.py`); everything
else is refused (`libs/onmysayso-tools/src/onmysayso_tools/ha.py`, tested). HA is dry-run unless you pass `--ha-real`.
With `--stt gemini` the audio goes to Google before the privacy rule can see the words; use `--stt local` for
private turns. On `--engine gemini-live` privacy rules do not apply.

### Local defaults

- **Local LLM and local router:** `Qwen4-35B-A3B-4bit` on an OpenAI-compatible server at `http://127.0.0.1:18090`
  (`--local-llm-base` / `--local-router-base`, or `STUDIO_LLM_URL`). A bearer key is read from `OMLX_API_KEY` and never printed; without
  the right one the server answers 401 and the demo falls back.
- **Automatic fallbacks, in order:** if a server is unreachable (1 s TCP check) or errors before its first token, the next one is used:
  a **second server** (`--studio-b-base` or `STUDIO_B_LLM_URL`, model `--studio-b-model`; none by default), then **Ollama on this computer**
  with `qwen3.8:27b-q4_K_M` (`--local-llm-fallback-model`) and `llama3.2:3b` (`--local-router-fallback-model`). Pass `''` to turn the
  Ollama fallback off. With Ollama alone:
  `--local-llm-base http://127.0.0.1:11434 --local-llm-model qwen3.8:27b-q4_K_M --local-router-base '' --local-router-model llama3.2:3b`.
- **What it measured in December 2026** on an Apple M1 Ultra: first token of the warm local model after 131 ms, a reply of two sentences in 619 ms;
  the router right in 0.938 of 48 test sentences.
- **STT finals:** Qwen3-ASR 1.7B 8-bit (fewer errors on children than 0.6B in our test: 21.8% against 25.5% of words);
  `--stt-size 0.6b` for small hosts.
- **Skills:** "office light", "office lights" and "the office lamp" all mean `light.office_lamp`;
  other rooms are refused. Timer questions ("how long is left on the timer?", "what timers do I have") answer
  from the running timers and never set one.

## Agent: everything that is not a skill

Skills are only a small fast path (timer, office light, weather). Any turn the router does not confidently own goes
to a tool-enabled agent (`libs/onmysayso-tools/src/onmysayso_tools/agent.py`): no skill matched, an anaphoric follow-up ("make it ten minutes",
"what was that recipe", "turn it off"), or a second clarify in a row. `--no-agent` restores plain chat.

- **Loop:** up to `--max-steps 4` LLM calls per turn (`[agent] max_steps`); the last call is offered no tools, so it
  must answer. Replies are short and spoken; text streams to TTS clause by clause as it arrives. Before a slow tool
  (web search, fetch, memory search) with nothing said yet it says "Let me look that up." / "Let me check."
- **Models:** hosted `--llm hosted` (default) is Go `claude-haiku-5-5` over `/chat/completions` with `tools`
  (verified 2026-12-08: 461 ms tool call; kimi-k3, glm-5.4, deepseek-v4.1-flash and gemini-4-argon also call tools
  but take 2-5 s). Local is the model server above (OpenAI-compatible tools, streamed) with Ollama `qwen3.8:27b-q4_K_M`
  (native `/api/chat` tools) as the fallback. Hosted errors fall back to local.
- **Tools** (`libs/onmysayso-tools/src/onmysayso_tools/tools.py`): `set_timer`, `query_timer`, `list_timers`, `cancel_timer`; `office_light`
  (same hard allowlist and `--ha-real` gate as the skill: only `light.office_lamp`); `weather`;
  `ha_state(entity_id)` (read-only GET, a few attributes, only on the HA read allowlist: `weather.forecast_home`,
  `sensor.office_*`, the office light, plus `HaClient.read_allowlist`; locks, alarms, cameras, people and device
  trackers are always refused for guests and `child = true` users); `web_search(query)` (Brave Search with `BRAVE_API_KEY`
  from the launch environment, else keyless DuckDuckGo HTML; the startup line says which); `fetch_url(url)`
  (public addresses only: every hop, redirects included, must resolve to `ip.is_global` addresses, no
  `.local`/`.internal` names, and the connection is pinned to the checked IP; 1.5 MB download cap, 4000 chars of text; schema.org recipes come back as name, ingredients and steps);
  `remember(fact)`, `memory_search(query, scope)`, `forget(what)`; `get_time`. Tool errors are reported to the
  model, never crash a turn.
- **Privacy modes**: `normal`; `private` (default phrases "keep this private",
  "private", "privately": stored, visible only to that person, local LLM only, not offered `web_search`/`fetch_url`
  and dispatch refuses them, local routing, local voice when the chosen voice is hosted); `off_the_record`
  ("off the record": the same, and never stored). The mode on a turn is the **most restrictive** of the device
  default, the user default and any phrase in the utterance (tested). Phrases are configurable in
  `[privacy]` (household), `[users.<name>]` and `[devices.<name>]`; user and device phrases add to the household
  list, e.g. `private_phrases = ["just between us"]`. `--device NAME` picks a device profile (default
  `[devices] default`); a device with `default_mode = "off_the_record"` never stores anything.
- **Guest mode:** no `--user`, or a user not in `config.toml [users]` or `voices.toml [users]` (later: an
  uncertain speaker). Guests keep only this session's window, in memory: nothing is written to the log, no hot
  profile, no `memory_search` over stored data (only their own window), and `remember` says "I can't remember
  things for guests, so nothing was stored." Every reply starts with a marker so a misidentified household member
  knows: the session's first reply "Guest mode, I won't remember this. ...", later ones "Guest mode: ..."
  (`[guest] first_marker`, `marker`); the turn line starts with `[GUEST]`. Guests use the **local** router, LLM,
  STT and voice only, but may use `web_search` and `fetch_url` (only the query leaves
  the house). Guest and household turns never see each other's window.
- **Remember / forget:** `remember` on an off-the-record turn says "This turn is off the record, so nothing was
  stored." A hosted turn's `forget` can neither delete nor reveal private (person) memories.
- **STT:** with `--stt gemini`, a guest, or a private / off-the-record device or user default, uses the local STT
  (decided before any audio is sent).

### Memory (`libs/onmysayso-memory/src/onmysayso_memory/memory.py`)

`MemoryStore` protocol: `append`, `recent`, `search`, `profile`, `forget`, `health`, `capabilities`; one
`MemoryPolicy` in front of every backend adds the session window, `open_items` (from live timers, not the log),
async writes and the privacy filter (applied to reads before ranking). Config in `apps/ptt-demo/src/ptt_demo/config.toml`
(`--config FILE`), `--memory` overrides the backend, `--user` sets the scope (default `household`):

```toml
[memory]
backend = "log"             # "log" | "none" | "package.module:factory" (any MemoryStore)
recent_n = 12
session_idle_minutes = 30
profile_max_chars = 1500
[memory.log]
path = "~/onmysayso-data/memory/events.sqlite"

[privacy]                   # household defaults
default_mode = "normal"     # "normal" | "private" | "off_the_record"
private_phrases = ["keep this private", "keep that private", "keep it private", "private", "privately"]
off_the_record_phrases = ["off the record"]

[users.robin]               # known user: adds phrases, may set its own default_mode
private_phrases = ["just between us"]

[devices]
default = "office"
[devices.office]
default_mode = "normal"
[devices.guest-room]
default_mode = "off_the_record"

[guest]
first_marker = "Guest mode, I won't remember this."
marker = "Guest mode:"
```

- **log:** append-only SQLite + FTS5 under `~/onmysayso-data/memory/` (outside the repo), FTS over the corrected text
  and the raw transcript. Each turn stores the utterance (raw transcript + command), short tool results and the
  final reply; `forget` marks events forgotten (hidden from every read), it does not rewrite the log.
- **In the agent's context:** the hot profile (that user's `remember` facts), open items (running timers), this
  session's recent window (a new session after 30 idle minutes), and a speculative FTS prefetch on the command
  from earlier sessions. `memory_search` is the tool for anything else.
- **Private turns** are stored with `visibility=person`: readable only by the same `--user` and only by the local
  model; never in a hosted prompt (tested). **Off-the-record** turns and **guest** turns are never written to disk;
  they live only in the in-process session window (tested).
- Another store can plug in through `backend = "package.module:factory"`.

## How to run it (5 steps)

1. In a terminal at the root of the repository, set the keys you want to use (`OPENCODE_GO_API_KEY`, `GEMINI_API_KEY`, `HOME_ASSISTANT_TOKEN`)
   and run `unset UV_ENV_FILE`. The speech models need an environment of their own: point `PTT_PYTHON` to its Python.
2. Start Ollama with a small context (the default 128k made llama3.2 take 18 GB):
   `OLLAMA_CONTEXT_LENGTH=4096 OLLAMA_MAX_LOADED_MODELS=2 OLLAMA_KEEP_ALIVE=20m ollama serve &`
3. Run it (dry-run HA, speakers on):
   `apps/ptt-demo/run`
   Hold SPACE to talk, release to send, `q` to quit. Warm-up takes ~10-20 s. If the hold does not work well,
   add `--toggle` (press SPACE to start, again to stop). All-local: `--router local --llm local`.
   Gemini Live: `--engine gemini-live`.
4. Permission prompts: the first time the mic opens, macOS asks "Terminal would like to access the microphone":
   allow it (System Settings > Privacy & Security > Microphone > Terminal). No Accessibility or Input Monitoring
   permission is needed: key hold is detected from terminal key repeat (`InitialKeyRepeat`/`KeyRepeat`), so
   with key repeat turned off use `--toggle`. The mic is only open while the key is held.
5. Real office light: add `--ha-real`. Only `light.office_lamp` can be switched; the startup line shows
   `mode=REAL`. Try "turn on the office light".

Files only, no mic or speakers:
`apps/ptt-demo/run --wav apps/ptt-demo/src/ptt_demo/clips/*.wav --dry-audio --ha-dry-run --wait-timers 70`
(replies go to `~/onmysayso-data/runs/ptt/replies/`).

## Hands-free (`--hands-free`)

Say "Librarian, ..." instead of holding a key. Pipeline: always-on wake detector (sherpa-onnx keyword spotting,
CPU, ~1% of one core) -> on trigger, record until end of turn -> STT -> tolerant wake confirm on the transcript
(`libs/onmysayso-voice/src/onmysayso_voice/wake.py`, so "Librarians, ..." still counts; a turn whose transcript does not start with the wake
word is dropped silently) -> the normal pipeline.

`apps/ptt-demo/run --hands-free` (add `--user robin` for your voice and emphasis
baseline; all the usual flags work). Ctrl-C quits.

| flag | does |
|---|---|
| `--trailing-silence-ms 500` | end of turn after this much Silero-VAD silence |
| `--wait-mid-sentence` | at the first end-of-turn point, transcribe what was said; if it ends on "for", "and", "the", a comma... wait `--mid-sentence-extra-ms` (700) longer, once |
| `--turn duplexjev` | ask a DuplexJev model server at `127.0.0.1:8771` whether you finished instead (not part of this repository); not the default |
| `--echo-tail-ms 300` | after a reply (or a timer announcement) the mic stays ignored this long |
| `--wake-score 2.0`, `--wake-threshold 0.15` | KWS sensitivity (higher threshold = fewer triggers) |
| `--ring-s 2.0` | pre-trigger ring buffer length |

- **Privacy:** before a trigger, audio only reaches the wake detector, the VAD and a 2 s ring buffer in memory.
  Nothing is written or sent. After a trigger the ring (which holds "Librarian") plus the command go to the same
  STT as push-to-talk.
- **Echo, no barge-in:** while the assistant is thinking or speaking, mic frames are dropped, plus the echo tail.
  You cannot interrupt a reply in this mode yet; wait for it to finish.
- **Model:** sherpa-onnx `kws-zipformer-gigaspeech-3.3M` (Apache-2.0), unpacked under
  `~/onmysayso-data/vendor/kws/` (download from the sherpa-onnx `kws-models` release if missing). The wake word is
  configured as text (BPE tokens for LIBRARIAN / HEY LIBRARIAN / LIBRARIANS); no training, no access key.
- Files only (no mic): `--hands-free --wav a.wav ... --dry-audio --ha-dry-run` streams each file through the
  detector as if live. Wake evaluation: `PTT_MODULE=ptt_demo.wake_eval apps/ptt-demo/run gen` then `run [--sweep] [--confirm]`.

## Emphasis: teach mode and the shadow line

Every cascade turn (push-to-talk and hands-free) ends with a shadow emphasis score, e.g.
`... | emph: timer 0.72 (warming)`:

- `timer` - the skill keyword heard in the turn (timer, recipe, light, weather); `emph: - (top now)` when there
  is none (it then names the most stressed word).
- `0.72` - confidence that you stressed that keyword (0-1).
- `(untrained|warming|trained)` - your calibration for that keyword: untrained = a speaker-normalised default
  (loudness and rise-fall weigh most), warming = at least one stressed and one unstressed
  example, blended in; trained = three of each, your own model only. Guests (no `--user`) are always untrained.
- **Shadow only:** it is computed after the reply has been spoken and never changes routing or the action (tested).
  It costs 0.2-0.4 s after the reply, 1.4 s on the first turn (Whisper word timings + Praat). Each turn appends numbers (no audio, no
  transcript) to `~/onmysayso-data/runs/ptt/emphasis.jsonl`, except guest and off-the-record turns (nothing stored). `--emphasis off` disables it; `--emphasis duplexjev`
  asks the DuplexJev server instead.
- **Organic learning** (with `--user`; `--no-emph-learn` to stop): a turn that mentions a keyword but is routed
  elsewhere adds an unstressed example; a repair ("no, a timer") adds a stressed one. Confirmations are not built.

Teach explicitly (mic, Enter to start and stop each take):
`apps/ptt-demo/run --teach --user robin [--teach-keywords timer recipe]`.
Per keyword it asks for the command with the keyword STRESSED, the same command flat, and a sentence that only
mentions the word. One teach round makes a keyword `warming`; three rounds (or organic examples) make it
`trained`. Only cue numbers (loudness, rise-fall, duration with the function-word discount, pitch, each z-scored
within the utterance) are stored, in `~/onmysayso-data/emphasis/<user>.json`, outside the repo. Audio is discarded.

## Tests

- `uv run pytest apps/ptt-demo/tests` - pure logic: agent loop with a fake LLM (dispatch, step cap, privacy gating,
  allowlist through the tool path, follow-ups), memory protocol on the log backend, allowlist refusal, privacy, routing glue, timer, key hold, pipeline with
  fakes, hands-free ring buffer / end-of-turn / wake state machine / echo mute, teach storage, calibration states,
  and the shadow-never-routes guarantee.
- `PTT_E2E=1 uv run pytest apps/ptt-demo/tests/test_e2e.py` - real models on the clips in
  `apps/ptt-demo/src/ptt_demo/clips/` (Kokoro-generated) in `--dry-audio --ha-dry-run`; needs `~/onmysayso-data/venv-speech` and Ollama. This Python environment (speech models with MLX) is not described yet: there is no list of what to install in it.

## Voices

Warm first audio per clause, measured on an Apple M5 laptop (Kokoro is 132 ms):

| try | flags | first audio | cost |
|---|---|---|---|
| Qwen3-TTS 1.7B, warm style | `--tts qwen3-tts-1.7b --voice aiden --tts-style warm` (voices: ryan, aiden, serena, vivian, ...) | ~250 ms | +110 ms, 3 GB, 3 s cold |
| Chatterbox Turbo | `--tts chatterbox-turbo` | ~240 ms | +110 ms, 1.4 GB |
| Chatterbox | `--tts chatterbox --tts-exaggeration 0.8` | ~430 ms | **+300 ms per clause**, 14 s load |
| ElevenLabs | `--tts elevenlabs --voice rachel` (`sarah`, `adam`, or a voice id; `--tts-model eleven_v4_turbo`) | not measured | per character, needs `ELEVENLABS_API_KEY` |
| OpenAI | `--tts openai --voice cedar` (or `marin`; `--tts-style narration` default, `none`, or free text) | not measured | needs `OPENAI_API_KEY` |
| Gemini | `--tts gemini --voice Kore` (`gemini-3.8-flash-tts`; not streamed) | not measured | needs `GEMINI_API_KEY` |

`--tts-style` is `warm`, `narration`, `none`, or free instruct text (Qwen3-TTS and the hosted voices). Hosted TTS
sends only the reply text, never your audio. Kokoro and macOS voices are not offered; see
"Per-user voices" for the emergency fallback.

## Per-user voices, cloning and voice packs

Each person picks their own reply voice in `apps/ptt-demo/src/ptt_demo/voices.toml` (keyed by user name; the speaker-ID label will
select the same key later). Unknown users, and speaker-ID matches under the confidence threshold, get `[default]`,
which is **Chatterbox Turbo**.

```toml
[default]
backend = "chatterbox-turbo"

[users.robin]
backend = "qwen3-tts-1.7b"
voice = "aiden"
style = "warm"

[users.alex]                       # a consented clone; keep the wav out of git
backend = "chatterbox-turbo"
reference = "~/onmysayso-data/voices/alex-10s.wav"

[users.sam]
backend = "breeze-tts-2"           # non-commercial licence: opt in explicitly
personal_use = true

[users.guest]
pack = "ship-computer"    # libs/onmysayso-voice/src/onmysayso_voice/voices/<pack>/profile.toml
```

Profile keys: `backend`, `voice`, `reference`, `reference_text`, `style`, `exaggeration` (chatterbox), `fx`,
`model` (hosted), `personal_use`, `pack`. Flags override the profile:

| flag | does |
|---|---|
| `--user NAME` | use NAME's profile (unknown names get the default voice, and guest mode) |
| `--device NAME` | device privacy profile from `config.toml [devices.NAME]` |
| `--voices FILE`, `--voice-packs DIR` | another voice book / pack directory |
| `--tts BACKEND` | another backend (drops the profile's backend-specific fields) |
| `--voice-ref WAV` | clone this consented clip (local backends only; hosted backends refuse it) |
| `--voice-ref-text TEXT` | exact transcript of the clip (required by `ming` and `breeze-tts-2`, improves Qwen3) |
| `--voice-fx dashboard\|computer\|none` | effects chain on the reply voice |
| `--personal-use` | allow `breeze-tts-2` |

Cloning: `chatterbox-turbo`, `chatterbox`, `qwen3-tts-1.7b` and `qwen3-tts` (both switch to their **Base**
checkpoint when given a reference, so no preset voice or style), `ming`, `breeze-tts-2`. The clip is made mono,
resampled to the model rate, trimmed of edge silence, normalised, refused under 3 s, warned under 5 s and cut at
15 s (10 s for Ming), then cached in `~/onmysayso-data/runs/ptt/refcache/`. Chatterbox encodes the reference once at
load. Aim for about 10 s of clean speech. Warm first audio with a cloned voice on that laptop: Turbo 160 ms, Qwen3 0.6B 206 ms,
Qwen3 1.7B 229 ms, Breeze 276 ms, Chatterbox 494 ms, Ming 978 ms.

Emergency voice (hidden, not selectable): if the chosen voice fails before a clause's first audio, or a private
turn is on a hosted voice, the demo speaks with stock Chatterbox Turbo and prints `EMERGENCY TTS FALLBACK`. Only
when the chosen voice is stock Turbo itself is Kokoro the last resort.

Voice packs: `libs/onmysayso-voice/src/onmysayso_voice/voices/<name>/profile.toml`, plus optional `reference.wav` and `reference.txt` (the transcript).
A dropped-in `reference.wav` replaces the pack's preset voice. Audio in that tree is gitignored and never gets committed. Use only a recording whose speaker agreed to it. The shipped packs (`butler`, `ship-computer`,
`dashboard`) are stock voices with style prompts and `fx`.
