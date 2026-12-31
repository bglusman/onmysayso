# Simulated Household (`evals/simhouse`)

`evals/simhouse` runs whole, multi-turn conversations through the real voice apps and
household core against an in-memory fake house. No microphones, speakers, Home Assistant
server, or internet connection are needed in `fast` mode.

## What is real and what is faked

**Real production code exercised:**
- `esphome_satellite.session.Session` (`room_speaker`)
- `local_satellite.session.Session` (`computer`)
- `livekit_agent.room_agent.build_core` (`matrix_call`)
- `livekit_agent.matrix_text.TextChats` (`matrix_chat`)
- `VoiceCore`, `WakeGate`, `VoicePicker`, `Introductions`, `CeilingPicker`, recording setup
- `HouseholdBrain`, policy/authority checks, timers/alarms, memory (`LogMemory`), `HomeTool`, `MediaTool`
- `onmysayso_tools.ha.HaClient` (only `_req` — the HTTP answer — is replaced in memory)

**Replaced in `fast` mode (no sockets or audio hardware):**
- Speech-to-text (`MistakeRecognizer` — scripted queue + optional known mistakes)
- Text-to-speech (`SimTts` — in-memory 440 Hz tone + simulated clock delay)
- Voice embedder (`SimEmbedder` — deterministic tone-keyed vectors)
- Language model (`ScriptedHouseLLM` — content-dependent pattern model; does **not** prove a real LLM or the decision router picks a new skill)
- Home Assistant HTTP responses (`InProcessHa._req`) and Audiobookshelf (`InProcessAbs`)
- Device/audio I/O (`SceneDevice`, `_SimAudioRoom`, `_InProcessCallTransport`, `_InMemoryMatrixClient`)
- Virtual clock (`SimClock`) for deterministic timing and window-expiry checks

## Running it

```bash
# Run all scenes via pytest (also run by scripts/check)
.venv/bin/python -m pytest evals/simhouse

# Run one skill or scene via the CLI
.venv/bin/python -m evals.simhouse --skill media
.venv/bin/python -m evals.simhouse --scene music_living_room --satellite room_speaker

# Generate extra seeded variations (pass --massive for sentences you did not write)
.venv/bin/python -m evals.simhouse --variations 2 --seed 42
.venv/bin/python -m evals.simhouse --variations 2 --massive /path/to/en-US.jsonl

# Full mode (real STT/TTS/embedder/LLM servers — refuses and exits non-zero if unconfigured or unreachable)
.venv/bin/python -m evals.simhouse --speed full --config /path/to/simhouse-full.toml
```

In `full` mode, `SIMHOUSE_CONFIG` in the environment is also honored when `--config` is omitted.
If a config points at unreachable servers or a missing model, the run fails loudly with
`FullModeError` and never falls back to fast fakes.

## Writing a scene YAML file

Create a `.yaml` file in `evals/simhouse/scenes/`. Unknown keys, missing expectations,
`value:` instead of `event_value:`, and scenes where zero turns reach the core (unless
`allow_zero_turns: true`) are rejected as errors.

### Top-level keys

| Key | Required | Meaning |
| --- | --- | --- |
| `name` | yes | Unique scene identifier |
| `description` | no | Plain-language summary |
| `skills` | no | List of skills (`lights`, `media`, `timers`, `alarms`, `weather`, `announcements`, `memory`, `people`, `wake`, `latency`, `recording`, `reliability`) |
| `when` | no | ISO timestamp describing when the scene takes place (informational today; core still uses system clock) |
| `room` | no | Room name (default `kitchen`) |
| `satellites` | no | `"all"` or a subset of `[room_speaker, computer, matrix_call, matrix_chat]` |
| `settings` | no | Runtime settings (table below) |
| `people` | yes | List of people (`name`, `role`, `voice`, `known`, `account`, `newcomer`, `voice_similarity`) |
| `house` | no | Fake house contents (`default_room`, `lights`, `players`, `books`, `tracks`, `weather`, `fail_targets`) |
| `lines` | yes | Ordered spoken lines and events (table below) |
| `expect` | yes | Non-empty list of world-state checks (table below) |
| `known_issue` | no | Optional note explaining a known failure |

### `settings` keys

`room_kind` (`shared` | `private`), `wake_phrases`, `wake_word` (`off` | `required`; default `required` on `matrix_call`),
`addressed` (`mode`: `off` | `log` | `on`, `scores`: mapping of utterance to probability for scripted decision model),
`listen_s`, `idle_s`, `conversation_max_s`, `unfinished_wait_s`, `barge_in`,
`barge_in_min_words`, `trust_wake_model`, `while_playing` (`sources`, `behavior`, `linger_s`),
`recording` (`enabled`, `consent`, `account`), `use_people`, `still_learning`,
`llm_delay_s`, `stt_delay_s`, `tts_delay_s`, `turn_deadline_s`, `time_scale`,
`bad_claim`, `bad_claim_kind`, `timeout_s`, `allow_zero_turns`, `echo_guard_s`.

### `lines` keys

- Spoken line: `who`, `say`, `wake` (`true`/`false`/`null`/phrase), `seconds`,
  `pause_mid_s`, `over_answer`, `from_next_room`, `with_noise`, `split_say`,
  `stt_as`, `at_s`, `expect_reply_within_s`.
- Event line: `event` and optional `event_value` (never `value:`). Allowed events:
  `core_down`, `core_up`, `tv_on`, `tv_off`, `music_on`, `wait`, `timers_due`, `seed_memory`.

Note: YAML 1.1 treats bare `on:` as boolean `True`; light entries accept both `on:` and `"on":`.

### Allowed `expect` checks

| Check | Parameters | What it verifies |
| --- | --- | --- |
| `light_on` / `light_off` | `target`, `room`, `entity`, `value` | Light state in the fake house |
| `music_playing_in` | `room`, `title`, `value` | Music is playing in exactly that room (and optional title) |
| `nothing_playing` | `value` | No non-TV player is still playing |
| `book_playing` | `title`, `room`, `value` | Audiobook started (and in `room` when given), not played as music |
| `timer_count` / `alarm_count` / `reminder_count` | `count`, `label`, `include_fired`, `value` | Exact count in the real SQLite scheduler |
| `announcement_heard_in` / `announcement_not_heard_in` | `room`, `text`, `value` | Announcement delivered (or not) to `room` |
| `memory_includes` / `memory_excludes` | `person`, `text` | Text present/absent in that person's memory log/window |
| `person_enrolled` | `person`, `name`, `expected`, `value` | Whether `person` is enrolled (`person_enrolled: false` checks not enrolled) |
| `person_recognized_as` | `person`, `turn`, `value` | Which account handled turn `turn` |
| `first_word_within_s` | `seconds`, `value` | Worst end-of-speech to first-sound latency on `SimClock` |
| `no_false_claim` | `value` | No claim of turning on/off a light, playing media, remembering, or setting a timer without the matching real state change |
| `recording_has_sound` | `value` | At least one non-silent `.wav` file written |
| `spoke_to_tv` | `expected`, `value` | Whether the assistant answered TV lines |
| `asked_back` | `expected`, `value` | Whether the assistant asked a follow-up question |
| `turn_count_at_least` / `turn_count_at_most` | `count`, `value` | Number of turns reaching the core |
| `recovered_after_disconnect` | `value` | Saw disconnect, actually reconnected (`reconnect_count > 0`), and answered afterward (driven through the real `CoreBrain` over an in-memory WebSocket) |
| `sound_played` | `count`, `value` | At least `count` audio replies/messages were actually played (not just side effects) |
| `wording_contains` / `wording_excludes` | `text`, `turn`, `value` | Substring check on replies / TTS output (optionally restricted to turn index `turn`) |

## What a green run allows

**You may conclude:**
- The three voice programs start and carry a scripted conversation through to the core.
- In the scripted cases, one timer is one timer, music plays in the right room and stops on "Librarian, stop", and recordings contain sound.
- Two similar test voices keep separate notes, a guest cannot switch the light, and introductions work on the room speaker, the computer, and in a Matrix call (including after configured and joined wake phrases such as "say so" or "SaySo").
- `sound_played` hears real playing only in the call; on the other two satellites it counts what was spoken into a file.
- None of the pinned known failures has silently been repaired.

**You may not conclude:**
- That a real model or the router picks a new skill. The scripted model still decides that, as this README says openly.
- That children and private memories are protected.
- That answers are quick, that a bare "stop" works, or that a lost connection comes back.
- Anything about `full` mode with real models. Neither the builder nor the reviewer could run it.

**For new skills:** use it to reject, not to approve. Red means look. Green means the old conversations still work, and the skill still needs its human review and a try with the real model.

## What the fast-mode fake model understands

`ScriptedHouseLLM` maps phrases to the offered tools for:
- lights (`turn/switch on/off the <room/name> light`), locks (`unlock`, `front door`)
- timers (`set a <n> minute/second timer`, `cancel/stop timer`)
- stop (`stop`, `quiet`, `cancel`)
- media (`play the audiobook <title>`, bare `<book title>`, `play <query> in <room>`)
- weather (`weather`, `forecast`, `rain`)
- memory (`remember that ...`, `what is / search [household] memory for ... secret/code/password/diary/note`)
- time (`time`)

Anything else returns `"Okay, I heard: <text>"`. It is a deterministic test driver, **not**
a substitute for testing a real model and the decision router in `full` mode.

## Known failures and the ratchet

`evals/simhouse/known_failures.toml` pins each known failure to `(scene, satellite, check, reason)`.
- `max_known_failures` is compared against both `origin/main` and `main` (lowest wins). When neither ref exists, both the CLI and pytest warn loudly.
- `max_known_failures` started at `17`; round 2 lowered it to `6`; round 3 lowered it to `5` after fixing the echo-guard wait in `split_say` and `wait_listening`; calls3 lowered it to `0` after repairing `solo_always_listen`, `SimClock` concurrent sleeps, `matrix_call` people wiring, and `esphome_satellite` wake phrases.
- A crash never matches a known failure.
- A wrong-check failure never matches a known failure.
- A repaired known failure turns the run **RED** until you remove its entry and lower `max_known_failures`.

## Breakage proof

`evals/simhouse/test_breakages.py` breaks the real production code (never the harness,
fake house, fake model, or `SimBridge`) and asserts that each fault turns its named scene
red for the exact expected check (and never via a crash): late reply inside `VoiceCore`
(measured on the `SimClock` that `VoiceCore` waits on), music in the wrong room
(`HaClient.media_call`), duplicate timer (`DeviceTimers.set`), memory under the wrong name
(`MemoryPolicy.append`), false claims (`HaClient.light`, `HaClient.media_call`,
`LogMemory.append`, `DeviceTimers.set`), missing recording (`make_recorder`), child let in
on an adult-only light request (`decide_turn` alone), private memory leaked to another adult
(`mode_flags`), stop ignored (`HaClient.media_call`), bare "stop" over a ringing timer
(`brain.handle_ringing` / `quieter`), window never closing (`WakeGate`), greeting instead of
introduction (`Introductions.reply`), answering the TV (`PlaybackMode.mode`), and core never
reconnecting (real `CoreBrain` over an in-memory WebSocket).
