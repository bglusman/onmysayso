# Roadmap and scorecard

Status: working draft, 2026-12-30.

**Core principle:** no new infrastructure ahead of how it feels to talk to it. Good ideas are parked, not thrown away, and every feature
is measured against a **scorecard for households in general**: somebody living alone, a couple sharing a room, a family with children,
guests.

## 1. General-household scorecard (8 metrics)

Measured with the features on together (playback mode, follow-up, voice recognition, false-wake check): most defects found in real use
came from features meeting each other. Where possible by voice, not typed.

| # | Metric | Baseline of 2026-12-29, with its limits | Source |
| --- | --- | --- | --- |
| 1 | **Time to first audio** (median and p95) | Median about 2.5 s in two rooms and 2.9 s in a third (more than half answered by a model; about 200 real turns over 3 days in one household); **p95 not measured yet** | timing logs + `evals/models` |
| 2 | **False wakes** (two stages) | **Wake stage:** 1 false wake in 599 s of real talk (one room; too short for a rate). **Was it meant for the assistant:** 113 of 120 unintended ones caught at cutoff 0.85 (made-up cases) | `evals/wake`, `evals/addressed` |
| 3 | **Missed wakes and cut-off requests** | 4 of 120 real requests ignored at cutoff 0.85 (made-up cases); 8 synthetic noise clips (too few for a rate) | `evals/addressed`, `evals/audio` |
| 4 | **Picking the right skill** | Pilot on MASSIVE in English for decision models: 452 requests for each model ([results](eval/2026-12-29-decision-models.md)) | `evals/router_gate`, `evals/massive_forms` |
| 5 | **False refusals** of harmless requests | 0 of 8 look-alikes ("read a haiku about a window") refused | `tests/test_household_contracts.py` |
| 6 | **Tasks completed** | Whole-conversation scenes exist; not yet run with everything on | `apps/esphome-satellite/tests/test_scenes.py` |
| 7 | **The conversation survives** ("yes", "turn it off", for each kind of person and model) | Covered by scenes and regression tests; no rate at the time | the same scenes |
| 8 | **Works with nothing local** (share of tasks with no model hardware at home) | Not measured yet. The rule: nobody should need model hardware | none yet |

Newer results are in [`docs/eval/scorecard/`](eval/scorecard/) and shown by `python -m evals.scorecard`.

## 2. Harnesses (reuse them)

- **`evals/audio`**: the real wake, voice-activity and turn-end code with noise mixed in at set levels.
- **`evals/wake`**: false wakes per hour of microWakeWord models over folders of sound.
- **`evals/addressed`**: 240 made-up cases for three ways to ignore speech that was not meant for the assistant.
- **`evals/models`**: comparison of chat models ([results](eval/2026-12-29-chat-models.md)).
- **`evals/router_gate`**: replay of recorded decisions; CI notices when picking a skill gets worse.
- **`evals/massive_forms`**: filling in a skill's arguments on MASSIVE and SLURP.
- **`evals/voice_bench`**: one bench for every voice engine.
- **`evals/household`** and the scenes: whole conversations through the real gateway.
- **`spec/`**: the permission rules in Dafny, with test vectors for the Python code.

## 3. Public data sets

Read the licence before using one, and **never pass on audio that may not be passed on**. Recordings of a household stay in that household.

| Data set | Used for | Licence |
| --- | --- | --- |
| MASSIVE (English) | picking skills and their arguments | CC BY 4.0 |
| SLURP | the same with real recognition errors | text CC BY-NC 4.0; for testing only, nothing of it is here |
| DEMAND, MUSAN | background noise, music and speech | CC BY 4.0; not included |
| Home Assistant `intents` | usual ways to ask for things at home | CC BY 4.0 |
| Fluent Speech Commands | simple spoken commands | CC BY-NC-ND 4.0; not used so far |

## 4. Next

**Now: reliability and measuring**

- A hosted-only installation that answers everybody, also children, guests and unknown voices, on ordinary turns, without any server at
  home (speech recognition and speech output need one today).
- Named model endpoints, and choosing where each kind of turn runs.
- Hearing the end of a request while somebody talks in the background: see [who hears best that a request is
  over](eval/2026-12-30-turn-end-in-noise.md). Requests with pauses in the middle come first, then a new default.

**Then: how it feels**

- Ready-made policy packs, for example for teenagers.
- Lights, timers, stop, pause and volume in under 300 ms, a short sound as an answer, and friendlier repair questions.
- Audiobooks through Music Assistant.
- Tests on real voices that agreed to it, and on public speech.

**Parked**

- A shared collection of policy scripts.
- Another script language than Lua.
- More client platforms.
- A chat model tuned for spoken replies.

## 5. Promises not kept, or not checked

`tests/promises.toml` lists what the core promises. These are not done, or nobody has verified them; `tests/test_promises_list.py`
fails when one of them is missing here.

| Promise | State |
| --- | --- |
| `bare-private-trigger` | unchecked: the phrases are tested in the library, not in the core |
| `web-tools-guarded` | unchecked: the parts are tested, not the whole |
| `own-privacy-phrases` | missing |
| `emphasis-shadow` | missing in the core; only the demo has it |
| `hosted-finals-only` | unchecked |
| `ways-in` | unchecked |
| `gemini-live-opt-in` | unchecked |
| `wake-word` | unchecked |
| `voice-per-person` | unchecked |
| `skill-adds-no-core-file` | missing: the core still knows some skills by name (`tests/test_core_names_no_skill.py` lets the number only fall) |
| `decider-kind-and-place` | missing |
| `game-judged-by-decision-model` | missing |
