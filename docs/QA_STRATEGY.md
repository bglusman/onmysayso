# OnMySaySo QA Strategy (Belt-and-Suspenders)

Unit tests verify that code matches its current spec; they rarely catch policies that are
internally consistent yet backwards in a real home. Setting up one device in another room
once surfaced seven such issues (shared rooms disabling speaker-ID, `unknown`/`children`
getting `Tier.ADULT` ceilings on private satellites, raw-audio recording coupled to room kind
and hidden env vars, required `[room] name` missing from the LLM prompt, delayed haiku
false-triggering `REFUSED_LATER_LOCKS`, `min_silence_ms = 450` silently neutralizing VoxTurn
against `hang_ms = 600`, and `children` rejecting enrolled accounts).

This strategy replaces whack-a-mole testing with four complementary layers.

## 1. Dafny Formal Proofs (`spec/dafny/*.dfy` + `*Vectors.dfy`)

Best for **exhaustive policy invariants** checked in seconds across every combination of inputs.

Target extensions:
- **`Voice.dfy`:** add orthogonal `RoomKind` (`Private` | `Shared`), `RecordingConsent`, and
  per-entry speaker ceiling (`Adult` | `Teen` | `Child` | `Unknown`), plus `isChild` on the
  person independent of enrollment state. Prove:
  1. On a `Shared` device, enrolled adults can still be recognized (bounded by device ceiling).
  2. `Unknown` voices are always capped at the configured `unknown` tier.
  3. `RecordingConsent` is independent of `RoomKind`.
- **`Policy.dfy` / `SandboxBudget.dfy`:** for composable timer callbacks/chaining
  (`announce` | `tool` | `turn` | `chain`), prove:
  1. Fire-time access never exceeds `lowered(scheduled_decision, fire_time_decision)`.
  2. High-harm caps (e.g. `Cap.LOCKS`) cannot be bypassed after the originating turn ends.
  3. `chain_depth <= max_chain_depth` (bounded recursion / no runaway loops).

Dafny only proves the *model* (kept honest against Python via `*Vectors.dfy`), so layers 2–4
cover real wiring, natural language, acoustics, and deployment.

## 2. Household Behavior Matrix (Python Contract Tests)

A single readable truth table (`(room_kind, speaker, request, mode) -> expected_outcome`)
targeted at the wired stack (`config.py` -> `VoiceCore` -> `CoreBrain` -> `ToolContext`).
*(Note: `tests/test_household_contracts.py` currently exercises the policy helpers directly; full
end-to-end entry-point wiring tests are planned.)*

| Room | Speaker | Request / State | Expected |
| --- | --- | --- | --- |
| `shared` | enrolled adult | "what's on my calendar?" | identifies adult, answers (not guest) |
| `shared` | unknown voice | "unlock the front door" | refused / restricted |
| any room | enrolled adult | "what room am I in?" | reply contains `[room] name` |
| `private` | adult | "wait 15s, read a haiku about a window" | starts & fires, no lock/cover refusal |
| `private` | adult | "wait 15s, unlock the front door" | refused |
| any room | any | core debug transcripts ON | satellite recording explicitly ON or loudly warns/fails *(planned)* |

Also enforce **anti-footgun config invariants**:
- No dead required config fields (every required field like `[room] name` reaches its consumer).
- Reject `min_silence_ms > hang_ms - 150` (`turn_config.py` enforces this against the room's configured `turn_silence_s`, default `0.6 s` = `600 ms`, accepting `450` and rejecting `451` at the default; when `turn_silence_s` is changed, the headroom scales with it, except that where voices are told apart each recording is capped at `600 ms` so `min_silence_ms` stays at most `450`).
- Changing `room.kind` never disables enrollment or silently changes recording consent.
- Shared defaults stay aligned across `esphome-satellite`, `local-satellite`, and `livekit-agent`.

### Guardrail Homonym Fuzzing
Maintain a small corpus of harmless phrases sharing words with safety rules
(*"haiku about a window"*, *"cover the pot in 5 minutes"*, *"lock in my pasta timer"*,
*"turn off the alarm clock"*, *"remember I'm heading to the garage"*). Assert zero
false-positive security refusals alongside true-positive blocked commands.

## 3. Acoustic Scenario Replay Corpus

A small versioned set of anonymized/synthetic WAV fixtures run through the real
`Segmenter` + `SpeakerId` + `VoxTurn` pipeline:
- quiet office speech (beats `hang_ms` when `min_silence_ms = 200`)
- living-room reverb + background TV/chatter
- `0.6 s` stray noise / cough (never triggers an adult turn)
- mid-sentence thinking pause (`350–500 ms`, does not cut early)
- two overlapping voices

## 4. Post-Deploy 60-Second Smoke Receipt (`onmysayso verify`)

Run after every installer update on a real host (e.g., a deployed satellite host) to print a crisp pass/fail
receipt before human testing:
1. All configured accounts connect and identify cleanly.
2. *"What room am I in?"* returns `[room] name`.
3. `raw_audio` status matches `debug` mode (loud `ON` / `OFF`).
4. `min_silence_ms` leaves headroom below `hang_ms`.
5. A harmless delayed task starts without tripping the lock guard.
