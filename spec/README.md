# Reference model of the household policy rules

A Dafny model of the On My Say-So household core's policy rules, with machine-checked proofs, and the test vectors generated
from it. Every core, in any language, is meant to pass the same vectors (the Cedar approach: a proved model plus
differential testing). core-py is one implementation among several.

```
spec/dafny/    the model and its proofs (Caps, Policy, Voice, Gateway, Demotion, Reauth, ZoneIsolation, SandboxBudget, PolicyDelegation, Glue),
               the vector generators (PolicyVectors, ReauthVectors and the ends of the other modules), Main.dfy, generate.sh,
               VERSION (Dafny) and Z3_TESTED (the solvers the proofs are known to verify with)
spec/vectors/  the generated vectors, one JSON object per line, one file per kind (committed; deterministic)
spec/check     proofs verify + committed vectors equal what the model generates (also run by ./scripts/check)
spec/known-gaps/  vectors core-py is known to differ on, each with its issue: core-py.txt (protocol runner) and
               core-py-in-process.txt (in-process runner). A gap that closes fails until its line is removed.
```

## Run it

```sh
brew install dafny                  # 4.11.0, pinned in spec/dafny/VERSION (needs .NET; brew pulls it in)
spec/check                          # pin the solver, verify every proof, then check spec/vectors is current
spec/dafny/generate.sh              # rewrite spec/vectors from the model (Python backend: no .NET SDK needed)

# core-py, in process, and the proof that these tests can fail
uv run pytest core-py/tests/test_spec_vectors.py core-py/tests/test_gateway_spec_vectors.py core-py/tests/test_reauth_vectors.py
uv run pytest core-py/tests/test_spec_seeded_defects.py
# any core, through the WebSocket protocol only (the household suite's --server-cmd contract)
uv run pytest tests/conformance/household/test_spec_vectors.py --server-cmd 'path/to/core --port {port} --config {config}'
# the memory zones and the program sandbox
uv run pytest tests/spec_vectors
```

`./scripts/check` runs all of these. It runs `spec/check` when `dafny` is on PATH (skipped with a message otherwise; CI
installs the pinned, checksum-verified release and fails without it).

Solver pin: `spec/check` verifies with the Z3 bundled in the official Dafny release (what CI installs: 4.12.1) or, for a
Homebrew dafny that bundles none, the `z3` on PATH, and refuses any version not listed in `spec/dafny/Z3_TESTED`
(`SPEC_ALLOW_UNTESTED_Z3=1` tries it anyway, with a warning). A proof that only one solver accepts is split into smaller
steps, never weakened. The per-assertion time limit is 120 s.

## When you change the policy

Change the model in the same pull request: edit `spec/dafny`, run `spec/dafny/generate.sh`, and say in the description which
property changed and which row of `docs/DECISIONS.md` it follows, if one changed. A new tool fails `spec_adapter.py` until it has a row in `Policy.dfy`.

## The compiled rules the core runs

The core does not keep its own copy of these rules. `libs/onmysayso-policy/generate.sh` translates the model
(`Compiled.dfy`) to Rust, the output is committed in `libs/onmysayso-policy/generated/`, and a thin Rust and PyO3 layer
makes it the Python module `onmysayso_policy`. `spec/check` fails when the committed output is not what the model gives.

`dafny translate` leaves out `requires` clauses and `ghost` predicates: they are duties of a verified caller. Code outside
Dafny therefore enters through `Boundary.dfy`, whose functions have no preconditions and refuse what they cannot judge.

| Asked of the compiled model | Still written in Python |
|---|---|
| What a device or gateway turn may do; what an attested account is granted | Reason strings; `others_listening`; a playing source with nobody recognized; memory for a child |
| Which built-in tool is offered and may run; whether a hosted model may see a turn | Skills, MCP tools, what text from outside closes, `ask_first` and the other named decisions, delegation between policy scripts |
| A speaker slot's identification and demotion; whether evidence brings a demoted account back | Voice-introduced newcomers; the generation ledger |
| Which zone a turn goes to; who may read a zone | Which rules a turn hits (phrases, time windows); writes and retention |
| - | The sandbox budget (`SandboxBudget.dfy`), the voice-to-access rules of `onmysayso-voice` and the room policy |

A score is a float where it is measured and an integer in the model. The rules only compare it with thresholds, so the
library maps it in a way that keeps every such comparison (`rust/scale.rs`).

## What is proved

Proved about the model, for every input, not only the vectors. Each property has at least one `Witness_*` lemma: a concrete
input where the interesting case really occurs, so the statement is not vacuous.

| # | Property | Where |
|---|---|---|
| 1 | Effective caps are a subset of the ceiling; a guest hint or a limit on a device only lowers; an unknown ceiling fails closed; only an adult ceiling can hold a high-harm cap | `Policy.CeilingBound`, `GuestHintOnlyLowers`, `DeviceLimitOnlyLowers`, `UnknownCeilingFailsClosed`, `HighHarmOnlyForAdultCeiling` |
| 1 | A guest (a guest hint, or nobody identified) has at most a guest's caps (so no memory and no hosted model), and never the game, the listening mode, an audiobook, or an answer about people | `Policy.DeviceGuestHasGuestCaps`, `GuestLimits`, `Gateway.GatewayGuestHasGuestCaps` |
| 1 | Voice: caps never exceed the device ceiling (a shared device never reaches high harm); on personal and child devices voice only lowers; off/learn ignore the voice | `Voice.VoiceWithinCeiling`, `VoiceOnlyLowersOffShared`, `SharedRaiseNeverHighHarm`, `OffAndLearnIgnoreVoice`, `ChildDeviceNeverRaised` |
| 2 | An attested adult's caps are within the grant and the ceiling; the default excludes high harm; high harm needs an explicit opt-in; without a limit, an attested turn is a child turn only for a child or unknown ceiling | `Gateway.AttestedWithinCeilingAndGrant`, `DefaultExcludesHighHarm`, `HighHarmNeedsOptIn`, `AttestedChildOnlyForChildCeilings` |
| 2 | On a gateway turn a guest hint and a speaker limit, alone or together, only lower and never undo a guest's or child's restrictions; a restricted speaker has at most the unknown baseline and a child's protections; an adult lowered to teen has no web, no high harm and no sight of the adult's private memory | `Gateway.HintAndLimitOnlyLower`, `HintAndLimitKeepRestrictions`, `RestrictedIsAtMostUnknownAndChild`, `TeenLimitBounds` |
| 3 | Null/mixed scores never demote; demotion only after `after` consecutive bad turns (or the hard threshold); identify resets; slots are independent; a not-identified slot resolves to exactly the unknown baseline, whatever hint or limit comes with the turn | `Demotion.P3a_*`, `P3b_DemotionCause`, `P3d_*`, `P3e_*`, `NoDemotionWithoutBad`; `Gateway.NotIdentifiedIsUnknownBaseline`; `Glue.*` |
| 3 | A demotion invalidates older connection generations; reconnects require a qualifying voice score after demotion, and reauthenticating one connection leaves others stale | `Reauth.DemotionInvalidatesEveryOldSlot`, `ReconnectCannotEraseDemotion`, `OnlyFreshQualifyingVoiceCanRestore`, `RestoringOneConnectionDoesNotRestoreAnother` |
| 4 | No read from zone B in a turn routed to zone A; overrides touch only their own session key, and the empty session id stores, reads and clears nothing; valid config forbids cross-zone reads and needs ttl_minutes > 0; guests, unknown people and people the roster does not know read nothing; routing is total | `ZoneIsolation.P4a_*` ... `P4e_*`, `P4b_EmptySessionNeverStores`, `P4d_PersonOffTheRosterReadsNothing` |
| 5 | Calls never exceed `max_calls`; total sleep never exceeds the runtime budget; each sleep never exceeds `max_sleep`; after an abort everything fails with the first code | `SandboxBudget.P5a_*`, `P5b_*`, `P5c_*` |
| 6 | One decision per turn: a known tool dispatches exactly when it is offered under that decision; an offered network tool implies web egress allowed, nothing private in the prompt, not a child | `Policy.OfferedIsAllowedDispatch`, `OfferedNetworkSafety`, `DecisionSafety` |
| 7 | Private content left in the prompt by an earlier turn takes away every way out of the house (network tools, hosted model, text in logs, a streaming search, a spoken timer label) and no local tool | `Policy.PrivateContextStaysHome` |
| 8 | When the speaker's identity is withdrawn mid-turn, dispatch only loses tools, and what is left is a local answer | `Policy.WithdrawalOnlyLowers` |
| 9 | Policy delegation guards (single-step): depth bounds (incl. `builtin`), undeclared targets (incl. `builtin`), runtime cycles, timeout/error/invalid-shape/caught-guard fail-closed fallbacks, restrictiveness marker on every core fallback (`P5`; concrete fields pinned in Python), and direct vs. nested `(ValueError, TypeError)` builtin error propagation | `PolicyDelegation.P1_*` ... `P6_*`, `Witness_PolicyDelegation` |

## What only the vectors test

That core-py implements the model is tested on the vectors, not proved. The in-process runner calls the real `decide_turn`,
`GatewayRegistry`, `offered_tools`, `dispatch_tool`, `may_use_hosted`, `HomeTool`, `resolve_access`, `ZoneRouter`,
`run_program` and `PolicyDispatcher` (`PolicyDispatcher` uses stubbed decision/engine callbacks rather than tool bodies); `spec_adapter.py` copies no rule. `test_spec_seeded_defects.py` breaks one permission at
a time in a copy of the sources and requires a named vector to fail.

| kind (count) | input | expected | run against |
|---|---|---|---|
| `turn_decision` (480) | ceiling (all spellings, incl. `"ADULT"`, `" teen "`, `""`), user, mode, guest hint, device limit, private context, prefer_hosted | profile, caps, flags, offered tools, dispatch groups, dispatch after withdrawal, what tool bodies may do | core-py in process; any core through the protocol (216 of them: offered tools, hosted routing, guest marker, dispatch refusals) |
| `gateway_resolve` (341) | gateway grant, speaker (unlisted, or a listed account in one of three standings), guest hint, limit, mode, private context | the same | core-py in process |
| `home_request` (40) | device turn, a request about a device, a person, a person's sensor named in full, or a lock | answered or refused | core-py's `dispatch_tool` into the real `HomeTool` |
| `voice_access` (990) | identity config, device profile, six voice facts (enforce: every fact on every switch setting) | profile, caps, voice | `resolve_access` |
| `attested_caps` (180) | grant, account ceiling, per-account grant | caps | `caps_for` |
| `demotion` (622) | config + events; every threshold probed at t-1, t, t+1 | state after each event | `GatewayRegistry` |
| `reauth` (243) | method, score, thresholds after a demotion | accepted | `reauth_qualifies` |
| `zone_route` (307) | zones, rules, per-turn hit flags (session 0 = empty id; tie-breaks) | routed zone per turn | `onmysayso_memory.zones` |
| `zone_read` (30) | zones with readers, roster, events per zone, routed zone, person | allowed, events read | `onmysayso_memory.zones`, real log-engine zones |
| `sandbox_budget` (578) | limits, call/sleep/tick ops (trailing ticks included) | per-op success, abort code, calls, sleep | `onmysayso_programs.runner` |
| `policy_delegation` (22) | core decision, delegation/error case | fail-closed fallback outcome or propagated builtin error | `PolicyDispatcher` |
| `room_policy` (1014) | room kind, recording consent, has_people, unknown_ceiling, person state (enrolled/role/is_child), recognized, recording flags (960 base + 54 unrecognized slice) | ceiling, ceiling_rank, recording_active | `esphome_satellite.config.Config`, `local_satellite.config.Config.speaker`, `local_satellite.session.recording_check` |

## What is not covered

* **The brain.** The model starts from a decision. Not modeled and not in the vectors: how `brain.py` finds out that the
  context holds private content, which history, memory view, timer scope and memory visibility a turn gets, how a lowered turn
  may touch the memory-zone override and that an adult lowered to teen sees no history, what a remote memory backend
  is sent, and that `decide_turn` is called once per turn (`tests/test_architecture.py` checks the last).
* **A limit on a device that is not a gateway** is a guest turn (`docs/interfaces/client-protocol.md`), so it keeps web
  search, which the same limit on a gateway turn does not. The model follows the documented rule.
* **Tools a program calls** go through `dispatch_tool` with the turn's own decision; that they do is tested in
  `test_programs_core.py`, not here.
* **String matching**: which words make a home request about a person or a lock, wake phrases, zone phrases. The model has one
  fact per case; `home_request` tries one phrasing of each.
* **Which refusal is reported** when several apply is not a contract; the vectors compare it only while the identity is valid.
* **Voice evidence**: how audio becomes the six facts of `Voice.Facts`, score calibration, freshness, spoofing. Scores are
  per-mille integers. `person`, `reason` and the learn-mode `would_be` of a voice result are not compared; the owner is never
  None; a child device samples every 5th fact.
* **The shared 32-turn window** of a connection (`GatewayRegistry._recent_turns`): "slots are independent" does not cover turn
  ids of one account pushing out another's. The model trims a slot's history to 32, so `demote_after_consecutive > 32`,
  which `GatewayConfig` rejects, behaves differently in a bare `SpeakerSlot`.
* **The persisted demotion ledger** is tested against the real core, not by vectors.
* **Zones**: writes (`can_store`), retention, encryption and remote backends. The vectors use two zone tables, and a tier's
  trigger value is shared by the rules that have it.
* **Sandbox**: tick durations are not asserted; the model assumes the injected wait advances the injected clock.
* **Weak statements**: "voice only lowers" is false on a shared device by design (`raise_on_adult_match`), it is bounded by
  the ceiling; `Witness_*` lemmas in ZoneIsolation and SandboxBudget have empty `ensures` (their asserts are checked, the
  signature says nothing); `DecisionSafety` restates definitions.
* **Composable policy** will replace the profiles. The properties above should then be restated, not dropped.

## Adding a core

The protocol is the language-agnostic runner because it is already the contract every core has; a decision endpoint would
test a function the product never exposes. Run `tests/conformance/household/test_spec_vectors.py` with its `--server-cmd`; its
docstring lists what the protocol cannot show (the caps themselves, logging, persistence). A core in another language writes a
small in-process adapter for those, against the same files. List the vectors it is known to differ on as
`id field[,field...]` and pass `--spec-known-gaps`.

## Other compile targets

Tried on 2027-01-02 with Dafny 4.11.0 on macOS arm64. "All vectors" means that the translated vector generator printed
exactly the committed `spec/vectors` (4847 lines, order aside).

| target | result |
|---|---|
| Python | in use: `generate.sh` writes the vectors with it |
| C# (.NET 8.0) | builds unchanged; all vectors. The 1014 `room_policy` inputs read from the files also give the expected output |
| Java (JDK 27) | same results, but **only after editing the generated code**: Dafny writes a bare `@Override`, and the model's `datatype Override` hides `java.lang.Override` |
| JavaScript (Node) | all vectors, with the `bignumber.js` package installed; not part of the script below |
| Rust | on the branch `spike/dafny-rust-narrow`, with a checked front; not rerun here |
| Go | translated only: neither Go nor `goimports` was installed, so never built |
| C++ (experimental in Dafny) | translation fails: the backend does not support the model's unbounded integers |

`spike/dafny-targets/build.sh <directory outside the repo>` repeats the C# and Java rows. It is not run by CI.

* **Only the rules in the table above are covered, not a core.** There is no protocol, audio, brain or storage in the
  translated code. Of the vector kinds, only `room_policy` was fed from the files into C# and Java from outside; the
  rest ran inside the translated generator.
* **Generated code does not check preconditions.** This is how Dafny is designed, not a compiler bug or a gap in the
  proofs: `requires` is proved for every caller that Dafny verifies and, like other specifications, is left out of the
  compiled code ([reference manual](https://dafny.org/latest/DafnyRef/DafnyRef)). A caller written in another language
  is checked by nothing, and that includes `nat`: the script calls `Half(n: nat) requires n % 2 == 0` from C# and from
  Java with 7 and -7 and gets 3 and -4 back. So each language needs its own checked front, as the Rust branch has.
  Verified entry points with no preconditions, written once in Dafny, are planned.
* **The vectors are what guard against drift** between targets and hand-written cores. A translation is only as good as
  its last run against them, and nothing runs the C# or Java ones automatically.
* **An integration usually needs none of this.** A Teams bot or a JVM app talks to a running core over the
  [client protocol](../docs/interfaces/client-protocol.md), and the core applies the rules. Compiling them is for
  something that has to make the same decisions itself, such as another core.
