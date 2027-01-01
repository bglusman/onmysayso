# AGENTS.md

Rules that CI enforces are not repeated here; `checks/` and `tests/` are the spec. Read the failing check, not prose.

## Gate
- Before a push, run `./scripts/check --impacted` (cheap checks plus impacted tests up to the time budget; partial).
  Before opening a pull request, run `./scripts/check --flaky-new`: every new or changed test (against `origin/main`,
  by node id) must pass the required number of rounds across every flaky kind (including `stall`), never fewer.
  Exceptions need an explicit entry with a reason in `checks/flaky_exceptions.toml`.
  The full `./scripts/check` run happens at GitHub and stays the gate; never push with a known failing test.

## Judgment calls (no check can make these for you)
- Before retiring or replacing a path, list what it did in `tests/promises.toml` and show it passing on the new one.
- If the permission system denies any command, stop that action and report it. Do not retry another way.
- Never print, decode, copy or log a key or token, including in test output or reports.
- Recordings of real people, clip names and home addresses never enter the repo, a commit message, a PR or an issue.
- Stage explicit paths. Never `git add -A`/`-a`; one logical change per commit.
- Before picking a model, runtime or tool, do a dated currency check (release dates, not memory) and say why.
- Delete unchosen downloads, venvs and scratch at the end of an experiment; log what you removed first.
- Stop processes by their own PID. No `pkill`/`killall`.
- Before waiting on a background job, check its process exists.
- Where data may go (which host or model, local or hosted) is the household's choice, made in policy. Code enforces what
  was decided, and fails to the cautious side when a policy script fails. A new choice of this kind is a new or extended
  policy decision with a sensible built-in default: build it, do not stop to ask, and do not hard-code "local only".
- Nobody should need local model hardware to use the system. A feature that works only with a local model is unfinished
  until a household can choose a hosted one for it.
- Privacy is code: new tools, stores or hosted calls must extend `apps/ptt-demo/tests/test_privacy_matrix.py` and
  `tests/test_architecture.py`, not this file.

## Authority patterns (code that decides who may do what)
Code and reviews once missed each of these. `tests/test_architecture.py` enforces the first, part of the fourth and the call-site half of the others; the rest is judgment.
1. Authority (`TurnAccess`, a tier) is never Optional and never defaulted: a required keyword-only parameter. "Identity off" is an explicit value built in one place, not `None`. An unknown request shape gets the most restrictive tier. (`TurnAccess | None = None` once ran a tool-result follow-up unrestricted.)
2. A principal or a closed vocabulary gets its own type: `NewType` or a frozen dataclass so the device owner and the matched person are never two bare strings; an enum for profile and basis, consumed with `match` and `assert_never`. No fuzzy matching (difflib, rapidfuzz) on a name that carries authority (lock/unlock).
3. Security state is keyed by a frozen key type that names every discriminator (device, conversation, tier), and a merge only moves toward restriction.
4. A gate is not done until a production caller and a denial test through the real entry point (`chat`, `openai_chat`) exist; a doc claim of enforcement names that test. A gate nothing calls is a defect.
5. A hand-kept table (capabilities, tools, skills) is derived from its owner or tested equal to it, and an unknown key maps to the most restrictive value. Wiring is tested over the config product: router on/off x identity off/learn/enforce x device profile, per request shape (`apps/ha-voice-shim/tests/test_authority_matrix.py`).

## Where things live (open only when the task needs them)
- Why things are as they are, and the permission model: `docs/DECISIONS.md`. What comes next: `docs/ROADMAP.md`.
- Layout, lib dependency graph, sparse checkout per lib: `docs/STRUCTURE.md`. Libs: `libs/`; apps: `apps/`.
- Demo reference implementation: `apps/ptt-demo/` (run notes in its README).
