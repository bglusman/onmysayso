# Review instructions

For pull request review only, by people and by models. Project rules live in `AGENTS.md`, `checks/` and `tests/`; a change that breaks one is a finding.

## What Important means here

Important (must be fixed before merging) is reserved for a change that would leak, weaken a boundary or
hide a failure:

- a private, off-the-record, guest or child turn reaching a hosted service (router, LLM, TTS), a persistent store
  or a web tool against what the household's policy, or else the built-in default, allows (`test_privacy_matrix.py` and
  the core tests pin the defaults). A change that widens a built-in default or a test that pins one, or adds a
  choice whose default lets private data leave the house, is itself a finding unless the PR description says so and why;
- outbound network from a module outside the egress list in `tests/test_architecture.py`;
- a way around `fetch_url`'s guard (`guarded_get` -> `check_target`): redirects, IPv6, decimal IPs, DNS names;
- a Home Assistant write outside the allowlist, or a read on denied domains for guests and children;
- memory rows visible to someone they are not for;
- the agent loop dispatching tools on its final step;
- a key, token or password in code, logs, argv, errors or test output;
- recordings of real people, clip names, personal data or a home address committed;
- installation-specific infrastructure (private IPs, `.local`/`.ts.net` names, HA entity ids) in new code;
- a lib importing outside its declared dependencies (`docs/STRUCTURE.md`);
- authority that is optional, defaulted or a bare string (`TurnAccess | None`, an `access=None` default, owner and matched
  person as two `str`), a gate or check with no production caller and no denial test through the real entry point, or
  security state keyed without the tier (`AGENTS.md` "Authority patterns"); an allowlist entry in
  `tests/test_architecture.py` that grows instead of shrinking;
- a second way of doing something the code already does (a new module, tool, store or helper that overlaps an
  existing one, a copied function body, an allowlist or vocabulary kept by hand beside its owner). Name the
  existing one with path:line; "this may duplicate X" without the line is a Nit;
- a new external endpoint, decision input, or fast-path that bypasses `decide_turn`, `select_turn_models` or
  `dispatch_tool` (outside what `spec/dafny/` proves), or a promise in `tests/promises.toml` out of step with it;
- CI or check weakening: a `scripts/check` step removed, skipped or made report-only, a check in `checks/` or a
  rule in `tests/test_architecture.py` narrowed, a path dropped from `[tool.pyright]` or a `# pyright: ignore` without a
  reason, a seeded-violation test dropped, a workflow outside the gate.

Style, naming and wording are Nit at most.

## Cap the nits

Report at most five Nits per review, the ones most likely to matter, and say how many more you left out.

## Do not report

- What CI already enforces: ruff, pyright, the architecture rules, the privacy matrix, `checks/` (commit messages,
  forbidden files, infra literals), gitleaks. A change that weakens one of them is the exception (Important).
- `uv.lock` (except a dependency whose source changed).
- `docs/eval/**` wording: dated measurements, not current documentation.

## Do not ask for defensive code

Report a missing guard only when the input is common or the failure is silent and wrong (a turn spoken as done
when it failed, a private turn sent hosted). A crash on input a caller's contract rules out is not a finding.

## Always check

- Reproduce on a merge of the head with the PR's base; for a stacked PR, also against current `main`.
- Every privacy mode (normal, private, off the record, guest, child) on each changed path that carries a turn.
- Each new test can fail: name the implementation change it would catch. A new check needs a seeded violation.
- A move or rename changes nothing else, or the description says what else it changes.
- The PR description, docs, `AGENTS.md` and `docs/STRUCTURE.md` match the diff.
- A commit that answers an earlier review is new code: review it as the diff it is.

## Guides

| Looking at | Guide |
| --- | --- |
| architecture | `docs/STRUCTURE.md` |
| security | `AGENTS.md` "Judgment calls" |
| design | `docs/DECISIONS.md` |

## Evidence

Every finding names a `file:line` in the checkout and a concrete failure (inputs or state, then the wrong result).
A defect the change did not introduce or newly expose is Pre-existing and is reported apart.
