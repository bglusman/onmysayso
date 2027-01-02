# Contributing

Thank you for looking. This is a small project in beta, used by its author's household and few others, so expect rough edges.

## What helps most now

- **Trying it on something we do not have.** The [tables of untested devices](apps/esphome-satellite/README.md#which-devices), another
  Linux, another chat model. "It works" and "it does not, here is the log" are both useful.
- **A first installation** from the README on a clean machine, and where it stopped you.
- **Bugs with a test** that shows them.
- **Small fixes** to texts that are wrong or unclear.

Before you build something large, please open an issue and ask: [`docs/ROADMAP.md`](docs/ROADMAP.md) says what comes next, and
[`docs/DECISIONS.md`](docs/DECISIONS.md) why things are as they are. Not wanted now: a second way to do what the code already does, support for
old configuration formats, features that work only with a local model.

**Review can take time**, sometimes weeks. That says nothing about your work.

## The gate

Python 3.12 and the `uv` version in `scripts/uv-pin.env`, on Linux or an Apple silicon Mac (not an Intel Mac: see "What you need" in the README). Locally the whole gate runs sequentially and takes about half an hour; in CI the same `./scripts/check` runs in parallel parts (`--part checks`, `--part pytest:1/8`..`8/8`, `--part pytest-count`, `--part core`, `--part rest`) so it finishes in about 10 minutes. A pull request into `main` that changes only `site/` runs just `--part checks` and `--part site`.

```sh
unset UV_ENV_FILE
uv sync --locked
./scripts/check                      # what CI runs: ruff, pyright, all tests, the policy proofs if dafny is installed, a privacy scan, gitleaks if installed
./scripts/check --impacted           # before a push: the cheap checks and the tests your change touches, about 3 minutes; the full run happens at GitHub
./scripts/check --flaky-new          # before a pull request: prove every new or changed test (vs origin/main) is steady across every flaky kind
./scripts/check --part checks        # cheap checks only (lint, typing, privacy scan, gitleaks)
./scripts/check --part pytest:3/8    # one balanced shard of the root pytest suite
./scripts/check --lib onmysayso-voice    # one library alone
```

- **Every new or changed test must be proven steady before merging.** Before opening a pull request, run
  `./scripts/check --flaky-new` (it compares against `origin/main`, selects only new or changed tests by node id, and
  fails if any test does not finish the required passing rounds across every kind in the run cycle). Tests that truly
  cannot be repeated (for example, real browser suites) need an explicit entry with a reason in
  `checks/flaky_exceptions.toml`.
- **A test must fail without your change.** Try it: take the change out and run the test. A test that passes either way proves nothing.
- Do not weaken or skip a test to get through. If one is wrong, say so and why.
- Commit subjects follow [Conventional Commits](https://www.conventionalcommits.org), at most 72 characters: `fix(voice): keep a quiet first word`.
- Code that decides who may do what follows the "Authority patterns" in [`AGENTS.md`](AGENTS.md); [`REVIEW.md`](REVIEW.md) says what a
  review looks for.
- By contributing you agree that your work is under the licence of this repository ([Apache-2.0](LICENSE)). Say where borrowed code, data,
  sounds or models come from, and under which licence, in [`THIRD_PARTY.md`](THIRD_PARTY.md).

## Flaky tests

When a test passes sometimes and fails sometimes, do not guess:

1. **Repeat it:** run `./scripts/check --flaky path/to/test_file.py` (it cycles plain, a sluggish asyncio loop, shuffled
   order, a busy machine, brief event-loop and thread stalls, after and before other files in the same suite, and another
   `PYTHONHASHSEED`/`TZ`). When it fails, keep the one repro command it prints. Running out of time or skipping a test
   fails the check. Use `pytest --leftovers-per-test` if the root `conftest.py` check flags state left by a file.
2. **Write down what the test shares:** clock, order, files, ports, threads, logging, environment, or queue of a
   transport. Anything left behind after the file runs belongs in teardown (or a fixture that restores it).
3. **Force the bad moment instead of waiting for it:** hold the lock, step the clock, or let the slow side be slow so
   the interleaving happens on every run, not only on a slow machine.
4. **Show that the test fails without the repair:** run it against the unfixed code (or a temporary broken copy) and
   confirm it fails for the right reason every time.
5. **Repair the cause:** fix the shared state, race, or clock coupling. Never patch a flaky test with a longer timeout,
   a retry, or a skip.

## No real households

Never commit names, addresses, recordings, transcripts, tokens or device lists of real people, not even in a test. Make them up. The
privacy scan looks for names listed in a file `.privacy-names` that you keep to yourself, and for your own domain and
network in `ONMYSAYSO_PRIVACY_DOMAIN` and `ONMYSAYSO_PRIVACY_SUBNET`. In CI the check of names is skipped, because a fork has no access to such a list.

## Written with AI, and how it is checked

Most of the code, tests and texts here were written by AI models, directed by one person who decides what is built, tries it at home and
answers for it. So the project leans on checks that do not depend on trust: strict types where permissions are decided, tests about the
source itself, proofs of the permission rules, tests that must fail without the change, reviews by models that did not see each other's
opinion, and one that has to run the code. It still has mistakes. AI-written contributions are welcome under the same terms: you have read
it, you understand it, you ran it, and you say that it was used.

## About the history

The history was rewritten once before publishing: documents and private material were taken out, so old commits may lack files their tests
need and are not expected to pass them.

Please also read the short [code of conduct](CODE_OF_CONDUCT.md), and [`SECURITY.md`](SECURITY.md) before reporting a security problem.
