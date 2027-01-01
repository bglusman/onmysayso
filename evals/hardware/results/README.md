# Hardware Benchmark Results

Submit sanitized JSON and markdown outputs from `python -m onmysayso_bench.hardware --out evals/hardware/results/<label>.json` by pull request, or use the **Hardware benchmark result** issue form.

Rules before opening a PR:

- Files must pass `.venv/bin/python -m checks.privacy_scan` (no host names, user names, paths, addresses, or household names).
- Keep the matching `<label>.json` and `<label>.md` pair together.
- Do not edit or fabricate numbers by hand; re-run the command if settings change.
