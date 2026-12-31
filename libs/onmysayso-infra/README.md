# onmysayso-infra

Per-install infrastructure: the site file (hosts, where components run, settings), component manifests
(`apps/*/component.toml`, `deploy/*/component.toml`, schema 2) `onmysayso doctor` (a read-only health check), `onmysayso setup` (plan, apply, roll back), `onmysayso repair`, `onmysayso verify` and `onmysayso site init/trust`.
Stdlib only, no internal dependencies.

```
uv run onmysayso site init            # writes onmysayso.site.toml (uncommitted) from a few questions; a larger one is in examples/
uv run onmysayso setup plan           # changes nothing; its last line is the command that installs
uv run onmysayso doctor [--json] [--strict] [--component ID] [--site FILE] [--root DIR] [--timeout S]
```

`setup apply` and `rollback` on this computer need root and say so; once something is installed, `plan` does too. A step that fails
says what the command printed, and a service has to stay up for a few seconds before its step counts as done.

Exit 0 nothing failed (warnings pass unless `--strict`), 1 a check failed, 2 the site file or a manifest is invalid,
3 the command broke. Output has names and sentences only: no secret, file content, header or query string.

## Checks (this release)
`tcp` connect, `http` GET (status only, redirects not followed), `file` (existence, mode, size, never content) and
`process` on the local host; a settings check (required keys, types, a pinned image digest); a check for each secret
file a manifest declares (must exist, mode at most 0600 or it fails). A run that checked nothing exits 1. `log`, `port-free`, `version` and `command` are
accepted in manifests and reported as skipped; files, processes and `on_host` checks on ssh hosts are checked over ssh. Typed `[[install]]` steps (dir, file, secret-file, unit, tree, run) are what `onmysayso setup` runs (`rollback` refuses in-place code updates and prints how to re-apply the prior commit); `update` and `rollback` manifest tables are not interpreted yet.

## Public API
`manifest.load_manifest`, `manifest.load_manifests`, `site.load_site`, `doctor.run_doctor(site, manifests, probes)`, `doctor_report.render_*`.
`probes.py` is the only module that opens sockets directly (`ssh_transport.py` invokes `ssh` and `git`; both are listed in `tests/test_architecture.py`).

## Standalone
```
git clone --filter=blob:none --sparse https://github.com/bglusman/onmysayso.git && cd onmysayso
git sparse-checkout set libs/onmysayso-infra
uv run --package onmysayso-infra pytest libs/onmysayso-infra/tests
```
