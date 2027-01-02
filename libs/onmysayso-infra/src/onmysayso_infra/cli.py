"""`onmysayso`: doctor (read-only health checks for a site), setup (plan/apply/rollback), repair, site init/trust,
report (an anonymized problem report; sends nothing). For doctor: Exit 0 ok, 1 a check failed, 2 the site or a manifest is
invalid, 3 the command itself broke (a bug; the error type is printed, never its message)."""

from __future__ import annotations

import argparse
import os
import platform
import sys
from pathlib import Path

from onmysayso_infra.doctor import DoctorConfigError, run_doctor
from onmysayso_infra.manifest import ManifestError, find_manifests, load_manifests
from onmysayso_infra.probes import LocalProbes
from onmysayso_infra.doctor_report import render_human, render_json
from onmysayso_infra.site import SiteError, find_site_file, load_site
from onmysayso_infra import problem_report, setup_cli, site_init, verify_cli
from onmysayso_infra import ssh_transport as ssh


def _root(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    here = Path.cwd().resolve()
    for p in (here, *here.parents):
        if (p / "deploy").is_dir() and (p / "apps").is_dir():
            return p
    return here


def _positive(text: str) -> float:
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not v > 0 or v == float("inf"):
        raise argparse.ArgumentTypeError("must be greater than 0")
    return v


RUNNER = ssh.subprocess_runner   # a seam: tests replace it, so no test opens a connection
LOCAL_RUNNER = ssh.local_verify_runner   # a seam for local `onmysayso verify` runs


def _doctor(a: argparse.Namespace) -> int:
    xdg = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    site_path = find_site_file(a.site, os.environ, Path.cwd(), xdg)
    if site_path is None:
        print("onmysayso doctor: error: no site file found (looked for --site, $ONMYSAYSO_SITE, "
              f"./onmysayso.site.toml, {xdg / 'onmysayso' / 'site.toml'}). "
              "Write one with `onmysayso site init`.",
              file=sys.stderr)
        return 2
    try:
        site = load_site(site_path)
        manifests = load_manifests(find_manifests(_root(a.root)))
        ssh_hosts = [h for h in site.hosts.values() if h.transport == "ssh"]
        host_probes = {}
        if ssh_hosts:
            cfg = ssh.write_ssh_config(ssh_hosts, ssh.state_dir(dict(os.environ), Path.home()))
            host_probes = {h.name: ssh.SshProbes(h, cfg, RUNNER) for h in ssh_hosts}
        report = run_doctor(site, manifests, LocalProbes(), only=a.component or None, timeout_cap=a.timeout,
                            host_probes=host_probes)
    except (SiteError, ManifestError, DoctorConfigError, ValueError) as e:
        print(f"onmysayso doctor: error: {e}", file=sys.stderr)
        return 2
    sys.stdout.write(render_json(report, a.strict) if a.json else render_human(report, a.strict))
    return report.exit_code(a.strict)


def _init(a: argparse.Namespace) -> int:
    given = {k.replace("-", "_"): getattr(a, k.replace("-", "_")) for k in
             ("transport", "address", "user", "identity-file", "commit", "llm-url", "llm-model", "host", "channels")
             if getattr(a, k.replace("-", "_")) is not None}

    def ask(question: str, default: str) -> str:
        try:
            got = input(f"{question} [{default}] ").strip()
        except EOFError:
            raise site_init.InitError("nobody is here to answer; give every answer as an option (onmysayso site init --help)") from None
        return got or default
    try:
        text = site_init.run_init(given, Path(a.out), ask, force=a.force, checked_out=ssh.git_head(_root(None)))
    except site_init.InitError as e:
        print(f"onmysayso site init: error: {e}", file=sys.stderr)
        return 2
    print(f"Wrote {a.out} (mode 0600). Next: uv run onmysayso setup plan --site {a.out}, which changes nothing. "
          f"When it is installed: uv run onmysayso doctor --site {a.out}.")
    if "CHANGE-ME" in text:
        print("Edit the file: the Matrix server name must be set before planning.")
    if 'transport = "local"' in text and platform.system() != "Linux":
        print("Note: the installer sets up Debian or Ubuntu, and this computer runs neither. Do not apply this plan here: "
              "install on a Linux computer (--transport ssh), or start the programs by hand (README, \"Shortest path to one spoken answer\").")
    return 0


def _trust(a: argparse.Namespace) -> int:
    xdg = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    site_path = find_site_file(a.site, os.environ, Path.cwd(), xdg)
    if site_path is None:
        print("onmysayso site trust: error: no site file found", file=sys.stderr)
        return 2
    try:
        host = load_site(site_path).hosts.get(a.host)
        if host is None or host.transport != "ssh":
            print(f"onmysayso site trust: error: {a.host!r} is not an ssh host in the site file", file=sys.stderr)
            return 2
        state = ssh.state_dir(dict(os.environ), Path.home())
        keys = ssh.fetch_host_keys(host, state, RUNNER)
    except (SiteError, ValueError) as e:
        print(f"onmysayso site trust: error: {e}", file=sys.stderr)
        return 2
    if not keys:
        print(f"onmysayso site trust: could not read a host key from {a.host}", file=sys.stderr)
        return 1
    print(f"Host {a.host} offers these keys. Compare each fingerprint with one you got another way (on the host: ssh-keygen -lf /etc/ssh/ssh_host_*_key.pub):")
    for k in keys:
        print(f"  {k.fingerprint}")
    try:
        answer = input("Type 'yes' to trust these keys for the doctor: ").strip()
    except EOFError:
        answer = ""
    if answer != "yes":
        print("Nothing was trusted.")
        return 1
    try:
        n = ssh.trust_host_keys(keys, state, replace=a.replace)
    except ssh.HostKeyChanged:
        print(f"onmysayso site trust: REFUSED: {a.host} offers a different key than the one already trusted. That can mean the host was reinstalled, or that someone is in the way. Verify the fingerprint another way, then run again with --replace.", file=sys.stderr)
        return 2
    print(f"Trusted {n} new key(s) in the doctor's own known_hosts; your ~/.ssh/known_hosts was not touched.")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="onmysayso")
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("doctor", help="read-only health checks for every component in the site file")
    d.add_argument("--site", help="site file (default: $ONMYSAYSO_SITE, ./onmysayso.site.toml, then the XDG config dir)")
    d.add_argument("--root", help="repository root holding apps/*/component.toml and deploy/*/component.toml")
    d.add_argument("--component", action="append", help="check only this component id (repeatable)")
    d.add_argument("--json", action="store_true", help="machine-readable output")
    d.add_argument("--strict", action="store_true", help="warnings also exit non-zero")
    d.add_argument("--timeout", type=_positive, help="cap in seconds for each check (greater than 0)")
    setup_cli.add_parsers(sub)
    verify_cli.add_parser(sub)
    problem_report.add_parser(sub)
    s = sub.add_parser("site", help="site file helpers")
    ss = s.add_subparsers(dest="site_command", required=True)
    ini = ss.add_parser("init", help="write a starter site file from a few plain questions")
    ini.add_argument("--out", default="onmysayso.site.toml")
    ini.add_argument("--force", action="store_true")
    for k in ("transport", "address", "user", "identity-file", "commit", "llm-url", "llm-model", "host", "channels"):
        ini.add_argument(f"--{k}")
    tr = ss.add_parser("trust", help="show an ssh host's key fingerprints and, on your yes, trust them for the doctor")
    tr.add_argument("host", help="host name from the site file")
    tr.add_argument("--replace", action="store_true", help="the host's key legitimately changed (reinstalled): replace the trusted key. Compare the fingerprint out of band first.")
    tr.add_argument("--site", help="site file")
    typed = list(sys.argv[1:] if argv is None else argv)
    args = p.parse_args(typed)
    args.typed = typed   # so that a command can be repeated to the person, ready to paste
    try:
        if args.command in ("setup", "repair"):
            return setup_cli.run(args, RUNNER)
        if args.command == "verify":
            return verify_cli.run(args, RUNNER, LOCAL_RUNNER)
        if args.command == "report":
            return problem_report.run(args, root=_root(args.root), runner=RUNNER)
        if args.command == "site" and args.site_command == "init":
            return _init(args)
        return _trust(args) if args.command == "site" else _doctor(args)
    except Exception as e:  # noqa: BLE001 - last resort: say what broke without echoing a message that could hold a value
        print(f"onmysayso doctor: internal error ({type(e).__name__})", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
