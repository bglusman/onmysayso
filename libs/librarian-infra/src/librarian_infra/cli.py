"""`librarian doctor`: read-only health checks for a site. Exit 0 ok, 1 a check failed, 2 the site or a manifest is
invalid, 3 the command itself broke (a bug; the error type is printed, never its message)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from librarian_infra.doctor import DoctorConfigError, run_doctor
from librarian_infra.manifest import ManifestError, find_manifests, load_manifests
from librarian_infra.probes import LocalProbes
from librarian_infra.doctor_report import render_human, render_json
from librarian_infra.site import SiteError, find_site_file, load_site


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


def _doctor(a: argparse.Namespace) -> int:
    xdg = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    site_path = find_site_file(a.site, os.environ, Path.cwd(), xdg)
    if site_path is None:
        print("librarian doctor: error: no site file found (looked for --site, $LIBRARIAN_SITE, "
              f"./librarian.site.toml, {xdg / 'librarian' / 'site.toml'}). Copy "
              "libs/librarian-infra/examples/librarian.site.example.toml to librarian.site.toml and edit it.",
              file=sys.stderr)
        return 2
    try:
        site = load_site(site_path)
        manifests = load_manifests(find_manifests(_root(a.root)))
        report = run_doctor(site, manifests, LocalProbes(), only=a.component or None, timeout_cap=a.timeout)
    except (SiteError, ManifestError, DoctorConfigError) as e:
        print(f"librarian doctor: error: {e}", file=sys.stderr)
        return 2
    sys.stdout.write(render_json(report, a.strict) if a.json else render_human(report, a.strict))
    return report.exit_code(a.strict)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="librarian")
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("doctor", help="read-only health checks for every component in the site file")
    d.add_argument("--site", help="site file (default: $LIBRARIAN_SITE, ./librarian.site.toml, then the XDG config dir)")
    d.add_argument("--root", help="repository root holding apps/*/component.toml and deploy/*/component.toml")
    d.add_argument("--component", action="append", help="check only this component id (repeatable)")
    d.add_argument("--json", action="store_true", help="machine-readable output")
    d.add_argument("--strict", action="store_true", help="warnings also exit non-zero")
    d.add_argument("--timeout", type=_positive, help="cap in seconds for each check (greater than 0)")
    args = p.parse_args(argv)
    try:
        return _doctor(args)
    except Exception as e:  # noqa: BLE001 - last resort: say what broke without echoing a message that could hold a value
        print(f"librarian doctor: internal error ({type(e).__name__})", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
