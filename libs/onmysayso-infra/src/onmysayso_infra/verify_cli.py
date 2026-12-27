"""`onmysayso verify --satellite PATH [--env-file FILE] [--site FILE --host NAME]`: run the post-deploy smoke receipt
(`python -m onmysayso_client.verify --config PATH`) locally or on an ssh host using the core's installed virtualenv."""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from onmysayso_infra import ssh_transport as ssh
from onmysayso_infra.manifest import ManifestError, load_manifest
from onmysayso_infra.site import Site, SiteError, find_site_file, load_site

LOCAL_TIMEOUT_S = 60.0
REMOTE_TIMEOUT_S = 60.0
_VERIFY_ERR_PREFIX = "onmysayso verify: error:"
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# Executed by the remote core's Python binary to load NAME=value lines without shell evaluation or secret echoing.
_REMOTE_ENV_EXEC = (
    "import os,re,sys\n"
    "pat=re.compile(r'[A-Za-z_][A-Za-z0-9_]*')\n"
    "path,cmd=sys.argv[1],sys.argv[2:]\n"
    "env=dict(os.environ)\n"
    "try:\n"
    " with open(path,encoding='utf-8') as f:\n"
    "  for n,raw in enumerate(f,1):\n"
    "   ln=raw.strip()\n"
    "   if not ln or ln.startswith('#'): continue\n"
    "   if ln.startswith('export '): ln=ln[7:].lstrip()\n"
    "   if '=' not in ln:\n"
    "    print(f'onmysayso verify: error: invalid line {n} in env file',file=sys.stderr); sys.exit(2)\n"
    "   k,v=ln.split('=',1); k=k.strip(); v=v.strip()\n"
    "   if not pat.fullmatch(k):\n"
    "    print(f'onmysayso verify: error: invalid variable name on line {n} in env file',file=sys.stderr); sys.exit(2)\n"
    "   if len(v)>=2 and v[0]==v[-1] and v[0] in ('\"',\"'\"): v=v[1:-1]\n"
    "   env[k]=v\n"
    "except OSError as exc:\n"
    " print(f'onmysayso verify: error: cannot read env file ({type(exc).__name__})',file=sys.stderr); sys.exit(2)\n"
    "os.execvpe(cmd[0],cmd,env)\n"
)


class VerifyCliError(ValueError):
    """Invalid arguments, site file, manifest, or path for `onmysayso verify`."""


def add_parser(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    v = sub.add_parser("verify", help="run the post-deploy smoke receipt against a satellite config")
    v.add_argument("--satellite", required=True, help="path to the satellite TOML config (local, or on --host)")
    v.add_argument("--env-file", help="env file of NAME=value lines to load before running (no shell evaluation)")
    v.add_argument("--site", help="site file (required with --host unless ONMYSAYSO_SITE / default exists)")
    v.add_argument("--host", help="host name from the site file (runs on that ssh host when transport is ssh)")
    v.add_argument("--root", help="repository root holding deploy/core/component.toml")


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse systemd/dotenv-style ``NAME=value`` lines with no shell evaluation.

    Errors never include line text or values so secrets cannot leak to stderr.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise VerifyCliError(f"cannot read env file ({exc.strerror or type(exc).__name__})") from exc
    out: dict[str, str] = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise VerifyCliError(f"invalid line {lineno} in env file")
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not _ENV_NAME.fullmatch(key):
            raise VerifyCliError(f"invalid variable name on line {lineno} in env file")
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        out[key] = val
    return out


def _verify_error_lines(stderr: str) -> str:
    """Return only verify's own error lines; arbitrary stderr may carry secrets and is never echoed."""
    lines = [ln for ln in stderr.splitlines() if ln.startswith(_VERIFY_ERR_PREFIX)]
    return ("\n".join(lines) + "\n") if lines else ""


def _remote_env_exec_argv(python_bin: str, env_file: str, cmd: Sequence[str]) -> list[str]:
    """Build an argv that loads ``env_file`` in Python (no shell evaluation) and execs ``cmd``."""
    return [python_bin, "-c", _REMOTE_ENV_EXEC, env_file, *cmd]


def _discover_root(explicit: str | None) -> Path | None:
    if explicit:
        return Path(explicit)
    here = Path.cwd().resolve()
    for p in (here, *here.parents):
        if (p / "deploy").is_dir() and (p / "apps").is_dir():
            return p
    return None


def _resolve_app_dir(site: Site, root_arg: str | None) -> str:
    defaults: dict[str, dict[str, object]] = {}
    root = _discover_root(root_arg)
    if root is not None:
        core_manifest_path = root / "deploy" / "core" / "component.toml"
        if root_arg is not None or core_manifest_path.is_file():
            manifest = load_manifest(core_manifest_path)
            defaults[manifest.id] = {k.key: k.default for k in manifest.config if k.default is not None}
    app_dir: object = None
    if "core" in site.components:
        resolved = site.resolved_config("core", defaults)
        app_dir = resolved.get("app_dir")
    if app_dir is None:
        app_dir = defaults.get("core", {}).get("app_dir")
    if not isinstance(app_dir, str) or not app_dir.strip():
        raise VerifyCliError("cannot determine core app_dir: set [components.core.config] app_dir in the site file or pass --root")
    return app_dir.strip().rstrip("/") or "/"


def run(
    a: argparse.Namespace,
    runner: ssh.Runner = ssh.subprocess_runner,
    local_runner: ssh.Runner = ssh.local_verify_runner,
) -> int:
    try:
        site: Site | None = None
        host_name: str | None = None
        app_dir: str | None = None

        if a.site or a.host:
            xdg = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
            site_path = find_site_file(a.site, os.environ, Path.cwd(), xdg)
            if site_path is None:
                raise VerifyCliError("no site file found")
            site = load_site(site_path)
            host_name = a.host or (next(iter(site.hosts)) if len(site.hosts) == 1 else "")
            if host_name not in site.hosts:
                raise VerifyCliError("choose a host with --host (one of: " + ", ".join(site.hosts) + ")")
            app_dir = _resolve_app_dir(site, a.root)

        if site is not None and host_name is not None and site.hosts[host_name].transport == "ssh":
            host = site.hosts[host_name]
            assert app_dir is not None
            ssh.check_remote_path(app_dir)
            ssh.check_remote_path(a.satellite)
            if a.env_file:
                ssh.check_remote_path(a.env_file)
            ssh_hosts = [h for h in site.hosts.values() if h.transport == "ssh"]
            cfg = ssh.write_ssh_config(ssh_hosts, ssh.state_dir(dict(os.environ), Path.home()))
            python_bin = f"{app_dir}/.venv/bin/python"
            cmd = [python_bin, "-m", "onmysayso_client.verify", "--config", a.satellite]
            remote = _remote_env_exec_argv(python_bin, a.env_file, cmd) if a.env_file else cmd
            res = runner(ssh.ssh_argv(cfg, host.name, remote), REMOTE_TIMEOUT_S)
            if res.timed_out:
                print(
                    f"onmysayso verify: error: host {host.name!r} timed out after {REMOTE_TIMEOUT_S:.0f}s",
                    file=sys.stderr,
                )
                return 1
            verify_err = _verify_error_lines(res.stderr)
            if res.code == 255 and not res.stdout.strip() and not verify_err:
                print(
                    f"onmysayso verify: error: host {host.name!r} is unreachable; check the key and run: "
                    f"onmysayso site trust {host.name}",
                    file=sys.stderr,
                )
                return 1
            if res.stdout:
                sys.stdout.write(res.stdout)
            if verify_err:
                sys.stderr.write(verify_err)
            elif res.code != 0 and not res.stdout.strip():
                print(
                    f"onmysayso verify: error: remote verify on {host.name!r} exited with code {res.code}",
                    file=sys.stderr,
                )
            return res.code

        sat_path = str(Path(a.satellite).expanduser().resolve())
        if not Path(sat_path).is_file():
            raise VerifyCliError(f"satellite config not found: {sat_path}")
        merged_env: dict[str, str] | None = None
        if a.env_file:
            env_path = Path(a.env_file).expanduser().resolve()
            if not env_path.is_file():
                raise VerifyCliError(f"env file not found: {env_path}")
            merged_env = {**os.environ, **parse_env_file(env_path)}
        python_bin = sys.executable
        if app_dir is not None:
            candidate = Path(f"{app_dir}/.venv/bin/python")
            if candidate.is_file():
                python_bin = str(candidate)
        cmd = [python_bin, "-m", "onmysayso_client.verify", "--config", sat_path]
        res = local_runner(cmd, LOCAL_TIMEOUT_S, env=merged_env) if merged_env is not None else local_runner(cmd, LOCAL_TIMEOUT_S)
        if res.timed_out:
            print(
                f"onmysayso verify: error: timed out after {LOCAL_TIMEOUT_S:.0f}s",
                file=sys.stderr,
            )
            return 1
        verify_err = _verify_error_lines(res.stderr)
        if res.stdout:
            sys.stdout.write(res.stdout)
        if verify_err:
            sys.stderr.write(verify_err)
        elif res.code != 0 and not res.stdout.strip():
            print(
                f"onmysayso verify: error: verify exited with code {res.code}",
                file=sys.stderr,
            )
        return res.code
    except (SiteError, ManifestError, VerifyCliError, ValueError, OSError) as exc:
        print(f"onmysayso verify: error: {exc}", file=sys.stderr)
        return 2
