"""Run the manifests' health checks against a site, read-only, and build a Report."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from onmysayso_infra.components import effective_config, order
from onmysayso_infra.config_types import UnresolvedError, interpolate, type_problem
from onmysayso_infra.manifest import Check, Manifest
from onmysayso_infra.probes import Probes
from onmysayso_infra.doctor_report import ComponentResult, Report, Result, Severity, redact
from onmysayso_infra.site import Site, SiteError

IMPLEMENTED = {"tcp", "http", "file", "process"}
WHY = {"refused": "connection refused", "timeout": "timed out", "unreachable": "host unreachable",
       "error": "connection error"}


class DoctorConfigError(ValueError):
    """The site and the manifests do not fit together; nothing can be said about the hosts."""


class _Skip(Exception):
    pass


def _target(url: str) -> str:
    u = urlsplit(url)
    return f"{u.scheme}://{u.hostname}{':' + str(u.port) if u.port else ''}{u.path}"


def run_doctor(site: Site, manifests: dict[str, Manifest], probes: Probes, *, only: list[str] | None = None,
               timeout_cap: float | None = None, clock: Callable[[], float] = time.time,
               run_id: str | None = None, host_probes: Mapping[str, Any] | None = None) -> Report:
    """`host_probes` maps an ssh host's name to its probes (with a `ping()`); an ssh host without an entry keeps
    the old behaviour (its file and process checks are skipped)."""
    started = clock()
    host_probes = host_probes or {}
    down: dict[str, str] = {}   # ssh host name -> reason, asked once per host
    for cid in site.components:
        if cid not in manifests:
            raise DoctorConfigError(f"component {cid!r} is in the site file but no manifest has that id")
    for cid in only or []:
        if cid not in site.components:
            raise DoctorConfigError(f"component {cid!r} is not in the site file")
    wanted = [c for c in site.components if not only or c in only]
    results: dict[str, ComponentResult] = {}
    for cid in order(manifests, wanted):
        hn = site.components[cid].host
        if hn in host_probes and hn not in down:
            ok, why = host_probes[hn].ping()
            down[hn] = "" if ok else (why or "unreachable")
        results[cid] = _component(site, manifests, manifests[cid], host_probes.get(hn, probes), results, timeout_cap,
                                  clock, remote_ok=hn in host_probes, down=down.get(hn, ""))
    done = clock()
    return Report(site=site.name, run_id=run_id or uuid.uuid4().hex[:12],
                  started=datetime.fromtimestamp(started, UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  duration_ms=int((done - started) * 1000), host_count=len(site.hosts),
                  components=[results[c] for c in order(manifests, wanted)],
                  not_configured=sorted(set(manifests) - set(site.components)))


def _result(check: Check, severity: Severity, message: str = "", ms: int = 0, *, hint: bool = True) -> Result:
    return Result(name=check.name, title=redact(check.title), kind=check.kind, severity=severity,
                  message=redact(message), hint=redact(check.hint) if hint else "", ms=ms)


def _component(site: Site, manifests: dict[str, Manifest], m: Manifest, probes: Probes, done: dict[str, ComponentResult],
               cap: float | None, clock: Callable[[], float], *, remote_ok: bool = False,
               down: str = "") -> ComponentResult:
    place = site.components[m.id]
    host = site.hosts[place.host]
    transport = "local" if remote_ok else host.transport   # an ssh host with probes answers like a local one
    out = ComponentResult(id=m.id, host=host.name)
    try:
        cfg = effective_config(site, manifests, m.id)
    except SiteError as e:
        raise DoctorConfigError(str(e)) from e
    variables = {**cfg, "host": host.address, "secrets_dir": place.secrets_dir, "component": m.id}

    def add(name: str, title: str, kind: str, sev: Severity, msg: str = "", hint: str = "") -> None:
        out.checks.append(Result(name=name, title=redact(title), kind=kind, severity=sev, message=redact(msg),
                                 hint=redact(hint)))

    def root_cause(dep: str) -> str | None:
        r = done.get(dep)
        if r is None:
            return None
        if any(c.severity in (Severity.FAIL, Severity.UNREACHABLE) for c in r.checks):
            return dep   # its own failure, even when it is also blocked by something further up
        return r.blocked_by or None

    broken_dep = next((root for d in m.depends_on if (root := root_cause(d))), None)
    out.blocked_by = broken_dep or ""
    for d in m.depends_on:
        if d not in site.components:
            add("depends_on", f"{d} is set up", "config", Severity.WARN,
                f"Depends on '{d}', which is not in the site file.")

    problems = [f"{k.key}" for k in m.config if k.required and k.key not in cfg]
    wrong = [k.key for k in m.config if k.key in cfg and type_problem(k.type, k.values, cfg[k.key])]
    if problems or wrong:
        parts = ([f"missing: {', '.join(problems)}"] if problems else []) + ([f"invalid: {', '.join(wrong)}"] if wrong else [])
        add("config", "Settings are complete and valid", "config", Severity.FAIL,
            "Settings need attention (" + "; ".join(parts) + ").", "Edit the component's config in the site file.")
    elif m.config:
        add("config", "Settings are complete and valid", "config", Severity.OK)

    if m.secrets and not down:
        _secrets(m, place.secrets_dir, transport, probes, add)

    if down:
        add("host", f"Host {host.name} can be reached", "host", Severity.UNREACHABLE,
            f"Could not ask {host.name} anything ({WHY.get(down, 'connection error')}). Nothing on it was checked.",
            "Check the host is up, your key is authorised, and its host key was accepted with: onmysayso site trust " + host.name)
    for check in m.checks:
        if down:
            add(check.name, check.title, check.kind, Severity.SKIP, f"Not checked: {host.name} is unreachable.")
            continue
        if broken_dep:
            add(check.name, check.title, check.kind, Severity.SKIP, f"Not checked: {broken_dep} has a problem.")
            continue
        blocker = next((r for r in check.requires
                        if (res := next((c for c in out.checks if c.name == r), None)) is not None
                        and res.severity in (Severity.FAIL, Severity.UNREACHABLE, Severity.SKIP)), None)
        if blocker:
            add(check.name, check.title, check.kind, Severity.SKIP, f"Not checked: needs '{blocker}' to pass first.")
            continue
        t0 = clock()
        try:
            sev, msg = _run(check, variables, transport, probes, cap)
        except _Skip as e:
            out.checks.append(_result(check, Severity.SKIP, str(e), hint=False))
            continue
        except UnresolvedError as e:
            out.checks.append(_result(check, Severity.SKIP, f"Not checked: setting '{e.args[0]}' is not set.",
                                      hint=False))
            continue
        except Exception as e:  # noqa: BLE001 - a crashing probe is a failed check, never a crashed run
            sev, msg = Severity.FAIL, f"Check crashed: {type(e).__name__}."
        if check.severity == "warn" and sev in (Severity.FAIL, Severity.UNREACHABLE):
            sev = Severity.WARN  # the manifest says this problem is a warning, not an outage
        out.checks.append(_result(check, sev, msg, int((clock() - t0) * 1000), hint=sev != Severity.OK))
    return out


def _secrets(m: Manifest, sdir: str, transport: str, probes: Probes, add: Any) -> None:
    files = list(dict.fromkeys(s.file for s in m.secrets))
    if not sdir:
        add("secrets", "Secret files are checked", "file", Severity.INFO,
            "No secrets_dir in the site file; secret files were not checked.")
        return
    for f in files:
        name, title = f"secrets:{f}", f"Secret file {f} is present and private"
        decls = [s for s in m.secrets if s.file == f]
        value_required = any(s.required for s in decls)   # some secret in the file must be non-empty
        file_required = any(s.file_required for s in decls)   # the file must exist (compose loads it)
        if transport != "local":
            add(name, title, "file", Severity.SKIP, "Not checked: files on an SSH host need SSH support (a later release).")
            continue
        path = f"{sdir.rstrip('/')}/{f}"
        st = probes.stat(path)
        if st is None:
            add(name, title, "file", Severity.FAIL if file_required else Severity.INFO,
                f"{path} does not exist." if file_required else f"{path} is absent (optional).",
                "Create it with mode 0600 (it may be empty if its secrets are optional)." if file_required else "")
        elif not st.is_file:
            add(name, title, "file", Severity.FAIL, f"{path} is not a regular file.")
        elif st.mode & 0o077:
            add(name, title, "file", Severity.FAIL, f"{path} has mode {st.mode & 0o777:04o}, expected at most 0600.",
                f"chmod 600 {path}")
        elif st.size == 0 and value_required:
            add(name, title, "file", Severity.WARN, f"{path} is empty.")
        else:
            add(name, title, "file", Severity.OK)


def _num(v: Any, variables: dict[str, Any]) -> int:
    return int(interpolate(v, variables)) if isinstance(v, str) else int(v)


def _run(check: Check, v: dict[str, Any], transport: str, probes: Probes, cap: float | None) -> tuple[Severity, str]:
    timeout = min(check.timeout_s, cap) if cap else check.timeout_s
    p = check.params
    if check.kind not in IMPLEMENTED:
        raise _Skip("Not checked: this check kind arrives in a later release.")
    if check.kind in ("file", "process") and transport != "local":
        raise _Skip("Not checked: files and processes on an SSH host need SSH support (a later release).")
    if check.kind == "tcp":
        host = interpolate(p["host"], v) if "host" in p else v["host"]
        port = _num(p["port"], v)
        o = (probes.tcp_connect_on_host if p.get("on_host") else probes.tcp_connect)(host, port, timeout)
        if o.ok:
            return Severity.OK, ""
        sev = Severity.UNREACHABLE if o.reason == "unreachable" else Severity.FAIL
        return sev, f"Could not connect to {host}:{port} ({WHY.get(o.reason, 'connection error')})."
    if check.kind == "http":
        url = interpolate(p["url"], v)
        expect = _num(p.get("expect_status", 200), v)
        h = (probes.http_get_on_host if p.get("on_host") else probes.http_get)(url, timeout)
        if h.status is None:
            sev = Severity.UNREACHABLE if h.reason == "unreachable" else Severity.FAIL
            return sev, f"No answer from {_target(url)} ({WHY.get(h.reason, 'connection error')})."
        if h.status != expect:
            return Severity.FAIL, f"{_target(url)} answered {h.status}, expected {expect}."
        return Severity.OK, ""
    if check.kind == "file":
        if "${secrets_dir}" in p["path"] and not v.get("secrets_dir"):
            raise _Skip("Not checked: no secrets_dir in the site file.")
        path = interpolate(p["path"], v)
        st = probes.stat(path)
        if st is None:
            if p.get("optional"):
                return Severity.OK, f"{path} is absent (optional)."
            return Severity.FAIL, f"{path} does not exist."
        if "mode_max" in p and st.mode & 0o777 & ~int(p["mode_max"], 8):
            return Severity.FAIL, f"{path} has mode {st.mode & 0o777:04o}, expected at most {p['mode_max']}."
        if p.get("non_empty") and st.size == 0:
            return Severity.FAIL, f"{path} is empty."
        return Severity.OK, ""
    needle = interpolate(p["name_contains"], v)
    if any(needle in n for n in probes.process_names()):
        return Severity.OK, ""
    return Severity.FAIL, f"No process named '{needle}' is running."
