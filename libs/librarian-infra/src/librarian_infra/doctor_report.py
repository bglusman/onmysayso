"""Results, redaction and the two output formats. Messages hold names and sentences only; `redact` is a second
line of defence over every message, hint and title before it is stored."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import StrEnum


class Severity(StrEnum):
    OK = "ok"
    INFO = "info"
    WARN = "warn"
    FAIL = "fail"
    SKIP = "skip"
    UNREACHABLE = "unreachable"


LABEL = {Severity.OK: "ok", Severity.INFO: "info", Severity.WARN: "warn", Severity.FAIL: "FAIL",
         Severity.SKIP: "skip", Severity.UNREACHABLE: "DOWN"}

_USERINFO = re.compile(r"(://)[^/\s@]+@")
_QUERY = re.compile(r"(https?://[^\s?#]+)\?\S+")
_AUTH = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}")
_ASSIGN = re.compile(r"(?i)\b([A-Za-z0-9_]*(?:key|secret|token|password|passwd)[A-Za-z0-9_]*)\s*[=:]\s*\S+")
_LONG = re.compile(r"\b[A-Za-z0-9_-]{32,}\b")


def redact(text: str) -> str:
    text = _USERINFO.sub(r"\1[redacted]@", text)
    text = _QUERY.sub(r"\1?[redacted]", text)
    text = _AUTH.sub(r"\1 [redacted]", text)
    text = _ASSIGN.sub(r"\1=[redacted]", text)
    return _LONG.sub("[redacted]", text)


@dataclass(frozen=True)
class Result:
    name: str
    title: str
    kind: str
    severity: Severity
    message: str = ""
    hint: str = ""
    fix: str | None = None
    ms: int = 0


@dataclass
class ComponentResult:
    id: str
    host: str
    checks: list[Result] = field(default_factory=list)
    blocked_by: str = ""   # the root-cause component when a failed dependency (direct or further up) stopped this one

    @property
    def state(self) -> str:
        sev = {c.severity for c in self.checks}
        if sev & {Severity.FAIL, Severity.UNREACHABLE}:
            return "fail"   # a failure inside a blocked component still counts and is named
        if Severity.WARN in sev:
            return "warn"
        if self.blocked_by:
            return "skip"
        if sev and sev <= {Severity.SKIP}:
            return "skip"
        return "ok"


@dataclass
class Report:
    site: str
    run_id: str
    started: str
    duration_ms: int
    host_count: int
    components: list[ComponentResult]
    not_configured: list[str] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        out = {s.value: 0 for s in Severity}
        for c in self.components:
            for r in c.checks:
                out[r.severity.value] += 1
        return out

    def checked(self) -> int:
        n = self.counts()
        return n["ok"] + n["warn"] + n["fail"] + n["unreachable"]

    def exit_code(self, strict: bool = False) -> int:
        n = self.counts()
        nothing = self.checked() == 0   # a run that examined nothing must not read as healthy
        return 1 if nothing or n["fail"] or n["unreachable"] or (strict and n["warn"]) else 0

    def spoken(self) -> str:
        n = self.counts()
        if self.checked() == 0:
            return "Nothing could be checked."
        bad = [c.id for c in self.components if c.state == "fail"]
        tail = " Some checks were skipped." if n["skip"] else ""
        problems, warns = n["fail"] + n["unreachable"], n["warn"]
        plural = lambda k, w: f"{k} {w}" + ("" if k == 1 else "s")
        if problems:
            names = bad[0] if len(bad) == 1 else f"{', '.join(bad[:-1])} and {bad[-1]}"
            s = f"{plural(problems, 'problem')} in {names}."
            return s + (f" {plural(warns, 'warning')}." if warns else "") + tail
        return (f"Everything works, with {plural(warns, 'warning')}." if warns else "Everything is ok.") + tail


def render_human(r: Report, strict: bool = False) -> str:
    n = r.counts()
    lines = [f"librarian doctor  (site: {r.site}, {r.host_count} host{'' if r.host_count == 1 else 's'}, "
             f"{len(r.components)} component{'' if len(r.components) == 1 else 's'})", ""]
    for c in r.components:
        lines.append(f"{c.id}  on {c.host}")
        for x in c.checks:
            lines.append(f"  {LABEL[x.severity]:<5} {x.title}")
            if x.severity not in (Severity.OK,) and x.message:
                lines.append(f"        {x.message}")
            if x.severity in (Severity.FAIL, Severity.UNREACHABLE, Severity.WARN) and x.hint:
                lines.append(f"        Try: {x.hint}")
        lines.append("")
    if r.not_configured:
        lines += [f"Not in the site file: {', '.join(r.not_configured)}", ""]
    code = r.exit_code(strict)
    verdict = ("NOT OK (nothing was checked)" if r.checked() == 0 else "NOT OK") if code else (
        "OK (with warnings)" if n["warn"] else "OK")
    lines.append(f"Summary: {n['ok'] + n['info']} ok, {n['warn']} warning{'' if n['warn'] == 1 else 's'}, "
                 f"{n['fail'] + n['unreachable']} failed, {n['skip']} skipped.  Result: {verdict}")
    return "\n".join(lines) + "\n"


def render_json(r: Report, strict: bool = False) -> str:
    doc = {
        "schema": 1, "run_id": r.run_id, "site": r.site, "started": r.started, "duration_ms": r.duration_ms,
        "summary": {**r.counts(), "exit": r.exit_code(strict), "spoken": r.spoken()},
        "components": [{"id": c.id, "host": c.host, "state": c.state, "checks": [
            {"name": x.name, "title": x.title, "kind": x.kind, "severity": x.severity.value, "message": x.message,
             "hint": x.hint, "fix": x.fix, "ms": x.ms} for x in c.checks]} for c in r.components],
        "not_configured": r.not_configured,
    }
    return json.dumps(doc, indent=2) + "\n"
