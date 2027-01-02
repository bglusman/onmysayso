"""Component manifests (schema 2): strict TOML, declarative, typed. Unknown keys are errors so a typo cannot
silently disable a check. Install, update and rollback tables are accepted as data and not interpreted yet."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from onmysayso_infra.config_types import TYPES

SLUG = re.compile(r"^[a-z0-9][a-z0-9-]*$")
NAME = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
TOP = {"schema", "id", "version", "summary", "phase", "channel", "depends_on", "placement", "resources", "ports", "config",
       "secrets", "health", "install", "update", "rollback"}
BASE_CHECK = {"name", "title", "kind", "severity", "requires", "timeout_s", "hint", "fix"}
# kind -> (required parameters, optional parameters). The doctor runs tcp, http, file and process; the rest are
# accepted so a manifest can be written ahead, and are reported as skipped.
KINDS: dict[str, tuple[set[str], set[str]]] = {
    "tcp": ({"port"}, {"host", "on_host"}),
    "http": ({"url"}, {"expect_status", "on_host"}),
    "file": ({"path"}, {"mode_max", "non_empty", "optional"}),
    "process": ({"name_contains"}, set()),
    "log": ({"container", "expect"}, set()),
    "port-free": ({"port"}, {"proto"}),
    "version": ({"expect"}, {"source"}),
    "command": ({"argv"}, {"expect_exit"}),
}
RESERVED = {"config", "depends_on", "secrets"}


class ManifestError(ValueError):
    pass


@dataclass(frozen=True)
class ConfigKey:
    key: str
    type: str
    required: bool = False
    default: Any = None
    values: tuple[Any, ...] = ()
    doc: str = ""


@dataclass(frozen=True)
class SecretDecl:
    name: str
    file: str
    required: bool = True        # the value must be non-empty
    file_required: bool = True   # the file must exist (a service loads it through env_file even when its value is optional)
    doc: str = ""


# install step kind -> (required parameters, optional parameters); the kinds themselves live in engine.KINDS
INSTALL_PARAMS: dict[str, tuple[set[str], set[str]]] = {
    "dir": ({"path", "mode"}, set()),
    "file": ({"path", "mode"}, {"content", "content_file"}),
    "secret-file": ({"path", "mode", "names"}, set()),
    "unit": ({"name"}, {"content", "content_file", "env_file", "env_names"}),
    "tree": ({"dest", "commit"}, set()),
    "staging": ({"dest", "commit"}, set()),   # the same, beside the code in use: to try a commit before it replaces anything
    "run": ({"argv", "check", "undo"}, {"leaves_behind", "timeout", "creates", "restore"}),
}
STEP_ID = re.compile(r"^[a-z0-9][a-z0-9-]*$")


@dataclass(frozen=True)
class InstallStep:
    id: str
    kind: str
    params: dict[str, Any]
    after: tuple[str, ...] = ()


@dataclass(frozen=True)
class Check:
    name: str
    kind: str
    title: str
    severity: str = "fail"
    requires: tuple[str, ...] = ()
    timeout_s: float = 3
    hint: str = ""
    fix: str = ""
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Manifest:
    id: str
    version: str
    summary: str
    path: Path
    depends_on: tuple[str, ...] = ()
    config: tuple[ConfigKey, ...] = ()
    secrets: tuple[SecretDecl, ...] = ()
    checks: tuple[Check, ...] = ()
    install: tuple[InstallStep, ...] = ()
    channel: str = ""   # a way in (matrix, ...) this component belongs to; empty for the core and its required services


def _only(table: dict[str, Any], allowed: set[str], where: str) -> None:
    extra = sorted(set(table) - allowed)
    if extra:
        raise ManifestError(f"{where}: unknown key {extra[0]!r}")


def _list(raw: dict[str, Any], key: str, where: str) -> list[dict[str, Any]]:
    v = raw.get(key, [])
    if not isinstance(v, list) or not all(isinstance(i, dict) for i in v):
        raise ManifestError(f"{where}: {key} must be an array of tables")
    return v


def _check(raw: dict[str, Any], where: str) -> Check:
    name = raw.get("name")
    if not isinstance(name, str) or not NAME.match(name) or name in RESERVED or name.startswith("secrets"):
        raise ManifestError(f"{where}: check name {name!r} is missing, malformed or reserved")
    where = f"{where} check {name!r}"
    kind = raw.get("kind")
    if kind not in KINDS:
        raise ManifestError(f"{where}: unknown kind {kind!r} (one of {', '.join(sorted(KINDS))})")
    req, opt = KINDS[kind]
    _only(raw, BASE_CHECK | req | opt, where)
    missing = sorted(req - set(raw))
    if missing:
        raise ManifestError(f"{where}: kind {kind} needs {missing[0]}")
    severity = raw.get("severity", "fail")
    if severity not in ("fail", "warn"):
        raise ManifestError(f"{where}: severity must be fail or warn")
    timeout = raw.get("timeout_s", 3)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= 60:
        raise ManifestError(f"{where}: timeout_s must be a number in (0, 60]")
    requires = raw.get("requires", [])
    if not isinstance(requires, list) or not all(isinstance(r, str) for r in requires):
        raise ManifestError(f"{where}: requires must be a list of check names")
    if "mode_max" in raw and not (isinstance(raw["mode_max"], str) and re.fullmatch(r"[0-7]{3,4}", raw["mode_max"])):
        raise ManifestError(f"{where}: mode_max must be an octal string such as \"0600\"")
    if "optional" in raw and not isinstance(raw["optional"], bool):
        raise ManifestError(f"{where}: optional must be a boolean")
    params = {k: raw[k] for k in (req | opt) if k in raw}
    return Check(name=name, kind=kind, title=str(raw.get("title", name)), severity=severity,
                 requires=tuple(requires), timeout_s=timeout, hint=str(raw.get("hint", "")),
                 fix=str(raw.get("fix", "")), params=params)


def _install(raw: list[dict[str, Any]], where: str, base: Path) -> tuple[InstallStep, ...]:
    out: list[InstallStep] = []
    for r in raw:
        if "kind" not in r and "doc" in r and set(r) <= {"id", "doc"}:
            continue   # a prose note (the schema-1 era seed): documentation only, never run
        sid = r.get("id")
        if not isinstance(sid, str) or not STEP_ID.match(sid):
            raise ManifestError(f"{where}: install step id {sid!r} is missing or malformed")
        w = f"{where} install {sid!r}"
        kind = r.get("kind")
        if kind not in INSTALL_PARAMS:
            raise ManifestError(f"{w}: unknown kind {kind!r} (one of {', '.join(sorted(INSTALL_PARAMS))})")
        req, opt = INSTALL_PARAMS[kind]
        _only(r, {"id", "kind", "after", "doc"} | req | opt, w)
        missing = sorted(req - set(r))
        if missing:
            raise ManifestError(f"{w}: kind {kind} needs {missing[0]}")
        if "content" in opt and ("content" in r) == ("content_file" in r):
            raise ManifestError(f"{w}: give exactly one of content or content_file")
        if "content_file" in r:
            cf = r["content_file"]
            if not isinstance(cf, str) or cf.startswith("/") or ".." in Path(cf).parts or not (base / cf).is_file():
                raise ManifestError(f"{w}: content_file must be a relative file next to the manifest")
        if kind == "unit":
            if "env_names" in r and not (isinstance(r["env_names"], list) and all(isinstance(n, str) for n in r["env_names"])):
                raise ManifestError(f"{w}: env_names must be a list of strings")
            if "env_names" in r and "env_file" not in r:
                raise ManifestError(f"{w}: env_names needs env_file")
            if "env_file" in r and (not isinstance(r["env_file"], str) or not r["env_file"].startswith("/")):
                raise ManifestError(f"{w}: env_file must be an absolute path")
        if kind == "run":
            def _is_argv(v: Any) -> bool:
                return isinstance(v, list) and bool(v) and all(isinstance(a, str) for a in v)
            if not (_is_argv(r["argv"]) or (isinstance(r["argv"], list) and r["argv"] and all(_is_argv(c) for c in r["argv"]))):
                raise ManifestError(f"{w}: argv must be a non-empty list of strings, or a list of such lists (never a shell string)")
            if not _is_argv(r["check"]):
                raise ManifestError(f"{w}: check must be a non-empty list of strings (an argv, never a shell string)")
            if "creates" in r and not (isinstance(r["creates"], list) and all(isinstance(c, str) for c in r["creates"])):
                raise ManifestError(f"{w}: creates must be a list of paths")
            if "restore" in r and not (isinstance(r["restore"], list) and all(isinstance(c, str) for c in r["restore"])):
                raise ManifestError(f"{w}: restore must be a list of paths")
            u = r["undo"]
            if u != "none" and not (isinstance(u, list) and u and all(isinstance(a, str) for a in u)):
                raise ManifestError(f"{w}: undo must be an argv list or \"none\"")
            if u == "none" and not r.get("leaves_behind"):
                raise ManifestError(f"{w}: undo = \"none\" needs a leaves_behind note")
        after = r.get("after", [])
        if not isinstance(after, list) or not all(isinstance(a, str) for a in after):
            raise ManifestError(f"{w}: after must be a list of step ids")
        if any(s.id == sid for s in out):
            raise ManifestError(f"{w}: duplicate step id")
        for a in after:
            if a not in [s.id for s in out]:
                raise ManifestError(f"{w}: after {a!r} is unknown or declared later")
        out.append(InstallStep(sid, kind, {k: r[k] for k in (req | opt) if k in r}, tuple(after)))
    return tuple(out)


def _config(raw: dict[str, Any], where: str) -> ConfigKey:
    _only(raw, {"key", "type", "required", "default", "values", "doc"}, where)
    key, typ = raw.get("key"), raw.get("type")
    if not isinstance(key, str) or not key:
        raise ManifestError(f"{where}: config entry without a key")
    if typ not in TYPES:
        raise ManifestError(f"{where}: config {key!r} has unknown type {typ!r}")
    values = tuple(raw.get("values", ()))
    if typ == "enum" and not values:
        raise ManifestError(f"{where}: enum config {key!r} needs values")
    return ConfigKey(key=key, type=typ, required=bool(raw.get("required", False)), default=raw.get("default"),
                     values=values, doc=str(raw.get("doc", "")))


def _secret(raw: dict[str, Any], where: str) -> SecretDecl:
    _only(raw, {"name", "file", "required", "file_required", "doc", "generate", "consumers"}, where)
    name, file = raw.get("name"), raw.get("file")
    if not isinstance(name, str) or not name:
        raise ManifestError(f"{where}: secret without a name")
    if not isinstance(file, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", file) or file.startswith(".."):
        raise ManifestError(f"{where}: secret {name!r} needs a plain file name, not a path (file)")
    return SecretDecl(name=name, file=file, required=bool(raw.get("required", True)),
                      file_required=bool(raw.get("file_required", True)), doc=str(raw.get("doc", "")))


def load_manifest(path: Path) -> Manifest:
    where = str(path)
    try:
        raw = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ManifestError(f"{where}: cannot read: {type(e).__name__}: {e}") from e
    _only(raw, TOP, where)
    if raw.get("schema") != 2:
        raise ManifestError(f"{where}: schema must be 2 (got {raw.get('schema')!r})")
    cid = raw.get("id")
    if not isinstance(cid, str) or not SLUG.match(cid):
        raise ManifestError(f"{where}: id must be lowercase letters, digits and dashes")
    for key in ("version", "summary"):
        if not isinstance(raw.get(key), str) or not raw[key]:
            raise ManifestError(f"{where}: {key} is required")
    deps = raw.get("depends_on", [])
    if not isinstance(deps, list) or not all(isinstance(d, str) for d in deps):
        raise ManifestError(f"{where}: depends_on must be a list of component ids")
    if cid in deps:
        raise ManifestError(f"{where}: {cid} depends on itself")
    for key in ("placement", "resources", "update", "rollback"):
        if not isinstance(raw.get(key, {}), dict):
            raise ManifestError(f"{where}: {key} must be a table")
    for key in ("ports", "install"):
        _list(raw, key, where)
    checks = tuple(_check(c, where) for c in _list(raw, "health", where))
    names = [c.name for c in checks]
    for dup in sorted({n for n in names if names.count(n) > 1}):
        raise ManifestError(f"{where}: duplicate check name {dup!r}")
    config = _list(raw, "config", where)
    for i, c in enumerate(checks):
        for r in c.requires:
            if r == "config":
                if not config:
                    raise ManifestError(f"{where}: check {c.name!r} requires config but the manifest declares no [[config]]")
            elif r not in names:
                raise ManifestError(f"{where}: check {c.name!r} requires unknown check {r!r}")
            elif names.index(r) >= i:
                raise ManifestError(f"{where}: check {c.name!r} requires {r!r}, which is declared later (checks run in order)")
    return Manifest(id=cid, version=raw["version"], summary=raw["summary"], path=path, depends_on=tuple(deps),
                    config=tuple(_config(c, where) for c in _list(raw, "config", where)),
                    secrets=tuple(_secret(s, where) for s in _list(raw, "secrets", where)), checks=checks,
                    install=_install(_list(raw, "install", where), where, path.parent),
                    channel=str(raw.get("channel", "")))


def load_manifests(paths: list[Path]) -> dict[str, Manifest]:
    out: dict[str, Manifest] = {}
    for p in paths:
        m = load_manifest(p)
        if m.id in out:
            raise ManifestError(f"duplicate component id {m.id!r}: {out[m.id].path} and {p}")
        out[m.id] = m
    state: dict[str, int] = {}

    def visit(cid: str, trail: tuple[str, ...]) -> None:
        if state.get(cid) == 2 or cid not in out:
            return
        if state.get(cid) == 1:
            raise ManifestError(f"depends_on cycle: {' -> '.join((*trail, cid))}")
        state[cid] = 1
        for d in out[cid].depends_on:
            visit(d, (*trail, cid))
        state[cid] = 2

    for cid in out:
        visit(cid, ())
    return out


def find_manifests(root: Path) -> list[Path]:
    return sorted([*root.glob("apps/*/component.toml"), *root.glob("deploy/*/component.toml")])
