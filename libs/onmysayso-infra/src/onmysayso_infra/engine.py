"""Plan, apply, resume and roll back install steps against a `Target`.

A step is typed data (`kind` is a closed set in this file, never a shell string). Every step has a read-only `check`
that is its definition of done, so applying a converged plan changes nothing. `apply` journals `started` before and
`done` or `failed` after each step, and records a receipt that `rollback` uses to undo in reverse order. A secret is
written only by `secret-file`, whose value is made on the target and never reaches this process."""

from __future__ import annotations

import fcntl
import hashlib
import io
import logging
import json
import os
import re
import stat as statmod
import tarfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from onmysayso_infra.probes import FileStat
from onmysayso_infra.ssh_transport import RunResult, TransportError, check_remote_path, last_words


class Target(Protocol):
    """What a step may do to a host. Fixed verbs only: no step can run a command a manifest wrote."""

    def stat(self, path: str) -> FileStat | None: ...
    def read_file(self, path: str) -> bytes | None: ...        # the commit marker only; configs and units are compared by hash, never read
    def file_sha256(self, path: str) -> str | None: ...        # hex digest computed on the host, or None if absent
    def copy_file(self, src: str, dst: str, mode: int) -> None: ...   # a copy made on the host, created private (0600) then set to `mode`
    def make_dir(self, path: str, mode: int) -> None: ...
    def write_file(self, path: str, data: bytes, mode: int) -> None: ...   # atomic, created with `mode`
    def remove_file(self, path: str) -> None: ...
    def set_mode(self, path: str, mode: int) -> None: ...      # chmod a regular file or directory; never through a symlink
    def remove_dir_if_empty(self, path: str) -> None: ...
    def secret_names(self, path: str) -> set[str]: ...          # NAMES defined in an env file, never values
    def generate_secret_file(self, path: str, names: Sequence[str], mode: int) -> None: ...
    def run(self, argv: Sequence[str], timeout: float = 30) -> RunResult: ...   # a fixed argv from a step
    def extract_tar(self, dest: str, data: bytes) -> None: ...  # unpack a tar stream under dest (no absolute, `..` or escaping-link members)
    def remove_tree(self, path: str) -> None: ...               # only under /opt, /srv or /var/lib; never through a symlink
    def prune_tree(self, path: str) -> None: ...                # build outputs (target/, __pycache__/, *.so, *.pyc) and empty directories only


class StepError(Exception):
    """A step failed. The message never contains output from the host."""

    def __init__(self, message: str = "", *, receipt: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.receipt = receipt


@contextmanager
def host_lock(state: Path, site_path: Path, host: str) -> Iterator[None]:
    """Serialize setup apply/rollback for one site and host on this computer (for ssh hosts too)."""
    key = hashlib.sha256(f"{site_path.resolve()}\0{host}".encode()).hexdigest()[:16]
    lock_path = state / f"setup-{key}.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise StepError(f"another setup is running for {host}") from None
        yield
    finally:
        os.close(fd)


@dataclass(frozen=True)
class Step:
    id: str
    kind: str
    params: Mapping[str, Any]
    after: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlannedStep:
    step: Step
    satisfied: bool


@dataclass(frozen=True)
class Plan:
    steps: tuple[PlannedStep, ...]
    hash: str

    @property
    def todo(self) -> list[PlannedStep]:
        return [p for p in self.steps if not p.satisfied]


# ---- kinds -------------------------------------------------------------------------------------------------------

def _mode(p: Mapping[str, Any]) -> int:
    return int(str(p["mode"]), 8)


def _path(p: Mapping[str, Any], key: str = "path") -> str:
    return check_remote_path(str(p[key]))


def dir_check(t: Target, p: Mapping[str, Any]) -> bool:
    st = t.stat(_path(p))
    return st is not None and statmod.S_ISDIR(st.mode) and (st.mode & 0o777) == _mode(p)


def dir_apply(t: Target, p: Mapping[str, Any]) -> dict[str, Any]:
    st = t.stat(_path(p))
    t.make_dir(_path(p), _mode(p))
    return {"created": st is None, "prior_mode": None if st is None else st.mode & 0o777}


def dir_undo(t: Target, p: Mapping[str, Any], r: Mapping[str, Any]) -> None:
    if r.get("created"):
        t.remove_dir_if_empty(_path(p))   # never recursive: data the user added is never deleted
    elif r.get("prior_mode") is not None:
        t.set_mode(_path(p), int(r["prior_mode"]))   # an existing directory goes back to the mode it had


def file_check(t: Target, p: Mapping[str, Any]) -> bool:
    st = t.stat(_path(p))
    return (st is not None and (st.mode & 0o777) == _mode(p)
            and t.file_sha256(_path(p)) == hashlib.sha256(str(p["content"]).encode()).hexdigest())   # compared on the host: the file is never read here


_PREV = ".onmysayso-prev"


def _backup_path(path: str, p: Mapping[str, Any]) -> str:
    run = re.sub(r"[^A-Za-z0-9._-]", "", str(p.get("_run", "")))
    return path + _PREV + (f"-{run}" if run else "")


def file_apply(t: Target, p: Mapping[str, Any]) -> dict[str, Any]:
    st = t.stat(_path(p))
    backup = _backup_path(_path(p), p)
    if st is not None:
        t.copy_file(_path(p), backup, 0o600)   # the old file is copied on the host, private; its content never reaches this process or the journal
    t.write_file(_path(p), str(p["content"]).encode(), _mode(p))
    return {"existed": st is not None, "prior_mode": None if st is None else st.mode & 0o777, "backup": backup}


def file_undo(t: Target, p: Mapping[str, Any], r: Mapping[str, Any]) -> None:
    if r.get("existed"):
        backup = str(r["backup"])
        if t.stat(backup) is None:
            raise StepError("the saved copy of the previous file is gone; restore it by hand")
        t.copy_file(backup, _path(p), int(r["prior_mode"]))
        t.remove_file(backup)
    else:
        t.remove_file(_path(p))


def secret_check(t: Target, p: Mapping[str, Any]) -> bool:
    st = t.stat(_path(p))
    return (st is not None and (st.mode & 0o777 & ~_mode(p)) == 0 and set(p["names"]) <= t.secret_names(_path(p)))   # no bit beyond the mode: 0444 is not "at most 0600"


def secret_apply(t: Target, p: Mapping[str, Any]) -> dict[str, Any]:
    existed = t.stat(_path(p)) is not None
    t.generate_secret_file(_path(p), list(p["names"]), _mode(p))
    return {"created": not existed}


def secret_undo(t: Target, p: Mapping[str, Any], r: Mapping[str, Any]) -> None:
    if r.get("created"):
        t.remove_file(_path(p))   # a secret that existed before the wizard is never removed or rewritten


def unit_check(t: Target, p: Mapping[str, Any]) -> bool:
    return file_check(t, {**p, "path": _unit_path(p), "mode": "0644"}) and t.run(["systemctl", "is-active", "--", str(p["name"])]).code == 0


def _unit_path(p: Mapping[str, Any]) -> str:
    return f"/etc/systemd/system/{p['name']}"


def _check_unit_env(t: Target, p: Mapping[str, Any]) -> None:
    """Refuse to start a unit whose named environment variables are missing from its env file (names only, never values)."""
    names = [n for n in p.get("env_names", ()) if n and n != "none"]
    if not names:
        return
    env_file = check_remote_path(str(p["env_file"]))
    have = t.secret_names(env_file)
    missing = [n for n in names if n not in have]
    if missing:
        raise StepError(f"missing {', '.join(missing)} in {env_file}; add NAME=value (mode 0600) before applying")


SETTLE_S = 8   # seconds a started service has to stay up: the core reads its settings for two or three before it can fail
_sleep = time.sleep   # a seam: tests do not wait


def unit_apply(t: Target, p: Mapping[str, Any]) -> dict[str, Any]:
    _check_unit_env(t, p)
    existed = t.stat(_unit_path(p)) is not None
    active = t.run(["systemctl", "is-active", "--", str(p["name"])]).code == 0
    enabled = t.run(["systemctl", "is-enabled", "--", str(p["name"])]).code == 0
    backup = _backup_path(_unit_path(p), p)
    if existed:
        t.copy_file(_unit_path(p), backup, 0o600)
    receipt = {"existed": existed, "was_active": active, "was_enabled": enabled, "backup": backup}
    t.write_file(_unit_path(p), str(p["content"]).encode(), 0o644)
    steps = [["systemctl", "daemon-reload"], ["systemctl", "enable", "--", str(p["name"])]]
    if active:
        steps.append(["systemctl", "stop", "--", str(p["name"])])   # a running service keeps its old unit and config until stopped
    steps.append(["systemctl", "start", "--", str(p["name"])])
    for argv in steps:
        r = t.run(argv)
        if r.code == 255 and not r.timed_out:   # a service that is slow to stop is no lost connection
            raise TransportError("connection to the host was lost while starting the service")
        if r.code != 0:
            left = _unit_back(t, p, receipt)   # a failed step leaves no half-installed unit behind: the retry starts from the real prior state
            raise StepError(f"{' '.join(argv[:2])} failed; only the unit file was put back, any new program or setting files from this run are still there. "
                            f"Why it failed: journalctl -u {p['name']} -n 40.{left}", receipt=receipt if left else None)
    for _ in range(SETTLE_S):   # `start` succeeds as soon as the program runs, also when it dies a moment later and is started again and again
        _sleep(1)
        check = t.run(["systemctl", "is-active", "--", str(p["name"])])
        if check.code == 255 and not check.timed_out:
            raise TransportError("connection to the host was lost while checking whether the service stayed up")
        if check.code != 0:
            left = _unit_back(t, p, receipt)
            raise StepError(f"{p['name']} stops soon after its start; only the unit file was put back, any new program or setting files from this run are still there. "
                            f"Why it stopped: journalctl -u {p['name']} -n 40.{left}", receipt=receipt if left else None)
    return receipt


def unit_undo(t: Target, p: Mapping[str, Any], r: Mapping[str, Any]) -> None:
    """The unit's part of a rollback. A service that does not run yet is no reason to stop there: the files it reads are put back after it,
    and the rollback starts it again at its end and names it when that fails."""
    _unit_back(t, p, r)


def _unit_back(t: Target, p: Mapping[str, Any], r: Mapping[str, Any]) -> str:
    """Put the unit back as it was: stop it, restore (or remove) the file, reload systemd, then restore enabled and running. Returns what
    did not work, in words for a person, or ""."""
    name = str(p["name"])
    if not r.get("existed"):
        if t.run(["systemctl", "stop", "--", name]).code != 0:
            raise StepError(f"{name} was NOT put back to its old state (systemctl stop failed); {_unit_path(p)} was kept for manual recovery. "
                            f"Look: journalctl -u {name} -n 40. Repair: systemctl stop {name} && systemctl disable {name}",
                            receipt=dict(r))
        if t.run(["systemctl", "disable", "--", name]).code != 0:
            raise StepError(f"{name} was NOT put back to its old state (systemctl disable failed); {_unit_path(p)} was kept for manual recovery. "
                            f"Look: journalctl -u {name} -n 40. Repair: systemctl disable {name} && rm -f {_unit_path(p)}",
                            receipt=dict(r))
        t.remove_file(_unit_path(p))
        if t.run(["systemctl", "daemon-reload"]).code != 0:
            raise StepError(f"{name} was NOT put back to its old state (systemctl daemon-reload failed); manual recovery is needed. "
                            f"Look: journalctl -u {name} -n 40. Repair: systemctl daemon-reload",
                            receipt=dict(r))
        return ""
    backup = str(r["backup"])
    if t.stat(backup) is None:
        raise StepError("the saved copy of the previous unit is gone; restore it by hand", receipt=dict(r))
    failed: list[str] = []
    if t.run(["systemctl", "stop", "--", name]).code != 0:
        failed.append("systemctl stop")
    t.copy_file(backup, _unit_path(p), 0o644)
    reloaded = t.run(["systemctl", "daemon-reload"]).code == 0   # before any start: systemd must read the restored file first
    if not reloaded:
        failed.append("systemctl daemon-reload")
    toggle = "enable" if r.get("was_enabled") else "disable"
    if t.run(["systemctl", toggle, "--", name]).code != 0:
        failed.append(f"systemctl {toggle}")
    if r.get("was_active") and reloaded:
        if t.run(["systemctl", "start", "--", name]).code != 0 or t.run(["systemctl", "is-active", "--", name]).code != 0:
            failed.append("systemctl start")
    if failed:
        action = f"systemctl start {name}" if r.get("was_active") else f"systemctl stop {name}"
        return (f" {name} is NOT as it was before ({', '.join(failed)} failed); a copy of its old unit was kept: {backup}. "
                f"To repair, after its files are right: cp {backup} {_unit_path(p)} && systemctl daemon-reload && {action}")
    t.remove_file(backup)   # last: an undo that is cut off before this can be run again
    return ""


def mode_check(t: Target, p: Mapping[str, Any]) -> bool:
    st = t.stat(_path(p))
    if st is None:
        return bool(p.get("optional"))   # an absent optional file holds nothing to tighten
    return (st.mode & 0o777 & ~_mode(p)) == 0     # no bit beyond the allowed ones


def mode_apply(t: Target, p: Mapping[str, Any]) -> dict[str, Any]:
    st = t.stat(_path(p))
    if st is None:
        if p.get("optional"):
            return {"prior_mode": None}
        raise StepError("the file does not exist")
    t.set_mode(_path(p), st.mode & 0o777 & _mode(p))   # only ever removes bits: tightening, never widening
    return {"prior_mode": st.mode & 0o777}


def mode_undo(t: Target, p: Mapping[str, Any], r: Mapping[str, Any]) -> None:
    if r["prior_mode"] is not None:
        t.set_mode(_path(p), int(r["prior_mode"]))


def active_check(t: Target, p: Mapping[str, Any]) -> bool:
    return t.run(["systemctl", "is-active", "--", str(p["name"])]).code == 0


def active_apply(t: Target, p: Mapping[str, Any]) -> dict[str, Any]:
    if t.run(["systemctl", "start", "--", str(p["name"])]).code != 0:
        raise StepError("systemctl start failed")
    return {}


def active_undo(t: Target, p: Mapping[str, Any], r: Mapping[str, Any]) -> None:
    t.run(["systemctl", "stop", "--", str(p["name"])])


log = logging.getLogger(__name__)

_SOURCE: Callable[[str], bytes] | None = None   # commit -> `git archive` bytes; set by the command that has the repo
_SOURCE_DATE: Callable[[str], str] | None = None   # commit -> YYYY-MM-DD; optional companion to _SOURCE


def set_source_provider(fn: Callable[[str], bytes] | None, *, date_fn: Callable[[str], str] | None = None) -> None:
    global _SOURCE, _SOURCE_DATE
    _SOURCE = fn
    _SOURCE_DATE = date_fn


_COMMIT = "/.onmysayso-commit"
_COMMIT_DATE = "/.onmysayso-commit-date"
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_HEX40 = re.compile(r"[0-9a-f]{40}")


def valid_commit(value: bytes | str | None) -> str | None:
    """Return `value` stripped if it is a full lowercase 40-hex commit id, else None."""
    if isinstance(value, bytes):
        try:
            text = value.decode("ascii")
        except UnicodeDecodeError:
            return None
    elif isinstance(value, str):
        text = value
    else:
        return None
    text = text.strip()
    return text if _HEX40.fullmatch(text) else None


def tree_check(t: Target, p: Mapping[str, Any]) -> bool:
    got = t.read_file(_path(p, "dest") + _COMMIT)
    try:
        return got is not None and got.decode().strip() == str(p["commit"])
    except UnicodeDecodeError:
        return False


def tree_apply(t: Target, p: Mapping[str, Any]) -> dict[str, Any]:
    if _SOURCE is None:
        raise StepError("no source provider: run this from a checkout of the repository")
    dest = _path(p, "dest")
    existed = t.stat(dest) is not None
    previous = valid_commit(t.read_file(dest + _COMMIT)) if existed else None
    try:
        source = _SOURCE(str(p["commit"]))
    except OSError as e:
        raise StepError(str(e)) from e
    t.make_dir(dest, 0o755)
    t.extract_tar(dest, source)
    if previous and previous != str(p["commit"]):
        _remove_dropped(t, dest, previous, source)   # before the marker: a run cut off here does it again
    t.write_file(dest + _COMMIT, (str(p["commit"]) + "\n").encode(), 0o644)
    if _SOURCE_DATE is not None:
        date = _SOURCE_DATE(str(p["commit"])).strip()
        if _ISO_DATE.fullmatch(date):
            t.write_file(dest + _COMMIT_DATE, (date + "\n").encode(), 0o644)
    return {"created": not existed, **({"previous_commit": previous} if previous else {})}


def _members(source: bytes) -> tuple[set[str], set[str]]:
    """(files and links, directories) of a tar stream, every parent of a member counting as a directory."""
    files: set[str] = set()
    dirs: set[str] = set()
    with tarfile.open(fileobj=io.BytesIO(source)) as tf:
        for member in tf:
            name = member.name.rstrip("/")
            (dirs if member.isdir() else files).add(name)
            parts = name.split("/")
            dirs.update("/".join(parts[:n]) for n in range(1, len(parts)))
    return files, dirs


def _remove_dropped(t: Target, dest: str, previous: str, source: bytes) -> None:
    """Take out what the previous commit put in the tree and this one no longer has: a left-over library directory stops
    ``uv sync``. Only files this installer unpacked are removed by name; in a directory the new commit does not have, build
    outputs go too. Anything else on the host, settings and data included, is never touched."""
    assert _SOURCE is not None
    try:
        old_files, old_dirs = _members(_SOURCE(previous))
        new_files, new_dirs = _members(source)
    except (OSError, tarfile.TarError) as e:
        log.warning("files dropped since %s stay in %s: that commit could not be read (%s)", previous, dest, e)
        return
    for name in sorted(old_files - new_files - new_dirs):
        t.remove_file(check_remote_path(f"{dest}/{name}"))
    gone = old_dirs - new_dirs - new_files
    for name in sorted(gone):
        if name.rpartition("/")[0] not in gone:   # the topmost: pruning it covers what is inside
            t.prune_tree(check_remote_path(f"{dest}/{name}"))


def tree_undo(t: Target, p: Mapping[str, Any], r: Mapping[str, Any]) -> None:
    if r.get("created"):
        t.remove_tree(_path(p, "dest"))   # only a tree this run made; a pre-existing directory is left alone


_RM_ROOTS = ("/opt/", "/srv/", "/var/lib/", "/etc/onmysayso/")


def _guard_undo(argv: list[str]) -> None:
    """An undo that runs rm may only name paths under the install roots, at least one level down (no site value can aim it at /)."""
    if argv and argv[0] == "rm":
        for a in argv[1:]:
            if a.startswith("-") or a == "--":
                continue
            check_remote_path(a)
            if not a.startswith(_RM_ROOTS) or a.count("/") < 2 or a.endswith("/") or any(s in ("", ".") for s in a.split("/")[1:]):
                raise StepError("an rm undo may only name paths under /opt, /srv, /var/lib or /etc/onmysayso, one level down")


def run_check(t: Target, p: Mapping[str, Any]) -> bool:
    if p["undo"] != "none":
        _guard_undo([str(a) for a in p["undo"]])
    return t.run([str(a) for a in p["check"]]).code == 0


def _argvs(v: Any) -> list[list[str]]:
    """`argv` is one argv (a list of strings) or several run in order (a list of lists)."""
    return [[str(a) for a in c] for c in v] if v and isinstance(v[0], list) else [[str(a) for a in v]]


def _short(argv: list[str]) -> str:
    """Enough of a command to recognise it: a script given to `sh -c` or `python3 -c` is not repeated."""
    words = [a if "\n" not in a and len(a) <= 120 else "..." for a in argv[:8]]
    return " ".join(words) + (" ..." if len(argv) > 8 else "")


def run_apply(t: Target, p: Mapping[str, Any]) -> dict[str, Any]:
    pre = [c for c in p.get("creates", []) if t.stat(check_remote_path(str(c))) is not None]   # what already existed is not ours to undo
    saved: dict[str, dict[str, Any]] = {}
    for raw in p.get("restore", ()):
        path = check_remote_path(str(raw))
        st = t.stat(path)
        if st is not None:
            if not st.is_file:
                raise StepError(f"cannot back up {path}: not a regular file")
            backup = _backup_path(path, p)
            t.copy_file(path, backup, 0o600)
            saved[path] = {"existed": True, "prior_mode": st.mode & 0o777, "backup": backup}
        else:
            saved[path] = {"existed": False}
    for argv in _argvs(p["argv"]):
        r = t.run(argv, float(p.get("timeout", 900)))
        if r.code != 0:
            said = "it took too long" if r.timed_out else last_words(r.stderr) or f"exit code {r.code}, and it said nothing"
            raise StepError(f"`{_short(argv)}` failed: {said}")
    return {"preexisting": pre, **({"restore": saved} if saved else {})}


def run_undo(t: Target, p: Mapping[str, Any], r: Mapping[str, Any]) -> None:
    if r.get("restore"):
        for path, info in r["restore"].items():
            file_undo(t, {"path": path}, info)
        return
    if p["undo"] == "none":
        return
    if r.get("preexisting"):
        return   # this run did not create everything it declared, so it does not remove any of it
    _guard_undo([str(a) for a in p["undo"]])
    t.run([str(a) for a in p["undo"]], float(p.get("timeout", 900)))


Check = Callable[[Target, Mapping[str, Any]], bool]
Apply = Callable[[Target, Mapping[str, Any]], dict[str, Any]]
Undo = Callable[[Target, Mapping[str, Any], Mapping[str, Any]], None]
KINDS: dict[str, tuple[Check, Apply, Undo]] = {
    "dir": (dir_check, dir_apply, dir_undo),
    "file": (file_check, file_apply, file_undo),
    "secret-file": (secret_check, secret_apply, secret_undo),
    "unit": (unit_check, unit_apply, unit_undo),
    "mode": (mode_check, mode_apply, mode_undo),            # repairs: tighten a mode (removes bits only)
    "tree": (tree_check, tree_apply, tree_undo),             # a pinned commit of the repository, from the controller
    "staging": (tree_check, tree_apply, tree_undo),          # not "tree": nothing there runs, so no report counts it as code
    "run": (run_check, run_apply, run_undo),                # the reviewed escape hatch: argv, a check argv, an undo argv or "none"
    "unit-active": (active_check, active_apply, active_undo),   # repairs: start a stopped unit
}


# ---- plan --------------------------------------------------------------------------------------------------------

def make_plan(steps: Sequence[Step], target: Target, host: str = "") -> Plan:
    """Order the steps (an `after` that names an unknown or later step is an error) and mark each satisfied or
    not by its read-only check. The hash covers the steps and their parameters, not the host's current state, so
    a reviewed plan is the plan that runs; `apply` refuses a different hash. `host` (name@address) is part of the hash, so a plan reviewed for one machine cannot be applied to another."""
    seen: set[str] = set()
    planned: list[PlannedStep] = []
    for s in steps:
        if s.kind not in KINDS:
            raise StepError(f"unknown step kind {s.kind!r}")
        if s.id in seen:
            raise StepError(f"duplicate step id {s.id!r}")
        for a in s.after:
            if a not in seen:
                raise StepError(f"step {s.id!r} comes after {a!r}, which is unknown or later")
        seen.add(s.id)
        planned.append(PlannedStep(s, KINDS[s.kind][0](target, s.params)))
    body = json.dumps([host] + [[s.id, s.kind, dict(s.params), list(s.after)] for s in steps], sort_keys=True,
                      separators=(",", ":"))
    return Plan(tuple(planned), hashlib.sha256(body.encode()).hexdigest())


# ---- journal, apply, resume, rollback ----------------------------------------------------------------------------

class Journal:
    """Append-only record of what happened, in memory or in a 0600 JSON-lines file. Receipts hold the prior
    nothing from file contents: previous files are kept on the host (0600), never in the journal."""

    def __init__(self, path: Path | None = None) -> None:
        self.events: list[dict[str, Any]] = []
        self._path = path
        if path is not None and path.exists():
            for line in path.read_text().splitlines():
                try:
                    self.events.append(json.loads(line))
                except ValueError:
                    continue   # a torn last write must not make the whole journal unreadable

    def add(self, **event: Any) -> None:
        self.events.append(event)
        if self._path is not None:
            fd = os.open(self._path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "a") as f:
                f.write(json.dumps(event, sort_keys=True) + "\n")

    def runs(self, host: str) -> list[str]:
        """The runs on this host that still have something in place, newest first."""
        here = dict.fromkeys(str(e.get("run", "")) for e in self.events if e.get("state") == "started" and e.get("host") == host)
        return [r for r in reversed(here) if any(self.state(r, s) == "done" for s in self.steps_done(r))]

    def state(self, run: str, step: str) -> str:
        last = ""
        for e in self.events:
            if e.get("run") == run and e.get("step") == step:
                last = e["state"]
        return last

    def recorded(self, run: str, step: str) -> dict[str, Any]:
        """The kind, params and host the step had when it started (what was actually applied)."""
        for e in reversed(self.events):
            if e.get("run") == run and e.get("step") == step and e["state"] == "started":
                return {"kind": e.get("kind"), "params": e.get("params"), "host": e.get("host", "")}
        return {}

    def steps_done(self, run: str) -> list[str]:
        """Step ids of the run in the order they started."""
        seen: list[str] = []
        for e in self.events:
            if e.get("run") == run and e["state"] == "started" and e["step"] not in seen:
                seen.append(e["step"])
        return seen

    def to_restart(self, run: str, *, undoing: bool = False) -> list[str]:
        """The unit steps of services that ran before this run and have to read their restored files again. A step stays listed until the
        restart worked, so an undo that was cut off can be run again. `undoing`: as it will be once something of the run is undone."""
        if not undoing and not any(e.get("run") == run and e["state"] == "undone" for e in self.events):
            return []
        ran = [e["step"] for e in self.events if e.get("run") == run and e["state"] == "started" and e.get("running")]
        return [s for s in dict.fromkeys(ran) if self.state(run, f"{s} restart") != "restarted"]

    def receipt(self, run: str, step: str) -> dict[str, Any]:
        for e in reversed(self.events):
            if e.get("run") == run and e.get("step") == step and e["state"] == "done":
                return dict(e.get("receipt", {}))
        return {}


@dataclass
class ApplyResult:
    run: str
    done: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: str = ""
    why: str = ""   # what a person should know about the failure, when the step says


def _failure_why(e: BaseException) -> str:
    if isinstance(e, (StepError, TransportError)):
        return str(e)
    if isinstance(e, OSError):
        return (e.strerror + (f" ({e.filename})" if e.filename else "")) if e.strerror else (str(e) or type(e).__name__)
    return ""


def apply(plan: Plan, expected_hash: str, target: Target, journal: Journal, run: str, *,
          resume: bool = False, host: str = "", starting: Callable[[Step], None] = lambda step: None) -> ApplyResult:
    """Run the unsatisfied steps in order. `expected_hash` is the hash the person reviewed. A step whose check
    already passes is skipped. On failure the run stops and says which step; nothing later runs. `starting` is told
    of each step before it runs: some take minutes."""
    if expected_hash != plan.hash:
        raise StepError("the plan changed since it was reviewed; plan again")
    out = ApplyResult(run)
    for ps in plan.steps:
        s = ps.step
        if resume and journal.state(run, s.id) == "done":
            out.skipped.append(s.id)
            continue
        check, do, _ = KINDS[s.kind]
        try:
            already = check(target, s.params)
            running = s.kind == "unit" and not already and active_check(target, s.params)
            # Whether this step is about to replace something: a tree or a unit file that is there.
            # An environment rebuilt over one counts too: a rebuild that fails has no receipt to say it was there.
            paths = ([_path(s.params, "dest")] if s.kind == "tree" else [_unit_path(s.params)] if s.kind == "unit"
                     else [check_remote_path(str(c)) for c in s.params.get("creates", [])] if s.kind == "run" else [])
            existed = not already and any(target.stat(path) is not None for path in paths)
        except (StepError, TransportError, tarfile.TarError, OSError, ValueError, KeyError) as e:   # a dropped link while asking the host
            journal.add(run=run, step=s.id, state="failed", error=type(e).__name__, undone=False, receipt={})
            out.failed, out.why = s.id, _failure_why(e)
            return out
        if already:
            out.skipped.append(s.id)
            continue
        journal.add(run=run, step=s.id, state="started", kind=s.kind, params=dict(s.params), host=host, running=running,
                    existed=existed)
        starting(s)
        receipt: dict[str, Any] | None = None
        try:
            receipt = do(target, {**s.params, "_run": run})   # `_run` names this run's backups; it is never part of the plan hash
            if not check(target, s.params):
                raise StepError("check still fails after the step")
        except (StepError, TransportError, tarfile.TarError, OSError, ValueError, KeyError) as e:
            undone = False
            if receipt is not None:   # the step ran but did not take: put it back using its own receipt rather than leave it half done
                try:
                    if s.kind == "tree" and not receipt.get("created"):
                        undone = False
                    else:
                        KINDS[s.kind][2](target, s.params, receipt)
                        undone = True
                except (StepError, TransportError, OSError, ValueError, KeyError):
                    undone = False
            saved_receipt = receipt if receipt is not None else (e.receipt if isinstance(e, StepError) and e.receipt else {})
            journal.add(run=run, step=s.id, state="failed", error=type(e).__name__, undone=undone, receipt=saved_receipt)
            out.failed, out.why = s.id, _failure_why(e)
            return out
        journal.add(run=run, step=s.id, state="done", receipt=receipt)
        out.done.append(s.id)
    return out


def _code_changes(journal: Journal, run: str) -> dict[str, str | None]:
    """The components whose code ``run`` replaced (a tree that was there, an environment rebuilt over one), each with the commit
    it recorded as replaced, or None. A step that failed or was cut off counts: what it left behind is not known."""
    changed: dict[str, str | None] = {}
    started = {str(e.get("step", "")): e for e in journal.events if e.get("run") == run and e.get("state") == "started"}
    for sid, st in started.items():
        state, receipt = journal.state(run, sid), journal.receipt(run, sid)
        if state == "undone":
            continue
        kind, comp = st.get("kind"), sid.split("/", 1)[0]
        if kind == "tree" and (st.get("existed") or receipt.get("created") is False):
            changed[comp] = valid_commit(receipt.get("previous_commit")) or changed.get(comp)
        elif kind == "run" and (st.get("existed") or receipt.get("preexisting")) and not receipt.get("restore"):
            changed.setdefault(comp, None)
    return changed


def _unfinished(journal: Journal, run: str, steps: set[str]) -> bool:
    return any(journal.state(run, sid) in ("failed", "started") for sid in steps)


def changed_in_place(journal: Journal, run: str) -> dict[str, str | None]:
    """The components where undoing ``run`` cannot put the earlier installation back: it replaced their code, or it finished
    off an earlier run that did and then failed. Settings alone are undone from backups, and a fresh install is removed."""
    changed = _code_changes(journal, run)
    order = list(dict.fromkeys(str(e.get("run", "")) for e in journal.events))
    earlier = order[:order.index(run)][::-1] if run in order else []
    live = {sid.split("/", 1)[0] for sid in journal.steps_done(run) if journal.state(run, sid) != "undone"}
    for comp in live - changed.keys():
        for before in earlier:
            # Every step it logged, also one that failed at its check and so never "started": a run stops at its first failure,
            # whichever component that was, and leaves the rest undone.
            steps = {str(e.get("step", "")) for e in journal.events if e.get("run") == before}
            if not any(sid.split("/", 1)[0] == comp for sid in steps) and not _unfinished(journal, before, steps):
                continue
            if not _unfinished(journal, before, steps):
                break   # that run got to the end, so ``run`` is not a retry of anything older
            if comp in (found := _code_changes(journal, before)):
                changed[comp] = found[comp]
                break
    return changed


def installed_versions(journal: Journal, comp: str, *, host: str = "") -> list[tuple[str, str, str]]:
    """What runs put in ``comp``'s tree on this host, newest first: (commit, run, how that run ended). It says what happened
    and picks nothing: a commit from a run that failed or was rolled back is not one to go back to without looking."""
    found: list[tuple[str, str, str]] = []
    for e in journal.events:
        if e.get("state") != "started" or e.get("kind") != "tree" or str(e.get("step", "")).split("/", 1)[0] != comp:
            continue
        if host and e.get("host") and e["host"] != host:
            continue
        run = str(e.get("run", ""))
        commit = valid_commit((e.get("params") or {}).get("commit"))
        if commit is None:
            continue
        states = {sid: journal.state(run, sid) for sid in journal.steps_done(run)}
        failed = [sid for sid, state in states.items() if state in ("failed", "started")]
        outcome = ("rolled back" if states.get(str(e["step"])) == "undone"
                   else f"did not finish: {', '.join(failed)}" if failed else "finished")
        found.append((commit, run, outcome))
    return found[::-1]


def rollback(plan: Plan, target: Target, journal: Journal, run: str, *, host: str = "") -> tuple[list[str], list[str]]:
    """Undo, in reverse order, every step this run finished, using the kind and parameters RECORDED when it ran and its receipt (not
    the current site or manifests, which may have changed since). Refuses a host other than the one the run recorded. Returns
    (undone, needs_attention): a step that started but did not finish has no receipt, so it is listed for a person, not guessed at.
    `plan` is only used for runs recorded before the journal kept parameters."""
    undone: list[str] = []
    attention: list[str] = []
    by_id = {ps.step.id: ps.step for ps in plan.steps}
    for sid in reversed(journal.steps_done(run)):
        rec = journal.recorded(run, sid)
        if host and rec.get("host") and rec["host"] != host:
            raise StepError(f"run {run} was applied to host {rec['host']!r}, not {host!r}")
        state = journal.state(run, sid)
        if state in ("started", "failed"):
            attention.append(sid)
        if state != "done":
            continue
        kind = rec.get("kind") or (by_id[sid].kind if sid in by_id else None)
        params = rec.get("params") if rec.get("params") is not None else (by_id[sid].params if sid in by_id else None)
        if kind not in KINDS or params is None:
            attention.append(sid)
            continue
        _, _, undo = KINDS[kind]
        if kind == "run" and journal.receipt(run, sid).get("preexisting") and not journal.receipt(run, sid).get("restore"):
            attention.append(sid)   # not undone: some of what it declared existed before this run, so it is left for a person
            continue
        if kind == "tree" and not journal.receipt(run, sid).get("created"):
            attention.append(sid)   # not undone: the directory existed before this run, so it is left for a person
            continue
        undo(target, params, journal.receipt(run, sid))
        journal.add(run=run, step=sid, state="undone")
        undone.append(sid)
    for sid in journal.to_restart(run):   # a unit is undone before the files it reads: it has to read those again
        params = journal.recorded(run, sid)["params"]
        if journal.state(run, sid) != "undone" and file_check(target, {**params, "path": _unit_path(params), "mode": "0644"}):
            continue   # a step that was cut off left the new unit there: it is listed for a person, not started
        name = str(params["name"])
        reload, stop, start = ["systemctl", "daemon-reload"], ["systemctl", "stop", "--", name], ["systemctl", "start", "--", name]
        if any(target.run(argv).code != 0 for argv in (reload, stop, start)):   # reload: or systemd may still know the unit as it was changed
            attention.append(f"{name} does not start again")
        else:
            journal.add(run=run, step=f"{sid} restart", state="restarted")
    return undone, attention
