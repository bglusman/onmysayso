"""The household's settings on disk, and the only way to change them.

A folder holds ``household.json``, ``satellites/<device id>.toml``, ``policies/*.lua`` and ``secrets.env`` (keys). This app keeps its
own things in ``admin/``: names shown on the page, the history of changes, notes and backups.

Every change takes the same road: an action edits a ``Draft`` in memory, the draft is compared with what is there, the household's
own core is started once on a scratch copy of it, and only then are the files replaced, each in one step. What the core would
refuse to start with is never written.
"""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import re
import tempfile
import threading
import time
import tomllib
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from esphome_satellite.config import parse_config as parse_voice_device
from local_satellite.config import parse_config as parse_computer
from onmysayso_client.settings import ConfigError

from household_admin import words
from household_admin.classes import NOTHING
from household_admin.core import HouseholdBrain, HouseholdConfig, load_config
from household_admin.destinations import Destination, KeyBook, destinations, moved
from household_admin.files import ASIDE, FileError, clean, hide, hide_toml, inside, private_dir, put_aside, read_env, read_json, secret_values, set_toml, write_atomic

DEVICE_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,62}")
DECISION_KEYS = ("OPENCODE_GO_API_KEY", "OPENCODE_API_KEY")
SCRIPT_NAME = re.compile(r"[A-Za-z0-9_-]{1,60}(?:/[A-Za-z0-9_-]{1,60}){0,3}\.lua")
_NOTHING = NOTHING  # in the history: there was no value here
KEPT_CHANGES, KEPT_BACKUPS, KEPT_AUTO = 500, 200, 20


class Refused(ValueError):
    """A change that cannot be made. ``code`` is for a program, the text for a person."""

    def __init__(self, message: str, *, code: str = "refused", hint: str = "", status: int = 422) -> None:
        super().__init__(message)
        self.code, self.hint, self.status = code, hint, status


def not_found(what: str) -> Refused:
    return Refused(f"There is no {what}.", code="not_found", status=404)


@dataclass
class Draft:
    """The settings, to be changed in memory. ``policies`` are the scripts in use as they stand on disk, ``new_policies`` script files
    that do not exist yet: a script that is there is never written over. ``whole``: everything is replaced at once."""

    household: dict[str, Any]
    satellites: dict[str, str]
    labels: dict[str, Any]
    policies: dict[str, str] = field(default_factory=dict)
    new_policies: dict[str, str] = field(default_factory=dict)
    whole: bool = False

    def device(self, device_id: str) -> dict[str, Any]:
        for d in self.household.get("devices", []):
            if isinstance(d, dict) and d.get("device_id") == device_id:
                return d
        raise not_found("satellite of that name")

    def satellite(self, device_id: str) -> dict[str, Any]:
        """The satellite's own settings, {} when this folder has none for it."""
        text = self.satellites.get(device_id)
        return tomllib.loads(text) if text is not None else {}

    def set_satellite(self, device_id: str, changes: Mapping[tuple[str, str], Any]) -> None:
        if device_id not in self.satellites:
            raise Refused("The settings file of this satellite is not in this folder, so this can only be changed on the satellite "
                          "itself.", hint=f"Copy it to satellites/{device_id}.toml to change it here.")
        self.satellites[device_id] = set_toml(self.satellites[device_id], changes)

    def add_script(self, name: str, source: str) -> str:
        """Keep a script beside those that are there, and give the name to use it by."""
        if self.policies.get(name) != source:
            name = f"{re.sub(r'-[0-9a-f]{8}$', '', name.removesuffix('.lua'))}-{hashlib.sha256(source.encode()).hexdigest()[:8]}.lua"
            self.new_policies[name] = source
        return name

    def scripts(self) -> dict[str, str]:
        """The scripts that the settings name, with their text."""
        decisions = (self.household.get("policy") or {}).get("decisions") if isinstance(self.household.get("policy"), dict) else None
        names = [e.get("file") for e in decisions.values() if isinstance(e, dict)] if isinstance(decisions, dict) else []
        there = {**self.policies, **self.new_policies}
        return {n: there[n] for n in names if isinstance(n, str) and n in there}

    def label(self, device_id: str) -> dict[str, Any]:
        return self.labels.setdefault("satellites", {}).setdefault(device_id, {})


@dataclass(frozen=True)
class Current:
    """What is on disk now. ``cfg`` is None when the core would not accept it, and ``problem`` says why."""

    draft: Draft
    cfg: HouseholdConfig | None
    problem: str
    revision: str
    unseen_keys: tuple[str, ...]  # keys the settings name and this app cannot see


@dataclass(frozen=True)
class Preview:
    """What a change would do, before it is done."""

    id: str
    action: str
    title: str
    changes: list[dict[str, Any]]
    widens: list[str]
    restart: dict[str, Any]
    warnings: list[str]
    owner: tuple[str, ...] = ()  # settings in it that only the owner may change
    agree: tuple[Destination, ...] = ()  # where a key goes from now on, when the owner says yes

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "action": self.action, "title": self.title, "changes": self.changes, "widens": self.widens,
                "needs_confirmation": bool(self.widens), "restart": self.restart, "warnings": self.warnings,
                "nothing": not self.changes}


def satellite_config(raw: dict[str, Any]) -> Any:
    """Read by the satellite program's own parser: a voice device has a ``host``, a computer has a microphone."""
    device = raw.get("device")
    return (parse_voice_device if isinstance(device, dict) and "host" in device else parse_computer)(raw)


# ------------------------------------------------------------------ comparing

def _keyed(value: Any, key: str = "") -> Any:
    """Lists of devices and servers as mappings by name, so that a change of one is not a change of all."""
    if isinstance(value, dict):
        return {k: _keyed(v, k) for k, v in value.items()}
    if key in ("devices", "servers") and isinstance(value, list) and all(isinstance(v, dict) for v in value):
        named = {str(v.get("device_id") or v.get("name")): _keyed(v) for v in value}
        return named if len(named) == len(value) else value
    return value


def compare(old: Any, new: Any, path: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    """The differences, each as path, before and after. A thing that comes or goes as a whole is one difference."""
    if isinstance(old, dict) and isinstance(new, dict) and old != _NOTHING and new != _NOTHING:
        out: list[dict[str, Any]] = []
        for k in dict.fromkeys((*old, *new)):
            out += compare(old.get(k, _NOTHING), new.get(k, _NOTHING), (*path, k))
        return out
    return [] if old == new else [{"path": list(path), "before": old, "after": new}]


def _put(doc: dict[str, Any], path: list[str], value: Any) -> None:
    """Set one value of the document as it is written on disk, where devices and servers are lists."""
    at: Any = doc
    for i, part in enumerate(path):
        last = i == len(path) - 1
        if isinstance(at, list):
            name = "device_id" if path[i - 1] == "devices" else "name"
            found = next((n for n, v in enumerate(at) if v.get(name) == part), None)
            if not last:
                if found is None:
                    raise KeyError(part)
                at = at[found]
            elif value == _NOTHING:
                if found is not None:
                    at.pop(found)
            elif found is None:
                at.append(deepcopy(value))
            else:
                at[found] = deepcopy(value)
        elif last:
            if value == _NOTHING:
                at.pop(part, None)
            else:
                at[part] = deepcopy(value)
        else:
            at = at.setdefault(part, {})


def _env_names(value: Any, key: str = "") -> set[str]:
    if isinstance(value, dict):
        if key == "env_from":
            return {str(v) for v in value.values()}
        return set().union(*(_env_names(v, k) for k, v in value.items())) if value else set()
    if isinstance(value, list):
        return set().union(*(_env_names(v) for v in value)) if value else set()
    return {value} if key.endswith("_env") and isinstance(value, str) and value else set()


def _hosted_choice(household: dict[str, Any]) -> bool:
    decisions = household.get("decisions")
    return (isinstance(decisions, dict) and decisions.get("router") == "gemini-decision-2") or household.get("questions_judge") == "gemini-decision-2"


class Workspace:
    """One household folder. Writes are one at a time."""

    def __init__(self, root: Path, *, environ: Mapping[str, str] | None = None, clock: Callable[[], float] = time.time) -> None:
        self.root = root.expanduser().resolve()
        self.satellite_dir = self.root / "satellites"
        if not self.household_path.is_file():
            raise Refused(f"There is no household.json in {self.root}.", code="no_settings",
                          hint="Copy the one that your core uses into that folder first, or run: sudo onmysayso-admin-apply --refresh-page. To only look around: household-admin --demo")
        self.admin = private_dir(self.root / "admin")
        self.history_dir = private_dir(self.admin / "history")
        self._environ = os.environ if environ is None else environ
        self._clock = clock
        self.lock = threading.RLock()
        self._depth, self._lock_file = 0, -1
        self._seen: Current | None = None
        self.keys = KeyBook(self.admin / "keys.json")
        with self.exclusive():
            self.keys.start(self.destinations(self._household_or_empty(), {}))

    # The household's own two files may be links to where the core reads them: then the file behind the link is changed.
    @property
    def household_path(self) -> Path:
        return (self.root / "household.json").resolve()

    @property
    def secrets_path(self) -> Path:
        return (self.root / "secrets.env").resolve()

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        """One writer at a time, also when a second program (the MCP server over stdio) works on the same folder."""
        with self.lock:
            if self._depth == 0:
                self._lock_file = os.open(self.admin / "lock", os.O_CREAT | os.O_RDWR, 0o600)
                fcntl.flock(self._lock_file, fcntl.LOCK_EX)
            self._depth += 1
            try:
                if self._depth == 1:
                    self._recover()
                yield
            finally:
                self._depth -= 1
                if self._depth == 0:
                    os.close(self._lock_file)  # closing gives the lock back

    # -------------------------------------------------------------- reading

    def environ(self) -> dict[str, str]:
        return {**self._environ, **read_env(self.secrets_path)}

    def read(self) -> Draft:
        text = self.household_path.read_text(encoding="utf-8")
        try:
            household = json.loads(text)
        except json.JSONDecodeError as exc:
            raise Refused(f"household.json is not valid: line {exc.lineno}, {exc.msg}.", code="broken_settings", status=409) from None
        if not isinstance(household, dict):
            raise Refused("household.json must hold an object.", code="broken_settings", status=409)
        satellites = {p.stem: p.read_text(encoding="utf-8") for p in sorted(self.satellite_dir.glob("*.toml"))} if self.satellite_dir.is_dir() else {}
        draft = Draft(household, satellites, words.sound_labels(self._json("labels.json", {})))
        draft.policies = self.policy_sources(draft)
        return draft

    def destinations(self, household: dict[str, Any], satellites: Mapping[str, str]) -> list[Destination]:
        """Where words, sound and keys go with these settings."""
        env, raw = self.environ(), {}
        for name, text in satellites.items():
            try:
                raw[name] = tomllib.loads(text)
            except tomllib.TOMLDecodeError:
                continue
        return destinations(household, raw, decision_key=next((k for k in DECISION_KEYS if env.get(k)), DECISION_KEYS[0]))

    def _json(self, name: str, default: Any) -> Any:
        return read_json(self.admin / name, default)

    def put_aside(self) -> list[str]:
        """Files of this app that were damaged. They stay until somebody looks at them."""
        return sorted(str(p.relative_to(self.admin)) for p in self.admin.rglob(f"*{ASIDE}*"))

    def _write_json(self, name: str, value: Any) -> None:
        write_atomic(self.admin / name, json.dumps(value, ensure_ascii=False, indent=1), mode=0o600)

    def revision(self, draft: Draft) -> str:
        doc = json.dumps([draft.household, draft.satellites, draft.labels, draft.scripts(), sorted(read_env(self.secrets_path))], sort_keys=True)
        return hashlib.sha256(doc.encode()).hexdigest()[:16]

    def current(self) -> Current:
        """The settings as they are, checked. Kept until a file changes."""
        with self.exclusive():
            draft = self.read()
            revision = self.revision(draft)
            if self._seen is None or self._seen.revision != revision:
                unseen: list[str] = []
                try:
                    cfg, problem = self.check(draft, before=draft, unseen=unseen), ""
                except Refused as exc:
                    cfg, problem = None, str(exc)
                self._seen = Current(draft, cfg, problem, revision, tuple(unseen))
            return replace(self._seen, draft=deepcopy(self._seen.draft))

    def config(self) -> HouseholdConfig:
        now = self.current()
        if now.cfg is None:
            raise Refused(f"The settings need repair. {now.problem}", code="broken_settings",
                          hint="Open Settings to repair them, or undo the last change under History.", status=409)
        return now.cfg

    def secrets(self, draft: Draft | None = None) -> set[str]:
        """Every secret that is known here, so that no answer can repeat one."""
        found = {v for v in read_env(self.secrets_path).values() if len(v) >= 6}
        names = _env_names(draft.household if draft else self._household_or_empty()) | set(DECISION_KEYS)
        found |= {v for n in names if len(v := self._environ.get(n, "")) >= 6}
        return found | secret_values(draft.household if draft else self._household_or_empty())

    def _household_or_empty(self) -> dict[str, Any]:
        try:
            value = json.loads(self.household_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    # -------------------------------------------------------------- checking

    def check(self, draft: Draft, *, before: Draft, unseen: list[str] | None = None) -> HouseholdConfig:
        """Start the real core once on a scratch copy of ``draft``. It connects to nothing. ``Refused`` says what it did not accept.

        A key that the settings already named and that this app cannot see may well be known to the running core, so it does not
        stand in the way; a key that is named for the first time has to be there."""
        env = self.environ()
        known = _env_names(before.household)
        missing = {n for n in _env_names(draft.household) if not env.get(n, "").strip()}
        for name in sorted(missing & known):
            env[name] = "not-visible-here"
        no_decision_key = _hosted_choice(draft.household) and not any(env.get(k) for k in DECISION_KEYS)
        if no_decision_key and not _hosted_choice(before.household):
            raise Refused("The hosted decision model needs a key first.", code="key_missing",
                          hint=f"Set {DECISION_KEYS[0]} under Models and services.")
        if unseen is not None:
            unseen += sorted(missing & known) + ([DECISION_KEYS[0]] if no_decision_key else [])
        with tempfile.TemporaryDirectory(prefix="onmysayso-check-") as tmp:
            staged = Path(tmp)
            try:
                doc = self._stage(draft, staged)
                write_atomic(staged / "household.json", json.dumps(doc))
                cfg = load_config(staged / "household.json", environ=env)
                self._start_once(replace(cfg, state_dir=staged / "state", memory=None,
                                         questions_judge="local" if cfg.questions_judge != "local" else cfg.questions_judge))
                self._check_memory(cfg)
            except Refused:
                raise
            except (OSError, ValueError, TypeError, SyntaxError) as exc:
                raise Refused(f"The assistant would not start with this: {self._plain(exc, draft, staged)}", code="settings_refused") from None
        self._check_satellites(draft, before)
        return replace(cfg, policy=replace(cfg.policy, dir=self._policy_dir(draft)))

    def _plain(self, exc: Exception, draft: Draft, staged: Path) -> str:
        text = str(exc).replace(str(staged.resolve()), str(self.root)).replace(str(staged), str(self.root))
        return clean(text or type(exc).__name__, self.secrets(draft))

    def _policy_dir(self, draft: Draft) -> Path | None:
        policy = draft.household.get("policy")
        raw = policy.get("dir") if isinstance(policy, dict) else None
        if not isinstance(raw, str) or not raw.strip():
            return None
        path = Path(raw.strip()).expanduser()
        return path if path.is_absolute() else self.root / path

    def policy_folder(self, policy: Any) -> Path | None:
        """The folder of the scripts, when it is a real one inside this household's folder."""
        raw = policy.get("dir") if isinstance(policy, dict) else None
        if not isinstance(raw, str) or not raw.strip():
            return None
        try:
            return inside(self.root, str(Path(raw.strip())) if not Path(raw).is_absolute() else str(Path(raw).relative_to(self.root)))
        except (FileError, ValueError):
            return None

    def _stage(self, draft: Draft, staged: Path) -> dict[str, Any]:
        """The household document for the scratch copy: its scripts are copied beside it, with the new ones."""
        doc = deepcopy(draft.household)
        folder = self._policy_dir(draft)
        if folder is None:
            return doc
        scripts = staged / "policies"
        scripts.mkdir()
        if not folder.is_dir() and not draft.new_policies:
            return doc  # the core's own error says it best
        for entry in (doc["policy"].get("decisions") or {}).values():
            name = entry.get("file") if isinstance(entry, dict) else None
            if not isinstance(name, str) or not (scripts / name).resolve().is_relative_to(scripts.resolve()):
                continue
            source = draft.new_policies.get(name, draft.policies.get(name))
            if source is None and (folder / name).is_file():
                source = (folder / name).read_text(encoding="utf-8")
            if source is not None:
                (scripts / name).parent.mkdir(parents=True, exist_ok=True)
                (scripts / name).write_text(source, encoding="utf-8")
        doc["policy"]["dir"] = str(scripts)
        return doc

    @staticmethod
    def _start_once(cfg: HouseholdConfig) -> None:
        hosted = object() if cfg.decisions.router == "gemini-decision-2" else None
        brain = HouseholdBrain(cfg, decision_client=hosted)
        asyncio.run(brain.shutdown())

    @staticmethod
    def _check_memory(cfg: HouseholdConfig) -> None:
        if cfg.memory is not None:
            for path in (cfg.memory.zones_path, cfg.memory.people_path):
                if not path.expanduser().is_file():
                    raise Refused(f"The memory settings name {path}, and there is no such file here.", code="settings_refused")

    def _check_satellites(self, draft: Draft, before: Draft) -> None:
        for device_id, text in draft.satellites.items():
            if text == before.satellites.get(device_id) and draft.household == before.household:
                continue
            old_ok = self.satellite_problem(before, device_id) == ""
            problem = self.satellite_problem(draft, device_id)
            if problem and (old_ok or text != before.satellites.get(device_id)):
                raise Refused(f"The satellite “{words.satellite_name(draft.labels, device_id)}” would not start with this: {problem}",
                              code="satellite_refused")

    @staticmethod
    def satellite_problem(draft: Draft, device_id: str) -> str:
        """Why this satellite would not work with these settings; "" when it would."""
        if device_id not in draft.satellites:
            return "its settings are not in this folder"
        try:
            cfg = satellite_config(tomllib.loads(draft.satellites[device_id]))
        except tomllib.TOMLDecodeError as exc:
            return f"the file is not valid TOML ({exc})"
        except ConfigError as exc:
            return str(exc).removeprefix("invalid satellite configuration:").replace("\n  - ", "; ").strip("; \n")
        entry = next((d for d in draft.household.get("devices", []) if isinstance(d, dict) and d.get("device_id") == cfg.core.device_id), None)
        if entry is None:
            return f"the household knows no device called {cfg.core.device_id}"
        accounts = set(entry.get("attested_accounts") or {})
        used = {cfg.account} if cfg.people is None else {cfg.people.unknown, *cfg.people.accounts.values(), *cfg.people.newcomers.values()}
        if gone := sorted(used - accounts):
            return f"it speaks for {', '.join(gone)}, which the household does not list for it"
        return ""

    # -------------------------------------------------------------- changing

    def preview(self, action: str, args: Mapping[str, Any], edit: Callable[[Draft], str]) -> tuple[Preview, Draft, Current]:
        """Work a change out without making it. ``edit`` changes the draft and says in a few words what it did."""
        with self.exclusive():
            now = self.current()
            draft = deepcopy(now.draft)
            try:
                title = edit(draft)
            except FileError as exc:
                raise Refused(str(exc)) from None
            ops = self._differences(now.draft, draft)
            unseen: list[str] = []
            cfg = self.check(draft, before=now.draft, unseen=unseen) if any(o["file"] != "labels" for o in ops) else now.cfg
            widens = words.widens(now, draft, cfg) if cfg is not None else []
            more, owner, plain = words.classed(now.draft, draft)
            agree = self._check_keys(now.draft, draft)
            widens = list(dict.fromkeys([*widens, *words.moved_words(moved(*self._ways(now.draft, draft)), agree, widens), *more])) or plain
            restart = {"core": any(o["file"] == "household" for o in ops),
                       "satellites": sorted({o["satellite"] for o in ops if o["file"] == "satellite" and o["after"] != _NOTHING})}
            warnings = [f"This app cannot see the key {n}. The core must have it." for n in unseen if n not in now.unseen_keys]
            digest = hashlib.sha256(json.dumps([now.revision, action, args], sort_keys=True, default=str).encode()).hexdigest()[:24]
            preview = Preview(digest, action, title, self._shown(ops, now.draft, draft), widens, restart, warnings, owner=tuple(owner), agree=tuple(agree))
            return preview, draft, now

    def _ways(self, *drafts: Draft) -> list[list[Destination]]:
        return [self.destinations(d.household, d.satellites) for d in drafts]

    def _check_keys(self, before: Draft, after: Draft) -> list[Destination]:
        """Where a key would go that it did not go before, or that the owner never agreed to. A key of one service is refused for another."""
        old, new = self._ways(before, after)
        there = {(k, d.service, d.to) for d in old for k in d.keys}
        out = []
        for d in new:
            fresh = [k for k in d.keys if (k, d.service, d.to) not in there]
            for key in fresh:
                kinds = self.keys.owner_of(key)
                if kinds and d.kind not in kinds:
                    raise Refused(f"The key {key} belongs to {words.service_words(kinds)}. It is not sent to {d.title}.", code="other_key",
                                  hint=f"Type a key for {d.title} under Keys, with a name of its own.")
            if fresh and not all(self.keys.allowed(k, d) for k in fresh):
                out.append(d)
        return out

    def _shown(self, ops: list[dict[str, Any]], before: Draft, after: Draft) -> list[dict[str, Any]]:
        out = words.together([c for o in ops for c in words.changes(o, before, after)])
        return clean(out, self.secrets(before) | self.secrets(after))

    @staticmethod
    def _differences(old: Draft, new: Draft) -> list[dict[str, Any]]:
        ops = [{"file": "household", **o} for o in compare(_keyed(old.household), _keyed(new.household))]
        ops += [{"file": "labels", **o} for o in compare(old.labels, new.labels)]
        for name in dict.fromkeys((*old.satellites, *new.satellites)):
            a, b = old.satellites.get(name, _NOTHING), new.satellites.get(name, _NOTHING)
            if a != b:
                ops.append({"file": "satellite", "satellite": name, "path": [name], "before": a, "after": b, "whole": new.whole})
        was, will = old.scripts(), new.scripts()
        for name in dict.fromkeys((*was, *will)):
            if was.get(name) != will.get(name):
                ops.append({"file": "policy", "path": [name], "before": was.get(name, _NOTHING), "after": will.get(name, _NOTHING)})
        return ops

    def apply(self, preview: Preview, draft: Draft, now: Current, *, by: str, undoes: str = "") -> dict[str, Any]:
        """Write a change that was worked out by ``preview``, if nothing changed since."""
        with self.exclusive():
            if self.revision(self.read()) != now.revision:
                raise Refused("The settings were changed in the meantime. Look at the change again.", code="changed_meanwhile", status=409)
            ops = self._differences(now.draft, draft)
            if not ops:
                raise Refused("Nothing would change.", code="nothing")
            if draft.whole:
                self.backup(f"Before: {preview.title}", auto=True)
            entry = {"id": self._next_id(), "at": self._clock(), "by": by, "action": preview.action, "title": preview.title,
                     "changes": preview.changes, "widens": preview.widens, "restart": preview.restart, "ops": ops, "undoes": undoes,
                     "scripts": now.draft.scripts()}
            self._write(self._plan(now.draft, draft), entry, preview.agree)
            self._seen = None
            return self._public(entry)

    def _plan(self, old: Draft, new: Draft) -> list[tuple[Path, str | None, str | None]]:
        """The files to write, each with its text before and after. Scripts first, under names that are free; the household last."""
        out: list[tuple[Path, str | None, str | None]] = []
        if new.new_policies:
            folder = self._policy_dir(new) or self.root / "policies"
            for name, source in new.new_policies.items():
                try:
                    path = inside(self.root, str(folder.relative_to(self.root) / name))
                except (ValueError, FileError):
                    raise Refused("The scripts of this household are kept outside its folder, so none is written from here.", hint="Put the script there yourself, or set policy.dir to policies.") from None
                there = path.read_text(encoding="utf-8") if path.exists() else None
                if there is not None and there != source:
                    raise Refused(f"There is another script called {name} already. It is not written over.")
                out.append((path, there, source))
        for name in dict.fromkeys((*old.satellites, *new.satellites)):
            if old.satellites.get(name) == new.satellites.get(name):
                continue
            if not DEVICE_ID.fullmatch(name):
                raise Refused("A satellite has a name that cannot be a file name.", code="bad_input", status=400)
            out.append((inside(self.root, f"satellites/{name}.toml"), old.satellites.get(name), new.satellites.get(name)))
        if old.labels != new.labels:
            labels = self.admin / "labels.json"
            out.append((labels, labels.read_text(encoding="utf-8") if labels.exists() else None, json.dumps(new.labels, ensure_ascii=False, indent=1)))
        if old.household != new.household:
            out.append((self.household_path, self.household_path.read_text(encoding="utf-8"), json.dumps(new.household, ensure_ascii=False, indent=2) + "\n"))
        return [o for o in out if o[1] != o[2]]

    @staticmethod
    def _put_file(path: Path, text: str | None) -> None:
        if text is None:
            path.unlink(missing_ok=True)
        else:
            write_atomic(path, text)

    def _write(self, plan: list[tuple[Path, str | None, str | None]], entry: dict[str, Any], agree: tuple[Destination, ...]) -> None:
        """Several files as one change. What is going to be written stands in a journal first, so that a program that is killed in the
        middle leaves something to finish or to take back (``_recover``). A failure puts back what was written."""
        journal = self.admin / "journal.json"
        write_atomic(journal, json.dumps({"entry": entry, "files": [[str(p), a, b] for p, a, b in plan]}, ensure_ascii=False), mode=0o600)
        done: list[tuple[Path, str | None]] = []
        try:
            for path, before, after in plan:
                self._put_file(path, after)
                done.append((path, before))
        except (OSError, FileError) as exc:
            for path, before in reversed(done):
                self._put_file(path, before)  # when even this fails, the journal stays, and the next start takes it back
            journal.unlink(missing_ok=True)
            raise Refused(f"The files could not be written ({type(exc).__name__}). Nothing was changed.", code="not_written", status=500) from exc
        self.keys.agree(agree)
        self._note_deleted_files(plan)
        self._finish(entry)
        journal.unlink(missing_ok=True)

    def _note_deleted_files(self, plan: list[tuple[Path, str | None, str | None]]) -> None:
        sat_changes = [(p, before, after) for p, before, after in plan if p.parent == self.satellite_dir and p.suffix == ".toml"]
        if not sat_changes:
            return
        path = self.admin / "deleted-files.json"
        data = read_json(path, {})
        sats = dict(data.get("satellites") or {}) if isinstance(data.get("satellites"), dict) else {}
        for p, before, after in sat_changes:
            if after is None and before is not None:
                sats[p.name] = hashlib.sha256(before.encode("utf-8")).hexdigest()
            elif after is not None:
                sats.pop(p.name, None)
        write_atomic(path, json.dumps({**data, "satellites": sats}, indent=1) + "\n", mode=0o600)

    def _finish(self, entry: dict[str, Any]) -> None:
        if not (self.history_dir / f"{entry['id']}.json").exists():
            self._record(entry)
            self._wait_for_restart(entry["restart"])
        if entry.get("undoes"):
            self._mark(entry["undoes"], undone_by=entry["id"])

    def _recover(self) -> None:
        """After a program was killed in the middle of a change. It is never the reason that nothing opens: what can be neither finished
        nor taken back is put aside, and ``settings.checks`` says so."""
        journal = self.admin / "journal.json"
        if not journal.exists():
            return
        try:
            self._finish_or_take_back(journal)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:  # Refused and FileError are ValueErrors
            put_aside(journal, exc)

    def _finish_or_take_back(self, journal: Path) -> None:
        """Finish it when its last file was written, else take it back. A file that somebody changed since is left alone."""
        data = json.loads(journal.read_text(encoding="utf-8"))
        files, entry = [(Path(p), a, b) for p, a, b in data["files"]], data["entry"]

        def now(path: Path) -> str | None:
            return path.read_text(encoding="utf-8") if path.exists() else None
        finish = bool(files) and now(files[-1][0]) == files[-1][2]
        for path, before, after in files:
            if now(path) == (before if finish else after):
                self._put_file(path, after if finish else before)
        if finish:
            self._finish(entry)
        else:
            self._record({**entry, "id": self._next_id(), "title": f"Interrupted, and taken back: {entry['title']}", "changes": [], "widens": [], "ops": [], "undoes": "",
                          "restart": {"core": False, "satellites": []}})
        journal.unlink(missing_ok=True)

    # -------------------------------------------------------------- history

    def pulse(self) -> str:
        """Changes whenever anything here does, also from another program. Cheap enough to ask once a second."""
        stamps = []
        for path in (self.household_path, self.secrets_path, self.satellite_dir, *sorted(self.satellite_dir.glob("*.toml")),
                     *sorted((self.root / "policies").rglob("*.lua")), self.history_dir, self.admin / "restart.json", self.admin / "notes.json"):
            try:
                stamps.append(path.stat().st_mtime_ns)
            except OSError:
                stamps.append(0)
        return hashlib.sha256(repr(stamps).encode()).hexdigest()[:12]

    def _entries(self) -> list[Path]:
        return sorted(self.history_dir.glob("[0-9]*.json"), reverse=True)

    def _next_id(self) -> str:
        newest = self._entries()
        return f"{int(newest[0].stem) + 1 if newest else 1:06d}"

    def _record(self, entry: dict[str, Any]) -> None:
        write_atomic(self.history_dir / f"{entry['id']}.json", json.dumps(entry, ensure_ascii=False), mode=0o600)
        for old in self._entries()[KEPT_CHANGES:]:
            if old.stem != entry.get("undoes"):  # it still has to be marked as undone
                old.unlink(missing_ok=True)

    def _mark(self, change_id: str, **more: Any) -> None:
        if not (self.history_dir / f"{change_id}.json").is_file():
            return  # so old that it is no longer kept
        write_atomic(self.history_dir / f"{change_id}.json", json.dumps({**self._entry(change_id), **more}, ensure_ascii=False), mode=0o600)

    def _entry(self, change_id: str) -> dict[str, Any]:
        path = self.history_dir / f"{change_id}.json"
        if not re.fullmatch(r"\d{6,9}", change_id) or not path.is_file():
            raise not_found("such change")
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _public(entry: dict[str, Any]) -> dict[str, Any]:
        """Without the raw values: those may hold a digest or a key."""
        return {**{k: entry[k] for k in ("id", "at", "by", "action", "title", "changes", "widens", "restart")},
                "undoes": entry.get("undoes", ""), "undone_by": entry.get("undone_by", ""), "can_undo": bool(entry["ops"]) and not entry.get("undone_by")}

    def history(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.exclusive():
            found = (read_json(p, {}) for p in self._entries()[:limit])
            return [self._public(e) for e in found if e]

    def note_change(self, action: str, title: str, *, by: str, restart: dict[str, Any] | None = None, widens: tuple[str, ...] = ()) -> None:
        """Something that cannot be undone and holds no values, such as a new key."""
        with self.exclusive():
            need = restart or {"core": False, "satellites": []}
            self._record({"id": self._next_id(), "at": self._clock(), "by": by, "action": action, "title": title, "changes": [],
                          "widens": list(widens), "restart": need, "ops": []})
            self._wait_for_restart(need)
            self._seen = None

    def action_of(self, change_id: str) -> list[str]:
        """The operations behind a change, back through every undoing of an undoing: undoing one needs the right to do them. "" stands for
        one that is no longer kept, which only the owner may bring back."""
        out, at = [], change_id
        while at and len(out) < 50:
            if out and not (self.history_dir / f"{at}.json").is_file():
                return [*out, ""]
            entry = self._entry(at)
            out.append(entry["action"])
            at = entry.get("undoes", "")
        return out

    def undo(self, change_id: str) -> Callable[[Draft], str]:
        """The way back for one change, also when others came after it, as long as they did not touch the same settings."""
        entry = self._entry(change_id)
        if not entry["ops"]:
            raise Refused("This cannot be undone: a key is never kept in the history.", code="cannot_undo")
        if entry.get("undone_by"):
            raise Refused("This was undone already.", code="cannot_undo")

        def edit(draft: Draft) -> str:
            later = Refused("Something newer changed the same setting. Undo that first.", code="changed_since", status=409)
            for op in entry["ops"]:
                if op["file"] == "policy":
                    continue  # a script is never written over: the household points to the one it used, below
                if op["file"] == "satellite":
                    if draft.satellites.get(op["satellite"], _NOTHING) != op["after"]:
                        raise later
                    if op["before"] == _NOTHING:
                        draft.satellites.pop(op["satellite"], None)
                    else:
                        draft.satellites[op["satellite"]] = op["before"]
                    continue
                doc = draft.household if op["file"] == "household" else draft.labels
                at: Any = _keyed(doc)
                for part in op["path"]:
                    at = at.get(part, _NOTHING) if isinstance(at, dict) else _NOTHING
                if at != op["after"]:
                    raise later
                _put(doc, op["path"], self._unkeyed(op["before"], op["path"]))
            draft.policies = self.policy_sources(draft)
            for spec in ((draft.household.get("policy") or {}).get("decisions") or {}).values():
                was = entry.get("scripts", {}).get(spec.get("file"))
                if was is not None:  # exactly the script of then, also when its file was changed or removed since
                    spec["file"] = draft.add_script(spec["file"], was)
            draft.whole = entry["action"] in ("settings.restore", "settings.import")
            return f"Undo: {entry['title']}"
        return edit

    @staticmethod
    def _unkeyed(value: Any, path: list[str]) -> Any:
        """``_keyed`` turned back, for a value that holds the whole list."""
        if value != _NOTHING and isinstance(value, dict):
            if path[-1:] in (["devices"], ["servers"]):
                return list(value.values())
            return {k: Workspace._unkeyed(v, [*path, k]) for k, v in value.items()}
        return value

    # -------------------------------------------------------------- restarts

    def _wait_for_restart(self, need: dict[str, Any]) -> None:
        waiting = self._json("restart.json", {"core": None, "satellites": {}})
        if need["core"]:
            waiting["core"] = waiting["core"] or self._clock()
        for name in need["satellites"]:
            waiting["satellites"].setdefault(name, self._clock())
        self._write_json("restart.json", waiting)

    def waiting(self) -> dict[str, Any]:
        """What has to be restarted before the changes count."""
        return self._json("restart.json", {"core": None, "satellites": {}})

    def restarted(self, *, core: bool, satellites: list[str]) -> dict[str, Any]:
        with self.exclusive():
            waiting = self.waiting()
            if core:
                waiting["core"] = None
            for name in satellites:
                waiting["satellites"].pop(name, None)
            self._write_json("restart.json", waiting)
            return waiting

    # -------------------------------------------------------------- notes and backups

    def notes(self) -> dict[str, dict[str, Any]]:
        """What people said was wrong, by request. A note holds what was typed, and never what was heard."""
        return self._json("notes.json", {})

    def set_note(self, request_id: str, text: str | None) -> None:
        with self.exclusive():
            notes = self.notes()
            if text is None:
                notes.pop(request_id, None)
            else:
                notes[request_id] = {"at": self._clock(), "text": text}
            self._write_json("notes.json", notes)

    def policy_sources(self, draft: Draft) -> dict[str, str]:
        folder = self._policy_dir(draft)
        policy = draft.household.get("policy")
        decisions = policy.get("decisions") if isinstance(policy, dict) else None
        out: dict[str, str] = {}
        for entry in decisions.values() if isinstance(decisions, dict) else ():
            name = entry.get("file") if isinstance(entry, dict) else None
            if folder and isinstance(name, str) and (folder / name).resolve().is_relative_to(folder.resolve()) and (folder / name).is_file():
                out[name] = (folder / name).read_text(encoding="utf-8")
        return out

    def export(self, draft: Draft | None = None, *, hidden: bool = True) -> dict[str, Any]:
        """Settings, satellites and scripts as one document. ``hidden``: without anything secret, to be taken away."""
        d = draft or self.read()
        return {"kind": "onmysayso-settings", "version": 1, "made": self._clock(), "household": hide(d.household) if hidden else d.household,
                "satellites": {n: hide_toml(t) for n, t in d.satellites.items()} if hidden else d.satellites, "labels": d.labels, "policies": clean(self.policy_sources(d), self.secrets(d)) if hidden else self.policy_sources(d)}

    def backup(self, name: str = "", *, auto: bool = False) -> dict[str, Any]:
        """A full copy, kept in this folder and readable by this user only. The keys themselves stay in secrets.env. ``auto``: made by this
        program before it replaces everything; of those only the last few are kept, so that they never stand in the way."""
        with self.exclusive():
            folder = private_dir(self.admin / "backups")
            if auto:
                mine = [p for p in sorted(folder.glob("*.json")) if read_json(p, {}).get("auto")]
                for old in mine[:max(0, len(mine) - KEPT_AUTO + 1)]:
                    old.unlink()
            elif len(list(folder.glob("*.json"))) >= KEPT_BACKUPS:
                raise Refused(f"There are {KEPT_BACKUPS} backups already. Delete some from admin/backups first.")
            stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(self._clock()))
            backup_id = stamp
            for n in range(2, 100):
                if not (folder / f"{backup_id}.json").exists():
                    break
                backup_id = f"{stamp}-{n}"
            write_atomic(folder / f"{backup_id}.json", json.dumps({**self.export(hidden=False), "name": name, "auto": auto}, ensure_ascii=False), mode=0o600)
        return {"id": backup_id, "at": self._clock(), "name": name}

    def backups(self) -> list[dict[str, Any]]:
        out = []
        for path in sorted((self.admin / "backups").glob("*.json"), reverse=True):
            if not (data := read_json(path, {})):
                continue
            out.append({"id": path.stem, "at": data["made"], "name": data.get("name", ""), "size": path.stat().st_size})
        return out

    def load_backup(self, backup_id: str) -> dict[str, Any]:
        path = self.admin / "backups" / f"{backup_id}.json"
        if not re.fullmatch(r"[0-9-]{15,20}", backup_id) or not path.is_file():
            raise not_found("such backup")
        return json.loads(path.read_text(encoding="utf-8"))
