"""Files on disk: atomic writes, small edits of TOML that keep its comments, the file with keys, and hiding secrets."""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import tomllib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

HIDDEN = "••• hidden •••"
log = logging.getLogger(__name__)
_SECRET_KEYS = re.compile(r"(?:^|_)(?:api_?key|apikey|key|token|secret|password|passwd|client_id|token_sha256|authorization)$", re.I)
_SECRET_ARG = re.compile(r"key|token|secret|passw|auth|credential|bearer", re.I)
_ENV_NAME = re.compile(r"[A-Z][A-Z0-9_]{1,63}")
_ENV_VALUE = re.compile(r"[!-~]{4,4096}")
FORBIDDEN_ENV_EXACT = frozenset({
    "PATH", "IFS", "ENV", "BASH_ENV", "CDPATH", "SHELL", "HOME", "USER", "LOGNAME",
    "TMPDIR", "TEMP", "TMP", "TERM", "LANG", "TZ",
    "NOTIFY_SOCKET", "CREDENTIALS_DIRECTORY", "CORE_DEVICE_TOKEN",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "HOSTALIASES", "LOCALDOMAIN", "RES_OPTIONS", "NLSPATH", "GCONV_PATH",
})
FORBIDDEN_ENV_PREFIXES = (
    "LD_", "PYTHON", "LC_", "XDG_", "GCONV_", "GLIBC_", "OPENSSL_", "SSL_",
    "NODE_", "PERL", "RUBY", "JAVA_", "SYSTEMD_", "ONMYSAYSO_ADMIN_", "BASH_FUNC_",
    "GIT_", "CURL_", "REQUESTS_", "LUA_", "LISTEN_",
)


def is_forbidden_env_name(name: str) -> bool:
    """True when ``name`` must never be written into ``secrets.env`` (loader, runtime, or proxy variables)."""
    upper = name.upper()
    return upper in FORBIDDEN_ENV_EXACT or upper.startswith(FORBIDDEN_ENV_PREFIXES)


class FileError(ValueError):
    """A file cannot be changed in the way that was asked. The text is safe to show."""


# ------------------------------------------------------------------ writing

def write_atomic(path: Path, text: str, *, mode: int | None = None) -> None:
    """The old file or the new one, never half of one. Keeps the mode of the file it replaces; a new one is private. A link is never
    replaced by a file: whoever wants to write through one resolves it first."""
    if path.is_symlink():
        raise FileError(f"{path.name} is a link to another file; change it there")
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode is None:
        mode = path.stat().st_mode & 0o777 if path.exists() else 0o600
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(name, mode)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
    folder = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(folder)
    finally:
        os.close(folder)


ASIDE = ".damaged"


def put_aside(path: Path, why: Exception) -> None:
    """Move a file of this app that cannot be used out of the way, so that it stops nobody and can still be looked at."""
    to = next(t for n in range(1, 1000) if not (t := path.with_name(f"{path.name}{ASIDE}-{n}")).exists())
    log.warning("%s cannot be used (%s) and was put aside as %s", path.name, type(why).__name__, to.name)
    try:
        os.replace(path, to)
    except OSError as exc:
        log.warning("%s could not be put aside: %s", path.name, type(exc).__name__)


def read_json(path: Path, default: Any) -> Any:
    """A file of this app. One that is damaged is put aside, and ``default`` counts."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, type(default)):
            raise TypeError
        return value
    except FileNotFoundError:
        return default
    except (ValueError, TypeError) as exc:
        put_aside(path, exc)
        return default


def inside(root: Path, name: str) -> Path:
    """``root/name`` for a file of this folder. Nothing outside it, and no link on the way."""
    path = root / name
    if Path(name).is_absolute() or ".." in Path(name).parts or not path.parent.resolve().is_relative_to(root.resolve()):
        raise FileError(f"{name} is outside the folder")
    at = path
    while at != root:
        if at.is_symlink():
            raise FileError(f"{at.relative_to(root)} is a link to somewhere else; change it there")
        at = at.parent
    return path


def private_dir(path: Path) -> Path:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.stat().st_mode & 0o077:
        os.chmod(path, 0o700)
    return path


# ------------------------------------------------------------------ TOML

def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        if any(ord(c) < 32 or ord(c) == 127 for c in value):
            raise FileError("a text here must be one plain line")
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    if isinstance(value, Mapping):
        return "{ " + ", ".join(f"{_toml_key(k)} = {_toml_value(v)}" for k, v in value.items()) + " }" if value else "{}"
    raise FileError("this kind of value cannot be written")


def _toml_key(key: str) -> str:
    return key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else json.dumps(key, ensure_ascii=False)


def hide_toml(text: str) -> str:
    """A satellite's file as it may be shown. Its keys are named and never written in it; should one stand there, it is hidden."""
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return "\n".join(HIDDEN if looks_secret(line) else line for line in text.splitlines()) + "\n"
    changes = {(t, k): hide(v, (t, k)) for t, section in raw.items() if isinstance(section, dict) for k, v in section.items() if hide(v, (t, k)) != v}
    out = set_toml(text, changes) if changes else text
    lines = [line[:len(line) - len(c)] + f"  # {HIDDEN}" if looks_secret(c := _comment_of(line)) else line for line in out.splitlines()]
    return "\n".join(lines) + "\n"


def unhide_toml(text: str, current: str) -> str:
    """Put back what ``hide_toml`` took out."""
    if HIDDEN not in text:
        return text
    try:
        raw, old = tomllib.loads(text), tomllib.loads(current)
    except tomllib.TOMLDecodeError as exc:
        raise FileError(f"a satellite's file is not valid TOML ({exc})") from None
    text = set_toml(text, {(t, k): unhide(v, (old.get(t) or {}).get(k), (t, k)) for t, section in raw.items() if isinstance(section, dict) for k, v in section.items() if HIDDEN in json.dumps(v, ensure_ascii=False)})
    if HIDDEN in text:
        raise FileError("a hidden value was left where it cannot be put back; write it out in full")
    return text


def _comment_of(line: str) -> str:
    """The comment after a value on one line, with the blanks before it."""
    quote = ""
    for i, ch in enumerate(line):
        if quote:
            quote = "" if ch == quote and line[i - 1] != "\\" else quote
        elif ch in "\"'":
            quote = ch
        elif ch == "#":
            return line[len(line[:i].rstrip()):]
    return ""


def _parses(text: str) -> bool:
    try:
        tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return False
    return True


def set_toml(text: str, changes: Mapping[tuple[str, str], Any]) -> str:
    """Set ``(section, key)`` to a value, or remove it with None. Everything else stays as it is written, comments included. The
    result is read again and compared: a file written in a way this does not understand is refused, never damaged."""
    want = tomllib.loads(text)
    lines = text.splitlines()
    for (section, key), value in changes.items():
        table = want.setdefault(section, {})
        if value is None:
            table.pop(key, None)
        else:
            table[key] = value if not isinstance(value, tuple) else list(value)
        _set_line(lines, section, key, value)
    out = "\n".join(lines) + "\n"
    try:
        same = {k: v for k, v in tomllib.loads(out).items() if v != {}} == {k: v for k, v in want.items() if v != {}}
    except tomllib.TOMLDecodeError:
        same = False
    if not same:
        raise FileError("this settings file is written in a way that cannot be changed here; edit it as text instead")
    return out


def _set_line(lines: list[str], section: str, key: str, value: Any) -> None:
    head = re.compile(rf"\s*\[\s*{re.escape(section)}\s*\]\s*(#.*)?$")
    start = next((i for i, ln in enumerate(lines) if head.match(ln)), None)
    if start is None:
        if value is not None:
            lines += ["", f"[{section}]", f"{_toml_key(key)} = {_toml_value(value)}"]
        return
    # a line of a list that goes over several lines can look like the head of the next section: then what is before it is not whole
    end = next((i for i in range(start + 1, len(lines)) if re.match(r"\s*\[\[?[A-Za-z_\"]", lines[i])
                and _parses("\n".join(lines[start:i]))), len(lines))
    entry = re.compile(rf"\s*{re.escape(_toml_key(key))}\s*=")
    at = next((i for i in range(start + 1, end) if entry.match(lines[i])), None)
    if at is None:
        if value is not None:
            last = max((i for i in range(start, end) if lines[i].strip() and not lines[i].lstrip().startswith("#")), default=start)
            lines.insert(last + 1, f"{_toml_key(key)} = {_toml_value(value)}")
        return
    stop = at + 1
    while stop < end and not _parses("\n".join(lines[at:stop])):
        stop += 1
    lines[at:stop] = [] if value is None else [f"{_toml_key(key)} = {_toml_value(value)}{_comment_of(lines[at]) if stop == at + 1 else ''}"]


# ------------------------------------------------------------------ keys

def read_env(path: Path) -> dict[str, str]:
    """NAME=value lines, as systemd's EnvironmentFile has them."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    out = {}
    for line in text.splitlines():
        name, sep, value = line.strip().partition("=")
        if sep and not name.startswith("#"):
            value = value.strip()
            out[name.strip()] = value[1:-1] if len(value) > 1 and value[0] == value[-1] and value[0] in "\"'" else value
    return out


def set_env(path: Path, name: str, value: str | None) -> None:
    """Set one key, or remove it with None. The value is never part of an error."""
    if not _ENV_NAME.fullmatch(name):
        raise FileError("a key's name has capital letters, digits and _ only")
    if is_forbidden_env_name(name):
        raise FileError(f"{name} is reserved by the runtime and cannot be stored in secrets.env")
    if value is not None and (not _ENV_VALUE.fullmatch(value) or set(value) & set("\"'\\`$")):
        raise FileError("that does not look like a key: it must be one line of 4 characters or more, without blanks or quotes")
    old = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    kept = [ln for ln in old if ln.partition("=")[0].strip() != name]
    write_atomic(path, "\n".join([*kept, *([f"{name}={value}"] if value is not None else [])]) + "\n", mode=0o600)


# ------------------------------------------------------------------ hiding secrets
#
# Two ways, for two purposes. ``hide`` works by place: it knows where in the settings a secret may stand, and ``unhide`` puts back
# exactly what it took from that place. ``clean`` works by value and is the net below it, for messages and everything else that is
# shown: it looks for the secrets that are known and for what looks like one. It never touches a text that is written back.

def _is_secret(path: tuple[str, ...]) -> bool:
    key = path[-1] if path else ""
    if key.endswith("_env") or "env_from" in path[-2:]:
        return False  # the NAME of a variable is no secret
    return bool(_SECRET_KEYS.search(key)) or (len(path) > 1 and path[-2] in ("headers", "env"))


def _is_private_words(path: tuple[str, ...]) -> bool:
    """``people.<name>.words``: hidden by place like a secret so history, previews, and exports never reveal private words."""
    return len(path) == 3 and path[0] == "people" and path[2] == "words"


_PREFIXED = re.compile(r"\b(?:sk|pk|ghp|gho|ghs|github_pat|xox[abps]|tvly|hf|glpat|AKIA|AIza|sayso|eyJ)[-_A-Za-z0-9.]{12,}")
_RUN = re.compile(r"[A-Za-z0-9_+/=-]{24,}")


def looks_secret(text: str) -> bool:
    """Whether a text holds something that nobody types by hand: a known beginning, or a long run of letters and digits mixed."""
    if _PREFIXED.search(text) or re.search(r"(?i)\b(?:bearer|basic)\s+\S{6,}", text):
        return True
    return any(re.fullmatch(r"[0-9a-f]{32,}", r) or (max(map(len, re.split(r"[-_/]", r))) >= 20 and re.search(r"\d", r) and re.search(r"[a-z]", r) and re.search(r"[A-Z]", r)) for r in _RUN.findall(text))


_ADDRESS = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s\"'<>]+")


def has_password(url: Any) -> bool:
    """Whether a name or a password stands in an address, before the ``@``."""
    return isinstance(url, str) and bool(re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^/?#]*@", url.strip()))


def _hide_url(url: str) -> str:
    """An address with everything after the ``?``, the name before the ``@`` and a part of the path that looks like a key hidden."""
    head, mark, _ = re.split(r"([?#])", url, maxsplit=1) if re.search(r"[?#]", url) else (url, "", "")
    scheme, _, rest = head.partition("://")
    place, slash, path = rest.partition("/")
    place = f"{HIDDEN}@{place.rpartition('@')[2]}" if "@" in place else place
    path = "/".join(HIDDEN if looks_secret(p) else p for p in path.split("/"))
    return f"{scheme}://{place}{slash}{path}{mark}{HIDDEN if mark else ''}"


def hide_text(text: str, path: tuple[str, ...] = ()) -> str:
    """One text of the settings as it may be shown at its place."""
    if _is_secret(path):
        return HIDDEN if text else text
    if re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*://", text):
        return _hide_url(text)
    return HIDDEN if looks_secret(text) else text


def hide(value: Any, path: tuple[str, ...] = ()) -> Any:
    """A copy to show. Of a command only the program is left: any argument may be a key."""
    if isinstance(value, dict):
        return {k: hide(v, (*path, str(k))) for k, v in value.items()}
    if _is_private_words(path) and value not in (None, False, True, [], ""):
        return HIDDEN
    if isinstance(value, list):
        if path and path[-1] == "command":
            return [v if i == 0 else HIDDEN for i, v in enumerate(value)]
        return [hide(v, path) for v in value]
    if isinstance(value, str):
        return hide_text(value, path)
    return HIDDEN if value not in (None, False, True) and _is_secret(path) else value


def show_command(command: Iterable[Any]) -> str:
    """A program with its arguments for the owner, who has to know what will be started: only what may be a key is hidden."""
    out, before = list[str](), ""
    for part in map(str, command):
        secret = _SECRET_ARG.search(before) or (_SECRET_ARG.search(part) and re.search(r"[=:]", part)) or before.lower() in ("-h", "--header") or looks_secret(part)
        out.append(HIDDEN if out and secret else hide_text(part))
        before = part if part.startswith("-") else ""
    return " ".join(out)


def _named(item: Any) -> Any:
    name = item.get("device_id") or item.get("name") if isinstance(item, dict) else None
    return name if isinstance(name, str) else None


def unhide(value: Any, current: Any, path: tuple[str, ...] = ()) -> Any:
    """Put back what ``hide`` took out, each from its own place in ``current``. The sign anywhere else is an error: it would be saved as if
    it were the value."""
    if isinstance(value, dict):
        old = current if isinstance(current, dict) else {}
        return {k: unhide(v, old.get(k), (*path, str(k))) for k, v in value.items()}
    if isinstance(value, list):
        if _is_private_words(path) and any(isinstance(v, str) and HIDDEN in v for v in value):
            raise _misplaced(path)
        old_list = current if isinstance(current, list) else []
        if path and path[-1] == "command" and HIDDEN in value:
            if value == hide(old_list, path):
                return old_list
            raise _misplaced(path)
        names = [_named(o) for o in old_list]
        by_name = {n: o for n, o in zip(names, old_list, strict=True) if n and names.count(n) == 1}
        return [unhide(v, by_name.get(_named(v)), path) if _named(v) else unhide(v, _same_place(v, i, value, old_list, path), path) for i, v in enumerate(value)]
    if isinstance(value, str) and HIDDEN in value:
        if current not in (None, "") and value == hide(current, path):
            return current
        raise _misplaced(path)
    return value


def _same_place(item: Any, at: int, new: list[Any], old: list[Any], path: tuple[str, ...]) -> Any:
    """What an item without a name of its own was before. Things that look the same once they are hidden can only be told apart by their
    order, so one that went missing among them leaves the others unknown: None, and ``unhide`` refuses."""
    if HIDDEN not in json.dumps(item, ensure_ascii=False):
        return old[at] if at < len(old) else None
    alike = [o for o in old if hide(o, path) == item]
    if alike:
        return alike[sum(n == item for n in new[:at])] if len(alike) == sum(n == item for n in new) else None
    return old[at] if len(old) == len(new) else None


def _misplaced(path: tuple[str, ...]) -> FileError:
    return FileError(f"a hidden value was moved or changed at {'.'.join(path) or 'the top'}, so what belongs there is not known; write it out in full")


def secret_values(value: Any, path: tuple[str, ...] = ()) -> set[str]:
    """Every literal secret in a settings document, wherever it stands."""
    if isinstance(value, dict):
        return set().union(*(secret_values(v, (*path, str(k))) for k, v in value.items())) if value else set()
    if isinstance(value, list):
        if path and path[-1] == "command":
            return {str(v) for i, v in enumerate(value) if i and show_command(value[:i + 1]).endswith(HIDDEN)}
        return set().union(*(secret_values(v, path) for v in value)) if value else set()
    if not isinstance(value, str) or not value:
        return set()
    if _is_secret(path):
        return {value}
    if "://" in value and value != _hide_url(value):
        u = urlsplit(value)
        parts = {u.query, u.fragment, u.username or "", u.password or "", *(v for _, v in parse_qsl(u.query)), *(p for p in u.path.split("/") if looks_secret(p))}
        return {p for p in parts if p}
    return {value} if looks_secret(value) else set()


def _strong(secret: str) -> bool:
    """Long or mixed enough that finding it in another text cannot be chance. An ordinary word as a key is hidden at its place only."""
    return len(secret) >= 20 or (len(secret) >= 10 and bool(re.search(r"\d", secret)) and bool(re.search(r"[A-Za-z]", secret)))


def clean(value: Any, secrets: Iterable[str]) -> Any:
    """A copy of something to show in which no known secret stands. It goes through the values, and never through a text that holds them all."""
    strong = sorted((s for s in secrets if _strong(s)), key=len, reverse=True)

    def one(v: Any) -> Any:
        if isinstance(v, dict):
            return {k: one(x) for k, x in v.items()}
        if isinstance(v, list):
            return [one(x) for x in v]
        if isinstance(v, str):
            if "://" in v:  # a password in an address may be a short and ordinary word: here its place tells
                v = _ADDRESS.sub(lambda m: _hide_url(m[0]) if "@" in m[0].split("/", 3)[2] or "?" in m[0] else m[0], v)
            for s in strong:
                v = v.replace(s, HIDDEN)
        return v
    return one(value)
