#!/usr/bin/python3 -I
"""Root terminal tool: validate and apply household-admin drafts to /etc/onmysayso."""
from __future__ import annotations

import argparse
import contextlib
import difflib
import errno
import fcntl
import hashlib
import json
import math
import os
import pwd
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unicodedata
from typing import Any, Iterator

try:
    import tomllib  # type: ignore[import-not-found]
except ImportError:
    tomllib = None  # type: ignore[assignment]

ENV_NAME, ENV_VALUE = re.compile(r"[A-Z][A-Z0-9_]{1,63}"), re.compile(r"[!-~]{4,4096}")
SATELLITE_FILE, POLICY_PART = re.compile(r"[a-z0-9][a-z0-9._-]{0,62}\.toml"), re.compile(r"[A-Za-z0-9_-]{1,60}")
ALLOWED_ENV_KEYS = frozenset({
    "OPENCODE_GO_API_KEY", "OPENCODE_API_KEY", "LLM_API_KEY", "HOSTED_API_KEY", "DECISIONS_LOCAL_API_KEY",
    "HA_TOKEN", "AUDIOBOOKSHELF_TOKEN", "SPOTIFY_CLIENT_ID", "SPOTIFY_CLIENT_SECRET", "CHAT_MODEL_KEY",
    "ONLINE_MODEL_KEY", "CALENDAR_TOKEN", "BOOKLORE_PASSWORD",
})
FORBIDDEN_ENV_EXACT = frozenset({
    "PATH", "IFS", "ENV", "BASH_ENV", "CDPATH", "SHELL", "HOME", "USER", "LOGNAME",
    "TMPDIR", "TEMP", "TMP", "TERM", "LANG", "TZ", "NOTIFY_SOCKET", "CREDENTIALS_DIRECTORY",
    "CORE_DEVICE_TOKEN", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "HOSTALIASES", "LOCALDOMAIN", "RES_OPTIONS", "NLSPATH", "GCONV_PATH",
})
FORBIDDEN_ENV_PREFIXES = (
    "LD_", "PYTHON", "LC_", "XDG_", "GCONV_", "GLIBC_", "OPENSSL_", "SSL_", "NODE_",
    "PERL", "RUBY", "JAVA_", "SYSTEMD_", "ONMYSAYSO_ADMIN_", "BASH_FUNC_", "GIT_",
    "CURL_", "REQUESTS_", "LUA_", "LISTEN_",
)
SECRET_FIELDS = frozenset({"api_key", "token", "password", "secret", "client_secret"})
MAX_FILE_BYTES, MAX_TOTAL_BYTES, MAX_POLICIES, MAX_SATELLITES = 1_048_576, 8 * 1024 * 1024, 128, 128
MAX_POLICY_DEPTH, MAX_SECRETS_LINES, MAX_BACKUPS, MAX_VALUE_CHARS, MAX_DIFF_LINES, CHECK_TIMEOUT_S = 3, 256, 10, 500, 200, 15
MAX_BACKUP_BYTES, CHECK_MEMORY_BYTES = 6 * MAX_TOTAL_BYTES, 512 * 1024 * 1024
BACKUPS_DIR, BASE_FILE, STAMP_FILE, LOCK_FILE = ".onmysayso-backups", ".onmysayso-base.json", ".onmysayso-stamp.json", ".onmysayso-apply.lock"
_HEX64 = re.compile(r"[0-9a-f]{64}")
SAFE_NAME = re.compile(r"[A-Za-z0-9_-]+")
PathKey = tuple[str | int, ...]
KNOWN_KEYS: dict[str, frozenset[str]] = {
    "": frozenset({
        "skills",
        "version", "state_dir", "turn_deadline_s", "time_scale", "devices", "llm", "hosted", "ha", "places",
        "gateway", "memory", "announce", "programs", "language", "people", "questions_judge",
        "questions_stop", "questions_allow_children", "decisions", "policy", "debug", "gathering",
        "media", "books", "recipes", "weather", "mcp", "wait_line_after_s", "timezone", "words", "stt_hints", "stt", "tts",
        "tool_shadow",
    }),
    "devices.*": frozenset({"device_id", "token_sha256", "user", "ceiling", "default_mode", "gateway", "attested_accounts", "place", "stt_host"}),
    "devices.*.attested_accounts.*": frozenset({"person", "ceiling", "caps"}),
    "places.*": frozenset({"ha", "media", "weather", "timezone", "until"}),
    "places.*.ha": frozenset({"url", "token", "token_env", "dry_run", "via_curl", "home_tool", "home_refresh_s"}),
    "gateway": frozenset({
        "attested_adult_caps", "demote_below", "demote_after_consecutive", "demote_hard_below", "identify_min_score",
        "allow_voice_newcomers", "voice_newcomer_default_kind", "voice_newcomers_can_manage",
    }),
    "memory": frozenset({"zones_path", "people_path", "allow_honcho"}),
    "announce": frozenset({"mode", "notify", "tts_engine", "media_player", "when_busy", "media_interrupt", "late_after_s", "room_aliases"}),
    "programs": frozenset({"max_runtime_s", "max_tool_calls", "max_sleep_s", "max_instructions", "foreground_s", "background_s", "background_per_person"}),
    "debug": frozenset({"save_requests", "keep_days", "save_everyone"}),
    "gathering": frozenset({"enabled"}),
    "tool_shadow": frozenset({"url", "model", "api_key", "api_key_env", "timeout_s"}),
    "stt_hints": frozenset({"max_count", "max_bytes"}),
    "stt": frozenset({"host", "port", "language"}),
    "tts": frozenset({"host", "port", "voice", "sample_rate"}),
    "decisions": frozenset({
        "router", "routes", "target_picker", "local", "addressed",
        "addressed_wake_threshold", "addressed_followup_threshold", "addressed_run",
        "skill_order", "skill_words", "offer_timeout_s",
    }),
    "llm": frozenset({"url", "model", "prefer", "api_key", "api_key_env", "headers", "body", "private_capable"}),
    "hosted": frozenset({"url", "model", "prefer", "api_key", "api_key_env", "headers", "body", "private_capable"}),
    "decisions.local": frozenset({"url", "model", "prefer", "api_key", "api_key_env", "headers", "body", "private_capable"}),
    "ha": frozenset({"url", "token", "token_env", "dry_run", "via_curl", "home_tool", "home_refresh_s"}),
    "media": frozenset({"speakers", "default_room", "music", "max_volume", "volume_step", "audiobookshelf", "ebooks", "aliases", "tv"}),
    "media.music": frozenset({"backend", "plex_library", "client_id_env", "client_secret_env", "market"}),
    "media.audiobookshelf": frozenset({"enabled", "url", "token_env", "library_id"}),
    "media.ebooks": frozenset({"folder", "tts", "voice", "sample_rate"}),
    "media.tv.*": frozenset({"player", "input_sensor"}),
    "books": frozenset({"url", "user", "password_env", "owner", "other_adults", "calibre", "tts", "voice", "opds", "koreader"}),
    "books.opds": frozenset({"url", "user", "password_env"}), "books.koreader": frozenset({"url", "user", "password_env"}),
    "recipes": frozenset({"enabled", "backend", "api_key", "file"}),
    "weather": frozenset({"source", "place", "units"}),
    "weather.place": frozenset({"name", "latitude", "longitude"}),
    "policy": frozenset({"dir", "decisions"}),
    "policy.decisions.*": frozenset({"engine", "file", "delegates"}),
    "people.*": frozenset({"style", "ask_first", "memory", "words"}),
    "mcp": frozenset({"servers", "max_tools"}),
    "mcp.servers.*": frozenset({"name", "command", "env", "env_from", "url", "token_env", "outside", "timeout_s", "who", "tools", "places"}),
    "mcp.servers.*.tools.*": frozenset({"changes", "ask_first", "who", "description"}),
}
LAST_TOP = frozenset({"devices", "books", "llm", "hosted", "ha", "policy", "gateway"})
LAST_PARTS = SECRET_FIELDS | frozenset({
    "url", "host", "port", "command", "env", "env_from", "who", "ceiling", "caps",
    "device_id", "token_sha256", "private_capable", "outside",
})
SET_LIST_KEYS = frozenset({"caps", "attested_adult_caps", "routes", "delegates", "who"})
HIGH_HARM_CAPS = frozenset({"LOCKS", "PURCHASES", "READ_PRIVATE_MEMORY", "HOSTED_AUDIO"})
CAP_PROFILES: dict[str, frozenset[str]] = {
    "adult": frozenset({
        "LOCAL_ANSWER", "TIMERS", "DEVICE_CONTROL", "MEMORY_READ", "MEMORY_WRITE",
        "WEB_EGRESS", "HOSTED_MODELS", "PRIVACY_OVERRIDE",
        "LOCKS", "PURCHASES", "READ_PRIVATE_MEMORY", "HOSTED_AUDIO",
    }),
    "teen": frozenset({"LOCAL_ANSWER", "TIMERS", "DEVICE_CONTROL", "MEMORY_READ", "MEMORY_WRITE", "WEB_EGRESS"}),
    "household": frozenset({"LOCAL_ANSWER", "TIMERS", "DEVICE_CONTROL", "MEMORY_READ", "MEMORY_WRITE"}),
    "guest": frozenset({"LOCAL_ANSWER", "TIMERS", "DEVICE_CONTROL", "WEB_EGRESS"}),
    "child": frozenset({"LOCAL_ANSWER", "TIMERS"}),
    "unknown": frozenset({"LOCAL_ANSWER", "TIMERS"}),
}


class ApplyError(ValueError):
    pass


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _forbidden(name: str) -> bool:
    u = name.upper()
    return u in FORBIDDEN_ENV_EXACT or u.startswith(FORBIDDEN_ENV_PREFIXES)


def _raw_text(val: object) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, (dict, list, bool, int, float, type(None))):
        return json.dumps(val, ensure_ascii=False, sort_keys=True)
    return str(val)


def _ascii(val: object) -> str:
    s = _raw_text(val)
    return "".join("\\\\" if c == "\\" else c if 0x20 <= ord(c) <= 0x7E else f"\\x{ord(c):02x}" if ord(c) < 0x100 else f"\\u{ord(c):04x}" if ord(c) < 0x10000 else f"\\U{ord(c):08x}" for c in s)


def _fmt_name(part: str | int) -> str:
    if isinstance(part, int):
        return str(part)
    return part if SAFE_NAME.fullmatch(part) else json.dumps(part, ensure_ascii=True)


def _fmt_path(path: PathKey) -> str:
    return ".".join(_fmt_name(p) for p in path)


def _decode_utf8(data: bytes, label: str) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise ApplyError(f"invalid UTF-8 in {label}") from None


def _check_keys(doc: Any, schema: str = "", where: str = "household") -> None:
    if not isinstance(doc, dict):
        return
    allowed = KNOWN_KEYS.get(schema)
    if allowed is not None:
        if bad := sorted(k for k in doc if k not in allowed):
            raise ApplyError(f"unknown key in {where}: {_fmt_name(bad[0])}")
        for k, v in doc.items():
            child = f"{schema}.{k}" if schema else k
            cwhere = f"{where}.{_fmt_name(k)}"
            if isinstance(v, list) and child in ("devices", "mcp.servers"):
                for i, item in enumerate(v):
                    _check_keys(item, f"{child}.*", f"{cwhere}.{i}")
            elif isinstance(v, dict):
                _check_keys(v, child, cwhere)
    elif f"{schema}.*" in KNOWN_KEYS:
        for k, v in doc.items():
            _check_keys(v, f"{schema}.*", f"{where}.{_fmt_name(k)}")


def _jload(raw: bytes, label: str) -> Any:
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ApplyError(f"invalid {_ascii(label)}: {_ascii(exc)}") from None


def _jbytes(obj: Any, label: str) -> bytes:
    try:
        return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    except (ValueError, TypeError, UnicodeEncodeError, RecursionError) as exc:
        raise ApplyError(f"cannot encode {_ascii(label)}: {_ascii(exc)}") from None


@contextlib.contextmanager
def _odir(name: str, parent: int | None = None, *, create: bool = False, mode: int = 0o755) -> Iterator[int]:
    kw: dict[str, Any] = {} if parent is None else {"dir_fd": parent}
    try:
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, **kw)
    except FileNotFoundError:
        if not create:
            raise
        os.mkdir(name, mode, **kw)
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, **kw)
        os.fchmod(fd, mode)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise ApplyError(f"refusing symlink or non-directory: {_ascii(name)}") from None
        raise
    try:
        yield fd
    finally:
        os.close(fd)


def _read_reg(dfd: int, name: str, *, uid: int | None = None, limit: int = MAX_FILE_BYTES, nlink: bool = True) -> bytes | None:
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dfd)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ApplyError(f"refusing symlink: {_ascii(name)}") from None
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or (nlink and st.st_nlink != 1) or (uid is not None and st.st_uid != uid) or st.st_size > limit:
            why = "not a regular file" if not stat.S_ISREG(st.st_mode) else "hard-linked file" if nlink and st.st_nlink != 1 else "unexpected owner" if uid is not None and st.st_uid != uid else f"file too large ({st.st_size} > {limit})"
            raise ApplyError(f"{why}: {_ascii(name)}")
        chunks, total = [], 0
        while block := os.read(fd, min(65536, limit - total + 1)):
            total += len(block)
            if total > limit:
                raise ApplyError(f"file too large (> {limit}): {_ascii(name)}")
            chunks.append(block)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _put(dfd: int, name: str, data: bytes, mode: int) -> None:
    with contextlib.suppress(FileNotFoundError):
        if not stat.S_ISREG(os.lstat(name, dir_fd=dfd).st_mode):
            raise ApplyError(f"refusing non-regular destination: {_ascii(name)}")
    tmp = f".tmp-{os.getpid()}-{os.urandom(6).hex()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode, dir_fd=dfd)
    try:
        view, sent = memoryview(data), 0
        while sent < len(view):
            sent += os.write(fd, view[sent:])
        os.fchmod(fd, mode)
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(tmp, name, src_dir_fd=dfd, dst_dir_fd=dfd)
        os.fsync(dfd)
    finally:
        if fd >= 0:
            os.close(fd)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp, dir_fd=dfd)


def _walk(root: int, sub: str, suffix: str, *, uid: int | None = None, check: bool = False, validate: bool = False, budget: list[int] | None = None) -> dict[str, bytes]:
    out, is_pol, cap = {}, sub == "policies", (MAX_POLICIES if sub == "policies" else MAX_SATELLITES)
    strict = check or validate

    def go(dfd: int, pfx: tuple[str, ...]) -> None:
        if strict and is_pol and len(pfx) > MAX_POLICY_DEPTH:
            raise ApplyError(f"policies nested too deeply (> {MAX_POLICY_DEPTH})")
        for name in sorted(os.listdir(dfd)):
            if name.startswith("."):
                continue
            st = os.lstat(name, dir_fd=dfd)
            if stat.S_ISLNK(st.st_mode):
                raise ApplyError(f"refusing symlink in {_ascii(sub)}: {_fmt_name(name)}")
            if stat.S_ISDIR(st.st_mode):
                if strict and (not is_pol or not POLICY_PART.fullmatch(name)):
                    raise ApplyError(f"invalid directory in {_ascii(sub)}: {_fmt_name(name)}")
                with _odir(name, dfd) as sfd:
                    go(sfd, (*pfx, name))
            elif stat.S_ISREG(st.st_mode) and name.endswith(suffix):
                rel = "/".join((*pfx, name))
                bad_name = strict and not (POLICY_PART.fullmatch(name[:-4]) if is_pol else SATELLITE_FILE.fullmatch(name))
                if bad_name or (check and len(out) >= cap):
                    raise ApplyError(f"invalid or too many {_ascii(sub)} files: {_fmt_name(name)}")
                if (data := _read_reg(dfd, name, uid=uid, nlink=check)) is None:
                    continue
                if budget is not None:
                    budget[0] += len(data)
                    if budget[0] > MAX_TOTAL_BYTES:
                        raise ApplyError(f"total input size exceeds {MAX_TOTAL_BYTES} bytes")
                if strict:
                    text = _decode_utf8(data, f"{_ascii(sub)}/{_fmt_name(rel)}")
                    if check and not is_pol and tomllib is not None:
                        try:
                            tomllib.loads(text)
                        except ValueError as exc:
                            raise ApplyError(f"invalid satellite {_fmt_name(name)}: {_ascii(exc)}") from None
                out[rel] = data
            elif check:
                raise ApplyError(f"unexpected file in {_ascii(sub)}: {_fmt_name(name)}")

    with contextlib.suppress(FileNotFoundError), _odir(sub, root) as base:
        go(base, ())
    return out


def _sync(root: int, sub: str, wanted: dict[str, bytes], suffix: str, *, ensure: bool = False, dmode: int = 0o755, fmode: int = 0o644) -> None:
    existing = _walk(root, sub, suffix)
    if wanted or ensure:
        with _odir(sub, root, create=True, mode=dmode) as base:
            for rel, data in sorted(wanted.items()):
                parts = rel.split("/")
                with contextlib.ExitStack() as ps:
                    cur = base
                    for p in parts[:-1]:
                        cur = ps.enter_context(_odir(p, cur, create=True, mode=dmode))
                    _put(cur, parts[-1], data, fmode)
    if stale := [rel for rel in existing if rel not in wanted]:
        with _odir(sub, root) as base:
            for rel in stale:
                parts = rel.split("/")
                with contextlib.ExitStack() as ps:
                    cur = base
                    for p in parts[:-1]:
                        cur = ps.enter_context(_odir(p, cur))
                    os.unlink(parts[-1], dir_fd=cur)


def _parse_secrets(raw: bytes | None, *, strict: bool) -> tuple[list[str], dict[str, str]]:
    if raw is None:
        return [], {}
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeDecodeError:
        raise ApplyError("secrets.env must be valid UTF-8") from None
    if strict and len(lines) > MAX_SECRETS_LINES:
        raise ApplyError(f"secrets.env has too many lines ({len(lines)} > {MAX_SECRETS_LINES})")
    out: dict[str, str] = {}
    for lineno, line in enumerate(lines, 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        k, sep, v = s.partition("=")
        k, v = k.strip(), v.strip()
        if not sep:
            if strict:
                raise ApplyError(f"secrets.env line {lineno}: missing '='")
            continue
        if strict and (not ENV_NAME.fullmatch(k) or _forbidden(k) or not ENV_VALUE.fullmatch(v) or (set(v) & set("\"'\\`$"))):
            raise ApplyError(f"secrets.env line {lineno}: disallowed variable or invalid value ({_ascii(k)})")
        if ENV_NAME.fullmatch(k):
            out[k] = v
    return lines, out


def _env_refs(val: Any, key: str = "") -> set[str]:
    if isinstance(val, dict):
        return {str(v) for v in val.values() if isinstance(v, str) and v} if key == "env_from" else set().union(*(_env_refs(v, str(k)) for k, v in val.items())) if val else set()
    if isinstance(val, list):
        return set().union(*(_env_refs(v) for v in val)) if val else set()
    return {val} if key.endswith("_env") and isinstance(val, str) and val and val != "none" else set()


def _merge_secrets(dst_raw: bytes | None, src_raw: bytes | None, deleted: set[str], allowed: frozenset[str]) -> tuple[bytes | None, dict[str, str], list[str]]:
    dst_lines, dst_map = _parse_secrets(dst_raw, strict=False)
    _, src_map = _parse_secrets(src_raw, strict=True) if src_raw is not None else ([], {})
    if bad := [k for k in sorted(src_map) if _forbidden(k) or k not in allowed] or [k for k in sorted(deleted) if _forbidden(k) or (k not in allowed and k not in dst_map)]:
        raise ApplyError(f"disallowed variable {_ascii(bad[0])}")
    diff = [f"key.{k}: {'removed' if k in deleted and k not in src_map else 'set' if k not in dst_map else 'changed'}"
            for k in sorted(set(src_map) | (deleted & set(dst_map))) if (k in deleted and k not in src_map) or dst_map.get(k) != src_map.get(k)]
    if src_raw is None and not (deleted & set(dst_map)):
        return dst_raw, dict(dst_map), diff
    out_lines, written = [], set()
    for line in dst_lines:
        s = line.strip()
        k = s.partition("=")[0].strip() if s and not s.startswith("#") and "=" in s else ""
        if k and k in deleted and k not in src_map:
            continue
        if k and k in src_map:
            if k not in written:
                out_lines.append(f"{k}={src_map[k]}")
                written.add(k)
        else:
            out_lines.append(line)
            if k:
                written.add(k)
    out_lines.extend(f"{k}={src_map[k]}" for k in sorted(src_map) if k not in written)
    return (("\n".join(out_lines) + "\n").encode() if out_lines else b""), ({k: v for k, v in dst_map.items() if k not in deleted} | src_map), diff


def _policy_dir(doc: dict[str, Any], target_dir: str | None) -> tuple[dict[str, Any], str | None]:
    out = _jload(_jbytes(doc, "household.json"), "household.json")
    pol = out.get("policy")
    if not isinstance(pol, dict) or pol.get("dir") is None:
        return out, None
    raw = str(pol["dir"]).strip()
    if target_dir is None:
        if raw == "policies" or raw.replace("\\", "/").endswith("/policies"):
            pol["dir"] = "policies"
        return out, None
    dp = os.path.normpath(os.path.join(target_dir, "policies"))
    norm = os.path.normpath(raw if os.path.isabs(raw) else os.path.join(target_dir, raw))
    if not raw or raw.startswith("~") or (norm != dp and not norm.startswith(dp + os.sep)):
        raise ApplyError(f"policy.dir must stay inside {_ascii(dp)}")
    pol["dir"] = norm
    return out, os.path.relpath(norm, target_dir)


def _flatten(obj: Any, prefix: PathKey = ()) -> dict[PathKey, Any]:
    if isinstance(obj, dict) and obj:
        items: list[tuple[str | int, Any]] = sorted(obj.items())
    elif isinstance(obj, list) and obj:
        items = list(enumerate(obj))
    elif prefix == () and isinstance(obj, dict):
        return {}
    else:
        return {prefix: obj}
    out: dict[PathKey, Any] = {}
    for k, v in items:
        out.update(_flatten(v, (*prefix, k)))
    return out


def _base_key(path: PathKey) -> str:
    return json.dumps(list(path), separators=(",", ":"), ensure_ascii=True)


def _same_val(a: Any, b: Any) -> bool:
    return type(a) is type(b) and a == b


def _sort_key(path: PathKey) -> tuple[tuple[int, str | int], ...]:
    return tuple((0, p) if isinstance(p, str) else (1, p) for p in path)


def _is_last(path: PathKey) -> bool:
    if not path:
        return False
    top = path[0]
    if top in LAST_TOP or top in ("questions_allow_children", "questions_judge"):
        return True
    if top == "mcp" and len(path) > 1 and path[1] == "servers":
        return True
    if top == "decisions" and len(path) > 1 and path[1] in ("router", "target_picker", "local", "addressed", "addressed_wake_threshold", "addressed_followup_threshold"):
        return True
    if top == "memory" and len(path) > 1 and path[1] in ("zones_path", "people_path", "allow_honcho"):
        return True
    if top == "gathering" and len(path) > 1 and path[1] == "enabled":
        return True
    if top == "people" and len(path) > 2 and path[2] == "memory":
        return True
    if top == "media" and len(path) > 1 and path[1] in ("music", "audiobookshelf"):
        return True
    if top == "recipes" and len(path) > 1 and path[1] in ("api_key", "file"):
        return True
    return any(isinstance(p, str) and (p.lower() in LAST_PARTS or p.endswith("_env")) for p in path)


def _text_diff(label: str, rel: str, old_b: bytes | None, new_b: bytes | None) -> tuple[list[str], int]:
    if old_b == new_b:
        return [], 0
    name = f"{label}.{_fmt_name(rel)}"
    old_text, new_text = (None if b is None else _decode_utf8(b, name) for b in (old_b, new_b))
    # Lua and TOML end a line at "\n" only; str.splitlines() knows eight more ends and drops them, which hid a rule that slipped into a comment.
    if bad := next((c for c in new_text or "" if c not in "\t\n" and unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp")), None):
        raise ApplyError(f"{name} contains the control character {_ascii(bad)}; take it out first")
    old_lines, new_lines = ([] if t is None else t.split("\n") for t in (old_text, new_text))
    size = ["<absent>" if b is None else f"{len(b)} bytes" for b in (old_b, new_b)]
    out, count = [f"{name}: {size[0]} -> {size[1]}"], 0
    for n, line in enumerate(difflib.unified_diff(old_lines, new_lines, lineterm="", n=3)):
        if n < 2:  # the two header lines; a changed line may look like one
            continue
        if line.startswith(("+", "-")):
            count += 1
            if line.startswith("+") and len(line) - 1 > MAX_VALUE_CHARS:
                raise ApplyError(f"changed line in {name} is {len(line) - 1} characters (limit {MAX_VALUE_CHARS}); change it in smaller steps")
        out.append(f"  {_ascii(line)}")
    return out, count


def _is_word_list(val: Any) -> bool:
    return isinstance(val, list) and all(isinstance(x, str) and SAFE_NAME.fullmatch(x) for x in val)


def _expand_caps(val: Any, ceiling: str, default_grant: Any = "all_but_high_harm") -> set[str] | None:
    if val is None:
        return _expand_caps(default_grant, ceiling, "all_but_high_harm")
    if isinstance(val, str):
        base = CAP_PROFILES.get(ceiling)
        if base is None:
            return None
        if val == "all_but_high_harm":
            return set(base - HIGH_HARM_CAPS)
        if val == "all":
            return set(base)
        return None
    return set(val) if _is_word_list(val) else None


def _collect_set_diffs(old_hh: dict[str, Any], new_hh: dict[str, Any]) -> tuple[dict[PathKey, list[str]], set[PathKey]]:
    out: dict[PathKey, list[str]] = {}
    skip: set[PathKey] = set()

    def record(path: PathKey, oset: set[str], nset: set[str]) -> None:
        skip.add(path)
        pname = _fmt_path(path)
        lines: list[str] = []
        for word in sorted(oset - nset):
            lines.append(f"household.{pname}: removed {_ascii(word)}")
        for word in sorted(nset - oset):
            if len(word) > MAX_VALUE_CHARS:
                raise ApplyError(f"value for household.{pname} is {len(word)} characters (limit {MAX_VALUE_CHARS}); change it in smaller steps")
            lines.append(f"household.{pname}: added {_ascii(word)}")
        out[path] = lines

    old_gw_raw = old_hh.get("gateway")
    new_gw_raw = new_hh.get("gateway")
    old_gw: dict[str, Any] = old_gw_raw if isinstance(old_gw_raw, dict) else {}
    new_gw: dict[str, Any] = new_gw_raw if isinstance(new_gw_raw, dict) else {}
    old_def = old_gw.get("attested_adult_caps", "all_but_high_harm")
    new_def = new_gw.get("attested_adult_caps", "all_but_high_harm")
    if isinstance(old_gw_raw, dict) and isinstance(new_gw_raw, dict) and ("attested_adult_caps" in old_gw or "attested_adult_caps" in new_gw):
        oset = _expand_caps(old_gw.get("attested_adult_caps"), "adult")
        nset = _expand_caps(new_gw.get("attested_adult_caps"), "adult")
        if oset is not None and nset is not None and (oset != nset or old_gw.get("attested_adult_caps") == new_gw.get("attested_adult_caps")):
            record(("gateway", "attested_adult_caps"), oset, nset)

    old_devs, new_devs = old_hh.get("devices"), new_hh.get("devices")
    if isinstance(old_devs, list) and isinstance(new_devs, list):
        for i in range(min(len(old_devs), len(new_devs))):
            od, nd = old_devs[i], new_devs[i]
            oa = od.get("attested_accounts") if isinstance(od, dict) else None
            na = nd.get("attested_accounts") if isinstance(nd, dict) else None
            if not (isinstance(oa, dict) and isinstance(na, dict)):
                continue
            for acct in set(oa) & set(na):
                oac, nac = oa[acct], na[acct]
                if not (isinstance(oac, dict) and isinstance(nac, dict)):
                    continue
                if "caps" not in oac and "caps" not in nac:
                    continue
                oset = _expand_caps(oac.get("caps"), str(oac.get("ceiling", "")), old_def)
                nset = _expand_caps(nac.get("caps"), str(nac.get("ceiling", "")), new_def)
                if oset is not None and nset is not None and (oset != nset or oac.get("caps") == nac.get("caps")):
                    record(("devices", i, "attested_accounts", acct, "caps"), oset, nset)

    def walk(o: Any, n: Any, path: PathKey) -> None:
        if path in skip:
            return
        if isinstance(o, dict) and isinstance(n, dict):
            for k in set(o) & set(n):
                cp = (*path, k)
                if cp in skip:
                    continue
                ov, nv = o[k], n[k]
                if k in SET_LIST_KEYS and _is_word_list(ov) and _is_word_list(nv) and (set(ov) != set(nv) or ov == nv):
                    record(cp, set(ov), set(nv))
                else:
                    walk(ov, nv, cp)
        elif isinstance(o, list) and isinstance(n, list):
            for i in range(min(len(o), len(n))):
                walk(o[i], n[i], (*path, i))

    walk(old_hh, new_hh, ())
    return out, skip


def _diff_view(old_hh: dict[str, Any], new_hh: dict[str, Any], old_pol: dict[str, bytes], new_pol: dict[str, bytes],
               old_sat: dict[str, bytes], new_sat: dict[str, bytes], kdiff: list[str], base: dict[str, Any]) -> list[str]:
    fo, fn = _flatten(old_hh), _flatten(new_hh)
    has_base = isinstance(base.get("household"), dict) and bool(base["household"])
    bh_map = base.get("household", {}) if has_base else {}
    set_lines, set_skip = _collect_set_diffs(old_hh, new_hh)
    normal: list[str] = []
    last: list[str] = []
    count = 0

    def under_set(path: PathKey) -> bool:
        return any(len(path) >= len(sp) and path[:len(sp)] == sp for sp in set_skip)

    for sp in sorted(set_lines, key=_sort_key):
        lines = set_lines[sp]
        if not lines:
            continue
        (last if _is_last(sp) else normal).extend(lines)
        count += len(lines)
    for path in sorted(set(fo) | set(fn), key=_sort_key):
        if under_set(path):
            continue
        in_o, in_n = path in fo, path in fn
        ov, nv = fo.get(path), fn.get(path)
        if in_o and in_n and _same_val(ov, nv):
            continue
        pname = _fmt_path(path)
        secret = bool(path) and isinstance(path[-1], str) and path[-1].lower() in SECRET_FIELDS
        if secret:
            line = f"household.{pname}: {'set' if not in_o else 'removed' if not in_n else 'changed'}"
        else:
            if in_n and len(nraw := _raw_text(nv)) > MAX_VALUE_CHARS:
                raise ApplyError(f"value for household.{pname} is {len(nraw)} characters (limit {MAX_VALUE_CHARS}); change it in smaller steps")
            line = f"household.{pname}: {'<absent>' if not in_o else _ascii(ov)} -> {'<absent>' if not in_n else _ascii(nv)}"
        bk = _base_key(path)
        if bh := bh_map.get(bk):
            if in_o and _sha(_jbytes(ov, pname)) != bh:
                if in_n and _sha(_jbytes(nv, pname)) == bh:
                    line += " (the page still has the old value; using the draft would set it back)"
                elif not in_n:
                    line += " (changed outside the page; using the draft would remove it)"
        elif has_base and in_o and not in_n:
            line += " (added outside the page; using the draft would remove it)"
        (last if _is_last(path) else normal).append(line)
        count += 1
    for label, om, nm in (("satellite", old_sat, new_sat), ("policy", old_pol, new_pol)):
        for r in sorted(set(om) | set(nm)):
            if om.get(r) != nm.get(r):
                dlines, dc = _text_diff(label, r, om.get(r), nm.get(r))
                last.extend(dlines)
                count += dc
    last.extend(kdiff)
    count += len(kdiff)
    if count > MAX_DIFF_LINES:
        raise ApplyError(f"too many changes ({count} changed lines, limit {MAX_DIFF_LINES}); change them in smaller steps")
    if count == 0:
        return []
    return [f"{count} change{'s' if count != 1 else ''}:", *normal, *last]


def _hashes(hh: dict[str, Any], pol: dict[str, bytes], sat: dict[str, bytes], sec: bytes | None) -> tuple[str, str, str, str, str]:
    hh_sha = _sha(json.dumps(_policy_dir(hh, None)[0], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())
    pol_sha = _sha("".join(f"{k}\0{_sha(v)}\n" for k, v in sorted(pol.items())).encode())
    sat_sha = _sha("".join(f"{k}\0{_sha(v)}\n" for k, v in sorted(sat.items())).encode())
    sec_sha = _sha(sec or b"")
    return hh_sha, pol_sha, sat_sha, sec_sha, _sha(f"{hh_sha}\n{pol_sha}\n{sat_sha}\n{sec_sha}".encode())


def _hh_stat(dfd: int) -> os.stat_result | None:
    try:
        st = os.lstat("household.json", dir_fd=dfd)
    except OSError:
        return None
    return st if stat.S_ISREG(st.st_mode) else None


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _valid_stamp(stamp: Any) -> bool:
    if not isinstance(stamp, dict):
        return False
    keys = ("digest", "household_sha", "policies_sha", "satellites_sha", "secrets_sha", "page_secrets_sha")
    if not all(isinstance(stamp.get(k), str) and _HEX64.fullmatch(stamp[k]) for k in keys):
        return False
    want = _sha(f"{stamp['household_sha']}\n{stamp['policies_sha']}\n{stamp['satellites_sha']}\n{stamp['secrets_sha']}".encode())
    return stamp["digest"] == want


def _stamp_fits(stamp: Any, hh_sha: str, pol_sha: str, sat_sha: str, sec_sha: str, hh_stat: os.stat_result | None) -> bool:
    if not _valid_stamp(stamp):
        return False
    applied_at = stamp.get("applied_at")
    if not isinstance(applied_at, (int, float)) or isinstance(applied_at, bool) or not math.isfinite(applied_at) or applied_at > time.time():
        return False
    if (stamp["household_sha"], stamp["policies_sha"], stamp["satellites_sha"], stamp["secrets_sha"]) != (hh_sha, pol_sha, sat_sha, sec_sha):
        return False
    if hh_stat is not None:
        if not all(_is_int(stamp.get(k)) for k in ("household_mtime_ns", "household_size", "household_ino")):
            return False
        if (stamp["household_mtime_ns"], stamp["household_size"], stamp["household_ino"]) != (hh_stat.st_mtime_ns, hh_stat.st_size, hh_stat.st_ino):
            return False
    return True


def _boot_id() -> str:
    with contextlib.suppress(OSError), open("/proc/sys/kernel/random/boot_id", encoding="utf-8") as f:
        return f.read().strip()
    return ""


def _stamp_for(
    hh: dict[str, Any],
    pol: dict[str, bytes],
    sat: dict[str, bytes],
    sec: bytes | None,
    psec: bytes | None,
    *,
    hh_stat: os.stat_result | None = None,
    use_file_time: bool = False,
    psec_sha_override: str | None = None,
    keep_time_from: dict[str, Any] | None = None,
) -> dict[str, Any]:
    hh_sha, pol_sha, sat_sha, sec_sha, digest = _hashes(hh, pol, sat, sec)
    psec_sha = psec_sha_override if psec_sha_override is not None else _sha(psec or b"")
    if keep_time_from is not None:
        boot_id = keep_time_from.get("boot_id") if isinstance(keep_time_from.get("boot_id"), str) else ""
        mono_us = keep_time_from.get("monotonic_us") if _is_int(keep_time_from.get("monotonic_us")) else 0
        applied_at = float(keep_time_from["applied_at"])
    else:
        boot_id = _boot_id()
        if use_file_time and hh_stat is not None:
            applied_at = hh_stat.st_mtime
            now_wall, now_mono = time.time(), time.monotonic()
            mono_us = max(1, int((now_mono - (now_wall - applied_at)) * 1_000_000)) if applied_at <= now_wall else 0
        else:
            applied_at = time.time()
            mono_us = int(time.monotonic() * 1_000_000)
    out: dict[str, Any] = {
        "digest": digest, "household_sha": hh_sha, "policies_sha": pol_sha,
        "satellites_sha": sat_sha, "secrets_sha": sec_sha, "page_secrets_sha": psec_sha, "boot_id": boot_id,
        "monotonic_us": mono_us, "applied_at": applied_at,
    }
    if hh_stat is not None:
        out.update(household_mtime_ns=hh_stat.st_mtime_ns, household_size=hh_stat.st_size, household_ino=hh_stat.st_ino)
    return out


def _base_for(hh: dict[str, Any], pol: dict[str, bytes], sat: dict[str, bytes]) -> dict[str, Any]:
    return {"household": {_base_key(k): _sha(_jbytes(v, _fmt_path(k))) for k, v in _flatten(hh).items()},
            "policies": {k: _sha(v) for k, v in sorted(pol.items())}, "satellites": {k: _sha(v) for k, v in sorted(sat.items())}}


def _core_check(hh: dict[str, Any], pol_rel: str | None, pol: dict[str, bytes], sat: dict[str, bytes],
                key_names: list[str], core_py: str, core_dir: str, check_user: str) -> None:
    if not os.path.isfile(core_py) or not os.path.isdir(core_dir):
        raise ApplyError(f"core python/dir missing: {_ascii(core_py)} / {_ascii(core_dir)}")
    pw = pwd.getpwnam(check_user) if os.geteuid() == 0 else None
    stage = tempfile.mkdtemp(prefix="onmysayso-check-")
    try:
        os.chmod(stage, 0o700)

        def prep(p: str) -> None:
            cur = stage
            for part in os.path.relpath(p, stage).split(os.sep):
                if part and part != ".":
                    cur = os.path.join(cur, part)
                    os.makedirs(cur, mode=0o700, exist_ok=True)
                    os.chmod(cur, 0o700)

        def put_s(p: str, data: bytes) -> None:
            parent = os.path.dirname(p)
            prep(parent)
            with _odir(parent) as pfd:
                fd = os.open(os.path.basename(p), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=pfd)
                try:
                    view, sent = memoryview(data), 0
                    while sent < len(view):
                        sent += os.write(fd, view[sent:])
                    os.fchmod(fd, 0o600)
                finally:
                    os.close(fd)

        spol = os.path.join(stage, pol_rel or "policies")
        for d in (os.path.join(stage, "creds"), spol, os.path.join(stage, "satellites")):
            prep(d)
        for rel, data in pol.items():
            put_s(os.path.join(stage, "policies", *rel.split("/")), data)
        for name, data in sat.items():
            put_s(os.path.join(stage, "satellites", name), data)
        doc = _jload(_jbytes(hh, "household.json"), "household.json")
        if pol_rel is not None and isinstance(doc.get("policy"), dict):
            doc["policy"]["dir"] = spol
        creds = os.path.join(stage, "creds", "household.json")
        put_s(creds, _jbytes(doc, "household.json"))
        # Hand the directory tree over only after every file is written and closed; stage itself last.
        if pw:
            for root_d, dirs, files in os.walk(stage, topdown=False, followlinks=False):
                for fn in files:
                    fp = os.path.join(root_d, fn)
                    os.chmod(fp, 0o600)
                    os.chown(fp, pw.pw_uid, pw.pw_gid)
                for dn in dirs:
                    dp = os.path.join(root_d, dn)
                    os.chmod(dp, 0o700)
                    os.chown(dp, pw.pw_uid, pw.pw_gid)
            os.chmod(stage, 0o700)
            os.chown(stage, pw.pw_uid, pw.pw_gid)
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": stage, "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"}
        env |= {n: f"placeholder-{i}" for i, n in enumerate(sorted(set(key_names))) if not _forbidden(n)}
        env.update({"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        code = ("import os,resource,sys,tomllib\nlim=int(sys.argv[4])\n"
                "_,hard=resource.getrlimit(resource.RLIMIT_AS)\n"
                "cap=lim if hard==resource.RLIM_INFINITY else min(lim,hard)\n"
                "try:\n resource.setrlimit(resource.RLIMIT_AS,(cap,cap))\n"
                "except (OSError,ValueError):\n if sys.platform=='linux': raise\n"
                "sys.path.insert(0,sys.argv[1])\n"
                "for n in sorted(os.listdir(sys.argv[3])):\n if n.endswith('.toml'): tomllib.loads(open(os.path.join(sys.argv[3],n),'rb').read().decode('utf-8'))\n"
                "from household.config import load_config\nload_config(sys.argv[2],environ=os.environ)\n")
        kw: dict[str, Any] = {
            "env": env, "capture_output": True, "text": True, "timeout": CHECK_TIMEOUT_S,
            "cwd": stage, "stdin": subprocess.DEVNULL, "start_new_session": True,
        }
        if pw:
            kw.update(user=pw.pw_uid, group=pw.pw_gid, extra_groups=[])
        proc = subprocess.run([core_py, "-I", "-c", code, core_dir, creds, os.path.join(stage, "satellites"), str(CHECK_MEMORY_BYTES)], **kw)
        if proc.returncode != 0:
            last = ((proc.stderr or proc.stdout).strip().splitlines() or ["validation failed"])[-1].replace(stage, "<staging>")
            if last.split(":", 1)[0].strip() == "MemoryError":
                raise ApplyError(f"core check ran out of memory (limit {CHECK_MEMORY_BYTES // (1024 * 1024)} MiB address space); the settings were not refused")
            raise ApplyError(f"core refused configuration: {_ascii(last)}")
    except subprocess.TimeoutExpired:
        raise ApplyError(f"core check timed out after {CHECK_TIMEOUT_S}s") from None
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _snap(dfd: int) -> dict[str, Any]:
    return {"household": _read_reg(dfd, "household.json", nlink=False), "secrets": _read_reg(dfd, "secrets.env", nlink=False),
            "base": _read_reg(dfd, BASE_FILE, nlink=False), "stamp": _read_reg(dfd, STAMP_FILE, nlink=False),
            "policies": _walk(dfd, "policies", ".lua", validate=True), "satellites": _walk(dfd, "satellites", ".toml", validate=True)}


def _restore(dfd: int, snap: dict[str, Any]) -> None:
    _sync(dfd, "policies", snap["policies"], ".lua")
    _sync(dfd, "satellites", snap["satellites"], ".toml")
    for name, key, mode in (("secrets.env", "secrets", 0o600), ("household.json", "household", 0o600), (BASE_FILE, "base", 0o600), (STAMP_FILE, "stamp", 0o644)):
        if snap[key] is not None:
            _put(dfd, name, snap[key], mode)
        else:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(name, dir_fd=dfd)
    os.fsync(dfd)


def _save_backup(dfd: int, snap: dict[str, Any], changes: list[str]) -> None:
    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "changes": changes,
           **{k: None if snap[k] is None else snap[k].decode("utf-8") for k in ("household", "secrets", "base", "stamp")},
           "policies": {k: v.decode("utf-8") for k, v in snap["policies"].items()},
           "satellites": {k: v.decode("utf-8") for k, v in snap["satellites"].items()}}
    with _odir(BACKUPS_DIR, dfd, create=True, mode=0o700) as bdir:
        os.fchmod(bdir, 0o700)
        _put(bdir, f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{time.time_ns() % 1_000_000_000:09d}-{os.urandom(2).hex()}.json", _jbytes(rec, "backup"), 0o600)
        for old in sorted(e for e in os.listdir(bdir) if e.endswith(".json") and not e.startswith("."))[:-MAX_BACKUPS]:
            os.unlink(old, dir_fd=bdir)
        os.fsync(bdir)


def _write_page(data: dict[str, Any]) -> None:
    with _odir(data["source"], mode=0o700) as r:
        _put(r, "household.json", data["household"].encode(), 0o600)
        _sync(r, "policies", {k: v.encode() for k, v in data["policies"].items()}, ".lua", ensure=True, dmode=0o700, fmode=0o600)
        _sync(r, "satellites", {k: v.encode() for k, v in data["satellites"].items()}, ".toml", ensure=True, dmode=0o700, fmode=0o600)
        with _odir("admin", r, create=True, mode=0o700) as a:
            _put(a, "applied-stamp.json", _jbytes(data["stamp"], "applied-stamp.json"), 0o600)
            if data["consume_deleted"]:
                _put(a, "deleted-keys.json", b"[]\n", 0o600)
                _put(a, "deleted-files.json", b"{}\n", 0o600)


def _refresh_page(source: str, page_user: str, hh: dict[str, Any], pol: dict[str, bytes], sat: dict[str, bytes], stamp: dict[str, Any], *, consume_deleted: bool) -> None:
    payload = _jbytes({"source": source, "household": _jbytes(_policy_dir(hh, None)[0], "household.json").decode(),
                       "policies": {k: v.decode() for k, v in pol.items()}, "satellites": {k: v.decode() for k, v in sat.items()},
                       "stamp": stamp, "consume_deleted": consume_deleted}, "refresh")
    kw: dict[str, Any] = {"input": payload.decode(), "capture_output": True, "text": True, "timeout": 15, "start_new_session": True}
    if os.geteuid() == 0:
        pw = pwd.getpwnam(page_user)
        kw.update(user=pw.pw_uid, group=pw.pw_gid, extra_groups=[])
    proc = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--write-page-stdin"], **kw)
    if proc.returncode != 0:
        raise ApplyError(f"could not update page folder: {_ascii((proc.stderr or proc.stdout).strip())}")


def _commit(dfd: int, prev: dict[str, Any], new_hh: dict[str, Any], pol_rel: str | None, pol: dict[str, bytes], sat: dict[str, bytes],
            sec: bytes | None, psec: bytes | None, key_names: list[str], diff: list[str], args: argparse.Namespace, *, consume_deleted: bool) -> int:
    if not diff:
        print("No changes.")
        hh_stat = _hh_stat(dfd)
        prev_stamp: dict[str, Any] | None = None
        if prev["stamp"]:
            with contextlib.suppress(ApplyError):
                loaded = _jload(prev["stamp"], STAMP_FILE)
                prev_stamp = loaded if isinstance(loaded, dict) else None
        hh_sha, pol_sha, sat_sha, sec_sha, _ = _hashes(new_hh, pol, sat, sec)
        keep = prev_stamp if _stamp_fits(prev_stamp, hh_sha, pol_sha, sat_sha, sec_sha, hh_stat) else None
        psec_ovr = None if consume_deleted else (prev_stamp["page_secrets_sha"] if _valid_stamp(prev_stamp) and prev_stamp and prev_stamp["secrets_sha"] == sec_sha else None)
        stamp = _stamp_for(new_hh, pol, sat, sec, psec, hh_stat=hh_stat, use_file_time=True, psec_sha_override=psec_ovr, keep_time_from=keep)
        _put(dfd, STAMP_FILE, _jbytes(stamp, STAMP_FILE), 0o644)
        os.fsync(dfd)
        try:
            _refresh_page(args.source, args.page_user, new_hh, pol, sat, stamp, consume_deleted=consume_deleted)
        except (ApplyError, OSError, subprocess.SubprocessError) as exc:
            print(f"No changes, but the page could not be updated: {_ascii(str(exc) or type(exc).__name__)}")
        return 0
    _core_check(new_hh, pol_rel, pol, sat, key_names, args.core_python, args.core_dir, args.check_user)
    print("\n".join(diff))
    print(f"\nAbove: {diff[0]}")
    if input("Use these settings? type yes: ").strip() != "yes":
        print("Cancelled. Nothing changed.")
        return 1
    hh_b, base_b = _jbytes(new_hh, "household.json"), _jbytes(_base_for(new_hh, pol, sat), BASE_FILE)
    _save_backup(dfd, prev, diff[1:])
    try:
        _sync(dfd, "policies", pol, ".lua", ensure=(pol_rel is not None))
        _sync(dfd, "satellites", sat, ".toml")
        if sec is not None:
            _put(dfd, "secrets.env", sec, 0o600)
        _put(dfd, "household.json", hh_b, 0o600)
        _put(dfd, BASE_FILE, base_b, 0o600)
        stamp = _stamp_for(new_hh, pol, sat, sec, psec, hh_stat=_hh_stat(dfd))
        _put(dfd, STAMP_FILE, _jbytes(stamp, STAMP_FILE), 0o644)
        os.fsync(dfd)
    except BaseException:
        _restore(dfd, prev)
        raise
    try:
        _refresh_page(args.source, args.page_user, new_hh, pol, sat, stamp, consume_deleted=consume_deleted)
        print("Applied.")
    except (ApplyError, OSError, subprocess.SubprocessError) as exc:
        print(f"Applied, but the page could not be updated: {_ascii(str(exc) or type(exc).__name__)}")
    try:
        if input(f"Restart {args.core_unit} now? yes/no: ").strip() == "yes":
            subprocess.run(["systemctl", "restart", args.core_unit], check=False)
    except (EOFError, KeyboardInterrupt):
        print("\nSettings are applied; not restarting.")
    return 0


def _merge_files(dm: dict[str, bytes], sm: dict[str, bytes], seen: dict[str, str], marked: dict[str, str]) -> dict[str, bytes]:
    return dict(sm) | {r: d for r, d in dm.items() if r not in sm and marked.get(r) != _sha(d) and seen.get(r) != _sha(d)}


@contextlib.contextmanager
def _lock(dest: str) -> Iterator[int]:
    with _odir(dest, create=True, mode=0o755) as dfd:
        lfd = os.open(LOCK_FILE, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600, dir_fd=dfd)
        try:
            fcntl.flock(lfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield dfd
        except BlockingIOError:
            raise ApplyError("another onmysayso-admin-apply run is already in progress") from None
        finally:
            os.close(lfd)


def run_apply(args: argparse.Namespace) -> int:
    with _odir(args.source) as sfd:
        uid, budget = os.fstat(sfd).st_uid, [0]
        if (raw_hh := _read_reg(sfd, "household.json", uid=uid)) is None:
            raise ApplyError("missing household.json in source folder")
        budget[0] += len(raw_hh)
        src_hh = _jload(raw_hh, "household.json")
        if not isinstance(src_hh, dict) or not isinstance(src_hh.get("devices"), list) or not all(isinstance(d, dict) for d in src_hh["devices"]):
            raise ApplyError("household.json must be an object with a devices list")
        _check_keys(src_hh)
        raw_sec = _read_reg(sfd, "secrets.env", uid=uid)
        budget[0] += len(raw_sec or b"")
        src_pol, src_sat = _walk(sfd, "policies", ".lua", uid=uid, check=True, budget=budget), _walk(sfd, "satellites", ".toml", uid=uid, check=True, budget=budget)
        del_keys, del_files = set(), {}
        with contextlib.suppress(FileNotFoundError), _odir("admin", sfd) as afd:
            if (dk := _read_reg(afd, "deleted-keys.json", uid=uid, limit=16384)) is not None:
                items = _jload(dk, "deleted-keys.json")
                if not isinstance(items, list) or not all(isinstance(x, str) and ENV_NAME.fullmatch(x) for x in items):
                    raise ApplyError("admin/deleted-keys.json must be a list of variable names")
                del_keys = set(items)
            if (df := _read_reg(afd, "deleted-files.json", uid=uid, limit=65536)) is not None and isinstance(obj := _jload(df, "deleted-files.json"), dict):
                del_files = {k: v for k, v in obj.items() if isinstance(v, dict)}
    with _lock(args.dest) as dfd:
        prev = _snap(dfd)
        old_hh = _jload(prev["household"], "dest household.json") if prev["household"] else {}
        base = _jload(prev["base"], BASE_FILE) if prev["base"] else {}
        if bad := [r for r in sorted(_env_refs(src_hh)) if _forbidden(r)]:
            raise ApplyError(f"household.json references forbidden variable {_ascii(bad[0])}")
        allowed = frozenset(k for k in (ALLOWED_ENV_KEYS | _env_refs(old_hh)) if not _forbidden(k))
        new_sec, merged_sec, kdiff = _merge_secrets(prev["secrets"], raw_sec, del_keys, allowed)
        new_hh, pol_rel = _policy_dir(src_hh, os.path.abspath(args.dest))
        new_pol = _merge_files(prev["policies"], src_pol, base.get("policies", {}), del_files.get("policies", {}))
        new_sat = _merge_files(prev["satellites"], src_sat, base.get("satellites", {}), del_files.get("satellites", {}))
        diff = _diff_view(old_hh, new_hh, prev["policies"], new_pol, prev["satellites"], new_sat, kdiff, base)
        return _commit(dfd, prev, new_hh, pol_rel, new_pol, new_sat, new_sec, raw_sec, list(merged_sec), diff, args, consume_deleted=True)


def _has_draft(source: str, hh: dict[str, Any], pol: dict[str, bytes], sat: dict[str, bytes]) -> bool:
    try:
        with _odir(source) as sfd:
            uid = os.fstat(sfd).st_uid
            raw_hh = _read_reg(sfd, "household.json", uid=uid)
            src_pol = _walk(sfd, "policies", ".lua", uid=uid)
            src_sat = _walk(sfd, "satellites", ".toml", uid=uid)
            with contextlib.suppress(FileNotFoundError), _odir("admin", sfd) as afd:
                if (dk := _read_reg(afd, "deleted-keys.json", uid=uid, limit=16384)) is not None and _jload(dk, "deleted-keys.json"):
                    return True
                if (df := _read_reg(afd, "deleted-files.json", uid=uid, limit=65536)) is not None:
                    dfo = _jload(df, "deleted-files.json")
                    if isinstance(dfo, dict) and any(bool(v) for v in dfo.values()):
                        return True
    except FileNotFoundError:
        return False
    except (ApplyError, OSError):
        return True
    if raw_hh is None:
        return bool(src_pol or src_sat)
    try:
        src_norm = json.dumps(_policy_dir(_jload(raw_hh, "household.json"), None)[0], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        dst_norm = json.dumps(_policy_dir(hh, None)[0], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except ApplyError:
        return True
    return src_norm != dst_norm or src_pol != pol or src_sat != sat


def run_undo(args: argparse.Namespace) -> int:
    with _lock(args.dest) as dfd:
        items: list[tuple[str, str, list[str]]] = []
        try:
            with _odir(BACKUPS_DIR, dfd) as bdir:
                for n in sorted((e for e in os.listdir(bdir) if e.endswith(".json") and not e.startswith(".")), reverse=True):
                    try:
                        if (r := _read_reg(bdir, n, nlink=False, limit=MAX_BACKUP_BYTES)) is None:
                            continue
                        rec = _jload(r, n)
                        if not isinstance(rec, dict):
                            raise ApplyError(f"backup {_fmt_name(n)} is not an object")
                        items.append((n, str(rec.get("at", n)), [str(c) for c in rec.get("changes", [])[:3] if isinstance(c, str)]))
                    except ApplyError as exc:
                        print(f"(skipping unreadable backup {_fmt_name(n)}: {_ascii(str(exc))})")
        except FileNotFoundError:
            pass
        if not items:
            raise ApplyError("no backups available to undo")
        for i, (_, at, chg) in enumerate(items, 1):
            print(f"{i}. {_ascii(at)}  {', '.join(_ascii(c.strip()) for c in chg) or 'settings'}")
        pick = input(f"Pick a backup (1-{len(items)}): ").strip()
        if not pick.isdigit() or not (1 <= int(pick) <= len(items)):
            raise ApplyError("invalid selection")
        chosen = items[int(pick) - 1][0]
        with _odir(BACKUPS_DIR, dfd) as bdir:
            raw_rec = _read_reg(bdir, chosen, nlink=False, limit=MAX_BACKUP_BYTES)
        if raw_rec is None:
            raise ApplyError(f"backup {_fmt_name(chosen)} disappeared")
        rec = _jload(raw_rec, chosen)
        prev = _snap(dfd)
        old_hh = _jload(prev["household"], "dest household.json") if prev["household"] else {}
        new_hh, pol_rel = _policy_dir(_jload(rec["household"].encode(), "backup"), os.path.abspath(args.dest)) if rec.get("household") else ({}, None)
        t_pol = {k: v.encode() for k, v in rec.get("policies", {}).items()}
        t_sat = {k: v.encode() for k, v in rec.get("satellites", {}).items()}
        t_sec = None if rec.get("secrets") is None else rec["secrets"].encode()
        _, os_m = _parse_secrets(prev["secrets"], strict=False)
        _, ns_m = _parse_secrets(t_sec, strict=False)
        kdiff = ([f"key.{k}: {'set' if k not in os_m else 'removed' if k not in ns_m else 'changed'}" for k in sorted(set(os_m) | set(ns_m)) if os_m.get(k) != ns_m.get(k)]
                 if t_sec is not None else [])
        removed_keys = sorted(set(os_m) - set(ns_m)) if t_sec is not None else []
        still_on_page: list[str] = []
        if removed_keys:
            with contextlib.suppress(ApplyError, OSError), _odir(args.source) as sfd:
                psec_raw = _read_reg(sfd, "secrets.env", uid=os.fstat(sfd).st_uid)
                _, psec_m = _parse_secrets(psec_raw, strict=False)
                still_on_page = [k for k in removed_keys if k in psec_m]
        diff = _diff_view(old_hh, new_hh, prev["policies"], t_pol, prev["satellites"], t_sat, kdiff, {})
        rc = _commit(dfd, prev, new_hh, pol_rel, t_pol, t_sat, t_sec, None, list(ns_m), diff, args, consume_deleted=False)
        if rc == 0 and still_on_page:
            for k in still_on_page:
                print(f"Note: key.{_ascii(k)} was removed here, but the page still holds this key; remove it there too.")
        return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate and apply household-admin drafts (root terminal only).")
    for flag, dflt in (("--source", "/var/lib/onmysayso-admin"), ("--dest", "/etc/onmysayso"), ("--core-python", "/opt/onmysayso/.venv/bin/python"),
                       ("--core-dir", "/opt/onmysayso/core-py"), ("--check-user", "nobody"), ("--page-user", "onmysayso-admin"), ("--core-unit", "onmysayso-core.service")):
        ap.add_argument(flag, default=dflt)
    ap.add_argument("--undo", action="store_true")
    ap.add_argument("--refresh-page", action="store_true")
    ap.add_argument("--write-page-stdin", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    try:
        if args.write_page_stdin:
            _write_page(_jload(sys.stdin.buffer.read(), "refresh"))
            return 0
        if os.geteuid() != 0:
            raise ApplyError("must run as root")
        if args.refresh_page:
            with _lock(args.dest) as dfd:
                snap = _snap(dfd)
                hh = _jload(snap["household"], "household.json") if snap["household"] else {}
                if _has_draft(args.source, hh, snap["policies"], snap["satellites"]):
                    if not (sys.stdin.isatty() and sys.stdout.isatty()):
                        raise ApplyError("page has unapplied changes; run --refresh-page in a real terminal to confirm overwrite")
                    if input("The page has unapplied changes. Overwrite them? type yes: ").strip() != "yes":
                        print("Cancelled. Nothing changed.")
                        return 1
                hh_stat = _hh_stat(dfd)
                prev_stamp: dict[str, Any] | None = None
                if snap["stamp"]:
                    with contextlib.suppress(ApplyError):
                        loaded = _jload(snap["stamp"], STAMP_FILE)
                        prev_stamp = loaded if isinstance(loaded, dict) else None
                hh_sha, pol_sha, sat_sha, sec_sha, _ = _hashes(hh, snap["policies"], snap["satellites"], snap["secrets"])
                if _stamp_fits(prev_stamp, hh_sha, pol_sha, sat_sha, sec_sha, hh_stat) and prev_stamp is not None:
                    stamp = prev_stamp
                else:
                    psec_raw: bytes | None = None
                    with contextlib.suppress(ApplyError, OSError), _odir(args.source) as sfd:
                        psec_raw = _read_reg(sfd, "secrets.env", uid=os.fstat(sfd).st_uid)
                    if psec_raw is not None and psec_raw == snap["secrets"]:
                        psec, psec_ovr = psec_raw, None
                    elif _valid_stamp(prev_stamp) and prev_stamp is not None and prev_stamp["secrets_sha"] == sec_sha:
                        psec, psec_ovr = None, prev_stamp["page_secrets_sha"]
                    else:
                        psec, psec_ovr = None, None
                    stamp = _stamp_for(hh, snap["policies"], snap["satellites"], snap["secrets"], psec, hh_stat=hh_stat, use_file_time=True, psec_sha_override=psec_ovr)
                _refresh_page(args.source, args.page_user, hh, snap["policies"], snap["satellites"], stamp, consume_deleted=False)
                _put(dfd, BASE_FILE, _jbytes(_base_for(hh, snap["policies"], snap["satellites"]), BASE_FILE), 0o600)
                if stamp is not prev_stamp:
                    _put(dfd, STAMP_FILE, _jbytes(stamp, STAMP_FILE), 0o644)
            return 0
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise ApplyError("must run in a real terminal (stdin and stdout must be TTYs)")
        return run_undo(args) if args.undo else run_apply(args)
    except KeyboardInterrupt:
        print("onmysayso-admin-apply: Cancelled. Nothing changed.", file=sys.stderr)
        return 1
    except (ApplyError, OSError, EOFError, RecursionError) as exc:
        msg = "JSON nested too deeply" if isinstance(exc, RecursionError) else (str(exc) or type(exc).__name__)
        print(f"onmysayso-admin-apply: {_ascii(msg)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
