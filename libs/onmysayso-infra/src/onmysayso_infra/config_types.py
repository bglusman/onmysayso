"""Config typing and `${name}` interpolation. Problem text names a key or a type, never a value."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

TYPES = ("string", "int", "bool", "ip", "port", "url", "path", "enum", "duration", "image-digest", "list", "git-sha", "lan-ip", "env-name")
_VAR = re.compile(r"\$\{([^}]+)\}")
_DIGEST = re.compile(r"[^\s@]+@sha256:([0-9a-f]{64})")
_ENV_NAME = re.compile(r"[A-Z_][A-Z0-9_]{0,63}")


class UnresolvedError(KeyError):
    """A `${name}` with no value; `args[0]` is the name."""


def interpolate(text: str, variables: Mapping[str, Any]) -> str:
    def sub(m: re.Match[str]) -> str:
        name = m.group(1)
        if name not in variables:
            raise UnresolvedError(name)
        v = variables[name]
        return str(v).lower() if isinstance(v, bool) else str(v)
    return _VAR.sub(sub, text)


def type_problem(typ: str, values: tuple[Any, ...], value: Any) -> str | None:
    """None when `value` fits `typ`, else a short reason that does not repeat the value."""
    if typ == "string":
        ok = isinstance(value, str) and value != ""
    elif typ == "int":
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif typ == "bool":
        ok = isinstance(value, bool)
    elif typ == "ip":
        try:
            ipaddress.ip_address(value)
            ok = isinstance(value, str)
        except ValueError:
            ok = False
    elif typ == "port":
        ok = isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 65535
    elif typ == "url":
        try:
            u = urlsplit(value) if isinstance(value, str) else None
        except ValueError:  # e.g. an unbalanced IPv6 bracket: a bad value, not a crash
            u = None
        ok = bool(u and u.scheme in ("http", "https", "ws", "wss") and u.netloc)
    elif typ == "lan-ip":
        try:
            a = ipaddress.ip_address(value) if isinstance(value, str) else None
        except ValueError:
            a = None
        ok = a is not None and not (a.is_loopback or a.is_unspecified or a.is_link_local or a.is_multicast)   # an address other devices can reach
    elif typ == "git-sha":
        ok = isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}", value) is not None   # a full commit id; a branch or short sha is not pinned
    elif typ == "env-name":
        ok = isinstance(value, str) and (value == "none" or _ENV_NAME.fullmatch(value) is not None)   # "none" or a variable name, never a key value
    elif typ == "path":
        ok = isinstance(value, str) and value != ""
    elif typ == "duration":
        ok = isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0
    elif typ == "list":
        ok = isinstance(value, list) and bool(value) and all(isinstance(i, str) and i for i in value)
    elif typ == "image-digest":
        m = _DIGEST.fullmatch(value) if isinstance(value, str) else None
        if m and len(set(m.group(1))) == 1:
            return "is a placeholder digest (one repeated character); pin the real one"
        ok = m is not None
    elif typ == "enum":
        return None if value in values else f"must be one of: {', '.join(map(str, values))}"
    else:
        return f"unknown type {typ}"
    return None if ok else f"expected {typ}"
