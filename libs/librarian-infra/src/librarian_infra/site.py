"""The per-site file: hosts and where components run. Uncommitted; it holds locations and settings, never secrets."""

from __future__ import annotations

import ipaddress
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

# The site file holds locations and settings, never a credential: it may be shared. A key whose last word is key, secret,
# token or password (api_token, db_keys) must not carry a string, a number or a list; a value is refused when it contains
# a specific secret shape anywhere in it (a provider prefix, a bearer token, a KEY=value assignment, a JWT, a URL query
# parameter named like a secret). Ordinary long values (model names, digests, wake words) are not secrets.
_SECRETISH = re.compile(r"(^|[._-])(api[_-]?)?(keys?|secrets?|tokens?|passwords?|passwd)$", re.I)
_SECRET_SHAPES = (
    re.compile(r"(?<![A-Za-z0-9])(sk[-_]|ghp_|gho_|xox[abp]-|AKIA)[A-Za-z0-9_-]{8,}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{16,}"),
    re.compile(r"(?i)\b[A-Za-z0-9_]*(?:key|secret|token|password|passwd)\s*[=:]\s*\S{3,}"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}"),
    re.compile(r"(?i)[?&](?:[a-z_-]*(?:key|token|secret|password|passwd)|sig|signature)=[^&\s]+"),
)
_HOSTNAME = re.compile(r"[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?")
_USER = re.compile(r"[a-z_][a-z0-9_-]*")
_PATH = re.compile(r"/[A-Za-z0-9._/-]*")
_PATHKEY = re.compile(r"(^|\.)([A-Za-z0-9_]*_(dirs?|paths?|files?)|secrets_dir|identity_file)$")
_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://")


class SiteError(ValueError):
    pass


def _bad_host(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return False
    except ValueError:
        return not _HOSTNAME.fullmatch(host)


def _check_path(where: str, key: str, value: str) -> None:
    if not _PATH.fullmatch(value) or ".." in value.split("/"):
        raise SiteError(f"{where}: {key!r} must be an absolute path of letters, digits and . _ / - with no '..'")


def _check_value(where: str, key: str, value: Any) -> None:
    """Every string that reaches a command line or a probe is checked here, whatever its key; lists item by item."""
    if isinstance(value, list):
        for item in value:
            _check_value(where, key, item)
        return
    if not isinstance(value, str):
        return
    if any(shape.search(value) for shape in _SECRET_SHAPES):
        raise SiteError(f"{where}: {key!r} holds a value shaped like a secret; keep secrets in a secret file and name it "
                        f"(secrets_dir plus the manifest's file), never in the site file")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise SiteError(f"{where}: {key!r} holds a control character")
    if _PATHKEY.search(key):
        _check_path(where, key, value)
    if _SCHEME.match(value):
        try:
            u = urlsplit(value)
            host, _port = u.hostname, u.port
        except ValueError:
            raise SiteError(f"{where}: {key!r} is not a valid URL") from None
        if u.scheme not in ("http", "https", "ws", "wss") or not host or _bad_host(host) or u.username or u.password:
            raise SiteError(f"{where}: {key!r} must be an http, https, ws or wss URL with a plain host and no credentials")


@dataclass(frozen=True)
class Host:
    name: str
    transport: str
    address: str
    user: str = ""
    identity_file: str = ""   # the private key's path on the controller, never its content


@dataclass(frozen=True)
class Placement:
    component: str
    host: str
    secrets_dir: str = ""
    config: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Site:
    name: str
    hosts: dict[str, Host]
    components: dict[str, Placement]
    path: Path | None = None

    def host_of(self, component: str) -> Host:
        return self.hosts[self.components[component].host]

    def resolved_config(self, component: str, defaults: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
        """The component's site config with `@id.host` and `@id.config.KEY` references replaced. `defaults` are the
        manifests' default values per component, used when the referenced component does not set the key."""
        d = defaults or {}
        return {k: self._value(component, k, frozenset({(component, k)}), d)
                for k in self.components[component].config}

    def _value(self, component: str, key: str, seen: frozenset[tuple[str, str]],
               defaults: Mapping[str, Mapping[str, Any]]) -> Any:
        value = self.components[component].config[key]
        if not (isinstance(value, str) and value.startswith("@")):
            return value
        target, _, rest = value[1:].partition(".")
        if target not in self.components:
            raise SiteError(f"{component}.{key}: reference to unknown component {target!r}")
        if rest == "host":
            return self.host_of(target).address
        if rest.startswith("config."):
            tkey = rest[len("config."):]
            if tkey not in self.components[target].config:
                if tkey in defaults.get(target, {}):
                    return defaults[target][tkey]
                raise SiteError(f"{component}.{key}: {target} has no config key {tkey!r}")
            if (target, tkey) in seen:
                raise SiteError(f"{component}.{key}: reference cycle through {target}.{tkey}")
            return self._value(target, tkey, seen | {(target, tkey)}, defaults)
        raise SiteError(f"{component}.{key}: reference must be @ID.host or @ID.config.KEY")


def _only(table: dict[str, Any], allowed: set[str], where: str) -> None:
    extra = sorted(set(table) - allowed)
    if extra:
        raise SiteError(f"{where}: unknown key {extra[0]!r}")


def _flatten(table: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in table.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        elif isinstance(v, list) and v and all(isinstance(i, dict) for i in v):   # an array of tables
            for n, item in enumerate(v):
                out.update(_flatten(item, f"{prefix}{k}.{n}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def load_site(path: Path) -> Site:
    where = str(path)
    try:
        raw = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise SiteError(f"{where}: cannot read: {type(e).__name__}: {e}") from e
    _only(raw, {"schema", "site", "hosts", "components"}, where)
    if raw.get("schema") != 1:
        raise SiteError(f"{where}: schema must be 1")
    hosts: dict[str, Host] = {}
    for name, h in raw.get("hosts", {}).items():
        _only(h, {"transport", "address", "user", "identity_file", "capabilities"}, f"{where} host {name}")
        transport = h.get("transport")
        if transport not in ("local", "ssh"):
            raise SiteError(f"{where} host {name}: transport must be local or ssh")
        address = h.get("address") or ("127.0.0.1" if transport == "local" else "")
        if not address:
            raise SiteError(f"{where} host {name}: an ssh host needs an address")
        address, user, ident = str(address), str(h.get("user", "")), str(h.get("identity_file", ""))
        if address.startswith("-") or _bad_host(address):
            raise SiteError(f"{where} host {name}: address must be an IP address or a plain host name (got an invalid value)")
        if user and (user.startswith("-") or not _USER.fullmatch(user)):
            raise SiteError(f"{where} host {name}: user must match [a-z_][a-z0-9_-]* and not start with '-'")
        if ident:
            _check_path(f"{where} host {name}", "identity_file", ident)
        hosts[name] = Host(name, transport, address, user, ident)
    comps: dict[str, Placement] = {}
    for cid, c in raw.get("components", {}).items():
        _only(c, {"host", "secrets_dir", "config"}, f"{where} component {cid}")
        if c.get("host") not in hosts:
            raise SiteError(f"{where} component {cid}: host {c.get('host')!r} is not in [hosts]")
        sdir = str(c.get("secrets_dir", ""))
        if sdir:
            _check_path(f"{where} component {cid}", "secrets_dir", sdir)
        flat = _flatten(c.get("config", {}))
        for k, v in flat.items():
            if not isinstance(v, bool) and _SECRETISH.search(k):
                raise SiteError(f"{where} component {cid}: {k!r} looks like a secret; the site file holds only "
                                f"locations: use a secret file (name the setting ..._env or ..._file and point at where "
                                f"the secret lives)")
            _check_value(f"{where} component {cid}", k, v)
        comps[cid] = Placement(cid, c["host"], sdir, flat)
    return Site(str(raw.get("site", "site")), hosts, comps, path)


def find_site_file(explicit: str | None, env: Mapping[str, str], cwd: Path, xdg_config_home: Path) -> Path | None:
    """--site, then $LIBRARIAN_SITE, then ./librarian.site.toml, then $XDG_CONFIG_HOME/librarian/site.toml."""
    if explicit:
        return Path(explicit)
    if env.get("LIBRARIAN_SITE"):
        return Path(env["LIBRARIAN_SITE"])
    for candidate in (cwd / "librarian.site.toml", xdg_config_home / "librarian" / "site.toml"):
        if candidate.is_file():
            return candidate
    return None
