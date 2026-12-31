"""Turn a site file and manifests into per-host step lists for the engine."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

from onmysayso_infra.components import order
from onmysayso_infra.components import variables as config_variables
from onmysayso_infra.config_types import interpolate, type_problem
from onmysayso_infra.engine import Step
from onmysayso_infra.manifest import Manifest
from onmysayso_infra.site import Site, SiteError


class SetupError(ValueError):
    """The site and the manifests cannot be turned into a plan. Names a component and a key, never a value."""


def _fill(value: Any, variables: Mapping[str, Any]) -> Any:
    if isinstance(value, str):
        return interpolate(value, variables)
    if isinstance(value, list):
        return [_fill(v, variables) for v in value]
    return value


def component_variables(site: Site, manifests: Mapping[str, Manifest], cid: str) -> dict[str, Any]:
    try:
        return config_variables(site, manifests, cid)
    except SiteError as e:
        raise SetupError(str(e)) from e


_SAFE = re.compile(r"[A-Za-z0-9._:/@+=,\[\]-]*")   # includes [ ] for IPv6 literals in URLs   # what may appear in a unit file, a config file or an argument unquoted


def _local_endpoint(url: str) -> bool:
    """Loopback or a private/link-local IP literal. A host NAME is not provably local, so it needs the explicit opt-in."""
    host = urlsplit(url).hostname or ""
    try:
        a = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(a, ipaddress.IPv6Address) and a.ipv4_mapped is not None:   # Python 3.12 calls ::ffff:0:0/96 private whatever it maps; judge the IPv4 inside
        a = a.ipv4_mapped
    if isinstance(a, ipaddress.IPv6Address) and (a.sixtofour is not None or a.teredo is not None):
        return False   # tunnel addresses (6to4, Teredo) embed a routable IPv4: not provably local, so they need the opt-in
    return a.is_loopback or a.is_private or a.is_link_local


def _validate(cid: str, m: Manifest, variables: Mapping[str, Any]) -> None:
    """Check every setting against its declared type before it is placed in a path, a file or an argument. Names the setting, never its value."""
    for k in m.config:
        if k.key not in variables:
            continue
        v = variables[k.key]
        if type_problem(k.type, k.values, v):
            raise SetupError(f"{cid}: setting {k.key!r} is not a valid {k.type}")
        if isinstance(v, str) and v != k.default and not _SAFE.fullmatch(v):   # a manifest default is reviewed code; a site value is not
            raise SetupError(f"{cid}: setting {k.key!r} may use letters, digits and . _ : / @ + = , - only (spaces, quotes, % and $ would change how it is read in a unit or config file)")
        if isinstance(v, str) and re.search(r"CHANGE-?ME", v, re.I):
            raise SetupError(f"{cid}: setting {k.key!r} still holds a placeholder; edit the site file")
        if cid != "household-admin" and k.key == "bind" and ":" in str(v):
            raise SetupError(f"{cid}: setting 'bind' must be an IPv4 address")
        if k.key == "llm_url" and not _local_endpoint(str(v)) and not variables.get("llm_remote_ok"):
            raise SetupError(f"{cid}: llm_url points outside this machine and the private network, and the core sends EVERY turn there, including private, off-the-record and guest turns. "
                             "If that is really what you want, set llm_remote_ok = true in the site file.")
        if k.key == "decisions_local_url" and v != "none":
            if type_problem("url", (), v):
                raise SetupError(f"{cid}: setting 'decisions_local_url' is not a valid url")
            if not _local_endpoint(str(v)):
                raise SetupError(f"{cid}: decisions_local_url must be on this machine or a private network")
            u = urlsplit(str(v))
            if u.username or u.password or u.query or u.fragment:
                raise SetupError(f"{cid}: setting 'decisions_local_url' may not carry credentials, a query string or a fragment")
        if k.type == "url":
            u = urlsplit(str(v))
            if u.username or u.password or u.query or u.fragment:
                raise SetupError(f"{cid}: setting {k.key!r} may not carry credentials, a query string or a fragment (they would be written to files other users can read)")
    if cid == "household-admin":
        bind = str(variables.get("bind", "127.0.0.1"))
        try:
            is_loopback = bind == "localhost" or ipaddress.ip_address(bind).is_loopback
        except ValueError:
            raise SetupError("household-admin: setting 'bind' must be localhost or an IP address") from None
        if not is_loopback and str(variables.get("tls", "off")) != "self-signed":
            raise SetupError("household-admin: non-loopback 'bind' requires tls = \"self-signed\" (plain HTTP on the home network is not allowed)")
        allow_raw = str(variables.get("allow_origin", "none")).strip()
        if allow_raw.lower() not in ("", "none"):
            for item in (p.strip() for p in allow_raw.split(",") if p.strip()):
                u = urlsplit(item)
                if u.scheme not in ("http", "https") or not u.hostname or u.path not in ("", "/") or u.query or u.fragment or u.username:
                    raise SetupError("household-admin: setting 'allow_origin' entries must be http(s)://<name> origins")
                if u.scheme == "http" and u.hostname not in ("localhost", "127.0.0.1", "::1"):
                    raise SetupError("household-admin: setting 'allow_origin' requires https:// for non-loopback origins")
        proxy_raw = str(variables.get("proxy", "none")).strip()
        if proxy_raw.lower() not in ("", "none"):
            for item in (p.strip() for p in proxy_raw.split(",") if p.strip()):
                try:
                    ipaddress.ip_address(item)
                except ValueError:
                    raise SetupError("household-admin: setting 'proxy' entries must be IP addresses") from None
    if cid == "core":
        d_url, d_model = variables.get("decisions_local_url", "none"), variables.get("decisions_local_model", "none")
        if (d_url == "none") != (d_model == "none"):
            raise SetupError("core: decisions_local_url and decisions_local_model must both be set or both be none")
        if variables.get("decisions_router") == "local" and d_url == "none":
            raise SetupError("core: decisions_router='local' requires decisions_local_url and decisions_local_model")
        if "state_dir" in variables and variables["state_dir"] != "/var/lib/onmysayso":
            raise SetupError("core: state_dir must be /var/lib/onmysayso, which matches the service unit's StateDirectory=onmysayso")


def _is_ip(value: str) -> bool:
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return False


def listens(site: Site, manifests: Mapping[str, Manifest], host: str, only: list[str] | None = None) -> list[str]:
    """One line for each component on `host` with a `bind` setting (or the household admin page): who can reach it."""
    out = []
    for cid, placed in site.components.items():
        if placed.host != host or (only and cid not in only) or cid not in manifests:
            continue
        if cid == "household-admin":
            v = component_variables(site, manifests, cid)
            bind = str(v.get("bind", "127.0.0.1"))
            name = str(v.get("mdns_name", "sayso"))
            tls_mode = str(v.get("tls", "off"))
            fallback = v.get("port", 8790)
            user = v.get("service_user", "onmysayso-admin")
            config_dir = v.get("config_dir", "/etc/onmysayso")
            data_dir = v.get("data_dir", "/var/lib/onmysayso-admin")
            is_loopback = bind == "localhost" or (ipaddress.ip_address(bind).is_loopback if _is_ip(bind) else False)
            if is_loopback:
                reach = f"loopback only ({bind}:{fallback}; no plain HTTP on the home network)"
                tls_text = "self-signed TLS (fingerprint in shell)" if tls_mode == "self-signed" else "HTTP on loopback only (use a TLS proxy or SSH tunnel)"
            else:
                names_text = "mDNS disabled" if name == "off" else f"advertises {name}.local (or {name}-2.local if taken) and onmysayso.local"
                reach = f"{bind} https port 443 when free/allowed else {fallback} (port 80 shows an HTTPS guide page with no session), {names_text}"
                tls_text = "self-signed TLS (fingerprint shown in shell only)"
            out.append(
                f"household-admin: user {user} (StateDirectory in {data_dir}; {config_dir} stays root-owned; manual apply only: sudo onmysayso-admin-apply; CAP_NET_BIND_SERVICE only), "
                f"{reach}; {tls_text}."
            )
            continue
        if not any(k.key == "bind" for k in manifests[cid].config):
            continue
        v = component_variables(site, manifests, cid)
        address = ipaddress.ip_address(v["bind"])
        # Matrix clients speak TLS. The speech clients do not.
        way_in = "a TLS proxy on this machine" if cid == "matrix-homeserver" else "an ssh tunnel"
        out.append(f"{cid} listens on {v['bind']} port {v['port']}: " + (
            f"this machine only. Other machines reach it through {way_in}, or need another `bind`." if address.is_loopback else
            "every machine that can reach that address can connect, unencrypted. Limit it with a firewall, or set `bind` to 127.0.0.1 and "
            f"let the others in through {way_in}." + ("" if address.is_unspecified else " Programs on this machine must use that address too.")))
    return out


def steps_for_host(site: Site, manifests: Mapping[str, Manifest], host: str, only: list[str] | None = None) -> list[Step]:
    """Every install step of the components placed on `host`, in dependency order, ids prefixed `component/step`,
    with `${key}` filled from the component's effective config. An unset key is an error that names it."""
    ids = [c for c, p in site.components.items() if p.host == host and (not only or c in only)]
    for c in ids:
        if c not in manifests:
            raise SetupError(f"component {c!r} is in the site file but no manifest has that id")
    steps: list[Step] = []
    for cid in order(manifests, ids):
        m = manifests[cid]
        variables = component_variables(site, manifests, cid)
        _validate(cid, m, variables)
        for s in m.install:
            params = dict(s.params)
            if "content_file" in params:
                params["content"] = (m.path.parent / params.pop("content_file")).read_text()
            try:
                filled = {k: _fill(v, variables) for k, v in params.items()}
            except KeyError as e:   # UnresolvedError is a KeyError subclass
                raise SetupError(f"{cid}: step {s.id!r} uses setting {e.args[0]!r}, which is not set") from None
            steps.append(Step(f"{cid}/{s.id}", s.kind, filled, tuple(f"{cid}/{a}" for a in s.after)))
    return steps
