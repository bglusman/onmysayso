"""Helpers shared by the doctor and the wizard: component ordering and each component's effective settings."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable, Mapping
from typing import Any

from onmysayso_infra.manifest import Manifest
from onmysayso_infra.site import Site, SiteError

# The speech servers a site can place, the installed one first: the core's `auto` takes the first that is there.
SPEECH = {"stt_server": ("wyoming-faster-whisper", "wyoming-stt"), "tts_server": ("wyoming-piper", "wyoming-tts")}
_SERVER = re.compile(r"(\[[0-9a-fA-F:.]+\]|[A-Za-z0-9._-]+):([0-9]{1,5})")


def order(manifests: Mapping[str, Manifest], ids: Iterable[str]) -> list[str]:
    """`ids` in dependency order (a component after everything it depends_on that is also in `ids`), ties by name."""
    ids = list(ids)
    out: list[str] = []

    def visit(i: str) -> None:
        if i in out or i not in ids:
            return
        for d in manifests[i].depends_on:
            visit(d)
        out.append(i)

    for i in sorted(ids):
        visit(i)
    return out


def effective_config(site: Site, manifests: Mapping[str, Manifest], cid: str) -> dict[str, Any]:
    """Manifest defaults, then the site's values. Raises SiteError for a bad reference."""
    site_cfg = site.resolved_config(cid, {i: {k.key: k.default for k in x.config if k.default is not None}
                                          for i, x in manifests.items()})
    cfg: dict[str, Any] = {k.key: k.default for k in manifests[cid].config if k.default is not None}
    cfg.update(site_cfg)
    if cid == "core":
        _speech(site, manifests, cfg)
    return cfg


def _speech_server(site: Site, manifests: Mapping[str, Manifest], cid: str) -> str:
    """Where the core reaches the speech server `cid`, as host:port, or "none" when it cannot (it listens on its own machine
    only, and that is not the core's)."""
    place, core = site.components[cid], site.components["core"]
    server = effective_config(site, manifests, cid)
    address = site.hosts[place.host].address
    if bind := server.get("bind"):
        ip = ipaddress.ip_address(str(bind))
        same = place.host == core.host
        if ip.is_loopback:
            if not same:
                return "none"
            address = str(bind)
        elif not ip.is_unspecified:
            address = str(bind)
        elif same:
            address = "127.0.0.1"
    if ":" in address:
        address = f"[{address}]"
    return f"{address}:{server['port']}"


def _speech(site: Site, manifests: Mapping[str, Manifest], cfg: dict[str, Any]) -> None:
    """Replace the core's `auto` speech settings with what the site places; check the ones written by hand."""
    if "core" not in site.components:
        return
    placed: dict[str, str] = {}
    for key, ids in SPEECH.items():
        if key not in cfg:
            continue
        value = str(cfg[key])
        if value == "auto":
            cid = next((i for i in ids if i in site.components and i in manifests), "")
            cfg[key] = _speech_server(site, manifests, cid) if cid else "none"
            if cfg[key] != "none":
                placed[key] = cid
        elif value != "none" and not ((m := _SERVER.fullmatch(value)) and 0 < int(m[2]) <= 65535):
            raise SiteError(f"core.{key}: must be auto, none or HOST:PORT")
    if "tts_sample_rate" in cfg:
        rate = str(cfg["tts_sample_rate"])
        if rate == "auto":
            rate = "none"
            if placed.get("tts_server") == "wyoming-piper":   # a Piper voice's name ends in its quality, which sets the rate
                voice = str(effective_config(site, manifests, "wyoming-piper")["voice"])
                rate = "16000" if voice.endswith("low") else "22050"
        elif rate != "none" and not re.fullmatch(r"[1-9][0-9]{3,5}", rate):
            raise SiteError("core.tts_sample_rate: must be auto, none or a number of samples per second")
        cfg["tts_sample_rate"] = rate


def variables(site: Site, manifests: Mapping[str, Manifest], cid: str) -> dict[str, Any]:
    """What `${...}` fills from: the effective config plus host, secrets_dir and component."""
    place = site.components[cid]
    return {**effective_config(site, manifests, cid), "host": site.hosts[place.host].address,
            "secrets_dir": place.secrets_dir, "component": cid}
