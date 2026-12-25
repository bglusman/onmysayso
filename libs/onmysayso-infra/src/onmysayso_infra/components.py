"""Helpers shared by the doctor and the wizard: component ordering and each component's effective settings."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from onmysayso_infra.manifest import Manifest
from onmysayso_infra.site import Site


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
    return cfg


def variables(site: Site, manifests: Mapping[str, Manifest], cid: str) -> dict[str, Any]:
    """What `${...}` fills from: the effective config plus host, secrets_dir and component."""
    place = site.components[cid]
    return {**effective_config(site, manifests, cid), "host": site.hosts[place.host].address,
            "secrets_dir": place.secrets_dir, "component": cid}
