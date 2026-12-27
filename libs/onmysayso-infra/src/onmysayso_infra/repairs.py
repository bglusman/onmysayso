"""Guided repairs: a repair is a short plan of engine steps, so it gets the same dry run, plan hash, journal and
rollback as an install. Only two repairs exist, both local to one component's own files and units, both
reversible. Anything touching a secret, a config value, a network setting or another component is suggest-only."""

from __future__ import annotations

from collections.abc import Mapping

from onmysayso_infra.config_types import interpolate
from onmysayso_infra.engine import Step
from onmysayso_infra.manifest import Manifest
from onmysayso_infra.site import Site

REPAIRS = {
    "tighten-mode": "remove group/other bits from a file the manifest says must be private (never adds a bit)",
    "start-unit": "start one of the component's own stopped units",
}


class RepairError(ValueError):
    pass


def repair_steps(name: str, site: Site, manifests: Mapping[str, Manifest], component: str,
                 variables: Mapping[str, object]) -> list[Step]:
    if name not in REPAIRS:
        raise RepairError(f"unknown repair {name!r} (one of {', '.join(sorted(REPAIRS))})")
    if component not in manifests or component not in site.components:
        raise RepairError(f"component {component!r} is not in the site file")
    m = manifests[component]
    steps: list[Step] = []
    if name == "tighten-mode":
        for c in m.checks:
            if c.kind == "file" and c.fix == "tighten-mode" and "mode_max" in c.params:
                path = interpolate(c.params["path"], variables)
                optional = {"optional": True} if c.params.get("optional") else {}  # an absent optional file is nothing to tighten
                steps.append(Step(f"{component}/mode-{c.name}", "mode", {"path": path, "mode": c.params["mode_max"], **optional}))
    else:
        for s in m.install:
            if s.kind == "unit":
                steps.append(Step(f"{component}/start-{s.id}", "unit-active", {"name": interpolate(s.params["name"], variables)}))
    if not steps:
        raise RepairError(f"{component} has nothing {name} can act on (its manifest marks no check with fix = \"{name}\")"
                          if name == "tighten-mode" else f"{component} has no unit")
    return steps
