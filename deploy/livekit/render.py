"""Render the compose and LiveKit templates from a site config: python deploy/livekit/render.py SITE.toml OUTDIR.

The keys, their types and defaults come from component.toml (the `deploy.*` entries of [[config]]), the one source the
doctor reads too; a site may leave out a key that has a default. Reads the [deploy] table (see
apps/livekit-agent/config.example.toml), fails on a missing or unknown key or a value of the wrong type, and writes
docker-compose.yaml and livekit.yaml into OUTDIR (not .env: secrets are written by you, mode 0600, never here).
The type rules (including what counts as a pinned, non-placeholder image digest) are the doctor's: the one module
libs/onmysayso-infra/src/onmysayso_infra/config_types.py, loaded from this checkout.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import tomllib
from pathlib import Path
from string import Template
from typing import Any

HERE = Path(__file__).resolve().parent


def _load_config_types() -> Any:
    path = HERE.parents[1] / "libs" / "onmysayso-infra" / "src" / "onmysayso_infra" / "config_types.py"
    spec = importlib.util.spec_from_file_location("onmysayso_infra_config_types", path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


config_types = _load_config_types()
MANIFEST = tomllib.loads((HERE / "component.toml").read_text())


def _entries(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {e["key"].partition(".")[2]: e for e in manifest["config"] if e["key"].startswith("deploy.")}


KEYS = tuple(_entries(MANIFEST))
PLAIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+=~-]*")  # substituted into YAML unquoted: nothing else is safe
OUT = {"docker-compose.yaml.tmpl": "docker-compose.yaml", "livekit.yaml.tmpl": "livekit.yaml"}


def render(site: dict[str, object], manifest: dict[str, Any] | None = None) -> dict[str, str]:
    entries = _entries(manifest or MANIFEST)
    deploy = site.get("deploy")
    if not isinstance(deploy, dict):
        raise SystemExit("site config has no [deploy] table")
    merged = {**{k: e["default"] for k, e in entries.items() if "default" in e}, **deploy}
    missing = [k for k in entries if k not in merged]
    unknown = [k for k in deploy if k not in entries]
    if missing or unknown:
        choices = {k: "/".join(map(str, entries[k]["values"])) for k in missing if entries[k].get("type") == "enum"}
        hint = f" (choose one of: {choices})" if choices else ""
        raise SystemExit(f"[deploy] missing keys: {missing or 'none'}{hint}; unknown keys: {unknown or 'none'}")
    image = merged["livekit_image"]
    if config_types.type_problem("image-digest", (), image) is not None:
        raise SystemExit("[deploy] livekit_image must be pinned by a full digest (image@sha256:<64 hex>), not a "
                         "placeholder such as all zeros or one repeated character")
    values = {k: str(v) for k, v in merged.items()}
    if bad := [k for k, v in values.items() if not PLAIN.fullmatch(v)]:
        raise SystemExit(f"[deploy] values must be plain (start with a letter or digit, then letters, digits and "
                         f". _ : / @ + = ~ -): no newline, space, quote or YAML character: {bad}")
    for k, e in entries.items():
        if problem := config_types.type_problem(e["type"], tuple(e.get("values", ())), merged[k]):
            raise SystemExit(f"[deploy] {k} {problem}")
    return {out: Template((HERE / tmpl).read_text()).substitute(values) for tmpl, out in OUT.items()}


def main(argv: list[str]) -> None:
    if len(argv) != 3:
        raise SystemExit(__doc__)
    site = tomllib.loads(Path(argv[1]).read_text())
    out = Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for name, text in render(site).items():
        (out / name).write_text(text)


if __name__ == "__main__":
    main(sys.argv)
