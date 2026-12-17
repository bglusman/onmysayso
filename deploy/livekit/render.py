"""Render the compose and LiveKit templates from a site config: python deploy/livekit/render.py SITE.toml OUTDIR.

Reads the [deploy] table (see apps/livekit-agent/config.example.toml), fails on a missing or unknown key, and writes
docker-compose.yaml and livekit.yaml into OUTDIR (not .env: secrets are written by you, mode 0600, never here).
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path
from string import Template

HERE = Path(__file__).resolve().parent
KEYS = ("node_ip", "udp_start", "udp_end", "livekit_image", "agent_image", "agent_mem_limit",
        "shim_port", "client_port", "model_server_url", "model_name", "shim_router_mode")
PINNED = re.compile(r"[^@\s]+@sha256:[0-9a-f]{64}")  # the server image only: agent_image is a local build by design (a tag, not checked)
PLAIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+=~-]*")  # substituted into YAML unquoted: nothing else is safe
OUT = {"docker-compose.yaml.tmpl": "docker-compose.yaml", "livekit.yaml.tmpl": "livekit.yaml"}


def render(site: dict[str, object]) -> dict[str, str]:
    deploy = site.get("deploy")
    if not isinstance(deploy, dict):
        raise SystemExit("site config has no [deploy] table")
    missing = [k for k in KEYS if k not in deploy]
    unknown = [k for k in deploy if k not in KEYS]
    if missing or unknown:
        raise SystemExit(f"[deploy] missing keys: {missing or 'none'}; unknown keys: {unknown or 'none'}")
    image = str(deploy["livekit_image"])
    if not PINNED.fullmatch(image) or set(image.rsplit(":", 1)[1]) == {"0"}:
        raise SystemExit("[deploy] livekit_image must be pinned by a full digest (image@sha256:<64 hex>), not the "
                         "all-zero placeholder")
    values = {k: str(v) for k, v in deploy.items()}
    if bad := [k for k, v in values.items() if not PLAIN.fullmatch(v)]:
        raise SystemExit(f"[deploy] values must be plain (start with a letter or digit, then letters, digits and "
                         f". _ : / @ + = ~ -): no newline, space, quote or YAML character: {bad}")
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
