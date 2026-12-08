"""List installation-specific infrastructure in committed code: private IPs, .local/.ts.net names, HA entity
IDs and key-shaped literals. These belong in the uncommitted per-install config (examples use RFC 5737
addresses such as 192.0.2.10 and example.invalid names).

REPORT-ONLY until the per-install config layer lands: prints violations and exits 0. ``--strict`` exits 1.
Key-shaped values are reported by kind and line only, never printed.

    python -m checks.infra_literals [--strict] [PATH ...]
"""

from __future__ import annotations

import io
import ipaddress
import re
import subprocess
import sys
import tokenize
from pathlib import Path

CODE = re.compile(r"\.(py|toml|sh|ya?ml|ex|exs|js|ts|html|cfg|ini|conf)$")
SKIP = ("uv.lock",)
IPV4 = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d{1,3}){3})(?![\d.])")
CGNAT = ipaddress.ip_network("100.64.0.0/10")
HOST = re.compile(r"\b[a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)*\.(?:local|ts\.net)\b")  # lowercase: `Viewer.local` is code
HA_DOMAINS = ("light|switch|sensor|binary_sensor|climate|lock|weather|media_player|cover|fan|camera"
              "|alarm_control_panel|person|device_tracker|input_boolean|scene|script|automation|vacuum|zone")
HA_ENTITY = re.compile(rf"(?<![\w.])(?:{HA_DOMAINS})\.(?!(?:turn_on|turn_off|toggle)\b)[a-z0-9]+_[a-z0-9_]*")
KEY = re.compile(r"(?i)(api[_-]?key|token|secret|password)[\"']?\s*[:=]\s*[\"'][A-Za-z0-9_\-]{16,}[\"']")


def private_ip(s: str) -> bool:
    try:
        ip = ipaddress.ip_address(s)
    except ValueError:
        return False
    return ip.is_private and not ip.is_loopback and not ip.is_unspecified and not str(ip).startswith(
        ("192.0.2.", "198.51.100.", "203.0.113.")) or ip in CGNAT


def literal_lines(path: str, text: str) -> list[tuple[int, str]]:
    """Python: only string literals and comments (so ``self.local`` is not a hostname). Others: every line."""
    if not path.endswith(".py"):
        return list(enumerate(text.splitlines(), 1))
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, SyntaxError):
        return list(enumerate(text.splitlines(), 1))
    out = []
    for t in toks:
        if t.type in (tokenize.STRING, tokenize.COMMENT) or t.type == getattr(tokenize, "FSTRING_MIDDLE", -1):
            out += [(t.start[0] + i, line) for i, line in enumerate(t.string.splitlines())]
    return out


def scan_text(path: str, text: str) -> list[str]:
    out = []
    for n, line in literal_lines(path, text):
        out += [f"{path}:{n}: private-ip {m}" for m in IPV4.findall(line) if private_ip(m)]
        out += [f"{path}:{n}: hostname {m.group(0)}" for m in HOST.finditer(line)]
        out += [f"{path}:{n}: ha-entity {m.group(0)}" for m in HA_ENTITY.finditer(line)]
    for n, line in enumerate(text.splitlines(), 1):  # key = "value" spans code and string: whole lines
        out += [f"{path}:{n}: key-literal ({m.group(1).lower()})" for m in KEY.finditer(line)]
    return out


def scan(paths: list[str]) -> list[str]:
    out = []
    for p in paths:
        if CODE.search(p) and not p.endswith(SKIP) and Path(p).is_file():
            out += scan_text(p, Path(p).read_text(errors="replace"))
    return out


def main(argv: list[str]) -> int:
    strict = "--strict" in argv
    paths = [a for a in argv if a != "--strict"] or subprocess.run(
        ["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split()
    found = scan(paths)
    for f in found:
        print(f)
    print(f"infra_literals: {len(found)} finding(s){'' if strict else ' (report-only)'}")
    return 1 if strict and found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
