"""Shared fixtures: manifest and site builders, and a fake host (no sockets, no files, no processes)."""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    from onmysayso_infra import engine
    monkeypatch.setattr(engine, "_sleep", lambda s: None)


@pytest.fixture
def write(tmp_path):
    def _write(name: str, text: str) -> Path:
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text))
        return p
    return _write


MANIFEST_TCP = """
    schema = 2
    id = "stt"
    version = "1.0.0"
    summary = "speech to text"
    [[config]]
    key = "port"
    type = "port"
    default = 10300
    [[health]]
    name = "port"
    title = "speech-to-text accepts connections"
    kind = "tcp"
    port = "${port}"
    hint = "Start the server."
"""

SITE_ONE = """
    schema = 1
    site = "test"
    [hosts.box]
    transport = "local"
    address = "192.0.2.20"
    [components.stt]
    host = "box"
"""


@pytest.fixture
def stt_manifest(write):
    return write("m/stt/component.toml", MANIFEST_TCP)


@pytest.fixture
def site_one(write):
    return write("site.toml", SITE_ONE)
