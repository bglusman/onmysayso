"""A syntax check of the page's JavaScript with Node, when Node is installed (CI has it). It runs nothing."""

import shutil
import subprocess

import pytest
from web_client.server import STATIC

node = shutil.which("node")


@pytest.mark.skipif(node is None, reason="node is not installed")
@pytest.mark.parametrize("name", ["app.js", "worklet.js"])
def test_page_javascript_parses(name):
    r = subprocess.run([node, "--check", str(STATIC / name)], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr[-500:]


@pytest.mark.skipif(node is None, reason="node is not installed")
def test_seeded_syntax_error_is_caught(tmp_path):
    bad = tmp_path / "bad.js"
    bad.write_text("function (")
    assert subprocess.run([node, "--check", str(bad)], capture_output=True, timeout=30).returncode != 0
