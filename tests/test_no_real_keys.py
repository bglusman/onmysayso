"""Keys in the shell of whoever runs the tests never reach a test."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_keys_in_the_shell_are_gone_once_the_test_setup_is_loaded() -> None:
    secret = {"OPENCODE_API_KEY": "x", "OPENCODE_GO_API_KEY": "x", "SOME_NEW_API_KEY": "x", "HA_TOKEN": "x", "HASS_TOKEN": "x", "HOME_ASSISTANT_TOKEN": "x",
              "LIVEKIT_API_SECRET": "x"}
    code = "import os, conftest; print(sorted(n for n in os.environ if n in " + repr(sorted(secret)) + "))"
    got = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={"PATH": os.environ["PATH"], **secret}, capture_output=True, text=True, check=True)
    assert got.stdout.strip() == "[]"
