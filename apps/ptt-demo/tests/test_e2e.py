"""End to end: recorded WAVs through the real pipeline in --dry-audio --ha-dry-run mode.

Needs the speech venv (mlx-audio, sounddevice) and local Ollama, so it is skipped in the default `uv run pytest`
suite. Run it with:

    PTT_E2E=1 uv run pytest apps/ptt-demo/tests/test_e2e.py   # uses ~/onmysayso-data/venv-speech
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
VENV_PY = Path.home() / "onmysayso-data" / "venv-speech" / "bin" / "python"
RUN = ROOT / "apps" / "ptt-demo" / "run"  # the documented launcher: venv-speech python plus src PYTHONPATH
CLIPS = ROOT / "apps" / "ptt-demo" / "src" / "ptt_demo" / "clips"

pytestmark = pytest.mark.skipif(not os.environ.get("PTT_E2E") or not VENV_PY.exists(),
                                reason="set PTT_E2E=1 (needs ~/onmysayso-data/venv-speech and Ollama)")

EXPECT = {  # clip -> (action, reply must contain)
    "timer_1min": ("timer", "Timer set for 1 minute"),
    "office_light_on": ("light", "dry run"),
    "weather": ("weather", "outside"),
    "open_question": ("llm", ""),
    "private_question": ("llm", ""),
}


@pytest.mark.parametrize("config", [["--router", "local", "--llm", "local", "--stt", "local"]])
def test_e2e_local(tmp_path, config):
    out = tmp_path / "turns.jsonl"
    wavs = [str(CLIPS / f"{k}.wav") for k in EXPECT]
    r = subprocess.run([str(RUN), "--wav", *wavs, "--dry-audio", str(tmp_path / "wav"),
                        "--ha-dry-run", "--json-out", str(out), "--wait-timers", "3", "--timer-scale", "0.02",
                        *config], cwd=ROOT, capture_output=True, text=True, timeout=600, check=False,
                       env={k: v for k, v in os.environ.items() if k != "UV_ENV_FILE"})
    assert r.returncode == 0, r.stderr[-2000:]
    turns = {d["tag"]: d for d in map(json.loads, out.read_text().splitlines())}
    for tag, (action, text) in EXPECT.items():
        assert turns[tag]["action"] == action, (tag, turns[tag])
        assert text in turns[tag]["reply"], (tag, turns[tag]["reply"])
        assert "total_first_audio" in turns[tag]["ms"], tag
    assert turns["private_question"]["private"] and turns["private_question"]["route"]["used"] == "local"
    assert turns["private_question"]["route"]["llm"].startswith("local:")
    assert "timer done" in r.stdout  # the real timer fired (scaled) and was announced into a wav
    replies = list((tmp_path / "wav").glob("*.wav"))
    assert any("timer_done" in p.name for p in replies) and len(replies) >= len(EXPECT) + 1
    assert "HA DRY-RUN would call: POST /api/services/light/turn_on" in r.stderr
    print(r.stdout, file=sys.stderr)
