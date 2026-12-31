import tomllib
from pathlib import Path

import pytest
from espfakes import config

from esphome_satellite.config import parse_config
from onmysayso_client.settings import ConfigError


def test_the_example_is_valid():
    cfg = parse_config(tomllib.loads((Path(__file__).parents[1] / "config.example.toml").read_text()))
    assert not cfg.private and cfg.wake_words == {"okay_nabu": cfg.account}


@pytest.mark.parametrize("sections, problem", [
    ({"room": {"kind": ""}}, "[room] kind"), ({"device": {"host": "8.8.8.8"}}, "house network"),
    ({"wake_words": {"okay_nabu": "Not Lower"}}, "lowercase account"),
    ({"device": {"key": "x"}}, "unknown key"), ({"reply": {"target_max_words": 2}}, "between 5 and 2000"),
    ({"listening": {"vad_gain_db": 30}}, "between 0 and 25")])
def test_problems_are_named(sections, problem):
    with pytest.raises(ConfigError, match=problem.replace("[", r"\[")):
        config(**sections)


def test_the_voice_activity_model_is_looked_for_where_the_service_keeps_models(monkeypatch, tmp_path):
    monkeypatch.setenv("HA_VENDOR_DIR", str(tmp_path))
    assert config().vad_model == tmp_path / "silero-vad" / "silero_vad.onnx"


def test_turn_silence_s_is_accepted_within_bounds():
    assert config().turn_detector.turn_silence_s == 0.6
    assert config(listening={"turn_silence_s": 0.9}).turn_detector.turn_silence_s == 0.9
    with pytest.raises(ConfigError, match="turn_silence_s"):
        config(listening={"turn_silence_s": 0.2})
    with pytest.raises(ConfigError, match="turn_silence_s"):
        config(listening={"turn_silence_s": 3.5})
