import tomllib
from pathlib import Path

import pytest
from espfakes import config

from esphome_satellite.config import parse_config
from librarian_client.settings import ConfigError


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
