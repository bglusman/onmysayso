import tomllib
from pathlib import Path

import pytest
from satfakes import config

from onmysayso_client.settings import ConfigError
from onmysayso_voice.speakerid.policy import Tier
from local_satellite import __main__ as cli
from local_satellite.config import load_config, parse_config

EXAMPLE = Path(__file__).parents[1] / "config.example.toml"


def test_the_example_is_valid_and_has_the_safe_defaults():
    cfg = load_config(EXAMPLE)
    assert (cfg.wake, cfg.echo) == ("acoustic", "mute")
    minimal = config()
    assert (minimal.wake, minimal.echo, minimal.tone) == ("acoustic", "mute", True)


def test_who_the_room_belongs_to_must_be_said_and_is_shown():
    raw = tomllib.loads(EXAMPLE.read_text())
    del raw["room"]["kind"]
    with pytest.raises(ConfigError, match=r"\[room\] kind must be one of private, shared"):
        parse_config(raw)
    private, shared = config(), config(room={"kind": "shared"})
    assert "yours alone" in private.who_line() and private.speaker().ceiling is Tier.ADULT
    assert "guest permissions" in shared.who_line() and shared.speaker().ceiling is Tier.RESTRICTED


def test_transcribing_everything_to_find_the_wake_phrase_needs_an_explicit_yes():
    with pytest.raises(ConfigError, match="allow_pre_wake_transcription"):
        config(listening={"wake": "transcript"})
    assert config(listening={"wake": "transcript", "allow_pre_wake_transcription": True}).wake == "transcript"


def test_every_problem_is_listed_at_once_and_a_typo_is_one():
    with pytest.raises(ConfigError) as e:
        config(listening={"wakee": 1}, echo={"mode": "loud"}, core={"url": "ws://core.example.com/ws"}, reply={"target_max_words": 1})
    for part in ("unknown key(s): wakee", "[echo] mode", "house network", "[reply] target_max_words"):
        assert part in str(e.value)


def test_the_command_line_reports_a_bad_config_without_a_traceback(tmp_path, capsys):
    assert cli.main(["--config", str(tmp_path / "none.toml"), "run"]) == 2
    assert "config.example.toml" in capsys.readouterr().err
