"""Tests for the shared detector-agnostic turn_config module."""

from __future__ import annotations

from pathlib import Path

import pytest

from onmysayso_voice.transport.segment import Segmenter
from onmysayso_voice.turn_config import (
    TurnDetectorSettings,
    build_segmenter_factory,
    build_turn_detector_factory,
    parse_turn_detector_settings,
)


def test_defaults_and_silence_factory() -> None:
    errors: list[str] = []
    settings = parse_turn_detector_settings({}, "[listening]", errors)
    assert errors == []
    assert settings == TurnDetectorSettings()
    assert build_turn_detector_factory(settings) is None
    assert build_segmenter_factory(settings) is Segmenter


def test_validation_errors_surface_license_and_ranges(tmp_path: Path) -> None:
    errors: list[str] = []
    parse_turn_detector_settings({"turn_detector": "voxturn"}, "[agent]", errors)
    assert any("CC BY-NC 4.0" in e for e in errors)

    errors = []
    parse_turn_detector_settings(
        {"turn_detector": "bogus", "turn_detector_eot_threshold": 1.5, "turn_detector_min_silence_ms": -1},
        "[listening]",
        errors,
    )
    assert len(errors) == 3

    model_dir = tmp_path / "voxturn"
    model_dir.mkdir()
    errors = []
    settings = parse_turn_detector_settings(
        {
            "turn_detector": "voxturn",
            "voxturn_model_dir": str(model_dir),
            "turn_detector_eot_threshold": 0.72,
            "turn_detector_min_silence_ms": 250,
        },
        "[agent]",
        errors,
    )
    assert errors == []
    assert (settings.detector, settings.eot_threshold, settings.min_silence_ms) == ("voxturn", 0.72, 250)
    seg_factory = build_segmenter_factory(settings, preload=False)
    assert seg_factory.func is Segmenter  # type: ignore[attr-defined]
    assert seg_factory.keywords["eot_threshold"] == 0.72  # type: ignore[attr-defined]


@pytest.mark.parametrize("ms, ok", [(200, True), (450, True), (451, False), (600, False)])
def test_the_patience_setting_leaves_the_detector_time_to_be_asked(ms, ok):
    errors: list[str] = []
    parse_turn_detector_settings({"turn_detector_min_silence_ms": ms}, "[listening]", errors)
    assert (errors == []) is ok


def test_a_model_that_does_not_load_is_a_setup_error_that_says_which(tmp_path, monkeypatch):
    from onmysayso_voice import turn_config

    def broken():
        raise KeyError("weights")

    monkeypatch.setattr(turn_config, "make_voxturn_factory", lambda model_dir, **options: broken)
    settings = turn_config.TurnDetectorSettings(detector="voxturn", voxturn_model_dir=tmp_path)
    with pytest.raises(turn_config.TurnDetectorError, match="KeyError"):
        turn_config.build_segmenter_factory(settings, preload=True)
