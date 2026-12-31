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


@pytest.mark.parametrize(
    "value, ok",
    [
        (0.29, False),
        (0.3, True),
        (0.6, True),
        (0.9, True),
        (1.2, True),
        (3.0, True),
        (3.01, False),
        ("0.9", True),
        ("bad", False),
        (True, False),
        (float("nan"), False),
        (float("inf"), False),
    ],
)
def test_turn_silence_s_limits_and_types(value, ok):
    errors: list[str] = []
    settings = parse_turn_detector_settings({"turn_silence_s": value}, "[listening]", errors)
    assert (errors == []) is ok
    if ok:
        assert settings.turn_silence_s == pytest.approx(float(value))
        assert settings.hang_ms == round(float(value) * 1000)


def test_turn_silence_s_configures_segmenter_and_detector_headroom():
    from onmysayso_voice.transport.segment import EnergyVad

    errors: list[str] = []
    settings = parse_turn_detector_settings({"turn_silence_s": 0.9, "turn_detector_min_silence_ms": 750}, "[listening]", errors)
    assert errors == []
    factory = build_segmenter_factory(settings, preload=False)
    seg = factory(EnergyVad())
    assert seg._hang == 30  # 900 ms / 30 ms per frame

    errors = []
    parse_turn_detector_settings({"turn_silence_s": 0.9, "turn_detector_min_silence_ms": 751}, "[listening]", errors)
    assert any("750" in e for e in errors)

    # Setting turn_silence_s to the minimum (0.3 s) works with default silence detector.
    errors = []
    short = parse_turn_detector_settings({"turn_silence_s": 0.3}, "[listening]", errors)
    assert errors == [] and short.hang_ms == 300
