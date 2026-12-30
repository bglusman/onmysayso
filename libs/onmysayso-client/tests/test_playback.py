"""Playback mode: when it applies, and what its settings may say."""

from onmysayso_client.playback import (
    PlaybackMode,
    PlaybackSettings,
    is_audio_input_format,
    playback_settings,
)


def test_active_is_true_while_playing_even_when_behavior_is_off():
    now = [0.0]
    mode = PlaybackMode(PlaybackSettings(sources=("media_player.den",), behavior="off", linger_s=60), clock=lambda: now[0])
    assert not mode.active and mode.mode == "off"
    mode.heard(True)
    assert mode.active and mode.mode == "off"
    mode.heard(False)
    now[0] = 59.0
    assert mode.active and mode.mode == "off"
    now[0] = 61.0
    assert not mode.active and mode.mode == "off"


def test_it_applies_while_something_plays_and_stays_on_over_a_short_stop():
    now = [0.0]
    mode = PlaybackMode(PlaybackSettings(sources=("media_player.den",), linger_s=120), clock=lambda: now[0])
    assert mode.mode == "off"
    mode.heard(True)
    assert mode.mode == "careful"
    mode.heard(False)
    now[0] = 119.0
    assert mode.mode == "careful"
    now[0] = 121.0
    assert mode.mode == "off"
    mode.heard(False)  # still not playing: that does not start the wait again
    assert mode.mode == "off"


def test_without_a_source_nothing_ever_changes():
    mode = PlaybackMode(PlaybackSettings())
    mode.heard(True)
    assert mode.mode == "off"


def test_wrong_settings_are_each_said():
    errors: list[str] = []
    playback_settings({"sources": ["light.den"], "behavior": "quiet", "linger_s": -1, "ignore_unknown": "yes", "wen": 1}, errors)
    assert len(errors) == 5
    assert any("ignore_unknown" in e and "delete" in e for e in errors)
    good: list[str] = []
    settings = playback_settings({"sources": ["media_player.den", "sensor.den_audio_input_format"], "behavior": "button"}, good)
    assert not good and len(settings.sources) == 2 and settings.behavior == "button"


def test_a_name_the_core_would_refuse_is_refused_here_and_named():
    for bad in ("media_player.Living_Room", "media_player.", "media_player.tv-1", "sensor.front_door", "binary_sensor.door"):
        errors: list[str] = []
        assert playback_settings({"sources": [bad]}, errors).sources == () and bad in errors[0]


def test_ignore_unknown_is_refused_with_a_message_to_delete_the_line():
    for people in (False, True):
        for val in (True, False):
            errors: list[str] = []
            playback_settings({"sources": ["media_player.den"], "behavior": "button", "ignore_unknown": val}, errors, people=people)
            assert any("ignore_unknown" in e and "delete" in e for e in errors)


def test_only_button_is_allowed_with_sources_without_people():
    for raw, bad_behavior in (
        ({"sources": ["media_player.den"]}, "careful"),
        ({"sources": ["media_player.den"], "behavior": "careful"}, "careful"),
        ({"sources": ["media_player.den"], "behavior": "off"}, "off"),
    ):
        errors: list[str] = []
        playback_settings(raw, errors, people=False)
        assert any(bad_behavior in e and "[people]" in e and "button" in e and "television" in e for e in errors), (raw, errors)
        ok: list[str] = []
        playback_settings(raw, ok, people=True)
        assert not ok, (raw, ok)
    ok_btn: list[str] = []
    playback_settings({"sources": ["media_player.den"], "behavior": "button"}, ok_btn, people=False)
    assert not ok_btn


def test_audio_input_format_sensor_is_kept_so_the_core_can_judge_its_value():
    assert is_audio_input_format("sensor.bar_audio_input_format")
    assert not is_audio_input_format("media_player.den")
    assert not is_audio_input_format("binary_sensor.tv_playing")

    both = PlaybackSettings(sources=("media_player.den", "sensor.bar_audio_input_format", "binary_sensor.tv_playing"))
    assert both.sources == ("media_player.den", "sensor.bar_audio_input_format", "binary_sensor.tv_playing")
