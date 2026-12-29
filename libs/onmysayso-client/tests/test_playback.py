"""Playback mode: when it applies, and what its settings may say."""

from onmysayso_client.playback import PlaybackMode, PlaybackSettings, is_audio_input_format, playback_settings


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
    good: list[str] = []
    settings = playback_settings({"sources": ["media_player.den", "sensor.den_audio_input_format"], "behavior": "button"}, good)
    assert not good and len(settings.sources) == 2 and settings.behavior == "button"


def test_a_name_the_core_would_refuse_is_refused_here_and_named():
    for bad in ("media_player.Living_Room", "media_player.", "media_player.tv-1", "sensor.front_door", "binary_sensor.door"):
        errors: list[str] = []
        assert playback_settings({"sources": [bad]}, errors).sources == () and bad in errors[0]


def test_unrecognized_voices_are_ignored_by_default_only_where_voices_are_told_apart():
    errors: list[str] = []
    assert playback_settings({}, errors, people=True).ignore_unknown is True
    assert playback_settings({}, errors).ignore_unknown is False
    assert playback_settings({"ignore_unknown": False}, errors, people=True).ignore_unknown is False and not errors


def test_audio_input_format_sensor_is_kept_so_the_core_can_judge_its_value():
    assert is_audio_input_format("sensor.bar_audio_input_format")
    assert not is_audio_input_format("media_player.den")
    assert not is_audio_input_format("binary_sensor.tv_playing")

    both = PlaybackSettings(sources=("media_player.den", "sensor.bar_audio_input_format", "binary_sensor.tv_playing"))
    assert both.sources == ("media_player.den", "sensor.bar_audio_input_format", "binary_sensor.tv_playing")
