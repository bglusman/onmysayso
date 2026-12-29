from onmysayso_tools.ha import PLAYER_FREE, HaClient, HaError
import onmysayso_tools.media as media


def test_any_playing_reads_only_media_players_and_says_when_it_cannot_tell():
    states = {"media_player.a": "idle", "media_player.b": "playing"}
    asked: list[str] = []

    class Ha(HaClient):
        def state(self, entity_id):
            asked.append(entity_id)
            if entity_id not in states:
                raise HaError("no")
            return {"state": states[entity_id]}

    ha = Ha(token="x")
    assert ha.any_playing(["media_player.a"]) is False
    assert ha.any_playing(["media_player.a", "media_player.b"]) is True
    assert ha.any_playing(["media_player.gone"]) is None
    assert ha.any_playing(["lock.front", "media_player.a"]) is False and "lock.front" not in asked
    assert ha.any_playing(["media_player.on_only"]) is None
    states["media_player.on_only"] = "on"
    assert ha.any_playing(["media_player.on_only"]) is False
    bar = "sensor.bar_audio_input_format"
    for state, playing in (("Dolby Multichannel PCM 5.1", True), ("No audio", False), ("No input connected", False),
                           ("unavailable", None)):
        states[bar] = state
        assert ha.any_playing([bar]) is playing, state
    for state, playing in (("on", True), ("off", False)):
        states["binary_sensor.tv_speakers_playing"] = state
        assert ha.any_playing(["binary_sensor.tv_speakers_playing"]) is playing
    assert ha.any_playing(["binary_sensor.front_door"]) is None and "binary_sensor.front_door" not in asked


def test_audio_input_format_beside_a_media_player_ignores_pcm_only_when_every_readable_player_is_free():
    assert PLAYER_FREE == frozenset({"paused", "idle", "standby", "off"})
    assert media.PLAYER_FREE is PLAYER_FREE

    states = {"media_player.den": "idle", "sensor.bar_audio_input_format": "Dolby Multichannel PCM 5.1"}

    class Ha(HaClient):
        def state(self, entity_id):
            if entity_id not in states:
                raise HaError("no")
            return {"state": states[entity_id]}

    ha = Ha(token="x")
    # Constant PCM beside a readable player in each free state does not trigger playback mode (in either order).
    for free in ("paused", "idle", "standby", "off"):
        states["media_player.den"] = free
        assert ha.any_playing(["media_player.den", "sensor.bar_audio_input_format"]) is False, free
        assert ha.any_playing(["sensor.bar_audio_input_format", "media_player.den"]) is False, free
        # A non-PCM format still counts beside a free player (e.g. another HDMI input / console).
        for fmt in ("Dolby Atmos", "Dolby Digital Plus", "DTS"):
            states["sensor.bar_audio_input_format"] = fmt
            assert ha.any_playing(["media_player.den", "sensor.bar_audio_input_format"]) is True, (free, fmt)
        states["sensor.bar_audio_input_format"] = "Dolby Multichannel PCM 5.1"

    # A readable player that only reports "on" (or another non-free state) does NOT vouch for silence.
    for busy in ("on", "ON", "home"):
        states["media_player.den"] = busy
        assert ha.any_playing(["media_player.den", "sensor.bar_audio_input_format"]) is True, busy
        assert ha.any_playing(["sensor.bar_audio_input_format", "media_player.den"]) is True, busy

    # Mixed players: one free and one "on" still counts PCM; two free players dismiss PCM.
    states["media_player.den"] = "idle"
    states["media_player.tv"] = "on"
    assert ha.any_playing(["media_player.den", "media_player.tv", "sensor.bar_audio_input_format"]) is True
    assert ha.any_playing(["media_player.tv", "media_player.den", "sensor.bar_audio_input_format"]) is True
    assert ha.any_playing(["sensor.bar_audio_input_format", "media_player.den", "media_player.tv"]) is True
    states["media_player.tv"] = "off"
    assert ha.any_playing(["media_player.den", "media_player.tv", "sensor.bar_audio_input_format"]) is False

    # One readable free player and one unreadable player: every readable player is free, so PCM is dismissed.
    states["media_player.tv"] = "unavailable"
    assert ha.any_playing(["media_player.den", "media_player.tv", "sensor.bar_audio_input_format"]) is False

    # When no player can be read, even a PCM signal falls back to counting.
    for bad in ("unavailable", "unknown"):
        states["media_player.den"] = bad
        assert ha.any_playing(["media_player.den", "sensor.bar_audio_input_format"]) is True, bad
    del states["media_player.den"]
    assert ha.any_playing(["media_player.den", "sensor.bar_audio_input_format"]) is True
    states["sensor.bar_audio_input_format"] = "No audio"
    states["media_player.den"] = "idle"
    assert ha.any_playing(["media_player.den", "sensor.bar_audio_input_format"]) is False
