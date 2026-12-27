from onmysayso_tools.ha import HaClient, HaError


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
    bar = "sensor.bar_audio_input_format"
    for state, playing in (("Dolby Multichannel PCM 5.1", True), ("No audio", False), ("No input connected", False),
                           ("unavailable", None)):
        states[bar] = state
        assert ha.any_playing([bar]) is playing, state
    for state, playing in (("on", True), ("off", False)):
        states["binary_sensor.tv_speakers_playing"] = state
        assert ha.any_playing(["binary_sensor.tv_speakers_playing"]) is playing
    assert ha.any_playing(["binary_sensor.front_door"]) is None and "binary_sensor.front_door" not in asked
