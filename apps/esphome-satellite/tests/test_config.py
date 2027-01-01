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


def test_turn_silence_s_with_people_caps_detector_headroom_and_session_hang(tmp_path: Path):
    from esphome_satellite.session import Session
    from onmysayso_voice.transport.segment import EnergyVad

    profiles = tmp_path / "voices.npz"
    people = {"profiles": str(profiles), "unknown": "kitchen-someone", "accounts": {"maya": "kitchen-maya"}}

    # Without [people], 451 ms is allowed when turn_silence_s = 1.2 s.
    cfg_plain = config(listening={"turn_silence_s": 1.2, "turn_detector_min_silence_ms": 451})
    assert cfg_plain.turn_detector.min_silence_ms == 451

    # With [people], each recording is capped at 600 ms so min_silence_ms must stay <= 450.
    cfg_ok = config(people=people, listening={"turn_silence_s": 1.2, "turn_detector_min_silence_ms": 450})
    assert cfg_ok.turn_detector.min_silence_ms == 450
    with pytest.raises(ConfigError, match="450"):
        config(people=people, listening={"turn_silence_s": 1.2, "turn_detector_min_silence_ms": 451})

    # Session passes voices_apart to segmenter_factory and moves extra wait into unfinished_wait_s.
    class _FakeBrain:
        pass

    class _FakeStt:
        async def transcribe(self, pcm: bytes) -> str:
            return ""

    class _FakeTts:
        async def synthesize(self, text: str):
            if False:
                yield b""

    s_plain = Session(
        config(listening={"turn_silence_s": 2.0, "unfinished_wait_s": 0.8}),
        environ={"ESP_TOKEN": "tok"},
        brain=_FakeBrain(),
        stt=_FakeStt(),
        tts=_FakeTts(),
        vad_factory=EnergyVad,
    )
    assert s_plain.core._segmenter_factory(EnergyVad())._hang == 2000 // 30
    assert s_plain.core._unfinished_wait_s == pytest.approx(0.8)

    s_people = Session(
        config(people=people, listening={"turn_silence_s": 2.0, "unfinished_wait_s": 0.8}),
        environ={"ESP_TOKEN": "tok"},
        brain=_FakeBrain(),
        stt=_FakeStt(),
        tts=_FakeTts(),
        vad_factory=EnergyVad,
        picker=object(),
    )
    assert s_people.core._segmenter_factory(EnergyVad())._hang == 600 // 30
    assert s_people.core._unfinished_wait_s == pytest.approx(1.4)

    # An injected picker without [people] still counts as telling voices apart.
    s_injected = Session(
        config(listening={"turn_silence_s": 2.0, "unfinished_wait_s": 0.8}),
        environ={"ESP_TOKEN": "tok"},
        brain=_FakeBrain(),
        stt=_FakeStt(),
        tts=_FakeTts(),
        vad_factory=EnergyVad,
        picker=object(),
    )
    assert s_injected.core._segmenter_factory(EnergyVad())._hang == 600 // 30
    assert s_injected.core._unfinished_wait_s == pytest.approx(1.4)
