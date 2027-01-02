import sys
import tomllib
from pathlib import Path

import pytest
from satfakes import config

from onmysayso_client.settings import ConfigError
from onmysayso_voice.speakerid.policy import Tier
from onmysayso_voice.voxturn import VOXTURN_LICENSE
from onmysayso_voice.wakeword import keyword_lines
from local_satellite import __main__ as cli
from local_satellite.config import load_config, parse_config
from onmysayso_voice.turn_config import TurnDetectorError, build_turn_detector_factory

EXAMPLE = Path(__file__).parents[1] / "config.example.toml"


def test_the_example_is_valid_and_has_the_safe_defaults():
    cfg = load_config(EXAMPLE)
    assert (cfg.wake, cfg.echo, cfg.turn_detector.detector, cfg.turn_detector.voxturn_model_dir) == ("acoustic", "mute", "silence", None)
    minimal = config()
    assert (minimal.wake, minimal.echo, minimal.tone, minimal.turn_detector.detector) == ("acoustic", "mute", True, "silence")
    assert build_turn_detector_factory(minimal.turn_detector) is None


def test_voxturn_is_opt_in_states_license_and_needs_local_dir(tmp_path: Path):
    with pytest.raises(ConfigError, match=r"CC BY-NC 4\.0"):
        config(listening={"turn_detector": "voxturn"})
    with pytest.raises(ConfigError, match="turn_detector_eot_threshold"):
        config(listening={"turn_detector_eot_threshold": 1.5})
    missing_cfg = config(listening={"turn_detector": "voxturn", "voxturn_model_dir": str(tmp_path / "missing")})
    with pytest.raises(TurnDetectorError, match=r"CC BY-NC 4\.0"):
        build_turn_detector_factory(missing_cfg.turn_detector)
    model_dir = tmp_path / "voxturn"
    model_dir.mkdir()
    ok_cfg = config(listening={"turn_detector": "voxturn", "voxturn_model_dir": str(model_dir), "turn_detector_eot_threshold": 0.75})
    assert ok_cfg.turn_detector.detector == "voxturn"
    assert ok_cfg.turn_detector.eot_threshold == 0.75
    assert build_turn_detector_factory(ok_cfg.turn_detector) is not None
    assert "CC BY-NC 4.0" in VOXTURN_LICENSE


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


def test_session_wires_voxturn_factory_and_preloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from satfakes import Brain, FakeRoom, LoudWake, Stt, Tts

    from onmysayso_voice.transport import EnergyVad, Segmenter
    from onmysayso_voice.turn_detector import SilenceHangDetector
    from local_satellite import session as sess_mod
    from onmysayso_voice import turn_config

    # Default silence mode leaves VoiceCore on plain Segmenter.
    plain = sess_mod.Session(
        config(), FakeRoom(), environ={}, spotter=LoudWake(), stt=Stt(), tts=Tts(), brain=Brain(), vad_factory=EnergyVad,
    )
    assert plain.core._segmenter_factory is Segmenter

    model_dir = tmp_path / "voxturn"
    model_dir.mkdir()
    calls = 0

    def fake_factory():
        nonlocal calls
        calls += 1
        return SilenceHangDetector()

    monkeypatch.setattr(turn_config, "make_voxturn_factory", lambda model_dir, **options: fake_factory)
    vox_cfg = config(listening={"turn_detector": "voxturn", "voxturn_model_dir": str(model_dir), "turn_detector_eot_threshold": 0.72})
    vox = sess_mod.Session(
        vox_cfg, FakeRoom(), environ={}, spotter=LoudWake(), stt=Stt(), tts=Tts(), brain=Brain(), vad_factory=EnergyVad,
    )
    assert calls == 1  # preloaded at startup before entering the live audio loop
    seg_factory = vox.core._segmenter_factory
    assert seg_factory.func is Segmenter  # type: ignore[attr-defined]
    assert seg_factory.keywords["turn_detector_factory"] is fake_factory  # type: ignore[attr-defined]
    assert seg_factory.keywords["eot_threshold"] == 0.72  # type: ignore[attr-defined]


def test_the_command_line_reports_a_bad_config_without_a_traceback(tmp_path, capsys):
    assert cli.main(["--config", str(tmp_path / "none.toml"), "run"]) == 2
    assert "config.example.toml" in capsys.readouterr().err


@pytest.mark.parametrize("exc_cls", [AttributeError, ImportError, OSError, RuntimeError, SyntaxError, TypeError, ValueError])
def test_session_wraps_voxturn_preload_errors_in_config_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc_cls):
    from satfakes import Brain, FakeRoom, LoudWake, Stt, Tts

    from onmysayso_voice.transport import EnergyVad
    from local_satellite import session as sess_mod
    from onmysayso_voice import turn_config

    model_dir = tmp_path / "voxturn"
    model_dir.mkdir()

    def boom_factory():
        raise exc_cls("preload boom")

    monkeypatch.setattr(turn_config, "make_voxturn_factory", lambda model_dir, **options: boom_factory)
    vox_cfg = config(listening={"turn_detector": "voxturn", "voxturn_model_dir": str(model_dir)})
    with pytest.raises(ConfigError, match="preload boom"):
        sess_mod.Session(
            vox_cfg, FakeRoom(), environ={}, spotter=LoudWake(), stt=Stt(), tts=Tts(), brain=Brain(), vad_factory=EnergyVad,
        )


def _without_portaudio(monkeypatch):
    import builtins
    real = builtins.__import__

    def without(name, *a, **k):
        if name == "sounddevice":
            raise OSError("PortAudio library not found")   # what the package does on a Linux that has no libportaudio2
        return real(name, *a, **k)
    monkeypatch.delitem(__import__("sys").modules, "sounddevice", raising=False)
    monkeypatch.setattr(builtins, "__import__", without)


def test_without_portaudio_it_names_the_package_instead_of_a_traceback(monkeypatch, capsys):
    _without_portaudio(monkeypatch)
    assert cli.main(["devices"]) == 2
    assert "libportaudio2" in capsys.readouterr().err


async def test_without_portaudio_check_still_looks_at_everything_else(monkeypatch, capsys):
    _without_portaudio(monkeypatch)
    monkeypatch.delenv("SAT_TOKEN", raising=False)
    assert await cli.check(config(tts={"port": 1}, stt={"port": 1})) == 1
    out = capsys.readouterr().out
    assert out.count("libportaudio2") == 1 and "no input device" not in out
    assert "recording is off" in out and "Wyoming TTS 127.0.0.1:1 failed" in out


@pytest.mark.parametrize(("name", "said"), [("the small room upstairs on left", True), ("the small room upstairs left", False)])
async def test_check_says_when_the_assistant_will_not_be_told_the_room_name(monkeypatch, capsys, name, said):
    _without_portaudio(monkeypatch)
    monkeypatch.delenv("SAT_TOKEN", raising=False)
    cfg = config(room={"name": name, "kind": "shared", "account": "den-voice"}, tts={"port": 1}, stt={"port": 1})
    await cli.check(cfg)
    out = capsys.readouterr().out
    assert (f"[room] name of {cfg.core.device_id}: the assistant is not told the room name: use at most 5 words" in out) is said


def test_turn_silence_s_is_accepted_within_bounds():
    assert config().turn_detector.turn_silence_s == 0.6
    assert config(listening={"turn_silence_s": 1.2}).turn_detector.hang_ms == 1200
    with pytest.raises(ConfigError, match="turn_silence_s"):
        config(listening={"turn_silence_s": 0.25})
    with pytest.raises(ConfigError, match="turn_silence_s"):
        config(listening={"turn_silence_s": 3.5})


def test_turn_silence_s_with_people_caps_detector_headroom_and_session_hang(tmp_path: Path):
    from local_satellite.session import Session
    from onmysayso_voice.transport.segment import EnergyVad

    profiles = tmp_path / "voices.npz"
    people = {"profiles": str(profiles), "unknown": "office-someone", "accounts": {"maya": "office-maya"}}

    cfg_plain = config(listening={"turn_silence_s": 1.2, "turn_detector_min_silence_ms": 451})
    assert cfg_plain.turn_detector.min_silence_ms == 451

    cfg_ok = config(people=people, listening={"turn_silence_s": 1.2, "turn_detector_min_silence_ms": 450})
    assert cfg_ok.turn_detector.min_silence_ms == 450
    with pytest.raises(ConfigError, match="450"):
        config(people=people, listening={"turn_silence_s": 1.2, "turn_detector_min_silence_ms": 451})

    class _NoopSpotter:
        def feed(self, pcm: bytes) -> bool:
            return False

        def reset(self) -> None:
            pass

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
        backend=object(),
        environ={"SAT_TOKEN": "tok"},
        spotter=_NoopSpotter(),
        brain=_FakeBrain(),
        stt=_FakeStt(),
        tts=_FakeTts(),
        vad_factory=EnergyVad,
    )
    assert s_plain.core._segmenter_factory(EnergyVad())._hang == 2000 // 30
    assert s_plain.core._unfinished_wait_s == pytest.approx(0.8)

    s_people = Session(
        config(people=people, listening={"turn_silence_s": 2.0, "unfinished_wait_s": 0.8}),
        backend=object(),
        environ={"SAT_TOKEN": "tok"},
        spotter=_NoopSpotter(),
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
        backend=object(),
        environ={"SAT_TOKEN": "tok"},
        spotter=_NoopSpotter(),
        brain=_FakeBrain(),
        stt=_FakeStt(),
        tts=_FakeTts(),
        vad_factory=EnergyVad,
        picker=object(),
    )
    assert s_injected.core._segmenter_factory(EnergyVad())._hang == 600 // 30
    assert s_injected.core._unfinished_wait_s == pytest.approx(1.4)


def test_the_install_steps_add_what_the_example_wake_phrases_need(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sentencepiece", None)  # as a sync without extras leaves it: not installed
    phrases = tomllib.loads(EXAMPLE.read_text())["listening"]["phrases"]
    try:
        keyword_lines(tuple(p.upper() for p in phrases), 2.0, 0.15, tmp_path / "bpe.model")
    except ImportError:
        for readme in (EXAMPLE.parents[2] / "README.md", EXAMPLE.with_name("README.md")):
            assert "uv sync --locked --extra wake" in readme.read_text(), readme
