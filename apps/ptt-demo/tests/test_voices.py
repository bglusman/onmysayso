"""Per-user voice book, voice packs and clone-reference preparation."""

from pathlib import Path

import numpy as np
import pytest

from ptt_demo.__main__ import DEFAULT_BOOK, parse, voice_profile
from onmysayso_voice.voices import (
    DEFAULT_PACKS,
    VoiceProfile,
    load_book,
    load_pack,
    prepare_reference,
    trim_silence,
)

BOOK = """
[default]
backend = "chatterbox-turbo"

[users.alice]
backend = "qwen3-tts-1.7b"
voice = "serena"
style = "warm"

[users.bob]
backend = "chatterbox"
reference = "refs/bob.wav"
exaggeration = 0.7

[users.carol]
pack = "robot"
fx = "none"
"""


@pytest.fixture
def book(tmp_path: Path) -> Path:
    packs = tmp_path / "packs" / "robot"
    packs.mkdir(parents=True)
    (packs / "profile.toml").write_text('backend = "chatterbox-turbo"\nfx = "dashboard"\n')
    (packs / "reference.wav").write_bytes(b"")
    (packs / "reference.txt").write_text("hello robot\n")
    p = tmp_path / "voices.toml"
    p.write_text(BOOK)
    return p


def test_each_user_gets_their_profile(book: Path) -> None:
    b = load_book(book, book.parent / "packs")
    assert b.select("alice") == VoiceProfile("qwen3-tts-1.7b", voice="serena", style="warm")
    assert b.select("Bob").reference == book.parent / "refs" / "bob.wav"


def test_unknown_or_uncertain_speaker_gets_household_default(book: Path) -> None:
    b = load_book(book, book.parent / "packs")
    assert b.select("mallory") == b.default
    assert b.select(None) == b.default
    assert b.select("alice", confidence=0.4) == b.default
    assert b.select("alice", confidence=0.9).voice == "serena"


def test_pack_supplies_reference_and_entry_overrides(book: Path) -> None:
    p = load_book(book, book.parent / "packs").select("carol")
    assert p.reference == book.parent / "packs" / "robot" / "reference.wav"
    assert p.reference_text == "hello robot" and p.fx == "none"


def test_dropped_in_reference_replaces_pack_preset_voice_and_qwen_style(tmp_path: Path) -> None:
    d = tmp_path / "butler"
    d.mkdir()
    (d / "profile.toml").write_text('backend = "qwen3-tts-1.7b"\nvoice = "aiden"\nstyle = "dry"\n')
    (d / "reference.wav").write_bytes(b"")
    p = load_pack("butler", tmp_path)
    assert p.voice is None and p.style is None and p.is_clone


def test_missing_book_means_turbo_for_everyone(tmp_path: Path) -> None:
    assert load_book(tmp_path / "nope.toml").select("anyone").backend == "chatterbox-turbo"


def test_unknown_profile_key_rejected(tmp_path: Path) -> None:
    p = tmp_path / "v.toml"
    p.write_text('[default]\nbackend = "chatterbox-turbo"\nvoise = "x"\n')
    with pytest.raises(ValueError, match="voise"):
        load_book(p)


@pytest.mark.parametrize("backend", ["kokoro", "samantha"])
def test_retired_voices_are_not_offered(backend: str) -> None:
    with pytest.raises(ValueError, match="not offered"):
        VoiceProfile(backend).validate()


def test_breeze_needs_personal_use_opt_in() -> None:
    with pytest.raises(ValueError, match="personal, non-commercial"):
        VoiceProfile("breeze-tts-2").validate()
    assert VoiceProfile("breeze-tts-2", personal_use=True).validate()


def test_reference_never_goes_to_hosted_voice() -> None:
    with pytest.raises(ValueError, match="cloning is local only"):
        VoiceProfile("elevenlabs", reference=Path("r.wav")).validate()


def test_shipped_book_and_packs_parse() -> None:
    b = load_book(DEFAULT_BOOK, DEFAULT_PACKS)
    assert b.default.backend == "chatterbox-turbo"
    for d in DEFAULT_PACKS.iterdir():
        if d.is_dir():
            load_pack(d.name).validate()


def test_cli_user_and_overrides(book: Path) -> None:
    packs = ["--voice-packs", str(book.parent / "packs")]
    parse_ = lambda argv: parse(argv + packs)
    a = parse_(["--voices", str(book), "--user", "alice"])
    assert voice_profile(a).voice == "serena"
    a = parse_(["--voices", str(book), "--user", "alice", "--voice-ref", "/tmp/me.wav"])
    p = voice_profile(a)
    assert p.backend == "qwen3-tts-1.7b" and p.voice is None and p.reference == Path("/tmp/me.wav")
    a = parse_(["--voices", str(book), "--user", "alice", "--tts", "chatterbox-turbo", "--voice-fx", "computer"])
    assert voice_profile(a) == VoiceProfile("chatterbox-turbo", fx="computer")
    assert voice_profile(parse_(["--voices", str(book), "--user", "zed"])).backend == "chatterbox-turbo"
    with pytest.raises(ValueError, match="personal"):
        voice_profile(parse_(["--voices", str(book), "--tts", "breeze-tts-2"]))
    assert voice_profile(parse_(["--voices", str(book), "--tts", "breeze-tts-2", "--personal-use"])).personal_use


def _tone(s: float, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(s * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_trim_silence_drops_quiet_edges() -> None:
    x = np.concatenate([np.zeros(16000, np.float32), _tone(2.0), np.zeros(16000, np.float32)])
    y = trim_silence(x, 16000)
    assert 2.0 <= len(y) / 16000 <= 2.3


def test_prepare_reference_resamples_normalises_and_warns_when_short() -> None:
    x = np.concatenate([np.zeros(8000, np.float32), _tone(4.0)])
    y, warns = prepare_reference(np.stack([x, x], 1), 16000, 24000)
    assert abs(len(y) / 24000 - 4.0) < 0.2
    assert abs(np.max(np.abs(y)) - 10 ** (-1 / 20)) < 1e-3
    assert warns and "~5 s" in warns[0]


def test_prepare_reference_rejects_tiny_and_caps_long_clips() -> None:
    with pytest.raises(ValueError, match="at least"):
        prepare_reference(_tone(2.0), 16000, 24000)
    y, warns = prepare_reference(_tone(14.0), 16000, 24000, backend="ming")
    assert len(y) == 10 * 24000 and "first 10 s" in warns[0]
    y, warns = prepare_reference(_tone(10.0), 16000, 16000)
    assert not warns
