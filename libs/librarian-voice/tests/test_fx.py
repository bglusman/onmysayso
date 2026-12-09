"""--voice-fx effects chains."""

import numpy as np
import pytest

from librarian_voice.fx import PRESETS, FxChain, apply_fx

SR = 24000


def _speechish(n: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    return np.clip(0.3 * rng.standard_normal(n), -1, 1).astype(np.float32)


@pytest.mark.parametrize("preset", PRESETS)
def test_chunked_equals_whole_so_streaming_is_click_free(preset: str) -> None:
    x = _speechish(SR)
    whole = FxChain(preset, SR)(x)
    c = FxChain(preset, SR)
    parts = np.concatenate([c(x[:7000]), c(x[7000:13001]), c(x[13001:])])
    assert np.allclose(whole, parts, atol=1e-5)
    assert np.max(np.abs(whole)) <= 1.0 and whole.dtype == np.float32


def test_kitt_removes_low_rumble() -> None:
    t = np.arange(SR) / SR
    rumble = (0.5 * np.sin(2 * np.pi * 50 * t)).astype(np.float32)
    assert np.std(FxChain("dashboard", SR)(rumble)[SR // 2:]) < 0.1 * np.std(rumble)


def test_none_is_passthrough_and_unknown_rejected() -> None:
    x = _speechish(100)
    assert np.array_equal(FxChain("none", SR)(x), x)
    with pytest.raises(ValueError, match="unknown --voice-fx"):
        FxChain("chorus9000", SR)


def test_apply_fx_wraps_each_utterance() -> None:
    synth = apply_fx("computer", SR, lambda text: iter([_speechish(500), _speechish(500)]))
    assert sum(len(a) for a in synth("hi")) == 1000
    base = lambda text: iter([])
    assert apply_fx(None, SR, base) is base
