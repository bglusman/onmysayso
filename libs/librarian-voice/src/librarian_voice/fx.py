"""--voice-fx: small streaming effects chains (numpy + scipy) on the reply voice.

These colour a stock voice. Each chain keeps filter state across chunks so
streamed TTS output stays click-free.

- ``dashboard``: car-dashboard synth: telephone band-pass, a metallic feedback comb and a light 30 Hz ring mod.
- ``computer``: ship-computer clarity: high-pass, a gentle presence lift via band-limiting, a short comb for a
  faint synthetic sheen and soft limiting. The flat cadence comes from the style prompt, not the effect.
- ``none``: passthrough.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np

PRESETS = ("none", "dashboard", "computer")


class _Biquadish:
    """A scipy IIR filter with carried state."""

    def __init__(self, b: np.ndarray, a: np.ndarray) -> None:
        from scipy.signal import lfilter_zi
        self.b, self.a = b, a
        self.zi = lfilter_zi(b, a) * 0.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        from scipy.signal import lfilter
        y, self.zi = lfilter(self.b, self.a, x, zi=self.zi)
        return y


def _comb(sr: int, delay_ms: float, gain: float) -> _Biquadish:
    d = max(1, int(sr * delay_ms / 1000))
    a = np.zeros(d + 1)
    a[0], a[d] = 1.0, -gain
    return _Biquadish(np.array([1.0 - gain]), a)


def _butter(wn: float | list[float], btype: str) -> _Biquadish:
    """A second-order Butterworth stage."""
    from scipy.signal import butter

    ba = butter(2, wn, btype, output="ba")
    assert ba is not None, "butter returns coefficients for output='ba'"
    return _Biquadish(np.asarray(ba[0]), np.asarray(ba[1]))


class FxChain:
    def __init__(self, preset: str, sr: int) -> None:
        if preset not in PRESETS:
            raise ValueError(f"unknown --voice-fx {preset!r}; choose from {list(PRESETS)}")
        self.preset, self.sr, self._n = preset, sr, 0
        nyq = sr / 2
        if preset == "dashboard":
            self.stages = [_butter([300 / nyq, min(3400, nyq * 0.9) / nyq], "band"),
                           _comb(sr, 6.0, 0.45)]
            self.ring_hz, self.ring_mix = 30.0, 0.3
        elif preset == "computer":
            self.stages = [_butter(180 / nyq, "high"),
                           _butter(min(7000, nyq * 0.9) / nyq, "low"),
                           _comb(sr, 2.5, 0.2)]
            self.ring_hz, self.ring_mix = 0.0, 0.0
        else:
            self.stages = []
            self.ring_hz, self.ring_mix = 0.0, 0.0

    def __call__(self, chunk: np.ndarray) -> np.ndarray:
        x = np.asarray(chunk, dtype=np.float64).reshape(-1)
        if self.preset == "none" or not len(x):
            return x.astype(np.float32)
        for s in self.stages:
            x = s(x)
        if self.ring_mix:
            t = (np.arange(len(x)) + self._n) / self.sr
            x = x * (1 - self.ring_mix + self.ring_mix * np.sin(2 * np.pi * self.ring_hz * t))
        self._n += len(x)
        return (np.tanh(1.5 * x) / np.tanh(1.5)).astype(np.float32)  # soft limit, unity at full scale


def apply_fx(preset: str | None, sr: int, synth: Callable[[str], Iterator]) -> Callable[[str], Iterator]:
    """Wrap a synth(text) generator with a fresh effects chain per utterance."""
    if not preset or preset == "none":
        return synth

    def fx_synth(text: str) -> Iterator:
        chain = FxChain(preset, sr)
        for a in synth(text):
            yield chain(np.asarray(a))
    return fx_synth
