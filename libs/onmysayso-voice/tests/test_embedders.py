"""The sound a voice model is given."""

from __future__ import annotations

import sys
import types

import kaldi_native_fbank as knf
import numpy as np
import pytest

from onmysayso_voice.speakerid.embedders import SHERPA, load_embedder


def fbank(x: np.ndarray, window: str) -> np.ndarray:
    """As the WeSpeaker project makes its features: 16-bit sample values, 80 bands, the mean of each band taken out."""
    o = knf.FbankOptions()
    o.frame_opts.dither, o.frame_opts.samp_freq, o.mel_opts.num_bins, o.frame_opts.window_type = 0.0, 16000, 80, window
    fb = knf.OnlineFbank(o)
    fb.accept_waveform(16000, (x * 32768.0).tolist())
    fb.input_finished()
    f = np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)])
    return f - f.mean(axis=0)


@pytest.mark.parametrize("model,window", [("wespeaker_resnet34", "hamming"), ("wespeaker_campp", "hamming"), ("ecapa", "povey")])
def test_a_wespeaker_model_gets_mean_normalized_features_of_its_own_file(tmp_path, monkeypatch, model, window):
    path = tmp_path / ("wespeaker-ecapa/voxceleb_ECAPA512.onnx" if model == "ecapa" else f"sherpa-models/{SHERPA[model]}")
    path.parent.mkdir()
    path.write_bytes(b"not a real model")
    monkeypatch.setenv("HA_VENDOR_DIR", str(tmp_path))
    given: list[tuple[str, np.ndarray]] = []

    class Session:
        def __init__(self, file: str, *_: object, **__: object) -> None:
            self.file = file

        def run(self, _: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            given.append((self.file, feed["feats"]))
            return [np.array([[1.0, 2.0]])]

    fake = types.SimpleNamespace(InferenceSession=Session, SessionOptions=types.SimpleNamespace)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    x = np.random.default_rng(0).normal(0, 0.1, 16000).astype(np.float32)
    assert load_embedder(model)(x).tolist() == [1.0, 2.0]
    ((file, feats),) = given
    assert file == str(path)
    np.testing.assert_allclose(feats[0], fbank(x, window), atol=1e-3)
