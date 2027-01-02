"""Embedder loading for the live step and the experiment scripts. Heavy imports are lazy.

Weights live outside the repo under ``HA_VENDOR_DIR`` (default ~/onmysayso-data/vendor). ReDimNet2 is loaded with
``weights_only=True``; its code is the untrusted vendored repo.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Callable

import numpy as np

MODELS = ("redimnet2_b3", "redimnet2_b6", "campplus", "wespeaker_resnet34", "wespeaker_campp", "ecapa")
SHERPA = {"campplus": "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
          "wespeaker_resnet34": "wespeaker_en_voxceleb_resnet34.onnx",
          "wespeaker_campp": "wespeaker_en_voxceleb_CAM++.onnx"}  # the files of sherpa-models; not all are run by sherpa-onnx


def vendor_dir() -> Path:
    return Path(os.environ.get("HA_VENDOR_DIR", Path.home() / "onmysayso-data" / "vendor"))


class ModelMissing(FileNotFoundError):
    """A file of a voice model is not there. The message says which, where it was looked for, and how to get it."""


_SHERPA_RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"  # spelled so upstream


def _require(model: str) -> None:
    v = vendor_dir()
    if model in SHERPA:
        needed = [(v / "sherpa-models" / SHERPA[model], f"download {_SHERPA_RELEASE}{SHERPA[model]}")]
    elif model == "ecapa":
        needed = [(v / "wespeaker-ecapa" / "voxceleb_ECAPA512.onnx",
                   "get the ECAPA512 ONNX model of the WeSpeaker project (https://github.com/wenet-e2e/wespeaker, docs/pretrained.md)")]
    else:
        how = "get the code and the checkpoint from the ReDimNet2 project (https://github.com/PalabraAI/redimnet2)"
        needed = [(v / "redimnet2" / "repo", how), (v / "redimnet2" / f"{model.split('_')[1]}-vox2-lm.pt", how)]
    for path, how in needed:
        if not path.exists():
            setting = "set to it" if "HA_VENDOR_DIR" in os.environ else "not set, so the default"
            raise ModelMissing(f"the voice model {model!r} is missing: there is no {path.name!r} in the folder {path.parent} "
                               f"(HA_VENDOR_DIR, {setting}: {v}). To get it, {how} and put it there, "
                               "or set HA_VENDOR_DIR to the folder that has it")


def front_end(model: str) -> str:
    """What saved voices are marked with: embeddings can be compared only if the same model got its sound the same way."""
    return f"{model}/" + ("sherpa" if model == "campplus" else "fbank-cmn" if model == "ecapa" or model in SHERPA else "wave")


class _Embedder:
    def __init__(self, run: Callable[[np.ndarray], np.ndarray], mark: str) -> None:
        self._run, self.front_end = run, mark

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self._run(x)


def load_embedder(model: str, num_threads: int = 1) -> Callable[[np.ndarray], np.ndarray]:
    """The model as a function of 16 kHz mono sound. Its ``front_end`` attribute is what saved voices are marked with."""
    return _Embedder(_load(model, num_threads), front_end(model))


def _load(model: str, num_threads: int) -> Callable[[np.ndarray], np.ndarray]:
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; expected one of {MODELS}")
    _require(model)
    v = vendor_dir()
    if model == "campplus":
        import sherpa_onnx

        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(v / "sherpa-models" / SHERPA[model]), num_threads=num_threads, provider="cpu")
        sx = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)

        def run(x: np.ndarray) -> np.ndarray:
            s = sx.create_stream()
            s.accept_waveform(sample_rate=16000, waveform=np.asarray(x, dtype=np.float32))
            s.input_finished()
            return np.array(sx.compute(s))
        return run
    if model == "ecapa" or model in SHERPA:
        # The WeSpeaker models. sherpa-onnx hands them sound they were not trained on (no mean normalization), which makes
        # strangers and members of the household sound alike, so their features are made here.
        path = v / "wespeaker-ecapa" / "voxceleb_ECAPA512.onnx" if model == "ecapa" else v / "sherpa-models" / SHERPA[model]
        window = "povey" if model == "ecapa" else "hamming"  # hamming is what WeSpeaker uses; ecapa was measured with povey
        try:
            import kaldi_native_fbank as knf
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                f"kaldi-native-fbank and onnxruntime are required for the {model} embedder; "
                "install onmysayso-voice[ecapa] (uv sync --all-packages --extra ecapa)"
            ) from exc

        so = ort.SessionOptions()
        so.intra_op_num_threads = num_threads
        sess = ort.InferenceSession(str(path), so,
                                    providers=["CPUExecutionProvider"])

        def run(x: np.ndarray) -> np.ndarray:
            o = knf.FbankOptions()
            o.frame_opts.dither, o.frame_opts.samp_freq, o.mel_opts.num_bins = 0.0, 16000, 80
            o.frame_opts.window_type = window
            fb = knf.OnlineFbank(o)
            fb.accept_waveform(16000, (np.asarray(x, dtype=np.float32) * 32768.0).tolist())
            fb.input_finished()
            f = np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)])
            f = f - f.mean(axis=0, keepdims=True)
            return np.asarray(sess.run(None, {"feats": f[None].astype(np.float32)})[0])[0]
        return run
    try:
        import torch  # pyright: ignore[reportMissingImports] - not installed on Linux
    except ImportError as exc:
        raise ImportError("torch is required for redimnet2 embedders; install onmysayso-voice[redimnet]") from exc

    torch.set_num_threads(num_threads)
    repo = str(v / "redimnet2" / "repo")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    mod = importlib.import_module("redimnet2.redimnet2")
    ckpt = torch.load(v / "redimnet2" / f"{model.split('_')[1]}-vox2-lm.pt", map_location="cpu", weights_only=True)
    net = mod.ReDimNet2Wrap(**ckpt["model_config"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    def run(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return net(torch.from_numpy(np.asarray(x, dtype=np.float32))[None]).numpy()[0]
    return run
