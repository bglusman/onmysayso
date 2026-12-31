from __future__ import annotations

import sys
import threading
import time
import types
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import onmysayso_voice.voxturn as vt
from onmysayso_voice.transport.segment import FRAME_BYTES, FRAME_MS, Segmenter
from onmysayso_voice.transport.types import SAMPLE_RATE
from onmysayso_voice.turn_detector import TurnExample, TurnSignal, evaluate_detector
from onmysayso_voice.voxturn import (
    VOXTURN_LICENSE,
    VOXTURN_WINDOW_SAMPLES,
    VoxTurnDetector,
    load_voxturn_model,
    make_voxturn_factory,
)

FRAME_SAMPLES = FRAME_BYTES // 2


def _frame(value: int, *, samples: int = FRAME_SAMPLES) -> bytes:
    return int(value).to_bytes(2, "little", signed=True) * samples


class _FakeVoxTurn:
    def __init__(self, scores: list[float], *, delay_s: float = 0.0) -> None:
        self._scores = list(scores)
        self._delay_s = delay_s
        self.calls: list[tuple[np.ndarray, int, list[str] | None]] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self._guard = threading.Lock()

    def predict(
        self,
        audio: Any,
        sample_rate: int = SAMPLE_RATE,
        questions: list[str] | None = None,
    ) -> Mapping[str, Mapping[str, float]]:
        with self._guard:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            idx = min(len(self.calls), len(self._scores) - 1)
            self.calls.append((np.array(audio, copy=True), sample_rate, list(questions) if questions is not None else None))
        try:
            if self._delay_s > 0:
                time.sleep(self._delay_s)
            p_yes = self._scores[idx]
            return {"eot": {"yes": p_yes, "no": 1.0 - p_yes}}
        finally:
            with self._guard:
                self.in_flight -= 1


class _StubVad:
    def __init__(self, flags: list[bool]) -> None:
        self._flags = iter(flags)

    def is_speech(self, frame: bytes) -> bool:
        return next(self._flags, False)


def _wait_until(pred, *, timeout_s: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.005)
    return pred()


def test_license_and_protocol_markers() -> None:
    assert "CC BY-NC 4.0" in VOXTURN_LICENSE
    det = VoxTurnDetector(_FakeVoxTurn([0.1]))
    assert det.name == "voxturn"
    assert det.is_slow is True
    assert det.needs_utterance is False
    assert "end_of_turn" in det.capabilities
    assert "will_continue" in det.capabilities


def test_heavy_deps_are_not_imported_at_module_load() -> None:
    import ast

    src = Path(vt.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    top_level_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level_imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            top_level_imports.add(node.module.split(".")[0])
    for mod in ("torch", "transformers", "peft", "safetensors", "huggingface_hub", "scipy", "voxturn"):
        assert mod not in top_level_imports
    assert "snapshot_download" not in src
    assert "import huggingface_hub" not in src
    assert "from huggingface_hub" not in src


def test_validation_rejects_bad_arguments() -> None:
    fake = _FakeVoxTurn([0.2])
    with pytest.raises(ValueError, match="requery_ms"):
        VoxTurnDetector(fake, requery_ms=-1)
    with pytest.raises(ValueError, match="window_samples"):
        VoxTurnDetector(fake, window_samples=0)
    with pytest.raises(ValueError, match="eot"):
        VoxTurnDetector(fake, questions=("resume",))
    with pytest.raises(ValueError, match="model_dir"):
        make_voxturn_factory()
    det = VoxTurnDetector(fake)
    with pytest.raises(ValueError, match="silence_ms"):
        det.push_frame(_frame(0), is_speech=False, silence_ms=-1)


def test_only_queries_during_silence_and_respects_requery_ms() -> None:
    fake = _FakeVoxTurn([0.2, 0.9])
    det = VoxTurnDetector(fake, requery_ms=250, min_silence_ms=0)

    # Idle and speech frames do not call the model.
    assert det.push_frame(_frame(0), is_speech=False, silence_ms=0).end_of_turn == 0.0
    assert det.push_frame(_frame(1000), is_speech=True, silence_ms=0).end_of_turn == 0.0
    assert fake.calls == []

    # First silence frame queries immediately.
    sig1 = det.push_frame(_frame(0), is_speech=False, silence_ms=30)
    assert len(fake.calls) == 1
    assert sig1.end_of_turn == pytest.approx(0.2)
    assert sig1.will_continue == pytest.approx(0.8)

    # Consecutive 30 ms frames before requery_ms return cached decision with elapsed_ms=0.0
    # (feeding real frame counts catches 2x byte-count bugs in _should_query).
    for sil_ms in range(60, 270, 30):
        sig_cached = det.push_frame(_frame(0), is_speech=False, silence_ms=sil_ms)
        assert len(fake.calls) == 1
        assert sig_cached.end_of_turn == pytest.approx(0.2)
        assert sig_cached.will_continue == pytest.approx(0.8)
        assert sig_cached.elapsed_ms == 0.0
        assert sig_cached.undecided is False

    # Reaching requery_ms triggers a fresh prediction.
    sig2 = det.push_frame(_frame(0), is_speech=False, silence_ms=280)
    assert len(fake.calls) == 2
    assert sig2.end_of_turn == pytest.approx(0.9)
    assert sig2.will_continue == pytest.approx(0.1)
    assert sig2.undecided is False


def test_window_is_left_padded_and_capped_at_8s() -> None:
    fake = _FakeVoxTurn([0.5])
    det = VoxTurnDetector(fake, requery_ms=0, min_silence_ms=0)
    det.push_frame(_frame(16384), is_speech=True, silence_ms=0)
    det.push_frame(_frame(0), is_speech=False, silence_ms=30)
    audio, sr, qs = fake.calls[0]
    assert sr == SAMPLE_RATE
    assert qs == ["eot"]
    assert audio.dtype == np.float32
    assert audio.shape == (VOXTURN_WINDOW_SAMPLES,)
    assert np.all(audio[: VOXTURN_WINDOW_SAMPLES - 2 * FRAME_SAMPLES] == 0.0)
    speech_slice = audio[VOXTURN_WINDOW_SAMPLES - 2 * FRAME_SAMPLES : VOXTURN_WINDOW_SAMPLES - FRAME_SAMPLES]
    assert np.allclose(speech_slice, 16384 / 32768.0)

    # Feed more than 8 s and verify only the tail is retained.
    small = _FakeVoxTurn([0.6])
    det_small = VoxTurnDetector(small, requery_ms=0, min_silence_ms=0, window_samples=FRAME_SAMPLES * 2)
    det_small.push_frame(_frame(1000), is_speech=True, silence_ms=0)
    det_small.push_frame(_frame(2000), is_speech=True, silence_ms=0)
    det_small.push_frame(_frame(3000), is_speech=False, silence_ms=30)
    tail = small.calls[0][0]
    assert tail.shape == (FRAME_SAMPLES * 2,)
    assert np.allclose(tail[:FRAME_SAMPLES], 2000 / 32768.0)
    assert np.allclose(tail[FRAME_SAMPLES:], 3000 / 32768.0)


def test_reset_clears_buffer_and_pause_state() -> None:
    fake = _FakeVoxTurn([0.2, 0.7])
    det = VoxTurnDetector(fake, requery_ms=500, min_silence_ms=0, window_samples=FRAME_SAMPLES * 2)
    det.push_frame(_frame(4000), is_speech=True, silence_ms=0)
    det.push_frame(_frame(0), is_speech=False, silence_ms=30)
    assert len(fake.calls) == 1
    det.reset()
    det.push_frame(_frame(0), is_speech=False, silence_ms=30)
    assert len(fake.calls) == 2
    assert np.all(fake.calls[1][0] == 0.0)


def test_malformed_model_output_raises() -> None:
    class _BadModel:
        def __init__(self, payload: Any) -> None:
            self._payload = payload

        def predict(self, audio: Any, sample_rate: int = SAMPLE_RATE, questions: list[str] | None = None) -> Any:
            return self._payload

    for bad in (None, {}, {"eot": {}}, {"eot": {"yes": None}}, {"eot": {"yes": 1.5}}, {"eot": {"yes": True}}):
        det = VoxTurnDetector(_BadModel(bad), min_silence_ms=0)
        with pytest.raises(ValueError):
            det.push_frame(_frame(0), is_speech=False, silence_ms=30)


def test_numpy_scalar_probabilities_are_accepted() -> None:
    class _NumpyModel:
        def predict(self, audio: Any, sample_rate: int = SAMPLE_RATE, questions: list[str] | None = None):
            return {"eot": {"yes": np.float32(0.85), "no": np.float32(0.15)}}

    sig = VoxTurnDetector(_NumpyModel(), min_silence_ms=0).push_frame(_frame(0), is_speech=False, silence_ms=30)
    assert isinstance(sig, TurnSignal)
    assert type(sig.end_of_turn) is float
    assert sig.end_of_turn == pytest.approx(0.85, abs=1e-6)
    assert sig.will_continue == pytest.approx(0.15, abs=1e-6)


def test_load_voxturn_model_errors_and_local_module_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import logging
    import warnings

    before_loggers = set(logging.root.manager.loggerDict)
    before_filters = list(warnings.filters)
    try:
        _run_load_voxturn_model_errors_and_local_module_import(tmp_path, monkeypatch)
    finally:
        warnings.filters[:] = before_filters
        # Importing optional torch configures global torch.* loggers; restore them so later tests see clean defaults.
        for name, obj in list(logging.root.manager.loggerDict.items()):
            if name not in before_loggers and isinstance(obj, logging.Logger):
                obj.setLevel(logging.NOTSET)
                obj.disabled = False
                obj.propagate = True


def _run_load_voxturn_model_errors_and_local_module_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    missing = tmp_path / "does-not-exist"
    with pytest.raises(FileNotFoundError, match="CC BY-NC 4.0"):
        load_voxturn_model(missing)

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    monkeypatch.delitem(sys.modules, "huggingface_hub.constants", raising=False)
    monkeypatch.delitem(sys.modules, "transformers.utils.hub", raising=False)
    monkeypatch.delitem(sys.modules, "voxturn", raising=False)
    # Place a decoy voxturn.py earlier on sys.path to verify origin isolation.
    decoy_dir = tmp_path / "decoy"
    decoy_dir.mkdir()
    (decoy_dir / "voxturn.py").write_text("raise AssertionError('decoy imported')\n", encoding="utf-8")
    monkeypatch.setattr(sys, "path", [str(decoy_dir), *sys.path])

    with pytest.raises(ImportError, match="transformers>=5.19"):
        load_voxturn_model(empty_dir)
    # Failed import removes empty_dir from sys.path and forces offline env vars.
    assert str(empty_dir.resolve()) not in sys.path
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"

    # SyntaxError in model_dir/voxturn.py must not leak model_dir onto sys.path.
    bad_dir = tmp_path / "bad_syntax"
    bad_dir.mkdir()
    (bad_dir / "voxturn.py").write_text("def broken(:\n", encoding="utf-8")
    with pytest.raises(SyntaxError):
        load_voxturn_model(bad_dir)
    assert str(bad_dir.resolve()) not in sys.path

    # Already-imported hub constants with HF_HUB_OFFLINE=False fails fast.
    fake_hub = types.ModuleType("huggingface_hub.constants")
    fake_hub.HF_HUB_OFFLINE = False  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", fake_hub)
    with pytest.raises(RuntimeError, match="HF_HUB_OFFLINE"):
        load_voxturn_model(empty_dir)
    monkeypatch.delitem(sys.modules, "huggingface_hub.constants", raising=False)

    # Real local voxturn.py in model_dir loads without polluting sys.path.
    model_dir = tmp_path / "weights"
    model_dir.mkdir()
    (model_dir / "voxturn.py").write_text(
        "import numpy as np\n"
        "SEEN = []\n"
        "class _M:\n"
        "    def __init__(self):\n"
        "        self.calls = []\n"
        "    def predict(self, audio, sample_rate=16000, questions=None):\n"
        "        self.calls.append((audio.copy(), sample_rate, list(questions or [])))\n"
        "        return {'eot': {'yes': 0.3, 'no': 0.7}}\n"
        "class VoxTurn:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path, device=None):\n"
        "        SEEN.append((path, device))\n"
        "        return _M()\n",
        encoding="utf-8",
    )
    loaded = load_voxturn_model(model_dir, device="cpu")
    assert str(model_dir.resolve()) not in sys.path
    # Warm-up ran once on an 8-second silent float32 window at SAMPLE_RATE.
    assert len(loaded.calls) == 1
    w_audio, w_sr, w_q = loaded.calls[0]
    assert w_audio.shape == (VOXTURN_WINDOW_SAMPLES,)
    assert w_audio.dtype == np.float32
    assert float(np.abs(w_audio).max()) == 0.0
    assert (w_sr, w_q) == (SAMPLE_RATE, ["eot"])

    # Loading a second distinct model_dir loads from the second directory, not cached dir 1.
    model_dir_2 = tmp_path / "weights_2"
    model_dir_2.mkdir()
    (model_dir_2 / "voxturn.py").write_text(
        "class _M2:\n"
        "    tag = 'dir2'\n"
        "    def predict(self, audio, sample_rate=16000, questions=None):\n"
        "        return {'eot': {'yes': 0.1, 'no': 0.9}}\n"
        "class VoxTurn:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path, device=None):\n"
        "        return _M2()\n",
        encoding="utf-8",
    )
    loaded_2 = load_voxturn_model(model_dir_2)
    assert getattr(loaded_2, "tag", None) == "dir2"
    assert str(model_dir_2.resolve()) not in sys.path

    # A failing or malformed warm-up fails fast at load time.
    boom_dir = tmp_path / "boom"
    boom_dir.mkdir()
    (boom_dir / "voxturn.py").write_text(
        "class _Boom:\n"
        "    def predict(self, audio, sample_rate=16000, questions=None):\n"
        "        raise RuntimeError('boom')\n"
        "class VoxTurn:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path, device=None):\n"
        "        return _Boom()\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="boom"):
        load_voxturn_model(boom_dir)

    bad_out_dir = tmp_path / "bad_out"
    bad_out_dir.mkdir()
    (bad_out_dir / "voxturn.py").write_text(
        "class _BadOut:\n"
        "    def predict(self, audio, sample_rate=16000, questions=None):\n"
        "        return {}\n"
        "class VoxTurn:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path, device=None):\n"
        "        return _BadOut()\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="eot"):
        load_voxturn_model(bad_out_dir)


def test_min_silence_ms_skips_short_internal_pauses() -> None:
    fake = _FakeVoxTurn([0.95])
    det = VoxTurnDetector(fake, min_silence_ms=200, requery_ms=250)
    # Short intra-word pauses below min_silence_ms never query the model or trigger EOT.
    s1 = det.push_frame(_frame(0), is_speech=False, silence_ms=30)
    s2 = det.push_frame(_frame(0), is_speech=False, silence_ms=150)
    assert (s1.end_of_turn, s2.end_of_turn) == (0.0, 0.0)
    assert fake.calls == []
    # Once silence reaches min_silence_ms, the model is queried.
    s3 = det.push_frame(_frame(0), is_speech=False, silence_ms=200)
    assert s3.end_of_turn == pytest.approx(0.95)
    assert len(fake.calls) == 1


def test_coalesced_speech_and_pause_invalidates_stale_cached_eot() -> None:
    fake = _FakeVoxTurn([0.95, 0.2])
    det = VoxTurnDetector(fake, min_silence_ms=200, requery_ms=250)
    s1 = det.push_frame(_frame(0), is_speech=False, silence_ms=210)
    assert s1.end_of_turn == pytest.approx(0.95)
    assert len(fake.calls) == 1
    # 10 frames (300 ms) coalesced while silence_ms is still 210 proves intervening speech occurred.
    s2 = det.push_frame(_frame(0) * 10, is_speech=False, silence_ms=210)
    assert s2.end_of_turn == pytest.approx(0.2)
    assert len(fake.calls) == 2


def test_factory_shares_model_behind_lock_with_independent_buffers() -> None:
    fake = _FakeVoxTurn([0.4, 0.9], delay_s=0.02)
    factory = make_voxturn_factory(model=fake, requery_ms=0, min_silence_ms=0, window_samples=FRAME_SAMPLES)
    d1, d2 = factory(), factory()
    assert d1 is not d2

    errors: list[Exception] = []

    def _run(det: VoxTurnDetector, amp: int) -> None:
        try:
            det.push_frame(_frame(amp), is_speech=False, silence_ms=30)
        except Exception as exc:  # noqa: BLE001 - test captures worker failures
            errors.append(exc)

    t1 = threading.Thread(target=_run, args=(d1, 1000))
    t2 = threading.Thread(target=_run, args=(d2, 2000))
    t1.start()
    t2.start()
    t1.join(2)
    t2.join(2)
    assert errors == []
    assert len(fake.calls) == 2
    assert fake.max_in_flight == 1
    seen_means = sorted(float(np.mean(audio)) for audio, _sr, _qs in fake.calls)
    assert seen_means == pytest.approx([1000 / 32768.0, 2000 / 32768.0])


def test_package_layout_relative_imports_and_origin_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    monkeypatch.delitem(sys.modules, "huggingface_hub.constants", raising=False)
    monkeypatch.delitem(sys.modules, "transformers.utils.hub", raising=False)
    decoy = types.ModuleType("voxturn")
    decoy.TAG = "decoy"  # type: ignore[attr-defined]
    decoy_helper = types.ModuleType("voxturn.helper")
    decoy_helper.TAG = "decoy_helper"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "voxturn", decoy)
    monkeypatch.setitem(sys.modules, "voxturn.helper", decoy_helper)
    monkeypatch.delitem(sys.modules, "voxturn.lazy", raising=False)

    init_counts: dict[str, int] = {}
    helper_counts: dict[str, int] = {}

    def _write_pkg(base: Path, tag: str, *, abs_first: bool = False) -> None:
        pkg = base / "voxturn"
        pkg.mkdir(parents=True)
        (pkg / "helper.py").write_text(
            "import builtins\n"
            f"builtins._VT_HELPER_COUNT[{tag!r}] = builtins._VT_HELPER_COUNT.get({tag!r}, 0) + 1\n"
            f"TAG = {tag!r}\n"
            "class Marker:\n"
            "    pass\n",
            encoding="utf-8",
        )
        (pkg / "lazy.py").write_text(f"LAZY_TAG = {tag!r}\n", encoding="utf-8")
        imports = (
            "from voxturn.helper import Marker as AbsMarker\n"
            "from .helper import Marker as RelMarker\n"
            "from voxturn import helper as abs_helper\n"
            "from . import helper as rel_helper\n"
            if abs_first
            else "from .helper import Marker as RelMarker\n"
            "from voxturn.helper import Marker as AbsMarker\n"
            "from . import helper as rel_helper\n"
            "from voxturn import helper as abs_helper\n"
        )
        (pkg / "__init__.py").write_text(
            "import builtins\n"
            f"builtins._VT_INIT_COUNT[{tag!r}] = builtins._VT_INIT_COUNT.get({tag!r}, 0) + 1\n"
            + imports
            + "class _M:\n"
            "    def __init__(self, device):\n"
            "        from voxturn.lazy import LAZY_TAG\n"
            "        self.tag = (rel_helper.TAG, abs_helper.TAG, LAZY_TAG, device)\n"
            "        self.same_helper = (rel_helper is abs_helper) and (RelMarker is AbsMarker)\n"
            "    def predict(self, audio, sample_rate=16000, questions=None):\n"
            "        return {'eot': {'yes': 0.25, 'no': 0.75}}\n"
            "class VoxTurn:\n"
            "    @classmethod\n"
            "    def from_pretrained(cls, path, device=None):\n"
            "        return _M(device)\n",
            encoding="utf-8",
        )

    import builtins

    monkeypatch.setattr(builtins, "_VT_INIT_COUNT", init_counts, raising=False)
    monkeypatch.setattr(builtins, "_VT_HELPER_COUNT", helper_counts, raising=False)

    dir1 = tmp_path / "pkg1"
    dir2 = tmp_path / "pkg2"
    _write_pkg(dir1, "one", abs_first=False)
    _write_pkg(dir2, "two", abs_first=True)
    # A decoy torch.py in model_dir must not shadow installed dependencies or leak into sys.modules.
    (dir1 / "torch.py").write_text("raise AssertionError('model_dir torch.py shadowed site-packages')\n", encoding="utf-8")

    # Place a decoy directory earlier on sys.path while dir1 is already later on sys.path.
    decoy_dir = tmp_path / "decoy_dir"
    _write_pkg(decoy_dir, "decoy_dir")
    orig_path = [str(decoy_dir), *sys.path, str(dir1.resolve())]
    monkeypatch.setattr(sys, "path", list(orig_path))

    m1 = load_voxturn_model(dir1, device="cpu")
    assert m1.tag == ("one", "one", "one", "cpu")
    assert m1.same_helper is True
    assert init_counts["one"] == 1
    assert helper_counts["one"] == 1
    assert sys.path == orig_path
    assert sys.modules["voxturn"] is decoy
    assert sys.modules["voxturn.helper"] is decoy_helper
    assert "voxturn.lazy" not in sys.modules

    m2 = load_voxturn_model(dir2, device="mps")
    assert m2.tag == ("two", "two", "two", "mps")
    assert m2.same_helper is True
    assert init_counts["two"] == 1
    assert helper_counts["two"] == 1
    assert sys.modules["voxturn"] is decoy
    assert sys.modules["voxturn.helper"] is decoy_helper
    assert "voxturn.lazy" not in sys.modules

    # Failure during package warm-up restores sys.path, decoy modules, and drops mod_name AND relative submodules.
    boom_dir = tmp_path / "pkg_boom"
    boom_pkg = boom_dir / "voxturn"
    boom_pkg.mkdir(parents=True)
    (boom_pkg / "helper.py").write_text("TAG = 'boom_rel'\n", encoding="utf-8")
    (boom_pkg / "lazy.py").write_text("LAZY_TAG = 'boom'\n", encoding="utf-8")
    (boom_pkg / "__init__.py").write_text(
        "from . import helper\n"
        "class _Boom:\n"
        "    def __init__(self):\n"
        "        from voxturn.lazy import LAZY_TAG\n"
        "        self.tag = (helper.TAG, LAZY_TAG)\n"
        "    def predict(self, audio, sample_rate=16000, questions=None):\n"
        "        raise RuntimeError('pkg boom')\n"
        "class VoxTurn:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path, device=None):\n"
        "        return _Boom()\n",
        encoding="utf-8",
    )
    boom_mod_name = f"_onmysayso_voxturn_{abs(hash(str(boom_dir.resolve())))}"
    with pytest.raises(RuntimeError, match="pkg boom"):
        load_voxturn_model(boom_dir, device="cpu")
    assert sys.path == orig_path
    assert sys.modules["voxturn"] is decoy
    assert sys.modules["voxturn.helper"] is decoy_helper
    assert "voxturn.lazy" not in sys.modules
    assert not any(n == boom_mod_name or n.startswith(f"{boom_mod_name}.") for n in sys.modules)


@pytest.mark.parametrize("case", ["callable_only", "flag_only", "neither"])
def test_load_voxturn_model_rejects_already_imported_online_transformers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    fake_tf_hub = types.ModuleType("transformers.utils.hub")
    if case == "callable_only":
        fake_tf_hub.is_offline_mode = lambda: False  # type: ignore[attr-defined]
    elif case == "flag_only":
        fake_tf_hub._is_offline_mode = False  # type: ignore[attr-defined]
    monkeypatch.delitem(sys.modules, "huggingface_hub.constants", raising=False)
    monkeypatch.setitem(sys.modules, "transformers.utils.hub", fake_tf_hub)
    with pytest.raises(RuntimeError, match="transformers"):
        load_voxturn_model(tmp_path)


@pytest.mark.parametrize("case", ["callable_true", "flag_true"])
def test_load_voxturn_model_allows_already_imported_offline_hubs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    fake_hub = types.ModuleType("huggingface_hub.constants")
    fake_hub.HF_HUB_OFFLINE = True  # type: ignore[attr-defined]
    fake_tf_hub = types.ModuleType("transformers.utils.hub")
    if case == "callable_true":
        fake_tf_hub.is_offline_mode = lambda: True  # type: ignore[attr-defined]
    else:
        fake_tf_hub._is_offline_mode = True  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", fake_hub)
    monkeypatch.setitem(sys.modules, "transformers.utils.hub", fake_tf_hub)
    model_dir = tmp_path / "offline_ok"
    model_dir.mkdir()
    (model_dir / "voxturn.py").write_text(
        "class _M:\n"
        "    def predict(self, audio, sample_rate=16000, questions=None):\n"
        "        return {'eot': {'yes': 0.5, 'no': 0.5}}\n"
        "class VoxTurn:\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, path, device=None):\n"
        "        return _M()\n",
        encoding="utf-8",
    )
    assert load_voxturn_model(model_dir, device="cpu") is not None


def test_factory_lazy_loads_and_caches_model_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Path, str | None]] = []
    fake = _FakeVoxTurn([0.3])

    def _fake_load(path: str | Path, *, device: str | None = None):
        calls.append((Path(path), device))
        return fake

    monkeypatch.setattr(vt, "load_voxturn_model", _fake_load)
    factory = make_voxturn_factory(model_dir=tmp_path, device="cpu")
    assert calls == []
    d1, d2 = factory(), factory()
    assert d1 is not d2
    assert calls == [(tmp_path, "cpu")]


def test_segmenter_runs_voxturn_off_loop_and_ends_turn() -> None:
    fake = _FakeVoxTurn([0.95])
    factory = make_voxturn_factory(model=fake, requery_ms=0, min_silence_ms=0)
    flags = [True] * 5 + [False] * 4
    seg = Segmenter(_StubVad(flags), hang_ms=600, min_ms=90, lead_ms=0, turn_detector_factory=factory, eot_threshold=0.8)
    try:
        for _ in range(5):
            assert seg.push(_frame(5000)) == []
        assert seg.push(_frame(0)) == []
        assert _wait_until(lambda: len(fake.calls) >= 1)
        out: list[bytes] = []
        for _ in range(5):
            out.extend(seg.push(_frame(0)))
            if out:
                break
            time.sleep(0.01)
        assert len(out) == 1
        assert seg.end_silence_ms[0] < 600
    finally:
        seg.close()


def test_evaluate_detector_with_fake_voxturn() -> None:
    # Two synthetic clips: speech followed by trailing silence (positive) and speech with a short pause (negative).
    speech = (0.3,) * (SAMPLE_RATE * 300 // 1000)
    silence = (0.0,) * (SAMPLE_RATE * (FRAME_MS * 10) // 1000)
    examples = (
        TurnExample(id="pos", pcm=speech + silence, sample_rate_hz=SAMPLE_RATE, end_of_turn=True),
        TurnExample(id="neg", pcm=speech + silence + speech, sample_rate_hz=SAMPLE_RATE, end_of_turn=False),
    )
    fake = _FakeVoxTurn([0.9])
    report = evaluate_detector(
        make_voxturn_factory(model=fake, requery_ms=0),
        examples,
        eot_threshold=0.8,
    )
    assert report.detector == "voxturn"
    assert report.total == 2
    assert report.false_cutoff_rate == pytest.approx(1.0)


def test_no_opinion_before_the_first_query_does_not_stretch_the_silence_rule() -> None:
    from onmysayso_voice.transport import segment as seg_mod

    inner = VoxTurnDetector(_NeverAsked())
    seen: list[int] = []

    class _Spy:
        name = "voxturn"
        needs_utterance = False
        is_slow = True

        def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> Any:
            seen.append(silence_ms)
            return inner.push_frame(frame, is_speech=is_speech, silence_ms=silence_ms, utterance=utterance)

        def reset(self) -> None:
            inner.reset()

    worker = seg_mod._SlowDetectorWorker(
        _Spy(), name="voxturn", needs_utterance=False, queue_frames=64, call_timeout_s=5.0
    )
    try:
        assert worker.push(epoch=0, silence_id=1, frame=b"\x00\x00" * 480, is_speech=False, silence_ms=30, utterance=b"") is None
        assert _wait_until(lambda: worker._pending_count == 0 and worker._in_flight_since is None and len(seen) == 1)
        assert worker.poll(epoch=0, silence_id=1, eot_threshold=0.8) == (None, None)
    finally:
        worker.stop()


def test_sync_segmenter_and_evaluate_detector_honor_undecided_and_hold() -> None:
    # When min_silence_ms > hang_ms, VoxTurn returns undecided=True on every silence frame;
    # evaluate_detector (sync wrapper) must still end the turn at hang_ms instead of holding to max_s.
    speech = (0.3,) * (SAMPLE_RATE * 300 // 1000)
    silence = (0.0,) * (SAMPLE_RATE * 450 // 1000)
    examples = (TurnExample(id="pos", pcm=speech + silence, sample_rate_hz=SAMPLE_RATE, end_of_turn=True),)
    report = evaluate_detector(
        make_voxturn_factory(model=_NeverAsked(), requery_ms=0, min_silence_ms=700),
        examples,
        hang_ms=150,
        eot_threshold=0.8,
    )
    assert report.missed_eot_rate == pytest.approx(0.0)
    assert report.eot_accuracy == pytest.approx(1.0)

    # Once VoxTurn returns a decided low-EOT score (undecided=False), Segmenter must hold past hang_ms.
    fake_hold = _FakeVoxTurn([0.1, 0.1, 0.1, 0.1])
    flags = [True] * 5 + [False] * 12
    seg = Segmenter(
        _StubVad(flags),
        hang_ms=150,
        min_ms=90,
        lead_ms=0,
        turn_detector_factory=make_voxturn_factory(model=fake_hold, requery_ms=0, min_silence_ms=0),
        eot_threshold=0.8,
    )
    try:
        for _ in range(5):
            assert seg.push(_frame(5000)) == []
        # Trigger slow worker with first silence frame and wait for the low-EOT hold decision.
        assert seg.push(_frame(0)) == []
        assert _wait_until(lambda: len(fake_hold.calls) >= 1)
        time.sleep(0.02)
        # Feed frames past hang_ms (150ms = 5 frames); Segmenter must hold and not emit yet.
        emitted: list[bytes] = []
        for _ in range(7):
            emitted.extend(seg.push(_frame(0)))
        assert emitted == []
    finally:
        seg.close()


class _NeverAsked:
    def predict(self, audio: Any, sample_rate: int = 16000, questions: list[str] | None = None) -> dict[str, dict[str, float]]:
        raise AssertionError("asked before the minimum silence")


@pytest.mark.parametrize(("cuda", "mps", "expected"), [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")])
def test_device_is_picked_from_what_the_machine_has(
    monkeypatch: pytest.MonkeyPatch, cuda: bool, mps: bool, expected: str) -> None:
    from types import SimpleNamespace

    from onmysayso_voice import voxturn

    fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda),
                           backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)))
    monkeypatch.setitem(sys.modules, "torch", fake)
    assert voxturn._best_device() == expected
