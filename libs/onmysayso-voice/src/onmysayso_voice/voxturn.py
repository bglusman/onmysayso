"""Opt-in VoxTurn adapter for the ``StreamingTurnDetector`` seam.

Licence notice: the VoxTurn model weights and third-party inference package (``AustinXiao/voxturn``)
are distributed under **CC BY-NC 4.0 (non-commercial use only)**. This adapter module contains only
our own Apache-2.0 wrapper code and never downloads weights or installs third-party code.

Heavy runtime dependencies (``torch``, ``transformers>=5.19``, ``peft``, ``safetensors``, ``scipy``)
and the user-supplied ``voxturn`` package inside ``model_dir`` are imported lazily only when
``load_voxturn_model`` is called. ``VoxTurnDetector`` sets ``is_slow = True`` so ``Segmenter`` runs
inference on its per-speaker worker thread off the audio loop.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from onmysayso_voice.transport.types import SAMPLE_RATE
from onmysayso_voice.turn_detector import TurnSignal

log = logging.getLogger(__name__)

VOXTURN_LICENSE = "CC BY-NC 4.0 (non-commercial use only)"
VOXTURN_WINDOW_S = 8.0
VOXTURN_WINDOW_SAMPLES = int(VOXTURN_WINDOW_S * SAMPLE_RATE)
VOXTURN_DEFAULT_REQUERY_MS = 250
VOXTURN_DEFAULT_MIN_SILENCE_MS = 200
VOXTURN_DEFAULT_EOT_THRESHOLD = 0.8
VOXTURN_REQUIRED_PACKAGES = ("transformers>=5.19", "peft", "safetensors", "scipy", "torch")

_SYS_PATH_LOCK = threading.Lock()


class VoxTurnModel(Protocol):
    """Minimal subset of the VoxTurn model interface used by ``VoxTurnDetector``."""

    def predict(
        self,
        audio: Any,
        sample_rate: int = SAMPLE_RATE,
        questions: list[str] | None = None,
    ) -> Mapping[str, Mapping[str, float]]: ...


def _validate_options(
    *,
    requery_ms: int,
    min_silence_ms: int,
    window_samples: int,
    questions: Sequence[str],
) -> tuple[str, ...]:
    if isinstance(requery_ms, bool) or requery_ms < 0:
        raise ValueError(f"requery_ms must be a non-negative int, got {requery_ms!r}")
    if isinstance(min_silence_ms, bool) or min_silence_ms < 0:
        raise ValueError(f"min_silence_ms must be a non-negative int, got {min_silence_ms!r}")
    if isinstance(window_samples, bool) or window_samples <= 0:
        raise ValueError(f"window_samples must be a positive int, got {window_samples!r}")
    q_tuple = tuple(q.strip() for q in questions if isinstance(q, str) and q.strip())
    if len(q_tuple) != len(questions) or "eot" not in q_tuple:
        raise ValueError(f"questions must be non-empty strings including 'eot', got {questions!r}")
    return q_tuple


def _parse_eot_signal(raw: Any, elapsed_ms: float) -> TurnSignal:
    """Validate and convert a VoxTurn ``predict()`` payload into a ``TurnSignal``."""
    if not isinstance(raw, Mapping) or "eot" not in raw:
        raise ValueError("VoxTurn output must be a mapping containing 'eot'")
    eot = raw["eot"]
    if not isinstance(eot, Mapping) or eot.get("yes") is None:
        raise ValueError("VoxTurn 'eot' output must be a mapping containing non-null 'yes'")
    return TurnSignal(
        end_of_turn=eot["yes"],
        will_continue=eot.get("no"),
        elapsed_ms=elapsed_ms,
    )


def _is_under_dir(file_path: object, root: Path) -> bool:
    if not isinstance(file_path, str) or not file_path:
        return False
    try:
        return Path(file_path).resolve().is_relative_to(root)
    except OSError:
        return False


def _load_and_init_voxturn(path: Path, *, device: str | None = None) -> VoxTurnModel:
    """Import ``VoxTurn`` strictly from ``path``, instantiate, and warm up under isolated ``sys.path``/``sys.modules``."""
    import importlib
    import importlib.abc
    import importlib.machinery
    import importlib.util
    import types

    class _AliasLoader(importlib.abc.Loader):
        def __init__(self, target_name: str) -> None:
            self._target_name = target_name

        def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
            return importlib.import_module(self._target_name)

        def exec_module(self, module: types.ModuleType) -> None:
            return None

    class _AliasFinder(importlib.abc.MetaPathFinder):
        def __init__(self, target_pkg: str) -> None:
            self._target_pkg = target_pkg

        def find_spec(
            self,
            fullname: str,
            path: Sequence[str] | None,
            target: types.ModuleType | None = None,
        ) -> importlib.machinery.ModuleSpec | None:
            if not fullname.startswith("voxturn."):
                return None
            target_name = f"{self._target_pkg}.{fullname[len('voxturn.'):]}"
            target_spec = importlib.util.find_spec(target_name)
            if target_spec is None:
                return None
            is_pkg = target_spec.submodule_search_locations is not None
            spec_out = importlib.machinery.ModuleSpec(fullname, _AliasLoader(target_name), is_package=is_pkg)
            if is_pkg and target_spec.submodule_search_locations is not None:
                spec_out.submodule_search_locations = list(target_spec.submodule_search_locations)
            return spec_out

    resolved = path.resolve()
    pkg_init = resolved / "voxturn" / "__init__.py"
    single_mod = resolved / "voxturn.py"
    if pkg_init.is_file():
        module_file = pkg_init
        submodule_locations: list[str] | None = [str(pkg_init.parent)]
        is_package = True
    elif single_mod.is_file():
        module_file = single_mod
        submodule_locations = None
        is_package = False
    else:
        pkgs = ", ".join(VOXTURN_REQUIRED_PACKAGES)
        raise ImportError(
            f"Could not import VoxTurn from {resolved}: no voxturn package or voxturn.py found. "
            f"Ensure {resolved} holds the local voxturn package and weights ({VOXTURN_LICENSE}), "
            f"and install optional runtime packages: {pkgs}."
        )
    # Pick device before touching sys.path so a file in model_dir cannot shadow torch.
    picked_device = device or _best_device()
    mod_name = f"_onmysayso_voxturn_{abs(hash(str(resolved)))}"
    spec = importlib.util.spec_from_file_location(
        mod_name,
        str(module_file),
        submodule_search_locations=submodule_locations,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not build import spec for VoxTurn at {module_file}.")
    module = importlib.util.module_from_spec(spec)
    path_str = str(resolved)
    with _SYS_PATH_LOCK:
        orig_sys_path = list(sys.path)
        pre_modules = set(sys.modules)
        # Append model_dir after stdlib/site-packages so local files cannot shadow installed dependencies.
        sys.path[:] = [*(p for p in orig_sys_path if p != path_str), path_str]
        saved_voxturn = {
            name: sys.modules.pop(name)
            for name in list(sys.modules)
            if name == "voxturn" or name.startswith("voxturn.")
        }
        # Drop any stale submodules from a previous load of this directory before re-executing.
        for name in list(sys.modules):
            if name == mod_name or name.startswith(f"{mod_name}."):
                sys.modules.pop(name, None)
        sys.modules[mod_name] = module
        alias_finder: _AliasFinder | None = None
        if is_package:
            sys.modules["voxturn"] = module
            alias_finder = _AliasFinder(mod_name)
            sys.meta_path.insert(0, alias_finder)
        loaded_ok = False
        try:
            try:
                spec.loader.exec_module(module)
            except ImportError as exc:
                pkgs = ", ".join(VOXTURN_REQUIRED_PACKAGES)
                raise ImportError(
                    f"Could not import VoxTurn from {resolved}: {exc}. "
                    f"Ensure {resolved} holds the local voxturn package and weights ({VOXTURN_LICENSE}), "
                    f"and install optional runtime packages: {pkgs}."
                ) from exc
            cls = getattr(module, "VoxTurn", None)
            if cls is None:
                raise ImportError(f"VoxTurn module at {module_file} does not define 'VoxTurn'.")
            model = (
                cls.from_pretrained(path_str, device=picked_device)
                if picked_device is not None
                else cls.from_pretrained(path_str)
            )
            _warm_up(model)
            loaded_ok = True
            return model
        finally:
            if alias_finder is not None and alias_finder in sys.meta_path:
                sys.meta_path.remove(alias_finder)
            for name in list(sys.modules):
                if name == "voxturn" or name.startswith("voxturn."):
                    sys.modules.pop(name, None)
                elif not loaded_ok and (name == mod_name or name.startswith(f"{mod_name}.")):
                    sys.modules.pop(name, None)
                elif name not in pre_modules and not (name == mod_name or name.startswith(f"{mod_name}.")):
                    if _is_under_dir(getattr(sys.modules.get(name), "__file__", None), resolved):
                        sys.modules.pop(name, None)
            sys.modules.update(saved_voxturn)
            sys.path[:] = orig_sys_path



def _best_device() -> str | None:
    """VoxTurn itself assumes ``cuda``, which stops it loading on a Mac or a machine without a GPU."""
    try:
        import torch  # pyright: ignore[reportMissingImports] - optional runtime package
    except ImportError:
        return None
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_voxturn_model(model_dir: str | Path, *, device: str | None = None) -> VoxTurnModel:
    """Load VoxTurn from a user-supplied local directory, with model hub downloads turned off.

    VoxTurn also loads a base speech model by name. It must already be in the hub cache.

    ``model_dir`` must already contain the local ``voxturn`` inference code and model weights
    (licensed under CC BY-NC 4.0, non-commercial use only).
    """
    path = Path(model_dir).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(
            f"VoxTurn model_dir {path} does not exist or is not a directory. "
            f"Weights are never downloaded automatically; obtain them out-of-band ({VOXTURN_LICENSE})."
        )
    # Force offline mode before first import of hub libraries, which read it once at import time.
    hub_constants = sys.modules.get("huggingface_hub.constants")
    if hub_constants is not None and not getattr(hub_constants, "HF_HUB_OFFLINE", False):
        raise RuntimeError(
            "huggingface_hub.constants was already imported with HF_HUB_OFFLINE disabled; "
            "set HF_HUB_OFFLINE=1 before importing huggingface_hub so VoxTurn never hits the hub."
        )
    transformers_hub = sys.modules.get("transformers.utils.hub")
    if transformers_hub is not None:
        is_offline_fn = getattr(transformers_hub, "is_offline_mode", None)
        offline_flag = is_offline_fn() if callable(is_offline_fn) else getattr(transformers_hub, "_is_offline_mode", False)
        if not offline_flag:
            raise RuntimeError(
                "transformers.utils.hub was already imported with offline mode disabled; "
                "set TRANSFORMERS_OFFLINE=1 before importing transformers so VoxTurn never hits the hub."
            )
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    return _load_and_init_voxturn(path, device=device)


def _warm_up(model: VoxTurnModel) -> None:
    """Run the model once on silence and validate its output so broken setups fail fast at startup."""
    started = time.perf_counter()
    raw = model.predict(np.zeros(VOXTURN_WINDOW_SAMPLES, dtype=np.float32), sample_rate=SAMPLE_RATE, questions=["eot"])
    _parse_eot_signal(raw, (time.perf_counter() - started) * 1000.0)


class VoxTurnDetector:
    """Per-session streaming adapter around a loaded ``VoxTurnModel``.

    Marked ``is_slow = True`` so ``Segmenter`` scores calls on a background worker thread.
    Audio frames (16 kHz mono signed 16-bit LE PCM) are appended into a rolling 8-second window.
    The model is queried only during trailing-silence pauses inside an utterance, once
    ``silence_ms`` reaches ``min_silence_ms`` (default 200 ms) and then again whenever
    ``silence_ms`` advances by at least ``requery_ms``.
    """

    name = "voxturn"
    capabilities = frozenset({"end_of_turn", "will_continue"})
    needs_utterance = False
    is_slow = True

    def __init__(
        self,
        model: VoxTurnModel,
        *,
        model_lock: threading.Lock | None = None,
        requery_ms: int = VOXTURN_DEFAULT_REQUERY_MS,
        min_silence_ms: int = VOXTURN_DEFAULT_MIN_SILENCE_MS,
        window_samples: int = VOXTURN_WINDOW_SAMPLES,
        questions: Sequence[str] = ("eot",),
    ) -> None:
        self._questions = _validate_options(
            requery_ms=requery_ms,
            min_silence_ms=min_silence_ms,
            window_samples=window_samples,
            questions=questions,
        )
        self._model = model
        self._model_lock = model_lock
        self.requery_ms = requery_ms
        self.min_silence_ms = min_silence_ms
        self.window_samples = window_samples
        self._max_bytes = window_samples * 2
        self._pcm = bytearray()
        self._last_query_silence_ms: int | None = None
        self._bytes_since_query = 0
        self._cached = TurnSignal(end_of_turn=0.0)

    def reset(self) -> None:
        self._pcm.clear()
        self._last_query_silence_ms = None
        self._bytes_since_query = 0
        self._cached = TurnSignal(end_of_turn=0.0)

    def _append_audio(self, frame: bytes) -> int:
        usable = len(frame) // 2 * 2
        if usable <= 0:
            return 0
        self._pcm.extend(frame[:usable])
        if len(self._pcm) > self._max_bytes:
            del self._pcm[: len(self._pcm) - self._max_bytes]
        return usable

    def _window_float32(self) -> np.ndarray:
        audio = np.frombuffer(self._pcm, dtype="<i2").astype(np.float32) / 32768.0
        if audio.size >= self.window_samples:
            return audio[-self.window_samples :]
        padded = np.zeros(self.window_samples, dtype=np.float32)
        if audio.size > 0:
            padded[self.window_samples - audio.size :] = audio
        return padded

    def _should_query(self, silence_ms: int) -> bool:
        if self._last_query_silence_ms is None:
            return True
        if silence_ms < self._last_query_silence_ms:
            return True
        # If more PCM arrived than silence advanced, Segmenter coalesced speech + a new pause.
        elapsed_audio_ms = (self._bytes_since_query / 2.0) * 1000.0 / SAMPLE_RATE
        if elapsed_audio_ms > (silence_ms - self._last_query_silence_ms) + 1.0:
            return True
        if self.requery_ms == 0:
            return True
        return (silence_ms - self._last_query_silence_ms) >= self.requery_ms

    def _query(self) -> TurnSignal:
        window = self._window_float32()
        q_list = list(self._questions)
        started = time.perf_counter()
        if self._model_lock is not None:
            with self._model_lock:
                raw = self._model.predict(window, sample_rate=SAMPLE_RATE, questions=q_list)
        else:
            raw = self._model.predict(window, sample_rate=SAMPLE_RATE, questions=q_list)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return _parse_eot_signal(raw, elapsed_ms)

    def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal:
        del utterance
        if isinstance(silence_ms, bool) or silence_ms < 0:
            raise ValueError(f"silence_ms must be a non-negative int, got {silence_ms!r}")
        usable = self._append_audio(frame)
        self._bytes_since_query += usable
        if is_speech or silence_ms == 0:
            self._last_query_silence_ms = None
            self._bytes_since_query = 0
            self._cached = TurnSignal(end_of_turn=0.0)
            return self._cached
        if silence_ms < self.min_silence_ms:
            self._last_query_silence_ms = None
            self._bytes_since_query = 0
            self._cached = TurnSignal(end_of_turn=0.0)
            return TurnSignal(end_of_turn=0.0, undecided=True)
        if self._should_query(silence_ms):
            sig = self._query()
            self._last_query_silence_ms = silence_ms
            self._bytes_since_query = 0
            self._cached = sig
            return sig
        return TurnSignal(
            end_of_turn=self._cached.end_of_turn,
            will_continue=self._cached.will_continue,
            elapsed_ms=0.0,
        )


def make_voxturn_factory(
    model_dir: str | Path | None = None,
    *,
    device: str | None = None,
    model: VoxTurnModel | None = None,
    requery_ms: int = VOXTURN_DEFAULT_REQUERY_MS,
    min_silence_ms: int = VOXTURN_DEFAULT_MIN_SILENCE_MS,
    window_samples: int = VOXTURN_WINDOW_SAMPLES,
    questions: Sequence[str] = ("eot",),
) -> Callable[[], VoxTurnDetector]:
    """Return a per-speaker factory that shares one lazily loaded model behind a lock."""
    q_tuple = _validate_options(
        requery_ms=requery_ms,
        min_silence_ms=min_silence_ms,
        window_samples=window_samples,
        questions=questions,
    )
    if model is None and model_dir is None:
        raise ValueError("provide either model_dir (local directory) or a preloaded model")
    resolved_dir = Path(model_dir).expanduser() if model_dir is not None else None
    lock = threading.Lock()
    state: list[VoxTurnModel] = [model] if model is not None else []

    def _get_model() -> VoxTurnModel:
        if state:
            return state[0]
        with lock:
            if not state:
                assert resolved_dir is not None
                state.append(load_voxturn_model(resolved_dir, device=device))
            return state[0]

    def _factory() -> VoxTurnDetector:
        return VoxTurnDetector(
            _get_model(),
            model_lock=lock,
            requery_ms=requery_ms,
            min_silence_ms=min_silence_ms,
            window_samples=window_samples,
            questions=q_tuple,
        )

    _factory.__name__ = "voxturn"
    return _factory
