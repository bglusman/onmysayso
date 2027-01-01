"""Adaptive symmetric score normalisation (AS-Norm) for speaker embeddings (pure numpy).

Given a cohort of unit embeddings C, an enrolled embedding e and a test embedding t:
    s   = e @ t
    z_e = (s - mean(top_k(C @ e))) / std(top_k(C @ e))
    z_t = (s - mean(top_k(C @ t))) / std(top_k(C @ t))
    score = 0.5 * (z_e + z_t)

Population standard deviation (ddof=0) is computed over the ``top`` highest cohort cosine scores on each side.
Cohort files store unit embeddings and the embedder model name only, and refuse to write inside a git checkout.
"""

from __future__ import annotations

import hashlib
import io
import math
import os
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

import numpy as np
from numpy.lib import format as npy_format

from onmysayso_voice.speakerid.policy import assert_outside_git

MIN_TOP = 2
MAX_COHORT_FILE_BYTES = 256 * 1024 * 1024
MAX_COHORT_ROWS = 100_000
MAX_COHORT_DIM = 16_384
MAX_COHORT_NBYTES = 512 * 1024 * 1024
_MAX_MODEL_FILE_BYTES = 4096
_MAX_NPY_HEADER_BYTES = 65_536
_MIN_STD = 1e-12
_COHORT_KEYS = frozenset({"embeddings", "model"})
_COHORT_MEMBERS = frozenset({"embeddings.npy", "model.npy"})


def _validate_model(model: str) -> str:
    if not isinstance(model, str) or not model or model != model.strip():
        raise ValueError(f"model must be a non-empty string without surrounding whitespace, got {model!r}")
    return model


def _validate_dim(dim: int) -> int:
    if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
        raise ValueError(f"dim must be a positive integer, got {dim!r}")
    return dim


def _unit_rows(cohort: np.ndarray, *, dim: int | None = None) -> np.ndarray:
    try:
        arr = np.asarray(cohort, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise ValueError("cohort must be a numeric 2D array") from e
    if arr.ndim != 2:
        raise ValueError(f"cohort must be a 2D array, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"cohort must not be empty, got shape {arr.shape}")
    if arr.shape[0] < MIN_TOP:
        raise ValueError(f"cohort too small: need at least {MIN_TOP} embeddings, got {arr.shape[0]}")
    if dim is not None:
        expected = _validate_dim(dim)
        if arr.shape[1] != expected:
            raise ValueError(f"cohort embedding size {arr.shape[1]} does not match expected {expected}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("cohort embeddings must be finite")
    scale = np.max(np.abs(arr), axis=1, keepdims=True)
    if np.any(scale == 0.0):
        raise ValueError("cohort contains a zero-norm embedding")
    scaled = arr / scale
    unit = np.ascontiguousarray(scaled / np.linalg.norm(scaled, axis=1, keepdims=True), dtype=np.float64)
    if not np.all(np.isfinite(unit)):
        raise ValueError("cohort embeddings failed unit normalisation")
    return unit


def _unit_vec(embedding: np.ndarray, dim: int) -> np.ndarray:
    try:
        arr = np.asarray(embedding, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise ValueError("embedding must be a numeric 1D array") from e
    if arr.ndim != 1:
        raise ValueError(f"embedding must be a 1D vector, got shape {arr.shape}")
    if arr.shape[0] != dim:
        raise ValueError(f"embedding size {arr.shape[0]} does not match cohort size {dim}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("embedding must be finite")
    scale = float(np.max(np.abs(arr)))
    if scale == 0.0:
        raise ValueError("embedding must have non-zero norm")
    scaled = arr / scale
    unit = np.ascontiguousarray(scaled / float(np.linalg.norm(scaled)), dtype=np.float64)
    if not np.all(np.isfinite(unit)):
        raise ValueError("embedding failed unit normalisation")
    return unit


@dataclass(frozen=True)
class CohortStats:
    """Unit embedding and its top-k cohort score mean and std, computed once and reused."""

    vector: np.ndarray
    mean: float
    std: float
    _cohort_digest: bytes = field(repr=False)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CohortStats):
            return NotImplemented
        return (
            self._cohort_digest == other._cohort_digest
            and self.mean == other.mean
            and self.std == other.std
            and np.array_equal(self.vector, other.vector)
        )


class AsNorm:
    """Adaptive symmetric score normalisation over the top ``top`` cohort similarities."""

    def __init__(self, cohort: np.ndarray, top: int, *, dim: int | None = None) -> None:
        if isinstance(top, bool) or not isinstance(top, int) or top < MIN_TOP:
            raise ValueError(f"top must be an integer >= {MIN_TOP}, got {top!r}")
        unit = _unit_rows(cohort, dim=dim)
        if unit.shape[0] < top:
            raise ValueError(f"cohort size {unit.shape[0]} is smaller than top={top}")
        unit.setflags(write=False)
        self._cohort = unit
        self._top = top
        h = hashlib.sha256()
        h.update(unit.shape[0].to_bytes(8, "little"))
        h.update(unit.shape[1].to_bytes(8, "little"))
        h.update(top.to_bytes(8, "little"))
        h.update(unit.tobytes())
        self._digest = h.digest()

    @property
    def cohort(self) -> np.ndarray:
        return self._cohort

    @property
    def top(self) -> int:
        return self._top

    @property
    def size(self) -> int:
        return int(self._cohort.shape[0])

    @property
    def dim(self) -> int:
        return int(self._cohort.shape[1])

    def prepare(self, embedding: np.ndarray) -> CohortStats:
        """Normalise ``embedding`` and compute its top-``top`` cohort mean and std once for reuse."""
        unit = _unit_vec(embedding, self.dim)
        unit.setflags(write=False)
        top_scores = np.sort(self._cohort @ unit)[-self._top:]
        mean = float(np.mean(top_scores))
        std = float(np.std(top_scores))
        if not np.isfinite(mean) or not np.isfinite(std) or std <= _MIN_STD:
            raise ValueError("top cohort scores have zero spread; cannot normalise")
        return CohortStats(unit, mean, std, self._digest)

    def _resolve(self, side: np.ndarray | CohortStats) -> CohortStats:
        if isinstance(side, CohortStats):
            if side._cohort_digest != self._digest:
                raise ValueError("precomputed cohort statistics belong to a different cohort or top")
            return side
        return self.prepare(side)

    def score(self, enrolled: np.ndarray | CohortStats, test: np.ndarray | CohortStats) -> float:
        """AS-Norm score ``0.5 * (z_e + z_t)`` between ``enrolled`` and ``test``."""
        e = self._resolve(enrolled)
        t = self._resolve(test)
        raw = float(e.vector @ t.vector)
        z_e = (raw - e.mean) / e.std
        z_t = (raw - t.mean) / t.std
        out = 0.5 * (z_e + z_t)
        if not np.isfinite(out):
            raise ValueError("non-finite AS-Norm score")
        return float(out)

    def save(self, path: Path, model: str) -> Path:
        """Save this cohort's unit embeddings and embedder model name to ``path``."""
        return save_cohort(path, self._cohort, model)

    @classmethod
    def from_file(cls, path: Path, top: int, model: str, *, dim: int | None = None) -> "AsNorm":
        """Load a cohort file for ``model`` and build an ``AsNorm`` scorer."""
        return cls(load_cohort(path, model, dim=dim), top, dim=dim)


def save_cohort(path: Path, cohort: np.ndarray, model: str) -> Path:
    """Atomically save unit cohort embeddings and embedder ``model`` name only.

    Refuses a path inside a git checkout (embeddings are voice-derived data). Mode 0600.
    """
    model_name = _validate_model(model)
    unit = _unit_rows(cohort)
    p = assert_outside_git(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=f".{p.stem}-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, embeddings=unit, model=np.array(model_name))
        os.replace(tmp, p)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return p


def _read_npy_header(stream: IO[bytes], label: str) -> tuple[tuple[int, ...], bool, np.dtype]:
    """Read and bound-check an .npy header without reading or allocating array data."""
    prefix = stream.read(8)
    if len(prefix) < 8 or prefix[:6] != npy_format.MAGIC_PREFIX:
        raise ValueError(f"cohort file has invalid {label} header")
    major, minor = prefix[6], prefix[7]
    if (major, minor) == (1, 0):
        len_bytes = stream.read(2)
        if len(len_bytes) != 2:
            raise ValueError(f"cohort file has truncated {label} header")
        header_len = int.from_bytes(len_bytes, "little")
        reader = npy_format.read_array_header_1_0
    elif major in (2, 3) and minor == 0:
        len_bytes = stream.read(4)
        if len(len_bytes) != 4:
            raise ValueError(f"cohort file has truncated {label} header")
        header_len = int.from_bytes(len_bytes, "little")
        reader = npy_format.read_array_header_2_0
    else:
        raise ValueError(f"cohort file has unsupported {label} format version {(major, minor)}")
    if header_len <= 0 or header_len > _MAX_NPY_HEADER_BYTES:
        raise ValueError(f"cohort file {label} header exceeds safe size limit")
    body = stream.read(header_len)
    if len(body) != header_len:
        raise ValueError(f"cohort file has truncated {label} header")
    try:
        shape, fortran_order, descr = reader(io.BytesIO(len_bytes + body))
        dtype = np.dtype(descr)
    except (ValueError, TypeError) as e:
        raise ValueError(f"cohort file has invalid {label} header") from e
    if not isinstance(shape, tuple) or not all(isinstance(s, int) and s >= 0 for s in shape):
        raise ValueError(f"cohort file has invalid {label} shape")
    return shape, bool(fortran_order), dtype


def _read_bounded_npy(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    expected_bytes: int,
    shape: tuple[int, ...],
    dtype: np.dtype,
    label: str,
    *,
    fortran_order: bool,
) -> np.ndarray:
    with zf.open(info, "r") as stream:
        _read_npy_header(stream, label)
        raw = stream.read(expected_bytes + 1)
    if len(raw) != expected_bytes:
        raise ValueError(f"cohort file {label} payload size mismatch")
    arr = np.frombuffer(raw, dtype=dtype).reshape(shape, order="F" if fortran_order else "C")
    return arr.copy()


def load_cohort(path: Path, model: str, *, dim: int | None = None) -> np.ndarray:
    """Load cohort unit embeddings from ``path``, refusing any other embedder ``model``, malformed or oversized file."""
    expected_model = _validate_model(model)
    expected_dim = _validate_dim(dim) if dim is not None else None
    p = Path(path).expanduser()
    try:
        file_size = p.stat().st_size
    except OSError as e:
        raise ValueError(f"damaged or unsupported cohort file: {p}") from e
    if file_size > MAX_COHORT_FILE_BYTES:
        raise ValueError(f"cohort file exceeds maximum size ({file_size} > {MAX_COHORT_FILE_BYTES} bytes): {p}")
    try:
        with p.open("rb") as fh:
            if fh.read(6) == npy_format.MAGIC_PREFIX:
                raise ValueError(f"cohort file must be an .npz archive: {p}")
    except OSError as e:
        raise ValueError(f"damaged or unsupported cohort file: {p}") from e
    try:
        with zipfile.ZipFile(p, "r") as zf:
            infos = zf.infolist()
            names = [info.filename for info in infos]
            if len(names) != len(set(names)) or set(names) != _COHORT_MEMBERS:
                keys = [n[:-4] if n.endswith(".npy") else n for n in names]
                raise ValueError(f"cohort file must contain only embeddings and model, got {sorted(keys)}")
            by_name = {info.filename: info for info in infos}
            model_info = by_name["model.npy"]
            if model_info.file_size > _MAX_MODEL_FILE_BYTES:
                raise ValueError("cohort file has invalid model metadata")
            with zf.open(model_info, "r") as ms:
                m_shape, m_fortran, m_dtype = _read_npy_header(ms, "model")
            if m_shape != () or m_dtype.kind != "U":
                raise ValueError("cohort file has invalid model metadata")
            m_bytes = m_dtype.itemsize
            if m_bytes > _MAX_MODEL_FILE_BYTES:
                raise ValueError("cohort file has invalid model metadata")
            model_arr = _read_bounded_npy(zf, model_info, m_bytes, m_shape, m_dtype, "model", fortran_order=m_fortran)
            stored_model = _validate_model(str(model_arr.item()))
            if stored_model != expected_model:
                raise ValueError(f"cohort model {stored_model!r} does not match expected model {expected_model!r}")

            emb_info = by_name["embeddings.npy"]
            with zf.open(emb_info, "r") as es:
                e_shape, e_fortran, e_dtype = _read_npy_header(es, "embeddings")
            if e_dtype.kind not in ("f", "i", "u"):
                raise ValueError("cohort must be a numeric 2D array")
            if len(e_shape) != 2:
                raise ValueError(f"cohort must be a 2D array, got shape {e_shape}")
            rows, cols = e_shape
            if rows == 0 or cols == 0:
                raise ValueError(f"cohort must not be empty, got shape {e_shape}")
            if rows < MIN_TOP:
                raise ValueError(f"cohort too small: need at least {MIN_TOP} embeddings, got {rows}")
            if rows > MAX_COHORT_ROWS or cols > MAX_COHORT_DIM:
                raise ValueError(f"cohort dimensions exceed limit: shape {e_shape}")
            if expected_dim is not None and cols != expected_dim:
                raise ValueError(f"cohort embedding size {cols} does not match expected {expected_dim}")
            raw_bytes = math.prod(e_shape) * e_dtype.itemsize
            work_bytes = math.prod(e_shape) * max(e_dtype.itemsize, 8)
            if work_bytes > MAX_COHORT_NBYTES:
                raise ValueError(f"cohort array exceeds maximum size ({work_bytes} > {MAX_COHORT_NBYTES} bytes)")
            if emb_info.file_size > _MAX_NPY_HEADER_BYTES + raw_bytes + 16:
                raise ValueError(f"cohort file embeddings entry exceeds declared array size: {p}")
            emb = _read_bounded_npy(zf, emb_info, raw_bytes, e_shape, e_dtype, "embeddings", fortran_order=e_fortran)
            return _unit_rows(emb, dim=expected_dim)
    except (zipfile.BadZipFile, EOFError, OSError, KeyError) as e:
        raise ValueError(f"damaged or unsupported cohort file: {p}") from e
