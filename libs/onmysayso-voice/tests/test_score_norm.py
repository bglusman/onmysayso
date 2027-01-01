"""Tests for AS-Norm speaker score calibration and cohort persistence."""

from __future__ import annotations

import math
import stat
from pathlib import Path

import numpy as np
import pytest

from onmysayso_voice.speakerid.policy import ProfileStore, Role
from onmysayso_voice.speakerid.score_norm import AsNorm, CohortStats, MIN_TOP, load_cohort, save_cohort

# 4 unit cohort vectors in R^3 used for exact hand-computed tests.
COHORT_4 = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.6, 0.8, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def test_hand_computed_asnorm_top2_of_4():
    """Exact hand-computed AS-Norm over top-2 of 4 unit cohort vectors:
    e = (0.8, 0.6, 0), t = (0, 0.6, 0.8) => raw s = 0.36.
    C @ e = [0.8, 0.96, 0.6, 0.0] => top-2 = [0.8, 0.96], mu_e = 0.88, std_e = 0.08, z_e = -6.5.
    C @ t = [0.0, 0.48, 0.6, 0.8] => top-2 = [0.6, 0.8], mu_t = 0.70, std_t = 0.10, z_t = -3.4.
    AS-Norm = 0.5 * (-6.5 + -3.4) = -4.95.
    """
    norm = AsNorm(COHORT_4, top=2)
    enrolled = np.array([0.8, 0.6, 0.0])
    test = np.array([0.0, 0.6, 0.8])

    e_stats = norm.prepare(enrolled)
    t_stats = norm.prepare(test)
    assert e_stats.mean == pytest.approx(0.88, abs=1e-12)
    assert e_stats.std == pytest.approx(0.08, abs=1e-12)
    assert t_stats.mean == pytest.approx(0.70, abs=1e-12)
    assert t_stats.std == pytest.approx(0.10, abs=1e-12)

    score = norm.score(enrolled, test)
    assert score == pytest.approx(-4.95, abs=1e-12)
    assert norm.score(test, enrolled) == pytest.approx(score, abs=1e-12)


def test_hand_computed_unnormalized_vectors_and_top3_of_5():
    """Non-unit cohort rows, non-unit enrolled/test vectors, top-3 of 5, positive genuine match."""
    raw_cohort = np.array(
        [
            [4.0, 3.0, 0.0],       # unit (0.8, 0.6, 0)
            [1.2, 1.6, 0.0],       # unit (0.6, 0.8, 0)
            [0.0, 6.0, 8.0],       # unit (0, 0.6, 0.8)
            [-3.0, 0.0, 0.0],      # unit (-1, 0, 0)
            [-3.0, -4.0, 0.0],     # unit (-0.6, -0.8, 0)
        ],
        dtype=np.float64,
    )
    caller_copy = raw_cohort.copy()
    norm = AsNorm(caller_copy, top=3)
    # Mutating caller's array must not affect AsNorm.
    caller_copy[:] = -999.0
    assert np.allclose(np.linalg.norm(norm.cohort, axis=1), 1.0, atol=1e-12)
    with pytest.raises(ValueError):
        norm.cohort[0, 0] = 0.0

    # e_unit = (0, 0, 1), t_unit = (0, 0.28, 0.96) => raw s = 0.96.
    # C @ e_unit = [0, 0, 0.8, 0, 0] => top-3 = [0, 0, 0.8], mu_e = 0.8/3, std_e = 0.8*sqrt(2)/3, z_e = 1.3*sqrt(2).
    # C @ t_unit = [0.168, 0.224, 0.936, 0, -0.224] => top-3 = [0.168, 0.224, 0.936].
    enrolled = np.array([0.0, 0.0, 7.0])
    test = np.array([0.0, 0.07, 0.24])  # 0.25 * (0, 0.28, 0.96)

    mu_e = 0.8 / 3.0
    std_e = 0.8 * math.sqrt(2.0) / 3.0
    z_e = (0.96 - mu_e) / std_e

    top_t = (0.168, 0.224, 0.936)
    mu_t = sum(top_t) / 3.0
    std_t = math.sqrt(sum((x - mu_t) ** 2 for x in top_t) / 3.0)
    z_t = (0.96 - mu_t) / std_t
    expected = 0.5 * (z_e + z_t)

    assert expected > 1.5
    assert norm.score(enrolled, test) == pytest.approx(expected, abs=1e-12)
    assert norm.score(np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.28, 0.96])) == pytest.approx(expected, abs=1e-12)


def test_cohort_row_permutation_invariance():
    norm_a = AsNorm(COHORT_4, top=2)
    norm_b = AsNorm(COHORT_4[[3, 1, 0, 2]], top=2)
    e = np.array([0.8, 0.6, 0.0])
    t = np.array([0.0, 0.6, 0.8])
    assert norm_a.score(e, t) == norm_b.score(e, t)


def test_extreme_magnitude_vectors_normalise_without_overflow_or_underflow():
    norm = AsNorm(COHORT_4 * 1e200, top=2)
    e = np.array([0.8, 0.6, 0.0]) * 1e-200
    t = np.array([0.0, 0.6, 0.8]) * 1e200
    assert norm.score(e, t) == pytest.approx(-4.95, abs=1e-12)


def test_precomputed_enrolled_stats_reuse_and_mismatch_refusal():
    class CountingAsNorm(AsNorm):
        def __init__(self, cohort: np.ndarray, top: int) -> None:
            super().__init__(cohort, top)
            self.prepare_calls = 0

        def prepare(self, embedding: np.ndarray) -> CohortStats:
            self.prepare_calls += 1
            return super().prepare(embedding)

    norm = CountingAsNorm(COHORT_4, top=2)
    e = np.array([0.8, 0.6, 0.0])
    t1 = np.array([0.0, 0.6, 0.8])
    t2 = np.array([0.6, 0.8, 0.0])

    e_stats = norm.prepare(e)
    assert norm.prepare_calls == 1
    assert e_stats == norm.prepare(e)
    norm.prepare_calls = 0

    # Reusing e_stats computes only the test side once per test vector.
    assert norm.score(e_stats, t1) == pytest.approx(-4.95, abs=1e-12)
    assert norm.prepare_calls == 1
    assert norm.score(e_stats, t2) == pytest.approx(norm.score(e, t2), abs=1e-12)
    assert norm.prepare_calls == 4  # +1 for (e_stats, t2), +2 for raw (e, t2)

    # Passing precomputed stats for both sides runs zero cohort multiplications.
    t1_stats = norm.prepare(t1)
    norm.prepare_calls = 0
    assert norm.score(e_stats, t1_stats) == pytest.approx(-4.95, abs=1e-12)
    assert norm.prepare_calls == 0

    # Stats computed against another cohort or another top value are refused.
    other_top = AsNorm(COHORT_4, top=3)
    other_cohort = AsNorm(COHORT_4 * np.array([[1.0], [1.0], [1.0], [-1.0]]), top=2)
    with pytest.raises(ValueError, match="different cohort or top"):
        other_top.score(e_stats, t1)
    with pytest.raises(ValueError, match="different cohort or top"):
        other_cohort.score(e_stats, t1)
    with pytest.raises(ValueError, match="different cohort or top"):
        other_top.score(e, t1_stats)


def test_asnorm_penalises_hub_speaker_compared_to_clear_speaker():
    """With the same raw cosine (0.8), a voice sitting inside a dense cohort cluster scores lower than an isolated voice."""
    cohort = np.array(
        [
            [0.98, 0.199, 0.0, 0.0],
            [0.95, 0.312, 0.0, 0.0],
            [0.90, 0.436, 0.0, 0.0],
            [0.0, 0.0, 0.3, 0.954],
        ],
        dtype=np.float64,
    )
    norm = AsNorm(cohort, top=3)
    # Hub pair along axes 0-1 (near the 3 clustered cohort vectors), raw cosine = 0.8.
    hub_e = np.array([1.0, 0.0, 0.0, 0.0])
    hub_t = np.array([0.8, 0.6, 0.0, 0.0])
    # Isolated pair along axes 2-3 (far from cohort), same raw cosine = 0.8.
    iso_e = np.array([0.0, 0.0, 1.0, 0.0])
    iso_t = np.array([0.0, 0.0, 0.8, 0.6])
    assert float(hub_e @ hub_t) == pytest.approx(0.8)
    assert float(iso_e @ iso_t) == pytest.approx(0.8)
    assert norm.score(iso_e, iso_t) > norm.score(hub_e, hub_t)


def test_limits_just_under_at_and_above_boundaries():
    """Limit checks for top >= MIN_TOP (2) and cohort size >= top."""
    assert MIN_TOP == 2
    # Just under MIN_TOP (1), zero, negative, and bool are refused.
    for bad_top in (MIN_TOP - 1, 0, -2, True, False):
        with pytest.raises(ValueError):
            AsNorm(COHORT_4, top=bad_top)  # type: ignore[arg-type]

    # At MIN_TOP with exact cohort size == top succeeds.
    norm_exact_min = AsNorm(COHORT_4[:2], top=MIN_TOP)
    assert norm_exact_min.size == 2 and norm_exact_min.top == 2 and norm_exact_min.dim == 3

    # Just under top (size = top - 1) is refused; at top (size = top) and above (size = top + 1) succeed.
    with pytest.raises(ValueError, match="smaller than top"):
        AsNorm(COHORT_4[:2], top=3)
    norm_at = AsNorm(COHORT_4[:3], top=3)
    norm_above = AsNorm(COHORT_4, top=3)
    e = np.array([0.8, 0.6, 0.0])
    t = np.array([0.0, 0.6, 0.8])
    # Adding c_3 = (0, 0, 1) changes t's top-3 (includes 0.8) while e's top-3 ignores 0.0.
    assert norm_above.prepare(e).mean == pytest.approx(norm_at.prepare(e).mean, abs=1e-12)
    assert norm_above.prepare(t).mean > norm_at.prepare(t).mean


@pytest.mark.parametrize(
    "bad_cohort",
    [
        np.zeros((0, 3)),               # empty rows
        np.zeros((3, 0)),               # empty dim
        np.array([1.0, 0.0, 0.0]),      # 1D
        np.ones((2, 2, 3)),             # 3D
        np.array([[1.0, 0.0, 0.0]]),    # too small (1 row)
        np.array([[1.0, np.nan, 0.0], [0.0, 1.0, 0.0]]),
        np.array([[1.0, np.inf, 0.0], [0.0, 1.0, 0.0]]),
        np.array([[1.0, -np.inf, 0.0], [0.0, 1.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),  # zero-norm row
        np.array([["a", "b"], ["c", "d"]]),             # non-numeric
    ],
)
def test_refuses_invalid_cohort(bad_cohort):
    with pytest.raises(ValueError):
        AsNorm(bad_cohort, top=2)


def test_refuses_wrong_dim_on_construction_and_scoring():
    with pytest.raises(ValueError, match="does not match expected"):
        AsNorm(COHORT_4, top=2, dim=4)
    for bad_dim in (0, -1, True):
        with pytest.raises(ValueError):
            AsNorm(COHORT_4, top=2, dim=bad_dim)  # type: ignore[arg-type]

    norm = AsNorm(COHORT_4, top=2, dim=3)
    good = np.array([0.8, 0.6, 0.0])
    for bad in (
        np.array([1.0, 0.0]),                  # too short (dim - 1)
        np.array([1.0, 0.0, 0.0, 0.0]),        # too long (dim + 1)
        np.array([[0.8, 0.6, 0.0]]),           # 2D
        np.array([0.8, np.nan, 0.0]),          # NaN
        np.array([0.8, np.inf, 0.0]),          # inf
        np.array([0.0, 0.0, 0.0]),             # zero norm
    ):
        with pytest.raises(ValueError):
            norm.score(bad, good)
        with pytest.raises(ValueError):
            norm.score(good, bad)


def test_refuses_zero_spread_cohort_scores():
    """Equal top-k cohort scores have std=0 and must raise rather than divide by zero or explode."""
    dup_cohort = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    norm = AsNorm(dup_cohort, top=2)
    with pytest.raises(ValueError, match="zero spread"):
        norm.prepare(np.array([1.0, 0.0, 0.0]))

    # Distinct orthogonal cohort vectors, but query is equidistant to all of them.
    ortho = AsNorm(np.eye(3), top=2)
    with pytest.raises(ValueError, match="zero spread"):
        ortho.score(np.array([1.0, 1.0, 1.0]), np.array([1.0, 0.0, 0.0]))


def test_cohort_save_and_load_roundtrip_permissions_and_overwrite(tmp_path: Path):
    path = tmp_path / "cohort.npz"
    unscaled = COHORT_4 * np.array([[2.0], [3.0], [4.0], [5.0]])
    saved_path = save_cohort(path, unscaled, "campplus")
    assert saved_path == path.resolve()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600

    # File holds embeddings and model name ONLY.
    with np.load(path, allow_pickle=False) as raw:
        assert set(raw.files) == {"embeddings", "model"}
        assert str(raw["model"].item()) == "campplus"
        assert np.allclose(raw["embeddings"], COHORT_4, atol=1e-12)

    loaded = load_cohort(path, "campplus", dim=3)
    assert np.allclose(loaded, COHORT_4, atol=1e-12)

    norm_from_file = AsNorm.from_file(path, top=2, model="campplus", dim=3)
    e = np.array([0.8, 0.6, 0.0])
    t = np.array([0.0, 0.6, 0.8])
    assert norm_from_file.score(e, t) == pytest.approx(-4.95, abs=1e-12)

    # Second run over an existing file overwrites cleanly with no leftover temp files.
    norm_from_file.save(path, "ecapa")
    assert [p.name for p in tmp_path.iterdir()] == ["cohort.npz"]
    assert np.allclose(load_cohort(path, "ecapa"), COHORT_4, atol=1e-12)


def test_save_cohort_refuses_git_checkout_and_bad_inputs(tmp_path: Path):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    with pytest.raises(ValueError, match="git checkout"):
        save_cohort(repo / "cohort.npz", COHORT_4, "campplus")

    for bad_model in ("", "   ", " campplus", "campplus "):
        with pytest.raises(ValueError, match="model"):
            save_cohort(tmp_path / "c.npz", COHORT_4, bad_model)

    with pytest.raises(ValueError):
        save_cohort(tmp_path / "c.npz", np.zeros((0, 3)), "campplus")
    with pytest.raises(ValueError):
        save_cohort(tmp_path / "c.npz", np.array([[1.0, 0.0, 0.0]]), "campplus")
    with pytest.raises(ValueError):
        save_cohort(tmp_path / "c.npz", np.array([[1.0, np.nan, 0.0], [0.0, 1.0, 0.0]]), "campplus")


def test_load_cohort_refuses_wrong_model_wrong_dim_extra_keys_and_corrupt_files(tmp_path: Path):
    path = tmp_path / "cohort.npz"
    save_cohort(path, COHORT_4, "campplus")

    # Different model name is refused.
    with pytest.raises(ValueError, match="does not match expected model"):
        load_cohort(path, "ecapa")
    with pytest.raises(ValueError, match="does not match expected model"):
        AsNorm.from_file(path, top=2, model="redimnet2_b3")

    # Empty expected model is refused.
    with pytest.raises(ValueError, match="model"):
        load_cohort(path, "")

    # Wrong expected dim is refused.
    with pytest.raises(ValueError, match="does not match expected"):
        load_cohort(path, "campplus", dim=4)

    # Extra keys (e.g. speaker names or audio) are refused.
    extra = tmp_path / "extra.npz"
    np.savez(extra, embeddings=COHORT_4, model=np.array("campplus"), names=np.array(["a", "b", "c", "d"]))
    with pytest.raises(ValueError, match="only embeddings and model"):
        load_cohort(extra, "campplus")

    # A ProfileStore file is refused as a cohort file.
    profiles = tmp_path / "profiles.npz"
    store = ProfileStore()
    store.enroll("speaker_a", Role.ADULT, [np.array([1.0, 0.0, 0.0])])
    store.save(profiles)
    with pytest.raises(ValueError, match="only embeddings and model"):
        load_cohort(profiles, "campplus")

    # Missing model key is refused.
    no_model = tmp_path / "no_model.npz"
    np.savez(no_model, embeddings=COHORT_4)
    with pytest.raises(ValueError, match="only embeddings and model"):
        load_cohort(no_model, "campplus")

    # Non-scalar or numeric model metadata is refused.
    bad_meta = tmp_path / "bad_meta.npz"
    np.savez(bad_meta, embeddings=COHORT_4, model=np.array(["campplus"]))
    with pytest.raises(ValueError, match="invalid model metadata"):
        load_cohort(bad_meta, "campplus")

    num_meta = tmp_path / "num_meta.npz"
    np.savez(num_meta, embeddings=COHORT_4, model=np.array(123))
    with pytest.raises(ValueError, match="invalid model metadata"):
        load_cohort(num_meta, "campplus")

    # Pickled object array is refused (allow_pickle=False).
    pickled = tmp_path / "pickled.npz"
    np.savez(pickled, embeddings=np.array([object(), object()], dtype=object), model=np.array("campplus"))
    with pytest.raises(ValueError):
        load_cohort(pickled, "campplus")

    # Plain .npy array (not .npz archive) is refused.
    npy = tmp_path / "raw.npy"
    np.save(npy, COHORT_4)
    with pytest.raises(ValueError, match="npz archive"):
        load_cohort(npy, "campplus")

    # Corrupt / truncated file is refused.
    corrupt = tmp_path / "corrupt.npz"
    corrupt.write_bytes(b"not a valid zip file")
    with pytest.raises(ValueError, match="damaged"):
        load_cohort(corrupt, "campplus")

    # Non-finite embeddings inside a valid npz are refused.
    bad_emb = tmp_path / "bad_emb.npz"
    np.savez(bad_emb, embeddings=np.array([[1.0, np.nan, 0.0], [0.0, 1.0, 0.0]]), model=np.array("campplus"))
    with pytest.raises(ValueError, match="finite"):
        load_cohort(bad_emb, "campplus")


def test_load_cohort_refuses_oversized_header_and_file_before_materializing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Crafted tiny .npz archives declaring huge shapes or exceeding row/byte limits fail without allocating."""
    import io
    import zipfile

    import onmysayso_voice.speakerid.score_norm as sn

    def _write_crafted(dest: Path, emb_shape: tuple[int, int], dtype: str = "<f8") -> None:
        buf_model = io.BytesIO()
        np.save(buf_model, np.array("campplus"), allow_pickle=False)
        header = (
            f"{{'descr': '{dtype}', 'fortran_order': False, 'shape': {emb_shape!r}, }}".encode("latin1")
        )
        pad = (16 - ((10 + len(header) + 1) % 16)) % 16
        header = header + b" " * pad + b"\n"
        emb_npy = b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header + b"\x00" * 16
        with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("model.npy", buf_model.getvalue())
            zf.writestr("embeddings.npy", emb_npy)

    # Declared shape (10_000_000, 1024) float64 would allocate 80 GB if materialized.
    bomb = tmp_path / "bomb.npz"
    _write_crafted(bomb, (10_000_000, 1024))
    with pytest.raises(ValueError, match="exceed"):
        load_cohort(bomb, "campplus")

    # Test just under vs over MAX_COHORT_ROWS using a small patched limit.
    monkeypatch.setattr(sn, "MAX_COHORT_ROWS", 4)
    at_limit = tmp_path / "at_limit.npz"
    save_cohort(at_limit, COHORT_4, "campplus")
    assert load_cohort(at_limit, "campplus").shape == (4, 3)

    over_limit = tmp_path / "over_limit.npz"
    over_arr = np.vstack([COHORT_4, [[0.8, 0.0, 0.6]]])
    np.savez(over_limit, embeddings=over_arr, model=np.array("campplus"))
    with pytest.raises(ValueError, match="dimensions exceed limit"):
        load_cohort(over_limit, "campplus")

    # File size just over MAX_COHORT_FILE_BYTES is rejected before opening zip.
    monkeypatch.setattr(sn, "MAX_COHORT_FILE_BYTES", at_limit.stat().st_size - 1)
    with pytest.raises(ValueError, match="exceeds maximum size"):
        load_cohort(at_limit, "campplus")


def test_eer_matches_brute_force_and_scales():
    """Fast sorted EER matches naive pairwise computation including ties and handles large arrays quickly."""
    from onmysayso_voice.speakerid.evaluation import eer

    rng = np.random.default_rng(123)
    for g, im in (
        (np.array([0.8, 0.6, 0.6, 0.9, 0.5]), np.array([0.1, 0.6, 0.2, 0.5, 0.7])),
        (rng.normal(1.0, 0.5, 120), rng.normal(0.0, 0.5, 240)),
    ):
        ths = np.sort(np.concatenate([g, im]))
        fa = np.array([(im >= t).mean() for t in ths])
        fr = np.array([(g < t).mean() for t in ths])
        naive = float((fa[int(np.argmin(np.abs(fa - fr)))] + fr[int(np.argmin(np.abs(fa - fr)))]) / 2)
        assert eer(g, im) == pytest.approx(naive, abs=1e-12)

    with pytest.raises(ValueError, match="eer needs"):
        eer(np.array([]), np.array([0.5]))

    # Public-corpus scale (93,750 scores) must complete cleanly without quadratic blowup.
    big_g = rng.normal(1.5, 0.6, 5_000)
    big_im = rng.normal(0.0, 0.6, 90_000)
    val = eer(big_g, big_im)
    assert 0.0 <= val <= 1.0
