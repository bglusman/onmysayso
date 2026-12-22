"""Check enrollment splitting with synthetic arrays, without voice recordings."""

import numpy as np
import pytest
import sys

from scripts.voice_id import enroll_adults as enrollment


def test_enrollment_keeps_test_and_guest_clips_out_of_profiles(monkeypatch, tmp_path):
    monkeypatch.setattr(enrollment, "load_roles", lambda root: {"a": "adult", "g": "guest", "c": "child"})
    monkeypatch.setattr(enrollment, "clips", lambda root: [np.ones(enrollment.SR) for _ in range(3)])
    store, held = enrollment.enroll(tmp_path, lambda clip: np.array([1.0, 0.0]), 2)
    assert set(store.roles) == {"a"}
    assert held == {"adult_clips": 1, "guest_clips": 3}
    with pytest.raises(ValueError, match="held-out"):
        enrollment.enroll(tmp_path, lambda clip: np.array([1.0, 0.0]), 3)


def test_export_requires_consent_private_directory_and_new_file(monkeypatch, tmp_path):
    store = enrollment.ProfileStore()
    store.enroll("a", enrollment.Role.ADULT, [np.array([1.0, 0.0])])
    monkeypatch.setattr(enrollment, "load_embedder", lambda model: None)
    monkeypatch.setattr(enrollment, "enroll", lambda *args: (store, {"adult_clips": 1}))
    output = tmp_path / "profiles.npz"
    args = ["enroll", str(tmp_path), str(output), "--model", "campplus"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        enrollment.main()
    assert not output.exists()
    monkeypatch.setattr(sys, "argv", args + ["--consent-confirmed"])
    enrollment.main()
    assert output.stat().st_mode & 0o077 == 0
    original = output.read_bytes()
    with pytest.raises(SystemExit):
        enrollment.main()
    assert output.read_bytes() == original
    output.unlink()
    tmp_path.chmod(0o755)
    try:
        with pytest.raises(SystemExit):
            enrollment.main()
        assert not output.exists()
    finally:
        tmp_path.chmod(0o700)


def test_enrollment_rejects_path_labels(monkeypatch, tmp_path):
    monkeypatch.setattr(enrollment, "load_roles", lambda root: {"../other": "adult"})
    with pytest.raises(ValueError, match="speaker label"):
        enrollment.enroll(tmp_path, lambda clip: None, 1)
