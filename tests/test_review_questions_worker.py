"""Consent and private queue boundaries for operator-led game reviews."""
import json
import os

import pytest

from scripts import review_questions as worker


def excerpt():
    return {"consent": "all-human-players-opted-in-to-cloud",
            "exchanges": [{"player": 1, "role": "human", "previous": "Why?",
                           "reply": "Why not?", "fault": "rhetoric",
                           "points": [0, 0], "games": [0, 0], "sets": [0, 0]}]}


def site(tmp_path):
    root = tmp_path / "reviews"
    root.mkdir(mode=0o700)
    (root / "queue").mkdir(mode=0o700)
    return root


def test_producer_to_operator_review(tmp_path, monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "core-py"))
    from household.reviews import review_sink

    root = site(tmp_path)
    review_sink(str(root / "queue"))(excerpt()["exchanges"])
    packet = worker.prepare(root)
    assert packet.suffix == ".processing"
    with pytest.raises(RuntimeError):
        worker.prepare(root)
    report = tmp_path / "report.md"
    report.write_text("Fair.")
    report.chmod(0o600)
    target = worker.record(root, packet.stem, report)
    assert target.read_text() == "Fair."
    assert target.stat().st_mode & 0o077 == 0
    assert not packet.exists()


@pytest.mark.parametrize("value", [True, 1.0, 3])
def test_invalid_player(value):
    data = excerpt()
    data["exchanges"][0]["player"] = value
    with pytest.raises(ValueError):
        worker.validate(data)


def test_missing_consent_stays_in_queue(tmp_path):
    root = site(tmp_path)
    data = excerpt()
    data["consent"] = "declined"
    source = root / "queue" / ("a" * 32 + ".json")
    source.write_text(json.dumps(data))
    source.chmod(0o600)
    with pytest.raises(ValueError, match="Missing consent"):
        worker.prepare(root)
    assert source.exists()


def test_private_directories_and_regular_files_required(tmp_path):
    root = site(tmp_path)
    root.chmod(0o755)
    with pytest.raises(PermissionError):
        worker.prepare(root)
    root.chmod(0o700)
    source = root / "queue" / ("a" * 32 + ".json")
    source.symlink_to(tmp_path / "outside")
    with pytest.raises(OSError):
        worker.prepare(root)
    source.unlink()
    os.mkfifo(source)
    with pytest.raises(ValueError, match="regular"):
        worker.prepare(root)
