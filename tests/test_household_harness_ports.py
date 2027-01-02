"""Two household test cores must never be given the same port: the second would be talked to as if it were the first."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "conformance" / "household"))

import household_harness


def test_a_reserved_port_is_given_to_nobody_else(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(household_harness.tempfile, "gettempdir", lambda: str(tmp_path))
    offered = iter([40001, 40001, 40002, 40001])
    monkeypatch.setattr(household_harness, "free_port", lambda: next(offered))
    first, first_lock = household_harness.reserve_port()
    with first_lock:
        second, second_lock = household_harness.reserve_port()
        second_lock.close()
    again, again_lock = household_harness.reserve_port()  # free once the first core is gone
    again_lock.close()
    assert (first, second, again) == (40001, 40002, 40001)
