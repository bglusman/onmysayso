"""Compare demoted-account recovery to the reference predicate."""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "tests" / "spec_vectors"))

import vectors as sv  # noqa: E402
from household.gateway import reauth_qualifies  # noqa: E402

VECTORS = sv.load("reauth")


@pytest.mark.parametrize("vec", VECTORS, ids=sv.ids(VECTORS))
def test_reauthentication(vec: dict) -> None:
    i = vec["input"]
    score = i["score_milli"]
    assert reauth_qualifies(i["method"], None if score is None else score / 1000,
                            i["minimum_milli"] / 1000, i["demote_milli"] / 1000) is vec["expected"]["accepted"]
