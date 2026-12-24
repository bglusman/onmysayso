from __future__ import annotations

import pytest

from household.config import _parse_attested_accounts


def test_an_account_without_a_ceiling_gets_the_least_and_a_wrong_one_is_refused() -> None:
    accounts = _parse_attested_accounts({"kitchen-someone": {"person": "someone"}}, dev_id="kitchen")
    assert accounts["kitchen-someone"].ceiling == "unknown"
    for wrong in ("", None, "king"):
        with pytest.raises(ValueError, match="ceiling"):
            _parse_attested_accounts({"kitchen-someone": {"person": "someone", "ceiling": wrong}}, dev_id="kitchen")
