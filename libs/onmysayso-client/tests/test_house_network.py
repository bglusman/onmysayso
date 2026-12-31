"""Which addresses count as inside the house: words and keys may go there without encryption."""

import pytest
from onmysayso_client.settings import on_house_network


@pytest.mark.parametrize("url", ["http://ai./v1", "http://io.:8080/", "http://example.com/", "http://example.com./"])
def test_a_name_on_the_internet_is_not_at_home_also_with_a_dot_at_its_end(url: str) -> None:
    assert not on_house_network(url)


@pytest.mark.parametrize("url", ["http://speech:10300/", "http://localhost./", "http://kitchen.local./", "http://10.0.0.5/"])
def test_a_name_or_address_at_home_still_is(url: str) -> None:
    assert on_house_network(url)
