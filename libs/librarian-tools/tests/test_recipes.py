"""Recipe tool against made-up answers in the shape of TheMealDB's (tests/fixtures); no network."""

import io
import json
from pathlib import Path

import pytest

from librarian_tools.recipes import RecipeTool, parse_recipe, split_steps

FIX = Path(__file__).parent / "fixtures"


class _Resp(io.BytesIO):
    def __enter__(self) -> "_Resp":
        return self

    def __exit__(self, *a: object) -> None:
        return None


class Opener:
    """Serves a recorded response per endpoint and records every URL asked for."""

    def __init__(self, **by_endpoint: str) -> None:
        self.by_endpoint, self.urls = by_endpoint, []

    def __call__(self, url: str, timeout: float = 0):
        self.urls.append(url)
        endpoint = url.split("/")[-1].split(".php")[0]
        return _Resp((FIX / self.by_endpoint[endpoint]).read_bytes())


ARR = Opener(search="themealdb_search_arrabiata.json", lookup="themealdb_lookup_90001.json",
             filter="themealdb_filter_chicken_breast.json")


def test_search_by_name_lists_ids_and_names():
    out = json.loads(RecipeTool().run({"action": "search", "query": "arrabiata"}, opener=ARR))
    assert out["results"][0] == {"id": "90001", "name": "Penne Arrabiata", "area": "Italian"}
    assert ARR.urls[-1] == "https://www.themealdb.com/api/json/v1/1/search.php?s=arrabiata"


def test_search_by_ingredient_uses_the_filter_endpoint():
    o = Opener(filter="themealdb_filter_chicken_breast.json")
    out = json.loads(RecipeTool().run({"action": "search", "query": "chicken breast", "by": "ingredient"}, opener=o))
    assert o.urls == ["https://www.themealdb.com/api/json/v1/1/filter.php?i=chicken_breast"]
    assert [r["id"] for r in out["results"]] == ["90011", "90012", "90013"]


def test_no_match_says_so():
    o = Opener(search="themealdb_search_none.json")
    assert RecipeTool().run({"action": "search", "query": "zzzzqq"}, opener=o) == "No recipes found for 'zzzzqq'."


def test_ingredients_come_first_with_counts_and_a_pointer_to_step_one():
    out = RecipeTool().run({"action": "ingredients", "id": "90001"}, opener=ARR)
    assert out.startswith("Penne Arrabiata (Italian, Vegetarian): 8 ingredients, 4 steps. Ingredients: 1 pound penne;")
    assert "action=step, id=90001, n=1" in out


def test_steps_are_read_one_at_a_time_and_the_end_is_announced():
    t = RecipeTool()
    s1 = t.run({"action": "step", "id": "90001", "n": 1}, opener=ARR)
    assert s1.startswith("Step 1 of 4: Put a big pot of salted water on the stove.") and "Step 2" not in s1
    assert t.run({"action": "step", "id": "90001", "n": 4}, opener=ARR).endswith("That is the last step.")
    assert t.run({"action": "step", "id": "90001", "n": 5}, opener=ARR).startswith("That was the last step")
    assert t.run({"action": "step", "id": "90001", "n": 0}, opener=ARR).startswith("Step 1 of 4")


def test_a_recipe_is_fetched_once_then_served_from_the_cache():
    o = Opener(lookup="themealdb_lookup_90001.json")
    t = RecipeTool()
    for n in (1, 2, 3):
        t.run({"action": "step", "id": "90001", "n": n}, opener=o)
    assert len(o.urls) == 1


@pytest.mark.parametrize("args", [{"action": "step", "id": "../etc"}, {"action": "step", "id": "x1"},
                                  {"action": "search"}, {"action": "bake"}, {}])
def test_bad_input_is_an_error_and_never_reaches_the_network(args):
    o = Opener()
    assert RecipeTool().run(args, opener=o).startswith("error:") and o.urls == []


def test_a_failing_service_is_reported_by_type_only():
    def boom(url: str, timeout: float = 0):
        raise OSError("connection refused to secret.host")
    out = RecipeTool().run({"action": "search", "query": "soup"}, opener=boom)
    assert out == "error: the recipe service did not answer: OSError"


def test_api_key_is_validated():
    with pytest.raises(ValueError):
        RecipeTool(api_key="1/../x")


def test_split_steps_drops_numbering_and_headers_and_regroups_long_paragraphs():
    assert split_steps("STEP 1\r\n1. Chop the onion.\r\n\r\n2) Fry it.") == ("Chop the onion.", "Fry it.")
    para = " ".join(f"Sentence number {i} goes here today." for i in range(30))
    steps = split_steps(para)
    assert len(steps) > 1 and all(len(s.split()) <= 60 for s in steps)
    assert parse_recipe({"idMeal": "x"}) is None


def test_split_steps_keeps_leading_quantities_and_temperatures():
    text = "350 degrees is the oven.\r\n2 tbsp oil goes in.\r\n1/2 cup milk next.\r\n450g flour too."
    assert split_steps(text) == ("350 degrees is the oven.", "2 tbsp oil goes in.", "1/2 cup milk next.", "450g flour too.")
