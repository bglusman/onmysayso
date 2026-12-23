"""Recipe tool: find a dish, read its ingredients, then read the method one step at a time.

Backed by TheMealDB (free, public, no account; the key ``1`` is its published test key and is configurable). Only
the dish name or an ingredient leaves the house, as with ``web_search``, so the tool is a network tool: never offered on
a private turn or to a child, and the dispatcher refuses it there too. No connection is opened here: the GET goes through
``ToolContext.opener`` (the injectable opener ``web_search`` uses), to one fixed host.

The tool keeps no per-person state: each step call carries the recipe id and the step number. The core's recipe route
(``household/recipe_route.py``) keeps a short-lived cursor per device, account and tier so a plain "next step" knows where
it is; when the model calls the tool itself it reads both from the conversation (a step result says "step 2 of 5").
"""

from __future__ import annotations

import json
import re
import threading
import urllib.parse
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

RECIPE_TOOL = "recipe"
HOST = "https://www.themealdb.com/api/json/v1"
MAX_BODY = 200_000
STEP_SPLIT_WORDS = 60  # a paragraph longer than this is regrouped into shorter spoken steps
STEP_TARGET_WORDS = 45
_ID = re.compile(r"\d{1,10}")
_KEY = re.compile(r"[A-Za-z0-9]{1,40}")
# a numbered-list marker ("3." or "Step 3:"), never a leading quantity such as "350 degrees" or "1/2 cup"
_NUMBERING = re.compile(r"^\s*(?:step\s+\d+\s*[.:)\-]*|\d+\s*[.:)\-]+)\s+", re.IGNORECASE)
_STEP_HEADER = re.compile(r"^\s*(?:step\s*)?\d+\s*[.:)\-]*\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class Recipe:
    id: str
    name: str
    area: str
    category: str
    ingredients: tuple[str, ...]
    steps: tuple[str, ...]


def split_steps(text: str) -> tuple[str, ...]:
    """Spoken-sized steps from a recipe's instruction text: one per line, numbering and 'STEP 1' headers dropped, and a
    long paragraph regrouped by sentence."""
    out: list[str] = []
    for raw in re.split(r"[\r\n]+", text or ""):
        if not raw.strip() or _STEP_HEADER.match(raw):
            continue
        line = _NUMBERING.sub("", raw).strip()
        words = line.split()
        if len(words) <= STEP_SPLIT_WORDS:
            out.append(line)
            continue
        chunk: list[str] = []
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            if chunk and len(" ".join(chunk + [sentence]).split()) > STEP_TARGET_WORDS:
                out.append(" ".join(chunk))
                chunk = []
            chunk.append(sentence)
        if chunk:
            out.append(" ".join(chunk))
    return tuple(out)


def parse_recipe(meal: Mapping[str, Any]) -> Recipe | None:
    rid, name = str(meal.get("idMeal") or ""), str(meal.get("strMeal") or "").strip()
    if not _ID.fullmatch(rid) or not name:
        return None
    items = []
    for i in range(1, 21):
        ing = str(meal.get(f"strIngredient{i}") or "").strip()
        if ing:
            items.append(f"{str(meal.get(f'strMeasure{i}') or '').strip()} {ing}".strip())
    return Recipe(rid, name, str(meal.get("strArea") or meal.get("strCountry") or ""),
                  str(meal.get("strCategory") or ""), tuple(items), split_steps(str(meal.get("strInstructions") or "")))


def recipe_schema() -> dict[str, Any]:
    return {"type": "function", "function": {
        "name": RECIPE_TOOL,
        "description": (
            "Find a recipe and read it aloud. action=search with query (a dish name; set by=ingredient to search by one "
            "ingredient) returns a few matches. action=ingredients with id reads the ingredient list: say the name and "
            "the ingredients, then offer to start. action=step with id and n reads ONE step; when the user says next, "
            "call it again with n plus one, and for repeat use the same n. Never read the whole method at once. "
            "Only the dish name leaves the house."),
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string", "enum": ["search", "ingredients", "step"]},
            "query": {"type": "string"},
            "by": {"type": "string", "enum": ["name", "ingredient"]},
            "id": {"type": "string", "description": "recipe id from a search"},
            "n": {"type": "integer", "description": "step number, starting at 1"}},
            "required": ["action"]}}}


@dataclass
class RecipeTool:
    api_key: str = field(default="1", repr=False)
    cache_size: int = 32
    _cache: OrderedDict[str, Recipe] = field(default_factory=OrderedDict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        if not _KEY.fullmatch(self.api_key):
            raise ValueError("recipes.api_key must be letters and digits")

    def schema(self) -> dict[str, Any]:
        return recipe_schema()

    def _get(self, opener: Callable[..., Any], endpoint: str, param: str, value: str) -> list[dict[str, Any]]:
        url = f"{HOST}/{self.api_key}/{endpoint}.php?{param}={urllib.parse.quote(value, safe='')}"
        with opener(url, timeout=8) as r:
            data = json.loads(r.read(MAX_BODY))
        meals = data.get("meals") if isinstance(data, dict) else None
        return [m for m in meals if isinstance(m, dict)] if isinstance(meals, list) else []

    def _recipe(self, opener: Callable[..., Any], rid: str) -> Recipe | None:
        with self._lock:
            if rid in self._cache:
                self._cache.move_to_end(rid)
                return self._cache[rid]
        meals = self._get(opener, "lookup", "i", rid)
        rec = parse_recipe(meals[0]) if meals else None
        if rec is not None:
            with self._lock:
                self._cache[rid] = rec
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
        return rec

    def run(self, args: Mapping[str, Any], *, opener: Callable[..., Any]) -> str:
        """One call. Network and parse failures come back as text for the model to explain; never raises."""
        action = args.get("action") if isinstance(args, Mapping) else None
        try:
            if action == "search":
                return self._search(args, opener)
            if action in ("ingredients", "step"):
                rid = str(args.get("id") or "").strip()
                if not _ID.fullmatch(rid):
                    return "error: id must be a recipe id from a search"
                rec = self._recipe(opener, rid)
                if rec is None:
                    return "error: no such recipe"
                return self._ingredients(rec) if action == "ingredients" else self._step(rec, args.get("n"))
        except (OSError, ValueError) as e:  # URLError is an OSError; JSON errors are ValueErrors
            return f"error: the recipe service did not answer: {type(e).__name__}"
        return "error: action must be search, ingredients or step"

    def _search(self, args: Mapping[str, Any], opener: Callable[..., Any]) -> str:
        query = str(args.get("query") or "").strip()[:100]
        if not query:
            return "error: missing argument(s) ['query']"
        if args.get("by") == "ingredient":
            meals = self._get(opener, "filter", "i", re.sub(r"\s+", "_", query.lower()))
        else:
            meals = self._get(opener, "search", "s", query)
        hits = [{"id": str(m["idMeal"]), "name": str(m.get("strMeal") or ""),
                 "area": str(m.get("strArea") or m.get("strCountry") or "")}
                for m in meals if _ID.fullmatch(str(m.get("idMeal") or ""))][:4]
        if not hits:
            return f"No recipes found for {query!r}."
        return json.dumps({"results": hits, "next": "say the names; on a choice call action=ingredients with its id"})

    @staticmethod
    def _ingredients(rec: Recipe) -> str:
        origin = ", ".join(x for x in (rec.area, rec.category) if x)
        return (f"{rec.name}" + (f" ({origin})" if origin else "") + f": {len(rec.ingredients)} ingredients, "
                f"{len(rec.steps)} steps. Ingredients: " + "; ".join(rec.ingredients) + ". Read the name and these "
                f"ingredients, then offer step 1 (action=step, id={rec.id}, n=1).")

    @staticmethod
    def _step(rec: Recipe, n: Any) -> str:
        if isinstance(n, bool) or not isinstance(n, (int, float, str)):
            n = 1
        try:
            k = int(n)
        except ValueError:
            return "error: n must be a step number"
        if not rec.steps:
            return f"{rec.name} has no written steps."
        if k < 1:
            k = 1
        if k > len(rec.steps):
            return f"That was the last step of {rec.name}. Enjoy."
        tail = " That is the last step." if k == len(rec.steps) else ""
        return f"Step {k} of {len(rec.steps)}: {rec.steps[k - 1]}{tail}"
