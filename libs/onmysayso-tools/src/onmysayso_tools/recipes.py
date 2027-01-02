"""Recipe tool: find a dish, read its ingredients, then read the method one step at a time.

Backed by TheMealDB (free, public, no account; the key ``1`` is its published test key and is configurable). Only
the dish name or an ingredient leaves the house, as with ``web_search``, so the tool is a network tool: never offered on
a private turn or to a child, and the dispatcher refuses it there too. No connection is opened here: the GET goes through
``ToolContext.opener`` (the injectable opener ``web_search`` uses), to one fixed host.

The tool keeps no per-person state: each step call carries the recipe id and the step number. The core's recipe route
(``onmysayso_tools/recipe_steps.py``) keeps a short-lived cursor per device, account and tier so a plain "next step" knows where
it is; when the model calls the tool itself it reads both from the conversation (a step result says "step 2 of 5").

``file``: the household's own recipes, a JSON list of ``{"name", "also": [other names], "ingredients": [...], "steps": [...]}``.
They are looked in first, a match there asks nobody outside, and a change to the file counts from the next question on.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import urllib.parse
import zlib
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from onmysayso_tools.outside import RECIPE_MORE, OutsideText, TurnOutside, as_data

log = logging.getLogger("onmysayso_tools.recipes")

RECIPE_TOOL = "recipe"
HOST = "https://www.themealdb.com/api/json/v1"
MAX_BODY = 200_000
STEP_SPLIT_WORDS = 60  # a paragraph longer than this is regrouped into shorter spoken steps
STEP_TARGET_WORDS = 45
_ID = re.compile(r"\d{1,10}")
_WORD = re.compile(r"[^\W_]+")
_PLURAL = re.compile(r"ies?$|(?<=o)es?$|(?<=[sc]h)es$|s$")
_FILLER = frozenset({"a", "an", "the", "of", "with", "and", "for", "recipe", "recipes"})
# Words about size or praise that no dish needs in its name: left out when nothing is found with them.
_LOOSE = frozenset({"mini", "miniature", "small", "little", "tiny", "big", "large", "easy", "simple", "quick", "fast", "best", "good",
                    "homemade", "classic", "basic", "traditional", "healthy", "party"})
_KEY = re.compile(r"[A-Za-z0-9]{1,40}")
# a numbered-list marker ("3." or "Step 3:"), never a leading quantity such as "350 degrees" or "1/2 cup"
_NUMBERING = re.compile(r"^\s*(?:step\s+\d+\s*[.:)\-]*|\d+\s*[.:)\-]+)\s+", re.IGNORECASE)
_STEP_HEADER = re.compile(r"^\s*(?:step\s*)?\d+\s*[.:)\-]*\s*$", re.IGNORECASE)


def _words(text: str) -> frozenset[str]:
    """The words of a dish's name that tell it from others, singular and plural alike."""
    return frozenset(_PLURAL.sub(lambda m: "y" if m[0].startswith("ie") else "", w) if len(w) > 3 else w
                     for w in _WORD.findall(text.lower()) if w not in _FILLER)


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


def load_household(path: Path) -> dict[str, tuple[Recipe, tuple[frozenset[str], ...]]]:
    """The household's recipes by id, each with the names it is found by. An id comes from the name, so it stays the same when
    the file changes, and starts with 0, which TheMealDB's never do."""
    raw = json.loads(path.read_text())
    if not isinstance(raw, list):
        raise ValueError("it must be a list of recipes")
    out = {}
    for i, r in enumerate(raw):
        name = r.get("name") if isinstance(r, dict) else None
        parts = [r.get(k, []) for k in ("also", "ingredients", "steps")] if isinstance(r, dict) else []
        if (not isinstance(name, str) or not name.strip() or set(r) - {"name", "also", "ingredients", "steps"}
                or not all(isinstance(p, list) and all(isinstance(x, str) and x.strip() for x in p) for p in parts)
                or not parts[1] or not parts[2]):
            raise ValueError(f"recipe {i + 1} needs a name, ingredients and steps (lists of text), and may have also (other names)")
        also, ingredients, steps = parts
        rid = f"0{zlib.crc32(name.strip().lower().encode()) % 10**9}"
        if rid in out:
            raise ValueError(f"recipe {i + 1} has the name of an earlier one")
        out[rid] = (Recipe(rid, name.strip(), "", "", tuple(ingredients), tuple(steps)), tuple(_words(n) for n in (name, *also)))
    return out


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
    file: Path | None = None
    _house: dict[str, tuple[Recipe, tuple[frozenset[str], ...]]] = field(default_factory=dict)
    _house_at: int | None = None
    _cache: OrderedDict[str, Recipe] = field(default_factory=OrderedDict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        if not _KEY.fullmatch(self.api_key):
            raise ValueError("recipes.api_key must be letters and digits")

    def schema(self) -> dict[str, Any]:
        return recipe_schema()

    def _household(self) -> dict[str, tuple[Recipe, tuple[frozenset[str], ...]]]:
        """The household's own recipes as the file is now. A file that cannot be read leaves what was known, with a log line."""
        if self.file is None:
            return {}
        with self._lock:
            try:
                changed = self.file.stat().st_mtime_ns
                if changed != self._house_at:
                    self._house = load_household(self.file)
                    self._house_at = changed
            except (OSError, ValueError) as e:
                log.error("cannot read the household's recipes at %s: %s", self.file, e)
            return self._house

    def _own(self, wanted: frozenset[str], *, by_ingredient: bool = False) -> list[dict[str, str]]:
        """The household's recipes that fit, one named exactly so first."""
        fits = []
        for rid, (r, names) in self._household().items():
            texts = [_words(i) for i in r.ingredients] if by_ingredient else names
            if wanted and any(wanted <= t for t in texts):
                fits.append((wanted not in texts, {"id": rid, "name": r.name, "area": ""}))
        return [hit for _, hit in sorted(fits, key=lambda f: f[0])][:4]

    def _get(self, opener: Callable[..., Any], endpoint: str, param: str, value: str) -> list[dict[str, Any]]:
        url = f"{HOST}/{self.api_key}/{endpoint}.php?{param}={urllib.parse.quote(value, safe='')}"
        with opener(url, timeout=8) as r:
            data = json.loads(r.read(MAX_BODY))
        meals = data.get("meals") if isinstance(data, dict) else None
        return [m for m in meals if isinstance(m, dict)] if isinstance(meals, list) else []

    def _recipe(self, opener: Callable[..., Any], rid: str) -> Recipe | None:
        if rid.startswith("0"):
            own = self._household().get(rid)
            return own[0] if own is not None else None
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
        by_ingredient, shorter = args.get("by") == "ingredient", " ".join(w for w in query.split() if w.lower() not in _LOOSE)
        if own := self._own(_words(query), by_ingredient=by_ingredient):
            return self._found(own)
        if by_ingredient:
            meals = self._get(opener, "filter", "i", re.sub(r"\s+", "_", query.lower()))
        else:
            meals = self._get(opener, "search", "s", query)
            if not meals and shorter and shorter != query:
                if own := self._own(_words(shorter)):
                    return self._found(own)
                meals = self._get(opener, "search", "s", shorter)
        hits = [{"id": str(m["idMeal"]), "name": str(m.get("strMeal") or ""),
                 "area": str(m.get("strArea") or m.get("strCountry") or "")}
                for m in meals if _ID.fullmatch(str(m.get("idMeal") or ""))][:4]
        if not hits:
            return (f"No recipes found for {query!r}. This is a small collection: say so, and look on the web for one with web_search "
                    "if you have it, or offer to.")
        return self._found(hits)

    @staticmethod
    def _found(hits: list[dict[str, str]]) -> str:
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


def run_in_turn(run: Callable[..., str], args: dict[str, Any], opener: Callable[..., Any], outside: TurnOutside, *, limit: int) -> str:
    """``RecipeTool.run`` for one turn. The household's own recipes are its own words; anything else was written outside."""
    asked = False

    def noticed(*a: Any, **kw: Any) -> Any:
        nonlocal asked
        asked = True
        return opener(*a, **kw)

    out = run(args, opener=noticed)[:limit]
    rid, search = str(args.get("id") or "").strip(), args.get("action") == "search"
    if out.startswith(("error", "No recipes found")) or (not asked if search else rid.startswith("0")):
        return out
    if search:
        outside.found_recipes(re.findall(r'"id": "(\d+)"', out))  # a quote inside a name is escaped
    else:
        outside.note_recipe(rid, args.get("n", 1) if args.get("action") == "step" else None)
    outside.sources.add("a recipe site")
    return OutsideText(as_data("the recipe site", out, more=RECIPE_MORE), out)
