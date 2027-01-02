"""Plain recipe requests are routed to the recipe tool by the core, not left to a model that answers from memory."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

from call_rig import Library, voice_call  # noqa: E402
from household.authority import dispatch_tool  # noqa: E402
from household.policy import decide_turn  # noqa: E402
from onmysayso_tools.recipe_steps import RecipeCursors, RecipeKey, recipe_directive, run_recipe_ask  # noqa: E402
from onmysayso_tools import recipes as recipes_mod  # noqa: E402
from onmysayso_tools.recipes import RECIPE_TOOL, RecipeTool  # noqa: E402

_spec = importlib.util.spec_from_file_location("tmr_helpers", HERE / "test_media_recipes.py")
assert _spec is not None and _spec.loader is not None
tmr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tmr)

FIXTURES = tmr.FIXTURES
KEY = RecipeKey("d", "a", "adult")


@pytest.mark.parametrize("text,kind,query,by", [
    ("Find me a recipe for chicken curry", "search", "chicken curry", "name"),
    ("find me a recipe for chicken curry.", "search", "chicken curry", "name"),
    ("Can you give me a recipe for lasagna please", "search", "lasagna", "name"),
    ("recipe for apple pie", "search", "apple pie", "name"),
    ("Search for a good recipe to make tacos", "search", "tacos", "name"),
    ("find a recipe with chicken breast", "search", "chicken breast", "ingredient"),
    ("What are the ingredients for the chicken curry recipe?", "ingredients", "chicken curry", "name"),
    ("ingredients for pancakes recipe", "ingredients", "pancakes", "name"),
    ("what are the ingredients for that", "ingredients", "", "name"),
    ("give me the recipe for it", "ingredients", "", "name"),
    ("Find me a recipe for cr\u00e8me br\u00fbl\u00e9e", "search", "cr\u00e8me br\u00fbl\u00e9e", "name"),
    ("What are the ingredients?", "ingredients", "", "name"),
    ("Next step", "next", "", "name"),
    ("next", "next", "", "name"),
    ("What's the next step?", "next", "", "name"),
    ("repeat that step", "repeat", "", "name"),
    ("go back", "previous", "", "name"),
    ("read the first step", "first", "", "name"),
])
def test_clear_recipe_requests_are_matched(text: str, kind: str, query: str, by: str) -> None:
    ask = recipe_directive(text)
    assert ask is not None and (ask.kind, ask.query, ask.by) == (kind, query, by)


@pytest.mark.parametrize("text", [
    "tell me about the recipe book I bought", "what time is it", "play some jazz", "my grandmother's recipe was great",
    "how do I make a good cup of tea", "I want the next train", "", "remember that the recipe for soup is in the blue book",
    # household wording, health details and whole sentences never go to the recipe service
    "what are the ingredients in my blood pressure medication", "what are the ingredients in ibuprofen",
    "ingredients for pancakes",
    "find me a recipe for the cake Grandma likes because she is coming home after her chemo",
    "give me the recipe for the second one", "what are the ingredients for the first one",
    "find me a recipe for dad's chemo diet", "what are the ingredients in alice's blood pressure medication recipe",
    "find me a recipe with that", "find me a recipe using it",
])
def test_everything_else_is_left_to_the_model(text: str) -> None:
    assert recipe_directive(text) is None


def _call(tmp_path: Path, urls: list[str], ceiling: str = "adult", mode: str = "normal"):
    ctx = tmr._ctx(tmp_path, None, RecipeTool(), urls)

    # one fixture answers every endpoint: a search and a lookup both return the same dish
    dec = decide_turn(ceiling=ceiling, user="Alice", mode=mode, guest_hint=False)
    return lambda a: dispatch_tool(RECIPE_TOOL, a, ctx, decision=dec)


def test_search_reads_the_ingredients_and_next_step_walks_the_method(tmp_path: Path) -> None:
    urls: list[str] = []
    call, cursors, key = _call(tmp_path, urls), RecipeCursors(), KEY
    out = run_recipe_ask(recipe_directive("Find me a recipe for arrabiata"), call, cursors, key)
    assert out is not None and out.startswith("Penne Arrabiata") and "Ingredients:" in out and "Say next step" in out
    assert "action=step" not in out  # the instruction to the model is not spoken
    assert len(urls) == 2 and "search.php" in urls[0] and "lookup.php" in urls[1]
    first = run_recipe_ask(recipe_directive("next step"), call, cursors, key)
    second = run_recipe_ask(recipe_directive("next step"), call, cursors, key)
    again = run_recipe_ask(recipe_directive("repeat that step"), call, cursors, key)
    assert first is not None and first.startswith("Step 1 of ")
    assert second is not None and second.startswith("Step 2 of ")
    assert again == second


def test_next_step_with_no_recipe_in_progress_is_left_to_the_model(tmp_path: Path) -> None:
    assert run_recipe_ask(recipe_directive("next step"), _call(tmp_path, []), RecipeCursors(), KEY) is None


def test_a_cursor_is_per_speaker_and_expires() -> None:
    now = [0.0]
    cursors = RecipeCursors(clock=lambda: now[0])
    cursors.put(RecipeKey("d", "alice", "adult"), "90001", "Arrabiata", 2)
    assert cursors.get(RecipeKey("d", "bob", "adult")) is None and cursors.get(RecipeKey("d", "alice", "adult")) is not None
    now[0] += 3600
    assert cursors.get(RecipeKey("d", "alice", "adult")) is None


def test_a_private_or_child_turn_gets_the_tool_refusal_not_an_invented_recipe(tmp_path: Path) -> None:
    urls: list[str] = []
    out = run_recipe_ask(recipe_directive("find me a recipe for arrabiata"), _call(tmp_path, urls, mode="private"),
                         RecipeCursors(), KEY)
    assert out == "I can't look up recipes on this turn." and urls == []


def test_nothing_found_is_said_plainly(tmp_path: Path) -> None:
    ctx = tmr._ctx(tmp_path, None, RecipeTool(), [])

    def opener(url: str, timeout: float = 0) -> Any:
        return tmr._Resp((FIXTURES / "themealdb_search_none.json").read_bytes())

    ctx.opener = opener
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    out = run_recipe_ask(recipe_directive("find me a recipe for moonrock stew"),
                         lambda a: dispatch_tool(RECIPE_TOOL, a, ctx, decision=dec), RecipeCursors(), KEY)
    assert out == "I couldn't find a recipe for moonrock stew in my collection. Should I look on the web?"


# ------------------------------------------------------------------------------------ over the websocket


class _MealDB(BaseHTTPRequestHandler):
    def log_message(self, *a: Any) -> None:
        return

    def do_GET(self) -> None:
        self.server.owner.paths.append(self.path)  # type: ignore[attr-defined]
        name = "themealdb_lookup_90001.json" if "lookup.php" in self.path else "themealdb_search_arrabiata.json"
        raw = (FIXTURES / name).read_bytes()
        self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)


class _NoLLM(BaseHTTPRequestHandler):
    """A model that would invent a recipe; the test fails if it is ever asked."""

    def log_message(self, *a: Any) -> None:
        return

    def do_POST(self) -> None:
        self.server.owner.calls += 1  # type: ignore[attr-defined]
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        body = json.dumps({"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Chicken curry: fry onions..."}}]})
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(f"data: {body}\n\ndata: [DONE]\n\n".encode())


def test_a_recipe_request_over_the_websocket_reaches_the_tool_and_never_the_model(tmp_path: Path, monkeypatch: Any) -> None:
    llm, db, ha = tmr._Stub(_NoLLM), tmr._Stub(_MealDB), tmr._Stub(tmr._HA)
    llm.calls, db.paths = 0, []  # type: ignore[attr-defined]
    monkeypatch.setattr(recipes_mod, "HOST", f"http://127.0.0.1:{db.port}/api")
    app, cfg = tmr._app(tmp_path, llm, ha)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            said = await tmr._turn(app, "hh-alice", "a", "Find me a recipe for chicken curry")
            assert said.startswith("Penne Arrabiata") and "Ingredients:" in said
            assert any("search.php?s=chicken%20curry" in p for p in db.paths) and any("lookup.php" in p for p in db.paths)
            assert llm.calls == 0  # type: ignore[attr-defined]
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        for s in (llm, db, ha):
            s.stop()


def test_the_prompts_say_recipes_come_only_from_the_tool() -> None:
    from household.skills import RECIPE_PROMPT
    from onmysayso_tools.agent import AGENT_SYSTEM
    assert "ONLY from the recipe tool" in RECIPE_PROMPT
    # the shared prompt is for agents with no recipe tool too (ptt-demo, teen and household turns): it keeps its old advice
    assert "ONLY from the recipe tool" not in AGENT_SYSTEM
    assert "for a recipe give its name, the main ingredients and roughly how long" in AGENT_SYSTEM


# ------------------------------------------------------------------------------------ the cursor stays honest


def test_a_bare_next_goes_back_to_the_model_once_another_turn_came_between(tmp_path: Path) -> None:
    call, cursors = _call(tmp_path, []), RecipeCursors()
    run_recipe_ask(recipe_directive("Find me a recipe for arrabiata"), call, cursors, KEY)
    bare = recipe_directive("next")
    assert bare is not None and not bare.explicit
    assert run_recipe_ask(bare, call, cursors, KEY) is not None  # right after the recipe: the recipe's "next"
    cursors.stale(KEY)  # the user then asked for jazz (the model or media control handled that turn)
    for text in ("next", "go back", "say that again", "repeat"):
        ask = recipe_directive(text)
        assert ask is not None and run_recipe_ask(ask, call, cursors, KEY) is None, text
    explicit = recipe_directive("next step")
    assert explicit is not None and (out := run_recipe_ask(explicit, call, cursors, KEY)) is not None and out.startswith("Step ")


def test_the_cursor_follows_a_recipe_the_model_read_by_dropping_the_old_position() -> None:
    cursors = RecipeCursors()
    cursors.put(KEY, "90001", "Arrabiata", 2)
    cursors.drop(KEY)
    assert cursors.get(KEY) is None


def test_a_guest_turn_does_not_continue_an_adults_recipe() -> None:
    cursors = RecipeCursors()
    cursors.put(RecipeKey("d", "a", "adult"), "90001", "Arrabiata", 2)
    assert cursors.get(RecipeKey("d", "a", "restricted+guest")) is None and cursors.get(RecipeKey("d", "a", "adult")) is not None


def test_over_the_websocket_a_bare_next_after_another_request_is_not_read_as_a_recipe_step(tmp_path: Path, monkeypatch: Any) -> None:
    llm, db, ha = tmr._Stub(_NoLLM), tmr._Stub(_MealDB), tmr._Stub(tmr._HA)
    llm.calls, db.paths = 0, []  # type: ignore[attr-defined]
    monkeypatch.setattr(recipes_mod, "HOST", f"http://127.0.0.1:{db.port}/api")
    app, cfg = tmr._app(tmp_path, llm, ha)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            assert (await tmr._turn(app, "hh-alice", "a", "Find me a recipe for arrabiata")).startswith("Penne Arrabiata")
            assert llm.calls == 0  # type: ignore[attr-defined]
            assert (await tmr._turn(app, "hh-alice", "a", "next")).startswith("Step 1 of")  # straight after: the recipe's
            await tmr._turn(app, "hh-alice", "a", "play some jazz")  # the model (media control) handles this
            calls = llm.calls  # type: ignore[attr-defined]
            for words in ("next", "go back", "say that again"):
                said = await tmr._turn(app, "hh-alice", "a", words)
                assert not said.startswith("Step "), words  # left to the model, which the stub answers
            assert llm.calls == calls + 3  # type: ignore[attr-defined]
            assert (await tmr._turn(app, "hh-alice", "a", "next step")).startswith("Step 2 of")  # explicit: still the recipe
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        for s in (llm, db, ha):
            s.stop()


def test_ingredients_of_that_or_a_bare_ingredients_question_only_mean_the_recipe_right_after_a_recipe_turn(tmp_path: Path) -> None:
    call, cursors = _call(tmp_path, []), RecipeCursors()
    run_recipe_ask(recipe_directive("Find me a recipe for arrabiata"), call, cursors, KEY)
    for text in ("what are the ingredients", "what are the ingredients for that"):
        ask = recipe_directive(text)
        assert ask is not None and not ask.explicit
        assert run_recipe_ask(ask, call, cursors, KEY) is not None, text  # right after the recipe
    cursors.stale(KEY)  # then something else was said: "that" may be a bottle, not the dish
    for text in ("what are the ingredients", "what are the ingredients for that"):
        assert run_recipe_ask(recipe_directive(text), call, cursors, KEY) is None, text
    named = recipe_directive("give me the recipe for that")  # the word recipe is explicit
    assert named is not None and run_recipe_ask(named, call, cursors, KEY) is not None


class _RecipeLLM(BaseHTTPRequestHandler):
    """A model that, for any turn the route does not take, reads step 3 of the recipe itself through the tool."""

    def log_message(self, *a: Any) -> None:
        return

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        self.server.owner.calls += 1  # type: ignore[attr-defined]
        msgs = body.get("messages") or []
        last_user = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1)
        done = any(m.get("role") == "tool" for m in msgs[last_user + 1:])
        delta: dict[str, Any] = {"role": "assistant", "content": "The model read it."} if done else {
            "role": "assistant", "tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": {
                "name": RECIPE_TOOL, "arguments": json.dumps({"action": "step", "id": "90001", "n": 3})}}]}
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(f"data: {json.dumps({'choices': [{'index': 0, 'delta': delta}]})}\n\ndata: [DONE]\n\n".encode())


def test_a_recipe_the_model_read_itself_makes_the_routes_old_place_go_away(tmp_path: Path, monkeypatch: Any) -> None:
    llm, db, ha = tmr._Stub(_RecipeLLM), tmr._Stub(_MealDB), tmr._Stub(tmr._HA)
    llm.calls, db.paths = 0, []  # type: ignore[attr-defined]
    monkeypatch.setattr(recipes_mod, "HOST", f"http://127.0.0.1:{db.port}/api")
    app, cfg = tmr._app(tmp_path, llm, ha)

    async def case() -> None:
        await cfg.brain.startup()
        try:
            assert (await tmr._turn(app, "hh-alice", "a", "Find me a recipe for arrabiata")).startswith("Penne Arrabiata")
            assert (await tmr._turn(app, "hh-alice", "a", "next step")).startswith("Step 1 of")
            assert await tmr._turn(app, "hh-alice", "a", "skip ahead and read me the part about the penne") == "The model read it."
            calls = llm.calls  # type: ignore[attr-defined]
            said = await tmr._turn(app, "hh-alice", "a", "next step")  # the route's place (step 1) is out of date: the model answers
            assert not said.startswith("Step 2 of") and llm.calls > calls  # type: ignore[attr-defined]
        finally:
            await cfg.brain.shutdown()

    try:
        asyncio.run(case())
    finally:
        for s in (llm, db, ha):
            s.stop()


@pytest.mark.parametrize("between", [
    "pick an audiobook for me", "turn off the office lights", "disable wake word", "what can you do"])
def test_a_bare_next_after_any_other_fixed_route_is_not_the_recipes(tmp_path: Path, monkeypatch: Any, between: str) -> None:
    """Each of these answers without the model, and used to leave the recipe as the last thing talked about."""
    db = tmr._Stub(_MealDB)
    db.paths = []  # type: ignore[attr-defined]
    monkeypatch.setattr(recipes_mod, "HOST", f"http://127.0.0.1:{db.port}/api")

    async def case() -> None:
        async with voice_call(tmp_path, lambda body: [("text", "The model answers.")], library=Library(), recipes={}) as (call, _, llm):
            assert (await call.say("Find me a recipe for arrabiata", voice=True)).startswith("Penne Arrabiata")
            await call.say(between, voice=True)
            assert llm.seen == []
            assert await call.say("next", voice=True) == "The model answers."
            assert (await call.say("next step", voice=True)).startswith("Step 1 of")  # explicit: still the recipe

    try:
        asyncio.run(asyncio.wait_for(case(), 60))
    finally:
        db.stop()
