import json

import numpy as np
import pytest

from onmysayso_router import intents
from onmysayso_router.anyjev import p_yes
from onmysayso_router.intents import INTENTS
from onmysayso_router.route import RouteResult, SoftmaxHead, decide, extract_params

def test_decide_confident_top():
    assert decide({"timer": 0.9, "recipe": 0.2}) == ("timer", False)


def test_decide_below_threshold_falls_through():
    assert decide({"timer": 0.5}) == (None, False)


def test_decide_close_runner_up_is_ambiguous():
    assert decide({"timer": 0.85, "recipe": 0.8}) == (None, True)


def test_decide_empty_scores():
    assert decide({}) == (None, False)


def test_extract_timer_duration_and_label():
    assert extract_params("timer", "remind me in 15 minutes to take the cookies out") == {
        "duration_s": 900, "label": "take the cookies out"}


def test_extract_ha_device():
    assert extract_params("ha_device", "turn off the kitchen lights") == {
        "device": "light", "room": "kitchen", "action": "off"}


def test_extract_none_skill_has_no_params():
    assert extract_params(None, "tell me a story") == {}


def test_softmax_head_separates_classes():
    x = np.array([[3.0, 0.0], [2.5, 0.1], [0.0, 3.0], [0.1, 2.6]])
    head = SoftmaxHead(epochs=500).fit(x, ["timer", "timer", None, None])
    p = head.predict(np.array([3.0, 0.0]))
    assert max(p, key=p.get) == "timer" and p["timer"] > 0.5


def test_intents_file_is_balanced():
    rows = [json.loads(line) for line in INTENTS.read_text().splitlines()]
    kinds = [r["kind"] for r in rows]
    assert 200 <= len(rows) <= 240
    assert kinds.count("open") >= 25 and kinds.count("ambiguous") >= 10
    assert {r["split"] for r in rows} == {"dev", "test", "hard_dev", "hard"}
    # the 2026-12-16 hard splits hold boundary cases (conditional, deferred, compound, other device)
    hard = [r for r in rows if r["split"] in ("hard_dev", "hard")]
    assert len(hard) == 104 and sum(r["kind"] == "skill" for r in hard) == 50


def _rows(split: str) -> list[dict]:
    return [json.loads(line) for line in INTENTS.read_text().splitlines()
            if json.loads(line)["split"] == split]


def test_extractor_is_exact_on_dev_split():
    """The rule extractor is tuned on dev only; test-split param_exact is held out."""
    misses = [(r["text"], r["params"], extract_params(r["skill"], r["text"]))
              for r in _rows("dev") if r["kind"] == "skill"
              and not intents.params_match(r["params"], extract_params(r["skill"], r["text"]))]
    assert misses == []


@pytest.mark.parametrize("text,key,leak", [
    ("can you turn on the lights in my room", "room", "bedroom"),
    ("can u make my lights purple", "value", "purple"),
    ("what temperature does the oven need to be for this recipe", "ingredient",
     "oven temperature"),
    ("announce to everyone that the movie is starting", "recipient", "everyone"),
])
def test_extractor_has_no_test_split_special_cases(text, key, leak):
    skill = next(r["skill"] for r in _rows("test") if r["text"] == text)
    assert extract_params(skill, text).get(key) != leak


def test_front_door_is_not_labelled_a_room():
    row = next(r for r in _rows("test") if r["text"] == "lock the front door")
    assert "room" not in row["params"]


def test_params_match_case_insensitive_and_ignores_extra_keys():
    assert intents.params_match({"room": "Kitchen", "value": 68}, {"room": "kitchen.", "value": "68",
                                                              "x": 1})
    assert not intents.params_match({"room": "kitchen"}, {})
    assert not intents.params_match({"room": "kitchen"}, {"room": "porch"})


def test_prefix_keeps_ceil_60_percent_of_words():
    assert intents.prefix("a b c d e") == "a b c"
    assert intents.prefix("next") == "next"


def _res(skill, amb=False, params=None):
    return RouteResult(skill, {}, params or {}, amb, 10.0, 0.001)


def test_score_counts_false_fast_path_and_ambiguity():
    rows = [
        {"kind": "skill", "skill": "timer", "params": {"duration_s": 60}},
        {"kind": "skill", "skill": "recipe", "params": {}},
        {"kind": "open", "skill": None, "params": {}},
        {"kind": "ambiguous", "skill": None, "params": {}},
    ]
    res = [_res("timer", params={"duration_s": 60}), _res(None), _res("timer"),
           _res(None, amb=True)]
    m = intents.score(rows, res)
    assert m["skill_acc"] == 0.5
    assert m["false_fast_path_rate"] == 0.5 and m["ffp_open"] == 1.0
    assert m["ambiguity_detection"] == 1.0
    assert m["param_exact"] == 1.0
    assert m["cost_usd"] == 0.004


def test_p_yes_maps_outcomes_explicitly():
    assert p_yes({"Yes": 0.2, "No": 0.8}) == pytest.approx(0.2)
    assert p_yes({"No": 0.9}) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        p_yes({"maybe": 0.9})


def test_jev_cache_avoids_duplicate_paid_calls(monkeypatch):
    from onmysayso_router import route

    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    calls = []
    qs = [*route.SKILL_QUESTIONS, *route.EXTRA_QUESTIONS]

    def fake_post(url, body, headers=None, timeout=120.0):
        calls.append(body["state"])
        return {"usage": {"cost": 0.0001},
                "answers": {k: {"type": "noul", "noul": 0.1} for k in qs}}

    monkeypatch.setattr(route, "_post", fake_post)
    route.JevRouter.cache.clear()
    a, b = route.JevRouter("raw"), route.JevRouter("head")
    a.answers("next")
    b.answers("next")
    assert len(calls) == 1 and a.spent == pytest.approx(0.0001) and b.spent == 0.0


def test_decide_gap_exactly_equal_is_ambiguous():
    assert decide({"a": 1.0, "b": 0.75}, threshold=0.7, ambiguity_gap=0.25) == (None, True)


def test_decide_has_no_cliff_at_threshold():
    assert decide({"a": 0.70, "b": 0.699}) == (None, True)
    assert decide({"a": 0.70, "b": 0.70}) == (None, True)


def test_decide_wide_margin_below_threshold_runner_up_is_confident():
    assert decide({"a": 0.9, "b": 0.6}) == ("a", False)


@pytest.mark.parametrize("text,body", [
    ("Text Mom, I'm on my way", "I'm on my way"),
    ("Tell Dad: dinner is ready", "dinner is ready"),
    ("Text Mom - running late", "running late"),
])
def test_send_message_body_strips_leading_punctuation(text, body):
    assert extract_params("send_message", text)["body"] == body


@pytest.mark.parametrize("text,action", [
    ("open the front door lock", "open"),
    ("check the front door lock", "query"),
    ("turn off the smart lock", "off"),
    ("dimmer switch in the kitchen off", "off"),
    ("lock the front door", "lock"),
    ("dim the kitchen lights", "dim"),
])
def test_ha_device_action_is_the_verb_not_the_device(text, action):
    assert extract_params("ha_device", text)["action"] == action


@pytest.mark.parametrize("text,secs", [
    ("set a timer for 1 hour and 30 minutes", 5400),
    ("set a timer for twenty five minutes", 1500),
    ("set a timer for twenty-five minutes", 1500),
    ("set a timer for 2 minutes and 30 seconds", 150),
    ("set a timer for 90 seconds", 90),
])
def test_timer_sums_compound_durations(text, secs):
    assert extract_params("timer", text)["duration_s"] == secs


def test_parse_openai_decision_maps_predicates_and_rejects_refusals():
    from onmysayso_router import hosted as h

    d = {"answers": [{"type": "predicate", "name": k, "probability": 0.25} for k in h.QUESTIONS]}
    assert h.parse_openai_decision(d) == {k: 0.25 for k in h.QUESTIONS}
    d["answers"][0] = {"type": "refusal", "name": next(iter(h.QUESTIONS))}
    with pytest.raises(RuntimeError, match="missing"):
        h.parse_openai_decision(d)


def test_parse_gemini_decision_requires_every_noul():
    from onmysayso_router import hosted as h

    d = {"answers": {k: {"type": "noul", "noul": 0.9, "confidence": 0.8} for k in h.QUESTIONS}}
    assert h.parse_gemini_decision(d)["timer"] == 0.9
    del d["answers"]["timer"]
    with pytest.raises(RuntimeError, match="timer"):
        h.parse_gemini_decision(d)


def test_scores_from_struct_matches_small_llm_mapping():
    from onmysayso_router import hosted as h

    out = {"timer": True, "recipe": False, "underspecified": True, "params_json": '{"a": 1}'}
    scores, params, hint = h.scores_from_struct(out)
    assert scores["timer"] == 0.5 and scores["recipe"] == 0.0 and params == {"a": 1} and hint
    assert h.scores_from_struct({"params_json": "not json"})[1] == {}


def test_hosted_budget_blocks_calls_over_cap(monkeypatch):
    from onmysayso_router import hosted as h
    from onmysayso_router.route import SpendCapExceeded

    monkeypatch.setattr(h.Budget, "cap_usd", 0.01)
    monkeypatch.setattr(h.Budget, "spent", 0.0)
    h.Budget.add(h.cost("gpt-6-luna", 100_000, 0))
    with pytest.raises(SpendCapExceeded):
        h.Budget.check()


@pytest.mark.parametrize("scores", [
    {"ha_device": float("nan"), "timer": 0.1},
    {"timer": 0.1, "ha_device": float("nan")},
    {"ha_device": float("inf"), "timer": 0.9},
    {"ha_device": float("-inf"), "timer": 0.9},
])
def test_decide_rejects_non_finite_scores(scores):
    assert decide(scores) == (None, False)


def test_underspecified_hint_applies_in_both_modes():
    from onmysayso_router.route import underspecified_hint

    assert underspecified_hint({"underspecified": 0.7}) is True
    assert underspecified_hint({"underspecified": 0.69}) is False
    assert underspecified_hint(None) is False
    assert underspecified_hint({"underspecified": float("nan")}) is False


def test_head_router_flags_underspecified_fall_through(monkeypatch):
    from onmysayso_router.hosted import DecisionsRouter

    r = DecisionsRouter.__new__(DecisionsRouter)
    r.mode = "head"
    from onmysayso_router.route import SKILLS

    ans = {k: 0.1 for k in [*SKILLS, "open_ended"]} | {"underspecified": 0.9}

    class Head:
        def predict(self, _):
            return {"timer": 0.4, "recipe": 0.1}

    r.head = Head()
    monkeypatch.setattr(r, "answers", lambda t: (ans, 1.0, 0.0), raising=False)
    monkeypatch.setattr(r, "_vec", lambda a: np.zeros(1), raising=False)
    out = r.route("turn it off")
    assert out.skill is None and out.ambiguous


@pytest.mark.parametrize("text,action", [
    ("On the porch, turn off the light", "off"),
    ("on the porch turn on the light", "on"),
    ("in the kitchen, switch off the fan", "off"),
    ("turn the porch light on", "on"),
])
def test_ha_device_multi_word_action_beats_preposition_on(text, action):
    assert extract_params("ha_device", text)["action"] == action


def test_ha_device_preposition_collision_returns_missing_action():
    # "on" here is only a preposition: no real action word, so leave action missing.
    assert "action" not in extract_params("ha_device", "on the porch, the light please")


@pytest.mark.parametrize("text,secs", [
    ("Set a timer for half an hour", 1800),
    ("set a timer for a half hour", 1800),
    ("set a timer for an hour and a half", 5400),
    ("set a timer for 1.5 minutes", 90),
    ("set a timer for 2.5 hours", 9000),
    ("Set a timer for twelve minutes", 720),
    ("set a timer for eleven minutes", 660),
    ("set a timer for nineteen seconds", 19),
    ("Set a timer for fifty seconds", 50),
    ("set a timer for fifty five seconds", 55),
    ("set a timer for an hour", 3600),
    ("set a timer for a minute", 60),
])
def test_timer_durations_cover_common_phrasings(text, secs):
    assert extract_params("timer", text)["duration_s"] == secs


@pytest.mark.parametrize("text,recipient,body", [
    ("Send a text to Mom saying hi", "mom", "hi"),
    ("send a message to Dad saying dinner is ready", "dad", "dinner is ready"),
    ("Send Mom a message saying I'm home", "mom", "I'm home"),
])
def test_send_message_skips_a_text_to(text, recipient, body):
    p = extract_params("send_message", text)
    assert p["recipient"] == recipient and p["body"] == body


def test_garage_door_is_not_also_the_garage_room():
    p = extract_params("ha_device", "open the garage door")
    assert p["device"] == "garage door" and "room" not in p


def test_softmax_head_l2_shrinks_confidence():
    x = np.array([[3.0, 0.0], [2.5, 0.1], [0.0, 3.0], [0.1, 2.6]])
    labels = ["timer", "timer", None, None]
    free = SoftmaxHead(l2=0.0, epochs=500).fit(x, labels).predict(x[0])["timer"]
    shrunk = SoftmaxHead(l2=20.0, epochs=500).fit(x, labels).predict(x[0])["timer"]
    assert shrunk < free - 0.05


def test_openai_choice_client_parses_and_validates(monkeypatch):
    import io
    import urllib.request
    from onmysayso_router.route import OpenAIChoiceClient

    seen = {}

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        seen["auth"] = req.get_header("Authorization")
        seen["body"] = json.loads(req.data.decode("utf-8"))
        seen["timeout"] = timeout
        return _Resp(json.dumps({"choices": [{"message": {"content": '{"choice": "timer_list"}'}}]}).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = OpenAIChoiceClient("http://127.0.0.1:18090/v1/", "qwen-d", api_key="k1", timeout=1.5)
    scores, _, _ = client.choose("ignored", '{"utterance": "timers?"}', "Pick.", {"timer_list": "list", "none": "else"})
    assert seen["url"] == "http://127.0.0.1:18090/v1/chat/completions"
    assert seen["auth"] == "Bearer k1" and seen["timeout"] == 1.5
    assert seen["body"]["model"] == "qwen-d" and seen["body"]["reasoning_effort"] == "off"
    assert scores == {"timer_list": 1.0, "none": 0.0}

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _Resp(
        json.dumps({"choices": [{"message": {"content": '{"choice": "bogus"}'}}]}).encode("utf-8")
    ))
    with pytest.raises(ValueError, match="invalid choice"):
        client.choose("ignored", "s", "i", {"timer_list": "list", "none": "else"})


def test_openai_choice_client_choose_many_one_request(monkeypatch):
    import io
    import urllib.request
    from onmysayso_router.route import OpenAIChoiceClient

    seen = {"calls": 0}

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        seen["calls"] += 1
        seen["body"] = json.loads(req.data.decode("utf-8"))
        return _Resp(json.dumps({
            "choices": [{"message": {"content": '{"change_now": "now", "t0": "yes", "t1": "no"}'}}]
        }).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = OpenAIChoiceClient("http://127.0.0.1:18090/v1", "qwen-d", api_key="k1", timeout=1.5)
    qs = {
        "change_now": ("Now?", {"now": "Yes", "later": "Later", "none": "Unsure"}),
        "t0": ("Include Office Lamp?", {"yes": "Yes", "no": "No", "none": "Unsure"}),
        "t1": ("Include Hall Light?", {"yes": "Yes", "no": "No", "none": "Unsure"}),
    }
    probs, _, _ = client.choose_many("ignored", '{"utterance":"dim office"}', qs)
    assert seen["calls"] == 1
    schema = seen["body"]["response_format"]["json_schema"]["schema"]
    assert set(schema["properties"]) == {"change_now", "t0", "t1"}
    assert probs["change_now"] == {"now": 1.0, "later": 0.0, "none": 0.0}
    assert probs["t0"] == {"yes": 1.0, "no": 0.0, "none": 0.0}
    assert probs["t1"] == {"yes": 0.0, "no": 1.0, "none": 0.0}

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _Resp(
        json.dumps({"choices": [{"message": {"content": '{"change_now": "bogus", "t0": "yes", "t1": "no"}'}}]}).encode("utf-8")
    ))
    with pytest.raises(ValueError, match="invalid choice"):
        client.choose_many("ignored", "s", qs)
