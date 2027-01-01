"""Routing branch selection, the skill path, and the decision log (router mocked, HA mocked)."""

import json

import pytest
from ha_voice_shim.routelog import FIELDS
from ha_voice_shim.server import UNAVAILABLE, chat
from ha_voice_shim.translate import conversation_id, new_user_text


def llm_says(text):
    calls = []

    def up(body):
        calls.append(body)
        return {"choices": [{"message": {"content": text}}]}
    up.calls = calls
    return up


def msg(out):
    return out["message"]["content"]


# ------------------------------------------------------------------ branch selection

def test_confident_timer_skill_answers_without_the_llm(make_fast, kit):
    FakeRouter, rows, user = kit.FakeRouter, kit.rows, kit.user
    fp = make_fast(FakeRouter("timer", params={"duration_s": 300}))
    up = llm_says("never")
    out = chat(user("set a timer for five minutes"), up, "Qwen", fp)
    assert "Timer set for 5 minutes" in msg(out) and up.calls == []
    row = rows(fp)[0]
    assert (row["decision"], row["skill"], row["result"], row["hosted_won"]) == ("skill", "timer", "ok", True)


def test_timer_reply_is_honest_when_nothing_can_announce_it(make_fast, kit):
    FakeRouter, user = kit.FakeRouter, kit.user
    fp = make_fast(FakeRouter("timer", params={"duration_s": 60}))
    reply = msg(chat(user("timer for a minute"), llm_says("x"), "Q", fp))
    assert "I'll note it, but nothing is set up to announce it." in reply


def test_no_skill_falls_through_to_the_llm(make_fast, kit):
    FakeRouter, rows, user = kit.FakeRouter, kit.rows, kit.user
    fp = make_fast(FakeRouter(None, scores={"timer": 0.2, "recipe": 0.1}))
    up = llm_says("Paris.")
    out = chat(user("what is the capital of France"), up, "Qwen", fp)
    assert msg(out) == "Paris." and len(up.calls) == 1
    row = rows(fp)[0]
    assert (row["decision"], row["skill"], row["top_skill"], row["top_score"]) == ("llm", None, "timer", 0.2)
    assert row["llm_ms"] is not None and row["skill_ms"] is None


def test_ambiguous_goes_to_the_llm_and_is_logged_as_ambiguous(make_fast, kit):
    FakeRouter, rows, user = kit.FakeRouter, kit.rows, kit.user
    fp = make_fast(FakeRouter(None, scores={"timer": 0.7, "ha_device": 0.65}, ambiguous=True))
    up = llm_says("Which one?")
    chat(user("make it warmer"), up, "Q", fp)
    assert len(up.calls) == 1
    assert rows(fp)[0]["decision"] == "ambiguous" and rows(fp)[0]["ambiguous"] is True


def test_follow_up_with_tool_results_is_never_routed(make_fast, kit):
    FakeRouter, rows = kit.FakeRouter, kit.rows
    router = FakeRouter("timer", params={"duration_s": 60})
    fp = make_fast(router)
    body = {"messages": [{"role": "user", "content": "it's dark in the office"},
                         {"role": "assistant", "content": "", "tool_calls": [
                             {"function": {"name": "intent__HassTurnOn", "arguments": {"area": "office"}}}]},
                         {"role": "tool", "content": "ok"}]}
    up = llm_says("Done, light is on.")
    out = chat(body, up, "Q", fp)
    assert msg(out) == "Done, light is on." and router.calls == [] and rows(fp) == []


def test_router_failure_costs_nothing_the_llm_answers(make_fast, kit):
    FakeRouter, rows, user = kit.FakeRouter, kit.rows, kit.user
    fp = make_fast(FakeRouter("timer", boom=RuntimeError("jev down")))
    up = llm_says("Hello.")
    assert msg(chat(user("hello"), up, "Q", fp)) == "Hello."
    row = rows(fp)[0]
    assert row["router_used"] == "none" and "RuntimeError" in row["router_reason"] and row["decision"] == "llm"


def test_router_not_ready_goes_to_the_llm(make_fast, kit):
    rows, user = kit.rows, kit.user
    fp = make_fast(router=None)
    assert msg(chat(user("hello"), llm_says("Hi."), "Q", fp)) == "Hi."
    assert "not ready" in rows(fp)[0]["router_reason"]


def test_without_a_fast_path_the_shim_is_unchanged(kit):
    user = kit.user
    up = llm_says("Hi.")
    assert msg(chat(user("set a timer for 5 minutes"), up, "Q")) == "Hi." and len(up.calls) == 1


def test_llm_failure_is_logged_as_an_error(make_fast, kit):
    FakeRouter, rows, user = kit.FakeRouter, kit.rows, kit.user
    fp = make_fast(FakeRouter(None))

    def up(b):
        raise TimeoutError
    out = chat(user("tell me a story"), up, "Q", fp)
    assert msg(out) == UNAVAILABLE
    assert (rows(fp)[0]["result"], rows(fp)[0]["error"]) == ("error", "TimeoutError")


# ------------------------------------------------------------------ privacy

def test_private_phrase_routes_locally_and_off_the_record_is_not_stored(make_fast, kit):
    FakeRouter, rows, user = kit.FakeRouter, kit.rows, kit.user
    router = FakeRouter(None)
    fp = make_fast(router)
    chat(user("keep this private, what is my blood pressure"), llm_says("x"), "Q", fp)
    chat(user("off the record, tell me a secret"), llm_says("secret reply"), "Q", fp)
    chat(user("what is two plus two"), llm_says("Four."), "Q", fp)
    assert [p for _, p in router.calls] == [True, True, False]
    r = rows(fp)
    assert r[0]["text"] and r[0]["privacy_mode"] == "private" and r[0]["router_used"] == "local"
    assert r[1]["text"] is None and r[1]["reply"] is None and r[1]["privacy_mode"] == "off_the_record"
    assert r[2]["privacy_mode"] == "normal" and r[2]["hosted_won"] is True


# ------------------------------------------------------------------ the log

def test_log_line_has_exactly_the_documented_fields_and_owner_only_mode(make_fast, kit):
    FakeRouter, user = kit.FakeRouter, kit.user
    fp = make_fast(FakeRouter("timer", params={"duration_s": 60}))
    chat(user("timer for a minute"), llm_says("x"), "Q", fp)
    line = fp.log_path.read_text().splitlines()[0]
    row = json.loads(line)
    assert tuple(row) == FIELDS
    assert row["text"] == "timer for a minute" and row["router_mode"] == "hedged" and row["turn"] == 1
    assert row["ts"].endswith("+00:00") and row["conversation_id"].startswith("c")
    for k in ("route_ms", "skill_ms", "total_ms"):
        assert isinstance(row[k], float)
    assert row["runner_up"] == "ha_device" and row["top_score"] == 0.96
    assert oct(fp.log_path.stat().st_mode & 0o777) == "0o600"


def test_conversation_id_is_stable_across_turns_and_turn_counts_users(kit):
    a = [{"role": "system", "content": "s1"}, {"role": "user", "content": "hi"}]
    b = [{"role": "system", "content": "s2"}, {"role": "user", "content": "hi"},
         {"role": "assistant", "content": "hello"}, {"role": "user", "content": "and now"}]
    assert conversation_id(a) == conversation_id(b)
    assert new_user_text(b) == "and now" and new_user_text(b[:3]) is None


def test_a_log_write_failure_never_breaks_the_turn(make_fast, tmp_path, kit):
    FakeRouter, user = kit.FakeRouter, kit.user
    fp = make_fast(FakeRouter(None))
    fp.log.path = tmp_path / "file" / "route.jsonl"
    (tmp_path / "file").write_text("not a dir")
    assert msg(chat(user("hi"), llm_says("Hi."), "Q", fp)) == "Hi."


# ------------------------------------------------------------------ the skill path

def test_weather_skill_reads_ha_and_speaks_it(make_fast, kit):
    FakeRouter, rows, user = kit.FakeRouter, kit.rows, kit.user
    fp = make_fast(FakeRouter("fact_lookup", params={"type": "weather"}))
    up = llm_says("never")
    out = chat(user("what's the weather"), up, "Q", fp)
    assert msg(out) == "It's sunny and 71 degrees Fahrenheit outside." and up.calls == []
    assert rows(fp)[0]["skill"] == "weather"


def test_time_skill(make_fast, kit):
    FakeRouter, rows, user = kit.FakeRouter, kit.rows, kit.user
    fp = make_fast(FakeRouter("fact_lookup", params={}))
    out = chat(user("what time is it"), llm_says("never"), "Q", fp)
    assert msg(out).startswith("It's ") and rows(fp)[0]["skill"] == "time"


def test_indoor_temperature_is_not_answered_with_the_outdoor_weather(make_fast, kit):
    FakeRouter, rows, user = kit.FakeRouter, kit.rows, kit.user
    fp = make_fast(FakeRouter("fact_lookup", params={"type": "weather"}))
    up = llm_says("It is 70 in the living room.")
    out = chat(user("what's the temperature in the living room"), up, "Q", fp)
    assert msg(out) == "It is 70 in the living room." and len(up.calls) == 1
    row = rows(fp)[0]
    assert row["decision"] == "llm" and "not outside" in row["skill_declined"]


def test_ha_down_is_an_honest_error_not_a_stub(make_fast, kit):
    FakeHA, FakeRouter, rows, user = kit.FakeHA, kit.FakeRouter, kit.rows, kit.user
    fp = make_fast(FakeRouter("fact_lookup", params={"type": "weather"}), ha_=FakeHA(down=True))
    out = chat(user("what's the weather"), llm_says("x"), "Q", fp)
    assert "couldn't reach Home Assistant" in msg(out) and "stub" not in msg(out)
    assert (rows(fp)[0]["decision"], rows(fp)[0]["result"]) == ("skill", "error")


def test_timer_without_a_duration_asks_how_long(make_fast, kit):
    FakeRouter, user = kit.FakeRouter, kit.user
    fp = make_fast(FakeRouter("timer", params={}))
    assert msg(chat(user("set a timer"), llm_says("x"), "Q", fp)) .startswith("How long should the timer be?")


@pytest.mark.parametrize("skill", ["recipe", "calendar", "send_message"])
def test_skills_the_shim_does_not_run_go_to_the_llm(make_fast, skill, kit):
    FakeRouter, rows, user = kit.FakeRouter, kit.rows, kit.user
    fp = make_fast(FakeRouter(skill, scores={skill: 0.95}))
    up = llm_says("LLM answer")
    assert msg(chat(user("next step"), up, "Q", fp)) == "LLM answer"
    assert rows(fp)[0]["decision"] == "llm" and "no shim skill" in rows(fp)[0]["skill_declined"]


def test_a_private_turn_never_calls_the_real_hedged_routers_hosted_arm(kit, make_fast):
    from onmysayso_router.hedged import HedgedRouter
    from onmysayso_router.route import RouteResult

    class Hosted:
        name = "hosted"

        def route(self, text):
            raise AssertionError("hosted router must not see a private turn")

    class Local:
        name = "local"

        def route(self, text):
            return RouteResult(None, {"timer": 0.1}, {}, False, 1.0)
    fp = make_fast(HedgedRouter("hedged", Hosted(), Local(), 1.0))
    chat = __import__("ha_voice_shim.server", fromlist=["chat"]).chat
    up = lambda b: {"choices": [{"message": {"content": "ok"}}]}
    chat(kit.user("keep this private, what is my pin"), up, "Q", fp)
    chat(kit.user("off the record, my secret"), up, "Q", fp)
    rows = kit.rows(fp)
    assert [r["router_used"] for r in rows] == ["local", "local"] and not any(r["hosted_won"] for r in rows)


# ------------------------------------------------------------------ gemini-choice router (hosted mocked)

class SlowOrBoomHosted:
    name = "mock-choice"

    def __init__(self, result=None, delay=0.0, boom=None):
        self.result, self.delay, self.boom, self.calls = result, delay, boom, []

    def route(self, text):
        import time
        self.calls.append(text)
        time.sleep(self.delay)
        if self.boom:
            raise self.boom
        return self.result


class LocalMock:
    """A bare local router: returns a RouteResult (HedgedRouter's FakeRouter returns Routed, a different layer)."""
    name = "local-mock"

    def __init__(self):
        self.calls = []

    def route(self, text):
        from onmysayso_router.route import RouteResult
        self.calls.append(text)
        return RouteResult(None, {"time": 0.1}, {}, False, 2.0)


def _choice_fast(make_fast, hosted, local, timeout=0.05):
    from onmysayso_router.hedged import ChoiceRouter
    fp = make_fast(ChoiceRouter(hosted, local, timeout))
    fp.mode = "gemini-choice"
    return fp


def _result(skill, params=None):
    from onmysayso_router.route import RouteResult
    return RouteResult(skill, {"time": 0.95, "none": 0.01}, params or {}, False, 5.0)


def test_choice_router_hit_runs_the_skill_and_logs_gemini_choice(make_fast, kit):
    hosted = SlowOrBoomHosted(_result("timer", {"duration_s": 300}))
    fp = _choice_fast(make_fast, hosted, LocalMock())
    up = llm_says("never")
    out = chat(kit.user("set a timer for five minutes"), up, "Q", fp)
    assert up.calls == [] and msg(out)
    row = kit.rows(fp)[0]
    assert (row["router_used"], row["router_mode"], row["decision"], row["hosted_won"]) == (
        "gemini-choice", "gemini-choice", "skill", True)


def test_choice_router_timeout_falls_through_to_the_llm(make_fast, kit):
    hosted = SlowOrBoomHosted(_result("time"), delay=0.5)
    fp = _choice_fast(make_fast, hosted, LocalMock())
    up = llm_says("It is late.")
    assert msg(chat(kit.user("what time is it"), up, "Q", fp)) == "It is late."
    row = kit.rows(fp)[0]
    assert len(up.calls) == 1 and row["decision"] == "llm" and row["router_used"] == "none"
    assert "timeout" in row["router_reason"].lower() and row["skill"] is None


def test_choice_router_error_falls_through_to_the_llm(make_fast, kit):
    fp = _choice_fast(make_fast, SlowOrBoomHosted(boom=RuntimeError("go down")), LocalMock())
    up = llm_says("Hi.")
    assert msg(chat(kit.user("hello"), up, "Q", fp)) == "Hi."
    row = kit.rows(fp)[0]
    assert row["router_used"] == "none" and "RuntimeError" in row["router_reason"] and row["decision"] == "llm"


def test_choice_router_private_turns_never_reach_hosted(make_fast, kit):
    hosted = SlowOrBoomHosted(_result("time"))
    local = LocalMock()
    fp = _choice_fast(make_fast, hosted, local)
    chat(kit.user("keep this private, what is my blood pressure"), llm_says("x"), "Q", fp)
    chat(kit.user("off the record, tell me a secret"), llm_says("y"), "Q", fp)
    assert hosted.calls == [] and len(local.calls) == 2
    assert [r["router_used"] for r in kit.rows(fp)] == ["local", "local"]


def test_choice_router_private_without_local_goes_straight_to_the_llm(make_fast, kit):
    hosted = SlowOrBoomHosted(_result("time"))
    fp = _choice_fast(make_fast, hosted, None)
    up = llm_says("ok")
    assert msg(chat(kit.user("keep this private, hi"), up, "Q", fp)) == "ok"
    row = kit.rows(fp)[0]
    assert hosted.calls == [] and row["router_used"] == "none" and len(up.calls) == 1


def test_begin_uses_captured_router_if_cleared_mid_turn(make_fast, kit):
    router = kit.FakeRouter("timer", params={"duration_s": 60})
    fp = make_fast(router)
    orig_cls = type(fp)

    class _RacyFastPath(orig_cls):
        @property
        def router(self):
            self._reads += 1
            return self._r if self._reads <= 2 else None  # read 1: _maybe_retry_router; read 2: r = self.router; read 3: cleared

        @router.setter
        def router(self, value):
            self._r = value

    fp.__class__ = _RacyFastPath
    fp._r = router
    fp._reads = 0
    turn = fp.begin("set a timer for one minute", kit.user("set a timer for one minute")["messages"])
    assert turn.reply is not None and "Timer set for 1 minute" in turn.reply
    assert "router error" not in turn.row.get("router_reason", "")
