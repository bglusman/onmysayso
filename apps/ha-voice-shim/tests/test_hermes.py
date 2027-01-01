"""The Hermes fall-through: trigger matching, routing, the deadline, the spoken fall back, privacy and the log."""

import time

import pytest
import http.client
import http.server
import json
import threading

from ha_voice_shim.hermes import NOTICE, PRIVATE_NOTICE, HermesBackend, parse_prefixes
from ha_voice_shim.server import chat, hermes_upstream


def llm_says(text):
    calls = []

    def up(body):
        calls.append(body)
        return {"choices": [{"message": {"content": text}}]}
    up.calls = calls
    return up


def hermes_says(text=None, boom=None, delay=0.0, prefixes=("ask hermes",), timeout=1.0):
    seen = []

    def ask(question):
        seen.append(question)
        time.sleep(delay)
        if boom:
            raise boom
        return text

    backend = HermesBackend(ask, prefixes, timeout)
    backend.seen = seen
    return backend


def say(out):
    return out["message"]["content"]


# ------------------------------------------------------------------ matching

@pytest.mark.parametrize("text,expected", [
    ("ask Hermes what is a good name for a cat", "what is a good name for a cat"),
    ("Ask Hermes, what's the weather in Paris?", "what's the weather in Paris?"),
    ("  ASK HERMES: tell me a joke", "tell me a joke"),
    ("ask hermes", None),                       # nothing to ask
    ("ask hermes2 x", None),
    ("ask hermes - hi", "hi"),
    ("ask hermesian people about it", None),    # not the word
    ("please ask hermes about cats", None),     # only a leading trigger counts
    ("what is two plus two", None),
])
def test_match_strips_the_trigger_only_at_the_start(text, expected):
    assert HermesBackend(lambda q: "x").match(text) == expected


def test_the_longest_prefix_wins():
    b = HermesBackend(lambda q: "x", ("ask", "ask hermes"))
    assert b.match("ask hermes the time") == "the time"


def test_a_saturated_pool_fails_at_once_instead_of_queueing():
    gate = threading.Event()
    b = HermesBackend(lambda q: gate.wait(5) and "late", timeout=0.05)
    try:
        for _ in range(4):
            with pytest.raises(TimeoutError):
                b.answer("hang")
        # If the pool queued instead of rejecting, this would block on gate and return "late" or TimeoutError.
        with pytest.raises(Exception, match="busy"):
            b.answer("fifth")
    finally:
        gate.set()


def test_owner_configured_prefixes_and_defaults():
    assert parse_prefixes(None) == parse_prefixes("  ,, ") == ("ask hermes",)
    b = HermesBackend(lambda q: "x", parse_prefixes("Hey Hermes, ask the web"))
    assert b.match("hey hermes who won") == "who won" and b.match("ask the web about owls") == "about owls"
    assert b.match("ask hermes who won") is None  # replaced, not added to


# ------------------------------------------------------------------ routing

def test_triggered_turn_goes_to_hermes_not_the_local_model(make_fast, kit):
    fp = make_fast(kit.FakeRouter(None))
    up, h = llm_says("never"), hermes_says("How about Biscuit?")
    out = chat(kit.user("ask Hermes what's a good name for a cat"), up, "Q", fp, h)
    assert say(out) == "How about Biscuit?" and out["done"] is True
    assert h.seen == ["what's a good name for a cat"] and up.calls == []
    row = kit.rows(fp)[0]
    assert (row["backend"], row["decision"], row["result"], row["hermes_error"]) == ("hermes", "llm", "ok", None)
    assert row["hermes_ms"] >= 0 and row["reply"] == "How about Biscuit?" and row["text"].startswith("ask Hermes")
    assert row["router_used"] == "none"  # a direct turn is not routed


def test_untriggered_turns_never_reach_hermes(make_fast, kit):
    fp = make_fast(kit.FakeRouter(None))
    h = hermes_says("never")
    assert say(chat(kit.user("what is two plus two"), llm_says("Four."), "Q", fp, h)) == "Four."
    assert h.seen == [] and kit.rows(fp)[0]["backend"] == "qwen"


def test_a_request_with_tool_results_is_never_sent_to_hermes(make_fast, kit):
    fp = make_fast(kit.FakeRouter(None))
    h = hermes_says("never")
    body = {"messages": [{"role": "user", "content": "ask Hermes about lights"},
                         {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "x", "arguments": {}}}]},
                         {"role": "tool", "content": "done"}]}
    chat(body, llm_says("ok"), "Q", fp, h)
    assert h.seen == []


def test_without_a_fast_path_hermes_is_not_used(kit):
    h = hermes_says("never")
    assert say(chat(kit.user("ask Hermes hi"), llm_says("local"), "Q", None, h)) == "local" and h.seen == []


def test_skill_turns_log_backend_skill(make_fast, kit):
    fp = make_fast(kit.FakeRouter("timer", params={"duration_s": 60}))
    chat(kit.user("timer for a minute"), llm_says("x"), "Q", fp)
    assert kit.rows(fp)[0]["backend"] == "skill"


# ------------------------------------------------------------------ privacy

@pytest.mark.parametrize("phrase,question", [
    ("ask Hermes about my doctor, keep this private", "about my doctor, keep this private"),
    ("ask Hermes, off the record, tell me a secret", "off the record, tell me a secret"),
    ("keep this private, ask Hermes about my doctor", None),
])
def test_private_and_off_the_record_turns_never_leave_the_house(make_fast, kit, phrase, question):
    fp = make_fast(kit.FakeRouter(None))
    h = hermes_says("never")
    up = llm_says("local answer")
    out = chat(kit.user(phrase), up, "Q", fp, h)
    assert h.seen == []
    assert say(out).startswith(PRIVATE_NOTICE if question else "local answer")
    if question:  # trigger-first: the local model sees the question without the trigger
        assert up.calls[0]["messages"][-1]["content"] == question
        assert kit.rows(fp)[0]["hermes_error"] == "withheld"


def test_a_local_only_install_never_asks_hermes(make_fast, kit):
    fp = make_fast(kit.FakeRouter(None))
    fp.mode = "local"
    h = hermes_says("never")
    out = chat(kit.user("ask Hermes name a cat"), llm_says("Whiskers."), "Q", fp, h)
    assert h.seen == [] and say(out) == f"{PRIVATE_NOTICE} Whiskers."


# ------------------------------------------------------------------ fall back

@pytest.mark.parametrize("make,err", [
    (lambda: hermes_says(boom=ConnectionRefusedError()), "ConnectionRefusedError"),
    (lambda: hermes_says(boom=ValueError("bad json")), "ValueError"),
    (lambda: hermes_says(boom=http.client.IncompleteRead(b"")), "IncompleteRead"),
    (lambda: hermes_says(boom=http.client.BadStatusLine("x")), "BadStatusLine"),
    (lambda: hermes_says("   "), "HermesError"),
    (lambda: hermes_says("late", delay=0.5, timeout=0.05), "TimeoutError"),
])
def test_hermes_failure_falls_back_to_the_local_model_with_a_spoken_notice(make_fast, kit, make, err):
    fp = make_fast(kit.FakeRouter(None))
    up, h = llm_says("Maybe Whiskers."), make()
    out = chat(kit.user("ask Hermes name a cat"), up, "Q", fp, h)
    assert say(out) == f"{NOTICE} Maybe Whiskers."
    sent = up.calls[0]["messages"][-1]["content"]  # the local model sees the question, not the trigger
    assert sent == "name a cat"
    row = kit.rows(fp)[0]
    assert (row["backend"], row["hermes_error"], row["result"]) == ("qwen", err, "ok")
    assert row["hermes_ms"] >= 0


def test_the_deadline_bounds_the_whole_turn(make_fast, kit):
    gate = threading.Event()
    entered = threading.Event()
    returned = threading.Event()

    def slow(_q: str) -> str:
        entered.set()
        gate.wait(5.0)
        returned.set()
        return "late"

    fp = make_fast(kit.FakeRouter(None))
    h = HermesBackend(slow, timeout=0.1)
    t0 = time.monotonic()
    try:
        out = chat(kit.user("ask Hermes anything"), llm_says("local"), "Q", fp, h)
        elapsed = time.monotonic() - t0
        assert entered.is_set(), "Hermes backend was never called"
        assert not returned.is_set(), "turn waited for the blocked Hermes backend"
        assert elapsed < 0.5, f"turn took {elapsed:.2f}s (deadline=0.1s)"
        assert kit.rows(fp)[0]["hermes_error"] == "TimeoutError"
        assert NOTICE in say(out) and "local" in say(out)
    finally:
        gate.set()


def test_fall_back_notice_when_the_local_model_also_fails(make_fast, kit):
    fp = make_fast(kit.FakeRouter(None))

    def up(b):
        raise TimeoutError
    out = chat(kit.user("ask Hermes anything"), up, "Q", fp, hermes_says(boom=OSError()))
    assert NOTICE in say(out)
    assert kit.rows(fp)[0]["result"] == "error"


def test_long_replies_are_cut_for_speech():
    b = HermesBackend(lambda q: "a" * 5000)
    assert len(b.answer("x")) == 1500


# ------------------------------------------------------------------ the HTTP call

class _Fake(http.server.BaseHTTPRequestHandler):
    seen: list = []  # noqa: RUF012 - class-level state of a test double, read by the test
    mode = "ok"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Fake.seen.append((self.path, self.headers.get("Authorization"), body))
        if _Fake.mode == "redirect":
            self.send_response(302)
            self.send_header("Location", "/elsewhere")
            self.end_headers()
            return
        content = {"null": None, "parts": [{"type": "text", "text": "x"}]}.get(_Fake.mode, "Biscuit.")
        out = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture
def hermes_server():
    _Fake.seen, _Fake.mode = [], "ok"
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/p/voice"
    srv.shutdown()


def test_upstream_posts_the_question_with_the_bearer_key(hermes_server):
    assert hermes_upstream(hermes_server, "k-test")("name a cat") == "Biscuit."
    path, auth, body = _Fake.seen[0]
    assert (path, auth) == ("/p/voice/v1/chat/completions", "Bearer k-test")
    assert body == {"model": "voice", "messages": [{"role": "user", "content": "name a cat"}]}


def test_upstream_does_not_follow_a_redirect_with_the_key(hermes_server):
    _Fake.mode = "redirect"
    with pytest.raises(Exception, match="302"):
        hermes_upstream(hermes_server, "k-test")("x")
    assert len(_Fake.seen) == 1  # the redirect target was never contacted


def test_upstream_null_content_is_an_empty_reply_that_falls_back(hermes_server, make_fast, kit):
    _Fake.mode = "null"
    fp = make_fast(kit.FakeRouter(None))
    h = HermesBackend(hermes_upstream(hermes_server, None), timeout=2)
    assert say(chat(kit.user("ask Hermes x"), llm_says("local"), "Q", fp, h)) == f"{NOTICE} local"


def test_the_in_flight_slot_is_released_after_each_call():
    b = HermesBackend(lambda q: "ok", timeout=1.0)
    for _ in range(10):  # more calls than workers: a leaked slot would trip "busy"
        assert b.answer("x") == "ok"
    assert b._inflight == 0
    failing = HermesBackend(lambda q: (_ for _ in ()).throw(OSError("x")), timeout=1.0)
    for _ in range(10):
        with pytest.raises(OSError):
            failing.answer("x")
    assert failing._inflight == 0


def test_a_non_text_reply_falls_back(hermes_server, make_fast, kit):
    _Fake.mode = "parts"
    fp = make_fast(kit.FakeRouter(None))
    h = HermesBackend(hermes_upstream(hermes_server, None), timeout=2)
    assert say(chat(kit.user("ask Hermes x"), llm_says("local"), "Q", fp, h)) == f"{NOTICE} local"


def test_an_unexpected_exception_type_still_falls_back(make_fast, kit):
    fp = make_fast(kit.FakeRouter(None))
    out = chat(kit.user("ask Hermes x"), llm_says("local"), "Q", fp, hermes_says(boom=RuntimeError("odd")))
    assert say(out) == f"{NOTICE} local" and kit.rows(fp)[0]["hermes_error"] == "RuntimeError"
