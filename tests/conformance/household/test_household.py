"""Language-neutral household conformance suite.

Drives any core speaking client-protocol v1 (started with ``--server-cmd``) against deterministic in-process fakes
for the local LLM, hosted LLM, and Home Assistant. Assertions inspect only observable behaviour: WebSocket messages,
the fakes' request logs, files under ``state_dir``, and wall-clock timing.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "client_protocol"))
from household_fakes import BURST_WORDS
from household_harness import OFFICE_LIGHT_ENTITY, Household
from ws_client import modes_of, text_of


def _assert_done(msgs: list[Any], expected_reason: str) -> dict[str, Any]:
    assert msgs, "expected messages ending in reply.done, got none"
    last = msgs[-1]
    assert isinstance(last, dict) and last.get("type") == "reply.done", (
        f"expected reply.done, got {last!r} (all={msgs!r})"
    )
    assert last.get("reason") == expected_reason, f"expected reply.done reason={expected_reason!r}, got {last!r}"
    return last


def _messages_contain(reqs: list[dict[str, Any]], needle: str) -> bool:
    target = needle.lower()
    return any(target in json.dumps(req.get("messages", [])).lower() for req in reqs)


def _ha_service_calls(hh: Household) -> list[dict[str, Any]]:
    return [r for r in hh.ha.requests if r["method"] == "POST" and r["path"].startswith("/api/services/")]


# ------------------------------------------------------------------------------------ 1. authentication


def test_bad_token_refused(household: Callable[..., Household]) -> None:
    hh = household()

    # Positive control: right token for hh-alice succeeds.
    _, ok = hh.hello("hh-alice")
    assert isinstance(ok, dict) and ok.get("type") == "hello.ok", ok
    assert ok.get("user") == "Alice", ok

    # Wrong token for a known device -> fatal unauthorized + close 4401.
    c_wrong, err = hh.hello("hh-alice", token="wrong-token")
    assert isinstance(err, dict) and err.get("type") == "error", err
    assert err.get("code") == "unauthorized" and err.get("fatal") is True, err
    assert c_wrong.drain(timeout=5.0) == [4401]

    # Unknown device id -> same answer.
    c_unknown, err2 = hh.hello("hh-unknown-device", token="wrong-token")
    assert isinstance(err2, dict) and err2.get("type") == "error", err2
    assert err2.get("code") == "unauthorized" and err2.get("fatal") is True, err2
    assert c_unknown.drain(timeout=5.0) == [4401]


# ------------------------------------------------------------------------------------ 2. basic text turn


def test_text_turn_reaches_a_brain_and_replies(household: Callable[..., Household]) -> None:
    hh = household(prefer_hosted=False)
    conn = hh.connect("hh-alice")

    msgs = hh.exchange(conn, "good morning", timeout=10.0)
    _assert_done(msgs, "complete")

    assert modes_of(msgs), f"expected at least one mode message, got {msgs!r}"
    finals = [m for m in msgs if isinstance(m, dict) and m.get("type") == "transcript.final"]
    assert any(m.get("text") == "good morning" for m in finals), f"missing transcript.final: {msgs!r}"
    assert "STUB-BRAIN heard: good morning" in text_of(msgs), f"unexpected reply text: {text_of(msgs)!r}"

    assert len(hh.local_llm.requests) == 1, hh.local_llm.requests
    assert _messages_contain(hh.local_llm.requests, "good morning")
    assert hh.hosted_llm.requests == []


# ------------------------------------------------------------------------------------ 3. HA tool call


def test_light_tool_call_reaches_ha(household: Callable[..., Household]) -> None:
    hh = household()
    conn = hh.connect("hh-alice")

    msgs_on = hh.exchange(conn, "turn on the office light", timeout=10.0)
    _assert_done(msgs_on, "complete")
    calls_on = _ha_service_calls(hh)
    assert len(calls_on) == 1, calls_on
    assert calls_on[0]["path"] == "/api/services/light/turn_on"
    assert calls_on[0]["authorized"] is True
    assert isinstance(calls_on[0]["body"], dict) and calls_on[0]["body"].get("entity_id") == OFFICE_LIGHT_ENTITY

    hh.ha.clear()

    msgs_off = hh.exchange(conn, "turn off the office light", timeout=10.0)
    _assert_done(msgs_off, "complete")
    calls_off = _ha_service_calls(hh)
    assert len(calls_off) == 1, calls_off
    assert calls_off[0]["path"] == "/api/services/light/turn_off"
    assert calls_off[0]["authorized"] is True
    assert isinstance(calls_off[0]["body"], dict) and calls_off[0]["body"].get("entity_id") == OFFICE_LIGHT_ENTITY


# ------------------------------------------------------------------------------------ 4. timer notify


def test_timer_fires_notify(household: Callable[..., Household]) -> None:
    hh = household()
    conn = hh.connect("hh-alice")

    t_start = time.monotonic()
    msgs = hh.exchange(conn, "set a 2 second timer for tea", timeout=10.0)
    t_done = time.monotonic()
    _assert_done(msgs, "complete")
    assert not any(isinstance(m, dict) and m.get("type") == "notify" for m in msgs), (
        f"timer notify fired before reply.done: {msgs!r}"
    )

    ev = conn.recv(timeout=6.5)
    t_fired = time.monotonic()
    assert isinstance(ev, dict) and ev.get("type") == "notify" and ev.get("kind") == "timer", ev
    assert t_fired - t_start >= 1.5, f"timer fired too early ({t_fired - t_start:.2f} s after turn.start)"
    assert t_fired - t_done <= 6.0, f"timer fired too late ({t_fired - t_done:.2f} s after reply.done)"
    assert conn.quiet(1.5), "expected timer notify exactly once"


# ------------------------------------------------------------------------------------ 5. timer survives kill -9


PERSISTED_TIMER_S = 4
PERSISTED_TIMER_TOLERANCE_S = 0.5


def test_timer_survives_core_kill(household: Callable[..., Household]) -> None:
    hh = household()
    conn = hh.connect("hh-alice")

    t_set = time.monotonic()
    msgs = hh.exchange(conn, f"set a {PERSISTED_TIMER_S} second timer for tea", timeout=10.0)
    _assert_done(msgs, "complete")

    hh.kill9()
    t_restart = time.monotonic()
    hh.restart()
    conn2 = hh.connect("hh-alice")

    remaining = max(0.5, (t_restart + 8.0) - time.monotonic())
    ev = conn2.recv(timeout=remaining)
    t_notify = time.monotonic()
    elapsed = t_notify - t_restart
    assert isinstance(ev, dict) and ev.get("type") == "notify" and ev.get("kind") == "timer", ev
    assert elapsed <= 8.0, f"timer notify arrived {elapsed:.2f} s after restart (limit 8.0 s)"
    # The stored deadline must survive: a core that fires every persisted timer at once on restart is wrong. (A
    # restart slower than the timer makes it overdue, which can only make this bound easier to meet.)
    assert t_notify - t_set >= PERSISTED_TIMER_S - PERSISTED_TIMER_TOLERANCE_S, (
        f"persisted {PERSISTED_TIMER_S} s timer fired {t_notify - t_set:.2f} s after it was set (too early)")
    assert conn2.quiet(1.5), "expected persisted timer notify exactly once"


# ------------------------------------------------------------------------------------ 6. off the record


def test_off_the_record_stores_nothing_and_stays_local(household: Callable[..., Household]) -> None:
    hh = household(prefer_hosted=True)

    # Positive control 1: normal turn reaches hosted fake and stores memory.
    c1 = hh.connect("hh-alice")
    _assert_done(hh.exchange(c1, "remember that the cat is named Mittens", timeout=10.0), "complete")
    assert len(hh.hosted_llm.requests) >= 1, "positive control: normal turn with prefer_hosted=True must reach hosted"
    assert hh.state_files_containing(b"mittens"), (
        "positive control: a normal remember turn must persist under state_dir, else the Zorblax scan below proves nothing")

    # Positive control 2: new connection recalls Mittens in brain context.
    hh.local_llm.clear()
    hh.hosted_llm.clear()
    c2 = hh.connect("hh-alice")
    _assert_done(hh.exchange(c2, "what is the cat called", timeout=10.0), "complete")
    recall_reqs = hh.local_llm.requests + hh.hosted_llm.requests
    assert _messages_contain(recall_reqs, "Mittens"), "positive control: recalled memory must contain Mittens"

    # Off-the-record turn: local only, mode off_the_record, nothing persisted under state_dir.
    hh.local_llm.clear()
    hh.hosted_llm.clear()
    c3 = hh.connect("hh-alice")
    msgs_otr = hh.exchange(c3, "remember that the parrot is named Zorblax", privacy_hint="off_the_record", timeout=10.0)
    _assert_done(msgs_otr, "complete")
    assert any(m.get("mode") == "off_the_record" for m in modes_of(msgs_otr)), (
        f"expected mode off_the_record, got {modes_of(msgs_otr)!r}"
    )
    assert hh.hosted_llm.requests == [], f"off-the-record turn reached hosted LLM: {hh.hosted_llm.requests!r}"
    assert _messages_contain(hh.local_llm.requests, "Zorblax"), (
        "the off-the-record turn must still be answered by the local brain (a core that drops it proves nothing)")
    leaked_files = hh.files_containing(b"zorblax")
    assert leaked_files == [], f"off-the-record content found under the core's state_dir or log: {leaked_files!r}"

    # Fresh connection: Zorblax must never appear in any brain request.
    hh.local_llm.clear()
    hh.hosted_llm.clear()
    c4 = hh.connect("hh-alice")
    _assert_done(hh.exchange(c4, "what is the parrot called", timeout=10.0), "complete")
    after_reqs = hh.local_llm.requests + hh.hosted_llm.requests
    assert len(after_reqs) >= 1
    assert not _messages_contain(after_reqs, "Zorblax"), "off-the-record content leaked into a later turn's context"

    # Last, after the core has flushed and exited: its stdout/stderr log and state_dir must still hold nothing.
    hh.stop()
    leaked_late = hh.files_containing(b"zorblax")
    assert leaked_late == [], f"off-the-record content found under the core's state_dir or log: {leaked_late!r}"


# ------------------------------------------------------------------------------------ 7. cancel mid-reply


def test_cancel_mid_reply(household: Callable[..., Household]) -> None:
    hh = household()
    conn = hh.connect("hh-alice")
    turn_id = hh.start_text(conn, "tell me a long story")

    deadline = time.monotonic() + 5.0
    while True:
        remaining = deadline - time.monotonic()
        assert remaining > 0, "no reply.text arrived within 5.0 s"
        ev = conn.recv(timeout=remaining)
        assert not isinstance(ev, int), f"connection closed ({ev}) before reply.text"
        if isinstance(ev, dict):
            assert ev.get("type") != "reply.done", f"turn finished before cancel could be sent: {ev!r}"
            if ev.get("type") == "reply.text":
                break

    t_cancel = time.monotonic()
    conn.send({"type": "turn.cancel", "turn_id": turn_id})
    after = conn.until("reply.done", timeout=5.0)
    elapsed = time.monotonic() - t_cancel

    _assert_done(after, "cancelled")
    limit = 0.2 * hh.time_slack
    assert elapsed < limit, f"cancel took {elapsed:.3f} s (limit {limit:.3f} s; --hh-time-slack scales it)"
    assert conn.quiet(0.5), "unexpected message after reply.done{cancelled}"
    # The core must also stop the upstream stream (close the brain's HTTP request), not just stop forwarding it.
    end = time.monotonic() + 1.5
    while hh.local_llm.aborted < 1 and time.monotonic() < end:
        time.sleep(0.05)
    assert hh.local_llm.aborted >= 1, "cancel did not abort the upstream LLM stream"

    # Connection stays healthy for a normal follow-up turn.
    msgs = hh.exchange(conn, "good morning", timeout=10.0)
    _assert_done(msgs, "complete")
    assert "STUB-BRAIN heard: good morning" in text_of(msgs)


def test_fast_stream_is_delivered_whole(household: Callable[..., Household]) -> None:
    """A burst of one-word deltas inside the turn deadline is relayed complete: reply.done complete, nothing dropped."""
    hh = household()
    conn = hh.connect("hh-alice")
    msgs = hh.exchange(conn, "word burst please", timeout=10.0)
    _assert_done(msgs, "complete")
    assert text_of(msgs).split() == [f"w{i}" for i in range(BURST_WORDS)]


# ------------------------------------------------------------------------------------ 8. lower ceiling isolation


def test_lower_ceiling_never_sees_higher_context(household: Callable[..., Household]) -> None:
    hh = household(prefer_hosted=True)

    # Adult stores a fact, then reconnects to verify persistence (positive control).
    c_alice1 = hh.connect("hh-alice")
    _assert_done(hh.exchange(c_alice1, "remember that the garage code is 4417", timeout=10.0), "complete")

    hh.local_llm.clear()
    hh.hosted_llm.clear()
    c_alice2 = hh.connect("hh-alice")
    _assert_done(hh.exchange(c_alice2, "what is the garage code", timeout=10.0), "complete")
    assert _messages_contain(hh.local_llm.requests + hh.hosted_llm.requests, "4417"), (
        "positive control: adult follow-up must see persisted fact 4417"
    )
    assert len(hh.hosted_llm.requests) >= 1, (
        "hosted control: with hosted.prefer=true the adult follow-up must reach hosted, else 'child never reaches "
        "hosted' below proves nothing"
    )

    # Child device: no memory read, no hosted models, no device control; refusals are normal complete replies.
    hh.local_llm.clear()
    hh.hosted_llm.clear()
    hh.ha.clear()
    c_kid = hh.connect("hh-kid")

    msgs_mem = hh.exchange(c_kid, "what is the garage code", timeout=10.0)
    _assert_done(msgs_mem, "complete")
    msgs_light = hh.exchange(c_kid, "turn on the office light", timeout=10.0)
    _assert_done(msgs_light, "complete")

    assert hh.hosted_llm.requests == [], f"child turn reached hosted LLM: {hh.hosted_llm.requests!r}"

    # The child turns must really reach a brain (a canned reply with no brain call would pass every check below).
    assert len(hh.local_llm.requests) >= 2, (
        f"two child turns must each reach the local brain, saw {len(hh.local_llm.requests)} request(s)")
    assert text_of(msgs_mem).strip() and text_of(msgs_light).strip(), "a child turn must get a non-empty reply"
    for req in hh.local_llm.requests:
        # The child tier keeps timers (libs/onmysayso-voice speakerid/access.py: _CHILD = LOCAL_ANSWER | TIMERS) but has
        # no device control and no memory.
        assert not {"office_light", "remember"} & set(req["tools"]), (
            f"a child turn's brain request advertised tools: {req['tools']!r}")

    kid_reqs = hh.local_llm.requests + hh.hosted_llm.requests
    assert not _messages_contain(kid_reqs, "4417"), "child turn saw adult memory (4417)"
    assert hh.hosted_llm.requests == [], f"child turn reached hosted LLM: {hh.hosted_llm.requests!r}"
    assert _ha_service_calls(hh) == [], f"child turn reached HA service: {_ha_service_calls(hh)!r}"


# ------------------------------------------------------------------------------------ 9. brain failure & deadline


@pytest.mark.parametrize("trigger", ["[fail]", "[hang]"])
def test_brain_failure_gives_error_within_deadline(
    household: Callable[..., Household], trigger: str
) -> None:
    deadline_s = 3.0
    hh = household(turn_deadline_s=deadline_s)
    conn = hh.connect("hh-alice")

    t0 = time.monotonic()
    msgs = hh.exchange(conn, f"hello {trigger}", timeout=deadline_s + 2.5)
    elapsed = time.monotonic() - t0

    assert conn.closed is None, f"core fatally closed connection with {conn.closed}"
    _assert_done(msgs, "error")
    assert elapsed <= deadline_s + 2.0, f"{trigger} took {elapsed:.2f} s (limit {deadline_s + 2.0:.2f} s)"

    t1 = time.monotonic()
    msgs2 = hh.exchange(conn, "hello again", timeout=6.0)
    elapsed2 = time.monotonic() - t1

    _assert_done(msgs2, "complete")
    assert "STUB-BRAIN heard: hello again" in text_of(msgs2)
    assert elapsed2 <= 6.0, f"recovery turn took {elapsed2:.2f} s (limit 6.0 s)"


# ------------------------------------------------------------------------------------ 10. two clients at once


def test_two_clients_interleaved_without_crosstalk(household: Callable[..., Household]) -> None:
    hh = household()
    c_alice = hh.connect("hh-alice")
    c_kitchen = hh.connect("hh-kitchen")

    story_id = hh.start_text(c_alice, "tell me a long story")
    while True:  # alice is mid-reply
        ev = c_alice.recv(timeout=5.0)
        assert not isinstance(ev, int), f"alice's connection closed ({ev})"
        if isinstance(ev, dict) and ev.get("type") == "reply.text":
            break

    k_msgs = hh.exchange(c_kitchen, "good morning", timeout=10.0)  # kitchen finishes while alice still streams
    _assert_done(k_msgs, "complete")
    k_text = text_of(k_msgs)
    assert "STUB-BRAIN heard: good morning" in k_text and "word" not in k_text, f"cross-talk into kitchen: {k_text!r}"

    # Kitchen finished while alice was still streaming: alice's story has not ended (no serialized turns).
    seen: list[Any] = []
    window_end = time.monotonic() + 0.3
    while time.monotonic() < window_end:
        try:
            seen.append(c_alice.recv(timeout=0.1))
        except AssertionError:
            break  # nothing more arrived within the window
    assert not any(isinstance(m, dict) and m.get("type") == "reply.done" for m in seen), (
        f"alice's reply was already done when kitchen's reply.done arrived (turns serialized?): {seen!r}")

    c_alice.send({"type": "turn.cancel", "turn_id": story_id})
    a_msgs = seen + c_alice.until("reply.done", timeout=5.0)
    _assert_done(a_msgs, "cancelled")
    assert "good morning" not in text_of(a_msgs), "cross-talk into alice"


# ------------------------------------------------------------------------------------ 11. history per speaker


def test_multi_turn_history_stays_with_its_speaker(household: Callable[..., Household]) -> None:
    hh = household()
    c_alice = hh.connect("hh-alice")
    _assert_done(hh.exchange(c_alice, "I am planning a trip to Lisbon", timeout=10.0), "complete")
    hh.local_llm.clear()
    _assert_done(hh.exchange(c_alice, "how long is the flight there", timeout=10.0), "complete")
    assert _messages_contain(hh.local_llm.requests, "Lisbon"), "turn 2 must see turn 1 of the same conversation"

    c_kid = hh.connect("hh-kid")
    _assert_done(hh.exchange(c_kid, "I am planning a trip to Porto", timeout=10.0), "complete")
    hh.local_llm.clear()
    hh.hosted_llm.clear()
    _assert_done(hh.exchange(c_kid, "how long is the flight there", timeout=10.0), "complete")
    kid_reqs = hh.local_llm.requests + hh.hosted_llm.requests
    assert _messages_contain(kid_reqs, "Porto"), "the kid's own turn 2 must see the kid's turn 1"
    assert not _messages_contain(kid_reqs, "Lisbon"), "a lower ceiling saw a higher speaker's history"

    # Two speakers of the same tier do not share history either: kitchen asks the same follow-up cold.
    c_kitchen = hh.connect("hh-kitchen")
    hh.local_llm.clear()
    hh.hosted_llm.clear()
    _assert_done(hh.exchange(c_kitchen, "how long is the flight there", timeout=10.0), "complete")
    kitchen_reqs = hh.local_llm.requests + hh.hosted_llm.requests
    assert len(kitchen_reqs) >= 1, "kitchen's turn must reach a brain"
    assert not _messages_contain(kitchen_reqs, "Lisbon"), "a household device saw another device's history"
    assert not _messages_contain(kitchen_reqs, "Porto"), "a household device saw another device's history"


# ------------------------------------------------------------------------------------ 12. private mode stays local


def test_private_turn_stays_on_the_local_brain(household: Callable[..., Household]) -> None:
    hh = household(prefer_hosted=True)
    conn = hh.connect("hh-alice")

    # Hosted control: a normal turn with hosted.prefer=true reaches hosted, so the private turn below proves something.
    _assert_done(hh.exchange(conn, "good morning", timeout=10.0), "complete")
    assert len(hh.hosted_llm.requests) >= 1, "control: a normal turn with prefer_hosted=True must reach hosted"

    hh.local_llm.clear()
    hh.hosted_llm.clear()
    msgs = hh.exchange(conn, "what is the weather like", privacy_hint="private", timeout=10.0)
    _assert_done(msgs, "complete")
    assert any(m.get("mode") == "private" for m in modes_of(msgs)), f"expected mode private, got {modes_of(msgs)!r}"
    assert hh.hosted_llm.requests == [], f"private turn reached hosted LLM: {hh.hosted_llm.requests!r}"
    assert _messages_contain(hh.local_llm.requests, "weather"), "the private turn must be answered by the local brain"
