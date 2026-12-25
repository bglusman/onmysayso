"""Persistent timers, announcements and the LLM's timer tools. Home Assistant is always a fake: nothing real is called."""

import json
import logging
import sqlite3

import pytest
from onmysayso_tools.ha import AllowlistError, HaClient, HaError, check_announce

from ha_voice_shim.server import chat
from ha_voice_shim.skills import SKILL_PHRASES, TIMER_TOOLS
from ha_voice_shim.timers import NOT_CONNECTED, NOTHING_SET_UP, AnnounceConfig, Announcer, TimerScheduler, announcement

PHONE = AnnounceConfig(notify="notify.mobile_app_example_phone")
BOTH = AnnounceConfig(notify="notify.mobile_app_example_phone", tts_engine="tts.example_engine",
                      media_player="media_player.example_speaker")


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def sched(tmp_path, ha, cfg=PHONE, clock=None, name="t.sqlite"):
    return TimerScheduler(tmp_path / name, Announcer(ha, cfg) if cfg.configured else None, cfg, clock=clock or Clock())


def sent(ha):
    return [(p, b) for _, p, b in ha.sent]


# ------------------------------------------------------------------ firing, announcing
def test_timer_fires_once_when_due_and_announces_on_the_phone(tmp_path, ha):
    clk = Clock()
    s = sched(tmp_path, ha, clock=clk)
    s.set(300, "pasta")
    assert s.tick() == 0 and sent(ha) == []
    clk.t += 300
    assert s.tick() == 1
    assert sent(ha) == [("/api/services/notify/mobile_app_example_phone", {"message": "Your pasta timer is done."})]
    assert s.tick() == 0 and len(ha.sent) == 1  # never twice


def test_both_targets_get_the_same_short_text(tmp_path, ha):
    clk = Clock()
    s = sched(tmp_path, ha, BOTH, clk)
    s.set(10)
    clk.t += 10
    s.tick()
    assert sent(ha) == [
        ("/api/services/notify/mobile_app_example_phone", {"message": "Your 10 seconds timer is done."}),
        ("/api/services/tts/speak", {"entity_id": "tts.example_engine", "media_player_entity_id": "media_player.example_speaker",
                                     "message": "Your 10 seconds timer is done."})]


def test_dry_run_sends_nothing(tmp_path, kit):
    ha = kit.FakeHA(dry_run=True)
    clk = Clock()
    s = sched(tmp_path, ha, BOTH, clk)
    s.set(5)
    clk.t += 5
    s.tick()
    assert ha.sent == [] and len(ha.calls) == 2 and all(c["dry_run"] for c in ha.calls)


def test_one_failing_target_does_not_stop_the_other_and_a_timer_still_fires_once(tmp_path, kit):
    class Flaky(kit.FakeHA):
        def _req(self, method, path, body=None):
            if "notify" in path:
                from onmysayso_tools.ha import HaError
                raise HaError("phone service down")
            return super()._req(method, path, body)
    ha = Flaky()
    clk = Clock()
    s = sched(tmp_path, ha, BOTH, clk)
    s.set(5)
    clk.t += 5
    assert s.tick() == 1 and [p for p, _ in sent(ha)] == ["/api/services/tts/speak"]
    assert s.tick() == 0


def test_announcer_failure_is_logged_and_the_loop_survives(tmp_path, caplog):
    clk = Clock()

    def boom(text):
        raise RuntimeError("x")
    s = TimerScheduler(tmp_path / "t.sqlite", boom, PHONE, clock=clk)
    s.set(1)
    clk.t += 1
    with caplog.at_level(logging.ERROR, logger="ha_voice_shim"):
        assert s.tick() == 1
    assert "timer announcement failed" in caplog.text and s.tick() == 0


# ------------------------------------------------------------------ restart and the double-fire guard
def test_timers_survive_a_restart_and_overdue_ones_fire_once_marked_late(tmp_path, ha):
    clk = Clock()
    a = sched(tmp_path, ha, clock=clk)
    a.set(60, "tea")
    a.set(7200, "roast")
    a._db.close()  # the service goes down
    clk.t += 600
    b = sched(tmp_path, ha, clock=clk)  # the service comes back
    assert b.remaining() == [("tea", 0), ("roast", 6600)]
    assert b.tick(late=True) == 1
    assert sent(ha) == [("/api/services/notify/mobile_app_example_phone", {"message": "Your tea timer is done (late)."})]
    c = sched(tmp_path, ha, clock=clk)  # a second restart must not repeat it
    assert c.tick(late=True) == 0 and len(ha.sent) == 1 and c.remaining()[0][0] == "roast"


def test_start_runs_the_catch_up_before_the_loop(tmp_path, ha):
    clk = Clock()
    a = sched(tmp_path, ha, clock=clk)
    a.set(5, "eggs")
    clk.t += 99
    b = sched(tmp_path, ha, clock=clk)
    b.start()
    try:
        assert sent(ha)[0][1]["message"] == "Your eggs timer is done (late)."
    finally:
        b.stop()
    assert len(ha.sent) == 1


def test_two_schedulers_on_one_file_never_both_fire_a_timer(tmp_path, ha):
    """Both read the due list before either claims: only the conditional UPDATE can stop the second announcement."""
    clk = Clock()
    a, b = sched(tmp_path, ha, clock=clk), sched(tmp_path, ha, clock=clk)
    a.set(5, "x")
    clk.t += 5
    stale = b._due(b._db)
    assert stale  # b saw it as due
    assert a.tick() == 1
    b._due = lambda db: stale if db is b._db else []
    assert b.tick() == 0 and len(ha.sent) == 1


def test_a_timer_cancelled_after_the_due_list_was_read_does_not_fire(tmp_path, ha):
    clk = Clock()
    s = sched(tmp_path, ha, clock=clk)
    s.set(5, "x")
    clk.t += 5
    stale = s._due(s._db)
    assert s.cancel_all() == 1
    s._due = lambda db: stale if db is s._db else []
    assert s.tick() == 0 and ha.sent == []


def test_a_cancelled_timer_never_fires(tmp_path, ha):
    clk = Clock()
    s = sched(tmp_path, ha, clock=clk)
    s.set(5, "pasta")
    s.set(5, "rice")
    assert s.cancel_label("the pasta") == 0 and s.cancel_label("pasta timer") == 1
    clk.t += 5
    assert s.tick() == 1 and sent(ha)[0][1]["message"] == "Your rice timer is done."
    s.set(5)
    assert s.cancel_all() == 1 and s.pending == 0


def test_cancel_by_spoken_duration_matches_an_unlabelled_timer(tmp_path, ha):
    s = sched(tmp_path, ha)
    s.set(600)
    assert s.cancel_label("ten minutes") == 1


def test_background_loop_fires_a_timer_with_a_real_short_wait(tmp_path, ha):
    import time
    s = TimerScheduler(tmp_path / "t.sqlite", Announcer(ha, PHONE), PHONE)
    s.start()
    try:
        s.set(1, "blink")
        deadline = time.time() + 5
        while not ha.sent and time.time() < deadline:
            time.sleep(0.05)
    finally:
        s.stop()
    assert len(ha.sent) == 1


# ------------------------------------------------------------------ privacy
def test_off_the_record_timer_persists_no_label(tmp_path, ha):
    clk = Clock()
    s = sched(tmp_path, ha, clock=clk)
    s.set(300, "surprise party for dad", no_store=True)
    assert sqlite3.connect(tmp_path / "t.sqlite").execute("SELECT label FROM timers").fetchall() == [("",)]
    clk.t += 300
    s.tick()
    assert sent(ha)[0][1]["message"] == "Your timer is done."


@pytest.mark.parametrize("phrase", ["off the record, ", "keep this private, "])
def test_private_and_off_the_record_skill_timers_write_no_row_to_the_file(make_fast, kit, tmp_path, phrase):
    clk = Clock()
    fp = make_fast(kit.FakeRouter("timer", params={"duration_s": 60}), announce=PHONE, clock=clk)
    chat(kit.user(phrase + "set a timer for a minute"), lambda b: {}, "Q", fp)
    assert fp.timers._db.execute("SELECT COUNT(*) FROM timers").fetchone()[0] == 0  # nothing on disk
    assert sqlite3.connect(tmp_path / "timers.sqlite").execute("SELECT COUNT(*) FROM timers").fetchone()[0] == 0
    assert fp.timers.remaining() == [("1 minute" if phrase.startswith("keep") else "1 minute", 60)]  # but it runs
    clk.t += 60
    assert fp.timers.tick() == 1 and len(fp.skills.ha.sent) == 1  # and still announces, once


def test_off_the_record_skill_timer_announces_without_a_label(make_fast, kit):
    clk = Clock()
    fp = make_fast(kit.FakeRouter("timer", params={"duration_s": 60}), announce=PHONE, clock=clk)
    chat(kit.user("off the record, set a timer for a minute"), lambda b: {}, "Q", fp)
    clk.t += 60
    fp.timers.tick()
    assert fp.skills.ha.sent[0][2]["message"] == "Your timer is done."


def test_a_normal_skill_timer_is_written_to_the_file(make_fast, kit):
    fp = make_fast(kit.FakeRouter("timer", params={"duration_s": 60}), announce=PHONE)
    chat(kit.user("set a timer for a minute"), lambda b: {}, "Q", fp)
    assert [r[0] for r in fp.timers._db.execute("SELECT label FROM timers")] == ["1 minute"]


def test_cancel_reaches_in_memory_and_file_timers(tmp_path, ha):
    s = sched(tmp_path, ha)
    s.set(60, ephemeral=True)
    s.set(120)
    assert s.pending == 2 and s.cancel_label("one minute") == 1 and s.cancel_all() == 1 and s.pending == 0


# ------------------------------------------------------------------ the replies are honest about announcing
def test_reply_names_how_it_will_announce(make_fast, kit):
    fp = make_fast(kit.FakeRouter("timer", params={"duration_s": 300}), announce=BOTH)
    reply = chat(kit.user("set a timer for five minutes"), lambda b: {}, "Q", fp)["message"]["content"]
    assert reply == "Timer set for 5 minutes. I'll send it to your phone and say it on the speaker when it's done."


def test_reply_with_no_target_says_nothing_is_set_up(make_fast, kit):
    fp = make_fast(kit.FakeRouter("timer", params={"duration_s": 300}))
    reply = chat(kit.user("set a timer for five minutes"), lambda b: {}, "Q", fp)["message"]["content"]
    assert reply == f"Timer set for 5 minutes. {NOTHING_SET_UP}"


@pytest.mark.parametrize("dry,token", [(True, "t"), (False, None)])
def test_reply_and_prompt_do_not_promise_a_send_when_ha_cannot_deliver(make_fast, kit, dry, token):
    ha = kit.FakeHA(dry_run=dry)
    ha.token = token
    fp = make_fast(kit.FakeRouter("timer", params={"duration_s": 300}), ha_=ha, announce=PHONE)
    fp.timers.can_deliver = ha.has_token and not ha.dry_run  # what build_fastpath computes
    reply = chat(kit.user("set a timer for five minutes"), lambda b: {}, "Q", fp)["message"]["content"]
    assert reply == f"Timer set for 5 minutes. {NOT_CONNECTED}"
    up = llm_calls({"content": "x"})
    fp2 = make_fast(kit.FakeRouter(None, scores={"timer": 0.1}), ha_=ha, announce=PHONE)
    fp2.timers.can_deliver = False
    chat(kit.user("what can you do?"), up, "Q", fp2)
    system = up.seen[0]["messages"][0]["content"]
    assert "so nothing is sent" in system and "announced by" not in system


def test_startup_sets_can_deliver_from_the_ha_client(tmp_path, kit, caplog, monkeypatch):
    """Dry-run, tokenless, and both: nothing can be sent, so can_deliver is False; a real client with a token is True."""
    import onmysayso_router.factory as fac

    from ha_voice_shim import fastpath
    monkeypatch.setattr(fac, "make_hosted_router", lambda: kit.FakeRouter())
    monkeypatch.setattr(fac, "make_local_router", lambda *a, **k: type("L", (), {"route": lambda s, t: None})())
    monkeypatch.setenv("SHIM_ANNOUNCE_NOTIFY", "notify.mobile_app_example_phone")
    with caplog.at_level(logging.WARNING, logger="ha_voice_shim"):
        fp = fastpath.build_fastpath("hedged", timeout=1.5, omlx_base="http://x", model="Q", log_path=tmp_path / "r.jsonl",
                                     ha=kit.FakeHA(dry_run=True), memory_db=tmp_path / "m.sqlite")
    assert fp.skills.timers.can_deliver is False and "nothing will be sent" in caplog.text
    fp.skills.timers.stop()
    for name, client, want in (("tokenless", kit.FakeHA(), False), ("both", kit.FakeHA(dry_run=True), False),
                               ("real", kit.FakeHA(), True)):
        if name != "real":
            client.token = None
        fp = fastpath.build_fastpath("hedged", timeout=1.5, omlx_base="http://x", model="Q", log_path=tmp_path / f"{name}.jsonl",
                                     ha=client, memory_db=tmp_path / "m.sqlite", timer_db=tmp_path / f"{name}.sqlite")
        assert fp.skills.timers.can_deliver is want, name
        fp.skills.timers.stop()


def test_loop_survives_a_failing_next_wait_and_keeps_firing(tmp_path, ha, caplog):
    import time
    s = TimerScheduler(tmp_path / "t.sqlite", Announcer(ha, PHONE), PHONE)
    real, calls = s._next_wait, []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        return min(real(), 0.05)
    s._next_wait = flaky
    with caplog.at_level(logging.ERROR, logger="ha_voice_shim"):
        s.start()
        s._wake.set()
        try:
            s.set(1, "blink")
            deadline = time.time() + 5
            while not ha.sent and time.time() < deadline:
                s._wake.set()
                time.sleep(0.05)
        finally:
            s.stop()
    assert "timer loop error: OperationalError" in caplog.text and len(ha.sent) == 1


def test_loop_fires_an_in_memory_timer_by_its_own_deadline(tmp_path, ha):
    """A private or off-the-record timer is only in the memory store: _next_wait must look there, or the loop sleeps
    MAX_WAIT_S (30 s) past it and this one-second timer is not announced inside the 5 s limit."""
    import time
    s = TimerScheduler(tmp_path / "t.sqlite", Announcer(ha, PHONE), PHONE)
    s.start()
    try:
        s.set(1, ephemeral=True, no_store=True)
        deadline = time.time() + 5
        while not ha.sent and time.time() < deadline:
            time.sleep(0.05)
    finally:
        s.stop()
    assert [b["message"] for _, _, b in ha.sent] == ["Your timer is done."]
    assert sqlite3.connect(tmp_path / "t.sqlite").execute("SELECT COUNT(*) FROM timers").fetchone()[0] == 0


@pytest.mark.parametrize("why", ["no_announcer", "cannot_deliver"])
def test_catch_up_leaves_overdue_timers_pending_when_nothing_can_be_announced(tmp_path, ha, why):
    clk = Clock()
    a = sched(tmp_path, ha, clock=clk)
    a.set(60, "tea")
    a._db.close()
    clk.t += 600
    cfg = AnnounceConfig() if why == "no_announcer" else PHONE
    b = TimerScheduler(tmp_path / "t.sqlite", Announcer(ha, cfg) if cfg.configured else None, cfg, clock=clk,
                       can_deliver=why != "cannot_deliver")
    b.start()
    b.stop()
    assert ha.sent == [] and b.remaining() == [] and b.pending == 1  # not fired, not shown, still pending
    c = sched(tmp_path, ha, clock=clk)  # later: a target is configured and the shim restarts
    assert c.tick(late=True) == 1 and sent(ha)[0][1]["message"] == "Your tea timer is done (late)."


def _held(tmp_path, ha):
    """A scheduler with nothing able to announce, holding one file timer that came due before it started."""
    from ha_voice_shim.timers import MAX_WAIT_S
    clk = Clock()
    a = sched(tmp_path, ha, clock=clk)
    a.set(60, "tea")
    a._db.close()
    clk.t += 600
    b = TimerScheduler(tmp_path / "t.sqlite", None, AnnounceConfig(), clock=clk)
    b._started = clk.t
    return b, clk, MAX_WAIT_S


def test_held_timers_do_not_make_the_loop_spin(tmp_path, ha):
    """Without the floor, _next_wait returns its 0.05 s minimum for an overdue pending row: a 20 Hz busy loop."""
    b, _, max_wait = _held(tmp_path, ha)
    assert b._next_wait() == max_wait


def test_cancel_counts_only_the_timers_remaining_shows(tmp_path, ha):
    b, clk, _ = _held(tmp_path, ha)
    assert b.remaining() == [] and b.cancel_label("tea") == 0 and b.cancel_all() == 0 and b.pending == 1
    b.set(120, "rice")  # a timer set since start is visible and cancellable
    assert [r[0] for r in b.remaining()] == ["rice"] and b.cancel_label("rice") == 1 and b.cancel_all() == 0


def test_announcer_retries_once_then_reports_failure(kit):
    class Down(kit.FakeHA):
        n = 0

        def _req(self, method, path, body=None):
            Down.n += 1
            raise HaError("down")
    ha = Down()
    assert Announcer(ha, PHONE)("hi") is False and Down.n == 2


def test_check_announce_accepts_only_the_two_service_paths():
    check_announce("/api/services/notify/mobile_app_x")
    check_announce("/api/services/tts/speak")
    for bad in ("/api/services/light/turn_on", "/api/services/notify/", "/api/services/notify/a/b",
                "/api/services/tts/speak2", "x/api/services/tts/speak", "/api/services/notify/Bad"):
        with pytest.raises(AllowlistError):
            check_announce(bad)


def test_main_exits_with_a_message_on_a_malformed_target(monkeypatch):
    from ha_voice_shim import __main__ as m
    monkeypatch.setattr("sys.argv", ["x"])
    monkeypatch.setenv("SHIM_ROUTER_MODE", "hedged")  # not "off": the fast path (and so the config check) must be built
    monkeypatch.setenv("SHIM_ANNOUNCE_NOTIFY", "light.kitchen")
    with pytest.raises(SystemExit) as e:
        m.main()
    assert "SHIM_ANNOUNCE_NOTIFY" in str(e.value)


def test_dry_run_log_does_not_print_the_message(tmp_path, kit, caplog):
    ha = kit.FakeHA(dry_run=True)
    with caplog.at_level(logging.WARNING):
        ha.notify("notify.mobile_app_x", "Your surprise party timer is done.")
    assert "surprise" not in caplog.text and "DRY-RUN" in caplog.text


def test_no_target_means_no_announcer_and_a_logged_notice_at_fire_time(tmp_path, caplog):
    clk = Clock()
    s = sched(tmp_path, None, AnnounceConfig(), clk)
    s.set(1)
    clk.t += 1
    with caplog.at_level(logging.WARNING, logger="ha_voice_shim"):
        assert s.tick() == 1
    assert "nothing is set up to announce" in caplog.text


def test_startup_warns_clearly_when_no_target_is_configured(tmp_path, kit, caplog, monkeypatch):
    import onmysayso_router.factory as fac
    from ha_voice_shim import fastpath
    monkeypatch.setattr(fac, "make_hosted_router", lambda: kit.FakeRouter())
    monkeypatch.setattr(fac, "make_local_router", lambda *a, **k: type("L", (), {"route": lambda s, t: None})())
    with caplog.at_level(logging.WARNING, logger="ha_voice_shim"):
        fp = fastpath.build_fastpath("hedged", timeout=1.5, omlx_base="http://x", model="Q", log_path=tmp_path / "r.jsonl",
                                     ha=kit.FakeHA(), memory_db=tmp_path / "m.sqlite")
    assert "no announcement target is set" in caplog.text
    assert fp.skills.timers.config.configured is False


def test_startup_wires_the_configured_targets(tmp_path, kit, caplog, monkeypatch):
    import onmysayso_router.factory as fac
    from ha_voice_shim import fastpath
    monkeypatch.setattr(fac, "make_hosted_router", lambda: kit.FakeRouter())
    monkeypatch.setattr(fac, "make_local_router", lambda *a, **k: type("L", (), {"route": lambda s, t: None})())
    monkeypatch.setenv("SHIM_ANNOUNCE_NOTIFY", "mobile_app_example_phone")
    with caplog.at_level(logging.WARNING, logger="ha_voice_shim"):
        fp = fastpath.build_fastpath("hedged", timeout=1.5, omlx_base="http://x", model="Q", log_path=tmp_path / "r.jsonl",
                                     ha=kit.FakeHA(), memory_db=tmp_path / "m.sqlite", timer_db=tmp_path / "x.sqlite")
    assert "no announcement target" not in caplog.text
    assert fp.skills.timers.config.notify == "notify.mobile_app_example_phone"
    fp.skills.timers.stop()


# ------------------------------------------------------------------ configuration
@pytest.mark.parametrize("env", [
    {"SHIM_ANNOUNCE_NOTIFY": "light.kitchen"},
    {"SHIM_ANNOUNCE_NOTIFY": "notify.Bad Name"},
    {"SHIM_ANNOUNCE_TTS_ENGINE": "tts.e"},  # half a pair
    {"SHIM_ANNOUNCE_MEDIA_PLAYER": "media_player.s"},
    {"SHIM_ANNOUNCE_TTS_ENGINE": "media_player.e", "SHIM_ANNOUNCE_MEDIA_PLAYER": "media_player.s"},
])
def test_bad_config_is_rejected(env):
    with pytest.raises(ValueError):
        AnnounceConfig.from_env(env)


def test_config_accepts_a_bare_notify_name_and_nothing():
    assert AnnounceConfig.from_env({"SHIM_ANNOUNCE_NOTIFY": " Mobile_App_X "}).notify == "notify.mobile_app_x"
    assert not AnnounceConfig.from_env({}).configured


def test_ha_client_refuses_other_services():
    ha = HaClient(token="t", dry_run=True)
    for bad in ("light.turn_on", "notify.", "notify.a/../b", "script.x"):
        with pytest.raises(AllowlistError):
            ha.notify(bad, "hi")
    with pytest.raises(AllowlistError):
        ha.tts_speak("tts.e", "light.kitchen", "hi")


def test_announcement_text():
    assert announcement("pasta") == "Your pasta timer is done."
    assert announcement("", late=True) == "Your timer is done (late)."


# ------------------------------------------------------------------ the LLM's timer tools and the generated prompt
def llm_calls(*steps):
    """An upstream that returns the scripted messages in order and records every request."""
    seen, it = [], iter(steps)

    def up(body):
        seen.append(json.loads(json.dumps(body)))
        return {"choices": [{"message": next(it)}]}
    up.seen = seen
    return up


def tool_call(name, **args):
    return {"content": "", "tool_calls": [{"function": {"name": name, "arguments": json.dumps(args)}}]}


def names(body):
    return [t["function"]["name"] for t in body.get("tools", [])]


def test_normal_turn_offers_the_timer_tools_and_the_shim_runs_them(make_fast, kit):
    fp = make_fast(kit.FakeRouter(None, scores={"timer": 0.1}), announce=PHONE, memory=kit.FakeMemory())
    up = llm_calls(tool_call("set_timer", seconds=10, label="test"), {"content": "Ten seconds, started."})
    out = chat(kit.user("but we just set a timer for ten seconds"), up, "Q", fp)
    assert out["message"]["content"] == "Ten seconds, started."
    assert set(TIMER_TOOLS) <= set(names(up.seen[0]))
    tool_result = up.seen[1]["messages"][-1]["content"]
    assert tool_result == "Timer set for 10 seconds. I'll send it to your phone when it's done."
    assert fp.timers.remaining() == [("test", 10)]


def test_query_list_and_cancel_tools(make_fast, kit):
    fp = make_fast(kit.FakeRouter(None, scores={"timer": 0.1}), announce=PHONE)
    fp.timers.set(120, "pasta")
    for tool, args, want in (("query_timer", {}, "2 minutes left on the pasta timer."),
                             ("list_timers", {}, "2 minutes left on the pasta timer."),
                             ("cancel_timer", {"label": "pasta"}, "Cancelled 1 timer.")):
        up = llm_calls(tool_call(tool, **args), {"content": "ok"})
        chat(kit.user("what timers"), up, "Q", fp)
        assert up.seen[1]["messages"][-1]["content"] == want


@pytest.mark.parametrize("phrase", ["keep this private, ", "off the record, "])
def test_private_and_off_the_record_turns_gain_no_timer_tools(make_fast, kit, phrase):
    fp = make_fast(kit.FakeRouter(None, scores={"timer": 0.1}), announce=PHONE, memory=kit.FakeMemory())
    up = llm_calls(tool_call("set_timer", seconds=10, label="secret"), {"content": "ok"})
    chat(kit.user(phrase + "set a timer called secret"), up, "Q", fp)
    assert names(up.seen[0]) == ["get_time", "weather", "memory_search", "remember"]
    assert "set_timer" not in up.seen[0]["messages"][0]["content"]
    assert up.seen[1]["messages"][-1]["content"].startswith("refused")  # a hallucinated call is refused too
    assert fp.timers.remaining() == []


def test_prompt_lists_exactly_the_registered_skills_and_tools(make_fast, kit):
    from onmysayso_tools.tools import BY_NAME
    fp = make_fast(kit.FakeRouter(None, scores={"timer": 0.1}), announce=BOTH, memory=kit.FakeMemory())
    up = llm_calls({"content": "I can set timers."})
    body = {**kit.user("what can you do?"), "tools": [
        {"type": "function", "function": {"name": "intent__HassTurnOn"}},
        {"type": "function", "function": {"name": "homeassistant__GetLiveContext"}},
        {"type": "function", "function": {"name": "lock__Unlock"}}]}  # off the allowlist: never listed
    chat(body, up, "Q", fp)
    system = up.seen[0]["messages"][0]["content"]
    section = system[system.index("What you can do"):]
    for phrase in SKILL_PHRASES.values():
        assert phrase in section
    for name in fp.tools.offered("normal"):
        assert f"{name} ({BY_NAME[name].description.rstrip('.')})" in section
    assert "GetLiveContext, HassTurnOn" in section and "Unlock" not in section and "forget" not in section
    assert "a phone notification and speech on a speaker" in section


def test_prompt_tells_the_truth_when_nothing_announces(make_fast, kit):
    fp = make_fast(kit.FakeRouter(None, scores={"timer": 0.1}))
    up = llm_calls({"content": "x"})
    chat(kit.user("what can you do?"), up, "Q", fp)
    assert "Nothing is set up to announce a finished timer" in up.seen[0]["messages"][0]["content"]


def test_private_prompt_lists_only_the_tools_that_turn_has(make_fast, kit):
    fp = make_fast(kit.FakeRouter(None, scores={"timer": 0.1}), announce=PHONE)
    up = llm_calls({"content": "x"})
    chat(kit.user("keep this private, what can you do?"), up, "Q", fp)
    system = up.seen[0]["messages"][0]["content"]
    assert "set_timer" not in system and "get_time" in system and "announced by" not in system
    assert "timers" not in system.split("What you can do")[1]  # no timer skill claimed where the LLM has no timers


def test_every_shim_skill_phrase_is_a_real_router_skill_with_a_handler(make_fast, kit):
    from onmysayso_router.route import SKILLS
    fp = make_fast()
    assert set(SKILL_PHRASES) <= set(SKILLS) and set(SKILL_PHRASES) == set(fp.skills.handlers)
