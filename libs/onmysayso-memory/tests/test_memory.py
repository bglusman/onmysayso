"""MemoryStore protocol on the log backend, and the MemoryPolicy privacy rules."""

import pytest

from onmysayso_memory import memory as memory_mod
from onmysayso_memory.memory import (
    BACKENDS,
    DEFAULT_PHRASES,
    Event,
    LogMemory,
    MemoryPolicy,
    MemoryStore,
    NoMemory,
    Privacy,
    Viewer,
    known_users,
    make_memory,
    mode_flags,
    most_restrictive,
    privacy_from_config,
)


@pytest.fixture
def log(tmp_path):
    return LogMemory(tmp_path / "m.sqlite")


def ev(text, kind="utterance", user="robin", session="s1", **kw):
    return Event(session_id=session, said_by=user, kind=kind, text=text, **kw)


def test_append_and_recent_in_order(log):
    for i in range(5):
        log.append(ev(f"turn {i}"))
    log.append(ev("other session", session="s2"))
    got = log.recent("s1", 3, Viewer("robin"))
    assert [e.text for e in got] == ["turn 2", "turn 3", "turn 4"]


def test_search_matches_text_and_raw_transcript(log):
    log.append(ev("Grandma's birthday is March 3", kind="remember"))
    log.append(ev("set a timer for Siobhan", raw_transcript="set a timer for shivon"))
    assert log.search("when is grandma's birthday", Viewer("robin"))[0].text.startswith("Grandma")
    assert log.search("shivon", Viewer("robin"))[0].text.endswith("Siobhan")
    assert log.search("", Viewer("robin")) == []


def test_search_scopes(log):
    log.append(ev("pasta recipe", user="robin"))
    log.append(ev("pasta for dinner", user="alex"))
    assert {e.said_by for e in log.search("pasta", Viewer("robin"), "person")} == {"robin"}
    assert {e.said_by for e in log.search("pasta", Viewer("robin"), "household")} == {"robin", "alex"}


def test_forget_hides_from_reads_and_keeps_others(log):
    log.append(ev("Grandma's birthday is March 3", kind="remember"))
    log.append(ev("the wifi password is on the fridge", kind="remember"))
    log.append(ev("Grandma likes tulips", kind="remember", user="alex"))
    assert log.forget({"query": "grandma"}, Viewer("robin")) == 1
    assert log.search("grandma", Viewer("robin"), "household")[0].said_by == "alex"
    assert "wifi" in log.profile(Viewer("robin"))
    with pytest.raises(ValueError):
        log.forget({}, Viewer("robin"))


def test_private_events_only_for_same_user_and_local_reader(log):
    log.append(ev("my private gift idea is a kayak", kind="remember", visibility="person"))
    assert log.search("kayak", Viewer("robin", local=False)) == []  # hosted reader: never
    assert log.search("kayak", Viewer("alex", local=True), "household") == []  # another user: never
    assert log.search("kayak", Viewer("robin", local=True))
    assert log.profile(Viewer("robin", local=False)) == ""


def test_backend_refuses_no_store(log):
    with pytest.raises(ValueError):
        log.append(ev("x", no_store=True))


def test_policy_off_the_record_is_never_persisted(log):
    p = MemoryPolicy(log)
    sid = p.session_id()
    p.append(ev("off the record, I hate the curtains", session=sid, visibility="person", no_store=True))
    p.append(ev("hello", session=sid))
    p.flush()
    assert [e.text for e in log.recent(sid, 10, Viewer("robin", local=True))] == ["hello"]
    assert len(p.recent(Viewer("robin", local=True))) == 2  # local model still sees it in the window
    assert [e.text for e in p.recent(Viewer("robin", local=False))] == ["hello"]


def test_policy_session_rolls_after_idle():
    now = [1000.0]
    p = MemoryPolicy(NoMemory(), idle_minutes=30, clock=lambda: now[0])
    a = p.session_id()
    p.append(ev("x", session=a))
    now[0] += 10 * 60
    assert p.session_id() == a
    now[0] += 31 * 60
    b = p.session_id()
    assert b != a and p.recent(Viewer("robin")) == []


def test_policy_window_stays_bounded_in_a_session_that_never_pauses(monkeypatch):
    monkeypatch.setattr(memory_mod, "SESSION_WINDOW_MAX", 5)
    p = MemoryPolicy(NoMemory())
    sid = p.session_id()
    for i in range(20):
        p.append(ev(f"turn {i}", session=sid))
    assert [e.text for e in p.recent(Viewer("robin"), 100)] == [f"turn {i}" for i in range(15, 20)]


def test_mode_flags():
    assert mode_flags("normal") == ("household", False)
    assert mode_flags("private") == ("person", False)
    assert mode_flags("off_the_record") == ("person", True)


def test_default_phrases_keep_both_modes():
    p = Privacy()
    assert p.resolve("keep this private: I lost my keys") == "private"
    assert p.resolve("privately, tell me") == "private"
    assert p.resolve("off the record, what's a good divorce lawyer") == "off_the_record"
    assert p.resolve("Off The Record and private") == "off_the_record"
    assert p.resolve("the privateer ship") == "normal"
    assert p.resolve("what's the weather") == "normal"
    assert "keep this private" in DEFAULT_PHRASES["private"] and DEFAULT_PHRASES["off_the_record"] == (
        "off the record",)


@pytest.mark.parametrize("device,user,text,want", [
    ("normal", "normal", "hi", "normal"),
    ("private", "normal", "hi", "private"),
    ("normal", "private", "hi", "private"),
    ("normal", "normal", "keep this private", "private"),
    ("off_the_record", "normal", "keep this private", "off_the_record"),
    ("private", "normal", "off the record, hi", "off_the_record"),
    ("normal", "off_the_record", "hi", "off_the_record"),
    ("private", "private", "hi", "private"),
])
def test_mode_is_most_restrictive_of_device_user_phrase(device, user, text, want):
    assert Privacy(device_mode=device, user_mode=user).resolve(text) == want


def test_most_restrictive_rejects_unknown_mode():
    assert most_restrictive("normal", "private", "normal") == "private"
    with pytest.raises(ValueError):
        most_restrictive("normal", "secret")


CFG = {
    "privacy": {"default_mode": "normal"},
    "users": {"robin": {"private_phrases": ["just between us"]},
              "alex": {"default_mode": "private", "off_the_record_phrases": ["forget I said this"]}},
    "devices": {"default": "office", "office": {}, "guest-room": {"default_mode": "off_the_record"},
                "kitchen": {"private_phrases": ["hush hush"]}},
}


def test_custom_user_phrase_adds_to_household_defaults():
    p = privacy_from_config(CFG, "robin", None)
    assert p.resolve("just between us, I lost my keys") == "private"
    assert p.resolve("keep this private") == "private"  # household default still applies
    assert privacy_from_config(CFG, "alex", None).resolve("just between us") == "private"  # alex's default
    assert privacy_from_config(CFG, "guest", None).resolve("just between us") == "normal"


def test_user_default_and_off_the_record_phrase():
    p = privacy_from_config(CFG, "alex", None)
    assert p.resolve("hi") == "private"
    assert p.resolve("forget I said this, hi") == "off_the_record"


def test_device_phrases_and_default_device():
    assert privacy_from_config(CFG, "robin", "kitchen").resolve("hush hush, hi") == "private"
    assert privacy_from_config(CFG, "robin", "office").resolve("hush hush, hi") == "normal"
    assert privacy_from_config(CFG, "robin", None).device == "office"
    assert privacy_from_config(CFG, "robin", "guest-room").resolve("hi") == "off_the_record"
    with pytest.raises(ValueError, match="unknown device"):
        privacy_from_config(CFG, "robin", "garage")


def test_household_phrase_override_and_bad_mode():
    cfg = {"privacy": {"private_phrases": ["shh"], "off_the_record_phrases": []}}
    p = privacy_from_config(cfg, "robin", None)
    assert p.resolve("shh, hi") == "private" and p.resolve("off the record") == "normal"
    with pytest.raises(ValueError):
        privacy_from_config({"privacy": {"default_mode": "secret"}}, None, None)


def test_known_users():
    assert known_users(CFG) == {"robin", "alex"}


def test_off_the_record_device_never_writes(log):
    p = MemoryPolicy(log)
    sid = p.session_id()
    mode = privacy_from_config(CFG, "robin", "guest-room").resolve("remind me what milk we buy")
    vis, no_store = mode_flags(mode)
    p.append(ev("remind me what milk we buy", session=sid, visibility=vis, no_store=no_store))
    p.flush()
    assert log.db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0


def test_guest_events_never_reach_sqlite_and_guest_reads_own_window_only(log):
    log.append(ev("Grandma's birthday is March 3", kind="remember"))
    p = MemoryPolicy(log)
    sid = p.session_id()
    p.append(ev("household chat about pasta", session=sid))
    p.append(ev("I like pasta too", user="guest", session=sid, guest=True))
    p.flush()
    assert log.db.execute("SELECT COUNT(*) FROM events WHERE said_by = 'guest'").fetchone()[0] == 0
    g = Viewer("guest", local=False, guest=True)
    assert [e.text for e in p.recent(g)] == ["I like pasta too"]
    assert p.profile(g) == ""
    assert p.search("grandma birthday", g, "household") == []
    assert [e.text for e in p.search("pasta", g, "household")] == ["I like pasta too"]
    with pytest.raises(ValueError):
        log.append(ev("x", user="guest", guest=True))


def test_guest_forget_touches_only_the_window(log):
    log.append(ev("pasta night is friday", kind="remember"))
    p = MemoryPolicy(log)
    sid = p.session_id()
    p.append(ev("pasta please", user="guest", session=sid, guest=True))
    assert p.forget({"query": "pasta"}, Viewer("guest", local=True, guest=True)) == 1
    assert log.search("pasta", Viewer("robin"))  # household memory untouched


def test_backends_from_config(tmp_path):
    cfg = {"memory": {"backend": "log", "log": {"path": str(tmp_path / "x.sqlite")}}}
    assert make_memory(None, cfg).name == "log"
    assert make_memory("none", cfg).name == "none"
    assert BACKENDS == ("log", "none")
    with pytest.raises(ValueError):
        make_memory("honcho", cfg)
    with pytest.raises(ValueError):
        make_memory("redis", cfg)


def test_honcho_removed_and_interface_kept():
    assert not hasattr(memory_mod, "HonchoMemory")
    assert "honcho" not in memory_mod.__doc__.lower().replace("honcho was dropped", "")
    assert {"append", "recent", "search", "profile", "forget", "health", "capabilities"} <= set(dir(MemoryStore))
    assert not hasattr(MemoryPolicy(NoMemory()), "mirrored")


def test_other_stores_plug_in_via_config(tmp_path, monkeypatch):
    (tmp_path / "custom_store.py").write_text(
        "from onmysayso_memory.memory import NoMemory\n\n\nclass Custom(NoMemory):\n    name = 'custom'\n\n\n"
        "def factory(cfg):\n    return Custom()\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    cfg = {"memory": {"backend": "custom_store:factory"}}
    assert make_memory(None, cfg).name == "custom"


# ------------------------------------------------------------------ guests and forgetting


def test_guest_and_household_windows_never_cross_in_either_direction():
    g = ev("guest secret: a surprise party", user="guest", guest=True)
    h = ev("household plan", user="robin")
    for local in (False, True):
        assert not Viewer("robin", local=local).can_see(g)
        assert not Viewer("guest", local=local, guest=True).can_see(h)
    assert Viewer("guest", guest=True).can_see(g) and Viewer("robin").can_see(h)


def test_policy_recent_hides_guest_turns_from_household():
    m = MemoryPolicy(NoMemory())
    sid = m.session_id()
    m.append(ev("guest secret", user="guest", session=sid, guest=True))
    m.append(ev("my own turn", session=sid))
    assert [e.text for e in m.recent(Viewer("robin"))] == ["my own turn"]


@pytest.mark.parametrize("selector", ["ids", "session_id", "texts"])
def test_forget_by_ids_or_session_also_prunes_the_window(log, selector):
    m = MemoryPolicy(log)
    sid = m.session_id()
    e = ev("my dentist appointment", session=sid)
    m.append(e)
    m.flush()
    sel = {"ids": {"ids": [e.id]}, "session_id": {"session_id": sid}, "texts": {"texts": [e.text]}}[selector]
    assert m.forget(sel, Viewer("robin", local=True)) == 1
    assert m.recent(Viewer("robin", local=True)) == []


def test_forget_texts_takes_exactly_these_and_only_the_viewers_own(log):
    for user, text in (("robin", "the pasta recipe"), ("robin", "the pasta recipe with lemon"), ("ann", "the pasta recipe")):
        log.append(ev(text, user=user))
    assert log.forget({"texts": ["the pasta recipe", "nothing like it"]}, Viewer("robin", local=True)) == 1
    assert [e.text for e in log.search("pasta", Viewer("robin", local=True))] == ["the pasta recipe with lemon"]
    assert [e.text for e in log.search("pasta", Viewer("ann", local=True))] == ["the pasta recipe"]


def test_forget_query_matches_window_like_fts5_apostrophes(log):
    m = MemoryPolicy(log)
    sid = m.session_id()
    m.append(ev("Grandma's birthday is March 3", session=sid))
    assert m.forget({"query": "grandma"}, Viewer("robin", local=True)) == 1
    assert m.recent(Viewer("robin", local=True)) == [] and log.search("birthday", Viewer("robin"), "person") == []


def test_hosted_viewer_cannot_forget_person_visibility(log):
    log.append(ev("kayak lock code", visibility="person"))
    assert log.forget({"query": "kayak"}, Viewer("robin", local=False)) == 0
    assert log.forget({"query": "kayak"}, Viewer("robin", local=True)) == 1
