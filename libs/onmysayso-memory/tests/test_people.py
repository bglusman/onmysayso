"""PeopleMemory: the same contract on the local log and on the Honcho adapter (against a fake Honcho on loopback)."""

from __future__ import annotations

import threading
import time

import pytest

from onmysayso_memory.honcho import HonchoClient, HonchoPeopleMemory, session_id
from onmysayso_memory.memory import Event, LogMemory, MemoryPolicy, Viewer
from onmysayso_memory.people import (
    GUEST_PERSON,
    ContextFetcher,
    LocalPeopleMemory,
    PeopleStore,
    PersonId,
    Roster,
    TurnWriter,
    make_people_memory,
)
from onmysayso_memory.testing import FakeHoncho

ROBIN, ALEX = PersonId("robin"), PersonId("alex")


@pytest.fixture
def fake():
    with FakeHoncho() as f:
        yield f


@pytest.fixture(params=["local", "honcho"])
def people(request, tmp_path, fake):
    if request.param == "local":
        return LocalPeopleMemory(LogMemory(tmp_path / "m.sqlite"))
    return HonchoPeopleMemory(HonchoClient(fake.url, "ws-test"), peers={"robin": "owner"})


# ------------------------------------------------------------------------------------ contract: both backends

def test_remember_is_found_by_that_person_only(people):
    people.remember(ROBIN, "Grandma's birthday is March 3", "conv1")
    assert any("Grandma" in t for t in people.search(ROBIN, "grandma birthday"))
    assert not any("Grandma" in t for t in people.search(ALEX, "grandma birthday"))


def test_remembered_fact_is_in_that_persons_context_only(people):
    people.remember(ROBIN, "Robin likes oat milk", "conv1")
    assert "oat milk" in people.context(ROBIN, "what milk do I like")
    assert "oat milk" not in people.context(ALEX, "what milk do I like")


def test_write_turn_is_searchable_for_the_speaker(people):
    people.write_turn("conv1", ALEX, "the dentist moved to Thursday", "Okay, noted.")
    assert any("dentist" in t for t in people.search(ALEX, "dentist"))
    assert not any("dentist" in t for t in people.search(ROBIN, "dentist"))


def test_forget_removes_a_remembered_fact_for_that_person(people):
    people.remember(ROBIN, "the spare key is under the blue pot", "conv1")
    people.remember(ALEX, "the spare key is under the blue pot", "conv1")
    assert people.forget(ROBIN, "spare key blue pot") >= 1
    assert not any("spare key" in t for t in people.search(ROBIN, "spare key blue pot"))
    assert "spare key" not in people.context(ROBIN, "")
    assert any("spare key" in t for t in people.search(ALEX, "spare key blue pot"))  # only that person's


def test_forget_texts_takes_exactly_these_and_not_what_is_nearly_the_same(people):
    for text in ("The gate code is 42.", "The gate code is 77.", "The old gate code is 42."):
        people.remember(ROBIN, text, "conv1")
    people.remember(ALEX, "The gate code is 42.", "conv1")
    people.write_turn("conv1", ROBIN, "The gate code is 42.", "Okay.")
    assert people.forget_texts(ROBIN, ["The gate code is 42."]) == 2
    assert set(people.search(ROBIN, "gate code", 10)) - {"Okay."} == {"The gate code is 77.", "The old gate code is 42."}
    assert people.search(ALEX, "gate code") == ["The gate code is 42."]
    assert people.forget_texts(ROBIN, []) == 0 == people.forget_texts(ROBIN, ["the gate"])


def test_capabilities_name_the_same_flags(people):
    assert {"semantic_search", "dialectic", "remote"} <= set(people.capabilities())


# ------------------------------------------------------------------------------------ Honcho adapter specifics

def test_honcho_one_session_per_conversation_with_every_speaker(fake):
    h = HonchoPeopleMemory(HonchoClient(fake.url, "ws-test"), peers={"robin": "owner"})
    h.write_turn("room-1", ROBIN, "hi", "Hello.")
    h.write_turn("room-1", ALEX, "hello too", "Hi Alex.")
    sid = session_id("room-1")
    assert set(fake.session_peers[sid]) == {"owner", "alex", "librarian"}
    assert fake.session_peers[sid]["librarian"] == {"observe_me": False}
    assert [(m["peer_id"], m["content"]) for m in fake.messages[sid]] == [
        ("owner", "hi"), ("librarian", "Hello."), ("alex", "hello too"), ("librarian", "Hi Alex.")]


def test_honcho_session_ids_are_valid():
    assert session_id("!abc:matrix.example/x y") == "librarian-abc-matrix-example-x-y"
    assert session_id("") == "librarian-default"


def test_honcho_error_is_raised_not_swallowed(fake):
    fake.fail_with = 500
    h = HonchoPeopleMemory(HonchoClient(fake.url, "ws-test"))
    with pytest.raises(Exception, match="HTTP 500"):
        h.context(ROBIN, "x")


def test_honcho_sends_the_bearer_key_only_when_set(fake):
    HonchoPeopleMemory(HonchoClient(fake.url, "ws-test")).context(ROBIN, "x")
    HonchoPeopleMemory(HonchoClient(fake.url, "ws-test", key="synthetic-key")).context(ROBIN, "x")
    assert fake.auth == [None, None, "Bearer synthetic-key", "Bearer synthetic-key"]  # ranked, then general


def test_honcho_from_config_reads_url_workspace_and_peers(fake):
    cfg = {"memory": {"honcho": {"url": fake.url, "workspace": "ws-test", "peers": {"robin": "owner"}}}}
    h = make_people_memory("honcho", cfg, env={})
    assert h.peer(ROBIN) == "owner" and h.peer(ALEX) == "alex"
    with pytest.raises(ValueError):
        make_people_memory("honcho", {"memory": {"honcho": {"url": "ftp://x", "workspace": "w"}}}, env={})
    with pytest.raises(ValueError):
        make_people_memory("nope", {})


# ------------------------------------------------------------------------------------ roster

ROSTER_TOML = {
    "people": {"robin": {"matrix": ["@robin:matrix.example"], "devices": ["studio-a"], "voice_labels": ["Robin"]},
               "kid": {"profile": "child", "matrix": ["@kid:matrix.example"]}},
}


def test_roster_maps_each_identity_exactly():
    r = Roster.from_toml(ROSTER_TOML)
    assert r.by_matrix("@robin:matrix.example") == ROBIN
    assert r.by_device("studio-a") == ROBIN
    assert r.by_voice("robin") == ROBIN
    assert r.by_matrix("@robin:matrix.exampl") is None  # exact only
    assert r.by_matrix(None) is None and r.by_name("nobody") is None


def test_roster_store_switches_default_guests_off_children_on_and_are_honoured():
    r = Roster.from_toml(ROSTER_TOML)
    assert r.stores(ROBIN) and r.stores(PersonId("kid"))
    assert not r.stores(None) and not r.stores(GUEST_PERSON)  # the memory model never persists a guest by default
    opened = Roster.from_toml({**ROSTER_TOML, "privacy": {"store_guests": True}})
    assert opened.stores(None) and opened.stores(GUEST_PERSON)
    closed = Roster.from_toml({**ROSTER_TOML, "privacy": {"store_children": False}})
    assert closed.stores(ROBIN) and not closed.stores(PersonId("kid"))


def test_roster_rejects_an_identity_naming_two_people_and_bad_names():
    with pytest.raises(ValueError):
        Roster.from_toml({"people": {"a": {"matrix": ["@x:m"]}, "b": {"matrix": ["@x:m"]}}})
    with pytest.raises(ValueError):
        Roster.from_toml({"people": {"Guest": {}}})
    with pytest.raises(ValueError):
        Roster.from_toml({"people": {"guest": {}}})


# ------------------------------------------------------------------------------------ context budget and cache

class SlowPeople(LocalPeopleMemory):
    def __init__(self, store, delay):
        super().__init__(store)
        self.delay, self.calls = delay, 0

    def context(self, person, utterance):
        self.calls += 1
        time.sleep(self.delay)
        return f"ctx for {person} #{self.calls}"


def test_context_miss_over_budget_returns_empty_then_fills_the_cache(tmp_path):
    release = threading.Event()
    entered = threading.Event()
    timed_out: list[bool] = []

    class GatedPeople(SlowPeople):
        def context(self, person, utterance):
            self.calls += 1
            entered.set()
            if not release.wait(5.0):
                timed_out.append(True)
            return f"ctx for {person} #{self.calls}"

    slow = GatedPeople(LogMemory(tmp_path / "m.sqlite"), 0.0)
    f = ContextFetcher(slow, budget_s=0.02)
    try:
        assert f.get(ROBIN) == ""
        assert entered.wait(2.0)
        assert not timed_out, "context miss waited for the blocked fetch"
        release.set()
        deadline = time.monotonic() + 2.0
        while f.get(ROBIN) != "ctx for robin #1" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert f.get(ROBIN) == "ctx for robin #1"
        assert slow.calls == 1  # served from cache, never re-fetched
    finally:
        release.set()


def test_context_stale_value_is_served_and_refreshed_in_the_background(tmp_path):
    now = [0.0]
    slow = SlowPeople(LogMemory(tmp_path / "m.sqlite"), 0.0)
    f = ContextFetcher(slow, budget_s=1.0, ttl_s=10, clock=lambda: now[0])
    assert f.get(ROBIN) == "ctx for robin #1"
    now[0] = 11
    assert f.get(ROBIN) == "ctx for robin #1"  # stale, served at once
    deadline = time.time() + 2
    while f.get(ROBIN) != "ctx for robin #2" and time.time() < deadline:
        time.sleep(0.01)
    assert f.get(ROBIN) == "ctx for robin #2"


def test_context_failure_is_empty_and_never_raises(fake):
    fake.fail_with = 503
    f = ContextFetcher(HonchoPeopleMemory(HonchoClient(fake.url, "ws-test")), budget_s=1.0)
    assert f.get(ROBIN) == ""


def test_turn_writer_counts_errors_and_does_not_raise(fake):
    fake.fail_with = 500
    w = TurnWriter(HonchoPeopleMemory(HonchoClient(fake.url, "ws-test")))
    w.write("c", ROBIN, "hi", "hello")
    w.flush()
    assert w.errors == 1


# ------------------------------------------------------------------------------------ PeopleStore under MemoryPolicy

def roster_allowed(roster):
    return lambda name: (p if (p := roster.known(name)) is not None and roster.stores(p) else None)


@pytest.fixture
def store(tmp_path, fake):
    h = HonchoPeopleMemory(HonchoClient(fake.url, "ws-test"), peers={"robin": "owner"})
    changed = []
    roster = Roster.from_toml({"people": {"robin": {}, "kid": {"profile": "child"}},
                               "privacy": {"store_children": False}})
    s = PeopleStore(h, LogMemory(tmp_path / "m.sqlite"), allowed=roster_allowed(roster), changed=changed.append)
    s.changed_log = changed
    return s


def remember(pol, who, text, **kw):
    pol.append(Event(session_id=pol.session_id(), said_by=who, kind="remember", text=text, **kw))
    pol.flush()


def test_memory_tools_write_household_facts_through_people_and_keep_private_local(store, fake):
    pol = MemoryPolicy(store)
    remember(pol, "robin", "the spare key is in the shed")
    remember(pol, "robin", "gift idea kayak", visibility="person")
    assert [c["content"] for c in fake.conclusions] == ["the spare key is in the shed"]  # private never left
    assert pol.search("kayak", Viewer("robin", local=True))  # still found locally
    fake.conclusions.append({"content": "Robin keeps bees", "observer_id": "owner", "observed_id": "owner"})
    assert any(e.text == "Robin keeps bees" for e in pol.search("bees", Viewer("robin")))
    assert store.changed_log == ["robin"]  # the context cache drops the person after a write


@pytest.mark.parametrize("who", ["kid", "stranger", "guest", "owner"])
def test_memory_tools_never_copy_an_unstored_or_unlisted_person_to_the_backend(store, fake, who):
    pol = MemoryPolicy(store)
    remember(pol, who, "the cookie jar is on the top shelf")
    assert fake.conclusions == [] and fake.peers == set()  # no fact, no peer created in the shared workspace
    assert pol.search("cookie jar", Viewer(who))  # kept locally


def test_a_failed_remote_write_stays_durable_and_is_retried(store, fake):
    pol = MemoryPolicy(store)
    fake.fail_with = 503
    remember(pol, "robin", "the boiler code is in the drawer")
    assert fake.conclusions == [] and len(store.pending()) == 1
    assert pol.search("boiler", Viewer("robin"))  # "Remembered" was true: it is in the local log
    fake.fail_with = None
    assert store.sync_pending() == 1 and store.pending() == []
    assert [c["content"] for c in fake.conclusions] == ["the boiler code is in the drawer"]


def test_pending_facts_are_pushed_when_the_store_starts(tmp_path, fake):
    h = HonchoPeopleMemory(HonchoClient(fake.url, "ws-test"), peers={"robin": "owner"})
    roster = Roster.from_toml({"people": {"robin": {}}})
    fake.fail_with = 503
    s1 = PeopleStore(h, LogMemory(tmp_path / "m.sqlite"), allowed=roster_allowed(roster))
    s1.append(Event(session_id="s", said_by="robin", kind="remember", text="the dog is called Rex"))
    fake.fail_with = None
    PeopleStore(h, LogMemory(tmp_path / "m.sqlite"), allowed=roster_allowed(roster))  # a restart
    assert [c["content"] for c in fake.conclusions] == ["the dog is called Rex"]


def test_the_backend_is_asked_for_few_and_the_local_log_for_as_many_as_wanted(store, monkeypatch):
    """Private records are only in the local log: many household mentions of the same word must not hide one."""
    asked = []
    monkeypatch.setattr(store.people, "search", lambda _p, _q, limit=5: asked.append(limit) or [])
    pol = MemoryPolicy(store)
    pol.append(Event(session_id="s", said_by="robin", kind="remember", text="the dentist found something", visibility="person"))
    for i in range(60):
        pol.append(Event(session_id="s", said_by="robin", kind="utterance", text=f"dentist at {i}", visibility="household"))
    found = [e.text for e in pol.search("dentist", Viewer("robin", local=True), limit=500)]
    assert "the dentist found something" in found and len(found) == 61
    assert asked == [20]


def test_forget_removes_the_fact_from_the_backend_search_and_context(store, fake):
    pol = MemoryPolicy(store)
    remember(pol, "robin", "the safe code is 1234 behind the painting")
    h = store.people
    h.write_turn("conv", ROBIN, "remember the safe code is behind the painting", "Okay.")
    assert pol.forget({"query": "safe code painting"}, Viewer("robin")) >= 1
    assert not any("safe" in e.text for e in pol.search("safe code painting", Viewer("robin")))
    assert "safe" not in h.context(ROBIN, "")
    assert not any("safe" in t for t in h.search(ROBIN, "safe code painting"))
    assert fake.messages[session_id("conv")][0]["metadata"]["forgotten"] is True


def test_forget_texts_reaches_the_backend_and_leaves_the_rest(store, fake):
    pol = MemoryPolicy(store)
    remember(pol, "robin", "the safe code is behind the painting")
    remember(pol, "robin", "the safe is blue")
    assert pol.forget({"texts": ["the safe code is behind the painting"]}, Viewer("robin")) >= 1
    assert [c["content"] for c in fake.conclusions] == ["the safe is blue"]
    assert [e.text for e in pol.search("safe", Viewer("robin"))] == ["the safe is blue"]


def test_the_backend_is_not_told_of_what_was_never_copied_to_it(store, fake, monkeypatch):
    pol = MemoryPolicy(store)
    remember(pol, "robin", "the key is under the pot")
    pol.append(Event(session_id="s", said_by="robin", kind="utterance", text="the key is under the pot, and I see my doctor on Tuesday"))
    pol.append(Event(session_id="s", said_by="robin", kind="remember", text="the key to my diary is hidden", visibility="person"))
    pol.append(Event(session_id="s", said_by="robin", kind="utterance", text="the key is under the pot"))  # said again, and still copied once
    pol.append(Event(session_id="s", said_by="kid", kind="utterance", text="only the backend has this"))  # what others said is not looked at
    pol.flush()
    sent = []
    plain = store.people.forget_texts
    monkeypatch.setattr(store.people, "forget_texts", lambda person, texts: sent.extend(texts) or plain(person, texts))
    gone = [e.text for e in pol.search("key", Viewer("robin", local=True))]
    texts = list(dict.fromkeys(gone))
    assert len(texts) == 3 and pol.forget({"texts": [*texts, "only the backend has this"]}, Viewer("robin", local=True)) == 4
    assert sent == ["the key is under the pot", "only the backend has this"] and pol.search("key", Viewer("robin", local=True)) == []


def test_forget_failing_in_the_backend_is_raised_so_nobody_says_forgot(store, fake):
    pol = MemoryPolicy(store)
    remember(pol, "robin", "the safe code is behind the painting")
    fake.fail_with = 500
    with pytest.raises(Exception, match="HTTP 500"):
        pol.forget({"query": "safe code"}, Viewer("robin"))


def test_people_store_search_survives_a_down_backend(tmp_path, fake):
    local = LogMemory(tmp_path / "m.sqlite")
    local.append(Event(session_id="s", said_by="robin", kind="remember", text="bees in the garden"))
    fake.fail_with = 500
    roster = Roster.from_toml({"people": {"robin": {}}})
    store = PeopleStore(HonchoPeopleMemory(HonchoClient(fake.url, "ws-test")), local, allowed=roster_allowed(roster))
    assert [e.text for e in store.search("bees", Viewer("robin"))] == ["bees in the garden"]
    pol = MemoryPolicy(store)
    assert [e.text for e in pol.search("bees", Viewer("robin"))] == ["bees in the garden"]
    with pytest.raises(Exception, match="HTTP 500"):  # who must know whether that is all there is
        pol.search("bees", Viewer("robin"), strict=True)


def test_people_store_search_never_reads_another_persons_remote_facts(store, fake):
    fake.conclusions.append({"content": "Robin keeps bees", "observer_id": "owner", "observed_id": "owner"})
    assert not any("bees" in e.text for e in store.search("bees", Viewer("kid")))
    assert not any("bees" in e.text for e in store.search("bees", Viewer("stranger")))
    assert not any("bees" in e.text for e in store.search("bees", Viewer("robin", guest=True)))


# ------------------------------------------------------------------------------------ local turns, peers, writer

def test_local_turns_are_person_visible_not_household(tmp_path):
    log_ = LogMemory(tmp_path / "m.sqlite")
    LocalPeopleMemory(log_).write_turn("s", ROBIN, "my blood test results came back", "Okay.")
    assert log_.search("blood test", Viewer("alex", local=True), "household") == []
    assert log_.search("blood test", Viewer("robin", local=True), "person")


@pytest.mark.parametrize("person", ["owner", "librarian", "Owner"])
def test_an_unmapped_person_never_lands_on_a_mapped_or_assistant_peer(fake, person):
    h = HonchoPeopleMemory(HonchoClient(fake.url, "ws-test"), peers={"robin": "owner"})
    with pytest.raises(ValueError):
        h.peer(PersonId(person))
    with pytest.raises(ValueError):
        h.write_turn("c", PersonId(person), "hi", "hello")
    assert fake.messages == {}


def test_writer_queue_is_bounded_and_close_drains(fake):
    fake.delay_s = 0.05
    w = TurnWriter(HonchoPeopleMemory(HonchoClient(fake.url, "ws-test")), max_queue=2)
    results = [w.write("c", ROBIN, f"turn {i}", "ok") for i in range(6)]
    assert not all(results) and w.dropped >= 1
    w.close(timeout_s=5)
    assert sum(m["peer_id"] == "robin" for msgs in fake.messages.values() for m in msgs) == sum(results)


def test_invalidate_during_a_fetch_never_writes_the_stale_value_back(tmp_path):
    slow = SlowPeople(LogMemory(tmp_path / "m.sqlite"), 0.1)
    f = ContextFetcher(slow, budget_s=0.01)
    f.warm(ROBIN)
    f.invalidate(ROBIN)  # e.g. a forget while the fetch is in flight
    time.sleep(0.2)
    assert f.get(ROBIN) == "" or f.get(ROBIN) == "ctx for robin #2"
    time.sleep(0.2)
    assert f.get(ROBIN) == "ctx for robin #2"  # the pre-invalidate result (#1) was dropped


def test_honcho_forget_reaches_past_the_first_page() -> None:
    with FakeHoncho() as fake:
        h = HonchoPeopleMemory(HonchoClient(fake.url, "ws-test"), peers={"robin": "owner"})
        for i in range(105):
            h.remember(PersonId("robin"), f"filler {i}" if i != 104 else "likes marmalade", "s")
        assert h.forget(PersonId("robin"), "marmalade") == 1
        assert not any("marmalade" in c["content"] for c in fake.conclusions)


def test_storage_people_memory_context_prefers_newest_facts() -> None:
    from onmysayso_memory.people import StoragePeopleMemory
    from onmysayso_memory.storage import MemoryStorage

    store = MemoryStorage()
    mem = StoragePeopleMemory(store, max_chars=25)
    store.append(Event(session_id="s1", said_by="robin", kind="remember", text="oldest fact one", visibility="household", ts=100.0))
    store.append(Event(session_id="s1", said_by="robin", kind="remember", text="newest fact two", visibility="household", ts=200.0))
    ctx = mem.context(ROBIN, "")
    assert "newest fact two" in ctx and "oldest fact one" not in ctx
