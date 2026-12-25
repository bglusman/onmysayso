"""Regressions found in a review: guests and the home agent, private forget, unsaved and resurrected facts."""
import sys
from pathlib import Path

from librarian_memory.memory import Event, LogMemory, MemoryPolicy, Viewer
from librarian_tools.home import HomeTool
from librarian_tools.outcome import Failed
from librarian_tools.tools import ToolContext

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from household.authority import access_for_turn
from household.forget import ForgetRequest
from household.memory_view import ConnectionHistory, memory_for_turn


def test_guests_keep_lights_but_cannot_ask_about_people_cameras_or_the_alarm():
    class Ha:
        def __init__(self):
            self.asked = []

        def converse(self, request):
            self.asked.append(request)
            return {"ok": True, "speech": "ok", "targets": ["light.office"]}

    ha = Ha()
    home = HomeTool(ha)
    home.names = [("Alice", "person"), ("Office light", "light"), ("Porch camera", "camera")]
    home.screen_names = []
    for request in ("where is Alice", "is the alarm armed", "who is home", "show the porch camera"):
        assert home.run({"request": request}, allow_locks=False, allow_people=False).startswith("refused"), request
    assert ha.asked == []
    assert home.run({"request": "turn on the office light"}, allow_locks=False, allow_people=False).startswith("done")
    listed = home.schema(allow_locks=False, allow_people=False)["function"]["description"]
    assert "Office light" in listed and "Alice" not in listed and "camera" not in listed.split("Devices:")[1]


class Remote:
    name = "fake"

    def __init__(self):
        self.forgotten = []

    def capabilities(self):
        return {"remote": True}

    def forget(self, selector, viewer):
        self.forgotten.append(selector)
        return 1

    def append(self, event):
        pass

    def can_store(self, event):
        return event.visibility != "person"


def test_a_private_forget_does_not_send_its_words_and_an_unstorable_fact_is_not_confirmed():
    backend = Remote()
    policy = MemoryPolicy(backend)
    try:
        access = access_for_turn(ceiling="adult", user="person", guest_hint=False)
        view = memory_for_turn(policy, ConnectionHistory(), unsure_whose=False, session_id="s", access=access, no_store=False,
                               guest=False, private=True)
        viewer = Viewer("person", local=True, guest=False)
        assert view.forget({"query": "something said aloud"}, viewer) == 0 and backend.forgotten == []
        assert view.forget({"texts": ["something said aloud"]}, viewer) == 0 and backend.forgotten == []
        assert view.search("something", viewer) == []
        request = ForgetRequest()
        out = request.run({"what": "something"}, ToolContext(None, view, "person", "s", private=True))  # not searched is not "nothing found"
        assert isinstance(out, Failed) and "can't look through all" in out.said and request.asked is None
        assert view.forget({"ids": [1]}, viewer) == 1
        event = Event(session_id="s", said_by="person", kind="remember", text="x", visibility="person")
        assert not view.can_store(event)
    finally:
        policy.close()


def test_a_forgotten_seed_fact_stays_forgotten_on_restart(tmp_path):
    from librarian_memory import seed as seed_mod
    from librarian_memory.storage import LocalSQLiteStorage

    storage = LocalSQLiteStorage(LogMemory(tmp_path / "m.sqlite"))
    fact = seed_mod.SeedFact("seed:test.0", "person", "Likes jazz")
    original = seed_mod.seed_facts
    seed_mod.seed_facts = lambda _cfg: [fact]
    try:
        cfg = type("Cfg", (), {"people": {}, "guests": {}})()
        assert seed_mod.apply_seed(cfg, storage).added == 1
        storage.tombstone(person="person", query="jazz")
        assert seed_mod.apply_seed(cfg, storage).added == 0
        assert list(storage.scan(kinds=("remember",))) == []
    finally:
        seed_mod.seed_facts = original
