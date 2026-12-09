"""Privacy invariants over the full matrix: utterance phrase x guest x child x device default x user default.

For every combination, one tool-agent turn whose (scripted) model tries a web search:
* a local-only turn (guest, or any mode other than normal) reaches no hosted router, LLM or TTS;
* guest and off-the-record turns persist nothing; private turns persist only person-visible rows;
* children are never offered, and never run, web_search or fetch_url (issue #2);
* private turns never run network tools.
"""

import itertools

import numpy as np
import pytest

from librarian_tools import tools
from librarian_memory.memory import LogMemory, MemoryPolicy, Privacy
from librarian_router.hedged import HedgedRouter
from test_agent import AUDIO, FakeLLM, Rules, SpyRouter, call, make

MODES = ("normal", "private", "off_the_record")
PHRASES = {"normal": "", "private": "keep this private, ", "off_the_record": "off the record, "}
NETWORK = {"web_search", "fetch_url"}


def strictest(*modes):
    return max(modes, key=MODES.index)


@pytest.mark.parametrize("phrase,guest,child,device_mode,user_mode",
                         list(itertools.product(MODES, (False, True), (False, True), MODES, MODES)))
def test_privacy_matrix(tmp_path, monkeypatch, phrase, guest, child, device_mode, user_mode):
    web = []
    monkeypatch.setattr(tools.BY_NAME["web_search"], "fn", lambda c, a: web.append(a) or "no results")
    script = [call("web_search", query="news"), [("text", "Ok.")]]
    hosted, local = FakeLLM("hosted", list(script)), FakeLLM("local", list(script))
    mem = MemoryPolicy(LogMemory(tmp_path / "m.sqlite"))
    tts = []
    a = make([PHRASES[phrase] + "what is in the news today"], hosted=hosted, local=local, memory=mem,
             privacy=Privacy(device_mode=device_mode, user_mode=user_mode), child=child,
             **({"user": "guest", "guest": True} if guest else {}))
    spy = SpyRouter()
    a.c.router = HedgedRouter("hedged", spy, Rules(), 1.0)
    a.c.tts = (24000, lambda s: tts.append("hosted") or iter([np.zeros(1)]))
    a.c.tts_local = (24000, lambda s: tts.append("local") or iter([np.zeros(1)]))
    a.c.tts_hosted = True

    t = a.turn(AUDIO)

    mode = strictest(phrase, device_mode, user_mode)
    assert t.mode == mode
    if guest or mode != "normal":
        assert spy.calls == [] and hosted.calls == [] and "hosted" not in tts
    mem.flush()
    vis = [v for (v,) in mem.backend.db.execute("SELECT visibility FROM events").fetchall()]
    if guest or mode == "off_the_record":
        assert vis == []
    elif mode == "private":
        assert vis and set(vis) == {"person"}
    offered = set((hosted.calls or local.calls)[0]["tools"])
    if child or mode != "normal":
        assert not (offered & NETWORK) and web == []
    else:
        assert NETWORK <= offered and web == [{"query": "news"}]


def test_child_dispatch_refuses_network_tools_even_if_called():
    ctx = tools.ToolContext(None, MemoryPolicy(LogMemory(":memory:")), "kid", "s", child=True)
    for name in sorted(NETWORK):
        assert tools.dispatch(name, {"query": "x", "url": "https://example.com"}, ctx).startswith("refused:")
