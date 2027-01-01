import json
from dataclasses import dataclass, field

import pytest
from onmysayso_router.hedged import Routed
from onmysayso_router.route import RouteResult
from onmysayso_tools.ha import HaClient

from ha_voice_shim.fastpath import FastPath
from ha_voice_shim.routelog import RouteLog
from ha_voice_shim.skills import ShimTools, Skills
from ha_voice_shim.timers import AnnounceConfig, Announcer, TimerScheduler


class FakeHA(HaClient):
    """HA over a recorded fake transport: no network, and every write is visible to the test."""

    def __init__(self, areas=None, states=None, down=False, dry_run=False):
        super().__init__(token="t-test", url="http://ha.invalid", dry_run=dry_run)
        self.areas, self.states, self.down, self.sent = areas or {}, states or {}, down, []

    def _req(self, method, path, body=None):
        if self.down:
            from onmysayso_tools.ha import HaError
            raise HaError("down")
        if path == "/api/template":
            room = body["template"].split("| lower == '")[1].split("'")[0]
            return self.areas.get(room, [])
        if method == "GET":
            return self.states[path.rsplit("/", 1)[1]]
        self.sent.append((method, path, body))
        return []


@dataclass
class FakeRouter:
    """Stands in for HedgedRouter: returns the scripted RouteResult and records every call's privacy flag."""
    skill: str | None = None
    scores: dict = field(default_factory=lambda: {"timer": 0.96, "ha_device": 0.02})
    params: dict = field(default_factory=dict)
    ambiguous: bool = False
    used: str = "hosted"
    calls: list = field(default_factory=list)
    boom: Exception | None = None

    def route(self, text, *, private=False):
        self.calls.append((text, private))
        if self.boom:
            raise self.boom
        r = RouteResult(self.skill, self.scores, self.params, self.ambiguous, 3.0)
        return Routed(r, "local" if private else self.used, "private" if private else "hosted ok", 12.0)


class FakeMemory:
    name = "fake"

    def __init__(self):
        self.events = []

    def session_id(self):
        return "s1"

    def append(self, e):
        self.events.append(e)

    def search(self, query, viewer, scope="person", limit=5):
        return [e for e in self.events if query.split()[0] in e.text]


@pytest.fixture(autouse=True)
def _isolated_timer_env(monkeypatch, tmp_path):
    """No test touches a real timer file or announces anywhere, whatever the developer's environment holds."""
    monkeypatch.setenv("SHIM_TIMER_DB", str(tmp_path / "env-timers.sqlite"))
    for k in ("SHIM_ANNOUNCE_NOTIFY", "SHIM_ANNOUNCE_TTS_ENGINE", "SHIM_ANNOUNCE_MEDIA_PLAYER"):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture
def ha():
    return FakeHA(areas={"office": ["light.office_lamp"],
                         "kitchen": ["light.kitchen_ceiling", "light.kitchen_counter"]},
                  states={"weather.forecast_home": {"state": "sunny", "attributes": {
                      "temperature": 71, "temperature_unit": "°F"}}})


@pytest.fixture
def make_fast(ha, tmp_path):
    routers = []

    def make(router=None, ha_=None, memory=None, announce=None, clock=None):
        if router is not None:
            routers.append(router)
        client = ha_ or ha
        cfg = announce or AnnounceConfig()
        timers = TimerScheduler(tmp_path / "timers.sqlite", Announcer(client, cfg) if cfg.configured else None, cfg,
                                clock=clock or (lambda: 1000.0))
        fp = FastPath("hedged", Skills(client, timers), RouteLog(tmp_path / "route.jsonl"), router=router,
                      tools=ShimTools(client, timers, memory))
        fp.log_path = tmp_path / "route.jsonl"
        fp.timers = timers
        return fp

    try:
        yield make
    finally:
        for router in routers:
            for attr in ("local_pool", "hosted_pool", "pool"):
                pool = getattr(router, attr, None)
                if pool is not None:
                    pool.shutdown(wait=True)


def rows(fp):
    p = fp.log_path
    return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []


def user(text):
    return {"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": text}]}


@pytest.fixture
def kit():
    """The fakes and helpers (conftest is not importable by name under --import-mode=importlib)."""
    from types import SimpleNamespace
    return SimpleNamespace(FakeHA=FakeHA, FakeRouter=FakeRouter, FakeMemory=FakeMemory, rows=rows, user=user)
