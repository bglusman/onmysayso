"""Tests for memory zone config validation, routing precedence/conflicts/TTL, ACLs, and cross-zone isolation."""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

import pytest

from onmysayso_memory.memory import Event, MemoryPolicy, Viewer
from onmysayso_memory.people import GUEST_PERSON, PersonId, Roster
from onmysayso_memory.testing import FakeHoncho
from onmysayso_memory.zones import (
    TurnContext,
    ZoneRegistry,
    ZoneRouter,
    load_zones_config,
    make_zone_memory,
    parse_zones_config,
)

ALEX, SAM, KID = PersonId("alex"), PersonId("sam"), PersonId("kid")

ROSTER_CFG = {
    "people": {
        "alex": {"matrix": ["@alex:home.example", "@alex:corp.example"], "devices": ["desk-work-mic", "kitchen-mic"]},
        "sam": {"matrix": ["@sam:home.example"]},
        "kid": {"profile": "child", "matrix": ["@kid:home.example"]},
    }
}


def base_zones_cfg(tmp_path: Path) -> dict[str, Any]:
    return {
        "default_zone": "home",
        "zones": {
            "home": {
                "engine": "log",
                "retention_days": 0,
                "readers": ["alex", "sam", "kid"],
                "cross_zone_read": [],
                "allow_person_private": True,
                "location": {"kind": "local", "path": str(tmp_path / "home.sqlite")},
            },
            "work": {
                "engine": "log",
                "retention_days": 0,
                "readers": ["alex"],
                "cross_zone_read": [],
                "allow_person_private": False,
                "location": {"kind": "local", "path": str(tmp_path / "work.sqlite")},
            },
            "demo": {
                "engine": "none",
                "retention_days": 0,
                "readers": ["*"],
                "cross_zone_read": [],
                "allow_person_private": False,
                "location": {"kind": "memory"},
            },
        },
        "rules": [
            {
                "zone": "work",
                "phrase": ["work mode", "switch to work"],
                "exit_phrase": ["exit work mode"],
                "ttl_minutes": 60,
            },
            {"zone": "home", "phrase": ["home mode"]},
            {"zone": "work", "matrix_accounts": ["@alex:corp.example"]},
            {"zone": "work", "devices": ["desk-work-mic"]},
            {
                "zone": "work",
                "rooms": ["office"],
                "time_window": {
                    "days": ["Mon", "Tue", "Wed", "Thu", "Fri"],
                    "start": "09:00",
                    "end": "17:30",
                    "tz": "America/New_York",
                },
            },
            {
                "zone": "demo",
                "time_window": {"days": ["Sat", "Sun"], "start": "10:00", "end": "12:00", "tz": "America/New_York"},
            },
        ],
    }


# --------------------------------------------------------------------------------------------- config validation

def test_zones_load_valid_toml(tmp_path: Path) -> None:
    toml_path = tmp_path / "zones.toml"
    toml_path.write_text(
        'default_zone = "home"\n'
        "[zones.home]\n"
        'engine = "log"\n'
        'readers = ["alex", "sam"]\n'
        "cross_zone_read = []\n"
        "allow_person_private = true\n"
        "[zones.home.location]\n"
        'kind = "local"\n'
        f'path = "{tmp_path / "home.db"}"\n'
        "[[rules]]\n"
        'zone = "home"\n'
        'devices = ["kitchen-mic"]\n'
    )
    cfg = load_zones_config(toml_path)
    assert cfg.default_zone == "home"
    assert "home" in cfg.zones
    assert len(cfg.rules) == 1


def test_zones_reject_non_empty_cross_zone_read(tmp_path: Path) -> None:
    raw = base_zones_cfg(tmp_path)
    raw["zones"]["work"]["cross_zone_read"] = ["home"]
    with pytest.raises(ValueError, match="not supported"):
        parse_zones_config(raw)


def test_zones_reject_azure_allow_person_private(tmp_path: Path) -> None:
    raw = base_zones_cfg(tmp_path)
    raw["zones"]["work"]["allow_person_private"] = True
    raw["zones"]["work"]["location"] = {
        "kind": "azure_blob",
        "account_url": "https://acme.blob.core.windows.net",
        "container": "onmysayso-memory",
        "prefix": "zones/work",
    }
    with pytest.raises(ValueError, match="allow_person_private"):
        parse_zones_config(raw)


def test_zones_reject_azure_secrets_and_raw_encryption_key(tmp_path: Path) -> None:
    raw = base_zones_cfg(tmp_path)
    raw["zones"]["work"]["location"] = {
        "kind": "azure_blob",
        "account_url": "https://acme.blob.core.windows.net?sig=secret",
        "container": "onmysayso-memory",
        "prefix": "zones/work",
    }
    with pytest.raises(ValueError):
        parse_zones_config(raw)

    raw2 = base_zones_cfg(tmp_path)
    raw2["zones"]["work"]["location"] = {
        "kind": "local",
        "path": str(tmp_path / "w.db"),
        "encryption": "aes-gcm",
        "key_env": "TEST_MEM_KEY",
        "key": "raw-secret-never-allowed",
    }
    with pytest.raises(ValueError, match="raw encryption 'key'"):
        parse_zones_config(raw2)


def test_zones_reject_unknown_zone_in_rule_at_load_time(tmp_path: Path) -> None:
    raw = base_zones_cfg(tmp_path)
    raw["rules"].append({"zone": "nonexistent", "devices": ["some-mic"]})
    with pytest.raises(ValueError, match="nonexistent"):
        parse_zones_config(raw)


# --------------------------------------------------------------------------------------------- routing

def test_router_precedence_phrase_over_matrix_device_room_time_default(tmp_path: Path) -> None:
    cfg = parse_zones_config(base_zones_cfg(tmp_path))
    router = ZoneRouter(cfg, device_rooms={"office-speaker": "office"})
    tue_10am = datetime.datetime(2026, 12, 15, 15, 0, tzinfo=datetime.UTC)  # Tue 10:00 EST
    sat_11am = datetime.datetime(2026, 12, 19, 16, 0, tzinfo=datetime.UTC)  # Sat 11:00 EST
    sat_15pm = datetime.datetime(2026, 12, 19, 20, 0, tzinfo=datetime.UTC)  # Sat 15:00 EST

    # Tier 6: default_zone when nothing matches
    assert router.select(TurnContext(utterance="hi", now=sat_15pm, session_id="s0")) == "home"

    # Tier 5: time window alone (Sat 11:00 EST -> demo)
    assert router.select(TurnContext(utterance="hi", now=sat_11am, session_id="s1")) == "demo"

    # Tier 4: room + time window beats time window alone (and respects device -> room map)
    assert router.select(TurnContext(device="office-speaker", utterance="hi", now=tue_10am, session_id="s2")) == "work"
    assert router.select(TurnContext(device="office-speaker", utterance="hi", now=sat_15pm, session_id="s2")) == "home"

    # Tier 3: device beats room/time
    assert router.select(TurnContext(device="desk-work-mic", utterance="hi", now=sat_11am, session_id="s3")) == "work"

    # Tier 2: matrix account beats device
    raw = base_zones_cfg(tmp_path)
    raw["rules"].append({"zone": "demo", "devices": ["desk-work-mic"]})
    raw["rules"].append({"zone": "work", "matrix_accounts": ["@alex:corp.example"]})
    r2 = ZoneRouter(parse_zones_config(raw))
    assert r2.select(TurnContext(device="desk-work-mic", matrix_account="@alex:corp.example", now=sat_15pm)) == "work"

    # Tier 1: phrase override beats matrix account
    ctx_phrase = TurnContext(
        matrix_account="@alex:corp.example", utterance="home mode", now=sat_15pm, session_id="s4"
    )
    assert r2.select(ctx_phrase) == "home"


def test_router_phrase_ttl_expiry_and_exit_phrase(tmp_path: Path) -> None:
    now = [1_700_000_000.0]
    cfg = parse_zones_config(base_zones_cfg(tmp_path))
    router = ZoneRouter(cfg, clock=lambda: now[0])

    # Enter work mode via phrase
    assert router.select(TurnContext(utterance="work mode, check sprint", session_id="s1")) == "work"
    # Subsequent turn within 60 min stays in work
    now[0] += 30 * 60
    assert router.select(TurnContext(utterance="what is due tomorrow", session_id="s1")) == "work"
    # After 60 min TTL expires, returns to default_zone
    now[0] += 31 * 60
    assert router.select(TurnContext(utterance="what is due tomorrow", session_id="s1")) == "home"

    # Exit phrase immediately returns to default_zone and clears sticky override
    assert router.select(TurnContext(utterance="switch to work", session_id="s2")) == "work"
    now[0] += 60
    assert router.select(TurnContext(utterance="exit work mode please", session_id="s2")) == "home"
    now[0] += 60
    assert router.select(TurnContext(utterance="still home", session_id="s2")) == "home"


def test_router_empty_session_never_shares_override_and_non_empty_keys_stay_independent(tmp_path: Path) -> None:
    now = [1_700_000_000.0]
    cfg = parse_zones_config(base_zones_cfg(tmp_path))
    router = ZoneRouter(cfg, clock=lambda: now[0])

    # Empty session_id applies phrase for the current turn only; stores no override for later turns/speakers.
    assert router.select(TurnContext(utterance="work mode, check sprint", session_id="")) == "work"
    now[0] += 10
    assert router.select(TurnContext(utterance="what is for dinner", session_id="")) == "home"
    # Whitespace-only session_id behaves the same as empty.
    assert router.select(TurnContext(utterance="work mode", session_id="   ")) == "work"
    assert router.select(TurnContext(utterance="hello", session_id="   ")) == "home"
    assert router.select(TurnContext(utterance="hello", session_id="")) == "home"

    # Non-empty session keys maintain independent sticky overrides.
    assert router.select(TurnContext(utterance="work mode", session_id="s1")) == "work"
    assert router.select(TurnContext(utterance="hello", session_id="s2")) == "home"
    assert router.select(TurnContext(utterance="hello", session_id="s1")) == "work"
    assert router.select(TurnContext(utterance="work mode", session_id="s3")) == "work"

    # clear_override("") is a no-op and must not disturb active non-empty sessions.
    router.clear_override("")
    router.clear_override("   ")
    assert router.select(TurnContext(utterance="still work", session_id="s1")) == "work"
    assert router.select(TurnContext(utterance="still work", session_id="s3")) == "work"

    # Clearing one non-empty session affects only that session.
    router.clear_override("s1")
    assert router.select(TurnContext(utterance="back home", session_id="s1")) == "home"
    assert router.select(TurnContext(utterance="still work", session_id="s3")) == "work"


def test_router_conflict_fewest_readers_then_alphabetical(tmp_path: Path) -> None:
    raw = {
        "default_zone": "home",
        "zones": {
            "home": {
                "engine": "log",
                "readers": ["*"],
                "location": {"kind": "memory"},
            },
            "zeta": {
                "engine": "log",
                "readers": ["alex"],
                "location": {"kind": "memory"},
            },
            "alpha": {
                "engine": "log",
                "readers": ["alex"],
                "location": {"kind": "memory"},
            },
            "team": {
                "engine": "log",
                "readers": ["alex", "sam"],
                "location": {"kind": "memory"},
            },
        },
        "rules": [
            {"zone": "team", "devices": ["dev-1"]},
            {"zone": "zeta", "devices": ["dev-1"]},
            {"zone": "home", "devices": ["dev-1"]},
            {"zone": "zeta", "devices": ["dev-2"]},
            {"zone": "alpha", "devices": ["dev-2"]},
        ],
    }
    router = ZoneRouter(parse_zones_config(raw))
    # Fewest readers wins: zeta (1) beats team (2) and home (*)
    assert router.select(TurnContext(device="dev-1")) == "zeta"
    # Tie on reader count (1 vs 1): alphabetical wins (alpha < zeta)
    assert router.select(TurnContext(device="dev-2")) == "alpha"


def test_router_time_window_timezone_boundaries(tmp_path: Path) -> None:
    cfg = parse_zones_config(base_zones_cfg(tmp_path))
    router = ZoneRouter(cfg)
    # 2026-12-15 is Tuesday in EST (UTC-5): 09:00 EST == 14:00 UTC, 17:30 EST == 22:30 UTC
    before_start = datetime.datetime(2026, 12, 15, 13, 59, tzinfo=datetime.UTC)
    at_start = datetime.datetime(2026, 12, 15, 14, 0, tzinfo=datetime.UTC)
    before_end = datetime.datetime(2026, 12, 15, 22, 29, tzinfo=datetime.UTC)
    at_end = datetime.datetime(2026, 12, 15, 22, 30, tzinfo=datetime.UTC)

    assert router.select(TurnContext(room="office", now=before_start)) == "home"
    assert router.select(TurnContext(room="office", now=at_start)) == "work"
    assert router.select(TurnContext(room="office", now=before_end)) == "work"
    assert router.select(TurnContext(room="office", now=at_end)) == "home"


# --------------------------------------------------------------------------------------------- isolation & ACL

def test_cross_zone_isolation_across_every_read_path(tmp_path: Path) -> None:
    roster = Roster.from_toml(ROSTER_CFG)
    cfg = parse_zones_config(base_zones_cfg(tmp_path))
    reg = ZoneRegistry.from_config(cfg, roster)
    try:
        work = reg.zone("work")
        home = reg.zone("home")

        # Separate DB files on disk
        assert work.local_log is not None and home.local_log is not None
        assert work.local_log.path != home.local_log.path

        # Remember a fact and write a turn in work
        work.memory.remember(ALEX, "Project Orion launches Friday", "work-s1")
        work.memory.write_turn("work-s1", ALEX, "check Orion milestones", "Noted.")

        # Remember a fact in home
        home.memory.remember(ALEX, "Buy oat milk for breakfast", "home-s1")

        # Work fact is visible in work
        assert "Project Orion" in work.fetcher.get(ALEX, "Orion")
        assert any("Orion" in t for t in work.memory.search(ALEX, "Orion"))
        work_ts = work.tool_store(roster)
        assert any("Orion" in e.text for e in work_ts.search("Orion", Viewer("alex", local=True)))
        assert any("Orion" in e.text for e in work_ts.recent("work-s1", 10, Viewer("alex", local=True)))

        # Work fact is completely invisible in home through EVERY read path
        home_ts = home.tool_store(roster)
        assert "Orion" not in home.fetcher.get(ALEX, "Orion")
        assert home.memory.search(ALEX, "Orion") == []
        assert home_ts.search("Orion", Viewer("alex", local=True)) == []
        assert home_ts.recent("work-s1", 10, Viewer("alex", local=True)) == []
        assert "Orion" not in home_ts.profile(Viewer("alex", local=True))

        # Home fact is completely invisible in work through EVERY read path
        assert "oat milk" not in work.fetcher.get(ALEX, "milk")
        assert work.memory.search(ALEX, "oat milk") == []
        assert work_ts.search("oat milk", Viewer("alex", local=True)) == []
        assert "oat milk" not in work_ts.profile(Viewer("alex", local=True))
    finally:
        reg.close()


def test_unauthorized_and_unknown_speaker_get_nomemory_behaviour(tmp_path: Path) -> None:
    roster = Roster.from_toml(ROSTER_CFG)
    cfg = parse_zones_config(base_zones_cfg(tmp_path))
    reg = ZoneRegistry.from_config(cfg, roster)
    try:
        work = reg.zone("work")  # readers = ["alex"] only
        demo = reg.zone("demo")  # readers = ["*"]

        assert work.config.allows_reader(ALEX, roster) is True
        assert work.config.allows_reader(SAM, roster) is False
        assert work.config.allows_reader(None, roster) is False
        assert work.config.allows_reader(GUEST_PERSON, roster) is False
        assert work.config.allows_reader(PersonId("stranger"), roster) is False

        # "*" allows any roster person, still denies guest / unknown
        assert demo.config.allows_reader(ALEX, roster) is True
        assert demo.config.allows_reader(SAM, roster) is True
        assert demo.config.allows_reader(None, roster) is False
        assert demo.config.allows_reader(GUEST_PERSON, roster) is False
        assert demo.config.allows_reader(PersonId("stranger"), roster) is False

        # Tool store enforces ACL: Sam cannot write or read work zone
        work.memory.remember(ALEX, "Secret work roadmap", "w1")
        work_ts = work.tool_store(roster)
        assert work_ts.append(Event(session_id="w1", said_by="sam", kind="remember", text="sam leak")) == 0
        assert work_ts.search("roadmap", Viewer("sam", local=True), scope="household") == []
        assert work_ts.search("leak", Viewer("sam", local=True)) == []
        assert work_ts.profile(Viewer("sam", local=True)) == ""
        assert work_ts.recent("w1", 10, Viewer("sam", local=True)) == []
    finally:
        reg.close()


def test_forget_texts_in_a_zone_takes_exactly_these_from_that_person(tmp_path: Path) -> None:
    roster = Roster.from_toml(ROSTER_CFG)
    reg = ZoneRegistry.from_config(parse_zones_config(base_zones_cfg(tmp_path)), roster)
    try:
        home = reg.zone("home")
        for who in (ALEX, SAM):
            for text in ("The gate code is 42.", "The gate code is 77."):
                home.memory.remember(who, text, "s1")
        store = home.tool_store(roster)
        assert store.forget({"texts": ["The gate code is 42."]}, Viewer("alex", local=True)) == 1
        assert home.memory.forget_texts(SAM, ["The gate code is 77."]) == 1 and home.memory.forget_texts(SAM, []) == 0

        def left(who: str) -> list[str]:
            return [e.text for e in store.search("gate code", Viewer(who, local=True))]
        assert left("alex") == ["The gate code is 77."] and left("sam") == ["The gate code is 42."]
    finally:
        reg.close()


def test_honcho_engine_zone_works_with_fake_honcho(tmp_path: Path) -> None:
    roster = Roster.from_toml(ROSTER_CFG)
    with FakeHoncho() as fake:
        raw = {
            "default_zone": "legacy",
            "zones": {
                "legacy": {
                    "engine": "honcho",
                    "readers": ["alex"],
                    "allow_person_private": False,
                    "location": {"kind": "local", "path": str(tmp_path / "legacy.sqlite")},
                    "honcho": {"url": fake.url, "workspace": "ws-legacy", "peers": {"alex": "owner"}},
                }
            },
        }
        cfg = parse_zones_config(raw)
        rt = make_zone_memory(cfg.zones["legacy"], roster, env={})
        try:
            rt.memory.remember(ALEX, "Legacy honcho fact", "s1")
            assert "Legacy honcho fact" in rt.memory.context(ALEX, "legacy")
            fake.fail_with = 500
            store, alex = rt.tool_store(roster), Viewer("alex", local=True)
            assert store.search("legacy", alex) == []
            with pytest.raises(Exception, match="HTTP 500"):
                MemoryPolicy(store).search("legacy", alex, strict=True)
        finally:
            rt.close()


def test_a_retention_period_is_refused_because_nothing_enforces_it():
    from onmysayso_memory.zones import parse_zones_config

    cfg = {"default_zone": "home", "zones": {"home": {"engine": "log", "retention_days": 30, "readers": ["alex"],
                                                      "location": {"kind": "memory"}}}}
    with pytest.raises(ValueError, match="retention_days is not implemented"):
        parse_zones_config(cfg)


def test_a_honcho_zone_refuses_an_encryption_it_would_ignore() -> None:
    zone = {"engine": "honcho", "readers": ["alex"],
            "location": {"kind": "local", "path": "x.db", "encryption": "aes-gcm", "key_env": "ONMYSAYSO_X_KEY"}}
    with pytest.raises(ValueError, match="does not encrypt"):
        parse_zones_config({"default_zone": "home", "zones": {"home": zone}})


def test_zone_time_window_crossing_midnight_matches_both_halves(tmp_path: Path) -> None:
    raw = base_zones_cfg(tmp_path)
    raw["rules"].append({
        "zone": "work",
        "time_window": {"days": ["Fri"], "start": "22:00", "end": "06:00", "tz": "America/New_York"},
    })
    router = ZoneRouter(parse_zones_config(raw))
    # 2026-12-18 is Friday (EST = UTC-5)
    fri_2159 = datetime.datetime(2026, 12, 19, 2, 59, tzinfo=datetime.UTC)
    fri_2300 = datetime.datetime(2026, 12, 19, 4, 0, tzinfo=datetime.UTC)
    sat_0200 = datetime.datetime(2026, 12, 19, 7, 0, tzinfo=datetime.UTC)
    sat_0600 = datetime.datetime(2026, 12, 19, 11, 0, tzinfo=datetime.UTC)
    assert router.select(TurnContext(utterance="hi", now=fri_2159)) == "home"
    assert router.select(TurnContext(utterance="hi", now=fri_2300)) == "work"
    assert router.select(TurnContext(utterance="hi", now=sat_0200)) == "work"
    assert router.select(TurnContext(utterance="hi", now=sat_0600)) == "home"


def test_forget_asked_from_away_deletes_only_visible_matching_notes(tmp_path: Path) -> None:
    roster = Roster.from_toml(ROSTER_CFG)
    cfg = parse_zones_config(base_zones_cfg(tmp_path))
    rt = make_zone_memory(cfg.zones["home"], roster, env={})
    try:
        store = rt.tool_store(roster)
        assert rt.storage is not None
        rt.storage.append(Event(session_id="s1", said_by="alex", kind="remember", text="dentist on Monday", visibility="household"))
        rt.storage.append(Event(session_id="s1", said_by="alex", kind="remember", text="private dentist note", visibility="person"))
        rt.storage.append(Event(session_id="s1", said_by="alex", kind="remember", text="buy milk", visibility="household"))

        away = Viewer("alex", local=False)
        assert store.forget({"query": "dentist"}, away) == 1
        local = Viewer("alex", local=True)
        left = sorted(e.text for e in store.search("dentist", local))
        assert left == ["private dentist note"]
        assert [e.text for e in store.search("milk", local)] == ["buy milk"]
    finally:
        rt.close()


def test_closing_zone_runtime_closes_its_writer(tmp_path: Path) -> None:
    roster = Roster.from_toml(ROSTER_CFG)
    cfg = parse_zones_config(base_zones_cfg(tmp_path))
    rt = make_zone_memory(cfg.zones["home"], roster, env={})
    closed: list[bool] = []
    orig_close = rt.writer.close
    rt.writer.close = lambda: (closed.append(True), orig_close())[1]  # type: ignore[method-assign]
    rt.close()
    assert closed == [True]
