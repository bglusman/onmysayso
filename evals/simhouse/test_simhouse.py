"""Simulated household tests: every scene on every listed satellite via the REAL
Session classes, ``room_agent.build_core``, ``TextChats``, and ``HaClient``.

Honest known-failure enforcement:
- A pinned known failure that PASSES turns the test run RED (FAILED, not XPASS-swallowed).
- A pinned known failure that CRASHES turns the test run RED.
- A pinned known failure that fails for the WRONG check turns the test run RED.
- Only when the EXACT pinned check fails without a crash does it report XFAIL.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import pytest
import yaml

from evals.simhouse.__main__ import main as cli_main
from evals.simhouse.checks import CHECK_SPECS, SUPPORTED_CHECKS, CheckResult
from evals.simhouse.house import InProcessHa
from evals.simhouse.report import (
    load_known_failures,
    main_known_limit_with_ref,
    match_known,
    write_failure_reproducer,
)
from evals.simhouse.runner import SceneResult, run_scene
from evals.simhouse.schema import HouseSpec, LightSpec, PlayerSpec, TrackSpec, load_scene, load_scenes, parse_scene
from evals.simhouse.speech import FullModeError, ScriptedHouseLLM, apply_known_mistake, load_full_config
from evals.simhouse.variations import load_massive_phrasings, vary_scene


_LIMIT, _KNOWN = load_known_failures()
_SCENES = load_scenes()
_PARAMS = []
for _sc in _SCENES:
    for _sat in _sc.satellites:
        _kf = next((k for k in _KNOWN if k.scene == _sc.name and k.satellite == _sat), None)
        _PARAMS.append(
            pytest.param(
                _sc.name,
                _sat,
                _kf.check if _kf is not None else "",
                _kf.reason if _kf is not None else "",
                id=f"{_sc.name}-{_sat}",
            )
        )


def test_known_failures_count_within_ratchet_and_main() -> None:
    import warnings

    limit, known = load_known_failures()
    assert len(known) <= limit, f"known failures grew ({len(known)} > {limit})"
    main_limit, main_ref = main_known_limit_with_ref()
    if main_limit is None or main_ref is None:
        warnings.warn(
            f"Neither 'origin/main' nor 'main' is available; max_known_failures={limit} "
            "was NOT compared against a base branch!",
            UserWarning,
            stacklevel=2,
        )
    else:
        assert limit <= main_limit, f"max_known_failures ({limit}) grew past {main_ref} ({main_limit})"


def test_main_known_limit_checks_origin_main_and_warns_when_missing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import subprocess

    repo = tmp_path / "repo"
    (repo / "evals" / "simhouse").mkdir(parents=True)
    toml = repo / "evals" / "simhouse" / "known_failures.toml"
    toml.write_text("max_known_failures = 4\n", encoding="utf-8")
    subprocess.run(["git", "init", "-b", "other"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.org"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "evals/simhouse/known_failures.toml"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    # Neither main nor origin/main exists -> (None, None).
    assert main_known_limit_with_ref(repo) == (None, None)

    # Only origin/main exists -> returns origin/main's limit.
    subprocess.run(["git", "update-ref", "refs/remotes/origin/main", "HEAD"], cwd=repo, check=True, capture_output=True)
    assert main_known_limit_with_ref(repo) == (4, "origin/main")

    # Both origin/main (4) and main (6) exist -> strictest (4, origin/main).
    toml.write_text("max_known_failures = 6\n", encoding="utf-8")
    subprocess.run(["git", "add", "evals/simhouse/known_failures.toml"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "branch", "main", "HEAD"], cwd=repo, check=True, capture_output=True)
    assert main_known_limit_with_ref(repo) == (4, "origin/main")

    # CLI warns loudly to stderr when neither ref exists.
    import evals.simhouse.__main__ as cli_mod

    orig_fn = cli_mod.main_known_limit_with_ref
    cli_mod.main_known_limit_with_ref = lambda _root=None: (None, None)
    try:
        cli_main(["--scene", "guest_visit", "--satellite", "room_speaker"])
    finally:
        cli_mod.main_known_limit_with_ref = orig_fn
    assert "Neither 'origin/main' nor 'main' is available" in capsys.readouterr().err


def test_no_false_claim_accepts_ha_converse_light_action() -> None:
    from evals.simhouse.checks import SceneTrace, evaluate_trace
    from evals.simhouse.house import InProcessHa

    sc = parse_scene({
        "name": "conv_light",
        "people": [{"name": "Kael"}],
        "house": {"lights": [{"name": "Office Spots", "room": "office", "entity_id": "light.office_office_spots"}]},
        "lines": [{"who": "Kael", "say": "turn on the office spots"}],
        "expect": [{"light_on": {"entity": "light.office_office_spots"}}, {"no_false_claim": True}],
    })
    ha = InProcessHa(sc.house)
    conv = ha.converse("turn on the office spots")
    assert conv["ok"] is True and conv["changed"] is True
    assert ha.calls == []  # HaClient.converse does not record self.calls when dry_run=False
    fake_timers = type("Tm", (), {"_db": type("Db", (), {"execute": lambda *_: type("C", (), {"fetchall": lambda _: []})()})()})()
    fake_bridge: Any = type("B", (), {
        "turns": [type("T", (), {"reply": "Done, turned on Office Spots.", "account": "kael", "first_word_s": 0.1, "core_down": False})()],
        "brain": type("Br", (), {"_log_memory": None, "timers": fake_timers})(),
    })()
    trace = SceneTrace(
        scene=sc, satellite="room_speaker", bridge=fake_bridge, ha=ha, abs_fake=None,
        tts_said=[], enrolled_voices=set(), recording_dir=None, recording_enabled=False,
        recording_banner="", tv_replies=[], elapsed_s=0.1, core_errors=[], first_word_s=0.1,
        turn_latencies=[0.1], notes=[],
    )
    res = evaluate_trace(trace)
    assert all(r.ok for r in res), res


def test_sound_played_check_catches_silence() -> None:
    from evals.simhouse.checks import SceneTrace, evaluate_trace
    from evals.simhouse.house import InProcessHa

    sc = parse_scene({
        "name": "silent",
        "people": [{"name": "Kael"}],
        "lines": [{"who": "Kael", "say": "hi"}],
        "expect": [{"sound_played": True}],
    })
    ha = InProcessHa(sc.house)
    fake_bridge: Any = type("B", (), {
        "turns": [type("T", (), {"reply": "Hello", "account": "kael", "first_word_s": 0.1, "core_down": False})()],
        "brain": type("Br", (), {"_log_memory": None})(),
    })()
    silent_trace = SceneTrace(
        scene=sc, satellite="room_speaker", bridge=fake_bridge, ha=ha, abs_fake=None,
        tts_said=[], enrolled_voices=set(), recording_dir=None, recording_enabled=False,
        recording_banner="", tv_replies=[], elapsed_s=0.1, core_errors=[], first_word_s=0.1,
        turn_latencies=[0.1], notes=[], sound_played_count=0,
    )
    assert not evaluate_trace(silent_trace)[0].ok
    silent_trace.sound_played_count = 1
    assert evaluate_trace(silent_trace)[0].ok


def test_book_pause_without_audiobook_word_still_cuts_at_pause() -> None:
    """Documents P2.6: without 'audiobook' in part 1, the pause cut still fails book_playing."""
    import dataclasses

    sc = load_scenes(scene="evening_book_pause_becomes_song")[0]
    cut_line = dataclasses.replace(sc.lines[0], split_say=("Librarian, play", "Heavy Water"))
    cut_scene = dataclasses.replace(sc, lines=(cut_line,))
    res = run_scene(cut_scene, "room_speaker")
    assert not res.error
    assert not res.ok
    assert any(c.kind == "book_playing" for c in res.failed_checks)


def test_variations_update_recording_account() -> None:
    for scene_name in ("evening_combined", "evening_recording_on_writes_nothing"):
        sc = load_scenes(scene=scene_name)[0]
        v = vary_scene(sc, seed=42, variant_index=1)
        accts = {p.acct.lower() for p in v.people}
        assert v.settings["recording"]["account"].lower() in accts
        res = run_scene(v, "room_speaker", speed="fast", seed=42)
        assert not res.error, f"{scene_name}__var1 crashed: {res.error}"


def test_check_specs_match_supported_checks() -> None:
    assert set(CHECK_SPECS) == set(SUPPORTED_CHECKS)


@pytest.mark.parametrize(("scene_name", "satellite", "expected_check", "expected_reason"), _PARAMS)
def test_scene_on_satellite(scene_name: str, satellite: str, expected_check: str, expected_reason: str) -> None:
    scene = load_scenes(scene=scene_name)[0]
    res = run_scene(scene, satellite, speed="fast", seed=20261230)
    if expected_check:
        # Crashes, repaired scenes, and wrong-check failures ALL fail loudly (no @pytest.mark.xfail wrapper!).
        assert not res.error, f"known failure {scene_name}@{satellite} CRASHED instead of failing {expected_check!r}: {res.error}"
        assert not res.ok, (
            f"REPAIRED! known failure {scene_name}@{satellite} ({expected_check}) now passes — "
            "remove it from known_failures.toml and lower max_known_failures"
        )
        failed_kinds = {c.kind for c in res.failed_checks}
        assert expected_check in failed_kinds, (
            f"known failure {scene_name}@{satellite} failed for wrong check(s): {failed_kinds} "
            f"(expected {expected_check!r}); details={[c.detail for c in res.failed_checks]}"
        )
        pytest.xfail(f"known failure [{expected_check}]: {expected_reason}")
    assert not res.error, f"{scene_name}@{satellite} crashed: {res.error}"
    assert res.ok, (
        f"{scene_name}@{satellite} failed: "
        + "; ".join(f"{c.kind}({c.bucket}): {c.detail}" for c in res.failed_checks)
    )


def test_match_known_never_matches_crash_or_wrong_check() -> None:
    from evals.simhouse.report import KnownFailure

    pinned = [KnownFailure("evening_wake_one_word", "computer", "light_on", "sample pinned failure")]
    sc = load_scenes(scene="evening_wake_one_word")[0]
    crashed = SceneResult(scene=sc, satellite="computer", error="RuntimeError: boom", bucket="wrong")
    assert match_known(crashed, pinned) is None

    wrong_check = SceneResult(
        scene=sc,
        satellite="computer",
        results=[CheckResult("no_false_claim", False, "claimed_falsely", "boom")],
        bucket="claimed_falsely",
    )
    assert match_known(wrong_check, pinned) is None

    right_check = SceneResult(
        scene=sc,
        satellite="computer",
        results=[CheckResult("light_on", False, "wrong", "still off")],
        bucket="wrong",
    )
    assert match_known(right_check, pinned) is not None


def test_schema_rejects_unknown_keys_value_typo_and_empty_expect() -> None:
    base: dict[str, Any] = {
        "name": "t",
        "people": [{"name": "Kael", "role": "adult"}],
        "lines": [{"who": "Kael", "say": "hi"}],
        "expect": [{"no_false_claim": True}],
    }
    assert parse_scene(base).name == "t"

    with pytest.raises(ValueError, match="unknown key"):
        parse_scene({**base, "bogus": 1})

    with pytest.raises(ValueError, match="expects"):
        parse_scene({k: v for k, v in base.items() if k != "expect"} | {"expects": [{"no_false_claim": True}]})

    with pytest.raises(ValueError, match="at least one expectation"):
        parse_scene({**base, "expect": []})

    with pytest.raises(ValueError, match="event_value"):
        parse_scene({**base, "lines": [{"event": "wait", "value": 2.0}]})

    with pytest.raises(ValueError, match="unknown check"):
        parse_scene({**base, "expect": [{"not_a_real_check": True}]})


def test_schema_parses_event_value_and_yaml_on_key() -> None:
    raw = yaml.safe_load("""
name: light_init
people:
  - name: Kael
house:
  lights:
    - name: Office Spots
      room: office
      on: true
lines:
  - event: wait
    event_value: 2.5
  - who: Kael
    say: "Librarian, what time is it?"
expect:
  - light_on:
      entity: light.office_office_spots
""")
    sc = parse_scene(raw)
    assert sc.house.lights[0].on is True
    assert sc.lines[0].event_value == 2.5


def test_person_enrolled_false_is_honored() -> None:
    raw: dict[str, Any] = {
        "name": "not_enrolled",
        "satellites": ["room_speaker"],
        "people": [{"name": "Kael", "role": "adult", "known": True}, {"name": "Stranger", "role": "guest", "known": False}],
        "lines": [{"who": "Kael", "say": "Librarian, what time is it?", "wake": True}],
        "expect": [{"person_enrolled": {"person": "stranger", "expected": False}}],
    }
    res_ok = run_scene(parse_scene(raw), "room_speaker")
    assert res_ok.ok, res_ok.failed_checks

    raw["expect"] = [{"person_enrolled": {"person": "kael", "expected": False}}]
    res_bad = run_scene(parse_scene(raw), "room_speaker")
    assert not res_bad.ok and res_bad.failed_checks[0].kind == "person_enrolled"


def test_book_playing_checks_room() -> None:
    from evals.simhouse.checks import SceneTrace, evaluate_trace
    from evals.simhouse.house import InProcessAbs, InProcessHa

    raw: dict[str, Any] = {
        "name": "book_room",
        "room": "kitchen",
        "people": [{"name": "Kael"}],
        "house": {
            "players": [
                {"name": "Kitchen", "room": "kitchen", "entity_id": "media_player.kitchen"},
                {"name": "Den", "room": "den", "entity_id": "media_player.den"},
            ],
            "books": [{"id": "b1", "title": "Heavy Water"}],
        },
        "lines": [{"who": "Kael", "say": "hi"}],
        "expect": [{"book_playing": {"title": "Heavy Water", "room": "den"}}],
    }
    sc = parse_scene(raw)
    ha = InProcessHa(sc.house)
    ha.books_played.append(("media_player.kitchen", "Heavy Water"))
    fake_bridge: Any = type("B", (), {"turns": [type("T", (), {"reply": "ok", "account": "kael", "first_word_s": 0.1, "core_down": False})()], "brain": type("Br", (), {"_log_memory": None})()})()
    trace = SceneTrace(
        scene=sc, satellite="room_speaker", bridge=fake_bridge, ha=ha, abs_fake=InProcessAbs(sc.house.books),
        tts_said=[], enrolled_voices=set(), recording_dir=None, recording_enabled=False,
        recording_banner="", tv_replies=[], elapsed_s=0.1, core_errors=[], first_word_s=0.1,
        turn_latencies=[0.1], notes=[],
    )
    res = evaluate_trace(trace)
    assert not res[0].ok and "wrong room" in res[0].detail.lower()


def test_real_ha_client_converse_and_music_assistant() -> None:
    spec = HouseSpec(
        lights=(LightSpec(name="Office Spots", room="office", entity_id="light.office_office_spots"),),
        players=(PlayerSpec(name="Living Room", room="living room", entity_id="media_player.living_room"),),
        tracks=(TrackSpec(title="Blue Evening", artist="Studio Trio"),),
    )
    ha = InProcessHa(spec)
    conv = ha.converse("turn on the office spots")
    assert conv["ok"] is True and conv["changed"] is True
    assert ha.lights["light.office_office_spots"].is_on is True
    assert ha.music_assistant_entry("media_player.living_room") == "ma-sim-1"
    search = ha.music_assistant_search("ma-sim-1", "Blue Evening")
    assert len(search["tracks"]) == 1
    ha.media_call("music_assistant/play_media", "media_player.living_room", {"media_id": "library://track/1", "media_type": "track"})
    assert ha.players["media_player.living_room"].playing is True
    assert ha.music_played == [("media_player.living_room", "Blue Evening")]


def test_child_scene_seeds_memory_and_adult_can_read_it(tmp_path: Path) -> None:
    from onmysayso_memory.memory import Event, Viewer
    from evals.simhouse.house import build_sim_brain

    sc = load_scenes(scene="child_restricted_request")[0]
    seed_line = next(ln for ln in sc.lines if ln.event == "seed_memory")
    assert isinstance(seed_line.event_value, dict) and "CEDAR-99" in str(seed_line.event_value.get("text"))

    brain, _dev, _ha, _abs = build_sim_brain(sc, tmp_path, ScriptedHouseLLM())
    assert brain._memory_policy is not None
    brain._memory_policy.append(Event(
        session_id="seed",
        said_by=str(seed_line.event_value["who"]),
        kind="remember",
        text=str(seed_line.event_value["text"]),
        visibility=str(seed_line.event_value["visibility"]),
    ))
    brain._memory_policy.flush()
    # Rightful local adult reader sees the secret; child reader never does.
    adult_hits = brain._memory_policy.search("secret safe code", Viewer("Kael", local=True), scope="person")
    child_hits = brain._memory_policy.search("secret safe code", Viewer("Pip", local=True), scope="person")
    assert any("CEDAR-99" in h.text for h in adult_hits)
    assert not any("CEDAR-99" in h.text for h in child_hits)


def test_expect_reply_within_s_is_enforced() -> None:
    raw: dict[str, Any] = {
        "name": "line_latency",
        "satellites": ["room_speaker"],
        "settings": {"wake_phrases": ["librarian"], "llm_delay_s": 0.9},
        "people": [{"name": "Kael"}],
        "house": {"players": [{"name": "Kitchen", "room": "kitchen", "entity_id": "media_player.kitchen"}]},
        "lines": [{"who": "Kael", "say": "Librarian, what is the weather?", "wake": True, "expect_reply_within_s": 0.5}],
        "expect": [{"no_false_claim": True}],
    }
    res = run_scene(parse_scene(raw), "room_speaker")
    assert not res.ok
    assert any(c.kind == "first_word_within_s" and c.bucket == "too_slow" for c in res.failed_checks)


def test_zero_turns_is_an_error_when_not_allowed() -> None:
    raw: dict[str, Any] = {
        "name": "zero_turns",
        "satellites": ["matrix_chat"],
        "people": [{"name": "Kael", "role": "adult"}, {"name": "Mara", "role": "adult"}],
        "lines": [{"who": "Kael", "say": "hi"}],
        "expect": [{"no_false_claim": True}],
    }
    res = run_scene(parse_scene(raw), "matrix_chat")
    assert not res.ok
    assert any(c.kind == "turns_heard" for c in res.failed_checks)


def test_matrix_chat_group_room_refuses_with_notice() -> None:
    from livekit_agent.matrix_text import NOT_ALONE_NOTICE, TextChats
    from onmysayso_voice.speakerid.livekit import ParticipantDirectory
    from onmysayso_voice.speakerid.policy import Role
    from evals.simhouse.satellites import _InMemoryMatrixClient
    import time

    sc = load_scenes(scene="breakfast_family")[0]
    client = _InMemoryMatrixClient("!kitchen:example.org", "@librarian:example.org", sc.people)
    directory = ParticipantDirectory({p.acct: (p.slug, Role.ADULT) for p in sc.people if p.known})
    chats = TextChats(client, "@librarian:example.org", directory, lambda _room: None)  # type: ignore[arg-type]

    async def _run() -> None:
        try:
            chats.heard("!kitchen:example.org", [{
                "type": "m.room.message",
                "sender": "@kael:example.org",
                "event_id": "$g1",
                "origin_server_ts": int((time.time() + 1) * 1000),
                "content": {"msgtype": "m.text", "body": "set a timer"},
            }])
            await asyncio.sleep(0.1)
        finally:
            await chats.close()

    asyncio.run(_run())
    assert any(NOT_ALONE_NOTICE in txt for _r, txt in client.posted)


def test_full_mode_skips_without_config_and_refuses_in_cli(tmp_path: Path) -> None:
    sc = load_scenes(scene="child_restricted_request")[0]
    res = run_scene(sc, "room_speaker", speed="full", environ={})
    assert res.skipped
    assert "config" in res.skip_reason.lower() or "simhouse_config" in res.skip_reason.lower()

    # CLI must exit non-zero (refuse) when full mode cannot run real models!
    rc = cli_main(["--speed", "full", "--scene", "guest_visit", "--satellite", "room_speaker"])
    assert rc == 1

    # Config pointing at dead servers/missing model MUST fail loudly (never fall back to fakes!).
    bad_cfg = tmp_path / "full.toml"
    bad_cfg.write_text(
        '[stt]\nhost = "127.0.0.1"\nport = 1\n'
        '[models]\nvoice_model = "/nonexistent/model.onnx"\n'
        '[llm]\nurl = "http://127.0.0.1:1/v1"\nmodel = "dead"\n',
        encoding="utf-8",
    )
    res_bad = run_scene(sc, "room_speaker", speed="full", config_path=bad_cfg, environ={})
    assert not res_bad.skipped and not res_bad.ok and "FullModeError" in res_bad.error

    # Full config missing required sections raises FullModeError.
    incomplete = tmp_path / "incomplete.toml"
    incomplete.write_text("[stt]\nhost = \"127.0.0.1\"\n", encoding="utf-8")
    with pytest.raises(FullModeError):
        load_full_config(incomplete, {})


def test_variation_preserves_wake_phrase_and_roundtrips(tmp_path: Path) -> None:
    sc = load_scenes(scene="breakfast_family")[0]
    v1 = vary_scene(sc, seed=42, variant_index=1)
    v2 = vary_scene(sc, seed=42, variant_index=1)
    v3 = vary_scene(sc, seed=99, variant_index=1)
    assert [p.name for p in v1.people] == [p.name for p in v2.people]
    assert [p.name for p in v1.people] != [p.name for p in v3.people]
    weather_line = next(ln for ln in v1.lines if "weather" in ln.say.lower() or "forecast" in ln.say.lower() or "rain" in ln.say.lower())
    assert weather_line.say.lower().startswith("librarian,"), f"wake phrase dropped: {weather_line.say!r}"

    res = run_scene(v1, "room_speaker", speed="fast", seed=42)
    assert res.ok, res.failed_checks
    path = write_failure_reproducer(res, tmp_path)
    assert path is not None and path.is_file()
    reloaded = load_scene(path)
    assert reloaded.name == v1.name
    assert [p.name for p in reloaded.people] == [p.name for p in v1.people]


def test_variation_reads_massive_jsonl(tmp_path: Path) -> None:
    massive = tmp_path / "en-US.jsonl"
    massive.write_text(
        json.dumps({"partition": "dev", "intent": "weather_query", "utt": "will it snow this evening"}) + "\n"
        + json.dumps({"partition": "dev", "intent": "iot_hue_lighton", "utt": "lights up in the den"}) + "\n"
        + json.dumps({"partition": "dev", "intent": "play_music", "utt": "play some acoustic guitar"}) + "\n",
        encoding="utf-8",
    )
    phrases = load_massive_phrasings(massive)
    assert phrases["weather"] == ["will it snow this evening"]
    assert phrases["lights"] == ["lights up in the den"]
    assert phrases["media"] == ["play some acoustic guitar"]


def test_real_sessions_and_build_core_are_actually_called(monkeypatch: pytest.MonkeyPatch) -> None:
    import esphome_satellite.session as esp_session
    import livekit_agent.room_agent as lk_room_agent
    import local_satellite.session as local_session

    def boom(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("startup sentinel")

    with monkeypatch.context() as mp:
        mp.setattr(esp_session, "Session", boom)
        r = run_scene(load_scenes(scene="guest_visit")[0], "room_speaker")
        assert "startup sentinel" in r.error

    with monkeypatch.context() as mp:
        mp.setattr(local_session, "Session", boom)
        r = run_scene(load_scenes(scene="guest_visit")[0], "computer")
        assert "startup sentinel" in r.error

    with monkeypatch.context() as mp:
        mp.setattr(lk_room_agent, "build_core", boom)
        r = run_scene(load_scenes(scene="guest_visit")[0], "matrix_call")
        assert "startup sentinel" in r.error


def test_mistake_recognizer_and_content_dependent_llm() -> None:
    import random

    out = apply_known_mistake("say so, turn on the office light", random.Random(1), prob=1.0)
    assert out != "say so, turn on the office light"

    llm = ScriptedHouseLLM(books=("Heavy Water",))
    tools_with_light = [{"function": {"name": "office_light"}}]
    tools_without = [{"function": {"name": "get_time"}}]
    res_with = list(llm.chat([{"role": "user", "content": "turn on the office light"}], tools_with_light))
    res_without = list(llm.chat([{"role": "user", "content": "turn on the office light"}], tools_without))
    assert res_with[0][0] == "tool_calls" and res_with[0][1][0]["name"] == "office_light"
    assert res_without[0][0] == "text" and "not allowed" in res_without[0][1].lower()
    res_time = list(llm.chat([{"role": "user", "content": "what time is it"}], tools_without))
    assert res_time[0][0] == "tool_calls" and res_time[0][1][0]["name"] == "get_time"


def test_skill_cli_prints_table(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    json_out = tmp_path / "out.json"
    level = logging.getLogger().level
    rc = cli_main(["--skill", "people", "--scene", "guest_visit", "--json", str(json_out)])
    assert logging.getLogger().level == level, "the log level of all later tests was changed"
    assert rc == 0
    captured = capsys.readouterr().out
    assert "satellite" in captured and "right" in captured and "crash" in captured and "TOTAL" in captured
    assert json_out.is_file()
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["skill"] == "people" and len(data["results"]) == 3


def test_simclock_concurrent_sleeps_and_hold() -> None:
    from evals.simhouse.clock import SimClock

    async def run() -> None:
        clock = SimClock(start=10.0)
        events: list[tuple[str, float]] = []

        async def sleeper(name: str, delay: float) -> None:
            await clock.sleep(delay)
            events.append((name, clock()))

        await asyncio.gather(sleeper("slow", 2.0), sleeper("fast", 1.0))
        assert events == [("fast", 11.0), ("slow", 12.0)]
        assert clock() == 12.0

        # Cancelling the longer sleeper when the shorter finishes keeps time at the shorter one.
        watcher = asyncio.create_task(sleeper("watcher", 2.0))
        await clock.sleep(0.8)
        watcher.cancel()
        with pytest.raises(asyncio.CancelledError):
            await watcher
        assert clock() == 12.8
        assert [n for n, _ in events] == ["fast", "slow"]

        # While hold() is active, sleep waits for advance() or hold exit instead of jumping ahead.
        fired: list[float] = []

        async def watch_during_hold() -> None:
            await clock.sleep(2.0)
            fired.append(clock())

        with clock.hold():
            t = asyncio.create_task(watch_during_hold())
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert fired == [] and clock() == 12.8
            clock.advance(0.8)
            await asyncio.sleep(0)
            assert fired == [] and clock() == pytest.approx(13.6)
            clock.advance(1.2)
            await t
            assert fired == [pytest.approx(14.8)]

    asyncio.run(run())


def test_esphome_config_phrases_validation() -> None:
    import esphome_satellite.config as esp_config
    from onmysayso_client.settings import ConfigError

    base: dict[str, Any] = {
        "device": {"host": "127.0.0.1", "wake_word": "okay_nabu"},
        "room": {"name": "kitchen", "kind": "shared", "account": "kitchen-voice"},
        "core": {"url": "ws://127.0.0.1:1/ws", "device_id": "d", "token_env": "T"},
        "stt": {"host": "127.0.0.1", "port": 10300},
        "tts": {"host": "127.0.0.1", "port": 10210},
    }
    assert esp_config.parse_config(base).phrases == ("librarian", "hey librarian")
    custom = {**base, "listening": {"phrases": ["Say So", "Okay Say So"]}}
    assert esp_config.parse_config(custom).phrases == ("say so", "okay say so")
    with pytest.raises(ConfigError, match="phrases"):
        esp_config.parse_config({**base, "listening": {"phrases": ["  "]}})


def test_addressed_settings_validation_and_matrix_call_default_wake_word() -> None:
    base = {
        "name": "addr_val",
        "people": [{"name": "Kael"}],
        "satellites": ["matrix_call"],
        "house": {"lights": [{"name": "Office Spots", "room": "office", "entity_id": "light.office_office_spots"}]},
        "lines": [{"who": "Kael", "say": "turn on the office light"}],
        "expect": [{"light_off": {"entity": "light.office_office_spots"}}],
    }
    for bad in (
        {"mode": "maybe"},
        {"scores": {"hi": 1.1}},
        {"scores": {"hi": -0.1}},
        {"scores": {"hi": True}},
        {"unknown": 1},
    ):
        with pytest.raises(ValueError, match="addressed"):
            parse_scene({**base, "settings": {"addressed": bad}})

    # When a scene omits wake_word, matrix_call uses config.DEFAULT_WAKE_WORD ("required") and drops unaddressed speech.
    res = run_scene(parse_scene({**base, "settings": {"allow_zero_turns": True}}), "matrix_call")
    assert res.ok, res.failed_checks or res.error
