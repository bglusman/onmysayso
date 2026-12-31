"""Tests for ``evals.simhouse.moments`` (moment -> local scene -> nightly replay) and ``deploy/nightly-replay``."""

from __future__ import annotations

import json
import os
import socket
import stat
from pathlib import Path
from typing import Any

import pytest

from evals.simhouse.checks import CheckResult
from evals.simhouse.moments import (
    LATEST_SUMMARY_FILENAME,
    LOCAL_SCENES_SUBDIR,
    MOMENTS_SUBDIR,
    REPORTS_SUBDIR,
    ShouldChoice,
    _isolated_environ,
    _load_optional_household_policy,
    build_scene_from_moment,
    check_full_llm_allowed,
    load_moment,
    main as moments_main,
    run_local_scenes,
)
from evals.simhouse.runner import SceneResult, run_scene
from evals.simhouse.schema import load_scene, parse_scene
from evals.simhouse.speech import FullModeConfig

MID_1 = "aabbccddeeff"
MID_2 = "112233445566"
MID_3 = "0123456789ab"


def _write_moment(
    state_dir: Path,
    mid: str = MID_1,
    *,
    heard: str = "turn on the kitchen light",
    reply: str = "Turned on Kitchen.",
    note: str = "",
    via: str = "matrix_chat",
    person: str = "Kael",
    role: str = "adult",
    place: str = "home",
    room: str = "kitchen",
    mode: str = "normal",
    ts: str = "2026-12-30T21:15:00",
    prior_turns: list[dict[str, Any]] | None = None,
) -> Path:
    folder = state_dir / MOMENTS_SUBDIR
    folder.mkdir(parents=True, exist_ok=True)
    os.chmod(folder, 0o700)
    turns = list(prior_turns or [])
    turns.append({
        "ts": ts,
        "heard": heard,
        "reply": reply,
        "tools": ["home_assistant"],
        "via": via,
        "outcome": "replied",
        "addressed": "direct",
        "mode": mode,
    })
    payload = {
        "version": 1,
        "id": mid,
        "ts": ts,
        "place": place,
        "device_id": "dev-1",
        "room": room,
        "person": person,
        "role": role,
        "note": note,
        "code": "abc1234",
        "turns": turns,
    }
    path = folder / f"{mid}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.chmod(path, 0o600)
    return path


def test_list_show_delete_and_id_validation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write_moment(tmp_path, MID_1, heard="turn on the kitchen light", note="I meant stay quiet")
    assert moments_main(["list", "--state-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "[new]" in out and MID_1 in out and "home/kitchen" in out

    assert moments_main(["show", MID_1, "--state-dir", str(tmp_path)]) == 0
    shown = capsys.readouterr().out
    assert "never turned into an expectation" in shown
    assert "I meant stay quiet" in shown
    assert "(marked)" in shown

    for bad in ("../secret", "short", "AABBCCDDEEFF", "aabbccddeefg"):
        assert moments_main(["show", bad, "--state-dir", str(tmp_path)]) == 2
        assert "invalid moment id" in capsys.readouterr().err

    assert moments_main(["delete", MID_1, "--state-dir", str(tmp_path)]) == 0
    assert not (tmp_path / MOMENTS_SUBDIR / f"{MID_1}.json").exists()
    assert moments_main(["delete", MID_1, "--state-dir", str(tmp_path)]) == 1


def test_symlinks_are_refused(tmp_path: Path) -> None:
    secret = tmp_path / "secret.json"
    secret.write_text('{"version":1}', encoding="utf-8")
    moments_dir = tmp_path / MOMENTS_SUBDIR
    moments_dir.mkdir(parents=True)
    link = moments_dir / f"{MID_1}.json"
    link.symlink_to(secret)

    with pytest.raises(ValueError, match="symlink"):
        load_moment(tmp_path, MID_1)
    assert moments_main(["delete", MID_1, "--state-dir", str(tmp_path)]) == 2
    assert secret.exists()

    scenes_dir = tmp_path / LOCAL_SCENES_SUBDIR
    real_scenes = tmp_path / "real_scenes"
    real_scenes.mkdir()
    scenes_dir.symlink_to(real_scenes)
    assert moments_main(["run", "--state-dir", str(tmp_path)]) == 2


def test_note_is_never_turned_into_an_expectation(tmp_path: Path) -> None:
    _write_moment(
        tmp_path,
        MID_1,
        heard="hello there",
        note="please turn on the garage light and play jazz",
    )
    moment = load_moment(tmp_path, MID_1)
    scene = build_scene_from_moment(moment, ShouldChoice.SET_TIMER, value="tea")
    assert [e.kind for e in scene.expect] == ["timer_count"]
    assert scene.expect[0].params == {"count": 1, "label": "tea"}
    assert scene.house.lights == ()
    assert scene.house.tracks == ()


def test_make_runs_once_saves_when_failing_and_refuses_when_passing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Failing moment: user said "turn on the kitchen light", adult says it should have done nothing.
    _write_moment(tmp_path, MID_1, heard="turn on the kitchen light", place="cabin", room="kitchen")
    rc = moments_main(["make", MID_1, "--should", "did nothing", "--state-dir", str(tmp_path)])
    assert rc == 0, capsys.readouterr()
    out = capsys.readouterr().out
    scene_path = tmp_path / LOCAL_SCENES_SUBDIR / f"{MID_1}.yaml"
    assert scene_path.is_file()
    assert "failed as expected" in out
    assert stat.S_IMODE((tmp_path / LOCAL_SCENES_SUBDIR).stat().st_mode) == 0o700
    assert stat.S_IMODE(scene_path.stat().st_mode) == 0o600
    sc = load_scene(scene_path)
    assert sc.place == "cabin"
    assert sc.lines[-1].stt_as == "turn on the kitchen light"

    # Passing moment: user said "hello there", adult says it should have done nothing -> must NOT be saved!
    _write_moment(tmp_path, MID_2, heard="hello there")
    rc_pass = moments_main(["make", MID_2, "--should", "did nothing", "--state-dir", str(tmp_path)])
    assert rc_pass == 1
    out_pass = capsys.readouterr().out
    assert "PASSED" in out_pass and "NOT counted or saved" in out_pass
    assert not (tmp_path / LOCAL_SCENES_SUBDIR / f"{MID_2}.yaml").exists()


def test_make_plain_word_choices_map_to_deterministic_checks(tmp_path: Path) -> None:
    _write_moment(tmp_path, MID_1, heard="hello there", person="Kael", role="adult")
    moment = load_moment(tmp_path, MID_1)

    cases: list[tuple[ShouldChoice, str | None, str]] = [
        (ShouldChoice.DID_NOTHING, None, "light_off"),
        (ShouldChoice.LIGHT_ON, "Kitchen Lamp", "light_on"),
        (ShouldChoice.LIGHT_OFF, "Kitchen Lamp", "light_off"),
        (ShouldChoice.SET_TIMER, "pasta", "timer_count"),
        (ShouldChoice.PLAYED, "Blue Evening", "music_playing_in"),
        (ShouldChoice.DID_NOT_ANSWER, None, "turn_count_at_most"),
        (ShouldChoice.ANSWERED_WRONG_PERSON, "Mara", "person_recognized_as"),
        (ShouldChoice.DID_NOT_SAY, "heard", "wording_excludes"),
    ]
    for choice, val, expected_kind in cases:
        m = load_moment(tmp_path, MID_1)
        if choice is ShouldChoice.DID_NOTHING:
            _write_moment(tmp_path, MID_2, heard="turn on the kitchen light", person="Kael", role="adult")
            m = load_moment(tmp_path, MID_2)
        sc = build_scene_from_moment(m, choice, value=val)
        assert expected_kind in {e.kind for e in sc.expect}
        res = run_scene(sc, sc.satellites[0], speed="fast", seed=20261230, environ={})
        assert not res.error, f"{choice}: crashed with {res.error}"
        assert not res.ok, f"{choice}: expected failure"

    for needs_val in (
        ShouldChoice.LIGHT_ON,
        ShouldChoice.LIGHT_OFF,
        ShouldChoice.PLAYED,
        ShouldChoice.ANSWERED_WRONG_PERSON,
        ShouldChoice.DID_NOT_SAY,
    ):
        with pytest.raises(ValueError, match="--value"):
            build_scene_from_moment(moment, needs_val, value=None)


def test_make_does_not_save_on_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import evals.simhouse.moments as mod

    _write_moment(tmp_path, MID_1, heard="turn on the kitchen light")
    monkeypatch.setattr(
        mod,
        "run_scene",
        lambda scene, sat, **_: SceneResult(scene=scene, satellite=sat, error="BoomError: crash"),
    )
    rc = moments_main(["make", MID_1, "--should", "did-nothing", "--state-dir", str(tmp_path)])
    assert rc == 2
    assert "ERROR" in capsys.readouterr().err
    assert not (tmp_path / LOCAL_SCENES_SUBDIR / f"{MID_1}.yaml").exists()


def test_scene_place_is_passed_to_core_brain() -> None:
    sc = parse_scene({
        "name": "cabin_scene",
        "place": "cabin",
        "room": "kitchen",
        "satellites": ["matrix_chat"],
        "people": [{"name": "Kael", "role": "adult"}],
        "house": {"lights": [{"name": "Kitchen Light", "room": "kitchen", "on": False}]},
        "lines": [{"who": "Kael", "say": "turn on the kitchen light"}],
        "expect": [{"light_on": {"target": "Kitchen Light"}}],
    })
    assert sc.place == "cabin"
    res = run_scene(sc, "matrix_chat", speed="fast", seed=20261230, environ={})
    assert res.ok, res.failed_checks

    with pytest.raises(ValueError, match="invalid place"):
        parse_scene({
            "name": "bad_place",
            "place": "Bad Place!",
            "people": [{"name": "Kael"}],
            "lines": [{"who": "Kael", "say": "hi"}],
            "expect": [{"turn_count_at_least": {"count": 1}}],
        })


def test_full_mode_retries_three_times_and_classifies_flaky_failing_passing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import evals.simhouse.moments as mod

    for mid in (MID_1, MID_2, MID_3):
        _write_moment(tmp_path, mid, heard="turn on the kitchen light")
        assert moments_main(["make", mid, "--should", "did-nothing", "--state-dir", str(tmp_path)]) == 0

    cfg_path = tmp_path / "full.toml"
    cfg_path.write_text(
        '[stt]\nhost = "127.0.0.1"\nport = 10300\n'
        '[models]\nvoice_model = "fake.onnx"\n'
        '[llm]\nurl = "http://127.0.0.1:8080/v1"\nmodel = "local-m"\n',
        encoding="utf-8",
    )

    outcomes: dict[str, list[bool]] = {
        f"moment_{MID_1}": [True],               # passing (1 try)
        f"moment_{MID_2}": [False, True],        # flaky (2 tries)
        f"moment_{MID_3}": [False, False, False],  # failing (3 tries)
    }
    calls: dict[str, int] = {}

    def fake_runner(scene: Any, sat: str, **_: Any) -> SceneResult:
        idx = calls.get(scene.name, 0)
        calls[scene.name] = idx + 1
        ok = outcomes[scene.name][idx]
        if ok:
            return SceneResult(scene=scene, satellite=sat, results=[CheckResult("light_off", True, "right", "ok")])
        return SceneResult(scene=scene, satellite=sat, results=[CheckResult("light_off", False, "wrong", "on")])

    monkeypatch.setattr(mod, "run_scene", fake_runner)
    report = run_local_scenes(tmp_path, mode="full", config_path=cfg_path, today="2026-12-31", scene_runner=fake_runner)

    by_id = {s["id"]: s for s in report["scenes"]}
    assert by_id[MID_1]["status"] == "passing" and by_id[MID_1]["tries"] == 1
    assert by_id[MID_2]["status"] == "flaky" and by_id[MID_2]["tries"] == 2
    assert by_id[MID_3]["status"] == "failing" and by_id[MID_3]["tries"] == 3
    assert report["summary_line"] == "1 passing, 1 failing, 1 flaky"

    date_report = tmp_path / REPORTS_SUBDIR / "2026-12-31.json"
    summary_path = tmp_path / REPORTS_SUBDIR / LATEST_SUMMARY_FILENAME
    assert date_report.is_file() and summary_path.is_file()
    assert stat.S_IMODE(summary_path.stat().st_mode) == 0o600
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert "note" not in summary_path.read_text(encoding="utf-8")
    assert "heard" not in summary_path.read_text(encoding="utf-8")
    assert summary["summary_line"] == "1 passing, 1 failing, 1 flaky"


def test_full_mode_llm_privacy_gate_refuses_hosted_unless_household_allows(tmp_path: Path) -> None:
    local_cfg = FullModeConfig(stt_host="127.0.0.1", stt_port=10300, voice_model="v", llm_url="http://127.0.0.1:8080/v1", llm_model="m")
    hosted_cfg = FullModeConfig(
        stt_host="127.0.0.1", stt_port=10300, voice_model="v",
        llm_url="https://api.example.com/v1", llm_model="m", llm_api_key_env="HOSTED_KEY",
    )

    adult_sc = parse_scene({
        "name": "a", "people": [{"name": "Kael", "role": "adult"}],
        "lines": [{"who": "Kael", "say": "hi"}], "expect": [{"turn_count_at_least": {"count": 1}}],
    })
    child_sc = parse_scene({
        "name": "c", "people": [{"name": "Pip", "role": "child"}],
        "lines": [{"who": "Pip", "say": "hi"}], "expect": [{"turn_count_at_least": {"count": 1}}],
    })
    guest_sc = parse_scene({
        "name": "g", "people": [{"name": "Visitor", "role": "guest"}],
        "lines": [{"who": "Visitor", "say": "hi"}], "expect": [{"turn_count_at_least": {"count": 1}}],
    })

    # Local always allowed even without household config.
    assert check_full_llm_allowed(child_sc, local_cfg, None)[0] is True

    # Hosted refused without household config.
    assert check_full_llm_allowed(adult_sc, hosted_cfg, None)[0] is False

    # Household config with unset secret env vars still loads cleanly for hosted policy check.
    hh_file = tmp_path / "household.json"
    hh_file.write_text(json.dumps({
        "version": 1,
        "state_dir": str(tmp_path),
        "llm": {"url": "http://127.0.0.1:8080/v1", "model": "local"},
        "hosted": {"url": "https://api.example.com/v1", "model": "cloud", "prefer": True, "api_key_env": "UNSET_HOSTED_KEY"},
        "ha": {"url": "http://127.0.0.1:8123", "token_env": "UNSET_HA_TOKEN"},
    }), encoding="utf-8")
    hh_pol = _load_optional_household_policy(hh_file)
    assert check_full_llm_allowed(adult_sc, hosted_cfg, hh_pol, moment_mode="normal")[0] is True
    assert check_full_llm_allowed(adult_sc, hosted_cfg, hh_pol, moment_mode="private")[0] is False
    assert check_full_llm_allowed(adult_sc, hosted_cfg, hh_pol, moment_mode="off_the_record")[0] is False
    assert check_full_llm_allowed(child_sc, hosted_cfg, hh_pol)[0] is False
    assert check_full_llm_allowed(guest_sc, hosted_cfg, hh_pol)[0] is False

    # Mismatched hosted URL refused.
    other_hosted = FullModeConfig(stt_host="127.0.0.1", stt_port=10300, voice_model="v", llm_url="https://other.example.com/v1", llm_model="m")
    assert check_full_llm_allowed(adult_sc, other_hosted, hh_pol)[0] is False

    # prefer=false refused.
    hh_file.write_text(json.dumps({
        "version": 1,
        "hosted": {"url": "https://api.example.com/v1", "model": "cloud", "prefer": False},
    }), encoding="utf-8")
    assert check_full_llm_allowed(adult_sc, hosted_cfg, _load_optional_household_policy(hh_file))[0] is False

    # Custom Lua policy keeping everyone local overrides hosted.prefer=true.
    lua_file = tmp_path / "local_only.lua"
    lua_file.write_text(
        "function decide(facts)\n"
        "  return { use_hosted = false, private_model_available = true, viewer_local = true, "
        'prompt_is_hosted = false, private_warning_kind = "none" }\n'
        "end\n",
        encoding="utf-8",
    )
    hh_file.write_text(json.dumps({
        "version": 1,
        "hosted": {"url": "https://api.example.com/v1", "model": "cloud", "prefer": True},
        "policy": {"dir": str(tmp_path), "decisions": {"model_route": {"engine": "lua", "file": "local_only.lua"}}},
    }), encoding="utf-8")
    assert check_full_llm_allowed(adult_sc, hosted_cfg, _load_optional_household_policy(hh_file))[0] is False


def test_real_house_cannot_be_reached_during_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel_mem_dir = tmp_path / "memory"
    sentinel_mem_dir.mkdir()
    sentinel_mem = sentinel_mem_dir / "events.db"
    sentinel_mem.write_bytes(b"real-house-memory")
    before_bytes = sentinel_mem.read_bytes()

    monkeypatch.setenv("HA_TOKEN", "sentinel-ha-token")
    monkeypatch.setenv("ABS_TOKEN", "sentinel-abs-token")
    monkeypatch.setenv("ONMYSAYSO_DEVICE_TOKEN", "sentinel-dev-token")
    monkeypatch.setenv("HOSTED_KEY", "sentinel-hosted-key")

    # Fast mode passes empty environ; full mode on local LLM never passes HA/ABS/device tokens.
    assert _isolated_environ(mode="fast", full_cfg=None, llm_allowed_hosted=False) == {}
    hosted_cfg = FullModeConfig(
        stt_host="127.0.0.1", stt_port=10300, voice_model="v",
        llm_url="https://api.example.com/v1", llm_model="m", llm_api_key_env="HOSTED_KEY",
    )
    assert _isolated_environ(mode="full", full_cfg=hosted_cfg, llm_allowed_hosted=False) == {}
    assert _isolated_environ(mode="full", full_cfg=hosted_cfg, llm_allowed_hosted=True) == {"HOSTED_KEY": "sentinel-hosted-key"}

    def forbid_connect(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"replay tried to open a real network socket: {args} {kwargs}")

    monkeypatch.setattr(socket, "create_connection", forbid_connect)

    _write_moment(tmp_path, MID_1, heard="turn on the kitchen light")
    assert moments_main(["make", MID_1, "--should", "did-nothing", "--state-dir", str(tmp_path)]) == 0
    report = run_local_scenes(tmp_path, mode="fast", today="2026-12-31")
    assert report["failing"] == 1
    assert sentinel_mem.read_bytes() == before_bytes
    assert "sentinel-" not in (tmp_path / REPORTS_SUBDIR / "2026-12-31.json").read_text(encoding="utf-8")


def test_nightly_replay_component_manifest_and_units(tmp_path: Path) -> None:
    from onmysayso_infra.manifest import find_manifests, load_manifests
    from onmysayso_infra.setup import steps_for_host
    from onmysayso_infra.site import load_site

    root = Path(__file__).resolve().parents[2]
    manifests = load_manifests(find_manifests(root))
    assert "nightly-replay" in manifests
    assert "nightly-replay" not in manifests["core"].depends_on
    assert manifests["nightly-replay"].depends_on == ("core",)

    site_path = tmp_path / "site.toml"
    site_path.write_text(
        'schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n'
        '[components.nightly-replay]\nhost = "h"\n',
        encoding="utf-8",
    )
    steps = steps_for_host(load_site(site_path), manifests, "h", ["nightly-replay"])
    by_id = {s.id: s for s in steps}
    assert by_id["nightly-replay/service"].kind == "file"
    assert by_id["nightly-replay/timer"].kind == "unit"
    svc = str(by_id["nightly-replay/service"].params["content"])
    tmr = str(by_id["nightly-replay/timer"].params["content"])
    assert "Type=oneshot" in svc
    assert "secrets.env" not in svc
    assert "NoNewPrivileges=yes" in svc and "ProtectSystem=strict" in svc and "DynamicUser=yes" in svc
    assert "OnCalendar=*-*-* 03:30:00" in tmr and "Unit=onmysayso-replay.service" in tmr
    assert "${" not in svc and "${" not in tmr
