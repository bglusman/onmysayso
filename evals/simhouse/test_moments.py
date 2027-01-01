"""Tests for ``evals.simhouse.moments`` (moment -> local scene -> nightly replay) and ``deploy/nightly-replay``."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import ipaddress
import json
import os
import socket
import stat
import sys
from pathlib import Path
from typing import Any

import pytest

from evals.simhouse.checks import CheckResult
from evals.simhouse.house import build_sim_brain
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

ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "core-py"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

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
    satellite: str = "matrix_chat",
    turn_input: str = "typed",
    may_leave_house: bool = True,
    tools: list[str] | None = None,
    addressed: Any = None,
    person: str = "Kael",
    role: str = "adult",
    place: str = "home",
    room: str = "kitchen",
    mode: str = "normal",
    ts: str = "2026-12-30T21:15:00",
) -> Path:
    folder = state_dir / MOMENTS_SUBDIR
    folder.mkdir(parents=True, exist_ok=True)
    os.chmod(folder, 0o700)
    payload = {
        "version": 1,
        "id": mid,
        "ts": ts,
        "place": place,
        "device_id": "dev-1",
        "room": room,
        "satellite": satellite,
        "person": person,
        "role": role,
        "may_leave_house": may_leave_house,
        "note": note,
        "code": "abc1234",
        "turns": [{
            "ts": ts,
            "heard": heard,
            "reply": reply,
            "tools": [] if tools is None else tools,
            "via": "direct",
            "input": turn_input,
            "outcome": "complete",
            "addressed": addressed,
            "mode": mode,
            "voice_known": True,
        }],
    }
    path = folder / f"{mid}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.chmod(path, 0o600)
    return path


def _is_loopback_addr(host: Any) -> bool:
    if not isinstance(host, str):
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def test_list_show_delete_removes_scene_and_validates_id(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write_moment(tmp_path, MID_1, heard="turn on the kitchen light", note="I meant stay quiet", tools=[])
    assert moments_main(["list", "--state-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "[new]" in out and MID_1 in out and "home/kitchen (matrix_chat)" in out

    assert moments_main(["show", MID_1, "--state-dir", str(tmp_path)]) == 0
    shown = capsys.readouterr().out
    assert "never turned into an expectation" in shown and "I meant stay quiet" in shown and "(marked)" in shown

    for bad in ("../secret", "short", "AABBCCDDEEFF", "aabbccddeefg"):
        assert moments_main(["show", bad, "--state-dir", str(tmp_path)]) == 2
        assert "invalid moment id" in capsys.readouterr().err

    # Mutant #11: delete must remove BOTH moment JSON and matching local scene YAML.
    assert moments_main(["make", MID_1, "--should", "did-nothing", "--state-dir", str(tmp_path)]) == 0
    scene_path = tmp_path / LOCAL_SCENES_SUBDIR / f"{MID_1}.yaml"
    assert scene_path.is_file()
    assert moments_main(["delete", MID_1, "--state-dir", str(tmp_path)]) == 0
    assert not (tmp_path / MOMENTS_SUBDIR / f"{MID_1}.json").exists()
    assert not scene_path.exists()
    assert moments_main(["delete", MID_1, "--state-dir", str(tmp_path)]) == 1


def test_symlinks_are_refused(tmp_path: Path) -> None:
    secret = tmp_path / "secret.json"
    secret.write_text('{"version":1}', encoding="utf-8")
    moments_dir = tmp_path / MOMENTS_SUBDIR
    moments_dir.mkdir(parents=True)
    (moments_dir / f"{MID_1}.json").symlink_to(secret)
    with pytest.raises(ValueError, match="symlink"):
        load_moment(tmp_path, MID_1)
    assert moments_main(["delete", MID_1, "--state-dir", str(tmp_path)]) == 2
    assert secret.exists()

    real_scenes = tmp_path / "real_scenes"
    real_scenes.mkdir()
    (tmp_path / LOCAL_SCENES_SUBDIR).symlink_to(real_scenes)
    assert moments_main(["run", "--state-dir", str(tmp_path)]) == 2


def test_note_is_never_turned_into_an_expectation(tmp_path: Path) -> None:
    _write_moment(tmp_path, MID_1, heard="hello there", note="please turn on the garage light and play jazz")
    scene = build_scene_from_moment(load_moment(tmp_path, MID_1), ShouldChoice.SET_TIMER, value="tea")
    assert [e.kind for e in scene.expect] == ["timer_count"]
    assert scene.expect[0].params == {"count": 1, "label": "tea"}
    assert scene.house.lights == () and scene.house.tracks == ()


def test_empty_words_and_wrong_check_failure_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import evals.simhouse.moments as mod

    # Child moment with no words cannot become a false regression scene.
    _write_moment(tmp_path, MID_1, heard="", role="child", may_leave_house=False)
    assert moments_main(["make", MID_1, "--should", "did-nothing", "--state-dir", str(tmp_path)]) == 2
    assert "without heard words" in capsys.readouterr().err
    assert not (tmp_path / LOCAL_SCENES_SUBDIR / f"{MID_1}.yaml").exists()

    # Failing ONLY on a check NOT chosen by --should must NOT save.
    _write_moment(tmp_path, MID_2, heard="turn on the kitchen light")
    monkeypatch.setattr(
        mod,
        "run_scene",
        lambda scene, sat, **_: SceneResult(scene=scene, satellite=sat, results=[CheckResult("first_word_within_s", False, "too_slow", "slow")]),
    )
    assert moments_main(["make", MID_2, "--should", "light-on", "--value", "Kitchen", "--state-dir", str(tmp_path)]) == 1
    assert not (tmp_path / LOCAL_SCENES_SUBDIR / f"{MID_2}.yaml").exists()


def test_broken_scene_does_not_stop_night_or_leak_words(tmp_path: Path) -> None:
    _write_moment(tmp_path, MID_1, heard="turn on the kitchen light")
    assert moments_main(["make", MID_1, "--should", "did-nothing", "--state-dir", str(tmp_path)]) == 0
    bad_scene = tmp_path / LOCAL_SCENES_SUBDIR / f"{MID_2}.yaml"
    bad_scene.write_text("name: broken\nlines: [SECRET_WORDS_XYZ\n", encoding="utf-8")

    report = run_local_scenes(tmp_path, mode="fast", today="2026-12-31")
    assert report["failing"] == 1 and report["errors"] == 1
    report_text = (tmp_path / REPORTS_SUBDIR / "2026-12-31.json").read_text(encoding="utf-8")
    summary_text = (tmp_path / REPORTS_SUBDIR / LATEST_SUMMARY_FILENAME).read_text(encoding="utf-8")
    assert "SECRET_WORDS_XYZ" not in report_text and "SECRET_WORDS_XYZ" not in summary_text


def test_make_runs_once_saves_when_failing_and_refuses_when_passing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write_moment(tmp_path, MID_1, heard="turn on the kitchen light", place="cabin", room="kitchen")
    assert moments_main(["make", MID_1, "--should", "did nothing", "--state-dir", str(tmp_path)]) == 0
    scene_path = tmp_path / LOCAL_SCENES_SUBDIR / f"{MID_1}.yaml"
    assert scene_path.is_file()
    assert stat.S_IMODE((tmp_path / LOCAL_SCENES_SUBDIR).stat().st_mode) == 0o700
    assert stat.S_IMODE(scene_path.stat().st_mode) == 0o600
    assert load_scene(scene_path).place == "cabin"

    _write_moment(tmp_path, MID_2, heard="hello there")
    assert moments_main(["make", MID_2, "--should", "did nothing", "--state-dir", str(tmp_path)]) == 1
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
        m = moment
        if choice is ShouldChoice.DID_NOTHING:
            _write_moment(tmp_path, MID_2, heard="turn on the kitchen light", person="Kael", role="adult")
            m = load_moment(tmp_path, MID_2)
        sc = build_scene_from_moment(m, choice, value=val)
        assert expected_kind in {e.kind for e in sc.expect}
        res = run_scene(sc, sc.satellites[0], speed="fast", seed=20261230, environ={})
        assert not res.error and not res.ok, f"{choice}: {res.error or 'unexpectedly passed'}"

    for needs_val in (ShouldChoice.LIGHT_ON, ShouldChoice.LIGHT_OFF, ShouldChoice.PLAYED, ShouldChoice.ANSWERED_WRONG_PERSON, ShouldChoice.DID_NOT_SAY):
        with pytest.raises(ValueError, match="--value"):
            build_scene_from_moment(moment, needs_val, value=None)


def test_real_core_moments_list_make_and_run_for_all_satellite_kinds(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """P1 #2 and #4: write real moment files through HouseholdBrain, then list, make, and run for every satellite kind."""
    from household.brain import HouseholdBrain
    from household.config import parse_config
    from onmysayso_protocol import messages as m
    from web_client.devices import Device

    class _LLM:
        def chat(self, messages: Any, tools: Any, *, cancel: Any = None, **_: Any) -> Any:
            del messages, tools, cancel
            yield ("text", "Done.")

    class _Conn:
        def __init__(self, room: str, *, in_house: bool, satellite_kind: str) -> None:
            self.room, self.in_house, self.satellite_kind = room, in_house, satellite_kind
            self.smoke = self.busy = False
            self.caps: dict[str, Any] = {}
            self.sent: list[Any] = []

        async def send_msg(self, msg: Any) -> None:
            self.sent.append(msg)

        async def error(self, code: str, msg: str, turn_id: str | None = None) -> None:
            self.sent.append((code, msg, turn_id))

        async def send_stoppable(self, stoppable: bool, playing: bool) -> None:
            self.sent.append((stoppable, playing))

    tok = hashlib.sha256(b"sat").hexdigest()
    acct = "@kael:example.org"

    async def write_core_moment(sat: str, state_dir: Path) -> str:
        cfg = parse_config({
            "version": 1,
            "state_dir": str(state_dir),
            "devices": [{
                "device_id": f"dev-{sat}", "token_sha256": tok, "user": None, "ceiling": "unknown", "gateway": True,
                "attested_accounts": {acct: {"person": "Kael", "ceiling": "adult"}},
            }],
            "llm": {"url": "http://127.0.0.1:9999", "model": "local-m", "private_capable": True},
            "ha": {"url": "http://127.0.0.1:8123", "dry_run": True},
            "decisions": {"router": "off"},
        })
        brain = HouseholdBrain(cfg)
        brain._local_llm = _LLM()  # type: ignore[assignment]
        brain._hosted_llm = None
        dev = Device(device_id=f"dev-{sat}", shared=False, token_sha256=bytes.fromhex(tok))
        in_house = sat in ("room_speaker", "computer")
        room = "kitchen" if in_house else "!kitchen:example.org"
        conn = _Conn(room=room, in_house=in_house, satellite_kind=sat)
        await brain.on_connect(dev, conn)
        await brain.on_speaker_message(dev, conn, m.SpeakerIdentify(account=acct, score=0.95, method="voice"))
        sp = m.TurnSpeaker(account=acct, voice=None if sat == "matrix_chat" else m.SpeakerVoice(how="voice", alike=True))
        tsrc = "wake" if in_house else None
        async for _ in brain.reply(conn=conn, device=dev, turn_id="t1", text="turn on the kitchen light", mode="normal", guest=False, child=False, speaker=sp, turn_source=tsrc, playing=False):
            pass
        mark_sp = m.TurnSpeaker(account=acct, voice=None if sat == "matrix_chat" else m.SpeakerVoice(how="voice", alike=True))
        reply = "".join([str(c) async for c in brain.reply(conn=conn, device=dev, turn_id="m1", text="that was wrong", mode="normal", guest=False, child=False, speaker=mark_sp, turn_source="wake" if in_house else None, playing=False)])
        assert reply == "Noted."
        await brain.shutdown()
        files = list((state_dir / MOMENTS_SUBDIR).glob("*.json"))
        assert len(files) == 1
        return files[0].stem

    for sat in ("room_speaker", "computer", "matrix_call", "matrix_chat"):
        sdir = tmp_path / sat
        mid = asyncio.run(write_core_moment(sat, sdir))
        assert moments_main(["list", "--state-dir", str(sdir)]) == 0
        out = capsys.readouterr().out
        assert mid in out and f"({sat})" in out
        assert moments_main(["make", mid, "--should", "did-nothing", "--state-dir", str(sdir)]) == 0
        sc = load_scene(sdir / LOCAL_SCENES_SUBDIR / f"{mid}.yaml")
        assert sc.satellites == (sat,)
        report = run_local_scenes(sdir, mode="fast", today="2026-12-31")
        assert report["total"] == 1 and report["failing"] == 1 and report["errors"] == 0


def test_full_mode_retries_three_times_and_classifies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import evals.simhouse.moments as mod

    for mid in (MID_1, MID_2, MID_3):
        _write_moment(tmp_path, mid, heard="turn on the kitchen light")
        assert moments_main(["make", mid, "--should", "did-nothing", "--state-dir", str(tmp_path)]) == 0
    cfg_path = tmp_path / "full.toml"
    cfg_path.write_text('[stt]\nhost = "127.0.0.1"\nport = 10300\n[models]\nvoice_model = "fake.onnx"\n[llm]\nurl = "http://127.0.0.1:8080/v1"\nmodel = "local-m"\n', encoding="utf-8")
    outcomes = {f"moment_{MID_1}": [True], f"moment_{MID_2}": [False, True], f"moment_{MID_3}": [False, False, False]}
    calls: dict[str, int] = {}

    def fake_runner(scene: Any, sat: str, **_: Any) -> SceneResult:
        i = calls.get(scene.name, 0)
        calls[scene.name] = i + 1
        ok = outcomes[scene.name][i]
        return SceneResult(scene=scene, satellite=sat, results=[CheckResult("light_off", ok, "right" if ok else "wrong", "d")])

    monkeypatch.setattr(mod, "run_scene", fake_runner)
    report = run_local_scenes(tmp_path, mode="full", config_path=cfg_path, today="2026-12-31", scene_runner=fake_runner)
    by_id = {s["id"]: s for s in report["scenes"]}
    assert by_id[MID_1]["status"] == "passing" and by_id[MID_1]["tries"] == 1
    assert by_id[MID_2]["status"] == "flaky" and by_id[MID_2]["tries"] == 2
    assert by_id[MID_3]["status"] == "failing" and by_id[MID_3]["tries"] == 3
    summary = (tmp_path / REPORTS_SUBDIR / LATEST_SUMMARY_FILENAME).read_text(encoding="utf-8")
    assert "note" not in summary and "heard" not in summary


def test_full_mode_llm_privacy_gate_follows_may_leave_house_not_age_word(tmp_path: Path) -> None:
    local_cfg = FullModeConfig(stt_host="127.0.0.1", stt_port=10300, voice_model="v", llm_url="http://127.0.0.1:8080/v1", llm_model="m")
    hosted_cfg = FullModeConfig(stt_host="127.0.0.1", stt_port=10300, voice_model="v", llm_url="https://api.example.com/v1", llm_model="m", llm_api_key_env="HOSTED_KEY")

    adult_sc = parse_scene({
        "name": "a", "settings": {"may_leave_house": True}, "people": [{"name": "Kael", "role": "adult"}],
        "lines": [{"who": "Kael", "say": "hi"}], "expect": [{"turn_count_at_least": {"count": 1}}],
    })
    child_allowed_sc = parse_scene({
        "name": "ca", "settings": {"may_leave_house": True}, "people": [{"name": "Pip", "role": "child"}],
        "lines": [{"who": "Pip", "say": "hi"}], "expect": [{"turn_count_at_least": {"count": 1}}],
    })
    adult_blocked_sc = parse_scene({
        "name": "ab", "settings": {"may_leave_house": False}, "people": [{"name": "Kael", "role": "adult"}],
        "lines": [{"who": "Kael", "say": "hi"}], "expect": [{"turn_count_at_least": {"count": 1}}],
    })
    missing_flag_sc = parse_scene({
        "name": "mf", "people": [{"name": "Kael", "role": "adult"}],
        "lines": [{"who": "Kael", "say": "hi"}], "expect": [{"turn_count_at_least": {"count": 1}}],
    })

    hh_file = tmp_path / "household.json"
    hh_file.write_text(json.dumps({
        "version": 1,
        "hosted": {"url": "https://api.example.com/v1", "model": "cloud", "prefer": True, "api_key_env": "UNSET_KEY"},
    }), encoding="utf-8")
    hh_pol = _load_optional_household_policy(hh_file)

    assert check_full_llm_allowed(adult_blocked_sc, local_cfg, None)[0] is True
    assert check_full_llm_allowed(adult_sc, hosted_cfg, None)[0] is False
    assert check_full_llm_allowed(adult_sc, hosted_cfg, hh_pol, moment_mode="normal")[0] is True
    assert check_full_llm_allowed(child_allowed_sc, hosted_cfg, hh_pol, moment_mode="normal")[0] is True
    assert check_full_llm_allowed(adult_blocked_sc, hosted_cfg, hh_pol, moment_mode="normal")[0] is False
    assert check_full_llm_allowed(missing_flag_sc, hosted_cfg, hh_pol, moment_mode="normal")[0] is False
    assert check_full_llm_allowed(adult_sc, hosted_cfg, hh_pol, moment_mode="private")[0] is False
    assert check_full_llm_allowed(adult_sc, hosted_cfg, hh_pol, moment_mode="off_the_record")[0] is False


def test_simhouse_never_opens_non_loopback_socket_or_reads_provider_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1 #3: with provider keys set to made-up values, fast mode and build_sim_brain (used by full mode) never reach outside loopback."""
    for key in (
        "OPENCODE_GO_API_KEY", "OPENCODE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
        "HA_TOKEN", "ABS_TOKEN", "ONMYSAYSO_DEVICE_TOKEN", "HOSTED_KEY",
    ):
        monkeypatch.setenv(key, "SENTINEL-FAKE-KEY")

    orig_create = socket.create_connection
    orig_connect = socket.socket.connect

    def guard_create(address: Any, *args: Any, **kwargs: Any) -> Any:
        host = address[0] if isinstance(address, tuple) else address
        if not _is_loopback_addr(host):
            raise AssertionError(f"non-loopback create_connection attempted: {address!r}")
        return orig_create(address, *args, **kwargs)

    def guard_connect(self: socket.socket, address: Any) -> Any:
        if isinstance(address, tuple) and address and not _is_loopback_addr(address[0]):
            raise AssertionError(f"non-loopback socket.connect attempted: {address!r}")
        return orig_connect(self, address)

    monkeypatch.setattr(socket, "create_connection", guard_create)
    monkeypatch.setattr(socket.socket, "connect", guard_connect)

    assert _isolated_environ(mode="fast", full_cfg=None, llm_allowed_hosted=False) == {}
    hosted_cfg = FullModeConfig(stt_host="127.0.0.1", stt_port=10300, voice_model="v", llm_url="https://api.example.com/v1", llm_model="m", llm_api_key_env="HOSTED_KEY")
    assert _isolated_environ(mode="full", full_cfg=hosted_cfg, llm_allowed_hosted=False) == {}

    # build_sim_brain (shared by both fast and full modes) must leave the decision router off (no OpenCodeGo client).
    sc = parse_scene({
        "name": "key_check",
        "people": [{"name": "Kael", "role": "adult"}],
        "lines": [{"who": "Kael", "say": "turn on the kitchen light"}],
        "house": {"lights": [{"name": "Kitchen Light", "room": "kitchen", "on": False}]},
        "expect": [{"light_on": {"target": "Kitchen Light"}}],
    })
    brain, _dev, _ha, _abs = build_sim_brain(sc, tmp_path / "b", llm=object())
    assert brain._skill_router is None
    asyncio.run(brain.shutdown())

    _write_moment(tmp_path, MID_1, heard="turn on the kitchen light")
    assert moments_main(["make", MID_1, "--should", "did-nothing", "--state-dir", str(tmp_path)]) == 0
    report = run_local_scenes(tmp_path, mode="fast", today="2026-12-31")
    assert report["failing"] == 1
    assert "SENTINEL-" not in (tmp_path / REPORTS_SUBDIR / "2026-12-31.json").read_text(encoding="utf-8")


def test_nightly_replay_isolation_packages_and_sync_helper(tmp_path: Path) -> None:
    from onmysayso_infra.manifest import find_manifests, load_manifests
    from onmysayso_infra.setup import steps_for_host
    from onmysayso_infra.site import load_site

    manifests = load_manifests(find_manifests(ROOT))
    assert "nightly-replay" in manifests and manifests["nightly-replay"].depends_on == ("core",)
    site_path = tmp_path / "site.toml"
    site_path.write_text('schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n[components.nightly-replay]\nhost = "h"\n', encoding="utf-8")
    steps = {s.id: s for s in steps_for_host(load_site(site_path), manifests, "h", ["nightly-replay"])}
    svc = str(steps["nightly-replay/service"].params["content"])
    tmr = str(steps["nightly-replay/timer"].params["content"])
    assert "StateDirectory=onmysayso-replay" in svc and "StateDirectory=onmysayso\n" not in svc
    assert "DynamicUser=yes" in svc and "Environment=HOME=/var/lib/onmysayso-replay" in svc
    assert "ExecStartPre=+/usr/local/bin/onmysayso-replay-sync" in svc
    assert "/onmysayso-replay-venv/bin/python" in svc
    assert "secrets.env" not in svc and "${" not in svc and "${" not in tmr
    venv_argv = " ".join(str(x) for x in steps["nightly-replay/venv"].params["argv"])
    assert "livekit-agent" in venv_argv and "esphome-satellite" in venv_argv and "local-satellite" in venv_argv

    # Test sync-replay-scenes.py copies ONLY local-scenes/<12hex>.yaml (no moments, memory, request-log, or symlinks).
    spec = importlib.util.spec_from_file_location("sync_replay_scenes", ROOT / "deploy" / "nightly-replay" / "sync-replay-scenes.py")
    assert spec and spec.loader
    sync_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sync_mod)

    src, dst = tmp_path / "core_state", tmp_path / "replay_state"
    for d in (src / "local-scenes", src / "marked-moments", src / "memory", src / "request-log", dst):
        d.mkdir(parents=True)
    (src / "local-scenes" / f"{MID_1}.yaml").write_text("name: one\n", encoding="utf-8")
    (src / "local-scenes" / "ignored.yaml").write_text("name: no\n", encoding="utf-8")
    secret = tmp_path / "secret.yaml"
    secret.write_text("secret", encoding="utf-8")
    (src / "local-scenes" / f"{MID_2}.yaml").symlink_to(secret)
    (src / "marked-moments" / f"{MID_1}.json").write_text("{}", encoding="utf-8")
    (src / "memory" / "events.db").write_bytes(b"mem")
    (src / "request-log" / "r.jsonl").write_text("{}\n", encoding="utf-8")
    (dst / "local-scenes").mkdir()
    (dst / "local-scenes" / f"{MID_3}.yaml").write_text("name: stale\n", encoding="utf-8")

    # As systemd lays it out with DynamicUser=: both state folders are links into a private folder.
    core_link, replay_link = tmp_path / "core_link", tmp_path / "replay_link"
    core_link.symlink_to(src, target_is_directory=True)
    replay_link.symlink_to(dst, target_is_directory=True)
    assert sync_mod.sync_scenes(core_link, replay_link) == 1
    assert sorted(p.name for p in dst.iterdir()) == ["local-scenes"]
    assert sorted(p.name for p in (dst / "local-scenes").iterdir()) == [f"{MID_1}.yaml"]


def test_the_nightly_replay_needs_no_test_runner() -> None:
    """Its environment on a household's machine holds no development packages."""
    import subprocess
    import sys

    code = "import sys; sys.modules['pytest'] = None; import evals.simhouse.moments, evals.simhouse.satellites"
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr[-800:]
