"""Every committed component manifest loads, and none carries an installation value (REVIEW.md: a private address,
.local or .ts.net name in a committed manifest is a finding; infra_literals is report-only, so this test enforces it)."""

import argparse
import re
import tomllib
from pathlib import Path

import pytest

from checks.infra_literals import scan_text
from onmysayso_infra.manifest import find_manifests, load_manifest, load_manifests

ROOT = Path(__file__).resolve().parents[1]
PATHS = find_manifests(ROOT)


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    from onmysayso_infra import engine
    monkeypatch.setattr(engine, "_sleep", lambda _s: None)


def test_the_core_set_is_committed():
    ids = {load_manifest(p).id for p in PATHS}
    assert {"core", "matrix-agent", "lk-jwt", "matrix-homeserver"} <= ids


@pytest.mark.parametrize("path", PATHS, ids=lambda p: str(p.relative_to(ROOT)))
def test_each_manifest_loads_and_has_no_installation_value(path):
    load_manifest(path)
    assert scan_text(str(path.relative_to(ROOT)), path.read_text()) == [], path


def test_dependencies_form_a_graph_with_no_cycle_or_unknown_id():
    load_manifests(PATHS)


def test_the_core_install_plan_builds_from_the_committed_manifest(tmp_path):
    """The real core manifest turns into ordered steps with every ${} filled, from a minimal site."""
    from onmysayso_infra.setup import steps_for_host
    from onmysayso_infra.site import load_site

    site_file = tmp_path / "site.toml"
    site_file.write_text('schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n[components.core]\nhost = "h"\n'
                         f'[components.core.config]\ncommit = "{"a" * 40}"\nllm_url = "http://192.0.2.20:8080"\nllm_model = "m"\n')
    manifests = load_manifests(PATHS)
    steps = steps_for_host(load_site(site_file), manifests, "h", ["core"])
    ids = [s.id for s in steps]
    assert ids == ["core/apt", "core/tools-venv", "core/uv", "core/rust", "core/prebuild-source", "core/prebuild",
                   "core/source", "core/venv", "core/etc-dir", "core/device-token",
                   "core/household-inputs", "core/household", "core/timezone", "core/unit"]
    unit = next(s for s in steps if s.kind == "unit")
    assert "--port 8765 --config %d/household.json" in unit.params["content"] and "LoadCredential=household.json:/etc/onmysayso/household.json" in unit.params["content"] and "${" not in unit.params["content"]
    assert next(s for s in steps if s.kind == "tree").params["commit"] == "a" * 40
    assert all("${" not in str(s.params) for s in steps)
    uv = next(s for s in steps if s.id == "core/uv")
    assert uv.params["argv"][-1] == "uv==0.14.0"


def test_matrix_components_are_an_optional_channel_and_the_core_is_not():
    by = {load_manifest(p).id: load_manifest(p) for p in PATHS}
    for cid in ("matrix-homeserver", "lk-jwt", "matrix-agent", "livekit-sfu"):
        assert by[cid].channel == "matrix", cid
    assert by["core"].channel == ""
    assert not any(by["core"].depends_on and d in {"matrix-homeserver", "lk-jwt", "livekit-sfu", "matrix-agent"} for d in by["core"].depends_on)


def test_the_household_script_writes_valid_json_with_the_token_digest_and_a_private_mode(tmp_path):
    """The wizard's one shell script, run for real: the file holds the SHA-256 of the token, never the token."""
    import hashlib
    import json
    import os
    import subprocess

    from onmysayso_infra.setup import steps_for_host
    from onmysayso_infra.site import load_site

    site_file = tmp_path / "site.toml"
    out = tmp_path / "household.json"
    site_file.write_text('schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n[components.core]\nhost = "h"\n'
                         f'[components.core.config]\ncommit = "{"a" * 40}"\nllm_url = "http://192.0.2.20:8080"\nllm_model = "m"\n'
                         f'config_path = "{out}"\n')
    step = next(s for s in steps_for_host(load_site(site_file), load_manifests(PATHS), "h", ["core"]) if s.id == "core/household")
    envf = tmp_path / "core.env"
    envf.write_text("CORE_DEVICE_TOKEN=tok_en-123\n")
    argv = list(next(a for a in step.params["argv"] if a[0] == "python3"))
    argv[3] = str(envf)                       # the env file path is a fixed /etc path in the manifest; point it at the temp file
    done = subprocess.run(argv, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    data = json.loads(out.read_text())
    assert data["devices"][0]["token_sha256"] == hashlib.sha256(b"tok_en-123").hexdigest()
    assert "tok_en-123" not in out.read_text() and data["version"] == 1 and data["ha"]["dry_run"] is True
    assert oct(os.stat(out).st_mode & 0o777) == "0o600"


def test_household_values_are_json_escaped_not_spliced(tmp_path):
    """The script itself, given a hostile model name as an argument, must write that same string (the wizard also refuses such a
    value earlier; this proves the second line of defence)."""
    import json
    import subprocess

    from onmysayso_infra.setup import steps_for_host
    from onmysayso_infra.site import load_site

    out = tmp_path / "household.json"
    site_file = tmp_path / "site.toml"
    site_file.write_text('schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n[components.core]\nhost = "h"\n'
                         f'[components.core.config]\ncommit = "{"a" * 40}"\nllm_url = "http://192.0.2.20:8080"\n'
                         f'llm_model = "m"\nconfig_path = "{out}"\n')
    step = next(s for s in steps_for_host(load_site(site_file), load_manifests(PATHS), "h", ["core"]) if s.id == "core/household")
    envf = tmp_path / "core.env"
    envf.write_text("CORE_DEVICE_TOKEN=tok\n")
    nasty = 'm", "x": "y\\\\'
    argv = list(next(a for a in step.params["argv"] if a[0] == "python3"))
    argv[3] = str(envf)
    argv[argv.index("m")] = nasty
    assert subprocess.run(argv, capture_output=True, text=True).returncode == 0
    assert json.loads(out.read_text())["llm"] == {"url": "http://192.0.2.20:8080", "model": nasty}


def test_the_wizard_refuses_a_hostile_model_name_before_it_reaches_any_file(tmp_path):
    import pytest

    from onmysayso_infra.setup import SetupError, steps_for_host
    from onmysayso_infra.site import load_site

    site_file = tmp_path / "site.toml"
    site_file.write_text('schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n[components.core]\nhost = "h"\n'
                         f'[components.core.config]\ncommit = "{"a" * 40}"\nllm_url = "http://192.0.2.20:8080"\nllm_model = "a b"\n')
    with pytest.raises(SetupError):
        steps_for_host(load_site(site_file), load_manifests(PATHS), "h", ["core"])


def _core_steps(tmp_path, **extra):
    from onmysayso_infra.setup import steps_for_host
    from onmysayso_infra.site import load_site
    site_file = tmp_path / "site.toml"
    cfg = {"commit": "a" * 40, "llm_url": "http://192.0.2.20:8080", "llm_model": "m", **extra}
    body = "".join(f'{k} = "{v}"\n' for k, v in cfg.items())
    site_file.write_text('schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n[components.core]\nhost = "h"\n'
                         f'[components.core.config]\n{body}')
    return {s.id: s for s in steps_for_host(load_site(site_file), load_manifests(PATHS), "h", ["core"])}


def test_the_household_backup_command_copies_the_existing_file_aside_with_a_timestamp(tmp_path):
    import subprocess
    cfg = tmp_path / "household.json"
    steps = _core_steps(tmp_path, config_path=str(cfg))
    backup_cmd = steps["core/household"].params["argv"][0]
    assert subprocess.run(backup_cmd, capture_output=True).returncode == 0           # nothing to back up: fine
    cfg.write_text("hand-edited")
    assert subprocess.run(backup_cmd, capture_output=True).returncode == 0
    saved = [p for p in tmp_path.iterdir() if ".onmysayso-prev-" in p.name]
    assert len(saved) == 1 and saved[0].read_text() == "hand-edited"


def test_household_writes_decisions_default_preserves_explicit_and_manages_local(tmp_path):
    import json
    cfg, envf, applied = tmp_path / "household.json", tmp_path / "core.env", tmp_path / "household.applied"
    envf.write_text("CORE_DEVICE_TOKEN=tok\n")

    # Fresh file gets router="auto" and no list of routes: the core then offers every built-in one.
    res, _ = _run_merge(tmp_path, cfg, envf, applied)
    assert res.returncode == 0, res.stderr
    assert json.loads(cfg.read_text())["decisions"] == {"router": "auto"}

    # Owner's explicit values in household.json survive re-apply when site didn't change decisions_router.
    data = json.loads(cfg.read_text())
    data["decisions"] = {"router": "off", "routes": ["timers"], "addressed_run": "serial"}
    cfg.write_text(json.dumps(data))
    res2, _ = _run_merge(tmp_path, cfg, envf, applied)
    assert res2.returncode == 0, res2.stderr
    assert json.loads(cfg.read_text())["decisions"] == {"router": "off", "routes": ["timers"], "addressed_run": "serial"}

    # Setting decisions_local_* in site writes decisions.local; public URL is refused at plan validation.
    res3, _ = _run_merge(tmp_path, cfg, envf, applied, decisions_local_url="http://192.0.2.20:18090",
                         decisions_local_model="qwen-d", decisions_local_api_key_env="LOCAL_DEC_KEY")
    assert res3.returncode == 0, res3.stderr
    assert json.loads(cfg.read_text())["decisions"]["local"] == {
        "url": "http://192.0.2.20:18090", "model": "qwen-d", "api_key_env": "LOCAL_DEC_KEY",
    }
    from onmysayso_infra.setup import SetupError
    with pytest.raises(SetupError, match="private network"):
        _core_steps(tmp_path, decisions_local_url="https://public.example.com/v1", decisions_local_model="q")


def test_a_new_install_has_every_built_in_skill_and_its_time_zone(tmp_path, monkeypatch):
    """One list, the core's own: a skill added to it needs no change of the installer."""
    import json

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "core-py"))
    from household.config import parse_config
    from onmysayso_tools.builtin_routes import BUILTIN_ROUTE_NAMES

    cfg, envf, applied = tmp_path / "household.json", tmp_path / "core.env", tmp_path / "household.applied"
    envf.write_text("CORE_DEVICE_TOKEN=tok\n")

    def merged(**site):
        res, inputs = _run_merge(tmp_path, cfg, envf, applied, **site)
        assert res.returncode == 0, res.stderr
        applied.write_text(inputs)
        return parse_config(json.loads(cfg.read_text()), environ={})

    fresh = merged(timezone="America/New_York")
    assert fresh.decisions.routes == BUILTIN_ROUTE_NAMES and fresh.timezone == "America/New_York"
    # An earlier installer wrote this short list into every file.
    cfg.write_text(json.dumps({**json.loads(cfg.read_text()), "decisions": {"router": "auto", "routes": ["timers", "lights"]}}))
    assert merged(timezone="Europe/Berlin").decisions.routes == BUILTIN_ROUTE_NAMES
    assert json.loads(cfg.read_text())["timezone"] == "Europe/Berlin"
    assert merged().timezone is None  # taken out of the site file again
    cfg.write_text(json.dumps({**json.loads(cfg.read_text()), "timezone": "Asia/Tokyo"}))  # by hand
    assert merged().timezone == "Asia/Tokyo"
    res, _ = _run_merge(tmp_path, cfg, envf, applied, timezone="Europe/Berlin")
    assert res.returncode != 0 and "Asia/Tokyo" in res.stderr


def test_household_decisions_site_change_never_silently_ignored_and_default_keeps_hand_edits(tmp_path):
    """P1: changed site decisions_router/local settings apply or fail naming both; site default keeps owner's hand setting."""
    import json

    cfg, envf, applied = tmp_path / "household.json", tmp_path / "core.env", tmp_path / "household.applied"
    envf.write_text("CORE_DEVICE_TOKEN=tok\n")

    # Hand-set router="gemini-decision-2", site changes decisions_router="off" (with applied=auto and without applied):
    # must fail naming both decisions_router and household.json, keeping household.json untouched.
    for with_applied in (True, False):
        if with_applied:
            applied.write_text("decisions_router=auto\n")
        elif applied.exists():
            applied.unlink()
        cfg.write_text(json.dumps({"decisions": {"router": "gemini-decision-2"}}))
        res, _ = _run_merge(tmp_path, cfg, envf, applied, decisions_router="off")
        assert res.returncode != 0, "decisions_router=off must never be silently ignored"
        out = res.stdout + res.stderr
        assert "decisions_router" in out and "household.json" in out
        assert json.loads(cfg.read_text())["decisions"]["router"] == "gemini-decision-2"

    # Site default ("auto", unchanged) keeps owner's hand-set decisions.router and decisions.local.
    applied.write_text("decisions_router=auto\ndecisions_local_url=none\ndecisions_local_model=none\ndecisions_local_api_key_env=none\n")
    cfg.write_text(json.dumps({
        "decisions": {"router": "off", "local": {"url": "http://127.0.0.1:8001", "model": "hand"}},
    }))
    res_keep, _ = _run_merge(tmp_path, cfg, envf, applied)
    assert res_keep.returncode == 0, res_keep.stderr
    assert json.loads(cfg.read_text())["decisions"]["router"] == "off"
    assert json.loads(cfg.read_text())["decisions"]["local"] == {"url": "http://127.0.0.1:8001", "model": "hand"}

    # Site setting decisions_local_* to a value disagreeing with hand-set decisions.local fails naming both.
    res_loc_conflict, _ = _run_merge(
        tmp_path, cfg, envf, applied,
        decisions_local_url="http://192.0.2.20:18090", decisions_local_model="qwen-d",
    )
    assert res_loc_conflict.returncode != 0
    out_loc = res_loc_conflict.stdout + res_loc_conflict.stderr
    assert "decisions_local_url" in out_loc and "household.json" in out_loc

    # Site removing decisions_local_url ("none") after applying one fails naming both if household.json was hand-edited.
    cfg.write_text(json.dumps({"decisions": {"router": "auto"}}))
    res_set, inputs_set = _run_merge(
        tmp_path, cfg, envf, applied,
        decisions_local_url="http://192.0.2.20:18090", decisions_local_model="qwen-d",
        decisions_local_api_key_env="LOCAL_DEC_KEY",
    )
    assert res_set.returncode == 0, res_set.stderr
    applied.write_text(inputs_set)
    hand = json.loads(cfg.read_text())
    hand["decisions"]["local"]["url"] = "http://127.0.0.1:9999"
    cfg.write_text(json.dumps(hand))
    res_rm_conflict, _ = _run_merge(tmp_path, cfg, envf, applied)
    assert res_rm_conflict.returncode != 0
    out_rm = res_rm_conflict.stdout + res_rm_conflict.stderr
    assert "decisions_local_url" in out_rm and "household.json" in out_rm

    # When household.json matches applied, removing decisions_local_url removes decisions.local cleanly.
    hand["decisions"]["local"]["url"] = "http://192.0.2.20:18090"
    cfg.write_text(json.dumps(hand))
    res_rm_ok, _ = _run_merge(tmp_path, cfg, envf, applied)
    assert res_rm_ok.returncode == 0, res_rm_ok.stderr
    assert "local" not in json.loads(cfg.read_text())["decisions"]


def test_regenerating_the_household_file_keeps_hand_edits_and_other_devices_and_only_owns_its_own_keys(tmp_path):
    import json
    import subprocess
    cfg = tmp_path / "household.json"
    steps = _core_steps(tmp_path, config_path=str(cfg))
    py = next(a for a in steps["core/household"].params["argv"] if a[0] == "python3")
    envf = tmp_path / "core.env"
    envf.write_text("CORE_DEVICE_TOKEN=tok\n")
    py = list(py)
    py[3] = str(envf)
    cfg.write_text(json.dumps({"version": 1, "state_dir": "/old", "turn_deadline_s": 3, "memory": {"zones_path": "/z", "people_path": "/p"},
                               "devices": [{"device_id": "kitchen", "token_sha256": "ab" * 32, "user": None, "ceiling": "guest"}],
                               "llm": {"url": "http://old", "model": "old", "api_key_env": "MY_KEY"}, "ha": {"url": "http://ha", "dry_run": False, "token_env": "HA_T"}}))
    assert subprocess.run(py, capture_output=True, text=True).returncode == 0
    d = json.loads(cfg.read_text())
    assert d["memory"] == {"zones_path": "/z", "people_path": "/p"}                                   # an unrelated hand-made section survives
    assert [x["device_id"] for x in d["devices"]] == ["owner-device", "kitchen"] and d["devices"][1]["ceiling"] == "guest"
    assert d["llm"] == {"url": "http://192.0.2.20:8080", "model": "m", "api_key_env": "MY_KEY"}      # managed keys updated, a hand-added key kept
    assert d["ha"] == {"url": "http://ha", "dry_run": False, "token_env": "HA_T"}                     # a hand-set live ha.url and dry_run=false are left alone
    assert d["state_dir"] == "/var/lib/onmysayso" and d["turn_deadline_s"] == 20


def _household(tmp_path, existing=None):
    import json
    cfg = tmp_path / "household.json"
    steps = _core_steps(tmp_path, config_path=str(cfg))
    step = steps["core/household"]
    envf = tmp_path / "core.env"
    envf.write_text("CORE_DEVICE_TOKEN=tok\n")
    argv = [list(a) for a in step.params["argv"]]
    py = next(a for a in argv if a[0] == "python3")
    py[3] = str(envf)
    if existing is not None:
        cfg.write_text(existing if isinstance(existing, str) else json.dumps(existing))
    return cfg, py, step, str(envf)


def test_the_household_merge_keeps_its_own_devices_hand_edits_and_ceiling(tmp_path):
    import json
    import subprocess
    cfg, py, _, _ = _household(tmp_path, {"devices": [{"device_id": "owner-device", "token_sha256": "00", "user": "someone", "ceiling": "child", "extra": 1}]})
    assert subprocess.run(py, capture_output=True, text=True).returncode == 0
    dev = json.loads(cfg.read_text())["devices"]
    assert len(dev) == 1 and dev[0]["ceiling"] == "child" and dev[0]["user"] == "someone" and dev[0]["extra"] == 1
    import hashlib
    assert dev[0]["token_sha256"] == hashlib.sha256(b"tok").hexdigest()                              # only the digest is refreshed


@pytest.mark.parametrize(("existing", "expected"), [
    ({"url": "http://existing:8123"}, {"url": "http://existing:8123"}),
    ({"url": "http://existing:8123", "dry_run": False}, {"url": "http://existing:8123", "dry_run": False}),
    ({"url": "http://existing:8123", "dry_run": True}, {"url": "http://127.0.0.1:8123", "dry_run": True}),
    ({"url": "http://existing:8123", "dry_run": "false"}, {"url": "http://existing:8123", "dry_run": "false"}),
    ({"url": "http://existing:8123", "token_env": "HA_T"}, {"url": "http://existing:8123", "token_env": "HA_T"}),
    ({"url": "", "token_env": "HA_T"}, {"url": "http://127.0.0.1:8123", "dry_run": True, "token_env": "HA_T"}),
    ({"url": None}, {"url": "http://127.0.0.1:8123", "dry_run": True}),
    ({}, {"url": "http://127.0.0.1:8123", "dry_run": True}),
])
def test_household_merge_preserves_live_home_assistant_settings(tmp_path, existing, expected):
    import json
    import subprocess
    cfg, py, _, _ = _household(tmp_path, {"ha": existing})
    result = subprocess.run(py, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(cfg.read_text())["ha"] == expected


def test_the_household_merge_treats_an_empty_file_as_new_and_refuses_a_wrong_shape_keeping_the_file(tmp_path):
    import json
    import subprocess
    cfg, py, _, _ = _household(tmp_path, "")
    assert subprocess.run(py, capture_output=True, text=True).returncode == 0
    assert json.loads(cfg.read_text())["devices"][0]["ceiling"] == "adult"                           # a new device starts at adult
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".household-")) == []      # no temp file is left behind
    for bad in ('{"devices": ["x"]}', "[1, 2]"):
        cfg.write_text(bad)
        r = subprocess.run(py, capture_output=True, text=True)
        assert r.returncode != 0 and "expected shape" in r.stderr and cfg.read_text() == bad         # the broken file is not overwritten


def test_the_household_step_is_not_done_when_the_token_digest_is_missing_or_stale(tmp_path):
    import subprocess
    cfg, py, step, envf = _household(tmp_path)
    assert subprocess.run(py, capture_output=True, text=True).returncode == 0
    (tmp_path / "household.inputs").write_text("same")
    (tmp_path / "household.applied").write_text("same")
    chk = [str(tmp_path / "household.inputs") if a == "/etc/onmysayso/household.inputs" else str(tmp_path / "household.applied") if a == "/etc/onmysayso/household.applied"
           else envf if a == "/etc/onmysayso/core.env" else a for a in step.params["check"]]
    assert subprocess.run(chk).returncode == 0                                                       # digest matches the token in the env file
    (tmp_path / "core.env").write_text("CORE_DEVICE_TOKEN=regenerated\n")
    assert subprocess.run(chk).returncode != 0                                                       # a regenerated token is merged again
    (tmp_path / "core.env").write_text("CORE_DEVICE_TOKEN=tok\n")
    assert subprocess.run(chk).returncode == 0
    (tmp_path / "household.inputs").write_text("changed setting")
    assert subprocess.run(chk).returncode != 0                                                       # inputs differ from the applied ones: merge again
    (tmp_path / "household.inputs").write_text("same")
    cfg.write_text("")
    assert subprocess.run(chk).returncode != 0                                                       # an empty household file is not done
    cfg.write_text('{"devices": [{"device_id": "someone-else", "token_sha256": "00"}]}')
    assert subprocess.run(chk).returncode != 0                                                       # no entry for this device: merge it


def test_install_checks_for_pinned_artifacts_pass_only_for_the_pinned_version(tmp_path):
    """The `done` check of each pinned install must be false when the marker/version differs (so changing a pin re-installs)."""
    import subprocess
    from onmysayso_infra.setup import steps_for_host
    from onmysayso_infra.site import load_site
    site = tmp_path / "site.toml"
    site.write_text('schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n[components.livekit-sfu]\nhost = "h"\n'
                    '[components.livekit-sfu.config]\nnode_ip = "192.0.2.10"\nbin_dir = "' + str(tmp_path) + '"\n')
    step = next(s for s in steps_for_host(load_site(site), load_manifests(PATHS), "h", ["livekit-sfu"]) if s.id == "livekit-sfu/binary")
    binary = tmp_path / "livekit-server"
    binary.write_text("x")
    binary.chmod(0o755)
    check = step.params["check"]
    assert subprocess.run(check, capture_output=True).returncode != 0                 # binary present, no marker: not done
    (tmp_path / ".installed").write_text("0.0.1-deadbeef\n")
    assert subprocess.run(check, capture_output=True).returncode != 0                 # another version's marker: not done
    (tmp_path / ".installed").write_text(check[-1] + "\n")
    assert subprocess.run(check, capture_output=True).returncode == 0                 # this exact version and checksum: done


def test_the_core_uv_and_venv_checks_are_done_only_for_the_pinned_version_and_commit(tmp_path):
    """Mutants that drop the version compare or the commit marker would keep stale tooling after a pin changes; these fail them."""
    import os
    import subprocess
    steps = _core_steps(tmp_path, tools_dir=str(tmp_path / "tools"), app_dir=str(tmp_path / "app"))
    tools, app = tmp_path / "tools", tmp_path / "app"
    (tools / "bin").mkdir(parents=True)
    (tools / "python").mkdir()
    uv = tools / "bin" / "uv"
    pin = steps["core/uv"].params["check"][-1]
    uv.write_text("#!/bin/sh\necho uv 0.0.1\n")
    uv.chmod(0o755)
    assert subprocess.run(steps["core/uv"].params["check"]).returncode != 0                      # another uv version: not done
    uv.write_text(f"#!/bin/sh\necho uv {pin}\n")
    assert subprocess.run(steps["core/uv"].params["check"]).returncode == 0                      # the pinned version: done
    py = tools / "python" / "py"
    py.write_text("x")
    py.chmod(0o755)
    (app / ".venv" / "bin").mkdir(parents=True)
    os.symlink(py, app / ".venv" / "bin" / "python")
    check = steps["core/venv"].params["check"]
    assert subprocess.run(check).returncode != 0                                                 # interpreter present, no commit marker
    (app / ".venv" / ".synced-commit").write_text("b" * 40 + "\n")
    assert subprocess.run(check).returncode != 0                                                 # another commit's marker: rebuild
    (app / ".venv" / ".synced-commit").write_text("a" * 40 + "\n")
    assert subprocess.run(check).returncode == 0                                                 # this commit: done


def _venv_host(tmp_path, component, uv_body):
    """The real manifest's steps for one component, with a fake uv that writes down what it was asked and then runs ``uv_body``."""
    from onmysayso_infra.setup import steps_for_host
    from onmysayso_infra.site import load_site

    tools, app = tmp_path / "tools", tmp_path / "app"
    venv = tmp_path / "venv" if component != "core" else app / ".venv"
    extra = {"core": {"llm_url": "http://192.0.2.20:8080", "llm_model": "m"}}.get(component, {"venv_dir": str(venv)})
    config = {"tools_dir": str(tools), "app_dir": str(app), **({"commit": "a" * 40} if component != "nightly-replay" else {}), **extra}
    text = f'schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n[components.{component}]\nhost = "h"\n[components.{component}.config]\n'
    (tmp_path / "site.toml").write_text(text + "".join(f'{k} = "{v}"\n' for k, v in config.items()))
    manifests = load_manifests(PATHS)
    steps = [s for s in manifests[component].install if s.id in ("prebuild-source", "prebuild", "source", "venv")]
    filled = {s.id.split("/")[1]: s for s in steps_for_host(load_site(tmp_path / "site.toml"), manifests, "h", [component])}
    (tools / "bin").mkdir(parents=True)
    (tools / "python").mkdir()
    (tools / "bin" / "uv").write_text(f'#!/bin/sh\necho "$CARGO_TARGET_DIR $*" >> "{tmp_path}/asked"\n{uv_body}\n')
    (tools / "bin" / "uv").chmod(0o755)
    python = tools / "python" / "py"
    python.write_text("#!/bin/sh\nexit 0\n")
    python.chmod(0o755)
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(python)
    (venv / "old-environment").write_text("in use")
    return filled, [s.id for s in steps], venv


def _run_argvs(step):
    import subprocess

    for argv in step.params["argv"]:
        if subprocess.run(argv, capture_output=True).returncode:
            return False
    return True


@pytest.mark.parametrize("component", ["core", "household-admin", "nightly-replay"])
def test_a_build_that_fails_leaves_the_environment_in_use(tmp_path, component):
    steps, _, venv = _venv_host(tmp_path, component, "exit 1")
    assert not _run_argvs(steps["venv"])
    assert (venv / "old-environment").read_text() == "in use"


@pytest.mark.parametrize("component", ["core", "household-admin"])
def test_the_new_commit_is_built_beside_the_code_in_use_before_it_replaces_it(tmp_path, component):
    steps, order, venv = _venv_host(tmp_path, component, "exit 1")
    assert order.index("prebuild-source") < order.index("prebuild") < order.index("source") < order.index("venv")
    assert f"{component}/prebuild" in steps["source"].after
    staged = steps["prebuild-source"].params["dest"]
    assert steps["prebuild-source"].kind == "staging" and staged != steps["source"].params["dest"]
    assert not _run_argvs(steps["prebuild"])
    asked = (tmp_path / "asked").read_text()
    assert f"--project {staged} " in asked and str(venv) not in asked
    assert (venv / "old-environment").read_text() == "in use"


@pytest.mark.parametrize("component", ["core", "household-admin", "nightly-replay"])
def test_the_rules_are_rebuilt_from_clean_and_imported_before_an_environment_counts(tmp_path, component):
    """Commit times are what git archive stamps, so going back to an older commit must not let cargo or uv keep a build."""
    # the fake "sync" leaves a python that cannot import the rules, as a stale module would
    steps, _, venv = _venv_host(tmp_path, component, 'printf "#!/bin/sh\\nexit 1\\n" > "$(dirname "$0")/../python/py"')
    target = tmp_path / "tools" / "cargo-target"
    (target / "release").mkdir(parents=True)
    assert not _run_argvs(steps["venv"])
    assert not target.exists()
    assert "--reinstall-package onmysayso-policy" in (tmp_path / "asked").read_text()


def test_the_replay_environment_is_rebuilt_for_a_new_commit_with_the_same_lock(tmp_path):
    import subprocess

    steps, _, venv = _venv_host(tmp_path, "nightly-replay", "exit 0")
    app = tmp_path / "app"
    app.mkdir()
    (app / "uv.lock").write_text("lock")
    (app / ".onmysayso-commit").write_text("a" * 40)
    assert _run_argvs(steps["venv"])
    assert subprocess.run(steps["venv"].params["check"]).returncode == 0
    (app / ".onmysayso-commit").write_text("b" * 40)
    assert subprocess.run(steps["venv"].params["check"]).returncode != 0


def test_a_host_without_rust_is_not_given_a_compiler_nobody_pinned():
    settings = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["uv"]["extra-build-variables"]
    assert settings["onmysayso-policy"] == {"MATURIN_NO_INSTALL_RUST": "1"}


@pytest.mark.parametrize("component", ["core", "household-admin", "nightly-replay"])
def test_an_environment_with_an_interpreter_from_elsewhere_is_made_anew(tmp_path, component):
    import subprocess
    import sys

    steps, _, venv = _venv_host(tmp_path, component, "exit 0")
    (venv / "bin" / "python").unlink()
    (venv / "bin" / "python").symlink_to(sys.executable)
    argvs = steps["venv"].params["argv"]
    for argv in argvs[:next(n for n, argv in enumerate(argvs) if "sync" in argv) + 1]:
        assert subprocess.run(argv, capture_output=True).returncode == 0
    assert not (venv / "old-environment").exists()


def test_the_readme_prepares_a_fresh_debian_for_compiling_the_rules():
    readme = (ROOT / "README.md").read_text()
    commands = readme.split("## Before anything else")[1].split("```")[1]
    apt = next(line for line in commands.splitlines() if line.startswith("sudo apt install"))
    assert {"gcc", "libc6-dev"} <= set(apt.split("#")[0].split())
    assert "sh.rustup.rs" in commands
    assert "\n  - **Intel Macs are not supported**" in readme   # a note under Hardware, not a need of its own


def test_the_wizard_installs_the_uv_that_wrote_the_lock():
    import re
    gate = re.search(r"UV_PIN=(\S+)", (ROOT / "scripts" / "uv-pin.env").read_text()).group(1)
    wizard = load_manifests(PATHS)["core"].config
    assert next(k.default for k in wizard if k.key == "uv_version") == gate


def test_livekit_needs_a_lan_address_and_refuses_loopback(tmp_path):
    import pytest
    from onmysayso_infra.setup import SetupError, steps_for_host
    from onmysayso_infra.site import load_site
    for body in ("", 'node_ip = "127.0.0.1"\n', 'node_ip = "0.0.0.0"\n'):
        site = tmp_path / "s.toml"
        site.write_text('schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n[components.livekit-sfu]\nhost = "h"\n'
                        '[components.livekit-sfu.config]\n' + body)
        with pytest.raises(SetupError):
            steps_for_host(load_site(site), load_manifests(PATHS), "h", ["livekit-sfu"])


def test_every_committed_manifest_builds_an_install_plan_with_every_placeholder_filled(tmp_path):
    """A ${} typo in a template or argv must fail here, not on a host."""
    import re
    import tomllib

    from onmysayso_infra.setup import steps_for_host
    from onmysayso_infra.site import load_site
    manifests = load_manifests(PATHS)
    given = {"core": 'commit = "' + "a" * 40 + '"\nllm_url = "http://192.0.2.20:8080"\nllm_model = "m"\n',
             "household-admin": 'commit = "' + "a" * 40 + '"\n',
             "atom-echo-firmware": 'commit = "' + "a" * 40 + '"\ndevice_address = "192.0.2.31"\n',
             "voice-pe-firmware": 'commit = "' + "a" * 40 + '"\ndevice_address = "192.0.2.30"\n',
             "esphome-satellite": 'commit = "' + "a" * 40 + '"\n',
             "livekit-sfu": 'node_ip = "192.0.2.10"\n', "matrix-homeserver": 'server_name = "example.org"\n'}
    site_file = tmp_path / "site.toml"
    body = 'schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n'
    for cid, m in manifests.items():
        if not m.install:
            continue
        body += f'[components.{cid}]\nhost = "h"\n[components.{cid}.config]\n{given.get(cid, "")}'
    site_file.write_text(body)
    tomllib.loads(body)
    steps = steps_for_host(load_site(site_file), manifests, "h")
    assert steps and not [s.id for s in steps if re.search(r"\$\{[A-Za-z_.]+\}", str(s.params).replace("${LIVEKIT", ""))]


def test_the_version_checks_of_the_pip_installs_pass_only_for_the_installed_versions(tmp_path):
    import importlib.metadata as md
    import subprocess
    import sys

    from onmysayso_infra.setup import steps_for_host
    from onmysayso_infra.site import load_site
    site = tmp_path / "s.toml"
    site.write_text('schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n[components.wyoming-piper]\nhost = "h"\n'
                    '[components.wyoming-piper.config]\nversion = "1.0"\npiper_version = "2.0"\n')
    step = next(s for s in steps_for_host(load_site(site), load_manifests(PATHS), "h", ["wyoming-piper"]) if s.id == "wyoming-piper/venv")
    check = list(step.params["check"])
    check[check.index("sh", 1) + 1] = sys.executable   # the interpreter argument follows the script's "sh" placeholder
    pairs = [i for i, a in enumerate(check) if a in ("wyoming-piper", "piper-tts")]
    assert subprocess.run(check, capture_output=True).returncode != 0                      # these packages are not installed here at those versions
    real = md.version("pytest")
    check2 = check[:pairs[0]] + ["pytest", real, "pytest", real]
    assert subprocess.run(check2, capture_output=True).returncode == 0                     # right versions: done
    assert subprocess.run(check[:pairs[0]] + ["pytest", real, "pytest", "0.0.0"], capture_output=True).returncode != 0   # one wrong: not done


def test_a_remote_model_endpoint_needs_the_explicit_opt_in(tmp_path):
    import pytest

    from onmysayso_infra.setup import SetupError, steps_for_host
    from onmysayso_infra.site import load_site
    for url, ok_without_flag in (("http://127.0.0.1:18090", True), ("http://192.0.2.9:8080", True), ("http://198.51.100.5/v1", True),
                                 ("http://api.example.com/v1", False), ("https://8.8.8.8/v1", False), ("http://[::1]:1/v1", True),
                                 ("http://[::ffff:8.8.8.8]:80/v1", False), ("http://[::ffff:198.51.100.5]:80/v1", True),
                                 ("http://[::ffff:127.0.0.1]:80/v1", True), ("http://[2002:808:808::1]:80/v1", False), ("http://[2001:0:4136:e378:8000:63bf:3fff:fdd2]:80/v1", False),
                                 ("http://100.64.0.1:80/v1", False), ("http://[fe80::1]:80/v1", True), ("http://localhost:80/v1", False)):
        site = tmp_path / "s.toml"
        site.write_text('schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n[components.core]\nhost = "h"\n[components.core.config]\n'
                        f'commit = "{"a" * 40}"\nllm_url = "{url}"\nllm_model = "m"\n')
        if ok_without_flag:
            assert steps_for_host(load_site(site), load_manifests(PATHS), "h", ["core"])
        else:
            with pytest.raises(SetupError):
                steps_for_host(load_site(site), load_manifests(PATHS), "h", ["core"])
            site.write_text(site.read_text() + "llm_remote_ok = true\n")
            assert steps_for_host(load_site(site), load_manifests(PATHS), "h", ["core"])


def test_every_package_a_manifest_syncs_is_a_workspace_member():
    """A `uv sync --package` naming a package this tree lacks fails only on a real host, halfway through an install."""
    root = Path(__file__).resolve().parents[1]
    members = set()
    for project in [*root.glob("libs/*/pyproject.toml"), *root.glob("apps/*/pyproject.toml"), *root.glob("core*/pyproject.toml")]:
        members.add(tomllib.loads(project.read_text())["project"]["name"])
    wanted = []
    for manifest in root.glob("deploy/*/component.toml"):
        for step in tomllib.loads(manifest.read_text()).get("install", []):
            for argv in step.get("argv", []):
                if isinstance(argv, list):
                    wanted += [(manifest.parent.name, argv[i + 1]) for i, word in enumerate(argv) if word == "--package"]
    assert wanted, "no manifest syncs a package: this test has nothing to check"
    assert [w for w in wanted if w[1] not in members] == []


def test_every_secret_file_has_a_mode_check_that_repair_can_act_on():
    """A secret left world-readable must be reported and fixable, not only created with the right mode."""
    root = Path(__file__).resolve().parents[1]
    missing = []
    for manifest in root.glob("deploy/core/component.toml"):
        data = tomllib.loads(manifest.read_text())
        checked = {c["path"] for c in data.get("health", []) if c.get("fix") == "tighten-mode" and c.get("mode_max") == "0600"}
        missing += [s["path"] for s in data.get("install", []) if s["kind"] == "secret-file" and s["path"] not in checked]
    assert missing == []


def test_the_core_venv_syncs_every_workspace_library_the_core_imports():
    """The other direction: a library core-py imports but the install step omits starts fine in the repo and not on a host."""
    root = Path(__file__).resolve().parents[1]
    libraries = {p.parent.name for p in root.glob("libs/*/pyproject.toml")}
    imported = set()
    for source in root.glob("core-py/**/*.py"):
        if "tests" in source.parts or ".venv" in source.parts:
            continue
        for module in re.findall(r"^\s*(?:from|import) (onmysayso_[a-z]+)", source.read_text(), re.M):
            imported.add(module.replace("_", "-"))
    data = tomllib.loads((root / "deploy/core/component.toml").read_text())
    synced = {w for s in data["install"] if s["id"] == "venv" for argv in s["argv"] for i, w in enumerate(argv[1:], 1) if argv[i - 1] == "--package"}
    # uv sync also installs what each selected member depends on: follow those edges
    requires = {}
    for project in [*root.glob("libs/*/pyproject.toml"), *root.glob("apps/*/pyproject.toml")]:
        meta = tomllib.loads(project.read_text())["project"]
        requires[meta["name"]] = {re.split(r"[\[<>=!~; ]", d, maxsplit=1)[0] for d in meta.get("dependencies", [])}
    todo = list(synced)
    while todo:
        for dep in requires.get(todo.pop(), set()) - synced:
            synced.add(dep)
            todo.append(dep)
    assert imported and (imported & libraries) - synced == set()


def test_the_core_install_leaves_the_developer_packages_out_of_the_lock():
    """The lock records developer packages as dependency groups, which ``--no-default-groups`` leaves out. A lock written
    by a uv that lists them as plain requirements would install them on every host (6 GB, with CUDA)."""
    venv = next(s for s in load_manifests(PATHS)["core"].install if s.id == "venv")
    sync = next(c for c in venv.params["argv"] if "sync" in c)
    assert "--frozen" in sync and "--no-default-groups" in sync
    manifest = tomllib.loads((ROOT / "uv.lock").read_text())["manifest"]
    assert "requirements" not in manifest and "dev" in manifest["dependency-groups"]


@pytest.mark.parametrize("bind, reach", [(None, "this machine only"), ("0.0.0.0", "every machine"), ("192.0.2.7", "every machine")])
def test_the_speech_servers_listen_on_this_machine_unless_told_otherwise_and_the_plan_says_so(tmp_path, bind, reach):
    from onmysayso_infra.setup import listens, steps_for_host
    from onmysayso_infra.site import load_site

    ids = ["wyoming-piper", "wyoming-faster-whisper"]
    text = 'schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n'
    for cid in ids:
        text += f'[components.{cid}]\nhost = "h"\n' + (f'[components.{cid}.config]\nbind = "{bind}"\n' if bind else "")
    (tmp_path / "site.toml").write_text(text)
    site, manifests = load_site(tmp_path / "site.toml"), load_manifests(PATHS)
    units = [s.params["content"] for s in steps_for_host(site, manifests, "h") if s.kind == "unit"]
    assert len(units) == 2 and all(f"--uri tcp://{bind or '127.0.0.1'}:" in u for u in units)
    lines = listens(site, manifests, "h")
    assert len(lines) == 2 and all(reach in line and "ssh tunnel" in line and "TLS" not in line for line in lines)
    assert len(listens(site, manifests, "h", ["wyoming-piper"])) == 1
    assert all(("must use that address too" in line) == (bind == "192.0.2.7") for line in lines)


@pytest.mark.parametrize("cid", ["matrix-homeserver", "wyoming-piper", "wyoming-faster-whisper"])
def test_a_new_bind_address_changes_the_unit_so_that_the_service_is_restarted_and_ipv6_is_refused(tmp_path, cid):
    from onmysayso_infra.setup import SetupError, steps_for_host
    from onmysayso_infra.site import load_site

    def unit(bind: str) -> str:
        name = 'server_name = "example.org"\n' if cid == "matrix-homeserver" else ""
        (tmp_path / "site.toml").write_text('schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n'
                                            f'[components.{cid}]\nhost = "h"\n[components.{cid}.config]\n{name}bind = "{bind}"\n')
        steps = steps_for_host(load_site(tmp_path / "site.toml"), load_manifests(PATHS), "h")
        return next(str(s.params["content"]) for s in steps if s.kind == "unit")

    assert unit("127.0.0.1") != unit("192.0.2.7")
    with pytest.raises(SetupError, match="IPv4"):
        unit("::1")


class Homeserver:
    """A machine with the homeserver on it. A start reads the configuration only when the service is stopped."""

    def __init__(self, tmp_path):
        from onmysayso_infra.engine import Journal
        from onmysayso_infra.targets import LocalTarget
        (tmp_path / "stage/etc/systemd/system").mkdir(parents=True)
        self.path, self.config, self.running = tmp_path, tmp_path / "stage/etc/tuwunel/tuwunel.toml", ""
        self.no_reload = False
        self.refused, self.cut = "", ""   # an address it does not start on; a systemctl verb during which the link drops
        self.target, self.journal = LocalTarget(tmp_path / "stage", self.run, allow_commands=True), Journal(tmp_path / "journal.jsonl")

    def run(self, argv, timeout):
        from onmysayso_infra.ssh_transport import RunResult, TransportError
        if argv[0] != "systemctl":
            return RunResult(0, "")
        if argv[1] == self.cut:
            self.cut = ""
            raise TransportError("the link dropped")
        if argv[1] == "daemon-reload" and self.no_reload:
            return RunResult(255, "")
        if argv[1] == "stop":
            self.running = ""
        if argv[1] == "start" and not self.running:
            self.running = re.search(r'address = "?\[?"?([0-9.]+)', self.config.read_text())[1]
            if self.running == self.refused:
                self.running = ""
                return RunResult(1, "")
        return RunResult(3 if argv[1] == "is-active" and not self.running else 0, "")

    def change(self, bind, run):
        from onmysayso_infra.engine import apply, make_plan
        from onmysayso_infra.setup import steps_for_host
        from onmysayso_infra.site import load_site
        (self.path / "site.toml").write_text('schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n[components.matrix-homeserver]\nhost = "h"\n'
                                             f'[components.matrix-homeserver.config]\nserver_name = "example.org"\nbind = "{bind}"\n')
        self.plan = make_plan(steps_for_host(load_site(self.path / "site.toml"), load_manifests(PATHS), "h"), self.target)
        return apply(self.plan, self.plan.hash, self.target, self.journal, run)

    def undo(self, run):
        from onmysayso_infra.engine import rollback
        return rollback(self.plan, self.target, self.journal, run)


@pytest.mark.parametrize("refused", ["", "192.0.2.7"])
@pytest.mark.parametrize("ran", [True, False])
def test_undoing_a_new_address_leaves_the_homeserver_as_it_was(tmp_path, refused, ran):
    m = Homeserver(tmp_path)
    assert not m.change("127.0.0.1", "one").failed and m.running == "127.0.0.1"
    m.running, m.refused = m.running if ran else "", refused
    result = m.change("192.0.2.7", "two")
    assert bool(result.failed) == bool(refused) and ("only the unit file was put back" in result.why and "still there" in result.why) == bool(refused)
    attention = m.undo("two")[1]
    assert m.running == ("127.0.0.1" if ran else "") and '"127.0.0.1"' in m.config.read_text()
    assert attention == ([result.failed] if refused else []) and m.journal.to_restart("two") == []


@pytest.mark.parametrize("cut", ["file", "start"])
def test_an_undo_that_was_cut_off_is_finished_by_running_it_again(tmp_path, monkeypatch, cut):
    from onmysayso_infra.ssh_transport import TransportError
    m = Homeserver(tmp_path)
    m.change("127.0.0.1", "one")
    m.change("192.0.2.7", "two")
    copy = m.target.copy_file

    def drop(src, dst, mode):
        if dst.endswith("tuwunel.toml"):
            monkeypatch.setattr(m.target, "copy_file", copy)
            if cut == "file":
                raise TransportError("the link dropped")
            m.cut = "start"   # the file is restored, and the restart after it is cut off
        copy(src, dst, mode)

    monkeypatch.setattr(m.target, "copy_file", drop)
    with pytest.raises(TransportError):
        m.undo("two")
    assert m.running != "127.0.0.1" and m.journal.to_restart("two")
    assert m.undo("two")[1] == [] and m.running == "127.0.0.1" and m.journal.to_restart("two") == []


@pytest.mark.parametrize("verb", ["daemon-reload", "enable", "start"])
def test_an_undo_cut_off_while_it_puts_the_unit_back_is_finished_by_running_it_again(tmp_path, verb):
    from onmysayso_infra.ssh_transport import TransportError
    m = Homeserver(tmp_path)
    m.change("127.0.0.1", "one")
    m.change("192.0.2.7", "two")
    m.cut = verb
    with pytest.raises(TransportError):
        m.undo("two")
    assert m.undo("two")[1] == [] and m.running == "127.0.0.1"


def test_undo_does_not_start_a_service_systemd_may_know_by_its_changed_unit(tmp_path):
    m = Homeserver(tmp_path)
    m.change("127.0.0.1", "one")
    m.change("192.0.2.7", "two")
    m.no_reload = True
    assert m.undo("two")[1] == ["tuwunel.service does not start again"] and m.journal.to_restart("two")
    m.no_reload = False
    assert m.undo("two")[1] == [] and m.running == "127.0.0.1"


def test_the_command_line_shows_and_finishes_a_restart(tmp_path, monkeypatch, capsys):
    from onmysayso_infra import setup_cli
    m = Homeserver(tmp_path)
    m.change("127.0.0.1", "one")
    m.change("192.0.2.7", "two")
    monkeypatch.setattr(setup_cli, "_context", lambda a, runner, need_plan: (m.plan, m.target, "", tmp_path, []))
    args = argparse.Namespace(setup_command="rollback", run_id="two", yes=True)
    m.no_reload = True
    assert setup_cli.run(args) == 1
    shown = capsys.readouterr().out
    assert shown.index("start it again") < shown.index("Undid") and "does not start again" in shown
    m.no_reload = False
    assert setup_cli.run(args) == 0 and m.running == "127.0.0.1"
    m.cut = "start"
    m.change("192.0.2.8", "three")
    m.undo("three")
    assert setup_cli.run(argparse.Namespace(**{**vars(args), "run_id": "three"})) == 1
    assert "Needs a person" in capsys.readouterr().out
    m.journal.add(run="four", step="matrix-homeserver/unit", state="started", kind="unit", params={"name": "tuwunel.service"}, host="")  # nothing else was done
    assert setup_cli.run(argparse.Namespace(**{**vars(args), "run_id": "four"})) == 1
    assert "did not finish: matrix-homeserver/unit" in capsys.readouterr().out


def test_undo_says_when_a_service_does_not_start_again(tmp_path):
    m = Homeserver(tmp_path)
    m.change("127.0.0.1", "one")
    m.change("192.0.2.7", "two")
    m.refused = "127.0.0.1"
    assert m.undo("two")[1] == ["tuwunel.service does not start again"]


def test_a_new_unit_left_by_a_dropped_link_is_not_started_by_undo(tmp_path):
    m = Homeserver(tmp_path)
    m.change("127.0.0.1", "one")
    m.cut = "start"
    failed = m.change("192.0.2.7", "two").failed
    assert m.undo("two")[1] == [failed] and m.running == ""


def test_the_health_checks_ask_where_the_service_listens():
    manifests = load_manifests(PATHS)
    for cid in ("wyoming-faster-whisper", "wyoming-piper", "matrix-homeserver"):
        check = next(c for c in manifests[cid].checks if c.kind in ("tcp", "http"))
        assert check.params["on_host"] is True and "${bind}" in str(check.params.get("host") or check.params["url"])


@pytest.mark.parametrize("named", [False, True])
def test_key_names_reach_the_household_file_only_when_set(tmp_path, named: bool) -> None:
    """The unit loads keys from a secrets file the installer never touches; the household file only names them."""
    import json
    import subprocess

    cfg = tmp_path / "household.json"
    extra = {"llm_api_key_env": "MODEL_KEY", "ha_token_env": "HOME_TOKEN"} if named else {}
    steps = _core_steps(tmp_path, config_path=str(cfg), ha_url="http://192.0.2.9:8123", **extra)
    step = steps["core/household"]
    envf = tmp_path / "core.env"
    envf.write_text("CORE_DEVICE_TOKEN=tok\n")
    py = list(next(a for a in step.params["argv"] if a[0] == "python3"))
    py[3] = str(envf)
    assert subprocess.run(py, capture_output=True, text=True).returncode == 0
    d = json.loads(cfg.read_text())
    assert d["llm"].get("api_key_env") == ("MODEL_KEY" if named else None)
    assert d["ha"].get("token_env") == ("HOME_TOKEN" if named else None)
    assert d["ha"]["dry_run"] is (not named)
    assert "EnvironmentFile=-/etc/onmysayso/secrets.env" in (ROOT / "deploy" / "core" / "onmysayso-core.service.tmpl").read_text()
    # H16: pin key names in household.inputs and the unit comment.
    inputs = steps["core/household-inputs"].params["content"]
    unit = steps["core/unit"].params["content"]
    want_llm = "MODEL_KEY" if named else "none"
    want_ha = "HOME_TOKEN" if named else "none"
    assert f"llm_api_key_env={want_llm}\n" in inputs and f"ha_token_env={want_ha}\n" in inputs
    assert f"keys={want_llm}/{want_ha} " in unit


def _run_merge(tmp_path, cfg, envf, applied, **extra):
    import subprocess

    steps = _core_steps(tmp_path, config_path=str(cfg), **extra)
    py = list(next(a for a in steps["core/household"].params["argv"] if a[0] == "python3"))
    py[3] = str(envf)
    py[py.index("/etc/onmysayso/household.applied")] = str(applied)
    res = subprocess.run(py, capture_output=True, text=True)
    return res, steps["core/household-inputs"].params["content"]


def test_returning_key_settings_to_none_or_changing_llm_url_drops_only_installer_owned_keys(tmp_path):
    """F1 and F3: household.applied records what the installer wrote; hand-added keys are never dropped."""
    import json

    cfg, envf, applied = tmp_path / "household.json", tmp_path / "core.env", tmp_path / "household.applied"
    envf.write_text("CORE_DEVICE_TOKEN=tok\n")

    # Run 1: installer writes both key names and enables real HA control.
    res, inputs1 = _run_merge(tmp_path, cfg, envf, applied, llm_api_key_env="MODEL_KEY", ha_token_env="HOME_TOKEN", ha_url="http://192.0.2.9:8123")
    assert res.returncode == 0, res.stderr
    applied.write_text(inputs1)
    d1 = json.loads(cfg.read_text())
    assert d1["llm"] == {"url": "http://192.0.2.20:8080", "model": "m", "api_key_env": "MODEL_KEY"}
    assert d1["ha"] == {"url": "http://192.0.2.9:8123", "token_env": "HOME_TOKEN", "dry_run": False}

    # Run 2 (F1 + F3): llm_url changes, both settings removed (default "none") -> drops installer keys and restores dry_run.
    res, inputs2 = _run_merge(tmp_path, cfg, envf, applied, llm_url="http://192.0.2.30:8080")
    assert res.returncode == 0, res.stderr
    applied.write_text(inputs2)
    d2 = json.loads(cfg.read_text())
    assert d2["llm"] == {"url": "http://192.0.2.30:8080", "model": "m"}
    assert d2["ha"] == {"url": "http://127.0.0.1:8123", "dry_run": True}

    # Run 3: explicit "none" with same llm_url also drops installer-written MODEL_KEY and HOME_TOKEN.
    res, inputs3 = _run_merge(tmp_path, cfg, envf, applied, llm_api_key_env="MODEL_KEY", ha_token_env="HOME_TOKEN", ha_url="http://192.0.2.9:8123")
    assert res.returncode == 0, res.stderr
    applied.write_text(inputs3)
    res, inputs4 = _run_merge(tmp_path, cfg, envf, applied, llm_api_key_env="none", ha_token_env="none", ha_url="http://192.0.2.9:8123")
    assert res.returncode == 0, res.stderr
    applied.write_text(inputs4)
    d4 = json.loads(cfg.read_text())
    assert d4["llm"] == {"url": "http://192.0.2.20:8080", "model": "m"}
    assert d4["ha"] == {"url": "http://192.0.2.9:8123", "dry_run": True}

    # Hand-added keys (not in household.applied) survive llm_url change and "none".
    d4["llm"]["api_key_env"] = "HAND_LLM"
    d4["ha"]["token_env"] = "HAND_HA"
    d4["ha"]["dry_run"] = False
    cfg.write_text(json.dumps(d4))
    res, _ = _run_merge(tmp_path, cfg, envf, applied, llm_url="http://192.0.2.40:8080", llm_api_key_env="none", ha_token_env="none")
    assert res.returncode == 0, res.stderr
    d5 = json.loads(cfg.read_text())
    assert d5["llm"] == {"url": "http://192.0.2.40:8080", "model": "m", "api_key_env": "HAND_LLM"}
    assert d5["ha"] == {"url": "http://192.0.2.9:8123", "token_env": "HAND_HA", "dry_run": False}

    # Hand-replaced keys (different from household.applied) also survive returning settings to "none".
    res, inputs6 = _run_merge(tmp_path, cfg, envf, applied, llm_api_key_env="MODEL_KEY", ha_token_env="HOME_TOKEN", ha_url="http://192.0.2.9:8123")
    assert res.returncode == 0, res.stderr
    applied.write_text(inputs6)
    d6 = json.loads(cfg.read_text())
    d6["llm"]["api_key_env"] = "OWNER_LLM"
    d6["ha"]["token_env"] = "OWNER_HA"
    cfg.write_text(json.dumps(d6))
    res, _ = _run_merge(tmp_path, cfg, envf, applied, llm_api_key_env="none", ha_token_env="none")
    assert res.returncode == 0, res.stderr
    d7 = json.loads(cfg.read_text())
    assert d7["llm"]["api_key_env"] == "OWNER_LLM"
    assert d7["ha"] == {"url": "http://192.0.2.9:8123", "token_env": "OWNER_HA", "dry_run": False}


@pytest.mark.parametrize("key", ["llm_api_key_env", "ha_token_env"])
@pytest.mark.parametrize("bad", [
    "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6",   # 32-char lowercase hex
    "MyUnprefixedSecretToken123456",       # mixed-case key
    "A" * 65,                              # too long
    "1STARTS_WITH_DIGIT",
    "NAME=value",
    "sk-1234567890abcdef",
    "HAS-DASH",
    "HAS SPACE",
])
def test_key_settings_refuse_pasted_keys_at_plan_and_in_merge_without_echoing_them(tmp_path, key: str, bad: str) -> None:
    """F2: only 'none' or [A-Z_][A-Z0-9_]{0,63} is accepted; refused values are never echoed."""
    import subprocess

    from onmysayso_infra.setup import SetupError
    from onmysayso_infra.site import SiteError

    with pytest.raises((SetupError, SiteError)) as exc:
        _core_steps(tmp_path, **{key: bad})
    assert bad not in str(exc.value)

    # Second line of defence: merge script itself refuses bad values without echoing them.
    cfg = tmp_path / "household.json"
    envf = tmp_path / "core.env"
    envf.write_text("CORE_DEVICE_TOKEN=tok\n")
    step = _core_steps(tmp_path, config_path=str(cfg))["core/household"]
    py = list(next(a for a in step.params["argv"] if a[0] == "python3"))
    py[3] = str(envf)
    py[12 if key == "llm_api_key_env" else 13] = bad
    res = subprocess.run(py, capture_output=True, text=True)
    assert res.returncode != 0 and bad not in (res.stdout + res.stderr) and not cfg.exists()


@pytest.mark.parametrize(("existing_ha", "ha_url", "expected_ha"), [
    # F8: ordinary upgrade from wizard dry-run file writes token_env, url and dry_run=False.
    ({"url": "http://127.0.0.1:8123", "dry_run": True}, "http://192.0.2.9:8123",
     {"url": "http://192.0.2.9:8123", "token_env": "HOME_TOKEN", "dry_run": False}),
    # F8: live url with another token_env and explicit ha_url updates both.
    ({"url": "http://old-ha:8123", "token_env": "OLD_TOKEN", "dry_run": False}, "http://192.0.2.9:8123",
     {"url": "http://192.0.2.9:8123", "token_env": "HOME_TOKEN", "dry_run": False}),
    # F5: existing live url is kept when ha_url stays at the loopback default.
    ({"url": "http://real-ha:8123", "token_env": "OLD_TOKEN", "dry_run": False}, "http://127.0.0.1:8123",
     {"url": "http://real-ha:8123", "token_env": "HOME_TOKEN", "dry_run": False}),
    ({"url": "http://real-ha:8123"}, "http://127.0.0.1:8123",
     {"url": "http://real-ha:8123", "token_env": "HOME_TOKEN", "dry_run": False}),
    # Fresh file with default ha_url.
    ({}, "http://127.0.0.1:8123",
     {"url": "http://127.0.0.1:8123", "token_env": "HOME_TOKEN", "dry_run": False}),
    # F5: hand-set dry_run=True alongside matching token_env stays True.
    ({"url": "http://real-ha:8123", "token_env": "HOME_TOKEN", "dry_run": True}, "http://127.0.0.1:8123",
     {"url": "http://real-ha:8123", "token_env": "HOME_TOKEN", "dry_run": True}),
])
def test_ha_token_env_upgrades_existing_files_and_preserves_hand_wired_url(tmp_path, existing_ha, ha_url, expected_ha):
    """F5 and F8: parametrized over existing household files, asserting the full ha and llm dicts."""
    import json

    cfg, envf, applied = tmp_path / "household.json", tmp_path / "core.env", tmp_path / "household.applied"
    envf.write_text("CORE_DEVICE_TOKEN=tok\n")
    cfg.write_text(json.dumps({"ha": existing_ha, "llm": {"url": "http://old:8080", "model": "old"}}))
    res, _ = _run_merge(tmp_path, cfg, envf, applied, ha_url=ha_url, ha_token_env="HOME_TOKEN", llm_api_key_env="MODEL_KEY")
    assert res.returncode == 0, res.stderr
    d = json.loads(cfg.read_text())
    assert d["ha"] == expected_ha
    assert d["llm"] == {"url": "http://192.0.2.20:8080", "model": "m", "api_key_env": "MODEL_KEY"}


def test_hand_set_dry_run_true_survives_later_merge_with_same_ha_token_env(tmp_path):
    """F5: after ha_token_env enables real control, setting dry_run=True by hand is kept on later merges."""
    import json

    cfg, envf, applied = tmp_path / "household.json", tmp_path / "core.env", tmp_path / "household.applied"
    envf.write_text("CORE_DEVICE_TOKEN=tok\n")
    res, inputs = _run_merge(tmp_path, cfg, envf, applied, ha_token_env="HOME_TOKEN", ha_url="http://127.0.0.1:8123")
    assert res.returncode == 0, res.stderr
    applied.write_text(inputs)
    d = json.loads(cfg.read_text())
    d["ha"] = {"url": "http://real-ha:8123", "token_env": "HOME_TOKEN", "dry_run": True}
    cfg.write_text(json.dumps(d))
    res, _ = _run_merge(tmp_path, cfg, envf, applied, ha_token_env="HOME_TOKEN", ha_url="http://127.0.0.1:8123", llm_model="m2")
    assert res.returncode == 0, res.stderr
    assert json.loads(cfg.read_text())["ha"] == {"url": "http://real-ha:8123", "token_env": "HOME_TOKEN", "dry_run": True}


@pytest.mark.parametrize(("section", "literal_key", "setting", "env_var"), [
    ("llm", "api_key", "llm_api_key_env", "MODEL_KEY"),
    ("ha", "token", "ha_token_env", "HOME_TOKEN"),
])
def test_literal_secret_plus_env_setting_is_refused_without_echoing_the_secret(tmp_path, section, literal_key, setting, env_var):
    """F9: adding *_env next to a literal secret would produce a config the core refuses."""
    import json

    cfg, envf, applied = tmp_path / "household.json", tmp_path / "core.env", tmp_path / "household.applied"
    envf.write_text("CORE_DEVICE_TOKEN=tok\n")
    sentinel = "literal-secret-never-echo"
    before = json.dumps({section: {literal_key: sentinel}})
    cfg.write_text(before)
    res, _ = _run_merge(tmp_path, cfg, envf, applied, **{setting: env_var})
    assert res.returncode != 0
    out = res.stdout + res.stderr
    assert literal_key in out and setting in out and sentinel not in out
    assert cfg.read_text() == before


def test_secrets_env_has_an_optional_owner_only_health_check_and_tighten_repair(tmp_path):
    """F6: absent secrets.env passes doctor; 0644 fails and tighten-mode repairs it; 0600 passes."""
    from onmysayso_infra.doctor import run_doctor
    from onmysayso_infra.repairs import repair_steps
    from onmysayso_infra.site import load_site
    from onmysayso_infra.probes import FileStat, HttpOutcome, TcpOutcome

    class Probes:
        def __init__(self, mode):
            self.mode = mode

        def tcp_connect_on_host(self, host, port, timeout):
            return TcpOutcome(True)

        def http_get_on_host(self, url, timeout):
            return HttpOutcome(200)

        def stat(self, path):
            if path == "/etc/onmysayso/secrets.env":
                return None if self.mode is None else FileStat(self.mode, 10, True)
            return FileStat(0o600, 10, True)

        def process_names(self):
            return ["python"]

    site_file = tmp_path / "site.toml"
    site_file.write_text('schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n[components.core]\nhost = "h"\n'
                         f'[components.core.config]\ncommit = "{"a" * 40}"\nllm_url = "http://192.0.2.20:8080"\nllm_model = "m"\n')
    site = load_site(site_file)
    manifests = load_manifests(PATHS)

    def check_sev(mode):
        r = run_doctor(site, manifests, Probes(mode), clock=lambda: 0.0)
        return next(c for c in r.components[0].checks if c.name == "key-file").severity

    assert check_sev(None) == "ok"
    assert check_sev(0o644) == "fail"
    assert check_sev(0o600) == "ok"
    from onmysayso_infra.setup import component_variables
    repairs = {s.id: s.params for s in repair_steps("tighten-mode", site, manifests, "core", component_variables(site, manifests, "core"))}
    assert repairs["core/mode-key-file"] == {"path": "/etc/onmysayso/secrets.env", "mode": "0600", "optional": True}

    from onmysayso_infra.engine import mode_apply, mode_undo

    class Absent:
        def stat(self, path):
            return None

        def set_mode(self, path, mode):
            raise AssertionError("an absent file has no mode to set")

    from onmysayso_infra.engine import Journal, Step, apply, make_plan

    plan = make_plan([Step("core/mode-key-file", "mode", repairs["core/mode-key-file"])], Absent())
    result = apply(plan, plan.hash, Absent(), Journal(tmp_path / "journal"), "r1")
    assert result.failed == "", result.why   # the repair holds with nothing there to tighten
    mode_undo(Absent(), repairs["core/mode-key-file"], mode_apply(Absent(), repairs["core/mode-key-file"]))


def test_rollback_restores_preexisting_household_json_and_removes_new_applied(tmp_path):
    """F4: rolling back an upgrade that added key names restores the prior household.json instead of leaving the core broken."""
    import json
    import shutil
    import subprocess

    from onmysayso_infra.engine import Journal, Step, apply, make_plan, rollback
    from onmysayso_infra.ssh_transport import RunResult
    from onmysayso_infra.targets import LocalTarget

    stage = tmp_path / "stage"
    etc = stage / "etc/onmysayso"
    etc.mkdir(parents=True)
    cfg = etc / "household.json"
    prior = json.dumps({"version": 1, "state_dir": "/var/lib/onmysayso", "turn_deadline_s": 20,
                        "devices": [], "llm": {"url": "http://192.0.2.20:8080", "model": "m"},
                        "ha": {"url": "http://127.0.0.1:8123", "dry_run": True}})
    cfg.write_text(prior)
    cfg.chmod(0o600)
    (etc / "core.env").write_text("CORE_DEVICE_TOKEN=tok\n")
    raw_step = _core_steps(tmp_path, llm_api_key_env="MODEL_KEY", ha_token_env="HOME_TOKEN")["core/household"]
    inputs = _core_steps(tmp_path, llm_api_key_env="MODEL_KEY", ha_token_env="HOME_TOKEN")["core/household-inputs"].params["content"]
    (etc / "household.inputs").write_text(inputs)

    def stage_run(argv, timeout=30):
        mapped = [str(stage) + a if a.startswith("/etc/onmysayso/") else a for a in argv]
        if mapped[0] == "cp":
            shutil.copy2(mapped[1], mapped[2])
            return RunResult(0, "")
        if mapped[0] == "sh" and "onmysayso-prev-" in mapped[2]:
            return RunResult(0, "")
        r = subprocess.run(mapped, capture_output=True, text=True)
        return RunResult(r.returncode, r.stdout)

    target = LocalTarget(stage, stage_run, allow_commands=True)
    journal = Journal(tmp_path / "journal.jsonl")
    plan = make_plan([Step(raw_step.id, raw_step.kind, raw_step.params)], target)
    res = apply(plan, plan.hash, target, journal, "upg1")
    assert not res.failed
    upgraded = json.loads(cfg.read_text())
    assert upgraded["llm"]["api_key_env"] == "MODEL_KEY" and upgraded["ha"]["token_env"] == "HOME_TOKEN" and upgraded["ha"]["dry_run"] is False
    assert (etc / "household.applied").exists()

    undone, attention = rollback(plan, target, journal, "upg1")
    assert undone == ["core/household"] and attention == []
    assert cfg.read_text() == prior and (cfg.stat().st_mode & 0o777) == 0o600
    assert not (etc / "household.applied").exists()


def test_core_unit_refuses_to_start_when_named_secret_is_missing_and_succeeds_when_present(tmp_path):
    """F7: unit_apply checks variable names (never values) in secrets.env before touching systemd."""
    from onmysayso_infra.engine import Journal, Step, apply, make_plan
    from onmysayso_infra.ssh_transport import RunResult
    from onmysayso_infra.targets import LocalTarget

    stage = tmp_path / "stage"
    etc = stage / "etc/onmysayso"
    (stage / "etc/systemd/system").mkdir(parents=True)
    etc.mkdir(parents=True)
    ran = []

    def fake_run(argv, timeout=30):
        ran.append(argv)
        return RunResult(0, "")

    target = LocalTarget(stage, fake_run, allow_commands=True)

    # Absent secrets.env with a named variable fails without calling any mutating systemctl command.
    unit = _core_steps(tmp_path, llm_api_key_env="_MODEL_KEY", ha_token_env="HOME_TOKEN")["core/unit"]
    plan = make_plan([Step(unit.id, unit.kind, unit.params)], target)
    res = apply(plan, plan.hash, target, Journal(), "r1")
    mutating = [a for a in ran if a[0] == "systemctl" and a[1] != "is-active"]
    assert res.failed == "core/unit" and "_MODEL_KEY" in res.why and "HOME_TOKEN" in res.why and mutating == []

    # Wrong variable name fails without echoing the secret value or calling any mutating systemctl command.
    ran.clear()
    (etc / "secrets.env").write_text("WRONG_NAME=super-secret-value\n")
    res = apply(plan, plan.hash, target, Journal(), "r2")
    mutating = [a for a in ran if a[0] == "systemctl" and a[1] != "is-active"]
    assert res.failed == "core/unit" and "super-secret-value" not in res.why and mutating == []

    # Present names (including leading underscore) succeed.
    (etc / "secrets.env").write_text("_MODEL_KEY=super-secret-value\nHOME_TOKEN=ha-secret\n")
    res = apply(plan, plan.hash, target, Journal(), "r3")
    assert not res.failed and any(a[0] == "systemctl" and a[1] == "start" for a in ran)

    # Both settings "none" succeeds even when secrets.env does not exist.
    (etc / "secrets.env").unlink()
    ran.clear()
    unit_none = _core_steps(tmp_path)["core/unit"]
    plan_none = make_plan([Step(unit_none.id, unit_none.kind, unit_none.params)], target)
    assert not apply(plan_none, plan_none.hash, target, Journal(), "r4").failed


def test_core_docs_describe_key_settings_accurately():
    """F11: llm_url and ha_url docs match the new key-variable behaviour."""
    data = tomllib.loads((ROOT / "deploy/core/component.toml").read_text())
    docs = {c["key"]: c["doc"] for c in data["config"]}
    assert "reads no key for this slot" not in docs["llm_url"] and "llm_api_key_env" in docs["llm_url"]
    assert "ha_token_env" in docs["ha_url"] and "dry_run" in docs["ha_url"]


def test_a_hand_set_home_assistant_url_survives_naming_a_token_then_none_then_the_token_again(tmp_path):
    import json

    cfg, envf, applied = tmp_path / "household.json", tmp_path / "core.env", tmp_path / "household.applied"
    envf.write_text("CORE_DEVICE_TOKEN=tok\n")
    cfg.write_text(json.dumps({"ha": {"url": "http://real-ha:8123"}}))
    for name in ("HOME_TOKEN", "none", "HOME_TOKEN"):
        res, inputs = _run_merge(tmp_path, cfg, envf, applied, ha_token_env=name)
        assert res.returncode == 0, res.stderr
        applied.write_text(inputs)
        assert json.loads(cfg.read_text())["ha"]["url"] == "http://real-ha:8123", name


def test_household_refuses_a_local_decision_key_with_no_local_endpoint(tmp_path):
    cfg, envf, applied = tmp_path / "household.json", tmp_path / "core.env", tmp_path / "household.applied"
    envf.write_text("CORE_DEVICE_TOKEN=tok\n")
    cfg.write_text("{}")
    res, _ = _run_merge(tmp_path, cfg, envf, applied, decisions_local_api_key_env="LOCAL_KEY")
    assert res.returncode != 0 and "decisions_local_url" in res.stdout + res.stderr
    assert cfg.read_text() == "{}"


def test_household_takes_a_local_decision_key_only_with_a_site_endpoint(tmp_path):
    import json

    cfg, envf, applied = tmp_path / "household.json", tmp_path / "core.env", tmp_path / "household.applied"
    envf.write_text("CORE_DEVICE_TOKEN=tok\n")
    before = json.dumps({"decisions": {"local": {"url": "http://127.0.0.1:8001", "model": "hand"}}})
    cfg.write_text(before)
    res, _ = _run_merge(tmp_path, cfg, envf, applied, decisions_local_api_key_env="LOCAL_KEY")
    assert res.returncode != 0 and "household.json" in res.stdout + res.stderr
    assert cfg.read_text() == before


def test_a_service_of_this_repository_has_a_home_of_its_own():
    """Under DynamicUser, Python finds no home directory on a system without nss-systemd (Debian 12), and the core stopped at its start."""
    ours = [p for p in (ROOT / "deploy").glob("*/*.service.tmpl") if ("${app_dir}/.venv" in p.read_text() or "${venv_dir}" in p.read_text()) and "DynamicUser=yes" in p.read_text()]
    assert {p.parent.name for p in ours} == {"core", "esphome-satellite", "nightly-replay"}
    for p in ours:
        assert "\nEnvironment=HOME=${state_dir}\n" in p.read_text(), p


def _speech_site(tmp_path, *, core="", servers=("wyoming-faster-whisper", "wyoming-piper"), server_host="h", extra=None):
    """The core on host h, the named speech servers on `server_host` (`o` is another machine)."""
    site = tmp_path / "speech.toml"
    text = ('schema = 1\nsite = "t"\n[hosts.h]\ntransport = "ssh"\naddress = "192.0.2.10"\n'
            '[hosts.o]\ntransport = "ssh"\naddress = "192.0.2.11"\n[components.core]\nhost = "h"\n'
            f'[components.core.config]\ncommit = "{"a" * 40}"\nllm_url = "http://192.0.2.20:8080"\nllm_model = "m"\n{core}')
    for cid in servers:
        text += f'[components.{cid}]\nhost = "{server_host}"\n'
        if cfg := (extra or {}).get(cid):
            text += f"[components.{cid}.config]\n{cfg}\n"
    site.write_text(text)
    return site


def _speech_settings(tmp_path, **kw):
    from onmysayso_infra.components import effective_config
    from onmysayso_infra.site import load_site

    cfg = effective_config(load_site(_speech_site(tmp_path, **kw)), load_manifests(PATHS), "core")
    return cfg["stt_server"], cfg["tts_server"]


@pytest.mark.parametrize(("kw", "want"), [
    ({}, ("127.0.0.1:10300", "127.0.0.1:10200")),
    ({"servers": ()}, ("none", "none")),
    ({"extra": {"wyoming-faster-whisper": "port = 11300"}},
     ("127.0.0.1:11300", "127.0.0.1:10200")),
    ({"server_host": "o"}, ("none", "none")),   # they listen on their own machine only
    ({"server_host": "o", "extra": {c: 'bind = "0.0.0.0"' for c in ("wyoming-faster-whisper", "wyoming-piper")}},
     ("192.0.2.11:10300", "192.0.2.11:10200")),
    ({"extra": {c: 'bind = "0.0.0.0"' for c in ("wyoming-faster-whisper", "wyoming-piper")}},
     ("127.0.0.1:10300", "127.0.0.1:10200")),
    ({"extra": {"wyoming-faster-whisper": 'bind = "192.0.2.10"', "wyoming-piper": 'bind = "::1"'}},
     ("192.0.2.10:10300", "[::1]:10200")),
    ({"servers": ("wyoming-stt", "wyoming-tts"), "server_host": "o"}, ("192.0.2.11:10300", "192.0.2.11:10210")),
    ({"core": 'stt_server = "none"\ntts_server = "192.0.2.30:10200"\n'}, ("none", "192.0.2.30:10200")),
])
def test_the_core_is_given_the_speech_servers_the_site_places(tmp_path, kw, want):
    assert _speech_settings(tmp_path, **kw) == want


@pytest.mark.parametrize("line", ['stt_server = "somewhere"', 'tts_server = "host:99999"'])
def test_a_badly_written_speech_setting_is_refused(tmp_path, line):
    from onmysayso_infra.site import SiteError

    with pytest.raises(SiteError, match="core\\."):
        _speech_settings(tmp_path, core=line + "\n")


def test_the_household_file_gets_the_speech_servers_and_keeps_what_was_set_by_hand(tmp_path, monkeypatch):
    import json

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "core-py"))
    from household.config import parse_config

    cfg, envf, applied = tmp_path / "household.json", tmp_path / "core.env", tmp_path / "household.applied"
    envf.write_text("CORE_DEVICE_TOKEN=tok\n")

    def merged(stt="127.0.0.1:10300", tts="127.0.0.1:10200"):
        res, inputs = _run_merge(tmp_path, cfg, envf, applied, stt_server=stt, tts_server=tts)
        assert res.returncode == 0, res.stderr
        assert f"stt_server={stt}\ntts_server={tts}\n" in inputs   # a change makes the step run again
        applied.write_text(inputs)
        data = json.loads(cfg.read_text())
        parse_config(data, environ={})
        return data.get("stt"), data.get("tts")

    assert merged() == ({"host": "127.0.0.1", "port": 10300}, {"host": "127.0.0.1", "port": 10200})
    # A server that moved: what this step wrote follows.
    assert merged(tts="[::1]:10200")[1] == {"host": "::1", "port": 10200}
    # A language and a voice added by hand stay with them.
    data = json.loads(cfg.read_text())
    data["stt"]["language"], data["tts"]["voice"] = "de", "kerstin"
    cfg.write_text(json.dumps(data))
    stt, tts = merged(stt="192.0.2.11:10300")
    assert stt == {"host": "192.0.2.11", "port": 10300, "language": "de"} and tts["voice"] == "kerstin"
    # A rate written by hand goes when the server it was written for is replaced.
    data = json.loads(cfg.read_text())
    data["tts"]["sample_rate"] = 44100
    cfg.write_text(json.dumps(data))
    assert merged(stt="192.0.2.11:10300")[1]["sample_rate"] == 44100
    assert "sample_rate" not in merged(stt="192.0.2.11:10300", tts="192.0.2.12:10200")[1]
    # Taken out again when the site has none.
    assert merged(stt="none", tts="none") == (None, None)
    # A server written by hand is neither replaced nor removed.
    own = {"host": "192.0.2.40", "port": 9000}
    cfg.write_text(json.dumps({**json.loads(cfg.read_text()), "stt": own, "tts": {**own, "sample_rate": 44100}}))
    assert merged() == (own, {**own, "sample_rate": 44100})
    assert merged(stt="none", tts="none") == (own, {**own, "sample_rate": 44100})
