"""Every committed component manifest loads, and none carries an installation value (REVIEW.md: a private address,
.local or .ts.net name in a committed manifest is a finding; infra_literals is report-only, so this test enforces it)."""

import argparse
import re
import subprocess
import tomllib
from pathlib import Path

import pytest

from checks.infra_literals import scan_text
from librarian_infra.manifest import find_manifests, load_manifest, load_manifests

ROOT = Path(__file__).resolve().parents[1]
PATHS = find_manifests(ROOT)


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
    from librarian_infra.setup import steps_for_host
    from librarian_infra.site import load_site

    site_file = tmp_path / "site.toml"
    site_file.write_text('schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n[components.core]\nhost = "h"\n'
                         f'[components.core.config]\ncommit = "{"a" * 40}"\nllm_url = "http://192.0.2.20:8080"\nllm_model = "m"\n')
    manifests = load_manifests(PATHS)
    steps = steps_for_host(load_site(site_file), manifests, "h", ["core"])
    ids = [s.id for s in steps]
    assert ids == ["core/apt", "core/tools-venv", "core/uv", "core/source", "core/venv", "core/etc-dir", "core/device-token",
                   "core/household-inputs", "core/household", "core/unit"]
    unit = next(s for s in steps if s.kind == "unit")
    assert "--port 8765 --config %d/household.json" in unit.params["content"] and "LoadCredential=household.json:/etc/librarian/household.json" in unit.params["content"] and "${" not in unit.params["content"]
    assert next(s for s in steps if s.kind == "tree").params["commit"] == "a" * 40
    assert all("${" not in str(s.params) for s in steps)
    uv = next(s for s in steps if s.id == "core/uv")
    assert uv.params["argv"][-1] == "uv==0.13.8"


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

    from librarian_infra.setup import steps_for_host
    from librarian_infra.site import load_site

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

    from librarian_infra.setup import steps_for_host
    from librarian_infra.site import load_site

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

    from librarian_infra.setup import SetupError, steps_for_host
    from librarian_infra.site import load_site

    site_file = tmp_path / "site.toml"
    site_file.write_text('schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n[components.core]\nhost = "h"\n'
                         f'[components.core.config]\ncommit = "{"a" * 40}"\nllm_url = "http://192.0.2.20:8080"\nllm_model = "a b"\n')
    with pytest.raises(SetupError):
        steps_for_host(load_site(site_file), load_manifests(PATHS), "h", ["core"])


def _core_steps(tmp_path, **extra):
    from librarian_infra.setup import steps_for_host
    from librarian_infra.site import load_site
    site_file = tmp_path / "site.toml"
    body = "".join(f'{k} = "{v}"\n' for k, v in extra.items())
    site_file.write_text('schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n[components.core]\nhost = "h"\n'
                         f'[components.core.config]\ncommit = "{"a" * 40}"\nllm_url = "http://192.0.2.20:8080"\nllm_model = "m"\n{body}')
    return {s.id: s for s in steps_for_host(load_site(site_file), load_manifests(PATHS), "h", ["core"])}


def test_the_household_backup_command_copies_the_existing_file_aside_with_a_timestamp(tmp_path):
    import subprocess
    cfg = tmp_path / "household.json"
    steps = _core_steps(tmp_path, config_path=str(cfg))
    backup_cmd = steps["core/household"].params["argv"][0]
    assert subprocess.run(backup_cmd, capture_output=True).returncode == 0           # nothing to back up: fine
    cfg.write_text("hand-edited")
    assert subprocess.run(backup_cmd, capture_output=True).returncode == 0
    saved = [p for p in tmp_path.iterdir() if ".librarian-prev-" in p.name]
    assert len(saved) == 1 and saved[0].read_text() == "hand-edited"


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
    assert d["state_dir"] == "/var/lib/librarian" and d["turn_deadline_s"] == 20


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
    chk = [str(tmp_path / "household.inputs") if a == "/etc/librarian/household.inputs" else str(tmp_path / "household.applied") if a == "/etc/librarian/household.applied"
           else envf if a == "/etc/librarian/core.env" else a for a in step.params["check"]]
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
    from librarian_infra.setup import steps_for_host
    from librarian_infra.site import load_site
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


def test_the_wizard_uv_is_tied_to_the_gate_pin_by_an_explicit_exception():
    """scripts/uv-pin.env pins the uv that wrote uv.lock for the repository gate; the wizard installs a NEWER uv on target hosts (it runs
    `uv sync --frozen --no-default-groups`, which does not rewrite the lock and was exercised on a fresh host). If the two ever match or the
    gate pin changes, someone must look at this relationship, so it is stated and tested rather than left implicit."""
    import re
    gate = re.search(r"UV_PIN=(\S+)", (ROOT / "scripts" / "uv-pin.env").read_text()).group(1)
    wizard = load_manifests(PATHS)["core"].config
    default = next(k.default for k in wizard if k.key == "uv_version")
    assert (gate, default) == ("0.5.9", "0.13.8"), "uv pin relationship changed: re-check `uv sync --frozen` of the lock with the wizard's uv"


def test_livekit_needs_a_lan_address_and_refuses_loopback(tmp_path):
    import pytest
    from librarian_infra.setup import SetupError, steps_for_host
    from librarian_infra.site import load_site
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

    from librarian_infra.setup import steps_for_host
    from librarian_infra.site import load_site
    manifests = load_manifests(PATHS)
    given = {"core": 'commit = "' + "a" * 40 + '"\nllm_url = "http://192.0.2.20:8080"\nllm_model = "m"\n',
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

    from librarian_infra.setup import steps_for_host
    from librarian_infra.site import load_site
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

    from librarian_infra.setup import SetupError, steps_for_host
    from librarian_infra.site import load_site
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
        for module in re.findall(r"^\s*(?:from|import) (librarian_[a-z]+)", source.read_text(), re.M):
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
    """The wizard's uv installs what the gate's older uv wrote as plain requirements. Without them the lock is otherwise the same."""
    venv = next(s for s in load_manifests(PATHS)["core"].install if s.id == "venv")
    sed = next(c for c in venv.params["argv"] if c[0] == "sed")
    assert sed[1] == "-i" and sed[3] == "${app_dir}/uv.lock"
    assert not any("sync" in c for c in venv.params["argv"][:venv.params["argv"].index(sed)])  # it comes first
    lock = ROOT / "uv.lock"
    before, after = (tomllib.loads(t) for t in (lock.read_text(), subprocess.run(["sed", sed[2], lock], capture_output=True, text=True, check=True).stdout))
    assert before["manifest"].pop("requirements") and after == before


@pytest.mark.parametrize("bind, reach", [(None, "this machine only"), ("0.0.0.0", "every machine"), ("192.0.2.7", "every machine")])
def test_the_speech_servers_listen_on_this_machine_unless_told_otherwise_and_the_plan_says_so(tmp_path, bind, reach):
    from librarian_infra.setup import listens, steps_for_host
    from librarian_infra.site import load_site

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
    from librarian_infra.setup import SetupError, steps_for_host
    from librarian_infra.site import load_site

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
        from librarian_infra.engine import Journal
        from librarian_infra.targets import LocalTarget
        (tmp_path / "stage/etc/systemd/system").mkdir(parents=True)
        self.path, self.config, self.running = tmp_path, tmp_path / "stage/etc/tuwunel/tuwunel.toml", ""
        self.no_reload = False
        self.refused, self.cut = "", ""   # an address it does not start on; a systemctl verb during which the link drops
        self.target, self.journal = LocalTarget(tmp_path / "stage", self.run, allow_commands=True), Journal(tmp_path / "journal.jsonl")

    def run(self, argv, timeout):
        from librarian_infra.ssh_transport import RunResult, TransportError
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
        from librarian_infra.engine import apply, make_plan
        from librarian_infra.setup import steps_for_host
        from librarian_infra.site import load_site
        (self.path / "site.toml").write_text('schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n[components.matrix-homeserver]\nhost = "h"\n'
                                             f'[components.matrix-homeserver.config]\nserver_name = "example.org"\nbind = "{bind}"\n')
        self.plan = make_plan(steps_for_host(load_site(self.path / "site.toml"), load_manifests(PATHS), "h"), self.target)
        return apply(self.plan, self.plan.hash, self.target, self.journal, run)

    def undo(self, run):
        from librarian_infra.engine import rollback
        return rollback(self.plan, self.target, self.journal, run)


@pytest.mark.parametrize("refused", ["", "192.0.2.7"])
@pytest.mark.parametrize("ran", [True, False])
def test_undoing_a_new_address_leaves_the_homeserver_as_it_was(tmp_path, refused, ran):
    m = Homeserver(tmp_path)
    assert not m.change("127.0.0.1", "one").failed and m.running == "127.0.0.1"
    m.running, m.refused = m.running if ran else "", refused
    result = m.change("192.0.2.7", "two")
    assert bool(result.failed) == bool(refused) and ("Undo the whole run" in result.why) == bool(refused)
    attention = m.undo("two")[1]
    assert m.running == ("127.0.0.1" if ran else "") and '"127.0.0.1"' in m.config.read_text()
    assert attention == ([result.failed] if refused else []) and m.journal.to_restart("two") == []


@pytest.mark.parametrize("cut", ["file", "start"])
def test_an_undo_that_was_cut_off_is_finished_by_running_it_again(tmp_path, monkeypatch, cut):
    from librarian_infra.ssh_transport import TransportError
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
    from librarian_infra.ssh_transport import TransportError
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
    from librarian_infra import setup_cli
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
