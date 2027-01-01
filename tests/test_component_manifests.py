"""Every committed component manifest loads, and the example site fits them: no unresolved setting, no failing
config check. Nothing here touches a network or a host (a fake host answers every probe)."""

from pathlib import Path

import pytest

from onmysayso_infra.doctor import run_doctor
from onmysayso_infra.manifest import find_manifests, load_manifests
from onmysayso_infra.probes import FileStat, HttpOutcome, TcpOutcome
from onmysayso_infra.site import load_site

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "libs/onmysayso-infra/examples/onmysayso.site.example.toml"
IDS = {"ha-voice-shim", "livekit-voice", "wyoming-stt", "wyoming-tts"}   # what the example site places
ALL = IDS | {"core", "household-admin", "esphome-satellite", "voice-pe-firmware", "atom-echo-firmware", "lk-jwt", "llama-server", "livekit-sfu", "matrix-agent", "matrix-homeserver", "nightly-replay", "wyoming-faster-whisper",
             "wyoming-piper"}   # every committed manifest (the wizard installs the second group)


class Healthy:
    def tcp_connect(self, host, port, timeout):
        return TcpOutcome(True)

    def http_get(self, url, timeout):
        return HttpOutcome(200)

    def stat(self, path):
        return FileStat(0o600, 1, True)

    def process_names(self):
        return []


def test_committed_manifests_load_and_name_the_known_components():
    assert set(load_manifests(find_manifests(ROOT))) == ALL


def skips(site_path):
    report = run_doctor(load_site(site_path), load_manifests(find_manifests(ROOT)), Healthy(), clock=lambda: 0.0)
    bad = [(c.id, x.name, x.message) for c in report.components for x in c.checks if x.severity not in ("ok", "skip")]
    return report, bad, sorted((c.id, x.name) for c in report.components for x in c.checks if x.severity == "skip")


def test_example_site_satisfies_every_manifest_and_skips_only_what_it_must(tmp_path):
    report, bad, skipped = skips(EXAMPLE)
    assert bad == [] and {c.id for c in report.components} == IDS
    # The example puts LiveKit on an ssh host: its secret files and the log check are the only legitimate skips.
    assert skipped == sorted([("livekit-voice", "agent"), ("livekit-voice", "secrets:agent.env"),
                              ("livekit-voice", "secrets:server.env"), ("livekit-voice", "secrets:shim.env")])
    # With that host local the secrets path runs and only the log check (a later release) is skipped.
    local = tmp_path / "local.toml"
    local.write_text(EXAMPLE.read_text().replace('transport = "ssh"', 'transport = "local"'))
    report, bad, skipped = skips(local)
    assert bad == [] and skipped == [("livekit-voice", "agent")]
    assert sum(1 for c in report.components for x in c.checks if x.severity == "ok") >= 12


def test_a_skip_caused_by_a_typo_in_a_manifest_is_caught(tmp_path):
    # Copy the manifests with one reference misspelled: the skip it causes must change the result.
    import shutil
    root = tmp_path / "root"
    for src in find_manifests(ROOT):
        dst = root / src.parent.relative_to(ROOT)   # the whole directory: install steps read templates beside the manifest
        shutil.copytree(src.parent, dst, dirs_exist_ok=True)
    p = root / "deploy/livekit/component.toml"
    p.write_text(p.read_text().replace("${stt.host}", "${stt.hostx}"))
    report = run_doctor(load_site(EXAMPLE), load_manifests(find_manifests(root)), Healthy(), clock=lambda: 0.0)
    stt = next(x for c in report.components if c.id == "livekit-voice" for x in c.checks if x.name == "stt")
    assert stt.severity == "skip" and "hostx" in stt.message
    assert ("livekit-voice", "stt") not in skips(EXAMPLE)[2]


def test_committed_manifests_and_the_example_hold_no_installation_values():
    from checks.infra_literals import scan_text
    for p in [*find_manifests(ROOT), EXAMPLE]:
        assert scan_text(str(p.relative_to(ROOT)), p.read_text()) == [], p


def test_the_manifest_value_scan_can_fail():
    from checks.infra_literals import scan_text
    assert scan_text("m.toml", 'url = "http://192.168.7.99:80/"\nhost = "box.local"\n')


def test_compose_env_files_are_required_files_in_the_livekit_manifest():
    # Optional-ness of a secret file is derived from the template, not assumed: every env_file the compose
    # template loads without `required: false` must be a file the manifest says must exist.
    import re
    import tomllib
    tmpl = (ROOT / "deploy/livekit/docker-compose.yaml.tmpl").read_text()
    loaded = set(re.findall(r"^\s*env_file:\s*(\S+)", tmpl, re.M))
    assert loaded == {"server.env", "agent.env", "shim.env"}
    manifest = tomllib.loads((ROOT / "deploy/livekit/component.toml").read_text())
    for f in loaded:
        decls = [s for s in manifest["secrets"] if s["file"] == f]
        assert decls and all(s.get("file_required", True) for s in decls), f


def test_every_required_livekit_setting_is_checked(tmp_path):
    # A site that drops one required key must fail the config check: the manifest is what makes it required.
    text = EXAMPLE.read_text().replace('"llm.model" = "librarian"\n', "")
    site = tmp_path / "s.toml"
    site.write_text(text)
    report = run_doctor(load_site(site), load_manifests(find_manifests(ROOT)), Healthy(), clock=lambda: 0.0)
    live = next(c for c in report.components if c.id == "livekit-voice")
    cfg = next(x for x in live.checks if x.name == "config")
    assert cfg.severity == "fail" and "llm.model" in cfg.message


def test_a_placeholder_image_digest_is_a_failure(tmp_path):
    import re
    text = re.sub(r"sha256:[0-9a-f]{64}", "sha256:" + "a" * 64, EXAMPLE.read_text())
    site = tmp_path / "s.toml"
    site.write_text(text)
    report = run_doctor(load_site(site), load_manifests(find_manifests(ROOT)), Healthy(), clock=lambda: 0.0)
    cfg = next(x for c in report.components if c.id == "livekit-voice" for x in c.checks if x.name == "config")
    assert cfg.severity == "fail" and "deploy.livekit_image" in cfg.message


def test_a_firmware_flash_is_shown_as_to_do_when_the_wanted_firmware_changes(tmp_path):
    """The check of the flash step looks at what is wanted, not at what was last built: a plan never says ok and then flashes."""
    import subprocess
    import tomllib

    for component in ("voice-pe-firmware", "atom-echo-firmware"):
        _flash_check(tmp_path, component, subprocess, tomllib)


def _flash_check(tmp_path, component, subprocess, tomllib):
    step = next(s for s in tomllib.loads((ROOT / "deploy" / component / "component.toml").read_text())["install"] if s["id"] == "flash")
    (tmp_path / "built").write_text("oldcommit v1\n")
    (tmp_path / "flashed-192.0.2.30").write_text("oldcommit v1\n")

    def satisfied(commit: str, tag: str) -> bool:
        values = {"${app_dir}": str(tmp_path), "${device_address}": "192.0.2.30", "${commit}": commit, "${upstream_tag}": tag}
        return subprocess.run([values.get(a, a) for a in step["check"]], check=False).returncode == 0

    assert satisfied("oldcommit", "v1")
    assert not satisfied("newcommit", "v1") and not satisfied("oldcommit", "v2")


def test_voice_pe_dark_wake_overlay_replaces_only_the_three_pre_reply_scripts():
    """The Wake light switch defaults ON (restored) and replaces only waiting/listening/thinking via !remove + re-add."""
    import yaml

    class Tagged:
        def __init__(self, tag, value):
            self.tag = tag
            self.value = value

    class EsphomeLoader(yaml.SafeLoader):
        pass

    for tag in ("!include", "!lambda", "!extend", "!remove"):
        EsphomeLoader.add_constructor(tag, lambda loader, node, t=tag: Tagged(t, loader.construct_scalar(node)))

    loader = EsphomeLoader((ROOT / "deploy/voice-pe-firmware/firmware.yaml").read_text())
    try:
        overlay = loader.get_single_data()
    finally:
        loader.dispose()
    # The repository ships no wake word model: the overlay keeps the stock ones, and a model it names must be there to build.
    for model in overlay.get("micro_wake_word", {}).get("models", []):
        assert (ROOT / "deploy/voice-pe-firmware" / model["model"]).is_file(), f"{model['model']} is not in the repository"
    assert "micro_wake_word" not in overlay

    switches = [s for s in overlay.get("switch", []) if s.get("name") == "Wake light"]
    assert len(switches) == 1
    assert switches[0] == {
        "platform": "template",
        "id": "wake_light",
        "name": "Wake light",
        "icon": "mdi:led-on",
        "entity_category": "config",
        "optimistic": True,
        "restore_mode": "RESTORE_DEFAULT_ON",
    }

    expected = {
        "control_leds_voice_assistant_waiting_for_command_phase": "Waiting for Command",
        "control_leds_voice_assistant_listening_for_command_phase": "Listening For Command",
        "control_leds_voice_assistant_thinking_phase": "Thinking",
    }
    untouched_ids = (
        "control_leds_voice_assistant_replying_phase",
        "control_leds_muted_or_silent",
        "control_leds_timer_ringing",
        "control_leds_voice_assistant_error_phase",
        "control_leds_init_state",
    )
    stock = [
        {"id": sid, "then": [{"light.turn_on": {"id": "voice_assistant_leds", "effect": eff}}]}
        for sid, eff in expected.items()
    ] + [{"id": sid, "then": [{"light.turn_on": {"id": "voice_assistant_leds", "effect": sid}}]} for sid in untouched_ids]

    # Simulate ESPHome package list merge: !remove drops matching id from stock, other items append.
    merged = list(stock)
    for item in overlay.get("script", []):
        item_id = item.get("id")
        if isinstance(item_id, Tagged) and item_id.tag == "!remove":
            before = len(merged)
            merged = [s for s in merged if s.get("id") != item_id.value]
            assert len(merged) == before - 1, f"!remove did not match {item_id.value}"
        elif isinstance(item_id, Tagged) and item_id.tag == "!extend":
            raise AssertionError(f"unexpected !extend on {item_id.value}: would append to stock then: list")
        else:
            merged.append(item)

    ids = [s["id"] for s in merged]
    assert len(ids) == len(set(ids)), f"duplicate script ids: {ids}"
    by_id = {s["id"]: s for s in merged}

    for sid, effect in expected.items():
        steps = by_id[sid]["then"]
        assert len(steps) == 1 and "if" in steps[0], f"{sid} must gate stock action inside a single if"
        branch = steps[0]["if"]
        assert branch["condition"] == {"or": [{"switch.is_on": "wake_light"}, {"switch.is_on": "room_recording"}]}, "a recording must show"
        turn_on = branch["then"][0]["light.turn_on"]
        assert len(branch["then"]) == 1
        assert turn_on["id"] == "voice_assistant_leds" and turn_on["effect"] == effect
        assert isinstance(turn_on["brightness"], Tagged) and turn_on["brightness"].tag == "!lambda"
        assert "get_brightness()" in turn_on["brightness"].value and "0.2f" in turn_on["brightness"].value
        assert branch["else"] == [{"light.turn_off": "voice_assistant_leds"}]

    stock_by_id = {s["id"]: s for s in stock}
    for sid in untouched_ids:
        assert by_id[sid] == stock_by_id[sid]

    readme = (ROOT / "deploy/voice-pe-firmware/README.md").read_text()
    assert "Wake light" in readme and "USB backup" in readme and "does not work" in readme


def test_voice_pe_firmware_takes_voice_kit_from_the_pinned_release_not_a_moving_branch():
    text = (ROOT / "deploy/voice-pe-firmware/firmware.yaml").read_text()
    block = text[text.index("\nexternal_components:"):]
    assert "type: local" in block and "path: upstream/esphome/components" in block and "- voice_kit" in block
    assert "ref: dev" not in block


def test_voice_pe_room_recording_switch_defaults_and_safety():
    """Room recording is ALWAYS_OFF, stops wake word / starts VA with no sound, auto-stops at 10min, and stops on mute/disconnect."""
    import yaml

    class Tagged:
        def __init__(self, tag, value):
            self.tag = tag
            self.value = value

    class EsphomeLoader(yaml.SafeLoader):
        pass

    for tag in ("!include", "!lambda", "!extend", "!remove"):
        EsphomeLoader.add_constructor(tag, lambda loader, node, t=tag: Tagged(t, loader.construct_scalar(node)))

    loader = EsphomeLoader((ROOT / "deploy/voice-pe-firmware/firmware.yaml").read_text())
    try:
        overlay = loader.get_single_data()
    finally:
        loader.dispose()

    switches = [s for s in overlay.get("switch", []) if s.get("id") == "room_recording"]
    assert len(switches) == 1
    sw = switches[0]
    assert sw["platform"] == "template"
    assert sw["name"] == "Room recording"
    assert sw["entity_category"] == "config"
    assert sw["optimistic"] is False  # an optimistic switch reads ON for a moment even when the turn-on is refused
    assert sw["restore_mode"] == "ALWAYS_OFF"

    raw_sw = yaml.dump(sw)
    assert "play_sound" not in raw_sw
    assert "light.turn_on" not in raw_sw

    assert "on_turn_on" not in sw and "on_turn_off" not in sw  # those fire on published state, not on the command
    turn_on = sw["turn_on_action"]
    again = turn_on[0]["if"]  # asked while already recording: nothing happens
    assert len(turn_on) == 1 and again["condition"] == {"switch.is_off": "room_recording"} and "else" not in again
    branch = again["then"][0]["if"]
    mute_conds = branch["condition"]["or"]
    assert {"switch.is_on": "master_mute_switch"} in mute_conds
    assert {"binary_sensor.is_on": "hardware_mute_switch"} in mute_conds
    assert {"voice_assistant.is_running": None} in mute_conds
    # A refusal only says OFF: turning the switch off would stop the request that is in progress.
    off = {"switch.template.publish": {"id": "room_recording", "state": False}}
    on = {"switch.template.publish": {"id": "room_recording", "state": True}}
    assert branch["then"] == [off]
    assert branch["else"] == [on, {"script.execute": "room_recording_start"}]

    assert len(sw["turn_off_action"]) == 1
    guard = sw["turn_off_action"][0]["if"]  # turning off what never started touches nothing
    assert guard["condition"] == {"switch.is_on": "room_recording"}
    assert guard["then"] == [off, {"script.stop": "room_recording_start"}, {"script.stop": "room_recording_timeout"},
                             {"script.execute": "room_recording_stop"}]

    scripts = {s["id"]: s["then"] for s in overlay.get("script", []) if str(s.get("id", "")).startswith("room_recording_")}
    start = scripts["room_recording_start"]
    # The state is sent in batches: without the pause the voice run asks for audio before the client knows.
    assert start.index({"delay": "500ms"}) < start.index({"voice_assistant.start": None})
    assert {"script.stop": "room_recording_stop"} in start and {"micro_wake_word.stop": None} in start
    assert {"script.execute": "room_recording_timeout"} in start  # the ten-minute limit is started with the recording
    stop = scripts["room_recording_stop"]
    assert stop.index({"voice_assistant.stop": None}) < stop.index({"micro_wake_word.start": None})

    timeout_scripts = [s for s in overlay.get("script", []) if s.get("id") == "room_recording_timeout"]
    assert len(timeout_scripts) == 1
    ts = timeout_scripts[0]
    assert ts["mode"] == "restart"
    assert ts["then"] == [{"delay": "10min"}, {"switch.turn_off": "room_recording"}]

    mute_ext = [s for s in overlay.get("switch", []) if isinstance(s.get("id"), Tagged) and s["id"].tag == "!extend" and s["id"].value == "master_mute_switch"]
    assert len(mute_ext) == 1
    assert {"switch.turn_off": "room_recording"} in mute_ext[0]["on_turn_on"][0]["if"]["then"]

    hw_mute_ext = [b for b in overlay.get("binary_sensor", []) if isinstance(b.get("id"), Tagged) and b["id"].tag == "!extend" and b["id"].value == "hardware_mute_switch"]
    assert len(hw_mute_ext) == 1
    assert {"switch.turn_off": "room_recording"} in hw_mute_ext[0]["on_press"][0]["if"]["then"]

    va_disc = overlay["voice_assistant"]["on_client_disconnected"]
    assert {"switch.turn_off": "room_recording"} in va_disc[0]["if"]["then"]
    va_end = overlay["voice_assistant"]["on_end"]
    assert {"switch.turn_off": "room_recording"} in va_end[0]["if"]["then"]
    va_err = overlay["voice_assistant"]["on_error"]
    assert {"switch.turn_off": "room_recording"} in va_err[0]["if"]["then"]


def _stub_bin(directory: Path, name: str, body: str) -> None:
    p = directory / name
    p.write_text("#!/bin/sh\n" + body + "\n")
    p.chmod(0o755)


def test_llama_server_binary_step_verifies_arch_specific_checksum_and_version(tmp_path):
    """Run the actual shell scripts from deploy/llama-server/component.toml with stub programs on PATH."""
    import hashlib
    import os
    import subprocess
    import tomllib

    manifest = tomllib.loads((ROOT / "deploy/llama-server/component.toml").read_text())
    cfg = {c["key"]: c["default"] for c in manifest["config"] if "default" in c}
    step = next(s for s in manifest["install"] if s["id"] == "binary")
    dl_argv, _tar_argv, ver_argv, _stamp_argv = step["argv"]

    def run_dl(arch: str, payload: bytes, x64_sum: str, arm_sum: str) -> subprocess.CompletedProcess[str]:
        bindir = tmp_path / f"bin-{arch}-{len(payload)}-{x64_sum[:4]}-{arm_sum[:4]}"
        outdir = tmp_path / f"out-{arch}-{len(payload)}-{x64_sum[:4]}-{arm_sum[:4]}"
        bindir.mkdir()
        outdir.mkdir()
        (tmp_path / "payload").write_bytes(payload)
        _stub_bin(bindir, "uname", f'echo "{arch}"')
        _stub_bin(bindir, "curl", f'while [ $# -gt 0 ]; do [ "$1" = "-o" ] && out="$2" && shift; shift; done; cp "{tmp_path / "payload"}" "$out"')
        # Real SHA-256 verification using Python hashlib (works on macOS and Linux)
        import sys
        _stub_bin(
            bindir,
            "sha256sum",
            f'exec "{sys.executable}" -c \'import hashlib,sys\n'
            'want, path = sys.stdin.read().split(None, 1)\n'
            'got = hashlib.sha256(open(path.strip(), "rb").read()).hexdigest()\n'
            'sys.exit(0 if got == want else 1)\'',
        )
        env = {"PATH": f"{bindir}:{os.environ.get('PATH', '/usr/bin:/bin')}"}
        values = {
            "${bin_dir}": str(outdir),
            "${build}": cfg["build"],
            "${build_sha256}": x64_sum,
            "${build_sha256_arm64}": arm_sum,
        }
        return subprocess.run([values.get(a, a) for a in dl_argv], env=env, capture_output=True, text=True, check=False)

    arm_data = b"arm64-archive"
    x64_data = b"x64-archive"
    arm_sha = hashlib.sha256(arm_data).hexdigest()
    x64_sha = hashlib.sha256(x64_data).hexdigest()
    assert arm_sha != x64_sha

    # Correct arch-specific checksums pass
    assert run_dl("aarch64", arm_data, x64_sha, arm_sha).returncode == 0
    assert run_dl("x86_64", x64_data, x64_sha, arm_sha).returncode == 0
    # Swapped / wrong checksums fail (catches removed checksum check AND ARM given x64 checksum)
    bad_arm = run_dl("aarch64", arm_data, arm_sha, x64_sha)
    assert bad_arm.returncode != 0 and "checksum" in bad_arm.stderr
    bad_x64 = run_dl("x86_64", x64_data, arm_sha, x64_sha)
    assert bad_x64.returncode != 0 and "checksum" in bad_x64.stderr
    bad_tampered = run_dl("x86_64", b"tampered", x64_sha, arm_sha)
    assert bad_tampered.returncode != 0 and "checksum" in bad_tampered.stderr

    # Old glibc on 64-bit ARM fails BEFORE downloading (curl is never called); 2.38+ downloads
    model_step = next(s for s in manifest["install"] if s["id"] == "model")
    assert "binary" in model_step.get("after", [])

    def run_dl_glibc(arch: str, glibc: str) -> tuple[subprocess.CompletedProcess[str], bool]:
        tag = f"g-{arch}-{glibc}".replace(" ", "-")
        bindir = tmp_path / f"bin-{tag}"
        outdir = tmp_path / f"out-{tag}"
        marker = outdir / "curl-called"
        bindir.mkdir()
        outdir.mkdir()
        (tmp_path / "payload").write_bytes(arm_data)
        _stub_bin(bindir, "uname", f'echo "{arch}"')
        _stub_bin(bindir, "getconf", f'echo "{glibc}"')
        _stub_bin(bindir, "curl", f'touch "{marker}"; while [ $# -gt 0 ]; do [ "$1" = "-o" ] && out="$2" && shift; shift; done; cp "{tmp_path / "payload"}" "$out"')
        import sys
        _stub_bin(
            bindir,
            "sha256sum",
            f'exec "{sys.executable}" -c \'import hashlib,sys\n'
            'want, path = sys.stdin.read().split(None, 1)\n'
            'got = hashlib.sha256(open(path.strip(), "rb").read()).hexdigest()\n'
            'sys.exit(0 if got == want else 1)\'',
        )
        env = {"PATH": f"{bindir}:{os.environ.get('PATH', '/usr/bin:/bin')}"}
        values = {"${bin_dir}": str(outdir), "${build}": cfg["build"], "${build_sha256}": x64_sha, "${build_sha256_arm64}": arm_sha}
        res = subprocess.run([values.get(a, a) for a in dl_argv], env=env, capture_output=True, text=True, check=False)
        return res, marker.exists()

    for old in ("glibc 2.36", "glibc 2.37"):
        res, called = run_dl_glibc("aarch64", old)
        assert res.returncode != 0 and "Debian 13" in res.stderr and not called
    res_ok, called_ok = run_dl_glibc("aarch64", "glibc 2.38")
    assert res_ok.returncode == 0 and called_ok
    res_arm64, called_arm64 = run_dl_glibc("arm64", "glibc 2.36")
    assert res_arm64.returncode != 0 and "Debian 13" in res_arm64.stderr and not called_arm64

    # Now test the --version "does it run here" script
    def run_ver(arch: str, exit_code: int, err_text: str) -> subprocess.CompletedProcess[str]:
        bindir = tmp_path / f"vbin-{arch}-{exit_code}"
        outdir = tmp_path / f"vout-{arch}-{exit_code}"
        bindir.mkdir(exist_ok=True)
        outdir.mkdir(exist_ok=True)
        _stub_bin(bindir, "uname", f'echo "{arch}"')
        _stub_bin(outdir, "llama-server", f'echo "{err_text}" >&2; exit {exit_code}')
        env = {"PATH": f"{bindir}:{os.environ.get('PATH', '/usr/bin:/bin')}"}
        return subprocess.run([str(outdir) if a == "${bin_dir}" else a for a in ver_argv], env=env, capture_output=True, text=True, check=False)

    assert run_ver("aarch64", 0, "").returncode == 0
    arm_fail = run_ver("aarch64", 1, "libggml.so: GLIBC_2.38 not found")
    assert arm_fail.returncode != 0
    assert "GLIBC_2.38 not found" in arm_fail.stderr
    assert "Debian 13" in arm_fail.stderr
    x64_fail = run_ver("x86_64", 1, "missing libgomp.so.1")
    assert x64_fail.returncode != 0
    assert "missing libgomp.so.1" in x64_fail.stderr
    assert "Debian 13" not in x64_fail.stderr


def test_core_household_step_redacts_credentials_in_disagrees_error(tmp_path):
    """A hand-written credentialed decisions.local.url must never print its password in the disagrees error."""
    import json
    import subprocess
    import sys
    import tomllib

    manifest = tomllib.loads((ROOT / "deploy/core/component.toml").read_text())
    step = next(s for s in manifest["install"] if s["id"] == "household")
    py_argv = step["argv"][1]
    assert py_argv[:2] == ["python3", "-c"]
    script = py_argv[2]

    env_file = tmp_path / "core.env"
    env_file.write_text("CORE_DEVICE_TOKEN=tok-123\n")
    out_file = tmp_path / "household.json"
    applied_file = tmp_path / "household.applied"
    applied_file.write_text("decisions_local_url=http://127.0.0.1:8080/v1\ndecisions_local_model=m1\n")

    for bad_url in ("https://user:secretpass@host/v1", "https://user:p@ss@host/v1"):
        out_file.write_text(json.dumps({"decisions": {"local": {"url": bad_url, "model": "m1"}}}))
        args = [
            str(env_file), str(out_file), "/var/lib/onmysayso", "dev", "owner",
            "http://127.0.0.1:18090/v1", "m", "http://127.0.0.1:8123", "20",
            "none", "none", str(applied_file), "auto",
            "http://127.0.0.1:9090/v1", "m1", "none", "none",
        ]
        res = subprocess.run([sys.executable, "-c", script, *args], capture_output=True, text=True, check=False)
        assert res.returncode != 0
        assert "disagrees with" in res.stderr
        assert "secretpass" not in res.stderr and "p@ss" not in res.stderr
        assert "https://***@host/v1" in res.stderr

    # A URL with @ only in the query string is not mangled
    out_file.write_text(json.dumps({"decisions": {"local": {"url": "https://host/v1?x=a@b", "model": "m1"}}}))
    res_q = subprocess.run([sys.executable, "-c", script, *args], capture_output=True, text=True, check=False)
    assert res_q.returncode != 0 and "https://host/v1?x=a@b" in res_q.stderr


def test_core_state_dir_outside_systemd_folder_is_refused_at_plan_time(tmp_path):
    from onmysayso_infra.manifest import load_manifest
    from onmysayso_infra.setup import SetupError, steps_for_host

    repo_root = Path(__file__).resolve().parents[1]
    core_manifest = load_manifest(repo_root / "deploy" / "core" / "component.toml")
    sha = "a" * 40
    for bad in ("/var/lib/custom-core", "/var/lib/onmysayso/"):
        s = tmp_path / "site.toml"
        s.write_text(
            f'schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n'
            f'[components.core]\nhost = "h"\n[components.core.config]\n'
            f'commit = "{sha}"\nllm_url = "http://127.0.0.1:8080"\nllm_model = "m"\nstate_dir = "{bad}"\n'
        )
        with pytest.raises(SetupError, match="/var/lib/onmysayso"):
            steps_for_host(load_site(s), {"core": core_manifest}, "h")
    s_ok = tmp_path / "site_ok.toml"
    s_ok.write_text(
        f'schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n'
        f'[components.core]\nhost = "h"\n[components.core.config]\n'
        f'commit = "{sha}"\nllm_url = "http://127.0.0.1:8080"\nllm_model = "m"\nstate_dir = "/var/lib/onmysayso"\n'
    )
    assert steps_for_host(load_site(s_ok), {"core": core_manifest}, "h")
