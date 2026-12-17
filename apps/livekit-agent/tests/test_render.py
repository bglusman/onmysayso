import importlib.util
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("render", ROOT / "deploy" / "livekit" / "render.py")
render_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(render_mod)
SITE = tomllib.loads((ROOT / "apps" / "livekit-agent" / "config.example.toml").read_text())
DIGEST = "sha256:" + "ab12" * 16
GOOD_IMAGE = f"docker.io/livekit/livekit-server@{DIGEST}"
SITE["deploy"] = {**SITE["deploy"], "livekit_image": GOOD_IMAGE}  # the example ships a placeholder digest on purpose


def test_example_site_renders_valid_yaml_with_host_networking():
    out = render_mod.render(SITE)
    compose, lk = yaml.safe_load(out["docker-compose.yaml"]), yaml.safe_load(out["livekit.yaml"])
    assert compose["services"]["livekit"]["network_mode"] == "host"
    assert lk["rtc"]["node_ip"] == "192.0.2.10" and (lk["rtc"]["port_range_start"], lk["rtc"]["port_range_end"]) == (50000, 50200)
    assert lk["turn"]["enabled"] is False


def test_a_missing_deploy_key_is_named():
    site = {"deploy": {k: v for k, v in SITE["deploy"].items() if k != "node_ip"}}
    with pytest.raises(SystemExit, match="node_ip"):
        render_mod.render(site)


@pytest.mark.parametrize("image", ["livekit/livekit-server:latest", "", "x@sha256:", "livekit/x:latest@sha256:zz",
                                   "livekit/x@sha256:" + "ab12" * 15, "livekit/x@sha256:" + "AB12" * 16,
                                   "livekit/x@sha256:" + "0" * 64, "@sha256:" + "ab12" * 16, "livekit/x@sha256:" + "ab12" * 17])
def test_given_an_unpinned_or_malformed_server_image_when_rendered_then_it_is_refused(image):
    site = {"deploy": {**SITE["deploy"], "livekit_image": image}}
    with pytest.raises(SystemExit, match="digest"):
        render_mod.render(site)


def test_given_a_full_digest_when_rendered_then_the_server_image_is_accepted():
    assert GOOD_IMAGE in render_mod.render(SITE)["docker-compose.yaml"]


def test_the_example_ships_a_placeholder_digest_that_render_refuses():
    raw = tomllib.loads((ROOT / "apps" / "livekit-agent" / "config.example.toml").read_text())
    with pytest.raises(SystemExit, match="digest"):
        render_mod.render(raw)


def _env_files(service):
    ef = service.get("env_file") or []
    return [ef] if isinstance(ef, str) else list(ef)


def test_given_the_rendered_compose_when_env_files_are_read_then_each_service_gets_only_its_own_file():
    compose = yaml.safe_load(render_mod.render(SITE)["docker-compose.yaml"])
    svc = compose["services"]
    assert _env_files(svc["livekit"]) == ["server.env"]
    assert _env_files(svc["agent"]) == ["agent.env"]
    assert _env_files(svc["shim"]) == ["shim.env"]
    assert _env_files(svc["client"]) == []
    assert not any(".env" == f for s in svc.values() for f in _env_files(s))  # no shared catch-all file


def test_given_the_rendered_compose_when_the_sfu_service_is_read_then_it_never_names_the_e2ee_key_or_agent_secrets():
    svc = yaml.safe_load(render_mod.render(SITE)["docker-compose.yaml"])["services"]["livekit"]
    env = svc.get("environment") or {}
    assert not {"LIVEKIT_E2EE_KEY", "LIVEKIT_API_SECRET", "LIVEKIT_API_KEY"} & set(env)
    assert "agent.env" not in _env_files(svc)


def test_given_the_manifest_when_secrets_are_read_then_each_names_its_file_and_the_e2ee_key_is_agent_only():
    manifest = tomllib.loads((ROOT / "deploy" / "livekit" / "component.toml").read_text())
    secrets = manifest["secrets"]
    assert {v["file"] for v in secrets.values()} <= {"server.env", "agent.env", "shim.env"}
    assert secrets["LIVEKIT_E2EE_KEY"]["file"] == "agent.env"
    assert secrets["LIVEKIT_KEYS"]["file"] == "server.env"
    compose = yaml.safe_load(render_mod.render(SITE)["docker-compose.yaml"])["services"]
    for name, spec in secrets.items():  # a secret's file is one some service actually loads
        assert any(spec["file"] in _env_files(s) for s in compose.values()), name


def test_manifest_lists_config_keys_the_example_provides():
    manifest = tomllib.loads((ROOT / "deploy" / "livekit" / "component.toml").read_text())
    for key in manifest["config"]["required"]:
        section, _, name = key.partition(".")
        assert name in SITE[section], key
    assert manifest["rollback"]["steps"] and manifest["health"]["checks"]


@pytest.mark.parametrize("value", ["x\nevil: 1", "a: b", "a #c", "'q'", '"q"', "{a}", "[a]", "a, b", "&anchor", "*alias",
                                   "!tag", "a|b", "-x", "a\\b", "%x", "x y", "", " lead"])
@pytest.mark.parametrize("key", ["node_ip", "agent_image", "model_server_url", "model_name"])
def test_given_a_yaml_special_value_when_rendered_then_it_is_refused(key, value):
    site = {"deploy": {**SITE["deploy"], key: value}}
    with pytest.raises(SystemExit, match="plain"):
        render_mod.render(site)


# ------------------------------------------------------------------ the browser page fails closed

CLIENT = (ROOT / "apps" / "livekit-agent" / "client" / "index.html").read_text()


def test_given_the_page_when_loaded_then_plaintext_is_an_unticked_visible_opt_in():
    import re
    box = re.search(r'<input[^>]*id="plaintext"[^>]*>', CLIENT)
    assert box and 'type="checkbox"' in box.group(0) and "checked" not in box.group(0) and "hidden" not in box.group(0)
    assert "leave empty" not in CLIENT.lower()


def test_given_the_page_when_joining_then_an_empty_key_without_the_opt_in_refuses_before_connect_or_mic():
    guard = CLIENT.index('!key && !$("plaintext").checked')
    assert guard < CLIENT.index("room.connect(") and guard < CLIENT.index("setMicrophoneEnabled(true)")
    assert "return" in CLIENT[guard:guard + 300]
    assert "key = $(\"key\").value.trim()" in CLIENT  # a padded key is a different key


def test_given_a_key_when_joining_then_e2ee_is_enabled_before_the_mic():
    assert CLIENT.index("setE2EEEnabled(true)") < CLIENT.index("room.connect(") < CLIENT.index("setMicrophoneEnabled(true)")


def test_given_the_example_values_when_rendered_then_every_value_is_plain_and_the_yaml_round_trips():
    out = render_mod.render(SITE)
    compose = yaml.safe_load(out["docker-compose.yaml"])
    assert compose["services"]["agent"]["image"] == SITE["deploy"]["agent_image"]
    assert yaml.safe_load(out["livekit.yaml"])["rtc"]["node_ip"] == SITE["deploy"]["node_ip"]


def test_given_the_manifest_when_required_deploy_keys_are_read_then_they_are_exactly_the_keys_render_requires():
    manifest = tomllib.loads((ROOT / "deploy" / "livekit" / "component.toml").read_text())
    deploy = {k.partition(".")[2] for k in manifest["config"]["required"] if k.startswith("deploy.")}
    assert deploy == set(render_mod.KEYS)
