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
    secrets = {v["name"]: v for v in manifest["secrets"]}
    assert {v["file"] for v in secrets.values()} <= {"server.env", "agent.env", "shim.env"}
    assert secrets["LIVEKIT_E2EE_KEY"]["file"] == "agent.env"
    assert secrets["LIVEKIT_KEYS"]["file"] == "server.env"
    compose = yaml.safe_load(render_mod.render(SITE)["docker-compose.yaml"])["services"]
    for name, spec in secrets.items():  # a secret's file is one some service actually loads
        assert any(spec["file"] in _env_files(s) for s in compose.values()), name


def test_manifest_lists_config_keys_the_example_provides():
    manifest = tomllib.loads((ROOT / "deploy" / "livekit" / "component.toml").read_text())
    for entry in manifest["config"]:
        section, _, name = entry["key"].partition(".")
        assert name in SITE[section], entry["key"]
    assert manifest["rollback"]["steps"] and manifest["health"]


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


def test_given_the_manifest_when_the_templates_are_read_then_every_placeholder_is_a_manifest_key():
    import string
    names = set()
    for tmpl in ("docker-compose.yaml.tmpl", "livekit.yaml.tmpl"):
        text = (ROOT / "deploy" / "livekit" / tmpl).read_text()
        names |= {m.group("braced") or m.group("named") for m in string.Template.pattern.finditer(text)
                  if m.group("braced") or m.group("named")}
    assert names <= set(render_mod.KEYS)


def test_given_a_site_without_the_router_mode_when_rendered_then_it_is_refused_not_defaulted():
    # hedged can send utterance text to a hosted router: the operator must choose it, never inherit it
    deploy = {k: v for k, v in SITE["deploy"].items() if k != "shim_router_mode"}
    with pytest.raises(SystemExit) as e:
        render_mod.render({"deploy": deploy})
    msg = str(e.value)
    assert "shim_router_mode" in msg and all(v in msg for v in ("hedged", "hosted", "local", "off"))
    manifest = tomllib.loads((ROOT / "deploy" / "livekit" / "component.toml").read_text())
    entry = next(e for e in manifest["config"] if e["key"] == "deploy.shim_router_mode")
    assert entry["required"] is True and "default" not in entry


def test_given_a_manifest_default_when_rendered_then_a_site_may_leave_the_key_out():
    # defaults are still read from the manifest for keys that have one
    manifest = tomllib.loads((ROOT / "deploy" / "livekit" / "component.toml").read_text())
    next(e for e in manifest["config"] if e["key"] == "deploy.client_port")["default"] = 8088
    deploy = {k: v for k, v in SITE["deploy"].items() if k != "client_port"}
    assert "8088" in render_mod.render({"deploy": deploy}, manifest)["docker-compose.yaml"]


def test_given_a_manifest_with_another_required_key_when_rendered_then_the_key_is_required_and_typed():
    # The manifest is the one source of the required keys: change it and render follows.
    manifest = tomllib.loads((ROOT / "deploy" / "livekit" / "component.toml").read_text())
    manifest["config"].append({"key": "deploy.extra_port", "type": "port", "required": True})
    with pytest.raises(SystemExit, match="extra_port"):
        render_mod.render(SITE, manifest)
    ok = {"deploy": {**SITE["deploy"], "extra_port": 80}}
    assert render_mod.render(ok, manifest)
    bad = {"deploy": {**SITE["deploy"], "extra_port": 70000}}
    with pytest.raises(SystemExit, match="extra_port"):
        render_mod.render(bad, manifest)


def test_given_an_unknown_deploy_key_when_rendered_then_it_is_refused_by_name():
    with pytest.raises(SystemExit, match="surprise"):
        render_mod.render({"deploy": {**SITE["deploy"], "surprise": "x"}})


def test_given_a_wrongly_typed_deploy_value_when_rendered_then_it_is_refused():
    with pytest.raises(SystemExit, match="udp_start"):
        render_mod.render({"deploy": {**SITE["deploy"], "udp_start": 70000}})
    with pytest.raises(SystemExit, match="shim_router_mode"):
        render_mod.render({"deploy": {**SITE["deploy"], "shim_router_mode": "sometimes"}})


@pytest.mark.parametrize("digest", ["a" * 64, "f" * 64, "1" * 64, "0" * 64, "ab" * 31 + "a", "ab" * 32 + "a", "AB" * 32,
                                    "0123456789abcdef" * 4, "ab12" * 16])
@pytest.mark.parametrize("repo", ["livekit/x", "", "livekit/x:tag"])
def test_given_any_image_when_rendered_then_render_refuses_exactly_what_the_doctor_refuses(repo, digest):
    image = f"{repo}@sha256:{digest}"
    doctor_refuses = render_mod.config_types.type_problem("image-digest", (), image) is not None
    try:
        render_mod.render({"deploy": {**SITE["deploy"], "livekit_image": image}})
        render_refuses = False
    except SystemExit:
        render_refuses = True
    assert render_refuses == doctor_refuses
