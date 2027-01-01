import pytest
from lkhelpers import ENV

from livekit_agent.config import ConfigError, load_config, parse_config
from livekit_agent.room_agent import build_core  # loaded with the file: the libraries behind it set loggers and warning filters


def test_valid_config_parses(cfg):
    assert cfg.rooms == ("house", "house-plain") and cfg.stt.port == 10300 and cfg.tts_voice == "librarian"
    assert cfg.e2ee_for("house") and not cfg.e2ee_for("house-plain")
    assert cfg.client_url() == cfg.livekit_url


def test_every_problem_is_reported_at_once(raw):
    raw["livekit"]["url"] = "http://nope"
    raw["stt"]["port"] = 99999
    raw["llm"]["model"] = ""
    with pytest.raises(ConfigError) as e:
        parse_config(raw, ENV)
    msg = str(e.value)
    assert "[livekit] url" in msg and "[stt] port" in msg and "[llm] model" in msg


def test_encrypted_rooms_need_the_shared_key(raw):
    with pytest.raises(ConfigError, match="LIVEKIT_E2EE_KEY"):
        parse_config(raw, {})


def test_all_plaintext_needs_no_key(raw):
    raw["e2ee"]["default"] = False
    assert not parse_config(raw, {}).e2ee_for("house")


def test_plaintext_room_must_be_a_served_room(raw):
    raw["e2ee"]["plaintext_rooms"] = ["ghost"]
    with pytest.raises(ConfigError, match="ghost"):
        parse_config(raw, ENV)


def test_remote_mode_requires_a_wss_public_url(raw):
    raw["remote"] = {"enabled": True, "public_url": "ws://x.example.org"}
    with pytest.raises(ConfigError, match="public_url"):
        parse_config(raw, ENV)
    raw["remote"]["public_url"] = "wss://lk.example.org"
    raw["e2ee"].update(plaintext_rooms=[], plaintext_identities=[])  # remote mode carries encrypted rooms only
    cfg = parse_config(raw, ENV)
    assert cfg.remote_enabled and cfg.client_url() == "wss://lk.example.org"


def test_remote_off_by_default_ignores_public_url(raw):
    raw["remote"] = {"public_url": "wss://lk.example.org"}
    assert parse_config(raw, ENV).client_url() == "ws://192.0.2.10:7880"


def test_env_overrides_a_file_value(raw):
    cfg = parse_config(raw, {**ENV, "LIVEKIT_AGENT_STT_HOST": "192.0.2.99", "LIVEKIT_AGENT_ROOMS_NAMES": "house,house-plain,b"})
    assert cfg.stt.host == "192.0.2.99" and cfg.rooms == ("house", "house-plain", "b")


def test_token_ttl_is_bounded(raw):
    raw["livekit"]["token_ttl_seconds"] = 86400
    with pytest.raises(ConfigError, match="token_ttl_seconds"):
        parse_config(raw, ENV)


def test_load_config_errors_are_clear(tmp_path):
    with pytest.raises(ConfigError, match="LIVEKIT_AGENT_CONFIG"):
        load_config(None, {})
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "missing.toml", {})
    bad = tmp_path / "bad.toml"
    bad.write_text("[livekit\n")
    with pytest.raises(ConfigError, match="not valid TOML"):
        load_config(bad, {})


def test_the_shipped_example_is_valid():
    from pathlib import Path
    ex = Path(__file__).resolve().parents[1] / "config.example.toml"
    assert load_config(ex, ENV).rooms == ("house", "house-plain")


# ------------------------------------------------------------------ strict booleans: a typo never turns E2EE off

@pytest.mark.parametrize("bad", ["enabled", "ture", "y", "yes please", "", None, 2, [], " "])
def test_given_a_mistyped_e2ee_default_when_parsed_then_it_is_an_error_not_plaintext(raw, bad):
    raw["e2ee"]["default"] = bad
    with pytest.raises(ConfigError, match=r"\[e2ee\] default"):
        parse_config(raw, {})


def test_given_a_mistyped_e2ee_default_in_the_environment_when_parsed_then_it_is_an_error(raw):
    with pytest.raises(ConfigError, match=r"\[e2ee\] default"):
        parse_config(raw, {**ENV, "LIVEKIT_AGENT_E2EE_DEFAULT": "enabled"})


@pytest.mark.parametrize("value,expected", [(True, True), (False, False), ("true", True), (" TRUE ", True),
                                            ("yes", True), ("on", True), ("1", True), ("false", False),
                                            ("No", False), ("off", False), ("0", False)])
def test_given_a_recognised_spelling_when_parsed_then_e2ee_default_follows_it(raw, value, expected):
    raw["e2ee"]["default"] = value
    assert parse_config(raw, ENV).e2ee_default is expected


def test_given_the_environment_says_false_when_parsed_then_e2ee_is_off_and_needs_no_key(raw):
    assert not parse_config(raw, {"LIVEKIT_AGENT_E2EE_DEFAULT": "false"}).e2ee_default


def test_given_all_rooms_encrypted_and_no_key_when_parsed_then_it_is_refused(raw):
    raw["e2ee"] = {"default": True}
    with pytest.raises(ConfigError, match="LIVEKIT_E2EE_KEY"):
        parse_config(raw, {})


@pytest.mark.parametrize("bad", ["enabled", "", None, 2])
def test_given_a_mistyped_remote_enabled_when_parsed_then_it_is_an_error(raw, bad):
    raw["remote"] = {"enabled": bad, "public_url": "wss://lk.example.org"}
    with pytest.raises(ConfigError, match=r"\[remote\] enabled"):
        parse_config(raw, ENV)


# ------------------------------------------------------------------ numbers: every problem is a ConfigError

@pytest.mark.parametrize("section,key,bad", [
    ("livekit", "token_ttl_seconds", "10m"), ("livekit", "token_ttl_seconds", None), ("livekit", "token_ttl_seconds", True),
    ("livekit", "token_ttl_seconds", 60.5), ("livekit", "token_ttl_seconds", []),
    ("tts", "sample_rate", "fast"), ("tts", "sample_rate", 0), ("tts", "sample_rate", -24000), ("tts", "sample_rate", True),
    ("agent", "min_interruption_duration", "x"), ("agent", "min_interruption_duration", -1),
    ("agent", "min_interruption_duration", float("nan")), ("agent", "min_interruption_duration", float("inf")),
    ("agent", "min_interruption_duration", True)])
def test_given_a_bad_number_when_parsed_then_config_error_names_it(raw, section, key, bad):
    raw.setdefault(section, {})[key] = bad
    with pytest.raises(ConfigError, match=key):
        parse_config(raw, ENV)


def test_given_a_non_numeric_environment_value_when_parsed_then_config_error_not_value_error(raw):
    with pytest.raises(ConfigError, match="token_ttl_seconds"):
        parse_config(raw, {**ENV, "LIVEKIT_AGENT_LIVEKIT_TOKEN_TTL_SECONDS": "10m"})


def test_given_several_bad_numbers_when_parsed_then_all_are_listed_at_once(raw):
    raw["livekit"]["token_ttl_seconds"] = "x"
    raw["tts"]["sample_rate"] = "fast"
    raw["agent"] = {"min_interruption_duration": "y"}
    raw["stt"]["port"] = 0
    with pytest.raises(ConfigError) as e:
        parse_config(raw, ENV)
    for needle in ("token_ttl_seconds", "sample_rate", "min_interruption_duration", "[stt] port"):
        assert needle in str(e.value)


@pytest.mark.parametrize("ttl,ok", [(29, False), (30, True), (3600, True), (3601, False)])
def test_given_a_ttl_at_the_boundary_when_parsed_then_the_limits_are_inclusive(raw, ttl, ok):
    raw["livekit"]["token_ttl_seconds"] = ttl
    if ok:
        assert parse_config(raw, ENV).token_ttl_seconds == ttl
    else:
        with pytest.raises(ConfigError, match="token_ttl_seconds"):
            parse_config(raw, ENV)


@pytest.mark.parametrize("port,ok", [(True, False), (0, False), (1, True), (65535, True), (65536, False)])
def test_given_a_port_at_the_boundary_when_parsed_then_it_is_1_to_65535(raw, port, ok):
    raw["stt"]["port"] = port
    if ok:
        assert parse_config(raw, ENV).stt.port == port
    else:
        with pytest.raises(ConfigError, match=r"\[stt\] port"):
            parse_config(raw, ENV)


def test_given_a_string_port_from_the_environment_when_parsed_then_it_is_accepted(raw):
    assert parse_config(raw, {**ENV, "LIVEKIT_AGENT_STT_PORT": "10301"}).stt.port == 10301


# ------------------------------------------------------------------ env overrides of list keys the file leaves out

def test_given_a_list_key_absent_from_the_file_when_the_environment_sets_it_then_it_is_split_on_commas(raw):
    raw["e2ee"].pop("plaintext_identities")
    cfg = parse_config(raw, {**ENV, "LIVEKIT_AGENT_E2EE_PLAINTEXT_IDENTITIES": "owner, guest"})
    assert cfg.plaintext_identities == frozenset({"owner", "guest"})


def test_given_no_e2ee_section_in_the_file_when_the_environment_sets_a_list_then_it_applies(raw):
    raw.pop("e2ee")
    cfg = parse_config(raw, {**ENV, "LIVEKIT_AGENT_E2EE_PLAINTEXT_ROOMS": "house-plain",
                             "LIVEKIT_AGENT_E2EE_PLAINTEXT_IDENTITIES": "owner"})
    assert cfg.plaintext_rooms == frozenset({"house-plain"}) and cfg.plaintext_identities == frozenset({"owner"})


def test_given_a_rooms_override_with_one_name_when_parsed_then_it_is_one_room_not_characters(raw):
    raw["e2ee"]["plaintext_rooms"] = []
    assert parse_config(raw, {**ENV, "LIVEKIT_AGENT_ROOMS_NAMES": "kitchen"}).rooms == ("kitchen",)


def test_given_a_scalar_override_for_a_section_missing_from_the_file_when_parsed_then_it_applies(raw):
    raw["e2ee"].update(plaintext_rooms=[], plaintext_identities=[])
    cfg = parse_config(raw, {**ENV, "LIVEKIT_AGENT_REMOTE_ENABLED": "true",
                             "LIVEKIT_AGENT_REMOTE_PUBLIC_URL": "wss://lk.example.org"})
    assert cfg.remote_enabled and cfg.client_url() == "wss://lk.example.org"


# ------------------------------------------------------------------ [llm] base_url stays on the house network

@pytest.mark.parametrize("url", ["http://127.0.0.1:11500/v1", "http://[::1]:11500/v1", "http://192.168.7.5/v1",
                                 "http://10.1.2.3:8080/v1", "http://172.16.0.9/v1", "http://192.0.2.30:11500/v1",
                                 "http://localhost:11500/v1", "http://shim:11500/v1", "http://shim.local/v1",
                                 "https://studio.local/v1"])
def test_given_a_local_or_private_llm_url_when_parsed_then_it_is_accepted(raw, url):
    raw["llm"]["base_url"] = url
    assert parse_config(raw, ENV).llm_base_url == url


@pytest.mark.parametrize("url", ["https://api.openai.com/v1", "http://example.org/v1", "http://8.8.8.8/v1",
                                 "http://[2606:4700::1111]/v1", "http://api.example.com:80/v1", "http://shim.example.org/v1",
                                 "http://192.168.7.5.example.org/v1"])
def test_given_a_hosted_llm_url_when_parsed_then_it_is_refused_with_the_opt_in_named(raw, url):
    raw["llm"]["base_url"] = url
    with pytest.raises(ConfigError, match="allow_hosted_llm"):
        parse_config(raw, ENV)


def test_given_the_explicit_opt_in_when_a_hosted_url_is_parsed_then_it_is_accepted_and_flagged(raw):
    raw["llm"].update(base_url="https://api.openai.com/v1", allow_hosted_llm=True)
    cfg = parse_config(raw, ENV)
    assert cfg.llm_base_url == "https://api.openai.com/v1" and cfg.allow_hosted_llm is True


def test_given_the_opt_in_from_the_environment_when_parsed_then_it_applies(raw):
    raw["llm"]["base_url"] = "https://api.openai.com/v1"
    assert parse_config(raw, {**ENV, "LIVEKIT_AGENT_LLM_ALLOW_HOSTED_LLM": "true"}).allow_hosted_llm


@pytest.mark.parametrize("bad", ["yes please", "", None, 2])
def test_given_a_mistyped_opt_in_when_parsed_then_it_is_an_error_not_an_opt_in(raw, bad):
    raw["llm"].update(base_url="https://api.openai.com/v1", allow_hosted_llm=bad)
    with pytest.raises(ConfigError, match=r"allow_hosted_llm must be true or false"):
        parse_config(raw, ENV)


def test_given_a_local_url_when_parsed_then_the_opt_in_defaults_off(raw):
    assert parse_config(raw, ENV).allow_hosted_llm is False


# ------------------------------------------------------------------ the host is judged by what a resolver would connect to

@pytest.mark.parametrize("url", [
    "http://127.1/v1", "http://0x7f000001/v1", "http://2130706433/v1", "http://0177.0.0.1/v1",  # 127.0.0.1 by value
    "http://[::ffff:127.0.0.1]/v1", "http://[::ffff:192.168.7.5]/v1", "http://100.100.1.2/v1", "http://100.64.0.1/v1",
    "http://100.127.255.254/v1", "http://SHIM:1/v1", "HTTP://LOCALHOST:1/v1", "http://localhost./v1",
    "http://Studio.LOCAL/v1", "http://127.0.0.1@shim/v1", "http://127.0.0.1:8080@127.0.0.1/v1"])
def test_given_a_house_host_in_any_spelling_when_parsed_then_it_is_accepted(raw, url):
    raw["llm"]["base_url"] = url
    assert parse_config(raw, ENV).llm_base_url == url


@pytest.mark.parametrize("url", [
    "http://134744072/v1", "http://0x08080808/v1", "http://010.8.8.8/v1", "http://8.8.8.8./v1", "http://8.8/v1",
    "http://0x8.0x8.0x8.0x8/v1", "http://999999999999/v1", "http://0x/v1", "http://12345678901234567890/v1",
    "http://[::ffff:8.8.8.8]/v1", "http://[::ffff:808:808]/v1", "http://100.128.0.1/v1", "http://100.63.255.255/v1",
    "http://127.0.0.1@api.openai.com/v1", "http://shim@api.openai.com/v1", "http://api.openai.com%2F@evil.example/v1",
    "http://a%2eb/v1", "http://[fe80::1%25eth0]/v1", "http://127.0.0.1\\@api.openai.com/v1", "http://127.0.0.1 .evil.com/v1",
    "http://api.openai.com./v1", "http://API.OPENAI.COM/v1", "http://localhost.example.org/v1",
    "http://[2606:4700::1111]/v1"])
def test_given_a_host_that_resolves_off_the_house_network_when_parsed_then_it_is_refused(raw, url):
    raw["llm"]["base_url"] = url
    with pytest.raises(ConfigError, match="allow_hosted_llm|base_url"):
        parse_config(raw, ENV)


# ------------------------------------------------------------------ remote mode never carries plaintext rooms

def test_given_remote_mode_and_a_plaintext_room_when_parsed_then_it_is_an_error(raw):
    raw["remote"] = {"enabled": True, "public_url": "wss://lk.example.org"}
    with pytest.raises(ConfigError, match="remote.*encrypted"):
        parse_config(raw, ENV)


def test_given_remote_mode_and_e2ee_off_by_default_when_parsed_then_it_is_an_error(raw):
    raw["remote"] = {"enabled": True, "public_url": "wss://lk.example.org"}
    raw["e2ee"].update(default=False, plaintext_rooms=[])
    with pytest.raises(ConfigError, match="remote.*encrypted"):
        parse_config(raw, {})


def test_given_remote_mode_and_every_room_encrypted_when_parsed_then_it_is_accepted(raw):
    raw["remote"] = {"enabled": True, "public_url": "wss://lk.example.org"}
    raw["e2ee"].update(plaintext_rooms=[], plaintext_identities=[])
    assert parse_config(raw, ENV).remote_enabled


# ------------------------------------------------------------------ only plain ASCII hosts are ever judged

@pytest.mark.parametrize("host", [
    "8\uff0e8\uff0e8\uff0e8", "8\u30028\u30028\u30028", "8\uff618\uff618\uff618", "api\uff0eopenai\uff0ecom",
    "api\u3002openai\u3002com", "\u0668\u0668\u0668\u0668", "\u0668.\u0668.\u0668.\u0668", "\u0430pi.openai.com",
    "ap\u0456.openai.com", "api\u200b.openai.com", "api.openai\u200d.com", "api.openai.com\u2060", "api\x00.openai.com",
    "api\x07.openai.com", "api\x1f.openai.com", "\uff58\uff52\u2024com", "127\uff0e0\uff0e0\uff0e1", "sh\u0131m",
    "\u212a.local"])
def test_given_a_non_ascii_or_control_host_when_parsed_then_it_is_refused_even_if_it_looks_local(raw, host):
    raw["llm"]["base_url"] = f"http://{host}/v1"
    with pytest.raises(ConfigError, match="base_url"):
        parse_config(raw, ENV)


@pytest.mark.parametrize("host,ok", [("xn--80ak6aa92e", True), ("xn--80ak6aa92e.local", True), ("xn--80ak6aa92e.com", False),
                                     ("xn--80ak6aa92e.example.org", False), ("shim_1", True), ("my-shim", True)])
def test_given_a_punycode_or_hyphenated_name_when_parsed_then_it_is_judged_as_a_normal_name(raw, host, ok):
    raw["llm"]["base_url"] = f"http://{host}/v1"
    if ok:
        assert parse_config(raw, ENV).llm_base_url.endswith(f"{host}/v1")
    else:
        with pytest.raises(ConfigError, match="base_url"):
            parse_config(raw, ENV)


def test_given_a_refused_host_when_the_error_is_shown_then_it_names_cgnat_as_accepted(raw):
    raw["llm"]["base_url"] = "https://api.openai.com/v1"
    with pytest.raises(ConfigError, match=r"100\.64\.0\.0/10"):
        parse_config(raw, ENV)


@pytest.mark.parametrize("key,value", [("reply_target_max_words", 4), ("reply_detail_max_words", 2500),
                                       ("reply_target_max_words", 2001)])
def test_reply_word_limits_the_protocol_would_refuse_are_a_config_error(key, value):
    import copy

    from lkhelpers import RAW as raw

    broken = copy.deepcopy(raw)
    broken["agent"] = {**raw["agent"], key: value}
    with pytest.raises(ConfigError, match=key):
        parse_config(broken, ENV)
    ok = copy.deepcopy(raw)
    ok["agent"] = {**raw["agent"], key: 5 if value < 5 else 2000}
    assert parse_config(ok, ENV)  # the bounds themselves are accepted


def test_wake_word_defaults_to_required_and_status_line_explains_how_to_change_it(raw):
    from pathlib import Path

    from livekit_agent.config import DEFAULT_WAKE_WORD, wake_word_status_line

    cfg = parse_config(raw, ENV)
    assert DEFAULT_WAKE_WORD == "required"
    assert cfg.wake_word == "required"
    assert cfg.wake_mode_for("!r:example.org") == "wake_word"
    line = wake_word_status_line(cfg)
    assert "required" in line and "[agent] wake_word" in line and "off" in line

    room_line = wake_word_status_line(cfg, room="!r:example.org")
    assert "!r:example.org" in room_line and "required" in room_line and "[agent] wake_word" in room_line

    raw_off = {**raw, "agent": {**raw["agent"], "wake_word": "off"}}
    cfg_off = parse_config(raw_off, ENV)
    assert cfg_off.wake_word == "off" and cfg_off.wake_mode_for("!r:example.org") == "always"
    assert "off" in wake_word_status_line(cfg_off)

    ex = Path(__file__).resolve().parents[1] / "config.example.toml"
    assert load_config(ex, ENV).wake_word == "required"


def test_turn_silence_s_parses_and_accepts_env_override(raw):
    assert parse_config(raw, ENV).turn_detector.turn_silence_s == 0.6
    cfg = parse_config({**raw, "agent": {**raw["agent"], "turn_silence_s": 1.2}}, ENV)
    assert cfg.turn_detector.hang_ms == 1200
    env_cfg = parse_config(raw, {**ENV, "LIVEKIT_AGENT_AGENT_TURN_SILENCE_S": "0.9"})
    assert env_cfg.turn_detector.hang_ms == 900
    with pytest.raises(ConfigError, match="turn_silence_s"):
        parse_config({**raw, "agent": {**raw["agent"], "turn_silence_s": 3.5}}, ENV)


def test_turn_silence_s_with_people_caps_detector_headroom_and_build_core_hang(raw, tmp_path):
    from onmysayso_voice.transport.segment import EnergyVad

    profiles = tmp_path / "voices.npz"
    core_tbl = {"url": "ws://127.0.0.1:8765/ws", "device_id": "call-gw", "token_env": "CORE_TOK"}
    people_tbl = {"profiles": str(profiles), "unknown": "call-someone", "accounts": {"maya": "call-maya"}}
    env = {**ENV, "CORE_TOK": "tok"}

    base = {**raw, "agent": {**raw["agent"], "engine": "core", "brain": "core", "turn_silence_s": 2.0}, "core": core_tbl}

    # Without [people] or voice_check, 451 ms is allowed and hang stays 2000 ms.
    cfg_plain = parse_config({**base, "agent": {**base["agent"], "turn_detector_min_silence_ms": 451}}, env)
    assert cfg_plain.turn_detector.min_silence_ms == 451
    core_plain = build_core(cfg_plain, environ=env, room="house")
    assert core_plain._segmenter_factory(EnergyVad())._hang == 2000 // 30
    assert core_plain._unfinished_wait_s == pytest.approx(0.8)

    # With [people], recording hang is capped at 600 ms and extra wait moves into unfinished_wait_s.
    cfg_people = parse_config({**base, "agent": {**base["agent"], "turn_detector_min_silence_ms": 450}, "people": people_tbl}, env)
    core_people = build_core(cfg_people, environ=env, room="house", picker=object())
    assert core_people._segmenter_factory(EnergyVad())._hang == 600 // 30
    assert core_people._unfinished_wait_s == pytest.approx(1.4)

    # An injected picker without [people] or voice_check still counts as telling voices apart.
    core_injected = build_core(cfg_plain, environ=env, room="house", picker=object())
    assert core_injected._segmenter_factory(EnergyVad())._hang == 600 // 30
    assert core_injected._unfinished_wait_s == pytest.approx(1.4)

    with pytest.raises(ConfigError, match="450"):
        parse_config({**base, "agent": {**base["agent"], "turn_detector_min_silence_ms": 451}, "people": people_tbl}, env)
