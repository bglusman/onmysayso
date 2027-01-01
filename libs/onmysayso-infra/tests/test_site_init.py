import io
import stat as statmod
import tomllib

import pytest

from onmysayso_infra import cli
from onmysayso_infra.site import load_site
from onmysayso_infra.site_init import InitError, render, run_init

SHA = "a" * 40
BASE = dict(host="librarian", transport="local", address="", user="", identity_file="", commit=SHA, llm_url="", llm_model="", channels=[])


def test_no_channel_plans_the_core_its_speech_services_and_the_local_model_only():
    comps = tomllib.loads(render(**BASE))["components"]
    assert sorted(comps) == ["core", "household-admin", "llama-server", "wyoming-faster-whisper", "wyoming-piper"]
    assert comps["core"]["config"]["llm_url"] == "http://127.0.0.1:18090"
    assert comps["household-admin"]["config"]["commit"] == SHA


def test_a_channel_is_opt_in_and_a_given_model_endpoint_replaces_the_local_model():
    comps = tomllib.loads(render(**{**BASE, "channels": ["matrix"], "llm_url": "http://192.0.2.5:8080", "llm_model": "m"}))["components"]
    assert "matrix-homeserver" in comps and "livekit-sfu" in comps and "llama-server" not in comps
    assert comps["core"]["config"]["llm_model"] == "m"


def test_the_written_file_loads_as_a_site(tmp_path):
    out = tmp_path / "s.toml"
    run_init({**{k: v for k, v in BASE.items() if k != "channels"}, "channels": "none"}, out, lambda q, d: d)
    site = load_site(out)
    assert set(site.components) == {"core", "household-admin", "llama-server", "wyoming-faster-whisper", "wyoming-piper"}
    assert statmod.S_IMODE(out.stat().st_mode) == 0o600


@pytest.mark.parametrize("change", [dict(commit="main"), dict(transport="telnet"), dict(channels=["carrier-pigeon"]),
                                    dict(transport="ssh", address="-oProxyCommand=x"), dict(llm_url="file:///etc/passwd"),
                                    dict(host="Bad Host"), dict(transport="ssh", address="192.0.2.1", user="a b")])
def test_hostile_or_malformed_answers_are_refused(change):
    with pytest.raises(InitError):
        render(**{**BASE, **change})


def test_it_asks_only_for_what_is_missing_and_never_overwrites(tmp_path):
    asked = []

    def ask(q, d):
        asked.append(q)
        return {"commit": SHA}.get(next((k for k in ("commit",) if k in q.lower() or "commit" in q), ""), d) if "commit" in q else d
    out = tmp_path / "s.toml"
    run_init({"transport": "local"}, out, ask)
    assert any("commit" in q for q in asked) and not any("computer's address" in q for q in asked)
    with pytest.raises(InitError):
        run_init({"transport": "local", "commit": SHA, "llm_url": "", "channels": "none"}, out, ask)
    run_init({"transport": "local", "commit": SHA, "llm_url": "", "channels": "none"}, out, ask, force=True)


def test_the_command_writes_a_file_from_flags_and_reports_next_steps(tmp_path, capsys):
    out = tmp_path / "x.toml"
    assert cli.main(["site", "init", "--out", str(out), "--transport", "local", "--commit", SHA, "--llm-url", "", "--channels", "matrix"]) == 0
    assert "onmysayso doctor" in capsys.readouterr().out and "CHANGE-ME" in out.read_text()
    assert cli.main(["site", "init", "--out", str(out), "--transport", "local", "--commit", SHA, "--llm-url", "", "--channels", "none"]) == 2


def test_a_model_endpoint_needs_its_own_model_name():
    with pytest.raises(InitError):
        render(**{**BASE, "llm_url": "http://192.0.2.5:8080", "llm_model": ""})


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://h/x", "http://", "http://h:99999999/x", "javascript:alert(1)", "http://h/ x", "//h/x"])
def test_only_plain_http_urls_are_accepted_as_a_model_endpoint(url):
    with pytest.raises(InitError, match="http"):
        render(**{**BASE, "llm_url": url, "llm_model": "m"})


def test_only_the_slow_local_model_gets_a_longer_wait():
    core = tomllib.loads(render(**BASE))["components"]["core"]["config"]
    other = tomllib.loads(render(**{**BASE, "llm_url": "http://192.0.2.5:8080", "llm_model": "m"}))["components"]["core"]["config"]
    assert core["turn_deadline_s"] == 60 and "turn_deadline_s" not in other


def test_init_with_no_terminal_says_how_to_answer(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert cli.main(["site", "init", "--out", str(tmp_path / "s.toml")]) == 2
    assert "as an option" in capsys.readouterr().err and not (tmp_path / "s.toml").exists()


def test_an_empty_version_takes_the_commit_that_is_checked_out(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.ssh, "git_head", lambda repo: SHA)
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    out = tmp_path / "s.toml"
    assert cli.main(["site", "init", "--out", str(out)]) == 0
    assert load_site(out).components["core"].config["commit"] == SHA
    said = capsys.readouterr().out
    assert said.index("setup plan") < said.index("onmysayso doctor")   # the doctor has nothing to look at before the install


def test_without_a_checkout_an_empty_version_is_still_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.ssh, "git_head", lambda repo: "")
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    assert cli.main(["site", "init", "--out", str(tmp_path / "s.toml")]) == 2
    assert "40-character" in capsys.readouterr().err


@pytest.mark.parametrize(("machine", "libc", "runs"), [("aarch64", ("glibc", "2.36"), False), ("aarch64", ("glibc", "2.41"), True),
                                                       ("x86_64", ("glibc", "2.36"), True), ("arm64", ("", ""), True)])
def test_where_the_small_model_cannot_run_the_wizard_says_so_before_anything_is_downloaded(tmp_path, monkeypatch, machine, libc, runs):
    monkeypatch.setattr("platform.machine", lambda: machine)
    monkeypatch.setattr("platform.libc_ver", lambda: libc)
    given = {"transport": "local", "commit": SHA, "channels": "none"}
    if runs:
        run_init({**given, "llm_url": ""}, tmp_path / "s.toml", lambda q, d: d)
    else:
        with pytest.raises(InitError, match="Ollama"):
            run_init({**given, "llm_url": ""}, tmp_path / "s.toml", lambda q, d: d)
    run_init({**given, "llm_url": "http://127.0.0.1:11434", "llm_model": "m"}, tmp_path / "other.toml", lambda q, d: d)


@pytest.mark.parametrize(("system", "extra", "warned"), [
    ("Darwin", ["--transport", "local"], True),
    ("Linux", ["--transport", "local"], False),
    ("Darwin", ["--transport", "ssh", "--address", "host.example", "--user", "root", "--identity-file", ""], False),
])
def test_planning_to_install_on_this_computer_when_it_is_not_linux_is_warned_about(tmp_path, monkeypatch, capsys, system, extra, warned):
    monkeypatch.setattr("platform.system", lambda: system)
    args = ["site", "init", "--out", str(tmp_path / "s.toml"), "--commit", SHA, "--llm-url", "http://127.0.0.1:1", "--llm-model", "m", "--channels", "none"]
    assert cli.main(args + extra) == 0
    assert ("Do not apply this plan here" in capsys.readouterr().out) is warned
