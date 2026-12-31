"""Who gets in, and who does not: the first start, the password, sessions, other pages, other names, tokens, satellites' keys."""

from __future__ import annotations

import http.client
import json
import os
import signal
import socket
import stat
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from admin_rig import ORIGIN, PASSWORD, Home, Page
from household_admin.__main__ import main, parser
from household_admin.auth import Auth
from household_admin.operations import registry
from household_admin.registry import Right
from household_admin.server import AdminApp
from household_admin.store import Refused


@pytest.mark.parametrize("name", [o.name for o in registry.all()])
def test_nothing_answers_before_there_is_a_password_nor_to_a_stranger(home: Home, name: str) -> None:
    before = home.files()
    stranger = Page(home)
    assert stranger.refused(name)["code"] == "set_up_first"
    home.owner()
    error = stranger.refused(name)
    op = registry.get(name)
    assert op is not None
    assert error["code"] == ("bad_input" if op.right is Right.CODE else "sign_in")
    assert home.files() == before


def test_the_first_password_needs_the_code_from_the_terminal_once(home: Home) -> None:
    page, code = Page(home), home.auth.setup_code
    for n in range(4):
        page.post("/api/v1/session/set-up", {"code": f"WRON-G{n}", "password": PASSWORD})
        assert page.last["error"]["code"] == "wrong_code"
    page.post("/api/v1/session/set-up", {"code": code, "password": "short"})
    assert page.last["error"]["code"] == "weak_password"
    page.post("/api/v1/session/set-up", {"code": code.lower().replace("-", " "), "password": PASSWORD})
    assert page.last["signed_in"] and home.auth.setup_code == ""
    page.post("/api/v1/session/set-up", {"code": code, "password": "another one entirely"})
    assert page.last["error"]["code"] == "set_up_already"


def test_wrong_codes_are_throttled_never_rotate_never_print_and_cannot_block_owner(home: Home, capsys: pytest.CaptureFixture[str]) -> None:
    page, code = Page(home), home.auth.setup_code
    # Single stranger gets slowed down after 5 wrong guesses.
    codes = [page.post("/api/v1/session/set-up", {"code": f"WRON-G{n}", "password": PASSWORD}, address="10.0.0.50")["error"]["code"] for n in range(6)]
    assert codes[:5] == ["wrong_code"] * 5 and codes[5] == "slow_down" and page.last_status == 429
    # Many strangers exhaust the global wrong-guess bucket without rotating the code or printing it to stdout.
    for n in range(40):
        page.post("/api/v1/session/set-up", {"code": "NOPE-NOPE", "password": PASSWORD}, address=f"10.0.1.{n}")
    assert home.auth.setup_code == code
    assert capsys.readouterr().out == ""
    assert code not in capsys.readouterr().err
    # Strangers are now globally throttled on wrong codes...
    assert page.post("/api/v1/session/set-up", {"code": "NOPE-NOPE", "password": PASSWORD}, address="10.0.2.1")["error"]["code"] == "slow_down"
    # ...yet the owner with the real code is NOT blocked.
    page.post("/api/v1/session/set-up", {"code": code, "password": PASSWORD}, address="10.0.2.2")
    assert page.last_status == 200 and page.last["signed_in"] is True


def test_setup_code_expires_after_one_hour_and_second_auth_reuses_it(home: Home) -> None:
    admin_dir = home.folder / "admin"
    code = home.auth.setup_code
    # A second program on the same folder (like mcp) must keep the waiting code.
    other = Auth(admin_dir, clock=home.clock)
    assert other.setup_code == code
    assert Auth.read_setup_code(admin_dir, clock=home.clock) == code
    # Just under 1 hour: still valid.
    home.clock.now += 3599
    assert Auth.read_setup_code(admin_dir, clock=home.clock) == code
    # At/past 1 hour: expired and refused.
    home.clock.now += 2
    assert Auth.read_setup_code(admin_dir, clock=home.clock) == ""
    assert Auth.is_setup_code_expired(admin_dir, clock=home.clock) is True
    page = Page(home)
    assert page.post("/api/v1/session/set-up", {"code": code, "password": PASSWORD})["error"]["code"] == "code_expired"
    assert page.last_status == 403
    # Explicit rotation issues a fresh valid code.
    fresh = Auth.rotate_setup_code(admin_dir, clock=home.clock)
    assert fresh != code and Auth.read_setup_code(admin_dir, clock=home.clock) == fresh


def test_wrong_passwords_are_slowed_down_for_that_address_only(home: Home) -> None:
    home.owner()
    page = Page(home)
    for _ in range(5):
        assert page.post("/api/v1/session/sign-in", {"password": "guess"}, address="10.0.0.9")["error"]["code"] == "wrong_password"
    assert page.post("/api/v1/session/sign-in", {"password": PASSWORD}, address="10.0.0.9")["error"]["code"] == "slow_down"
    assert page.last_status == 429
    assert page.post("/api/v1/session/sign-in", {"password": PASSWORD}, address="10.0.0.10")["signed_in"]
    home.clock.now += 11
    assert page.post("/api/v1/session/sign-in", {"password": PASSWORD}, address="10.0.0.9")["signed_in"]


def test_made_up_addresses_do_not_help_and_never_stop_who_is_in(home: Home, page: Page) -> None:
    token = page.do("admin.let_in", {"name": "Phone"})["token"]
    guesser = Page(home)
    codes = [(guesser.post("/api/v1/session/sign-in", {"password": f"guess {n}"}, address=f"10.0.{n}.1"), guesser.last_status)[1] for n in range(60)]
    assert codes.count(403) <= 31 and codes[-1] == 429
    assert page.op("people.list")["status"] == "done" and Page(home, token).op("people.list")["status"] == "done"
    assert Page(home).post("/api/v1/session/sign-in", {"password": PASSWORD}, address="10.9.9.9")["error"]["code"] == "slow_down"
    page.do("admin.change_password", {"old": PASSWORD, "new": "a completely new one"})
    page.do("admin.change_password", {"old": "a completely new one", "new": PASSWORD})
    home.clock.now += 10
    assert Page(home).post("/api/v1/session/sign-in", {"password": PASSWORD}, address="10.9.9.9")["signed_in"]


def test_a_browser_that_was_in_before_gets_in_while_strangers_guess(home: Home) -> None:
    home.owner()
    page = Page(home)
    page.post("/api/v1/session/sign-in", {"password": PASSWORD})
    mark = page.cookies["sayso_known"]
    assert mark not in (home.folder / "admin" / "access.json").read_text()
    guesser = Page(home)
    for second in range(200):
        home.clock.now += 1
        guesser.post("/api/v1/session/sign-in", {"password": "guess"}, address=f"fd00::{second}")
    assert Page(home).post("/api/v1/session/sign-in", {"password": PASSWORD}, address="10.9.9.9")["error"]["code"] == "slow_down"
    known = {"cookie": f"sayso_known={mark}"}
    assert Page(home).post("/api/v1/session/sign-in", {"password": PASSWORD}, address="10.9.9.9", headers=known)["signed_in"]
    codes = [Page(home).post("/api/v1/session/sign-in", {"password": "guess"}, headers=known)["error"]["code"] for _ in range(8)]
    assert codes == ["wrong_password"] * 5 + ["slow_down"] * 3  # the mark opens nothing, and has a limit of its own
    assert Page(home).get("/api/v1/people/list", headers=known)["error"]["code"] == "sign_in"


def test_an_app_that_goes_on_with_an_old_token_does_not_keep_the_owner_out(home: Home, page: Page) -> None:
    token = page.do("admin.let_in", {"name": "Phone"})["token"]
    page.do("admin.shut_out", {"id": home.auth.tokens()[0]["id"]})
    codes = [Page(home, token).refused("people.list")["code"] for _ in range(20)]
    assert codes[0] == "unknown_token" and codes[-1] == "slow_down"
    assert Page(home).post("/api/v1/session/sign-in", {"password": PASSWORD})["signed_in"]


def test_many_guesses_at_once_count_one_by_one(home: Home) -> None:
    home.owner()

    def guess(_: int) -> str:
        return Page(home).post("/api/v1/session/sign-in", {"password": "guess"}, address="10.0.0.9")["error"]["code"]
    with ThreadPoolExecutor(30) as pool:
        assert list(pool.map(guess, range(30))).count("wrong_password") <= 5


def test_a_visitors_address_is_believed_from_the_named_proxy_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: list[Any] = []

    class Seen:
        def __init__(self, config: Any, app: Any) -> None:
            seen.append(config)

        def run(self) -> None:
            pass
    monkeypatch.setattr("household_admin.__main__._Server", Seen)
    monkeypatch.setattr("household_admin.__main__.signal.signal", lambda *a: None)
    main(["--demo"])
    main(["--demo", "--proxy", "127.0.0.1"])
    assert [c.proxy_headers for c in seen] == [False, True] and seen[1].forwarded_allow_ips == ["127.0.0.1"]


def test_the_cookie_is_secure_behind_a_proxy_that_adds_tls(home: Home) -> None:
    home.app = AdminApp(home.engine, frozenset({ORIGIN, "https://home.example"}))
    page = home.owner()
    page.post("/api/v1/session/sign-in", {"password": PASSWORD}, headers={"host": "home.example", "origin": "https://home.example"})
    cookie_header = page.last_headers["set-cookie"]
    assert cookie_header.startswith("__Host-") and "; Secure" in cookie_header
    https_pair = cookie_header.partition(";")[0]
    https_val = https_pair.partition("=")[2]
    # An HTTPS session must never be accepted over plain HTTP (neither __Host- nor bare name).
    assert Page(home).get("/api/v1/people/list", scheme="http", headers={"cookie": https_pair})["error"]["code"] == "sign_in"
    assert Page(home).get("/api/v1/people/list", scheme="http", headers={"cookie": f"sayso_admin={https_val}"})["error"]["code"] == "sign_in"
    # Same cookie works over HTTPS.
    assert Page(home).get("/api/v1/people/list", scheme="https", headers={"host": "home.example", "cookie": https_pair})["status"] == "done"


def test_a_reset_beside_a_running_program_ends_everything_in_it(home: Home, page: Page, capsys: pytest.CaptureFixture[str]) -> None:
    token = page.do("admin.let_in", {"name": "Phone"})["token"]
    Auth.reset(home.folder / "admin")
    other = Auth(home.folder / "admin", clock=home.clock)
    assert page.refused("people.list")["code"] == "set_up_first"
    assert Page(home).post("/api/v1/session/set-up", {"code": "", "password": "chosen by somebody else"})["error"]["code"] == "wrong_code"
    other.set_up(other.setup_code, "the new password", "x")
    assert page.refused("people.list")["code"] == "sign_in" and Page(home, token).refused("people.list")["code"] == "unknown_token"
    assert Page(home).post("/api/v1/session/sign-in", {"password": PASSWORD})["error"]["code"] == "wrong_password"
    fresh = Page(home)
    fresh.post("/api/v1/session/sign-in", {"password": "the new password"})
    fresh.csrf = fresh.last["csrf"]
    fresh.do("admin.let_in", {"name": "Other"})  # a write by the running program brings nothing old back
    assert Page(home).post("/api/v1/session/sign-in", {"password": PASSWORD}, address="x")["error"]["code"] == "wrong_password"
    assert capsys.readouterr().out == ""  # never leaks a pairing code to stdout/journal


def test_access_taken_away_by_another_program_ends_here_at_once_with_its_questions(home: Home, page: Page) -> None:
    token = page.do("admin.let_in", {"name": "Phone", "groups": ["people"]})["token"]
    phone, args = Page(home, token), {"name": "Jonas", "right": "LOCKS", "allowed": True}
    number = phone.op("people.set_right", args)["question"]["number"]
    Auth(home.folder / "admin", clock=home.clock).revoke_token(home.auth.tokens()[0]["id"])
    assert phone.refused("people.set_right", args, confirm=number)["code"] == "unknown_token"


def test_the_questions_of_an_app_end_with_its_access(home: Home, page: Page) -> None:
    token = page.do("admin.let_in", {"name": "Phone", "groups": ["people"]})["token"]
    Page(home, token).op("people.set_right", {"name": "Jonas", "right": "LOCKS", "allowed": True})
    assert any(w.caller.startswith("token:") for w in home.engine._waiting.values())
    page.do("admin.shut_out", {"id": home.auth.tokens()[0]["id"]})
    assert not any(w.caller.startswith("token:") for w in home.engine._waiting.values())


@pytest.mark.parametrize("how", ["here", "by another program", "reset"])
def test_an_open_stream_ends_when_the_access_does(served: tuple[Home, str], how: str) -> None:
    home, address = served
    page = home.owner()
    token = page.do("admin.let_in", {"name": "Phone"})["token"]
    conn = http.client.HTTPConnection(address.removeprefix("http://"), timeout=8)
    conn.request("GET", "/api/v1/events", headers={"Authorization": f"Bearer {token}"})
    got = conn.getresponse()
    assert got.status == 200 and b"hello" in got.readline()
    if how == "here":
        page.do("admin.shut_out", {"id": home.auth.tokens()[0]["id"]})
    elif how == "reset":
        Auth.reset(home.folder / "admin")
    else:
        Auth(home.folder / "admin").revoke_token(home.auth.tokens()[0]["id"])
    started, rest = time.monotonic(), got.read()  # until the server ends it
    conn.close()
    assert b"event: bye" in rest and time.monotonic() - started < 5


def test_a_change_needs_the_token_and_the_origin_of_the_page(home: Home, page: Page) -> None:
    op = registry.get("satellites.rename")
    assert op is not None
    body, before = {"satellite": "kitchen-speaker", "name": "Taken"}, home.files()
    labels = (home.folder / "admin" / "labels.json").read_text()
    for headers in ({"x-csrf-token": None}, {"x-csrf-token": "wrong"}, {"origin": None}):
        assert page.post(op.path, body, headers=headers)["error"]["code"] == "wrong_csrf", headers
    for headers in ({"origin": "https://elsewhere.example"}, {"origin": "null"}, {"sec-fetch-site": "cross-site"}, {"sec-fetch-site": "same-site"}):
        assert page.post(op.path, body, headers=headers)["error"]["code"] == "wrong_origin", headers
    assert page.post(op.path, body, headers={"host": "evil.example"})["error"]["code"] == "wrong_host"
    assert page.post(op.path, body, headers={"content-type": "text/plain"})["error"]["code"] == "bad_input"
    assert home.files() == before and (home.folder / "admin" / "labels.json").read_text() == labels
    assert page.post(op.path, body)["status"] == "done"


def test_reading_from_another_page_is_refused_too(page: Page) -> None:
    assert page.get("/api/v1/people/list", headers={"sec-fetch-site": "cross-site"})["error"]["code"] == "wrong_origin"
    assert page.get("/", headers={"host": "evil.example"})["error"]["code"] == "wrong_host"


def test_a_session_ends_by_itself_and_on_request(home: Home, page: Page) -> None:
    home.clock.now += 3600
    assert page.op("people.list")["status"] == "done"
    home.clock.now += 2 * 3600 + 1
    assert page.refused("people.list")["code"] == "sign_in"
    again = home.owner()
    again.post("/api/v1/session/sign-out")
    assert "Max-Age=0" in again.last_headers["set-cookie"]
    again.cookie = again.cookie or "sayso_admin=gone"
    assert again.refused("people.list")["code"] == "sign_in"


def test_a_new_password_signs_the_others_out(home: Home, page: Page) -> None:
    other = home.owner()
    assert page.refused("admin.change_password", {"old": "not this", "new": "a completely new one"})["code"] == "wrong_password"
    page.do("admin.change_password", {"old": PASSWORD, "new": "a completely new one"})
    assert other.refused("people.list")["code"] == "sign_in" and page.op("people.list")["status"] == "done"


def test_the_cookie_is_for_the_server_only_and_secure_over_tls(home: Home) -> None:
    page = home.owner()
    page.post("/api/v1/session/sign-in", {"password": PASSWORD})
    plain = page.last_headers["set-cookie"]
    assert "HttpOnly" in plain and "SameSite=Strict" in plain
    page.post("/api/v1/session/sign-in", {"password": PASSWORD}, scheme="https")
    assert page.last_headers["set-cookie"].startswith("__Host-") and "; Secure" in page.last_headers["set-cookie"]


def test_a_satellites_key_opens_nothing(home: Home, page: Page) -> None:
    code = page.do("satellites.add", {"kind": "computer", "name": "Studio", "room": "studio"})["code"]
    key = Page(home).op("satellites.redeem", {"code": code})["result"]["key"]
    satellite = Page(home, key)
    assert satellite.refused("people.list")["code"] == "device_key"
    satellite.post("/api/v1/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert satellite.last["error"]["code"] == "device_key"


def test_a_token_is_not_a_cookie_and_has_its_own_limits(home: Home, page: Page) -> None:
    token = page.do("admin.let_in", {"name": "Phone", "groups": ["satellites"]})["token"]
    phone = Page(home, token)
    assert phone.op("people.list")["status"] == "done"
    assert phone.do("satellites.rename", {"satellite": "kitchen-speaker", "name": "Table"})["by"] == "Phone"
    assert phone.refused("people.remove", {"name": "Theo"})["code"] == "not_allowed"
    assert phone.refused("activity.list")["code"] == "not_allowed"
    assert phone.refused("models.set_key", {"name": "NEW_KEY", "value": "something-long"})["code"] == "not_allowed"
    assert phone.refused("admin.let_in", {"name": "Friend"})["code"] == "not_allowed"
    page.do("admin.shut_out", {"id": home.auth.tokens()[0]["id"]})
    assert phone.refused("people.list")["code"] == "unknown_token"
    assert token not in (home.folder / "admin" / "access.json").read_text()


def test_an_app_that_may_not_read_words_is_not_told_when_somebody_spoke(home: Home, page: Page) -> None:
    """Who was at home at what time is as private as what was said."""
    for words in (True, False):
        phone = Page(home, page.do("admin.let_in", {"name": "Phone", "words": words})["token"])
        for name in ("satellites.list", "overview.show"):
            assert any(s["last_seen"] for s in phone.op(name)["result"]["satellites"]) is words, name


@pytest.mark.parametrize(("name", "args", "more", "less"), [("satellites.mute", {"satellite": "kitchen-speaker"}, {"muted": False}, {"muted": True}), ("devices.show", {"entity": "light.hall"}, {"shown": True}, {"shown": False})])
def test_opening_is_asked_and_closing_is_not(page: Page, name: str, args: dict[str, Any], more: dict[str, bool], less: dict[str, bool]) -> None:
    assert page.op(name, args | less)["status"] == "done"
    assert page.op(name, args | more)["status"] == "ask"
    page.do(name, args | more)


def test_only_digests_are_kept_and_only_the_owner_can_read_them(home: Home, page: Page) -> None:
    file = home.folder / "admin" / "access.json"
    assert PASSWORD not in file.read_text()
    assert stat.S_IMODE(file.stat().st_mode) == 0o600 and stat.S_IMODE(file.parent.stat().st_mode) == 0o700


@pytest.mark.parametrize("damage", ["", "{}", '{"password": {}}', '{"password": {"salt": "x", "hash": 3}, "tokens": []}'])
def test_a_damaged_password_file_never_counts_as_no_password(home: Home, damage: str) -> None:
    (home.folder / "admin" / "access.json").write_text(damage)
    with pytest.raises(Refused, match="damaged"):
        Auth(home.folder / "admin")


def test_every_answer_carries_the_safety_headers(page: Page) -> None:
    for path in ("/", "/people/Maya", "/static/app.js", "/api/v1/session", "/api/v1/nothing"):
        page.get(path)
        policy = page.last_headers["content-security-policy"]
        assert "default-src 'none'" in policy and "script-src 'self'" in policy and "unsafe" not in policy and "frame-ancestors 'none'" in policy
        assert page.last_headers["x-content-type-options"] == "nosniff"
    page.get("/api/v1/session")
    assert page.last_headers["cache-control"] == "no-store"


@pytest.mark.parametrize("path", ["/static/../auth.py", "/static/%2e%2e/auth.py", "/server.py", "/static/", "/people/../../etc/passwd.txt", "/static/app.js/", "/api/v1/../session"])
def test_only_the_files_of_the_page_are_served(page: Page, path: str) -> None:
    page.get(path)
    assert page.last_status == 404


@pytest.mark.parametrize("path", ["/people/Dr. Robin", "/people/J.R.", "/rooms/box.one", "/people/..x"])
def test_a_name_with_a_dot_has_an_address(page: Page, path: str) -> None:
    page.get(path)
    assert page.last_status == 200 and b"<!doctype html>" in page.last.lower()


def test_too_much_or_broken_input_is_refused(home: Home, page: Page) -> None:
    op = registry.get("settings.write_text")
    assert op is not None
    page.post(op.path, raw=b'{"text": "' + b"x" * 1_000_001 + b'"}')
    assert page.last_status == 413
    for raw in (b"{", b"[1]", b"\xff\xfe", b"[" * 100_000):
        page.post(op.path, raw=raw)
        assert page.last_status == 400, raw[:10]


def test_an_unexpected_error_says_nothing(home: Home, page: Page, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    def broken() -> Any:
        raise RuntimeError("the secret is made-up-home-key-for-the-demo")
    monkeypatch.setattr(home.live, "services", broken)
    page.op("overview.show")
    assert page.last_status == 500 and "made-up" not in json.dumps(page.last) and "made-up" not in caplog.text


@pytest.mark.parametrize("bad_name", ["LD_PRELOAD", "LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONHOME", "PATH", "SYSTEMD_EXEC_PID", "CORE_DEVICE_TOKEN", "HTTP_PROXY"])
def test_models_set_key_refuses_dangerous_runtime_env_names(home: Home, page: Page, bad_name: str) -> None:
    err = page.refused("models.set_key", {"name": bad_name, "value": "something-long", "service": "chat"})
    assert "reserved" in err["message"].lower()


@pytest.mark.parametrize("args", [
    ["--demo", "--host", "0.0.0.0"],
    ["--demo", "--host", "0.0.0.0", "--plain-lan"],
    ["--demo", "--host", "0.0.0.0", "--tls-mode", "off"],
    ["--demo", "--folder", "x"],
    [],
    ["--demo", "--allow-origin", "http://home.example"],
    ["--demo", "--allow-origin", "https://127.0.0.1:8790"],
    ["--demo", "--tls-cert", "x"],
])
def test_an_unsafe_start_is_refused(args: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        main(args)
    assert stop.value.code == 2 and capsys.readouterr().err


def test_it_listens_on_this_machine_unless_told_otherwise(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert parser().parse_args(["--demo"]).host == "127.0.0.1"
    assert main(["--folder", str(tmp_path)]) == 1 and "no household.json" in capsys.readouterr().err


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_the_demo_starts_with_one_line_and_leaves_nothing_behind(tmp_path: Path, sig: signal.Signals) -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    run = subprocess.Popen([sys.executable, "-m", "household_admin", "--demo", "--port", str(port)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env={**os.environ, "TMPDIR": str(tmp_path)})
    assert run.stdout is not None
    lines = [run.stdout.readline() for _ in range(7)]
    assert any(f"http://127.0.0.1:{port}/#code=" in line for line in lines) and len(list(tmp_path.iterdir())) == 1
    until = time.monotonic() + 20
    while time.monotonic() < until:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                break
        time.sleep(0.05)
    run.send_signal(sig)
    _, errors = run.communicate(timeout=20)
    assert run.returncode == 0 and "Traceback" not in errors and list(tmp_path.iterdir()) == []


def test_the_origin_of_the_test_is_the_default_one() -> None:
    assert ORIGIN.endswith(str(parser().parse_args(["--demo"]).port))


def test_a_folder_without_settings_says_what_to_do(tmp_path, capsys):
    assert main(["--folder", str(tmp_path)]) == 1
    said = capsys.readouterr().err
    assert "There is no household.json" in said and "Copy the one that your core uses" in said and "sudo onmysayso-admin-apply --refresh-page" in said and "--demo" in said
