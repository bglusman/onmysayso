"""Tests for build version reading, wire round-trip, validation, and comparison."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from onmysayso_protocol import messages as m, version
from onmysayso_protocol.version import (
    UNKNOWN_VERSION,
    BuildVersion,
    compare_versions,
    format_version,
    format_version_date,
    read_version,
)


def _hello(**kw: object) -> str:
    base: dict[str, object] = {
        "type": "hello",
        "protocol": 1,
        "device_id": "sat-kitchen",
        "token": "t0k3n-value",
        "client_kind": "satellite",
    }
    return json.dumps(base | kw)


def test_hello_and_hello_ok_round_trip_version_and_omit_when_absent() -> None:
    ver = BuildVersion(commit="8822c90e01", date="2026-12-31")
    h = m.Hello(1, "sat-kitchen", "tok", "satellite", version=ver)
    assert m.parse_client(m.encode(h)) == h
    assert m.to_dict(h)["version"] == {"commit": "8822c90e01", "date": "2026-12-31"}

    h_nodate = m.Hello(1, "sat-kitchen", "tok", "satellite", version=BuildVersion("8822c90"))
    assert m.parse_client(m.encode(h_nodate)) == h_nodate
    assert m.to_dict(h_nodate)["version"] == {"commit": "8822c90"}

    h_unknown = m.Hello(1, "sat-kitchen", "tok", "satellite", version=UNKNOWN_VERSION)
    assert m.parse_client(m.encode(h_unknown)) == h_unknown

    h_old = m.parse_client(_hello())
    assert isinstance(h_old, m.Hello) and h_old.version is None
    assert "version" not in m.to_dict(h_old)

    ok = m.HelloOk(1, "s-1", "normal", True, False, version=ver)
    assert m.parse_server(m.encode(ok)) == ok
    assert m.to_dict(ok)["version"] == {"commit": "8822c90e01", "date": "2026-12-31"}

    ok_old = m.parse_server('{"type":"hello.ok","protocol":1,"session":"s-1","mode":"normal","guest":true,"child":false}')
    assert isinstance(ok_old, m.HelloOk) and ok_old.version is None
    assert "version" not in m.to_dict(ok_old)


@pytest.mark.parametrize(
    "bad_version",
    [
        "8822c90",
        {},
        {"commit": ""},
        {"commit": "8822c9"},  # too short (6 chars)
        {"commit": "a" * 41},  # too long (41 chars)
        {"commit": "ABCDEF0"},  # uppercase
        {"commit": "not-hex"},
        {"commit": "8822c90", "date": "2026/12/31"},
        {"commit": "8822c90", "date": "2026-02-30"},
        {"commit": "8822c90", "date": 20261231},
    ],
)
def test_invalid_version_is_rejected(bad_version: object) -> None:
    with pytest.raises(m.ProtocolError) as e_c:
        m.parse_client(_hello(version=bad_version))
    assert e_c.value.code == "bad_message"
    with pytest.raises(m.ProtocolError) as e_s:
        m.parse_server(
            json.dumps(
                {
                    "type": "hello.ok",
                    "protocol": 1,
                    "session": "s-1",
                    "mode": "normal",
                    "guest": True,
                    "child": False,
                    "version": bad_version,
                }
            )
        )
    assert e_s.value.code == "bad_message"


def test_read_version_prefers_installer_markers_and_handles_garbage(tmp_path: Path) -> None:
    sha = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
    assert read_version(tmp_path) == UNKNOWN_VERSION

    # .onmysayso-commit without date
    (tmp_path / ".onmysayso-commit").write_text(f"{sha}\n", encoding="utf-8")
    assert read_version(tmp_path) == BuildVersion(commit="a1b2c3d4e5", date=None)

    # .onmysayso-commit with valid date
    (tmp_path / ".onmysayso-commit-date").write_text("2026-12-31\n", encoding="utf-8")
    assert read_version(tmp_path) == BuildVersion(commit="a1b2c3d4e5", date="2026-12-31")

    # Garbage date is ignored cleanly (never crashes)
    (tmp_path / ".onmysayso-commit-date").write_text("not-a-date\n", encoding="utf-8")
    assert read_version(tmp_path) == BuildVersion(commit="a1b2c3d4e5", date=None)

    # Garbage .onmysayso-commit falls through to .venv/.synced-commit
    (tmp_path / ".onmysayso-commit").write_text("main\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / ".synced-commit").write_text(f"{'b' * 40}\n", encoding="utf-8")
    assert read_version(tmp_path) == BuildVersion(commit="bbbbbbbbbb", date=None)


def test_read_version_from_git_checkout(tmp_path: Path) -> None:
    env = {
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
        "GIT_AUTHOR_DATE": "2026-12-31T12:00:00+00:00",
        "GIT_COMMITTER_DATE": "2026-12-31T12:00:00+00:00",
    }
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "f.txt").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "f.txt"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-q", "-m", "init"], check=True, env=env)
    ver = read_version(tmp_path)
    assert len(ver.commit) == 10 and ver.date == "2026-12-31"


def test_compare_versions_plain_words() -> None:
    core = BuildVersion("aaaaaaa111", "2027-01-10")
    assert compare_versions(core, core) == ("same", "same version as the core")
    assert compare_versions(BuildVersion("aaaaaaa", "2027-01-10"), core) == ("same", "same version as the core")
    assert compare_versions(BuildVersion("bbbbbbb222", "2027-01-05"), core) == ("older", "older: 5 January")
    assert compare_versions(BuildVersion("bbbbbbb222", "2026-12-31"), core) == ("older", "older: 31 December 2026")
    assert compare_versions(BuildVersion("ccccccc333", "2027-01-12"), core) == ("newer", "newer: 12 January")
    assert compare_versions(BuildVersion("ddddddd444", "2027-01-10"), core) == ("different", "different version: 10 January")
    assert compare_versions(BuildVersion("eeeeeee555", None), core) == ("different", "different version: eeeeeee555")
    assert compare_versions(BuildVersion("eeeeeee555", "2026-12-31"), BuildVersion("aaaaaaa111", None)) == (
        "different",
        "different version: 31 December",
    )
    assert compare_versions(None, core) == ("unknown", "not known")
    assert compare_versions(UNKNOWN_VERSION, core) == ("unknown", "not known")
    assert compare_versions(core, None) == ("unknown", "not known")
    assert compare_versions(core, UNKNOWN_VERSION) == ("unknown", "not known")
    assert format_version_date("2026-12-31", "2026-12-01") == "31 December"
    assert format_version(None) == "unknown"
    assert format_version(UNKNOWN_VERSION) == "unknown"
    assert format_version(BuildVersion("aaaaaaa", None)) == "aaaaaaa"
    assert format_version(core) == "aaaaaaa111 (2027-01-10)"


def test_default_read_version_is_cached() -> None:
    assert read_version() is read_version()


def test_the_folder_somebody_happens_to_be_in_is_not_the_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / version.COMMIT_FILE).write_text("abcdef1234567")
    monkeypatch.chdir(tmp_path)
    assert tmp_path.resolve() not in version._candidate_roots()
