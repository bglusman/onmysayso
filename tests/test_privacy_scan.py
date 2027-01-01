"""checks/privacy_scan.py: what it flags, what the allowlist and the names list change. No real household data:
every household-shaped value is assembled at run time from invented parts, so the scan needs no exemption for this file."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from checks import privacy_scan as ps

import hashlib

def _png() -> bytes:
    import zlib
    def chunk(k: bytes, d: bytes) -> bytes:
        return len(d).to_bytes(4, "big") + k + d + zlib.crc32(k + d).to_bytes(4, "big")
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", b"\0\0\0\1\0\0\0\1\x08\x02\0\0\0") + chunk(b"IEND", b"")


PNG = _png()
WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 16
DOM = "household-example" + ".com"
LAN = "10.11." + "12."
MX = "@bob:matrix." + DOM
AL = {"hosts": ["docs." + DOM], "allow": [{"path": "tests/*", "kinds": ["lan-ip"], "reason": "fixture"}],
      "audio": [{"path": ["ok/a.wav"], "source": "tts", "synthetic": True, "sha256": {"ok/a.wav": "0" * 64}}], "binary": []}
NAMES = ps.name_regex(["Zed", "José"])


def kinds(path, text, names=NAMES, al=AL):
    return [h.kind for h in ps.scan_text(path, text, names, al)]


def test_flags_each_kind():
    assert kinds("a.py", f"x = '{LAN}50'") == ["lan-ip"]
    assert kinds("a.py", f"who: {MX}") == ["matrix"]
    assert kinds("a.py", f"https://foo.{DOM}/x") == ["host"]
    assert kinds("a.md", "call zed.") == ["name"]
    assert kinds("a.md", f"studio.{LAN}99.nip.io") == ["lan-ip"]


def test_matrix_server_is_not_a_second_hit_and_does_not_hide_a_host():
    assert kinds("a.py", f"@a:matrix.{DOM} https://secret.{DOM}") == ["matrix", "host"]


def test_name_matching():
    assert kinds("a.md", "Zedekiah") == [] and kinds("a.md", "prozed") == []
    assert kinds("a.md", "zed1@example.com") == ["name"]
    assert kinds("a.md", "José") == ["name"]  # NFD input, NFC name
    assert kinds("docs/zed.md", "clean") == ["name"]  # a file name counts


def test_matches_are_redacted_by_default():
    out = [str(h) for h in ps.scan_text("a.md", f"@zed:matrix.{DOM} zed-mac.{DOM} Zed", NAMES, AL)]
    assert not any("zed" in o.lower().replace("(household name; value withheld)", "").replace("a.md", "") for o in out), out
    shown = [str(h) for h in ps.scan_text("a.md", f"@zed:matrix.{DOM}", None, AL, show=True)]
    assert f"@zed:matrix.{DOM}" in shown[0]


def test_allowlists():
    assert kinds("a.py", f"https://docs.{DOM}/x") == []
    assert kinds("tests/t.py", LAN + "5") == []
    assert kinds("tests/sub/t.py", LAN + "5") == ["lan-ip"]  # `*` does not cross a directory
    assert [h.kind for h in ps.scan_audio("x/a.wav", AL)] == ["audio"]
    assert ps.scan_audio("ok/a.wav", AL) == [] and ps.scan_audio("a.py", AL) == []
    assert [h.kind for h in ps.scan_audio("ok/sub/a.wav", AL)] == ["audio"]   # exact paths only, no globs
    assert ps.glob_match("a/b/c.md", "a/**") and not ps.glob_match("a/b/c.md", "a/*")


def test_names_cannot_be_allowlisted(tmp_path):
    f = tmp_path / "al.toml"
    f.write_text('[[allow]]\npath = "*"\nkinds = ["name"]\nreason = "r"\n')
    with pytest.raises(SystemExit):
        ps.load_allowlist(f)


def test_names_sources(tmp_path):
    none = tmp_path / "none"
    assert ps.load_names({}, none) is None
    assert ps.load_names({"ONMYSAYSO_PRIVACY_NAMES": "# only a comment\n"}, none) is None
    assert ps.load_names({"ONMYSAYSO_PRIVACY_NAMES": "a, b\n# c\nd"}, none) == ["a", "b", "d"]
    f = tmp_path / "names"
    f.write_text("x\ny # note\n")
    assert ps.load_names({}, f) == ["x", "y"]
    assert ps.name_regex([]) is None


def test_decode_text_and_binary():
    assert ps.decode((LAN + "9").encode("utf-16")) == LAN + "9"
    assert ps.decode(b"\x00\x01binary") is None
    assert ps.decode("Jos\xe9".encode("cp1252")) == "Jos\xe9"


def test_tracked_tree_is_clean_apart_from_names():
    hits, _ = ps.scan_tree(None, None, ps.load_allowlist())
    assert hits == []


def test_empty_names_source_does_not_shadow_a_later_one(tmp_path):
    empty = tmp_path / "names"
    empty.write_text("# nothing\n")
    assert ps.load_names({"ONMYSAYSO_PRIVACY_NAMES": "zed"}, empty) == ["zed"]
    assert ps.load_names({"ONMYSAYSO_PRIVACY_NAMES_FILE": str(empty), "ONMYSAYSO_PRIVACY_NAMES": "amy"}, tmp_path / "none") == ["amy"]
    with pytest.raises(SystemExit):
        ps.load_names({"ONMYSAYSO_PRIVACY_NAMES_FILE": str(tmp_path / "missing")}, tmp_path / "none")


def test_binary_views_find_data_a_nul_would_hide():
    ascii_blob = b"\x00\x01" + f"call zed at {LAN}7 {MX}".encode()
    utf16_blob = b"\x00\x01" + f"zed {LAN}7".encode("utf-16-le")  # no BOM, NUL bytes throughout
    for blob in (ascii_blob, utf16_blob):
        assert ps.decode(blob) is None
        found = {h.kind for v in ps.binary_views(blob) for h in ps.scan_text("b.bin", v, NAMES, {**AL, "allow": []})}
        assert {"name", "lan-ip"} <= found


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A scratch git repo standing in for ROOT, with an allowlist file and an empty names source."""
    root = tmp_path / "repo"
    (root / "checks").mkdir(parents=True)
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True)
    # A developer's global git config can install hooks (init.templatedir) that rewrite the files under test.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    allow = root / "checks" / "al.toml"
    allow.write_text('[[audio]]\npath = ["ok/a.wav"]\nsource = "tts"\nsynthetic = true\n[audio.sha256]\n"ok/a.wav" = "' + hashlib.sha256(WAV).hexdigest() + '"\n')
    monkeypatch.setattr(ps, "ROOT", root)
    monkeypatch.setattr(ps, "ALLOWLIST", allow)
    monkeypatch.setattr(ps, "NAMES_FILE", root / ".privacy-names")
    for k in ("ONMYSAYSO_PRIVACY_NAMES", "ONMYSAYSO_PRIVACY_NAMES_FILE", "GITHUB_ACTIONS", "CI", "ONMYSAYSO_PRIVACY_NAMES_OPTIONAL"):
        monkeypatch.delenv(k, raising=False)

    def commit(files: dict[str, bytes]):
        for rel, data in files.items():
            f = root / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)
        git("add", "-A")
        git("commit", "-qm", "x")
    git.commit = commit
    git.root = root
    return git


def test_main_clean_tree_exits_zero_and_says_names_were_skipped(repo, capsys, monkeypatch):
    repo.commit({"a.md": b"nothing here\n", "ok/a.wav": WAV})
    assert ps.main([]) == 0
    out = capsys.readouterr().out
    assert "NAMES check SKIPPED" in out and "::warning" not in out


def test_in_ci_a_missing_names_list_fails_unless_the_opt_out_is_explicit(repo, capsys, monkeypatch):
    repo.commit({"a.md": b"nothing here\n", "ok/a.wav": WAV})
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert ps.main([]) == 1
    assert "children's names are not being checked" in capsys.readouterr().err
    monkeypatch.setenv("ONMYSAYSO_PRIVACY_NAMES_OPTIONAL", "1")
    assert ps.main([]) == 0
    assert "::warning title=privacy_scan::" in capsys.readouterr().out


def test_main_fails_on_each_kind_and_never_prints_a_name(repo, capsys, monkeypatch):
    monkeypatch.setenv("ONMYSAYSO_PRIVACY_NAMES", "Zed")
    repo.commit({"a.md": b"hi Zed\n", "b.py": f"x='{LAN}8'\n".encode(), "c.bin": b"\x00\x01" + MX.encode(),
                 "bad/u.wav": b"RIFF", "ok/a.wav": WAV})
    assert ps.main([]) == 1
    out = capsys.readouterr().out
    for want in ("a.md:1: name", "b.py:1: lan-ip", "c.bin:1: matrix", "bad/u.wav: audio"):
        assert want in out, out
    assert "ok/a.wav" not in out and "Zed" not in out and "bob" not in out


def test_scan_tree_symlink_target_and_audio_path_only(repo):
    os.symlink(f"/srv/{LAN}9/x", repo.root / "lnk")
    repo.commit({"ok/a.wav": WAV, "zed.wav": b"RIFF"})
    hits, binaries = ps.scan_tree(None, ps.name_regex(["zed"]), ps.load_allowlist(ps.ALLOWLIST))
    assert {(h.path, h.kind) for h in hits} == {("lnk", "lan-ip"), ("<name>.wav", "audio"), ("<name>.wav", "name")}
    assert binaries == 0


def test_rev_scans_the_committed_tree_not_the_working_copy(repo, capsys):
    repo.commit({"a.md": f"{LAN}4\n".encode()})
    (repo.root / "a.md").write_text("clean\n")  # uncommitted edit
    assert ps.main(["--rev", "HEAD"]) == 1
    assert "a.md:1: lan-ip" in capsys.readouterr().out
    assert ps.main([]) == 0
    with pytest.raises(subprocess.CalledProcessError):
        ps.main(["--rev", "no-such-rev"])


# ---- scripts/uv-pin-check: the pin, CI's UV_VERSION and the local uv must agree ------------------------------------
ROOT = Path(__file__).resolve().parent.parent


def run_pin(tmp_path, pin, ci_line, local, df_line="ARG UV_VERSION=0.5.9"):
    (tmp_path / "pin.env").write_text(f"UV_PIN={pin}\n")
    (tmp_path / "ci.yml").write_text(f"env:\n  {ci_line}\n")
    (tmp_path / "Dockerfile").write_text(f"FROM python:3.12-slim\n{df_line}\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    if local:
        fake = bin_dir / "uv"
        fake.write_text(f"#!/bin/sh\necho 'uv {local}'\n")
        fake.chmod(0o755)
    bash = shutil.which("bash")
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin"}
    return subprocess.run(
        [bash, str(ROOT / "scripts/uv-pin-check"), str(tmp_path / "pin.env"), str(tmp_path / "ci.yml"), str(tmp_path / "Dockerfile")],
        capture_output=True, text=True, env=env,
    )


@pytest.mark.parametrize("ci_line,local,df_line,ok", [
    ('UV_VERSION: "0.5.9"', "0.5.9", "ARG UV_VERSION=0.5.9", True),
    ("UV_VERSION: 0.5.9", "0.5.9", "ARG UV_VERSION=0.5.9", True),
    ('UV_VERSION: "0.5.10"', "0.5.9", "ARG UV_VERSION=0.5.9", False),           # CI drifted from the pin
    ('UV_VERSION: "0.5.9"', "0.13.8", "ARG UV_VERSION=0.5.9", False),           # local uv drifted
    ('UV_VERSION: "0.5.9"', None, "ARG UV_VERSION=0.5.9", False),               # no uv at all
    ('UV_VERSION: "0.5.9" # pinned', "0.5.9", "ARG UV_VERSION=0.5.9", False),   # unparsable CI line fails closed
    ("OTHER: 1", "0.5.9", "ARG UV_VERSION=0.5.9", False),                       # CI key removed
    ('UV_VERSION: "0.5.9"', "0.5.9", "ARG UV_VERSION=0.5.8", False),            # Dockerfile drifted from the pin
    ('UV_VERSION: "0.5.9"', "0.5.9", "ARG OTHER=0.5.9", False),                 # Dockerfile ARG removed
    ('UV_VERSION: "0.5.9"', "0.5.9", "ARG UV_VERSION=0.5.9 # pinned", False),   # unparsable Dockerfile line fails closed
    ('UV_VERSION: "0.5.9"', "0.5.9", "ARG UV_VERSION=0.5.9\nARG UV_VERSION=0.5.9", False),  # duplicate ARG fails closed
    ('UV_VERSION: "0.5.9"', "0.5.9", 'ARG UV_VERSION="0.5.9"', False),          # quoted Dockerfile ARG fails closed
])
def test_uv_pin_check(tmp_path, ci_line, local, df_line, ok):
    r = run_pin(tmp_path, "0.5.9", ci_line, local, df_line)
    assert (r.returncode == 0) == ok, r.stderr


def test_uv_pin_check_requires_a_pin(tmp_path):
    r = run_pin(tmp_path, "", 'UV_VERSION: "0.5.9"', "0.5.9")
    assert r.returncode != 0 and "must set UV_PIN" in r.stderr


def test_a_name_in_a_path_is_masked_in_every_printed_hit(repo, capsys, monkeypatch):
    monkeypatch.setenv("ONMYSAYSO_PRIVACY_NAMES", "Zed")
    repo.commit({"docs/zed-notes.md": f"{LAN}8\n".encode(), "clips/zed.wav": b"RIFF"})
    assert ps.main([]) == 1
    out = capsys.readouterr().out
    assert "zed" not in out.lower().replace("<name>", "") and "<name>" in out, out


def test_a_decomposed_name_in_a_path_is_masked(repo, capsys, monkeypatch):
    monkeypatch.setenv("ONMYSAYSO_PRIVACY_NAMES", "José")
    repo.commit({"docs/Jose\u0301.md": f"{LAN}8\n".encode()})
    assert ps.main([]) == 1
    out = capsys.readouterr().out
    assert "<name>" in out and "Jos" not in out, out


def test_audio_is_recognised_by_content_so_a_renamed_recording_is_caught(repo, capsys):
    repo.commit({"notes/clip.dat": WAV, "ok/a.wav": WAV, "x/song": b"ID3\x03\x00" + b"\0" * 20, "y/z.bin": b"OggS" + b"\0" * 20,
                 "m.q": b"\xff\xfb\x90\x00" + b"\0" * 20, "v/clip": b"\0\0\0\x18ftypM4A " + b"\0" * 20})
    assert ps.main([]) == 1
    out = capsys.readouterr().out
    for p in ("notes/clip.dat", "x/song", "y/z.bin", "m.q", "v/clip"):
        assert f"{p}: audio" in out, out


def test_an_allowlisted_clip_is_pinned_by_its_sha256(repo, capsys):
    repo.commit({"ok/a.wav": WAV + b"swapped for a real recording"})
    assert ps.main([]) == 1
    assert "no longer matches its recorded sha256" in capsys.readouterr().out


def test_a_tracked_binary_the_scan_cannot_read_fails_unless_it_is_listed_by_hash(repo, capsys):
    blob = b"PK\x03\x04" + b"\0" * 40
    repo.commit({"ok/a.wav": WAV, "data.zip": blob})
    assert ps.main([]) == 1
    assert "data.zip: binary" in capsys.readouterr().out
    (repo.root / "checks" / "al.toml").write_text((repo.root / "checks" / "al.toml").read_text()
                                                    + f'\n[[binary]]\npath = "data.zip"\nsha256 = "{hashlib.sha256(blob).hexdigest()}"\nreason = "fixture"\n')
    assert ps.main([]) == 0
    (repo.root / "data.zip").write_bytes(blob + b"x")
    assert ps.main([]) == 1                                                   # the listed hash no longer matches


@pytest.mark.parametrize("bad", [
    '[[audio]]\npath = ["a.wav"]\nsource = "s"\nsynthetic = false\n[audio.sha256]\n"a.wav" = "' + "0" * 64 + '"\n',
    '[[audio]]\npath = ["*.wav"]\nsource = "s"\nsynthetic = true\n[audio.sha256]\n"*.wav" = "' + "0" * 64 + '"\n',
    '[[audio]]\npath = ["a.wav"]\nsource = "s"\nsynthetic = true\n',
    '[[binary]]\npath = "a.zip"\nreason = "r"\n',
])
def test_the_allowlist_refuses_unpinned_human_or_globbed_entries(tmp_path, bad):
    f = tmp_path / "al.toml"
    f.write_text(bad)
    with pytest.raises(SystemExit):
        ps.load_allowlist(f)


def test_names_are_matched_in_identifiers_plurals_and_unicode_variants():
    rx = ps.name_regex(["wren"])
    for text in ("wrenPrefs = {}", "RobinWren", "the Wrens", "Wren's tablet", "WREN", "wren_voice", "ｗｒｅｎ", "wr\u200ben"):
        assert [h.kind for h in ps.scan_line("f.py", 1, text, rx, {"hosts": [], "allow": []})] == ["name"], text
    for text in ("swren", "wrench", "awren"):
        assert ps.scan_line("f.py", 1, text, rx, {"hosts": [], "allow": []}) == [], text


def test_the_names_of_every_source_are_combined(tmp_path):
    f = tmp_path / ".privacy-names"
    f.write_text("alpha\n")
    got = ps.load_names({"ONMYSAYSO_PRIVACY_NAMES": "beta, gamma"}, names_file=f)
    assert got == ["alpha", "beta", "gamma"]


def test_a_zero_padded_lan_address_is_still_a_lan_address():
    assert kinds("a.py", "10.11." + "012.050") == ["lan-ip"] and kinds("a.py", "10.11." + "012.5") == ["lan-ip"]   # built from parts: this file is scanned too


def test_every_allowlisted_clip_lies_under_the_dirs_forbidden_files_allows():
    """The two allowlists must not drift apart (a clip allowed by one and refused by the other fails the gate for no clear reason)."""
    from checks.forbidden_files import AUDIO_ALLOWED_DIRS
    for e in ps.load_allowlist(ps.ROOT / "checks" / "privacy_allowlist.toml")["audio"]:
        for q in ([e["path"]] if isinstance(e["path"], str) else e["path"]):
            assert q.startswith(AUDIO_ALLOWED_DIRS), q


def test_a_name_inside_a_camelcase_path_is_masked_in_the_printed_hits(repo, capsys, monkeypatch):
    monkeypatch.setenv("ONMYSAYSO_PRIVACY_NAMES", "wren")
    repo.commit({"notes/wrenPrefs.md": b"ok\n", "ok/a.wav": WAV})
    assert ps.main([]) == 1
    out = capsys.readouterr().out
    assert "wren" not in out.lower() and "<name>" in out


def test_text_that_looks_like_an_audio_header_or_utf16_is_not_taken_for_audio(repo, capsys):
    repo.commit({"ok/a.wav": WAV, "id3.txt": b"ID3 tags are described here\n", "form.txt": b"FORM submission notes\n",
                 "u16.txt": "plain words\n".encode("utf-16"), "snd.txt": b".snd file format\n"})
    assert ps.main([]) == 0, capsys.readouterr().out


def test_real_signatures_are_still_audio():
    assert ps.sniff_audio(b"ID3\x03\x00\x00\x00\x00\x00\x10" + b"\0" * 8)
    assert ps.sniff_audio(b"FORM\0\0\0\x20AIFF" + b"\0" * 8)
    assert ps.sniff_audio(b".snd\x00\x00\x00\x18" + b"\0" * 8)
    assert ps.sniff_audio(b"\0\0\0\x18ftypM4A " + b"\0" * 8)
    assert not ps.sniff_audio(b"\0\0\0\x18ftypheic" + b"\0" * 8)          # an image brand
    assert ps.sniff_audio(b"\xff\xfb\x90\x00" + b"\0" * 12) and not ps.sniff_audio(b"\xff\xfe\x70\x00" + b"\0" * 12)


def test_audio_hidden_in_text_as_a_data_uri_or_base64_is_flagged(repo, capsys):
    import base64
    b64 = base64.b64encode(WAV + b"\0" * 64).decode()
    repo.commit({"ok/a.wav": WAV, "a.html": ('<audio src="data:' + "audio/wav" + f';base64,{b64}">').encode(), "b.txt": f"blob = {b64}\n".encode()})
    assert ps.main([]) == 1
    out = capsys.readouterr().out
    assert "a.html: audio" in out and "b.txt: audio" in out


def test_a_nul_free_opaque_blob_is_binary_and_needs_an_entry(repo, capsys):
    blob = bytes(range(1, 256)) * 4                       # no NUL, many control bytes
    repo.commit({"ok/a.wav": WAV, "opaque.dat": blob})
    assert ps.main([]) == 1
    assert "opaque.dat: binary" in capsys.readouterr().out
    assert ps.decode(blob) is None and ps.decode("Jos\xe9 caf\xe9".encode("cp1252")) == "Jos\xe9 caf\xe9"


def test_utf16_bom_is_text_only_when_it_decodes_cleanly(repo, capsys):
    assert ps.decode(b"\xff\xfe" + b"\x00\xd8\x41\x00" * 4) is None            # unpaired surrogate
    assert ps.decode(b"\xff\xfe" + bytes(range(1, 255))) is None                  # odd noise behind a BOM
    repo.commit({"ok/a.wav": WAV, "b.dat": b"\xff\xfe" + WAV * 3})
    assert ps.main([]) == 1 and "b.dat: " in capsys.readouterr().out


def test_binary_data_appended_after_a_long_text_head_is_still_binary(repo, capsys):
    repo.commit({"ok/a.wav": WAV, "p.txt": b"x" * 70000 + WAV + b"\0" * 100})
    assert ps.main([]) == 1 and "p.txt: " in capsys.readouterr().out


def test_ordinary_images_fonts_and_pdfs_pass_but_not_with_audio_inside(repo, capsys):
    repo.commit({"ok/a.wav": WAV, "i.png": PNG, "d.pdf": b"%PDF-1.7\n\0\xff" * 20 + b"\n%%EOF\n", "p.jpg": b"\xff\xd8\xff\xe0\0\1\2\xff\xd9",
                 "g.gif": b"GIF89a\0\1\2\x3b"})
    assert ps.main([]) == 0, capsys.readouterr().out
    repo.commit({"j.png": PNG + WAV, "k.jpg": b"\xff\xd8\xff\xe0" + b"\0" * 20 + b"OggS" + b"\0" * 20 + b"\xff\xd9", "l.woff": b"wOFF" + b"\0" * 30})
    assert ps.main([]) == 1
    out = capsys.readouterr().out
    assert "j.png: binary" in out and "k.jpg: binary" in out and "l.woff: binary" in out


def test_base64_audio_after_many_runs_and_urlsafe_is_found():
    import base64
    run = "A" * 60 + " "
    blob = base64.urlsafe_b64encode(WAV + b"\xfb\xff" * 40).decode()
    assert ps.embedded_audio(run * 300 + blob)


def test_acronym_then_capitalised_word_is_a_name_match():
    assert [h.kind for h in ps.scan_line("f.py", 1, "WRENVoice", ps.name_regex(["wren"]), {"hosts": [], "allow": []})] == ["name"]


def test_the_ci_opt_out_is_exactly_one(repo, capsys, monkeypatch):
    repo.commit({"ok/a.wav": WAV})
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    for v in ("0", "false", ""):
        monkeypatch.setenv("ONMYSAYSO_PRIVACY_NAMES_OPTIONAL", v)
        assert ps.main([]) == 1, v


def test_text_that_starts_like_a_weak_audio_signature_is_text(repo, capsys):
    repo.commit({"ok/a.wav": WAV, "a.txt": b"caffeine notes\n", "b.txt": b"OggS tags are described\n", "c.txt": b"fLaC is a codec\n",
                 "d.txt": b"MThd header\n", "e.txt": b"#!AMR-style comment\n"})
    assert ps.main([]) == 0, capsys.readouterr().out
    assert ps.sniff_audio(b"caff\x00\x01" + b"\0" * 10) and ps.sniff_audio(b"OggS\0\x02" + b"\0" * 10) and ps.sniff_audio(b"fLaC\0" + b"\0" * 10)
    assert ps.sniff_audio(b"\xff\xf1\x50\x80" + b"\0" * 12)                                            # ADTS AAC


def test_wrapped_prefixed_base64_audio_is_found_and_a_bare_data_uri_word_is_not_a_hit():
    import base64
    b64 = base64.b64encode(WAV + b"\0" * 60).decode()
    wrapped = "\n".join(b64[i:i + 20] for i in range(0, len(b64), 20))
    assert ps.embedded_audio(wrapped) and ps.embedded_audio("clip-" + b64) and ps.embedded_audio("x\n" + "q" * 7 + b64)
    assert not ps.embedded_audio("the data:audio/ prefix is explained here")


def test_a_non_utf8_file_name_does_not_crash_the_scan(repo, capsys):
    """The file system may refuse such a name (macOS), so it is put straight into the index and scanned from the commit."""
    repo.commit({"ok/a.wav": WAV})
    blob = subprocess.run(["git", "-C", str(repo.root), "hash-object", "-w", "--stdin"], input=b"fine\n", capture_output=True, check=True).stdout.strip()
    subprocess.run(["git", "-C", str(repo.root), "update-index", "--add", "--cacheinfo", f"100644,{blob.decode()},bad\xe9name.txt".encode("latin-1").decode("utf-8", "surrogateescape")],
                   check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo.root), "commit", "-qm", "y"], check=True, capture_output=True)
    assert ps.main(["--rev", "HEAD"]) == 0, capsys.readouterr().out


@pytest.mark.parametrize("ext", ["wav", "flac", "ogg", "mp3", "m4a", "opus", "aac", "aiff", "WAV", "mp4", "webm", "snd", "avi", "mkv", "ac3"])
def test_forbidden_files_refuses_each_audio_extension(ext):
    from checks.forbidden_files import AUDIO
    assert AUDIO.search(f"x/y.{ext}")


@pytest.mark.parametrize("name,blob", [
    ("png-trailing.png", PNG + b"trailing bytes"),
    ("png-badcrc.png", PNG[:-1] + b"\x00"),
    ("png-truncated.png", PNG[:-4]),
    ("jpg-trailing.jpg", b"\xff\xd8\xff\xe0\0\1\xff\xd9junk"),
    ("jpg-noeoi.jpg", b"\xff\xd8\xff\xe0\0\1\2"),
    ("gif-trailing.gif", b"GIF89a\0\1\x3bjunk"),
    ("pdf-trailing.pdf", b"%PDF-1.7\n\0\n%%EOF\nTRAILING\0"),
    ("pdf-noeof.pdf", b"%PDF-1.7\n\0\xff"),
])
def test_a_malformed_or_padded_container_needs_an_entry(repo, capsys, name, blob):
    repo.commit({"ok/a.wav": WAV, name: blob})
    assert ps.main([]) == 1 and f"{name}: binary" in capsys.readouterr().out


def test_base64_audio_alone_on_a_line_after_a_long_line_and_without_digits_is_found():
    import base64
    b64 = base64.b64encode(WAV + b"\0" * 60).decode()
    assert ps.embedded_audio("x" * 70 + "\n" + b64)
    assert ps.embedded_audio("y" * 20 + "\n" + base64.b64encode(WAV).decode()[:26])   # no digit, + or / in its first characters


def test_a_wave_file_with_another_first_chunk_inside_a_container_is_found(repo, capsys):
    repo.commit({"ok/a.wav": WAV, "j.png": PNG[:-12] + b"RIFF\0\0\0\0WAVELIST" + PNG[-12:]})
    assert ps.main([]) == 1


def test_a_name_glued_to_letters_in_a_file_name_is_masked_in_the_printed_hit(repo, capsys, monkeypatch):
    monkeypatch.setenv("ONMYSAYSO_PRIVACY_NAMES", "wren")
    repo.commit({"ok/a.wav": WAV, "wrenmac.wav": b"RIFF"})
    assert ps.main([]) == 1
    out = capsys.readouterr().out
    assert "wren" not in out.lower() and "<name>mac.wav" in out


def test_when_one_name_is_a_prefix_of_another_the_longer_one_is_masked_whole(repo, capsys, monkeypatch):
    monkeypatch.setenv("ONMYSAYSO_PRIVACY_NAMES", "wr\nwren")
    repo.commit({"ok/a.wav": WAV, "wrenmac.wav": b"RIFF"})
    assert ps.main([]) == 1
    out = capsys.readouterr().out
    assert "en" not in out.split("<name>")[1].split(".wav")[0] and "<name>mac.wav" in out


def test_a_bom_or_zero_width_only_name_line_is_skipped_not_an_empty_name():
    assert ps.parse_names("\ufeff# comment\nwren\n\u200b\n \u2060 , wren2") == ["wren", "wren2"]
    rx = ps.name_regex(ps.parse_names("\u200b\nwren"))
    assert ps.scan_line("f.py", 1, "an ordinary line", rx, {"hosts": [], "allow": []}) == []


def test_a_file_that_is_exactly_a_bare_signature_does_not_crash_the_sniffer():
    for sig in (b"OggS", b"fLaC", b"caff", b"MThd", b"RIFF", b"ID3", b".snd", b"#!AMR", b"\xff"):
        assert ps.sniff_audio(sig) in (True, False)


def test_embedded_audio_flags_data_uri_with_unknown_audio_subtype():
    uri = "data:" + "audio/x-custom-format;base64,AAAA"
    assert ps.embedded_audio(f"src = '{uri}'") is True
