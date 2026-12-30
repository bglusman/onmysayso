"""Tests for the ``onmysayso-books`` CLI: inspect, make, and where."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from books_fakes import FakeSynthesizer, make_epub3

from onmysayso_books import books_cli as cli


def test_cli_inspect_text_and_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    epub = make_epub3(tmp_path / "book.epub")
    assert cli.main(["inspect", str(epub)]) == 0
    out = capsys.readouterr().out
    assert "The Harbor Bell" in out and "A. Lantern" in out and "hours" in out

    assert cli.main(["inspect", str(epub), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["title"] == "The Harbor Bell"
    assert data["has_cover"] is True
    assert len(data["chapters"]) == 2


def test_cli_make_and_where_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    epub = make_epub3(tmp_path / "book.epub")
    out_dir = tmp_path / "library"
    pron = tmp_path / "pron.txt"
    pron.write_text("harbor = HAR bor\n")

    synth = FakeSynthesizer()
    monkeypatch.setattr("onmysayso_books.speak.WyomingSynthesizer", lambda *a, **kw: synth)
    monkeypatch.setattr("shutil.which", lambda _name: None)

    rc = cli.main([
        "make", str(epub),
        "--out", str(out_dir),
        "--tts-host", "127.0.0.1",
        "--tts-port", "10200",
        "--pronunciation", str(pron),
        "--chapters", "1-2",
    ])
    assert rc == 0
    make_out = capsys.readouterr().out
    assert "Synthesized" in make_out and "ffmpeg was not found" in make_out
    assert any("HAR bor" in call for call in synth.calls)

    book_dir = out_dir / "A. Lantern" / "The Harbor Bell"
    assert (os.stat(book_dir).st_mode & 0o777) == 0o700
    assert (os.stat(book_dir / "metadata.json").st_mode & 0o777) == 0o600
    assert (book_dir / "map.jsonl").is_file()

    # where: phrase (with typo)
    assert cli.main(["where", str(book_dir), "--phrase", "harbr bell rang", "--json"]) == 0
    matches = json.loads(capsys.readouterr().out)
    assert len(matches) == 1
    sec = matches[0]["second"]

    # where: second -> sentence/chapter/percent
    assert cli.main(["where", str(book_dir), "--second", str(sec), "--json"]) == 0
    loc = json.loads(capsys.readouterr().out)
    assert loc["chapter_index"] == 1 and "harbor bell" in loc["text"].lower()

    # where: percent & chapter
    assert cli.main(["where", str(book_dir), "--percent", "50"]) == 0
    assert "Ch " in capsys.readouterr().out
    assert cli.main(["where", str(book_dir), "--chapter", "2"]) == 0
    assert "Ch 2:" in capsys.readouterr().out

    # where: missing phrase exits 1; missing file exits 2
    assert cli.main(["where", str(book_dir), "--phrase", "volcanic glacier"]) == 1
    assert cli.main(["where", str(tmp_path / "missing.jsonl"), "--second", "0"]) == 2


def test_cli_place_and_from_place_make_and_where(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from test_place import SECRET_MD5, SECRET_PW, _FakeTransport

    para_text = (
        "Sentence one begins here. Sentence two follows closely. Sentence three keeps going. "
        "Sentence four arrives next. Sentence five is the target. Sentence six finishes the watch."
    )
    epub = make_epub3(
        tmp_path / "book.epub",
        chapters=[("c1", "ch1.xhtml", f"<h1>First Watch</h1><p>{para_text}</p>")],
    )
    s5_char = para_text.index("Sentence five") + 3
    transport = _FakeTransport()
    monkeypatch.setenv("BOOK_SYNC_PASS", SECRET_PW)
    monkeypatch.setattr(
        "onmysayso_books.books_cli.KoreaderSync",
        lambda server, user, pw, **kw: __import__("onmysayso_books.place", fromlist=["KoreaderSync"]).KoreaderSync(
            server, user, pw, transport=transport, **kw
        ),
    )

    base_args = ["--server", "http://127.0.0.1:8080/api/koreader", "--user", "reader", "--password-env", "BOOK_SYNC_PASS"]

    # place check
    assert cli.main(["place", "check", str(epub), *base_args, "--json"]) == 0
    check_out = capsys.readouterr().out
    assert SECRET_PW not in check_out and SECRET_MD5 not in check_out
    assert json.loads(check_out)["ok"] is True

    # place put -> place get
    assert cli.main(["place", "put", str(epub), *base_args, "--chapter", "1", "--paragraph", "1", "--char", str(s5_char), "--json"]) == 0
    put_data = json.loads(capsys.readouterr().out)
    assert put_data["written"] is True and put_data["progress"].startswith("/body/DocFragment[1]/")

    assert cli.main(["place", "get", str(epub), *base_args, "--json"]) == 0
    got_raw = capsys.readouterr().out
    assert SECRET_PW not in got_raw and SECRET_MD5 not in got_raw
    got = json.loads(got_raw)
    assert got["exact"] is True and got["chapter_index"] == 1 and got["paragraph"] == 1 and got["char"] == s5_char

    # place put with --before: KEEP when behind without --back; WRITE when behind with --back; ASK (exit 3) when server moved
    same_before = tmp_path / "same_before.json"
    same_before.write_text(json.dumps(got), encoding="utf-8")
    assert cli.main(["place", "put", str(epub), *base_args, "--chapter", "1", "--paragraph", "1", "--char", "0", "--before", str(same_before), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"action": "keep", "written": False}
    assert cli.main(["place", "put", str(epub), *base_args, "--chapter", "1", "--paragraph", "1", "--char", "0", "--before", str(same_before), "--back", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["written"] is True
    # Restore server place to s5_char for the rest of the test
    assert cli.main(["place", "put", str(epub), *base_args, "--chapter", "1", "--paragraph", "1", "--char", str(s5_char), "--json"]) == 0
    capsys.readouterr()

    before_file = tmp_path / "before.json"
    before_file.write_text(json.dumps({**got, "char": 0}), encoding="utf-8")
    assert cli.main(["place", "put", str(epub), *base_args, "--chapter", "1", "--paragraph", "1", "--char", str(s5_char + 5), "--before", str(before_file)]) == 3
    capsys.readouterr()

    # Build full map first so we can test `where --from-place`
    full_out = tmp_path / "full_lib"
    full_synth = FakeSynthesizer()
    monkeypatch.setattr("onmysayso_books.speak.WyomingSynthesizer", lambda *a, **kw: full_synth)
    monkeypatch.setattr("shutil.which", lambda _name: None)
    assert cli.main(["make", str(epub), "--out", str(full_out), "--tts-host", "127.0.0.1", "--tts-port", "10200"]) == 0
    capsys.readouterr()
    book_dir = full_out / "A. Lantern" / "The Harbor Bell"

    # where --from-place live (exact -> sentence five itself)
    assert cli.main(["where", str(book_dir), "--from-place", "--book", str(epub), *base_args, "--json"]) == 0
    w_exact = json.loads(capsys.readouterr().out)
    assert w_exact["exact"] is True and "Sentence five" in w_exact["text"]

    # place put --map --second at Sentence five start is 3 chars behind s5_char: kept without --back, written with --back
    assert cli.main(["place", "put", str(epub), *base_args, "--map", str(book_dir), "--second", str(w_exact["second"]), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"action": "keep", "written": False}
    assert cli.main(["place", "put", str(epub), *base_args, "--map", str(book_dir), "--second", str(w_exact["second"]), "--back", "--json"]) == 0
    map_put = json.loads(capsys.readouterr().out)
    assert map_put["written"] is True and map_put["chapter_index"] == 1 and map_put["paragraph"] == 1

    # where --from-place from JSON file with exact=False -> rewound a few sentences earlier, reports count & reason
    approx_file = tmp_path / "approx.json"
    approx_file.write_text(json.dumps({**got, "exact": False, "fallback_reason": "element path not found in chapter"}), encoding="utf-8")
    assert cli.main(["where", str(book_dir), "--from-place", str(approx_file), "--json"]) == 0
    w_approx = json.loads(capsys.readouterr().out)
    assert w_approx["exact"] is False and w_approx["second"] < w_exact["second"]
    assert w_approx["rewound_sentences"] == 3
    assert w_approx["fallback_reason"] == "element path not found in chapter"
    assert "Sentence two" in w_approx["text"]

    assert cli.main(["where", str(book_dir), "--from-place", str(approx_file)]) == 0
    w_approx_txt = capsys.readouterr().out
    assert "3 sentences earlier" in w_approx_txt and "element path not found in chapter" in w_approx_txt

    # make --from-place live (exact -> starts at Sentence five, skips 1..4)
    part_out = tmp_path / "part_lib"
    part_synth = FakeSynthesizer()
    monkeypatch.setattr("onmysayso_books.speak.WyomingSynthesizer", lambda *a, **kw: part_synth)
    assert cli.main([
        "make", str(epub), "--out", str(part_out), "--tts-host", "127.0.0.1", "--tts-port", "10200",
        "--from-place", *base_args, "--no-package",
    ]) == 0
    capsys.readouterr()
    assert part_synth.calls == ["Sentence five is the target.", "Sentence six finishes the watch."]

    # make --from-place approximate -> starts 3 sentences earlier (Sentence two) and reports count & reason
    approx_out = tmp_path / "approx_lib"
    approx_synth = FakeSynthesizer()
    monkeypatch.setattr("onmysayso_books.speak.WyomingSynthesizer", lambda *a, **kw: approx_synth)
    assert cli.main([
        "make", str(epub), "--out", str(approx_out), "--tts-host", "127.0.0.1", "--tts-port", "10200",
        "--from-place", str(approx_file), "--no-package",
    ]) == 0
    approx_make_out = capsys.readouterr().out
    assert "3 sentences earlier" in approx_make_out and "element path not found in chapter" in approx_make_out
    assert approx_synth.calls[0] == "Sentence two follows closely."

    # --from-place and --from-percent are mutually exclusive, even with --from-percent 0
    for pct_val in ("0", "25"):
        with pytest.raises(SystemExit) as exc_sys:
            cli.main([
                "make", str(epub), "--out", str(approx_out), "--tts-host", "127.0.0.1", "--tts-port", "10200",
                "--from-place", str(approx_file), "--from-percent", pct_val,
            ])
        assert exc_sys.value.code == 2
    capsys.readouterr()

    # Missing password env var fails cleanly (exit 2)
    monkeypatch.delenv("BOOK_SYNC_PASS")
    assert cli.main(["place", "check", *base_args]) == 2
    err = capsys.readouterr().err
    assert "BOOK_SYNC_PASS" in err and SECRET_PW not in err


def test_cli_place_put_always_reads_first_and_respects_back_and_force(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from test_place import SECRET_PW, _FakeTransport

    epub = make_epub3(tmp_path / "book.epub")
    monkeypatch.setenv("BOOK_SYNC_PASS", SECRET_PW)
    base_args = ["--server", "http://127.0.0.1:8080/api/koreader", "--user", "reader", "--password-env", "BOOK_SYNC_PASS"]

    # Both 404 (Booklore) and {} (official KOReader) count as "not known yet" -> read first, then write.
    for booklore_404 in (True, False):
        transport = _FakeTransport(booklore_404=booklore_404)
        monkeypatch.setattr(
            "onmysayso_books.books_cli.KoreaderSync",
            lambda server, user, pw, t=transport, **kw: __import__("onmysayso_books.place", fromlist=["KoreaderSync"]).KoreaderSync(
                server, user, pw, transport=t, **kw
            ),
        )
        assert cli.main(["place", "put", str(epub), *base_args, "--chapter", "2", "--paragraph", "1", "--char", "5", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["written"] is True
        assert [r[0] for r in transport.requests] == ["GET", "PUT"]

        # Without --before, a place further back is NOT written (GET only, no PUT)
        transport.requests.clear()
        assert cli.main(["place", "put", str(epub), *base_args, "--chapter", "1", "--paragraph", "1", "--char", "0", "--json"]) == 0
        assert json.loads(capsys.readouterr().out) == {"action": "keep", "written": False}
        assert [r[0] for r in transport.requests] == ["GET"]

        # With --back, moving backwards IS written
        transport.requests.clear()
        assert cli.main(["place", "put", str(epub), *base_args, "--chapter", "1", "--paragraph", "1", "--char", "0", "--back", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["written"] is True
        assert [r[0] for r in transport.requests] == ["GET", "PUT"]

        # Move forward again, then move back with --force (without --back)
        assert cli.main(["place", "put", str(epub), *base_args, "--chapter", "2", "--paragraph", "1", "--char", "5", "--json"]) == 0
        capsys.readouterr()
        transport.requests.clear()
        assert cli.main(["place", "put", str(epub), *base_args, "--chapter", "1", "--paragraph", "1", "--char", "0", "--force", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["written"] is True
        assert [r[0] for r in transport.requests] == ["GET", "PUT"]

        # Server moved since --before: refused (exit 3) without --force, written with --force
        before_file = tmp_path / f"before_{booklore_404}.json"
        before_file.write_text(json.dumps({"chapter_index": 2, "paragraph": 1, "char": 5}), encoding="utf-8")
        transport.requests.clear()
        assert cli.main([
            "place", "put", str(epub), *base_args, "--chapter", "2", "--paragraph", "1", "--char", "10",
            "--before", str(before_file), "--json",
        ]) == 3
        assert json.loads(capsys.readouterr().out) == {"action": "ask", "written": False}
        assert [r[0] for r in transport.requests] == ["GET"]

        transport.requests.clear()
        assert cli.main([
            "place", "put", str(epub), *base_args, "--chapter", "2", "--paragraph", "1", "--char", "10",
            "--before", str(before_file), "--force", "--json",
        ]) == 0
        assert json.loads(capsys.readouterr().out)["written"] is True
        assert [r[0] for r in transport.requests] == ["GET", "PUT"]

    # Help and README state that a move by another device is only noticed with --before
    with pytest.raises(SystemExit):
        cli.main(["place", "put", "--help"])
    help_text = capsys.readouterr().out
    assert "only noticed with --before" in help_text
    assert "--force" in help_text

    readme = " ".join((Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8").split())  # wherever its lines end
    assert "only noticed with `--before`" in readme
    assert "Positions count the characters of the file as written." in readme
    assert "KOReader may collapse white space" in readme


def test_cli_make_two_books_with_same_filename_never_share_work_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    epub_a = make_epub3(
        dir_a / "book.epub",
        title="Book Alpha",
        chapters=[("c1", "ch1.xhtml", "<p>Alpha one.</p>"), ("c2", "ch2.xhtml", "<p>Alpha two.</p>")],
    )
    epub_b = make_epub3(
        dir_b / "book.epub",
        title="Book Beta",
        chapters=[("c1", "ch1.xhtml", "<p>Beta one.</p>")],
    )
    out_dir = tmp_path / "library"
    monkeypatch.setattr("shutil.which", lambda _name: None)

    synth_a = FakeSynthesizer()
    monkeypatch.setattr("onmysayso_books.speak.WyomingSynthesizer", lambda *a, **kw: synth_a)
    assert cli.main(["make", str(epub_a), "--out", str(out_dir), "--tts-host", "127.0.0.1", "--tts-port", "10200", "--no-package"]) == 0
    capsys.readouterr()

    synth_b = FakeSynthesizer()
    monkeypatch.setattr("onmysayso_books.speak.WyomingSynthesizer", lambda *a, **kw: synth_b)
    assert cli.main(["make", str(epub_b), "--out", str(out_dir), "--tts-host", "127.0.0.1", "--tts-port", "10200", "--no-package"]) == 0
    capsys.readouterr()

    work_dirs = sorted(p for p in (out_dir / ".work").iterdir() if p.is_dir())
    assert len(work_dirs) == 2
    maps = [
        [json.loads(line)["text"] for line in (wd / "map.jsonl").read_text(encoding="utf-8").splitlines()]
        for wd in work_dirs
    ]
    assert sorted(maps) == [["Alpha one.", "Alpha two."], ["Beta one."]]


def test_cli_place_put_refuses_inexact_server_place_and_where_answers_no_sound_yet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from test_place import SECRET_PW, _FakeTransport

    epub = make_epub3(tmp_path / "book.epub")
    monkeypatch.setenv("BOOK_SYNC_PASS", SECRET_PW)
    transport = _FakeTransport(booklore_404=True)
    # Seed server with an XPointer that does not fit the book (guess from percentage).
    from onmysayso_books.place import partial_md5

    doc = partial_md5(epub)
    transport.store[doc] = {
        "document": doc,
        "progress": "/body/DocFragment[99]/body/p/text().0",
        "percentage": 0.25,
        "device": "reader-box",
        "device_id": "rb1",
        "timestamp": 1700000000,
    }
    monkeypatch.setattr(
        "onmysayso_books.books_cli.KoreaderSync",
        lambda server, user, pw, **kw: __import__("onmysayso_books.place", fromlist=["KoreaderSync"]).KoreaderSync(
            server, user, pw, transport=transport, **kw
        ),
    )
    base_args = ["--server", "http://127.0.0.1:8080/api/koreader", "--user", "reader", "--password-env", "BOOK_SYNC_PASS"]

    # Without --back or --force, refuses and explains it is a guess from percentage (no PUT sent).
    rc = cli.main(["place", "put", str(epub), *base_args, "--chapter", "2", "--paragraph", "1", "--char", "0"])
    assert rc == 3
    err = capsys.readouterr().err.lower()
    assert "percentage" in err or "guess" in err
    assert [r[0] for r in transport.requests] == ["GET"]

    # With --back, allowed.
    transport.requests.clear()
    rc2 = cli.main(["place", "put", str(epub), *base_args, "--chapter", "2", "--paragraph", "1", "--char", "0", "--back", "--json"])
    assert rc2 == 0
    assert json.loads(capsys.readouterr().out)["written"] is True
    assert [r[0] for r in transport.requests] == ["GET", "PUT"]

    # where --from-place for a chapter with no sound yet answers "no sound yet".
    out_dir = tmp_path / "lib"
    synth = FakeSynthesizer()
    monkeypatch.setattr("onmysayso_books.speak.WyomingSynthesizer", lambda *a, **kw: synth)
    monkeypatch.setattr("shutil.which", lambda _name: None)
    assert cli.main([
        "make", str(epub), "--out", str(out_dir), "--tts-host", "127.0.0.1", "--tts-port", "10200",
        "--chapters", "1", "--no-package",
    ]) == 0
    capsys.readouterr()
    work_dir = next((out_dir / ".work").iterdir())
    rc_w = cli.main(["where", str(work_dir), "--from-place", "--book", str(epub), *base_args])
    assert rc_w == 1
    out_w = capsys.readouterr().out.lower()
    assert "no sound yet" in out_w


def test_cli_make_detects_unwritable_out_folder_before_any_speech(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if os.geteuid() == 0:
        pytest.skip("root ignores directory write permissions")
    epub = make_epub3(tmp_path / "book.epub")
    ro_out = tmp_path / "readonly_out"
    ro_out.mkdir(mode=0o555)
    os.chmod(ro_out, 0o555)
    writable_work = tmp_path / "work"
    synth = FakeSynthesizer()
    monkeypatch.setattr("onmysayso_books.speak.WyomingSynthesizer", lambda *a, **kw: synth)
    try:
        rc = cli.main([
            "make", str(epub), "--out", str(ro_out), "--work", str(writable_work),
            "--tts-host", "127.0.0.1", "--tts-port", "10200",
        ])
        assert rc == 2
        err = capsys.readouterr().err.lower()
        assert "not writable" in err or "writable" in err
        assert synth.calls == []
    finally:
        os.chmod(ro_out, 0o755)


def test_cli_make_reports_missing_chapter_file_and_place_put_rejects_other_books_map(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import zipfile
    from test_place import SECRET_PW, _FakeTransport

    # 1. Missing chapter file in archive -> `make` warns clearly on stderr.
    ep_full = make_epub3(tmp_path / "full.epub")
    ep_missing = tmp_path / "missing_ch.epub"
    with zipfile.ZipFile(ep_full, "r") as zin, zipfile.ZipFile(ep_missing, "w") as zout:
        for info in zin.infolist():
            if info.filename != "OEBPS/text/ch2.xhtml":
                zout.writestr(info, zin.read(info.filename))

    monkeypatch.setattr("onmysayso_books.speak.WyomingSynthesizer", lambda *a, **kw: FakeSynthesizer())
    monkeypatch.setattr("shutil.which", lambda _name: None)
    rc = cli.main([
        "make", str(ep_missing), "--out", str(tmp_path / "out_miss"),
        "--tts-host", "127.0.0.1", "--tts-port", "10200", "--no-package",
    ])
    assert rc == 0
    captured = capsys.readouterr()
    assert "ch2.xhtml" in captured.err and "missing" in captured.err.lower()

    # 2. `place put --map` notices a map belonging to another book and refuses before any HTTP request.
    ep_other = make_epub3(
        tmp_path / "other.epub",
        title="Other Harbor",
        chapters=[
            ("c1", "ch1.xhtml", "<h1>Other One</h1><p>Completely different text in chapter one.</p>"),
            ("c2", "ch2.xhtml", "<h1>Other Two</h1><p>Completely different text in chapter two.</p>"),
        ],
    )
    out_a = tmp_path / "out_a"
    assert cli.main([
        "make", str(ep_full), "--out", str(out_a),
        "--tts-host", "127.0.0.1", "--tts-port", "10200", "--no-package",
    ]) == 0
    capsys.readouterr()
    map_of_full = next((out_a / ".work").iterdir()) / "map.jsonl"

    monkeypatch.setenv("BOOK_SYNC_PASS", SECRET_PW)
    transport = _FakeTransport(booklore_404=True)
    monkeypatch.setattr(
        "onmysayso_books.books_cli.KoreaderSync",
        lambda server, user, pw, **kw: __import__("onmysayso_books.place", fromlist=["KoreaderSync"]).KoreaderSync(
            server, user, pw, transport=transport, **kw
        ),
    )
    base_args = ["--server", "http://127.0.0.1:8080/api/koreader", "--user", "reader", "--password-env", "BOOK_SYNC_PASS"]

    rc_bad = cli.main(["place", "put", str(ep_other), *base_args, "--map", str(map_of_full), "--second", "0.5"])
    assert rc_bad == 2
    err_bad = capsys.readouterr().err.lower()
    assert "different book" in err_bad or "does not match" in err_bad
    assert transport.requests == []


def test_cli_make_chapters_1_then_2_reuses_own_files_and_foreign_refuses_before_speech(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    epub = make_epub3(
        tmp_path / "book.epub",
        chapters=[
            ("c1", "ch1.xhtml", "<p>First chapter line.</p>"),
            ("c2", "ch2.xhtml", "<p>Second chapter line.</p>"),
        ],
    )
    out_dir = tmp_path / "library"
    monkeypatch.setattr("shutil.which", lambda _name: None)

    synth1 = FakeSynthesizer()
    monkeypatch.setattr("onmysayso_books.speak.WyomingSynthesizer", lambda *a, **kw: synth1)
    assert cli.main([
        "make", str(epub), "--out", str(out_dir),
        "--tts-host", "127.0.0.1", "--tts-port", "10200", "--chapters", "1",
    ]) == 0
    capsys.readouterr()

    # Running --chapters 2 for the same book WITHOUT --overwrite must succeed and update the package.
    synth2 = FakeSynthesizer()
    monkeypatch.setattr("onmysayso_books.speak.WyomingSynthesizer", lambda *a, **kw: synth2)
    rc2 = cli.main([
        "make", str(epub), "--out", str(out_dir),
        "--tts-host", "127.0.0.1", "--tts-port", "10200", "--chapters", "2",
    ])
    assert rc2 == 0
    capsys.readouterr()
    book_dir = out_dir / "A. Lantern" / "The Harbor Bell"
    meta = json.loads((book_dir / "metadata.json").read_text(encoding="utf-8"))
    assert len(meta["chapters"]) == 2

    # Foreign files in Author/Title must be refused BEFORE any speech is made.
    foreign_out = tmp_path / "foreign_lib"
    foreign_book_dir = foreign_out / "A. Lantern" / "The Harbor Bell"
    foreign_book_dir.mkdir(parents=True)
    (foreign_book_dir / "metadata.json").write_text('{"owner": "other"}\n', encoding="utf-8")
    synth_foreign = FakeSynthesizer()
    monkeypatch.setattr("onmysayso_books.speak.WyomingSynthesizer", lambda *a, **kw: synth_foreign)
    rc_f = cli.main([
        "make", str(epub), "--out", str(foreign_out),
        "--tts-host", "127.0.0.1", "--tts-port", "10200",
    ])
    assert rc_f == 2
    assert synth_foreign.calls == []
    assert "overwrite" in capsys.readouterr().err.lower()

    # A different book targeting the same Author/Title must ALSO be refused before speech.
    other_epub = make_epub3(
        tmp_path / "other_same_title.epub",
        chapters=[("c1", "ch1.xhtml", "<p>Different book altogether.</p>")],
    )
    synth_other = FakeSynthesizer()
    monkeypatch.setattr("onmysayso_books.speak.WyomingSynthesizer", lambda *a, **kw: synth_other)
    rc_o = cli.main([
        "make", str(other_epub), "--out", str(out_dir),
        "--tts-host", "127.0.0.1", "--tts-port", "10200",
    ])
    assert rc_o == 2
    assert synth_other.calls == []
    capsys.readouterr()


def test_cli_where_percent_no_sound_and_inspect_skipped_and_opf_encoding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import zipfile

    epub = make_epub3(
        tmp_path / "book.epub",
        chapters=[
            ("toc", "toc.xhtml", "<p><a href='ch1.xhtml'>One</a></p><p><a href='ch2.xhtml'>Two</a></p>"),
            ("c1", "ch1.xhtml", "<section epub:type='cover'><p>Cover</p></section><p>Chapter one sentence.</p>"),
            ("c2", "ch2.xhtml", "<p>Chapter two sentence.</p>"),
        ],
        spine_attrs={"c2": {"linear": "no"}},
    )
    # 1. inspect lists skipped files AND skipped elements with reasons.
    assert cli.main(["inspect", str(epub)]) == 0
    txt = capsys.readouterr().out
    assert "SKIP (links)" in txt and "SKIP (non-linear)" in txt and "cover" in txt
    assert cli.main(["inspect", str(epub), "--json"]) == 0
    j = json.loads(capsys.readouterr().out)
    assert j["chapters"][0]["skip_reason"] == "links"
    assert "cover" in j["chapters"][1]["skipped_parts"]
    assert j["chapters"][2]["skip_reason"] == "non-linear"

    # 2. where --percent for a place with no sound says so.
    epub2 = make_epub3(tmp_path / "two.epub")
    out2 = tmp_path / "out2"
    monkeypatch.setattr("onmysayso_books.speak.WyomingSynthesizer", lambda *a, **kw: FakeSynthesizer())
    monkeypatch.setattr("shutil.which", lambda _name: None)
    assert cli.main([
        "make", str(epub2), "--out", str(out2), "--tts-host", "127.0.0.1", "--tts-port", "10200",
        "--chapters", "1", "--no-package",
    ]) == 0
    capsys.readouterr()
    work2 = next((out2 / ".work").iterdir())
    assert cli.main(["where", str(work2), "--percent", "90"]) == 1
    assert "no sound" in capsys.readouterr().out.lower()
    assert cli.main(["where", str(work2), "--percent", "90", "--json"]) == 1
    assert json.loads(capsys.readouterr().out) == {"found": False, "reason": "no sound yet"}

    # 3. Unknown OPF encoding in CLI -> one sentence, exit 2, no traceback.
    bad_opf = tmp_path / "bad_opf.epub"
    with zipfile.ZipFile(epub2, "r") as zin, zipfile.ZipFile(bad_opf, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "OEBPS/content.opf":
                data = data.replace(b'encoding="utf-8"', b'encoding="undefined"')
            zout.writestr(info, data)
    assert cli.main(["inspect", str(bad_opf)]) == 2
    err = capsys.readouterr().err.strip()
    assert "encoding" in err.lower() and "\n" not in err and "traceback" not in err.lower()


def test_cli_make_prints_one_line_per_skipped_file_with_reason(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    epub = make_epub3(
        tmp_path / "skipped.epub",
        chapters=[
            ("toc", "toc.xhtml", "<p><a href='ch1.xhtml'>One</a></p>"),
            ("c1", "ch1.xhtml", "<p>Main story sentence.</p>"),
            ("bonus", "bonus.xhtml", "<p>Bonus extra chapter.</p>"),
        ],
        spine_attrs={"bonus": {"linear": "no"}},
    )
    monkeypatch.setattr("onmysayso_books.speak.WyomingSynthesizer", lambda *a, **kw: FakeSynthesizer())
    monkeypatch.setattr("shutil.which", lambda _name: None)
    assert cli.main([
        "make", str(epub), "--out", str(tmp_path / "out"),
        "--tts-host", "127.0.0.1", "--tts-port", "10200", "--no-package",
    ]) == 0
    out_lines = capsys.readouterr().out.splitlines()
    skip_lines = [line for line in out_lines if "SKIP (" in line]
    assert len(skip_lines) == 2
    assert "SKIP (links)" in skip_lines[0] and "Title for toc" in skip_lines[0]
    assert "SKIP (non-linear)" in skip_lines[1] and "Title for bonus" in skip_lines[1]
