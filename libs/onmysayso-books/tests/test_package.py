"""Tests for onmysayso_books.package: Audiobookshelf layout, WAV fallback, and ffmpeg M4B path."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import stat
from pathlib import Path

import pytest
from books_fakes import FakeSynthesizer, make_epub3

from onmysayso_books.epub import read_epub
from onmysayso_books.package import PackageError, build_ffmetadata, package_book, sanitize_name
from onmysayso_books.speak import synthesize_book_async


def _mode(path: Path) -> int:
    return os.stat(path).st_mode & 0o777


def test_sanitize_name_blocks_traversal_and_unsafe_chars() -> None:
    assert sanitize_name("../../evil/path:name*", "Fallback") == "evil path name"
    assert sanitize_name("...", "Untitled") == "Untitled"
    assert sanitize_name("", "Unknown Author") == "Unknown Author"


def test_package_without_ffmpeg_writes_wav_layout_metadata_and_cover(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda _name: None)
    epub = make_epub3(tmp_path / "book.epub", title="Harbor: Tales?", author="A/Lantern")
    book = read_epub(epub)
    work = tmp_path / "work"
    res = asyncio.run(synthesize_book_async(book, work, FakeSynthesizer()))

    pkg = package_book(book, res.chapters, tmp_path / "out", map_path=res.map_path)
    assert pkg.format == "wav"
    assert "ffmpeg was not found" in pkg.message
    assert pkg.book_dir == tmp_path / "out" / "A Lantern" / "Harbor Tales"
    assert _mode(pkg.book_dir) == 0o700
    assert len(pkg.audio_files) == 2
    for f in (*pkg.audio_files, pkg.metadata_path, pkg.cover_path, pkg.map_path):
        assert f is not None and f.is_file()
        assert _mode(f) == 0o600

    meta = json.loads(pkg.metadata_path.read_text(encoding="utf-8"))
    assert meta["title"] == "Harbor: Tales?"
    assert meta["authors"] == ["A/Lantern"]
    assert len(meta["chapters"]) == 2
    assert meta["chapters"][0]["start"] == 0.0
    assert meta["chapters"][1]["start"] == pytest.approx(res.chapters[0].duration_s, abs=0.002)


def test_package_with_ffmpeg_builds_m4b_with_chapters_and_cover(tmp_path: Path) -> None:
    epub = make_epub3(tmp_path / "book.epub", title="Bell = Ring #1", author="A. Lantern")
    book = read_epub(epub)
    work = tmp_path / "work"
    res = asyncio.run(synthesize_book_async(book, work, FakeSynthesizer()))

    args_log = tmp_path / "ffmpeg_args.json"
    ffmeta_copy = tmp_path / "ffmeta_seen.txt"
    fake_ffmpeg = tmp_path / "fake_ffmpeg"
    fake_ffmpeg.write_text(
        "#!/usr/bin/env python3\n"
        "import json, pathlib, sys\n"
        f"pathlib.Path({str(args_log)!r}).write_text(json.dumps(sys.argv[1:]))\n"
        "args = sys.argv[1:]\n"
        "if not args:\n"
        "    print('missing arguments', file=sys.stderr); raise SystemExit(1)\n"
        "out_path = pathlib.Path(args[-1])\n"
        "last_i = -1\n"
        "inputs = []\n"
        "for idx, tok in enumerate(args[:-1]):\n"
        "    if tok == '-i':\n"
        "        inp = pathlib.Path(args[idx + 1])\n"
        "        if not inp.is_file():\n"
        "            print(f'No such file or directory: {inp}', file=sys.stderr); raise SystemExit(1)\n"
        "        inputs.append(inp)\n"
        "        last_i = idx + 1\n"
        "out_opts = args[last_i + 1:-1]\n"
        "out_fmt = None\n"
        "for idx, tok in enumerate(out_opts):\n"
        "    if tok == '-f' and idx + 1 < len(out_opts):\n"
        "        out_fmt = out_opts[idx + 1]\n"
        "if out_path.suffix.lower() not in {'.m4b', '.mp4', '.m4a', '.wav'} and out_fmt not in {'mp4', 'ipod'}:\n"
        "    print(f'Unable to find a suitable output format for {out_path}', file=sys.stderr)\n"
        "    raise SystemExit(1)\n"
        f"pathlib.Path({str(ffmeta_copy)!r}).write_text(inputs[1].read_text())\n"
        "out_path.write_bytes(b'FAKE_M4B')\n"
    )
    fake_ffmpeg.chmod(fake_ffmpeg.stat().st_mode | stat.S_IEXEC)

    pkg = package_book(book, res.chapters, tmp_path / "out", map_path=res.map_path, ffmpeg=str(fake_ffmpeg))
    assert pkg.format == "m4b"
    assert len(pkg.audio_files) == 1
    assert pkg.audio_files[0].suffix == ".m4b"
    assert _mode(pkg.audio_files[0]) == 0o600

    argv = json.loads(args_log.read_text())
    assert "-map_chapters" in argv and "attached_pic" in argv
    assert argv[-3:-1] == ["-f", "mp4"]
    ffmeta = ffmeta_copy.read_text()
    assert ";FFMETADATA1" in ffmeta
    assert r"title=Bell \= Ring \#1" in ffmeta
    assert "[CHAPTER]" in ffmeta and "Title for c1" in ffmeta and "Title for c2" in ffmeta
    assert build_ffmetadata(book, res.chapters).startswith(";FFMETADATA1\n")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_package_with_real_ffmpeg_builds_m4b(tmp_path: Path) -> None:
    epub = make_epub3(tmp_path / "book.epub", title="Real M4B Test", author="A. Lantern")
    book = read_epub(epub)
    res = asyncio.run(synthesize_book_async(book, tmp_path / "work", FakeSynthesizer()))

    pkg = package_book(book, res.chapters, tmp_path / "out", map_path=res.map_path, ffmpeg=shutil.which("ffmpeg"))
    assert pkg.format == "m4b"
    m4b = pkg.audio_files[0]
    assert m4b.is_file() and m4b.suffix == ".m4b"
    header = m4b.read_bytes()[:16]
    assert b"ftyp" in header


def test_package_ffmpeg_failure_leaves_no_partial_m4b(tmp_path: Path) -> None:
    epub = make_epub3(tmp_path / "book.epub")
    book = read_epub(epub)
    res = asyncio.run(synthesize_book_async(book, tmp_path / "work", FakeSynthesizer()))

    bad_ffmpeg = tmp_path / "bad_ffmpeg"
    bad_ffmpeg.write_text(
        "#!/usr/bin/env python3\n"
        "import pathlib, sys\n"
        "pathlib.Path(sys.argv[-1]).write_bytes(b'PARTIAL')\n"
        "print('boom', file=sys.stderr)\n"
        "raise SystemExit(1)\n"
    )
    bad_ffmpeg.chmod(0o755)

    with pytest.raises(PackageError, match="boom"):
        package_book(book, res.chapters, tmp_path / "out", ffmpeg=str(bad_ffmpeg))
    assert list((tmp_path / "out").rglob("*.m4b*")) == []


def test_package_does_not_chmod_existing_folder_and_refuses_to_overwrite_existing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("shutil.which", lambda _name: None)
    epub = make_epub3(tmp_path / "book.epub", title="Harbor Bell", author="A. Lantern")
    book = read_epub(epub)
    res = asyncio.run(synthesize_book_async(book, tmp_path / "work", FakeSynthesizer()))

    out_root = tmp_path / "existing_out"
    out_root.mkdir(mode=0o755)
    os.chmod(out_root, 0o755)
    author_dir = out_root / "A. Lantern"
    author_dir.mkdir(mode=0o755)
    os.chmod(author_dir, 0o755)

    # First package into existing 0o755 root & author folder: must NOT change their mode.
    pkg = package_book(book, res.chapters, out_root, map_path=res.map_path)
    assert _mode(out_root) == 0o755
    assert _mode(author_dir) == 0o755
    assert _mode(pkg.book_dir) == 0o700  # newly created book_dir is private

    # Existing files of somebody else in Author/Title must never be replaced unless overwrite=True.
    other_root = tmp_path / "other_out"
    other_book_dir = other_root / "A. Lantern" / "Harbor Bell"
    other_book_dir.mkdir(parents=True, mode=0o755)
    os.chmod(other_book_dir, 0o755)
    foreign_meta = other_book_dir / "metadata.json"
    foreign_meta.write_text('{"owner": "someone else"}\n', encoding="utf-8")
    foreign_cover = other_book_dir / "cover.png"
    foreign_cover.write_bytes(b"FOREIGN_COVER")

    with pytest.raises(PackageError, match="already exist|overwrite"):
        package_book(book, res.chapters, other_root, map_path=res.map_path)
    assert foreign_meta.read_text(encoding="utf-8") == '{"owner": "someone else"}\n'
    assert foreign_cover.read_bytes() == b"FOREIGN_COVER"
    assert _mode(other_book_dir) == 0o755

    # Explicit overwrite=True allows replacing them.
    pkg2 = package_book(book, res.chapters, other_root, map_path=res.map_path, overwrite=True)
    assert pkg2.metadata_path.read_text(encoding="utf-8") != '{"owner": "someone else"}\n'
    assert _mode(other_book_dir) == 0o755


def test_unfinished_chapter_never_shifts_packaged_audiobook_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from onmysayso_books.speak import SpeakOptions, speak_sentence_async
    from onmysayso_books.where import load_map

    monkeypatch.setattr("shutil.which", lambda _name: None)
    epub = make_epub3(
        tmp_path / "book.epub",
        chapters=[
            ("c1", "ch1.xhtml", "<p>Chapter one first line. Chapter one second line. Chapter one third line.</p>"),
            ("c2", "ch2.xhtml", "<p>Chapter two first line. Chapter two second line.</p>"),
        ],
    )
    book = read_epub(epub)

    # Scenario 1: two sentences of chapter 1 read live, then synthesize + package --chapters 2.
    work1 = tmp_path / "work_live"
    synth1 = FakeSynthesizer(samples_per_char=240, chunk_samples=240)
    asyncio.run(speak_sentence_async(book, 1, 0, work1, synth1))
    asyncio.run(speak_sentence_async(book, 1, 1, work1, synth1))
    res1 = asyncio.run(synthesize_book_async(book, work1, synth1, options=SpeakOptions(chapters=frozenset({2}))))
    assert [c.chapter_index for c in res1.chapters] == [2]
    assert res1.chapters[0].start_s == 0.0

    pkg1 = package_book(book, res1.chapters, tmp_path / "out_live", map_path=res1.map_path)
    meta1 = json.loads(pkg1.metadata_path.read_text(encoding="utf-8"))
    assert len(meta1["chapters"]) == 1
    assert meta1["chapters"][0]["start"] == 0.0
    assert pkg1.map_path is not None
    entries1 = load_map(pkg1.map_path)
    assert all(e.chapter_index == 2 for e in entries1)
    assert entries1[0].start_s == 0.0

    # Scenario 2: --max-hours stops inside chapter 1, then synthesize + package --chapters 2.
    work2 = tmp_path / "work_max"
    synth2 = FakeSynthesizer(samples_per_char=2400, chunk_samples=2400)
    stopped = asyncio.run(synthesize_book_async(book, work2, synth2, options=SpeakOptions(max_hours=2.0 / 3600.0)))
    assert stopped.stopped_early is True and stopped.chapters == []

    res2 = asyncio.run(synthesize_book_async(book, work2, synth2, options=SpeakOptions(chapters=frozenset({2}))))
    assert [c.chapter_index for c in res2.chapters] == [2]
    assert res2.chapters[0].start_s == 0.0
    pkg2 = package_book(book, res2.chapters, tmp_path / "out_max", map_path=res2.map_path)
    meta2 = json.loads(pkg2.metadata_path.read_text(encoding="utf-8"))
    assert meta2["chapters"][0]["start"] == 0.0
    assert pkg2.map_path is not None
    entries2 = load_map(pkg2.map_path)
    assert all(e.chapter_index == 2 for e in entries2)
    assert entries2[0].start_s == 0.0

    # Scenario 3: both chapters finished, packaging ONLY chapter 2 still starts at 0.0.
    work3 = tmp_path / "work_both"
    res3 = asyncio.run(synthesize_book_async(book, work3, FakeSynthesizer(samples_per_char=240, chunk_samples=240)))
    assert len(res3.chapters) == 2 and res3.chapters[1].start_s > 0.0
    pkg3 = package_book(book, [res3.chapters[1]], tmp_path / "out_only2", map_path=res3.map_path)
    meta3 = json.loads(pkg3.metadata_path.read_text(encoding="utf-8"))
    assert len(meta3["chapters"]) == 1 and meta3["chapters"][0]["start"] == 0.0
    assert pkg3.map_path is not None
    entries3 = load_map(pkg3.map_path)
    assert all(e.chapter_index == 2 for e in entries3)
    assert entries3[0].start_s == 0.0
    assert "START=0\n" in build_ffmetadata(book, [res3.chapters[1]])


def test_repackage_wav_removes_stale_owned_files_preserves_others_and_survives_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from onmysayso_books.speak import SpeakOptions

    monkeypatch.setattr("shutil.which", lambda _name: None)
    epub = make_epub3(
        tmp_path / "book.epub",
        chapters=[
            ("c1", "ch1.xhtml", "<p>Chapter one sentence.</p>"),
            ("c2", "ch2.xhtml", "<p>Chapter two sentence.</p>"),
            ("c3", "ch3.xhtml", "<p>Chapter three sentence.</p>"),
        ],
    )
    book = read_epub(epub)
    out_root = tmp_path / "lib"

    # 1. Package chapter 3 only (like --chapters 3).
    work = tmp_path / "work"
    r3 = asyncio.run(synthesize_book_async(book, work, FakeSynthesizer(), options=SpeakOptions(chapters=frozenset({3}))))
    pkg_c3 = package_book(book, r3.chapters, out_root, map_path=r3.map_path)
    book_dir = pkg_c3.book_dir
    old_c3_wav = book_dir / "001 - Title for c3.wav"
    assert old_c3_wav.is_file()

    # Place an unrelated user file in the book folder: it must never be deleted.
    user_note = book_dir / "listener-notes.txt"
    user_note.write_text("keep me\n", encoding="utf-8")

    # 2. Failed repackage of whole book must leave the old chapter-3 package intact.
    r_all = asyncio.run(synthesize_book_async(book, work, FakeSynthesizer()))
    assert len(r_all.chapters) == 3
    old_c3_bytes = old_c3_wav.read_bytes()
    old_meta_text = pkg_c3.metadata_path.read_text(encoding="utf-8")
    broken_chapters = [r_all.chapters[0], replace(r_all.chapters[1], wav_path=tmp_path / "missing.wav"), r_all.chapters[2]]
    with pytest.raises(OSError):
        package_book(book, broken_chapters, out_root, map_path=r_all.map_path)
    assert old_c3_wav.read_bytes() == old_c3_bytes
    assert pkg_c3.metadata_path.read_text(encoding="utf-8") == old_meta_text
    assert not (book_dir / "001 - Title for c1.wav").exists()
    assert user_note.read_text(encoding="utf-8") == "keep me\n"

    # 3. Successful whole-book repackage removes old `001 - Title for c3.wav` and keeps user file.
    pkg_all = package_book(book, r_all.chapters, out_root, map_path=r_all.map_path)
    assert [p.name for p in pkg_all.audio_files] == [
        "001 - Title for c1.wav",
        "002 - Title for c2.wav",
        "003 - Title for c3.wav",
    ]
    assert not old_c3_wav.exists()
    assert sorted(p.name for p in pkg_all.audio_files) == sorted(p.name for p in book_dir.glob("*.wav"))
    assert user_note.read_text(encoding="utf-8") == "keep me\n"

    # 4. Same flow after --from-place (starting inside chapter 3) then whole book.
    out_fp = tmp_path / "lib_fp"
    work_fp = tmp_path / "work_fp"
    ch3_s0 = book.active_chapters[2].sentences[0].id
    r_fp = asyncio.run(
        synthesize_book_async(book, work_fp, FakeSynthesizer(), options=SpeakOptions(from_sentence_id=ch3_s0))
    )
    pkg_fp = package_book(book, r_fp.chapters, out_fp, map_path=r_fp.map_path)
    assert (pkg_fp.book_dir / "001 - Title for c3.wav").is_file()
    r_fp_all = asyncio.run(synthesize_book_async(book, work_fp, FakeSynthesizer()))
    pkg_fp_all = package_book(book, r_fp_all.chapters, out_fp, map_path=r_fp_all.map_path)
    assert not (pkg_fp_all.book_dir / "001 - Title for c3.wav").exists()
    assert len(list(pkg_fp_all.book_dir.glob("*.wav"))) == 3


def test_hidden_files_and_thumbs_db_do_not_block_second_make_and_are_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from onmysayso_books.package import check_package_target

    monkeypatch.setattr("shutil.which", lambda _name: None)
    epub = make_epub3(tmp_path / "book.epub", title="Harbor Bell", author="A. Lantern")
    book = read_epub(epub)
    out_root = tmp_path / "lib"
    res = asyncio.run(synthesize_book_async(book, tmp_path / "work", FakeSynthesizer()))
    pkg1 = package_book(book, res.chapters, out_root, map_path=res.map_path)

    junk = {
        ".DS_Store": b"\x00\x00\x00\x01Bud1",
        "Thumbs.db": b"thumbs",
        ".hidden-note": b"secret",
    }
    for name, payload in junk.items():
        (pkg1.book_dir / name).write_bytes(payload)

    # CLI pre-flight check (planned_names=None) must ignore them.
    check_package_target(book, out_root)
    pkg2 = package_book(book, res.chapters, out_root, map_path=res.map_path)
    for name, payload in junk.items():
        assert (pkg2.book_dir / name).read_bytes() == payload

    # A real foreign file must still be refused.
    (pkg2.book_dir / "other-book.m4b").write_bytes(b"FOREIGN")
    with pytest.raises(PackageError, match="other-book.m4b"):
        check_package_target(book, out_root)
