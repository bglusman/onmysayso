"""Tests for onmysayso_books.epub: EPUB 2/3, odd spines, skipping, sentence splitting, and hostile files."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from books_fakes import make_epub2, make_epub3, write_zip

from onmysayso_books.epub import EpubError, EpubLimits, read_epub, split_sentences


def test_reads_epub3_metadata_cover_nav_titles_and_anchors(tmp_path: Path) -> None:
    epub = make_epub3(tmp_path / "book.epub")
    book = read_epub(epub)
    assert book.title == "The Harbor Bell"
    assert book.author == "A. Lantern"
    assert book.language == "en"
    assert book.cover is not None and book.cover.media_type == "image/png"
    assert [c.title for c in book.chapters] == ["Title for c1", "Title for c2"]
    assert [c.skip_reason for c in book.chapters] == [None, None]

    # Verify exact anchor character offsets recover sentence text verbatim.
    ch1 = book.chapters[0]
    para0 = "One: The Fog"
    para1 = "The harbor bell rang at dawn. No ship moved in the bay."
    assert ch1.sentences[0].text == para0
    assert ch1.sentences[0].anchor.paragraph == 0
    assert para0[ch1.sentences[0].anchor.char_start:ch1.sentences[0].anchor.char_end] == ch1.sentences[0].text
    assert ch1.sentences[1].anchor.paragraph == 1
    assert para1[ch1.sentences[1].anchor.char_start:ch1.sentences[1].anchor.char_end] == "The harbor bell rang at dawn."
    assert para1[ch1.sentences[2].anchor.char_start:ch1.sentences[2].anchor.char_end] == "No ship moved in the bay."

    total_share = sum(s.share for c in book.active_chapters for s in c.sentences)
    assert math.isclose(total_share, 1.0, rel_tol=1e-9)
    assert book.chapters[0].sentences[0].pct_start == 0.0
    assert math.isclose(book.chapters[-1].sentences[-1].pct_end, 100.0, rel_tol=1e-9)


def test_reads_epub2_ncx_cover_guide_and_skips_front_back_matter(tmp_path: Path) -> None:
    epub = make_epub2(tmp_path / "v2.epub")
    book = read_epub(epub)
    assert book.title == "The Stone Lighthouse"
    assert book.author == "B. Beacon"
    assert book.cover is not None and book.cover.filename == "cover.png"
    assert [(c.title, c.skip_reason) for c in book.chapters] == [
        ("Copyright", "copyright"),
        ("First Watch", None),
        ("Endnotes", "notes"),
    ]
    ch = book.active_chapters[0]
    assert ch.skipped_inline == 1
    joined = " ".join(s.text for s in ch.sentences)
    assert "1" not in joined and "lantern flickered once." in joined and "Darkness held the coast." in joined


def test_skips_contents_index_notes_copyright_pagebreaks_and_footnotes(tmp_path: Path) -> None:
    chapters = [
        ("copy", "copy.xhtml", "<section epub:type='copyright-page'><p>Copyright 2026.</p></section>"),
        ("toc", "toc.xhtml", "<nav epub:type='toc'><ol><li><a href='ch1.xhtml'>One</a></li></ol></nav>"),
        (
            "ch1",
            "ch1.xhtml",
            "<h1>The Crossing</h1>"
            "<p>A lantern glowed.<span epub:type='pagebreak' role='doc-pagebreak'>42</span> "
            "Then a bell rang.<a epub:type='noteref' href='#fn1'>[1]</a> "
            "The fog lifted.<sup><a href='#fn2'>2</a></sup> "
            "The 1<sup>st</sup> boat arrived.</p>"
            "<aside epub:type='footnote'><p>1. A small brass bell.</p></aside>"
            "<span class='page-num'>43</span>",
        ),
        ("idx", "idx.xhtml", "<h1>Index</h1><p>Bells, 12</p>"),
    ]
    epub = make_epub3(
        tmp_path / "skip.epub",
        chapters=chapters,
        landmarks=[("copyright-page", "copy.xhtml", "Copyright"), ("index", "idx.xhtml", "Index")],
    )
    book = read_epub(epub)
    by_path = {c.spine_path: c for c in book.chapters}
    assert by_path["OEBPS/text/copy.xhtml"].skip_reason == "copyright"
    assert by_path["OEBPS/text/toc.xhtml"].skip_reason == "contents"
    assert by_path["OEBPS/text/idx.xhtml"].skip_reason == "index"

    ch1 = by_path["OEBPS/text/ch1.xhtml"]
    assert ch1.skip_reason is None
    assert ch1.skipped_inline >= 4
    text = " ".join(s.text for s in ch1.sentences)
    assert "42" not in text and "[1]" not in text and "brass bell" not in text and "43" not in text
    assert "1st boat arrived." in text

    # include_skipped=True keeps all chapters readable.
    full = read_epub(epub, include_skipped=True)
    assert all(not c.skipped for c in full.chapters)


def test_odd_spines_handled_gracefully(tmp_path: Path) -> None:
    chapters = [
        ("c1", "ch%20one.xhtml", "<h1>Heading Fallback</h1><p>First line.</p>"),
        ("c2", "nonlin.xhtml", "<p>Bonus map.</p>"),
        ("c3", "empty.xhtml", "<div>   </div>"),
    ]
    epub = make_epub3(
        tmp_path / "odd.epub",
        chapters=chapters,
        spine_attrs={"c2": {"linear": "no"}},
        extra_manifest_items=[("img1", "images/pic.png", "image/png", "")],
        extra_spine_refs=[("missing_id", ""), ("c1", ""), ("img1", "")],
        extra_files={"OEBPS/images/pic.png": b"\x89PNG\r\n\x1a\n"},
    )
    # Remove nav.xhtml to verify heading fallback.
    import zipfile
    stripped = tmp_path / "odd_nonav.epub"
    with zipfile.ZipFile(epub, "r") as zin, zipfile.ZipFile(stripped, "w") as zout:
        for info in zin.infolist():
            if info.filename != "OEBPS/nav.xhtml":
                zout.writestr(info, zin.read(info.filename))

    book = read_epub(stripped)
    assert [c.title for c in book.chapters] == ["Heading Fallback", "Chapter 2", "Chapter 3"]
    assert [c.skip_reason for c in book.chapters] == [None, "non-linear", "empty"]
    assert len(book.warnings) >= 3  # missing_id, duplicate c1, non-text img1


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('"Wait!" she shouted. "The rope is loose."', ['"Wait!" she shouted.', '"The rope is loose."']),
        ('“Is it time?” “Almost.”', ['“Is it time?”', '“Almost.”']),
        ("Dr. Lantern met Mrs. Bell near St. Jude Ave. yesterday.", ["Dr. Lantern met Mrs. Bell near St. Jude Ave. yesterday."]),
        ("Written by A. Lantern and J. R. R. Harbor in 1920.", ["Written by A. Lantern and J. R. R. Harbor in 1920."]),
        ("The valve read 3.14 bar at 10.5 knots. Then it dropped.", ["The valve read 3.14 bar at 10.5 knots.", "Then it dropped."]),
        ("Well... I think we should wait… Maybe soon.", ["Well... I think we should wait… Maybe soon."]),
        ('"I am not sure..." he muttered. "Let us go."', ['"I am not sure..." he muttered.', '"Let us go."']),
        ("The U.S. Coast Guard issued No. 5 warning. Ships turned back.", ["The U.S. Coast Guard issued No. 5 warning.", "Ships turned back."]),
        ("Bring tea, e.g. black tea, and bread. Leave the lamps.", ["Bring tea, e.g. black tea, and bread.", "Leave the lamps."]),
    ],
)
def test_split_sentences_handles_prose_edge_cases(text: str, expected: list[str]) -> None:
    spans = split_sentences(text)
    assert [s[2] for s in spans] == expected
    # Offsets always slice the original paragraph verbatim.
    assert all(text[start:end] == sent for start, end, sent in spans)


def test_hostile_zip_paths_and_symlinks_refused(tmp_path: Path) -> None:
    for bad_name, expected in (
        ("../escape.txt", "escapes"),
        ("/etc/passwd", "absolute"),
        ("OEBPS\\win.xhtml", "backslash"),
        ("C:/secret.txt", "absolute"),
    ):
        p = tmp_path / "bad.epub"
        write_zip(p, {"META-INF/container.xml": b"<c/>", bad_name: b"x"})
        with pytest.raises(EpubError, match=expected):
            read_epub(p)

    sym = tmp_path / "sym.epub"
    write_zip(sym, {"META-INF/container.xml": b"<c/>"}, symlinks={"OEBPS/link.xhtml": "/etc/passwd"})
    with pytest.raises(EpubError, match="symlink"):
        read_epub(sym)


def test_hostile_href_escape_in_opf_refused(tmp_path: Path) -> None:
    p = tmp_path / "href_escape.epub"
    container = b'<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>'
    opf = (
        b'<package xmlns="http://www.idpf.org/2007/opf" version="3.0"><metadata/>'
        b'<manifest><item id="x" href="../../etc/passwd" media-type="application/xhtml+xml"/></manifest>'
        b'<spine><itemref idref="x"/></spine></package>'
    )
    write_zip(p, {"META-INF/container.xml": container, "OEBPS/content.opf": opf})
    with pytest.raises(EpubError, match="escapes"):
        read_epub(p)


def test_xml_entity_expansion_and_external_entities_refused(tmp_path: Path) -> None:
    # Billion laughs in OPF
    p1 = tmp_path / "lol.epub"
    container = b'<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>'
    lol_opf = (
        b'<?xml version="1.0"?>'
        b'<!DOCTYPE package [<!ENTITY a "xxxxxxxxxx"><!ENTITY b "&a;&a;&a;&a;&a;">]>'
        b'<package xmlns="http://www.idpf.org/2007/opf"><metadata><title>&b;</title></metadata></package>'
    )
    write_zip(p1, {"META-INF/container.xml": container, "OEBPS/content.opf": lol_opf})
    with pytest.raises(EpubError, match="internal DTD subset|entity declaration refused|external XML entity refused"):
        read_epub(p1)

    # External entity in container.xml
    p2 = tmp_path / "xxe.epub"
    xxe = (
        b'<?xml version="1.0"?>'
        b'<!DOCTYPE container [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        b'<container>&xxe;</container>'
    )
    write_zip(p2, {"META-INF/container.xml": xxe})
    with pytest.raises(EpubError, match="internal DTD subset|entity declaration refused|external XML entity refused"):
        read_epub(p2)

    # Entity declaration inside XHTML chapter
    p3 = tmp_path / "xhtml_entity.epub"
    make_epub3(
        p3,
        chapters=[("c1", "ch1.xhtml", "<p>Hi</p>")],
        extra_files={
            "OEBPS/text/ch1.xhtml": (
                b'<!DOCTYPE html [<!ENTITY boom "AAAAAAAA">]><html><body><p>&boom;</p></body></html>'
            )
        },
    )
    with pytest.raises(EpubError, match="internal DTD subset|entity declaration refused"):
        read_epub(p3)


def test_size_entry_and_ratio_limits_pass_at_limit_and_fail_past_it(tmp_path: Path) -> None:
    # 1. max_file_bytes
    ch_bytes = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
        '<head><title>Doc</title></head><body><p>' + ("a" * 500) + '</p></body></html>'
    ).encode("utf-8")
    p = make_epub3(tmp_path / "size.epub", chapters=[("c1", "ch1.xhtml", "<p>" + ("a" * 500) + "</p>")], include_cover=False)
    assert read_epub(p, limits=EpubLimits(max_file_bytes=len(ch_bytes))).word_count == 1
    with pytest.raises(EpubError, match="max_file_bytes"):
        read_epub(p, limits=EpubLimits(max_file_bytes=len(ch_bytes) - 1))

    # 2. max_entries (epub3 without cover has 5 files: mimetype, container, opf, nav, ch1)
    assert read_epub(p, limits=EpubLimits(max_entries=5)).title == "The Harbor Bell"
    with pytest.raises(EpubError, match="entries"):
        read_epub(p, limits=EpubLimits(max_entries=4))

    # 3. max_compression_ratio (highly compressible payload)
    bomb_text = "A" * 200_000
    bomb = make_epub3(tmp_path / "bomb.epub", chapters=[("c1", "ch1.xhtml", f"<p>{bomb_text}</p>")], include_cover=False)
    with pytest.raises(EpubError, match="compression ratio"):
        read_epub(bomb, limits=EpubLimits(max_compression_ratio=10.0, ratio_min_bytes=1024))
    assert read_epub(bomb, limits=EpubLimits(max_compression_ratio=10_000.0, ratio_min_bytes=1024)).word_count == 1

    # 4. max_total_bytes
    with pytest.raises(EpubError, match="total size limit"):
        read_epub(bomb, limits=EpubLimits(max_total_bytes=10_000, max_compression_ratio=10_000.0))


def test_mixed_story_file_skips_only_toc_contents_or_cover_part(tmp_path: Path) -> None:
    # 1. Landmark toc pointing at ch1.xhtml#toc must skip only #toc, not the whole story.
    ep_lm = make_epub3(
        tmp_path / "lm_toc.epub",
        chapters=[
            (
                "c1",
                "ch1.xhtml",
                "<section id='toc'><h2>Contents</h2><ul><li><a href='#s1'>Chapter One</a></li></ul></section>"
                "<section id='s1'><h1>Chapter One</h1><p>The harbor bell rang at dawn.</p></section>",
            ),
        ],
        landmarks=[("toc", "ch1.xhtml#toc", "Contents")],
    )
    b1 = read_epub(ep_lm)
    assert len(b1.active_chapters) == 1
    text1 = " ".join(s.text for s in b1.active_chapters[0].sentences)
    assert "The harbor bell rang at dawn." in text1
    assert "Contents" not in text1

    # 2. Marked <nav epub:type='toc'> inside a mixed story file skips only the <nav>, not the story.
    ep_h = make_epub3(
        tmp_path / "heading_toc.epub",
        chapters=[
            (
                "c1",
                "ch1.xhtml",
                "<nav epub:type='toc'><h1>Contents</h1><ul><li><a href='#s1'>One: The Fog</a></li></ul></nav>"
                "<h1 id='s1'>One: The Fog</h1><p>The tide turned past the stone pier.</p>",
            ),
        ],
    )
    b2 = read_epub(ep_h)
    assert len(b2.active_chapters) == 1
    text2 = " ".join(s.text for s in b2.active_chapters[0].sentences)
    assert "The tide turned past the stone pier." in text2
    assert "Contents" not in text2

    # 3. A cover section first with the story after it in the same file.
    ep_cov = make_epub3(
        tmp_path / "inline_cover.epub",
        chapters=[
            (
                "c1",
                "ch1.xhtml",
                "<section epub:type='cover'><p>Cover Page Art</p></section>"
                "<section><h1>First Watch</h1><p>Lantern light filled the quay.</p></section>",
            ),
        ],
    )
    b3 = read_epub(ep_cov)
    assert len(b3.active_chapters) == 1
    text3 = " ".join(s.text for s in b3.active_chapters[0].sentences)
    assert "Lantern light filled the quay." in text3
    assert "Cover Page Art" not in text3


def test_p3_oversized_picture_https_audio_and_bare_ampersand_ncx_do_not_refuse_book(tmp_path: Path) -> None:
    # 1. A picture over max_file_bytes (both an unread illustration AND an oversized cover) must not refuse the book.
    big_img = b"\x89PNG\r\n\x1a\n" + (b"\x01\x02\x03\x04" * 2000)  # ~8 KB
    ep_img = make_epub3(
        tmp_path / "big_pic.epub",
        chapters=[("c1", "ch1.xhtml", "<p>The harbor bell rang.</p>")],
        extra_manifest_items=[("fig", "images/big.png", "image/png", "")],
        extra_files={"OEBPS/images/big.png": big_img, "OEBPS/images/cover.png": big_img},
    )
    b_img = read_epub(ep_img, limits=EpubLimits(max_file_bytes=4096, max_cover_bytes=4096))
    assert len(b_img.active_chapters) == 1
    assert b_img.cover is None
    assert any("cover" in w.lower() for w in b_img.warnings)

    # 2. An https audio link in the manifest must not refuse the book.
    ep_aud = make_epub3(
        tmp_path / "https_audio.epub",
        chapters=[("c1", "ch1.xhtml", "<p>Waves rolled in.</p>")],
        extra_manifest_items=[("aud1", "https://example.invalid/audio/clip.mp3", "audio/mpeg", "remote-resources")],
    )
    b_aud = read_epub(ep_aud)
    assert len(b_aud.active_chapters) == 1
    assert b_aud.active_chapters[0].sentences[0].text == "Waves rolled in."

    # 3. A bare '&' in the NCX must not refuse the book (and still extracts the chapter title).
    ep_ncx = make_epub2(tmp_path / "bare_amp.epub")
    import zipfile

    patched_ncx = tmp_path / "bare_amp_patched.epub"
    with zipfile.ZipFile(ep_ncx, "r") as zin, zipfile.ZipFile(patched_ncx, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "toc.ncx":
                data = data.replace(b"First Watch", b"Salt & Harbor Watch")
            zout.writestr(info, data)
    b_ncx = read_epub(patched_ncx)
    assert len(b_ncx.active_chapters) == 1
    assert b_ncx.active_chapters[0].title == "Salt & Harbor Watch"


def test_p3_damaged_zip_data_and_unknown_encoding_give_plain_epub_error(tmp_path: Path) -> None:
    # 1. Corrupt compressed deflate payload inside a valid zip directory -> EpubError (not zlib.error).
    ep = make_epub3(tmp_path / "ok.epub", chapters=[("c1", "ch1.xhtml", "<p>" + ("Harbor bell. " * 40) + "</p>")])
    raw = bytearray(ep.read_bytes())
    marker = b"OEBPS/text/ch1.xhtml"
    idx = raw.index(marker) + len(marker) + 4
    for i in range(idx, min(idx + 24, len(raw))):
        raw[i] ^= 0xFF
    corrupt = tmp_path / "corrupt.epub"
    corrupt.write_bytes(raw)
    with pytest.raises(EpubError) as exc_zip:
        read_epub(corrupt)
    assert "\n" not in str(exc_zip.value) and "traceback" not in str(exc_zip.value).lower()

    # 2. Unknown encoding declared in XHTML (including Python's "undefined" codec and made-up names) -> EpubError.
    for enc in ("undefined", "no-such-charset-999"):
        ep_enc = make_epub3(
            tmp_path / f"enc_{enc}.epub",
            chapters=[("c1", "ch1.xhtml", "<p>Hi</p>")],
            extra_files={
                "OEBPS/text/ch1.xhtml": (
                    f'<?xml version="1.0" encoding="{enc}"?>'
                    '<html><body><p>Hello world.</p></body></html>'
                ).encode("ascii")
            },
        )
        with pytest.raises(EpubError, match="encoding") as exc_enc:
            read_epub(ep_enc)
        assert "\n" not in str(exc_enc.value)


def test_round2_no_guessing_contents_notes_or_whole_file_div(tmp_path: Path) -> None:
    # 1. Heading "Contents" + numbered lines + story prose MUST be read in full.
    ep1 = make_epub3(
        tmp_path / "no_guess_contents.epub",
        chapters=[
            (
                "c1",
                "ch1.xhtml",
                "<h2>Contents</h2><p>1. One</p><p class='chap'>One</p><p>Story one.</p><h2>Two</h2>",
            )
        ],
    )
    b1 = read_epub(ep1)
    assert len(b1.active_chapters) == 1
    texts1 = [s.text for s in b1.active_chapters[0].sentences]
    assert " ".join(texts1) == "Contents 1. One One Story one. Two"

    # 2. A story part headed "Notes" (both inside a chapter and as its own chapter) MUST be read in full.
    ep2 = make_epub3(
        tmp_path / "no_guess_notes.epub",
        chapters=[
            ("c1", "ch1.xhtml", "<h2>Notes</h2><p>The keeper opened the logbook.</p><h2>Next</h2><p>Rain fell.</p>"),
            ("c2", "ch2.xhtml", "<h1>Notes</h1><p>A whole chapter called Notes belongs to the story.</p>"),
        ],
    )
    b2 = read_epub(ep2)
    assert [c.skip_reason for c in b2.chapters] == [None, None]
    assert "The keeper opened the logbook." in " ".join(s.text for s in b2.chapters[0].sentences)
    assert "A whole chapter called Notes belongs to the story." in " ".join(s.text for s in b2.chapters[1].sentences)

    # 3. A contents entry that names the div around the whole file (via landmark, epub:type, or body) MUST be read in full.
    whole_html = (
        "<div id='whole'><h2>Contents</h2><p><a href='#s1'>One</a></p>"
        "<h2 id='s1'>One</h2><p>Story one continues past the harbor bell.</p></div>"
    )
    ep3a = make_epub3(
        tmp_path / "whole_div_lm.epub",
        chapters=[("c1", "ch1.xhtml", whole_html)],
        landmarks=[("toc", "ch1.xhtml#whole", "Contents")],
    )
    b3a = read_epub(ep3a)
    assert len(b3a.active_chapters) == 1
    assert "Story one continues past the harbor bell." in " ".join(s.text for s in b3a.active_chapters[0].sentences)

    ep3b = make_epub3(
        tmp_path / "whole_div_attr.epub",
        chapters=[("c1", "ch1.xhtml", whole_html.replace("<div id='whole'>", "<div id='whole' epub:type='toc'>"))],
    )
    b3b = read_epub(ep3b)
    assert len(b3b.active_chapters) == 1
    assert "Story one continues past the harbor bell." in " ".join(s.text for s in b3b.active_chapters[0].sentences)

    # 4. File with >= 80% text inside links to OTHER files of the book is skipped; < 80% or external/same-file links are read.
    ep4 = make_epub3(
        tmp_path / "link_ratio.epub",
        chapters=[
            (
                "toc_links",
                "toc.xhtml",
                "<h1>List</h1><p><a href='ch1.xhtml'>First Harbor Chapter</a></p>"
                "<p><a href='ch2.xhtml'>Second Lantern Chapter</a></p>",
            ),
            (
                "under80",
                "under80.xhtml",
                "<p>Before reading <a href='ch1.xhtml'>Chapter One</a> please note this long prose introduction.</p>",
            ),
            (
                "ext",
                "ext.xhtml",
                "<p><a href='https://example.invalid/page'>Very long external link text that is all linked</a></p>",
            ),
            (
                "ch1",
                "ch1.xhtml",
                "<div role='doc-endnotes'><p>Marked endnote skipped.</p></div>"
                "<p>Story sentence kept.</p>",
            ),
            ("ch2", "ch2.xhtml", "<p>Second chapter text.</p>"),
        ],
    )
    b4 = read_epub(ep4)
    by_p = {c.spine_path: c for c in b4.chapters}
    assert by_p["OEBPS/text/toc.xhtml"].skipped is True
    assert by_p["OEBPS/text/under80.xhtml"].skipped is False
    assert by_p["OEBPS/text/ext.xhtml"].skipped is False
    ch1_text = " ".join(s.text for s in by_p["OEBPS/text/ch1.xhtml"].sentences)
    assert "Marked endnote skipped." not in ch1_text and "Story sentence kept." in ch1_text
    assert "notes" in by_p["OEBPS/text/ch1.xhtml"].skipped_parts

    # 5. Boundary at 80% link text: 79% is read, 80% is skipped (both unmarked other-file and marked toc).
    ep5 = make_epub3(
        tmp_path / "marked_toc_links.epub",
        chapters=[
            ("at80_unmarked", "at80.xhtml", f"<p>{'x' * 20}<a href='ch1.xhtml'>{'a' * 80}</a></p>"),
            ("at79_unmarked", "at79.xhtml", f"<p>{'x' * 21}<a href='ch1.xhtml'>{'a' * 79}</a></p>"),
            ("toc_80", "toc80.xhtml", f"<div epub:type='toc'><p>{'x' * 20}<a href='#a'>{'a' * 80}</a></p></div>"),
            ("toc_79", "toc79.xhtml", f"<div epub:type='toc'><p>{'x' * 21}<a href='#a'>{'a' * 79}</a></p></div>"),
            ("c1", "ch1.xhtml", "<p>Actual story.</p>"),
        ],
    )
    b5 = read_epub(ep5)
    assert [c.skip_reason for c in b5.chapters] == ["links", None, "contents", None, None]


def test_unknown_encoding_in_opf_gives_one_sentence_no_traceback(tmp_path: Path) -> None:
    for enc in ("undefined", "no-such-charset-999"):
        ep = make_epub3(tmp_path / f"opf_{enc}.epub")
        import zipfile

        patched = tmp_path / f"opf_{enc}_patched.epub"
        with zipfile.ZipFile(ep, "r") as zin, zipfile.ZipFile(patched, "w") as zout:
            for info in zin.infolist():
                data = zin.read(info.filename)
                if info.filename == "OEBPS/content.opf":
                    data = data.replace(b'encoding="utf-8"', f'encoding="{enc}"'.encode("ascii"))
                zout.writestr(info, data)
        with pytest.raises(EpubError, match="encoding") as exc_info:
            read_epub(patched)
        msg = str(exc_info.value)
        assert "\n" not in msg and "traceback" not in msg.lower()


def test_cover_entry_with_more_than_200_words_outside_links_is_read(tmp_path: Path) -> None:
    def _words(n: int) -> str:
        return " ".join(["harbor"] * n)

    # Boundary: 200 words outside links (+ 25 inside links) is skipped; 201 words outside links is read.
    ep_lm = make_epub3(
        tmp_path / "cover_lm.epub",
        chapters=[
            ("cov200", "cov200.xhtml", f"<p>{_words(200)} <a href='ch1.xhtml'>{_words(25)}</a></p>"),
            ("cov201", "cov201.xhtml", f"<p>{_words(201)}.</p>"),
            ("sec201", "sec201.xhtml", f"<section epub:type='cover'><p>{_words(201)}.</p></section>"),
            ("c1", "ch1.xhtml", "<p>Actual story chapter.</p>"),
        ],
        landmarks=[
            ("cover", "cov200.xhtml", "Cover 200"),
            ("cover", "cov201.xhtml", "Cover 201"),
        ],
    )
    book = read_epub(ep_lm)
    assert [c.skip_reason for c in book.chapters] == ["cover", None, None, None]
    assert book.chapters[1].word_count == 201
    assert book.chapters[2].word_count == 201


def test_encrypted_epub_refused_while_font_obfuscation_allowed(tmp_path: Path) -> None:
    import zipfile

    from onmysayso_books.epub import EpubDrmError

    base_epub = make_epub3(tmp_path / "base.epub", chapters=[("c1", "ch1.xhtml", "<p>Hello world.</p>")])

    # 1. Encrypted content document -> EpubDrmError.
    drm_epub = tmp_path / "drm.epub"
    enc_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container"'
        ' xmlns:enc="http://www.w3.org/2001/04/xmlenc#">'
        "<enc:EncryptedData>"
        '<enc:EncryptionMethod Algorithm="http://www.w3.org/2001/04/xmlenc#aes128-cbc"/>'
        '<enc:CipherData><enc:CipherReference URI="OEBPS/text/ch1.xhtml"/></enc:CipherData>'
        "</enc:EncryptedData></encryption>"
    )
    with zipfile.ZipFile(base_epub, "r") as zin, zipfile.ZipFile(drm_epub, "w") as zout:
        for item in zin.infolist():
            zout.writestr(item, zin.read(item.filename))
        zout.writestr("META-INF/encryption.xml", enc_xml)
    with pytest.raises(EpubDrmError, match="DRM-protected"):
        read_epub(drm_epub)

    # 2. IDPF font obfuscation alone -> allowed!
    font_epub = tmp_path / "font_obf.epub"
    font_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container"'
        ' xmlns:enc="http://www.w3.org/2001/04/xmlenc#">'
        "<enc:EncryptedData>"
        '<enc:EncryptionMethod Algorithm="http://www.idpf.org/2008/embedding"/>'
        '<enc:CipherData><enc:CipherReference URI="OEBPS/fonts/body.woff"/></enc:CipherData>'
        "</enc:EncryptedData></encryption>"
    )
    with zipfile.ZipFile(base_epub, "r") as zin, zipfile.ZipFile(font_epub, "w") as zout:
        for item in zin.infolist():
            zout.writestr(item, zin.read(item.filename))
        zout.writestr("META-INF/encryption.xml", font_xml)
    book = read_epub(font_epub)
    assert book.active_chapters


def test_html_parser_afe_and_depth_limits_under_and_past() -> None:
    import time

    from onmysayso_books.epub import _ChapterParser

    # Just under AFE limit succeeds; past raises EpubError quickly.
    ok_afe = "".join(f'<b a="{i}">' for i in range(4)) + "<p>ok</p>"
    p_ok = _ChapterParser(browser_html=True, limits=EpubLimits(max_afe_length=4))
    p_ok.feed(ok_afe)
    p_ok.close()
    assert p_ok.finalize()

    bad_afe = "".join(f'<b a="{i}">' for i in range(5)) + "<p>no</p>"
    t0 = time.monotonic()
    with pytest.raises(EpubError, match="active formatting element limit"):
        p_bad = _ChapterParser(browser_html=True, limits=EpubLimits(max_afe_length=4))
        p_bad.feed(bad_afe)
    assert time.monotonic() - t0 < 0.2

    # Hostile 87 KB of unclosed <b> tags refused fast with default limits.
    hostile_b = "".join(f'<b a="{i}">' for i in range(8000)) + "<p>hi</p>"
    t1 = time.monotonic()
    with pytest.raises(EpubError, match="active formatting element limit"):
        ph = _ChapterParser(browser_html=True)
        ph.feed(hostile_b)
    assert time.monotonic() - t1 < 0.2

    # Depth limit just under and past.
    p_d_ok = _ChapterParser(browser_html=True, limits=EpubLimits(max_html_depth=10))
    p_d_ok.feed("<div>" * 7 + "ok" + "</div>" * 7)
    p_d_ok.close()
    assert p_d_ok.finalize()

    with pytest.raises(EpubError, match="HTML depth limit"):
        p_d_bad = _ChapterParser(browser_html=True, limits=EpubLimits(max_html_depth=10))
        p_d_bad.feed("<div>" * 9 + "no" + "</div>" * 9)
