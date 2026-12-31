"""Tests for pure-stdlib unprotected MOBI / KF8 (AZW3) reading and DRM refusal."""

from __future__ import annotations

from pathlib import Path

import pytest
from fake_booklore import make_mobi

from onmysayso_books.epub import EpubLimits
from onmysayso_books.mobi import (
    MobiDrmError,
    MobiError,
    detect_book_format,
    read_book,
    read_mobi,
    read_mobi_sections,
)


def test_reads_uncompressed_and_palmdoc_compressed_mobi_with_pagebreaks(tmp_path: Path) -> None:
    html = (
        "<html><head><title>Ignored Head</title></head><body>"
        "<h1>One: Low Tide</h1><p>The compass needle swung north. Salt air blew over the deck.</p>"
        "<mbp:pagebreak/>"
        "<h1>Two: The Reef</h1><p>Lantern light hit the wet stone. The reef bell rang twice.</p>"
        "<mbp:pagebreak />"
        "<h1>Three: Quiet Bay</h1><p>The anchor caught in soft sand.</p>"
        "</body></html>"
    )
    for compressed in (False, True):
        p = make_mobi(
            tmp_path / f"compass_{compressed}.mobi",
            html,
            title="The Copper Compass",
            authors=("M. Meridian", "J. Sextant"),
            language="en",
            identifier="id-compass-42",
            compressed=compressed,
            chunk_size=120,
        )
        assert detect_book_format(p) == "mobi"
        sections = read_mobi_sections(p)
        assert len(sections) == 3

        book = read_book(p)
        assert book.title == "The Copper Compass"
        assert book.authors == ("M. Meridian", "J. Sextant")
        assert book.language == "en"
        assert book.identifier == "id-compass-42"
        assert [c.title for c in book.active_chapters] == [
            "One: Low Tide",
            "Two: The Reef",
            "Three: Quiet Bay",
        ]
        assert "The compass needle swung north." in book.active_chapters[0].sentences[1].text
        assert "The anchor caught in soft sand." in book.active_chapters[2].sentences[1].text
        assert book.active_chapters[0].sentences[0].pct_start == 0.0
        assert book.active_chapters[-1].sentences[-1].pct_end == pytest.approx(100.0)


def test_mobi_keeps_blank_sections_and_inserts_filepos_anchors_like_foliate(tmp_path: Path) -> None:
    head = "<html><head><title>Guide</title></head><body>"
    target = "<p>Target paragraph here.</p>"
    # Put two blank pagebreaks between preamble and target, plus a TOC reference pointing at target's byte offset.
    sec0 = head + '<reference type="toc" filepos="'
    tail_ref = '"/>'
    blanks = "<mbp:pagebreak/>   <mbp:pagebreak/>"
    prefix_len = len((sec0 + "0000000000" + tail_ref + blanks).encode("cp1252"))
    fp = f"{prefix_len:010d}"
    html = sec0 + fp + tail_ref + blanks + target + "<mbp:pagebreak/><p>Later chapter.</p></body></html>"
    p = make_mobi(tmp_path / "blank_sec.mobi", html, compressed=False, encoding_code=1252)

    sections = read_mobi_sections(p)
    # Must match foliate-mobi.js: blank section is KEPT, not skipped!
    assert len(sections) == 4
    assert sections[1].html.strip() == ""
    assert f'<a id="filepos{fp}"></a>' in sections[2].html
    assert "<mbp:pagebreak" not in sections[2].html.lower()
    book = read_mobi(p)
    assert len(book.chapters) == 4
    assert book.chapters[1].skip_reason == "empty"
    assert "Target paragraph here." in book.chapters[2].sentences[0].text


def test_browser_html_parsing_autocloses_paragraphs_and_table_rows(tmp_path: Path) -> None:
    html = (
        "<html><body>"
        "<p>First unclosed paragraph."
        "<p>Second unclosed paragraph."
        "<div>A block right after p.</div>"
        "<ul><li>Item one<li>Item two</ul>"
        "<table><tr><td>Cell A<td>Cell B<tr><td>Cell C</tr></table>"
        "</body></html>"
    )
    p = make_mobi(tmp_path / "quirks.mobi", html, compressed=False)
    book = read_mobi(p)
    paras = [s.text for s in book.active_chapters[0].sentences]
    assert "First unclosed paragraph." in paras
    assert "Second unclosed paragraph." in paras
    assert "A block right after p." in paras
    assert "Item one" in paras and "Item two" in paras


def test_strips_trailing_multibyte_overlap_bytes(tmp_path: Path) -> None:
    html = "<html><body><p>Über die Brücke ging das Boot. Öl und Wind.</p></body></html>"
    p = make_mobi(tmp_path / "overlap.mobi", html, compressed=True, extra_data_flags=1, chunk_size=40)
    book = read_mobi(p)
    text = " ".join(s.text for s in book.active_chapters[0].sentences)
    assert "Über die Brücke ging das Boot." in text
    assert "Öl und Wind." in text


def test_combo_mobi_kf8_reads_fdst_flow0_without_css_noise(tmp_path: Path) -> None:
    old_html = "<html><body><p>Legacy mobi text.</p></body></html>"
    kf8_html = "<html><body><h1>KF8 Chapter</h1><p>Modern azw3 text.</p></body></html>"
    p = make_mobi(
        tmp_path / "combo.azw3",
        old_html,
        kf8_html=kf8_html,
        include_fdst=True,
        compressed=True,
    )
    book = read_mobi(p)
    joined = " ".join(s.text for s in book.active_chapters[0].sentences)
    assert "Modern azw3 text." in joined
    assert "Legacy mobi text." not in joined
    assert "color: black" not in joined


@pytest.mark.parametrize("enc_type", [1, 2])
def test_refuses_drm_protected_mobi_honestly(tmp_path: Path, enc_type: int) -> None:
    p = make_mobi(tmp_path / f"drm_{enc_type}.mobi", "<p>Secret text.</p>", encryption_type=enc_type)
    with pytest.raises(MobiDrmError, match="DRM-protected"):
        read_mobi(p)


def test_refuses_drm_protected_kf8_part_even_when_outer_mobi_is_clear(tmp_path: Path) -> None:
    p = make_mobi(
        tmp_path / "kf8_drm.azw3",
        "<p>Outer text.</p>",
        encryption_type=0,
        kf8_encryption_type=2,
    )
    with pytest.raises(MobiDrmError, match="DRM-protected"):
        read_mobi(p)


def test_refuses_huffcdic_and_malformed_files(tmp_path: Path) -> None:
    huff = make_mobi(tmp_path / "huff.mobi", "<p>Text.</p>", compression_override=17480)
    with pytest.raises(MobiError, match="HUFF/CDIC"):
        read_mobi(huff)

    bad = tmp_path / "not_a_mobi.mobi"
    bad.write_bytes(b"definitely not a palmdb file" * 5)
    with pytest.raises(MobiError):
        read_mobi(bad)


def test_decompression_size_limit_under_and_past(tmp_path: Path) -> None:
    body = "<p>" + ("Harbor bell rings softly. " * 40) + "</p>"
    p = make_mobi(tmp_path / "lim.mobi", body, compressed=True)
    raw_len = len(body.encode("utf-8"))

    # Just at limit succeeds
    book = read_mobi(p, limits=EpubLimits(max_total_bytes=raw_len + 500))
    assert book.active_chapters

    # Past limit fails honestly (file fits, decompressed HTML does not)
    file_size = p.stat().st_size
    assert file_size < raw_len
    with pytest.raises(MobiError, match="exceeds limit"):
        read_mobi(p, limits=EpubLimits(max_total_bytes=raw_len - 50))


def test_topaz_kfx_messages_v6_ignores_fdst_and_strips_extra_data(tmp_path: Path) -> None:
    from onmysayso_books.mobi import _parse_header_record, _strip_trailing_data
    import struct

    tpz = tmp_path / "book.tpz"
    tpz.write_bytes(b"TPZ\x00" * 20)
    with pytest.raises(MobiError, match="Topaz"):
        read_mobi(tpz)

    kfx = tmp_path / "book.kfx"
    kfx.write_bytes(b"\xe0DRMION\xee" + b"\x00" * 80)
    with pytest.raises(MobiError, match="KFX"):
        read_mobi(kfx)

    # MOBI version 6 must ignore offset 176 (not treat it as FDST index).
    mobi_hdr = bytearray(232)
    mobi_hdr[0:4] = b"MOBI"
    struct.pack_into(">I", mobi_hdr, 4, 232)
    struct.pack_into(">I", mobi_hdr, 12, 65001)
    struct.pack_into(">I", mobi_hdr, 20, 6)  # version 6
    struct.pack_into(">I", mobi_hdr, 176, 5)  # NOT an FDST index in v6!
    rec0 = struct.pack(">HHIHHHH", 1, 0, 10, 1, 4096, 0, 0) + bytes(mobi_hdr)
    info = _parse_header_record(rec0)
    assert info.fdst_index is None
    assert info.is_kf8 is False

    # Trailing extra-data entry (flag bit 1) is stripped cleanly.
    # Payload = b"hello", trailing entry = 3 bytes b"XY" + encoded length 0x83 (3 bytes incl. length byte).
    assert _strip_trailing_data(b"helloXY\x83", 0b10) == b"hello"
