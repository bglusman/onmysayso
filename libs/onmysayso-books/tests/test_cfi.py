"""Tests for EPUB CFI point/range parsing, three-tier resolution, MOBI CFI, and property round-trips."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
from books_fakes import make_epub3
from fake_booklore import make_mobi

from onmysayso_books.cfi import (
    CfiMatchKind,
    cfi_to_position,
    format_cfi_range,
    parse_cfi,
    position_to_cfi,
)
from onmysayso_books.epub import _ChapterParser, _DomElem, _DomText, read_epub
from onmysayso_books.mobi import read_mobi
from onmysayso_books.place import TextPlace


# ------------------------------------------------------------------ Port of .data/foliate-epubcfi.js counting rules

def _foliate_index_child_nodes(node: _DomElem) -> list[object]:
    """Direct port of ``indexChildNodes`` from ``.data/foliate-epubcfi.js``."""
    raw_children = [c for c in node.children if isinstance(c, (_DomElem, _DomText))]
    nodes: list[object] = []
    for child in raw_children:
        if not nodes:
            nodes.append(child)
        elif isinstance(child, _DomText):
            last = nodes[-1]
            if isinstance(last, list):
                last.append(child)
            elif isinstance(last, _DomText):
                nodes[-1] = [last, child]
            else:
                nodes.append(child)
        else:
            if isinstance(nodes[-1], _DomElem):
                nodes.append(None)
            nodes.append(child)
    if nodes and isinstance(nodes[0], _DomElem):
        nodes.insert(0, "first")
    if nodes and isinstance(nodes[-1], _DomElem):
        nodes.append("last")
    nodes.insert(0, "before")
    nodes.append("after")
    return nodes


def _foliate_parts_to_node(root_html: _DomElem, parts: list[int], offset: int | None) -> tuple[_DomElem | _DomText, int | None]:
    """Direct port of ``partsToNode`` from ``.data/foliate-epubcfi.js`` (index steps)."""
    node: object = root_html
    for idx in parts:
        assert isinstance(node, _DomElem), f"expected element at step {idx}, got {node!r}"
        indexed = _foliate_index_child_nodes(node)
        assert 0 <= idx < len(indexed), f"step {idx} out of range for <{node.tag}> (len {len(indexed)})"
        node = indexed[idx]
    if isinstance(node, list):
        rem = 0 if offset is None else offset
        for t in node:
            assert isinstance(t, _DomText)
            if len(t.text) >= rem:
                return t, rem
            rem -= len(t.text)
        raise AssertionError(f"offset {offset} past text chunk")
    assert isinstance(node, (_DomElem, _DomText))
    return node, offset


def _foliate_node_to_parts(root_html: _DomElem, target: _DomElem | _DomText, offset: int | None) -> tuple[list[int], int | None]:
    """Direct port of ``nodeToParts`` from ``.data/foliate-epubcfi.js``."""
    parent = target.parent
    assert parent is not None
    indexed = _foliate_index_child_nodes(parent)
    step = next(
        i for i, x in enumerate(indexed)
        if (any(n is target for n in x) if isinstance(x, list) else x is target)
    )
    chunk = indexed[step]
    if isinstance(chunk, list) and offset is not None:
        total = 0
        for n in chunk:
            if n is target:
                total += offset
                break
            total += len(n.text)
        offset = total
    if parent is root_html:
        return [step], offset
    head, _ = _foliate_node_to_parts(root_html, parent, None)
    return head + [step], offset


def _parse_html5_for_test(html: str) -> _ChapterParser:
    p = _ChapterParser(record_positions=True, browser_html=True)
    p.feed(html)
    p.close()
    p.finalize()
    return p


def test_parse_cfi_range_matches_booklore_web_reader_shape() -> None:
    raw = "epubcfi(/6/12!/4/2/2,/58/2/14/1:37,/66/2/8/1:51)"
    parsed = parse_cfi(raw)
    assert parsed is not None
    # Start of range is the top of the page.
    assert parsed.start_cfi == "epubcfi(/6/12!/4/2/2/58/2/14/1:37)"
    assert [s.index for s in parsed.spine_steps] == [6, 12]
    assert [s.index for s in parsed.doc_steps] == [4, 2, 2, 58, 2, 14, 1]
    assert parsed.char_offset == 37


def test_parse_cfi_ignores_commas_inside_assertions_and_unescapes() -> None:
    raw = "epubcfi(/6/4!/4/2/1:5[,before^,one,after^]two])"
    parsed = parse_cfi(raw)
    assert parsed is not None
    assert parsed.char_offset == 5
    assert parsed.hint_text == "before,oneafter]two"


def test_cfi_virtual_text_slot_after_leading_inline_element(tmp_path: Path) -> None:
    # <p><em>First</em> second word.</p>
    # Under <p>: <em> is /2, " second word." is /3 (NOT /1!).
    epub = make_epub3(
        tmp_path / "slots.epub",
        chapters=[
            ("c1", "ch1.xhtml", "<p><em>First</em> second word.</p>"),
        ],
    )
    res_em = cfi_to_position(epub, "epubcfi(/6/2!/4/2/2/1:0)", 0.0)
    assert res_em.match_kind is CfiMatchKind.EXACT
    assert res_em.place.key == (1, 0, 0)

    res_after = cfi_to_position(epub, "epubcfi(/6/2!/4/2/3:1)", 0.2)
    assert res_after.match_kind is CfiMatchKind.EXACT
    assert res_after.place.paragraph == 0
    assert "First second word."[res_after.place.char:] == "second word."

    # Empty paragraph <p></p> shifts subsequent paragraph element index.
    epub2 = make_epub3(
        tmp_path / "empty_p.epub",
        chapters=[
            ("c1", "ch1.xhtml", "<p></p><p>Second real sentence.</p>"),
        ],
    )
    res_p2 = cfi_to_position(epub2, "epubcfi(/6/2!/4/4/1:7)", 0.5)
    assert res_p2.match_kind is CfiMatchKind.EXACT
    assert "Second real sentence."[res_p2.place.char:].startswith("real sentence.")


def test_cfi_range_resolves_to_start_of_range_top_of_page(tmp_path: Path) -> None:
    epub = make_epub3(
        tmp_path / "range.epub",
        chapters=[
            ("c1", "ch1.xhtml", "<p>Intro line.</p>"),
            (
                "c2",
                "ch2.xhtml",
                "<p>Page start sentence here.</p><p>Middle sentence.</p><p>Page end sentence here.</p>",
            ),
        ],
    )
    start_cfi, _ = position_to_cfi(epub, TextPlace(2, 0, 5))
    end_cfi, _ = position_to_cfi(epub, TextPlace(2, 2, 10))
    rng = format_cfi_range(start_cfi, end_cfi)
    assert "," in rng and rng.startswith("epubcfi(")

    res = cfi_to_position(epub, rng, 0.9)
    assert res.match_kind is CfiMatchKind.EXACT
    assert res.place.key == (2, 0, 5)


def test_cfi_three_tier_fallback_exact_text_percentage(tmp_path: Path) -> None:
    epub = make_epub3(
        tmp_path / "fallback.epub",
        chapters=[
            (
                "c1",
                "ch1.xhtml",
                "<p>One bell rang. Two ships sailed. Three lamps glowed. "
                "Four gulls drifted. Five waves broke. Six sails rose.</p>",
            )
        ],
    )
    book = read_epub(epub)
    sents = book.active_chapters[0].sentences

    # Tier 1: exact
    r_exact = cfi_to_position(epub, "epubcfi(/6/2!/4/2/1:15)", 0.2)
    assert r_exact.match_kind is CfiMatchKind.EXACT
    assert r_exact.place.exact is True

    # Tier 2: broken DOM step WITH text assertion -> matched by text
    r_text = cfi_to_position(epub, "epubcfi(/6/2!/4/99/1:0[,Four gulls ,drifted])", 0.9)
    assert r_text.match_kind is CfiMatchKind.TEXT
    assert r_text.place.sentence_id == sents[3].id
    assert "text" in r_text.reason.lower()
    assert r_text.place.exact is False

    # Tier 2 via caller hint_text
    r_hint = cfi_to_position(epub, "epubcfi(/6/2!/4/99/1:0)", 0.1, hint_text="Five waves broke")
    assert r_hint.match_kind is CfiMatchKind.TEXT
    assert r_hint.place.sentence_id == sents[4].id

    # Tier 3: broken DOM step without matching text -> percentage rewound a few sentences earlier
    r_pct = cfi_to_position(epub, "epubcfi(/6/2!/4/99/1:0)", 95.0)
    assert r_pct.match_kind is CfiMatchKind.PERCENTAGE
    assert r_pct.place.exact is False
    # Last sentence is index 5 -> rewound 3 sentences lands on index 2.
    assert r_pct.place.sentence_id == sents[2].id
    assert "rewound" in r_pct.reason.lower()


def test_percentage_fallback_uses_0_to_100_scale_across_full_range(tmp_path: Path) -> None:
    # Build a 200-sentence book so 0.5%, 4.21%, 50%, 99.9%, and 100% map to distinct positions.
    sents_html = " ".join(f"Sentence number {i} arrives on time." for i in range(1, 201))
    mobi = make_mobi(
        tmp_path / "pct_book.mobi",
        f"<html><body><p>{sents_html}</p></body></html>",
        compressed=True,
        encoding_code=1252,
    )
    book = read_mobi(mobi)
    all_sents = [s for ch in book.active_chapters for s in ch.sentences]
    sent_idx_by_id = {s.id: i for i, s in enumerate(all_sents)}

    for pct in (0.5, 4.21, 50.0, 99.9, 100.0):
        res = cfi_to_position(mobi, "epubcfi(/6/99!/4/99/1:0)", pct)
        assert res.match_kind is CfiMatchKind.PERCENTAGE
        assert res.place.exact is False
        chosen = all_sents[sent_idx_by_id[res.place.sentence_id]]
        target_idx = next((i for i, s in enumerate(all_sents) if s.pct_end >= pct), len(all_sents) - 1)
        expected_idx = max(0, target_idx - 3)
        assert chosen.id == all_sents[expected_idx].id, f"pct={pct}: got {chosen.id} expected {all_sents[expected_idx].id}"
        assert res.place.pct == pytest.approx(pct, abs=0.01)


def test_mobi_html5_rules_and_foliate_roundtrip_on_real_shape(tmp_path: Path) -> None:
    # Exercises HTML5 rules from foliate-mobi.js + DOMParser:
    # - implicit html/head/body (head=/2, body=/4)
    # - mbp:section preserved as unknown element (does NOT close <p>)
    # - <a id="filepos..."></a> anchors stay as element children
    # - <font> and <blockquote> nesting, unclosed <p> closed by block, stray </p> creates empty <p></p>
    # - unclosed <font> reconstructed inside next <p>
    # - comments ignored and adjacent text nodes joined
    # - cp1252 encoding, blank sections kept so section 6 is /6/12
    sec0 = '<html><head><title>Real Shape</title></head><body><reference type="toc" filepos="0000000000"/>'
    blank = "<mbp:pagebreak/>"
    ch_filler = "<mbp:pagebreak/><p>Filler chapter text.</p>"
    sec5_blocks = "".join(
        f"<p>Block {i} has calm words. Another phrase follows.</p>"
        for i in range(1, 5)
    )
    sec5_body = (
        "<font size=\"3\"><blockquote>"
        + sec5_blocks
        + '<p>Opening line.<p>Unclosed line with <a id="filepos0000000099"></a><b><i>cross</b></i> and <!-- c -->joined words.</p>'
        + "</blockquote></font>"
    )
    full_html = sec0 + blank + ch_filler * 3 + "<mbp:pagebreak/>" + sec5_body + "<mbp:pagebreak/><p>After.</p></body></html>"
    mobi = make_mobi(tmp_path / "real_shape.mobi", full_html, compressed=True, encoding_code=1252)

    # Confirm section 6 is /6/12 and matches the foliate DOM counting rules.
    book = read_mobi(mobi)
    assert len(book.chapters) == 7
    assert book.chapters[1].skip_reason == "empty"
    target_ch = book.chapters[5]  # 1-based chapter 6 -> /6/12
    assert not target_ch.skipped

    from onmysayso_books.mobi import read_mobi_sections

    sec6 = read_mobi_sections(mobi)[5]
    parsed = _parse_html5_for_test(sec6.html)
    root_html = next(c for c in parsed.root.children if isinstance(c, _DomElem) and c.tag == "html")
    # head is /2, body is /4
    html_idx = _foliate_index_child_nodes(root_html)
    assert isinstance(html_idx[2], _DomElem) and html_idx[2].tag == "head"
    assert isinstance(html_idx[4], _DomElem) and html_idx[4].tag == "body"

    # Round-trip every sentence in section 6 through BOTH cfi.py AND the foliate-epubcfi.js port.
    for sent in target_ch.sentences:
        src = TextPlace(target_ch.index, sent.anchor.paragraph, sent.anchor.char_start)
        cfi_pt, pct = position_to_cfi(mobi, src, as_range=False)
        assert cfi_pt.startswith("epubcfi(/6/12!/4/")
        assert 0.0 <= pct <= 100.0
        parsed_cfi = parse_cfi(cfi_pt)
        assert parsed_cfi is not None
        doc_steps = [s.index for s in parsed_cfi.doc_steps]
        node, off = _foliate_parts_to_node(root_html, doc_steps, parsed_cfi.char_offset)
        rt_steps, rt_off = _foliate_node_to_parts(root_html, node, off)
        assert rt_steps == doc_steps
        assert rt_off == parsed_cfi.char_offset
        back = cfi_to_position(mobi, cfi_pt, pct)
        assert back.match_kind is CfiMatchKind.EXACT
        assert back.place.key == src.key

    # Specific HTML5 quirk checks directly on the parser.
    p_mbp = _parse_html5_for_test("<p>Before<mbp:section>inside</mbp:section>After</p>")
    b_mbp = p_mbp.body
    assert [c.tag for c in b_mbp.children if isinstance(c, _DomElem)] == ["p"]
    p_elem = next(c for c in b_mbp.children if isinstance(c, _DomElem))
    assert [c.tag for c in p_elem.children if isinstance(c, _DomElem)] == ["mbp:section"]

    p_stray = _parse_html5_for_test("One</p><p>Two</p>")
    assert [c.tag for c in p_stray.body.children if isinstance(c, _DomElem)] == ["p", "p"]

    p_font = _parse_html5_for_test('<p><font size="2">First</p><p>Second</p>')
    ps = [c for c in p_font.body.children if isinstance(c, _DomElem)]
    assert [c.tag for c in ps] == ["p", "p"]
    assert any(isinstance(c, _DomElem) and c.tag == "font" for c in ps[1].children)

    p_self = _parse_html5_for_test('<p><a id="filepos12"/>Text inside anchor</a> after</p>')
    p_s = next(c for c in p_self.body.children if isinstance(c, _DomElem))
    assert [c.tag for c in p_s.children if isinstance(c, _DomElem)] == ["a"]
    a_el = next(c for c in p_s.children if isinstance(c, _DomElem))
    assert any(isinstance(c, _DomText) and "Text inside anchor" in c.text for c in a_el.children)


def test_cfi_roundtrip_on_mobi_with_browser_parsed_html(tmp_path: Path) -> None:
    html = (
        "<html><body>"
        "<p>First unclosed line.<p>Second line &amp; more.<!-- comment --> "
        "Third sentence here.<mbp:pagebreak/>"
        "<div><p>Chapter two start. Another sentence follows.</p></div>"
        "</body></html>"
    )
    mobi = make_mobi(tmp_path / "book.mobi", html, compressed=True)
    book = read_mobi(mobi)
    for ch in book.active_chapters:
        for sent in ch.sentences:
            src = TextPlace(ch.index, sent.anchor.paragraph, sent.anchor.char_start)
            cfi, pct = position_to_cfi(mobi, src)
            back = cfi_to_position(mobi, cfi, pct)
            assert back.match_kind is CfiMatchKind.EXACT
            assert back.place.sentence_id == sent.id
            assert back.place.key == src.key


def _make_random_nested_html(rng: random.Random) -> str:
    words = [
        "anchor", "beacon", "compass", "drift", "estuary", "fog", "gale",
        "harbor", "inlet", "jetty", "keel", "lantern", "mast", "north", "oar",
        "pier", "quay", "reef", "sail", "tide",
    ]
    entities = [" &amp; ", " &mdash; ", " &ldquo;yes&rdquo; ", " &nbsp; "]
    blocks: list[str] = []
    for _ in range(rng.randint(4, 9)):
        if rng.random() < 0.22:
            blocks.append(rng.choice(["<p></p>", "<p>   </p>", "<div></div>"]))
            continue
        wrap = rng.choice(["p", "div", "section", "blockquote"])
        inner_parts: list[str] = []
        if rng.random() < 0.35:
            # Start paragraph with an inline element (no leading text node!)
            inner_parts.append(f"<em>{rng.choice(words).capitalize()}</em> ")
        n_sents = rng.randint(1, 3)
        for _ in range(n_sents):
            n_words = rng.randint(3, 6)
            ws = [rng.choice(words) for _ in range(n_words)]
            ws[0] = ws[0].capitalize()
            if rng.random() < 0.35:
                tag = rng.choice(["em", "b", "span", "i"])
                idx = rng.randrange(len(ws))
                ws[idx] = f"<{tag}>{ws[idx]}</{tag}>"
            if rng.random() < 0.25:
                idx = rng.randrange(len(ws))
                ws[idx] = f"<b><i>{ws[idx]}</i></b>"
            sent_txt = " ".join(ws) + "."
            if rng.random() < 0.30:
                sent_txt = sent_txt.replace(" ", rng.choice(entities), 1)
            if rng.random() < 0.20:
                sent_txt = sent_txt.replace(" ", " <!-- note --> ", 1)
            inner_parts.append(sent_txt)
        body_p = " ".join(inner_parts)
        if wrap == "p":
            blocks.append(f"<p>{body_p}</p>")
        else:
            blocks.append(f"<{wrap}><p>{body_p}</p></{wrap}>")
    return "".join(blocks)


def test_property_place_to_cfi_to_place_roundtrip_250_random_places(tmp_path: Path) -> None:
    rng = random.Random(20261230)
    chapters = [
        (f"c{i}", f"ch{i}.xhtml", _make_random_nested_html(rng))
        for i in range(1, 9)
    ]
    epub = make_epub3(tmp_path / "prop.epub", title="The Salt Almanac", author="C. Compass", chapters=chapters)
    book = read_epub(epub)

    candidates = [
        (ch, sent)
        for ch in book.active_chapters
        for sent in ch.sentences
    ]
    assert len(candidates) >= 60

    checked = 0
    for _ in range(250):
        ch, sent = rng.choice(candidates)
        lo, hi = sent.anchor.char_start, sent.anchor.char_end
        if hi <= lo:
            continue
        char_off = rng.randint(lo, hi - 1)
        src = TextPlace(chapter_index=ch.index, paragraph=sent.anchor.paragraph, char=char_off)

        # Point CFI round-trip
        cfi, pct = position_to_cfi(epub, src, as_range=False)
        back = cfi_to_position(epub, cfi, pct)
        assert back.match_kind is CfiMatchKind.EXACT, f"lost exact match for {src} -> {cfi}"
        assert back.place.sentence_id == sent.id, f"sentence mismatch for {src} -> {cfi} -> {back.place}"
        assert back.place.key == src.key, f"char mismatch for {src} -> {cfi} -> {back.place}"

        # Range CFI round-trip
        cfi_r, pct_r = position_to_cfi(epub, src, as_range=True)
        back_r = cfi_to_position(epub, cfi_r, pct_r)
        assert back_r.match_kind is CfiMatchKind.EXACT, f"range lost exact match for {src} -> {cfi_r}"
        assert back_r.place.sentence_id == sent.id, f"range sentence mismatch for {src} -> {cfi_r} -> {back_r.place}"
        assert back_r.place.key == src.key, f"range char mismatch for {src} -> {cfi_r} -> {back_r.place}"
        checked += 1

    assert checked == 250


# ------------------------------------------------------------------ Round 3: fixed HTML-standard & KF8 expectations


def test_crlf_and_lone_cr_produce_browser_normalized_offsets_for_epub_and_mobi(tmp_path: Path) -> None:
    # 12 CRLF lines (each 10 chars + \r\n) followed by "End." -> browser text replaces each \r\n with \n.
    lines = ["0123456789" for _ in range(12)]
    para_html = "<p>" + "\r\n".join(lines) + "\r\nEnd.</p>"
    # Browser DOM text length before "End." = 12 * 10 + 12 * 1 = 132 (NOT 144 with \r\n!).
    expected_cfi = "epubcfi(/6/2!/4/2/1:132)"

    epub = make_epub3(tmp_path / "crlf.epub", chapters=[("c1", "ch1.xhtml", para_html)])
    book_e = read_epub(epub)
    sent_end_e = next(s for s in book_e.active_chapters[0].sentences if "End." in s.text)
    end_idx_e = sent_end_e.anchor.char_start + sent_end_e.text.index("End.")
    cfi_e, pct_e = position_to_cfi(epub, TextPlace(1, sent_end_e.anchor.paragraph, end_idx_e))
    assert cfi_e == expected_cfi
    back_e = cfi_to_position(epub, expected_cfi, pct_e)
    assert back_e.match_kind is CfiMatchKind.EXACT
    assert back_e.place.key == (1, sent_end_e.anchor.paragraph, end_idx_e)

    mobi = make_mobi(tmp_path / "crlf.mobi", f"<html><body>{para_html}</body></html>", compressed=False)
    book_m = read_mobi(mobi)
    sent_end_m = next(s for s in book_m.active_chapters[0].sentences if "End." in s.text)
    end_idx_m = sent_end_m.anchor.char_start + sent_end_m.text.index("End.")
    cfi_m, pct_m = position_to_cfi(mobi, TextPlace(1, sent_end_m.anchor.paragraph, end_idx_m))
    assert cfi_m == expected_cfi
    back_m = cfi_to_position(mobi, expected_cfi, pct_m)
    assert back_m.match_kind is CfiMatchKind.EXACT

    # Lone \r and chunk boundary split across "\r" + "\n" both normalize to a single "\n".
    p_lone = _parse_html5_for_test("<p>ab\rcd</p>")
    p_el = next(c for c in p_lone.body.children if isinstance(c, _DomElem))
    assert isinstance(p_el.children[0], _DomText) and p_el.children[0].text == "ab\ncd"

    p_chunk = _ChapterParser(record_positions=True, browser_html=True)
    p_chunk.feed("<p>ab\r")
    p_chunk.feed("\ncd</p>")
    p_chunk.close()
    p_chunk.finalize()
    p_el2 = next(c for c in p_chunk.body.children if isinstance(c, _DomElem))
    assert isinstance(p_el2.children[0], _DomText) and p_el2.children[0].text == "ab\ncd"


def test_mobi_unclosed_p_inside_div_li_blockquote_matches_html5_and_foliate(tmp_path: Path) -> None:
    cases = [
        ("div", "<div><p>First<p>Second</div><p>After.</p>", "epubcfi(/6/2!/4/4/1:0)"),
        ("blockquote", "<blockquote><p>Quote</blockquote><p>After.</p>", "epubcfi(/6/2!/4/4/1:0)"),
        ("ul_li", "<ul><li><p>Item one</li><li><p>Item two</li></ul><p>After.</p>", "epubcfi(/6/2!/4/4/1:0)"),
    ]
    for name, body_html, expected_after_cfi in cases:
        mobi = make_mobi(tmp_path / f"{name}.mobi", f"<html><body>{body_html}</body></html>", compressed=False)
        book = read_mobi(mobi)
        after_sent = next(s for s in book.active_chapters[0].sentences if s.text == "After.")
        src = TextPlace(1, after_sent.anchor.paragraph, after_sent.anchor.char_start)
        cfi, _pct = position_to_cfi(mobi, src)
        assert cfi == expected_after_cfi, f"{name}: got {cfi}, expected {expected_after_cfi}"

        # Also cross-check against foliate's own DOM counting on the browser-built tree.
        parsed = _parse_html5_for_test(f"<html><body>{body_html}</body></html>")
        root_html = next(c for c in parsed.root.children if isinstance(c, _DomElem) and c.tag == "html")
        parsed_cfi = parse_cfi(cfi)
        assert parsed_cfi is not None
        node, off = _foliate_parts_to_node(root_html, [s.index for s in parsed_cfi.doc_steps], parsed_cfi.char_offset)
        assert isinstance(node, _DomText) and node.text == "After." and off == 0


def test_html_standard_pre_newline_emoji_utf16_and_nul_expectations(tmp_path: Path) -> None:
    # 1. HTML5 strips a single leading newline immediately after <pre>.
    pre_html = "<pre>\nLine one</pre>"
    parsed_pre = _parse_html5_for_test(pre_html)
    pre_el = next(c for c in parsed_pre.body.children if isinstance(c, _DomElem) and c.tag == "pre")
    assert isinstance(pre_el.children[0], _DomText) and pre_el.children[0].text == "Line one"
    mobi_pre = make_mobi(tmp_path / "pre.mobi", f"<html><body>{pre_html}</body></html>", compressed=False)
    # "Line one": 'o' is at index 5 (NOT 6 with leading '\n').
    cfi_pre, _ = position_to_cfi(mobi_pre, TextPlace(1, 0, 5))
    assert cfi_pre == "epubcfi(/6/2!/4/2/1:5)"
    # Verify two leading newlines only strips the first one.
    parsed_pre2 = _parse_html5_for_test("<pre>\n\nTwo</pre>")
    pre_el2 = next(c for c in parsed_pre2.body.children if isinstance(c, _DomElem) and c.tag == "pre")
    assert isinstance(pre_el2.children[0], _DomText) and pre_el2.children[0].text == "\nTwo"

    # 2. Emoji counts as 2 UTF-16 code units in browsers (EPUB and MOBI).
    emoji_html = "<p>😀End.</p>"
    epub_em = make_epub3(tmp_path / "emoji.epub", chapters=[("c1", "ch1.xhtml", emoji_html)])
    cfi_em, pct_em = position_to_cfi(epub_em, TextPlace(1, 0, 1))
    assert cfi_em == "epubcfi(/6/2!/4/2/1:2)"
    back_em = cfi_to_position(epub_em, "epubcfi(/6/2!/4/2/1:2)", pct_em)
    assert back_em.match_kind is CfiMatchKind.EXACT and back_em.place.key == (1, 0, 1)

    cfi_em_d, _ = position_to_cfi(epub_em, TextPlace(1, 0, 3))
    assert cfi_em_d == "epubcfi(/6/2!/4/2/1:4)"

    mobi_em = make_mobi(tmp_path / "emoji.mobi", f"<html><body>{emoji_html}</body></html>", compressed=False)
    cfi_mem, _ = position_to_cfi(mobi_em, TextPlace(1, 0, 1))
    assert cfi_mem == "epubcfi(/6/2!/4/2/1:2)"

    # 3. Chrome drops NUL bytes in HTML5 body text (not replaced with U+FFFD).
    parsed_nul = _parse_html5_for_test("<p>A\x00B</p>")
    p_nul = next(c for c in parsed_nul.body.children if isinstance(c, _DomElem))
    assert isinstance(p_nul.children[0], _DomText) and p_nul.children[0].text == "AB"


def test_mobi_tables_match_html5_quirks_and_foliate(tmp_path: Path) -> None:
    cases = [
        (
            "p_align_table_closed",
            '<p align="center"><table><tr><td>Cell</td></tr></table></p><p>After.</p>',
            "epubcfi(/6/2!/4/4/1:0)",
        ),
        (
            "p_text_table_open",
            "<p>text<table><tr><td>Cell</td></tr></table><p>After.</p>",
            "epubcfi(/6/2!/4/4/1:0)",
        ),
        (
            "td_open_before_table_end",
            "<table><tr><td>Cell</table><p>After.</p>",
            "epubcfi(/6/2!/4/4/1:0)",
        ),
        (
            "td_p_text_td",
            "<table><tr><td><p>text<td>Cell2</td></tr></table><p>After.</p>",
            "epubcfi(/6/2!/4/4/1:0)",
        ),
    ]
    for name, body_html, expected_after_cfi in cases:
        mobi = make_mobi(tmp_path / f"{name}.mobi", f"<html><body>{body_html}</body></html>", compressed=False)
        book = read_mobi(mobi)
        after_sent = next(s for s in book.active_chapters[0].sentences if s.text == "After.")
        src = TextPlace(1, after_sent.anchor.paragraph, after_sent.anchor.char_start)
        cfi, pct = position_to_cfi(mobi, src)
        assert cfi == expected_after_cfi, f"{name}: got {cfi}, expected {expected_after_cfi}"
        back = cfi_to_position(mobi, expected_after_cfi, pct)
        assert back.match_kind is CfiMatchKind.EXACT and back.place.key == src.key

        parsed = _parse_html5_for_test(f"<html><body>{body_html}</body></html>")
        root_html = next(c for c in parsed.root.children if isinstance(c, _DomElem) and c.tag == "html")
        parsed_cfi = parse_cfi(cfi)
        assert parsed_cfi is not None
        node, off = _foliate_parts_to_node(root_html, [s.index for s in parsed_cfi.doc_steps], parsed_cfi.char_offset)
        assert isinstance(node, _DomText) and node.text == "After." and off == 0

    # Also check Cell2 in td_p_text_td is a sibling <td>, not nested inside <p>.
    mobi_td = make_mobi(
        tmp_path / "td_cell2.mobi",
        "<html><body><table><tr><td><p>text<td>Cell2</td></tr></table><p>After.</p></body></html>",
        compressed=False,
    )
    book_td = read_mobi(mobi_td)
    cell2 = next(s for s in book_td.active_chapters[0].sentences if "Cell2" in s.text)
    cfi_c2, _ = position_to_cfi(mobi_td, TextPlace(1, cell2.anchor.paragraph, cell2.anchor.char_start))
    assert cfi_c2 == "epubcfi(/6/2!/4/2/2/2/4/1:0)"


def test_layout_cache_key_includes_mtime(tmp_path: Path) -> None:
    import os
    from onmysayso_books.cfi import _load_layout
    from onmysayso_books.epub import EpubLimits

    p = tmp_path / "same_size.epub"
    p1 = make_epub3(tmp_path / "v1.epub", chapters=[("c1", "ch1.xhtml", "<p>Alpha.</p>")])
    p2 = make_epub3(tmp_path / "v2.epub", chapters=[("c1", "ch1.xhtml", "<p>Bravo.</p>")])
    b1, b2 = p1.read_bytes(), p2.read_bytes()
    assert len(b1) == len(b2)

    p.write_bytes(b1)
    st1 = p.stat()
    lay1 = _load_layout(p, include_skipped=False, limits=EpubLimits())
    assert lay1.book.active_chapters[0].sentences[0].text == "Alpha."

    p.write_bytes(b2)
    os.utime(p, ns=(st1.st_atime_ns, st1.st_mtime_ns + 1_000_000_000))
    assert p.stat().st_size == st1.st_size
    lay2 = _load_layout(p, include_skipped=False, limits=EpubLimits())
    assert lay2.book.active_chapters[0].sentences[0].text == "Bravo."


def test_kf8_never_writes_or_claims_exact_position(tmp_path: Path) -> None:
    from onmysayso_books.booklore import write_reading_place
    from onmysayso_books.mobi import is_kf8_file
    from onmysayso_books.place import PlaceError

    kf8 = make_mobi(
        tmp_path / "combo.azw3",
        "<html><body><p>Legacy text.</p></body></html>",
        kf8_html="<html><body><p>KF8 first sentence. KF8 second sentence.</p></body></html>",
        include_fdst=True,
        compressed=True,
    )
    assert is_kf8_file(kf8) is True

    # Reading aloud still works.
    book = read_mobi(kf8)
    assert "KF8 first sentence." in " ".join(s.text for s in book.active_chapters[0].sentences)

    # position_to_cfi refuses KF8.
    with pytest.raises(PlaceError, match="KF8/AZW3"):
        position_to_cfi(kf8, TextPlace(1, 0, 0))

    # cfi_to_position never claims exact for KF8.
    resolved = cfi_to_position(kf8, "epubcfi(/6/2!/4/2/1:0)", 50.0)
    assert resolved.match_kind is CfiMatchKind.PERCENTAGE
    assert resolved.place.exact is False
    assert "KF8/AZW3" in resolved.reason

    # write_reading_place never calls put_progress on KF8.
    class _ForbiddenShelf:
        def __init__(self) -> None:
            self.writes = 0

        def get_progress(self, _bid: str) -> object:
            raise AssertionError("should not even fetch progress for KF8")

        def put_progress(self, _bid: str, _prog: object) -> None:
            self.writes += 1
            raise AssertionError("KF8 must never write progress")

    shelf = _ForbiddenShelf()
    outcome = write_reading_place(shelf, "1", kf8, TextPlace(1, 0, 0, pct=25.0), before=None)  # type: ignore[arg-type]
    assert outcome.written is False and outcome.verified is False
    assert "KF8/AZW3" in outcome.reason
    assert shelf.writes == 0
