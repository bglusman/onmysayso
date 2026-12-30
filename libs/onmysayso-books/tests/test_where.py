"""Tests for onmysayso_books.where: time <-> text lookups and typo-tolerant phrase search."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from books_fakes import FakeSynthesizer, make_epub3

from onmysayso_books.epub import read_epub
from onmysayso_books.place import TextPlace
from onmysayso_books.speak import SpeakOptions, synthesize_book_async
from onmysayso_books.where import at_chapter, at_percent, at_place, at_second, find_phrase, load_map


def _build_map(tmp_path: Path):
    epub = make_epub3(
        tmp_path / "book.epub",
        chapters=[
            (
                "c1",
                "ch1.xhtml",
                "<h1>First Light</h1>"
                "<p>The brass bell rang loudly. The harbor lantern shone through mist. Silence returned.</p>",
            ),
            (
                "c2",
                "ch2.xhtml",
                "<h1>Second Watch</h1>"
                "<p>Far away, the brass bell rang again across the cold water.</p>",
            ),
        ],
    )
    book = read_epub(epub)
    work = tmp_path / "work"
    opts = SpeakOptions(sentence_pause_s=0.40, paragraph_pause_s=0.80, chapter_pause_s=1.0)
    asyncio.run(synthesize_book_async(book, work, FakeSynthesizer(), options=opts))
    return load_map(work)


def test_at_second_exact_pause_end_and_negative(tmp_path: Path) -> None:
    entries = _build_map(tmp_path)
    first, second = entries[0], entries[1]

    loc_mid = at_second(entries, (first.start_s + first.end_s) / 2)
    assert loc_mid is not None and not loc_mid.in_pause
    assert loc_mid.sentence_id == first.id and loc_mid.chapter_index == 1

    # Inside the pause gap between sentence 0 and sentence 1.
    gap = (first.end_s + second.start_s) / 2
    loc_gap = at_second(entries, gap)
    assert loc_gap is not None and loc_gap.in_pause and loc_gap.sentence_id == first.id

    # Past end clamps to last entry.
    loc_end = at_second(entries, entries[-1].end_s + 50.0)
    assert loc_end is not None and loc_end.in_pause and loc_end.sentence_id == entries[-1].id

    with pytest.raises(ValueError):
        at_second(entries, -0.1)


def test_at_percent_and_at_chapter(tmp_path: Path) -> None:
    entries = _build_map(tmp_path)
    start = at_percent(entries, 0.0)
    end = at_percent(entries, 100.0)
    mid = at_percent(entries, 50.0)
    assert start is not None and start.second == entries[0].start_s
    assert end is not None and end.sentence_id == entries[-1].id
    assert mid is not None and 0.0 <= mid.pct <= 100.0

    with pytest.raises(ValueError):
        at_percent(entries, 100.1)

    ch2_by_num = at_chapter(entries, 2)
    ch2_by_str = at_chapter(entries, "2")
    ch2_by_title = at_chapter(entries, "for c2")
    assert ch2_by_num == ch2_by_str == ch2_by_title
    assert ch2_by_num is not None and ch2_by_num.chapter_index == 2
    assert at_chapter(entries, 99) is None


def test_find_phrase_returns_all_occurrences_with_typos_and_context(tmp_path: Path) -> None:
    entries = _build_map(tmp_path)

    # Exact match occurring twice in different chapters.
    hits = find_phrase(entries, "brass bell rang")
    assert len(hits) == 2
    assert [h.chapter_index for h in hits] == [1, 2]
    assert hits[0].errors == 0 and hits[1].errors == 0
    assert "loudly" in hits[0].context and "cold water" in hits[1].context
    assert hits[0].second < hits[1].second

    # Typo-tolerant query still finds BOTH occurrences.
    fuzzy = find_phrase(entries, "bras bel rang")
    assert len(fuzzy) == 2
    assert all(h.errors >= 1 for h in fuzzy)

    # Cross-sentence phrase matches cleanly.
    cross = find_phrase(entries, "shone through mist silence returned")
    assert len(cross) == 1
    assert cross[0].chapter_index == 1

    # Absent phrase returns empty list.
    assert find_phrase(entries, "emerald submarine") == []


def test_at_place_returns_none_when_place_has_no_sound_yet(tmp_path: Path) -> None:
    epub = make_epub3(
        tmp_path / "partial.epub",
        chapters=[
            ("c1", "ch1.xhtml", "<p>Chapter one sentence A. Chapter one sentence B.</p>"),
            ("c2", "ch2.xhtml", "<p>Chapter two sentence A. Chapter two sentence B.</p>"),
        ],
    )
    book = read_epub(epub)
    work = tmp_path / "work"
    # Only synthesize chapter 1; chapter 2 has no sound yet.
    asyncio.run(synthesize_book_async(book, work, FakeSynthesizer(), options=SpeakOptions(chapters=frozenset({1}))))
    entries = load_map(work)

    ch2_sent = book.active_chapters[1].sentences[0]
    place_ch2_exact = TextPlace(
        chapter_index=2,
        paragraph=ch2_sent.anchor.paragraph,
        char=ch2_sent.anchor.char_start,
        sentence_id=ch2_sent.id,
        pct=ch2_sent.pct_start,
        exact=True,
    )
    assert at_place(entries, place_ch2_exact) is None

    # Exact place without sentence_id in an un-synthesized chapter also returns None (never clamps to chapter 1).
    place_ch2_coords = TextPlace(chapter_index=2, paragraph=0, char=0, pct=ch2_sent.pct_start, exact=True)
    assert at_place(entries, place_ch2_coords) is None

    # Approximate place past synthesized percent range also returns None.
    place_ch2_approx = TextPlace(chapter_index=2, paragraph=0, char=0, pct=95.0, exact=False)
    assert at_place(entries, place_ch2_approx) is None

    # Only chapter 2 synthesized: exact or approx place in chapter 1 must also return None (never jumps to chapter 2).
    work2 = tmp_path / "work2"
    asyncio.run(synthesize_book_async(book, work2, FakeSynthesizer(), options=SpeakOptions(chapters=frozenset({2}))))
    entries2 = load_map(work2)
    ch1_sent = book.active_chapters[0].sentences[0]
    assert at_place(entries2, TextPlace(1, 0, 0, sentence_id=ch1_sent.id, pct=0.0, exact=True)) is None
    assert at_place(entries2, TextPlace(1, 0, 0, pct=5.0, exact=False)) is None


def test_at_percent_returns_none_when_percent_has_no_sound_yet(tmp_path: Path) -> None:
    epub = make_epub3(
        tmp_path / "partial_pct.epub",
        chapters=[
            ("c1", "ch1.xhtml", "<p>Chapter one has words enough for a third.</p>"),
            ("c2", "ch2.xhtml", "<p>Chapter two has words enough for a third.</p>"),
            ("c3", "ch3.xhtml", "<p>Chapter three has words enough for a third.</p>"),
        ],
    )
    book = read_epub(epub)

    # Only chapter 1 synthesized (0..~33%): 80% has no sound yet.
    w1 = tmp_path / "w1"
    asyncio.run(synthesize_book_async(book, w1, FakeSynthesizer(), options=SpeakOptions(chapters=frozenset({1}))))
    e1 = load_map(w1)
    assert at_percent(e1, 10.0) is not None
    assert at_percent(e1, 80.0) is None

    # Only chapter 3 synthesized (~66..100%): 10% has no sound yet.
    w3 = tmp_path / "w3"
    asyncio.run(synthesize_book_async(book, w3, FakeSynthesizer(), options=SpeakOptions(chapters=frozenset({3}))))
    e3 = load_map(w3)
    assert at_percent(e3, 10.0) is None
    assert at_percent(e3, 90.0) is not None

    # Chapters 1 and 3 synthesized (chapter 2 gap around 50%): 50% has no sound yet.
    w13 = tmp_path / "w13"
    asyncio.run(synthesize_book_async(book, w13, FakeSynthesizer(), options=SpeakOptions(chapters=frozenset({1, 3}))))
    e13 = load_map(w13)
    assert at_percent(e13, 50.0) is None
