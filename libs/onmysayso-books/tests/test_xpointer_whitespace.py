"""Which text nodes ``text()[n]`` counts: KOReader's engine drops some that are only white space."""

from __future__ import annotations

from pathlib import Path

import pytest
from books_fakes import make_epub3
from onmysayso_books.mobi import read_book
from onmysayso_books.place import TextPlace, position_to_xpointer, xpointer_to_position


@pytest.mark.parametrize(("body", "xpointer"), [
    # white space before the first child of a block, and between blocks, is not counted
    ("<div>\n  <p>One bell.</p>\n  Second bell.\n</div>", "/body/DocFragment[1]/body/div/text().3"),
    ("<div>\n<p>One bell.</p> <p>Two bells.</p>Second bell.</div>", "/body/DocFragment[1]/body/div/text().0"),
    # between two inline elements it is
    ("<p> <b>One</b> <i>bell</i> rang. Second bell.</p>", "/body/DocFragment[1]/body/p/text()[2].7"),
    ("<div><p>One bell.</p><b>Two</b> <i>bells.</i> Second bell.</div>", "/body/DocFragment[1]/body/div/text()[2].1"),
    # as is any inside inline content with no block beside it
    ("<p><span> <br/>Second bell.</span></p>", "/body/DocFragment[1]/body/p/span/text()[2].0"),
    # and everything in pre is
    ("<pre> <b>One</b> Second bell.</pre>", "/body/DocFragment[1]/body/pre/text()[2].1"),
])
def test_text_nodes_are_numbered_as_the_device_numbers_them(tmp_path: Path, body: str, xpointer: str) -> None:
    path = make_epub3(tmp_path / "a.epub", title="Bells", author="X", chapters=[("c1", "ch1.xhtml", body)], include_cover=False)
    chapter = read_book(path).active_chapters[0]
    sentence = next(s for s in chapter.sentences if "Second bell" in s.text)
    here = xpointer_to_position(path, xpointer, 0.0)
    assert here.xpointer and here.sentence_id == sentence.id
    anchor = sentence.anchor
    at = anchor.char_start + sentence.text.index("Second")
    written = position_to_xpointer(path, TextPlace(chapter.index, anchor.paragraph, at))[0]
    assert xpointer_to_position(path, written, 0.0).sentence_id == sentence.id
    assert written.rsplit(".", 1)[0] == xpointer.rsplit(".", 1)[0]
