"""The link check of the website: it finds what is wrong, and the pages in ``site/`` pass it."""

from __future__ import annotations

from pathlib import Path

import pytest

from checks.site_links import BASE, REPO, anchors, problems

ROOT = Path(__file__).resolve().parents[2]


def _site(tmp_path: Path, body: str, name: str = "index.html") -> list[str]:
    site, tree = tmp_path / "site", tmp_path / "tree"
    (tree / "docs").mkdir(parents=True)
    (tree / "docs" / "a.md").write_text("# One `two` (three)\n\n```sh\n# not a heading\n```\n\n## Again\n\n## Again\n", encoding="utf-8")
    site.mkdir()
    own = BASE + ("" if name == "index.html" else name)
    (site / name).write_text(f'<link rel="canonical" href="{own}"><meta property="og:url" content="{own}"><p id="here">{body}</p>', encoding="utf-8")
    return problems(site, tree)


@pytest.mark.parametrize("href", ["#here", "index.html#here", REPO, f"{REPO}/issues", f"{REPO}/issues/12", f"{REPO}/blob/main/docs/a.md",
                                  f"{REPO}/blob/main/docs/a.md#one-two-three", f"{REPO}/blob/main/docs/a.md#again-1", f"{REPO}/tree/main/docs"])
def test_a_link_that_is_there_passes(tmp_path: Path, href: str) -> None:
    assert _site(tmp_path, f'<a href="{href}">x</a>') == []


@pytest.mark.parametrize("href", ["#gone", "gone.html", "/index.html", "../tree/docs/a.md", "http://example.org", f"{REPO}/blob/main/docs/b.md", f"{REPO}/blob/main/docs",
                                  f"{REPO}/blob/main/docs/a.md#not-a-heading", f"{REPO}/blob/other/docs/a.md", f"{REPO}/tree/main/docs/a.md", f"{REPO}/blob/main/../site/index.html",
                                  f"{REPO}/issues/{{{{issue:01-x}}}}", "https://github.com/bglusman/onmysayso-other"])
def test_a_link_that_is_not_there_is_named(tmp_path: Path, href: str) -> None:
    found = _site(tmp_path, f'<a href="{href}">x</a>')
    assert len(found) == 1 and found[0].startswith("index.html: ")


def test_nothing_is_loaded_from_elsewhere(tmp_path: Path) -> None:
    assert "elsewhere" in _site(tmp_path, '<img src="https://example.org/a.png">')[0]


def test_a_page_gives_its_own_address(tmp_path: Path) -> None:
    (tmp_path / "site").mkdir()
    (tmp_path / "site" / "a.html").write_text(f'<link rel="canonical" href="{BASE}b.html">', encoding="utf-8")
    assert len(problems(tmp_path / "site", tmp_path)) == 2


def test_a_folder_without_pages_does_not_pass(tmp_path: Path) -> None:
    assert problems(tmp_path, tmp_path)


def test_two_equal_headings_get_two_anchors() -> None:
    assert anchors("# A\n# A\n") == {"a", "a-1"}


def test_the_site_of_this_repository() -> None:
    assert problems(ROOT / "site", ROOT) == []
