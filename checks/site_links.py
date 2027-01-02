"""Fail if a page of the website (``site/``) links to something that is not there.

    python -m checks.site_links                        # site/ against this checkout
    python -m checks.site_links SITE_DIR TREE_DIR      # another folder, against another checkout
    python -m checks.site_links --allow-placeholders   # while the issues have no numbers yet

Checked without a network: links between the pages with their anchors, links to files and headings of this repository on ``main``, the
address each page gives as its own (``BASE``), and that no page loads anything from elsewhere. Standard library only.
"""

from __future__ import annotations

import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

BASE = "https://onmysayso.org/"  # where the site lives; canonical and Open Graph addresses must begin with it
REPO = "https://github.com/bglusman/onmysayso"
NO_ADDRESS = "404.html"  # shown at any address, so it has none of its own, and its links start at a <base>
# Other sites that a page may link to. Adding one is a decision for the maintainer.
OUTSIDE = ("https://www.home-assistant.io/", "https://futureproofhomes.net/", "https://opencode.ai/")
_ISSUE = re.compile(r"/issues(?:/(?:\d+|new))?")
_PLACEHOLDER = re.compile(r"\{\{[^}]*\}\}")


class Page(HTMLParser):
    """What a page links to, what it loads, and what can be linked to in it."""

    def __init__(self, text: str) -> None:
        super().__init__()
        self.links: list[str] = []
        self.loads: list[str] = []
        self.ids: list[str] = []
        self.own: dict[str, str] = {}
        self.feed(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: v or "" for k, v in attrs}
        if "id" in a:
            self.ids.append(a["id"])
        if tag == "link" and a.get("rel") == "canonical":
            self.own["canonical"] = a.get("href", "")
        elif tag == "meta" and a.get("property") == "og:url":
            self.own["og:url"] = a.get("content", "")
        elif tag == "a" and "href" in a:
            self.links.append(a["href"])
        elif tag == "link" and "href" in a:
            self.loads.append(a["href"])
        elif "src" in a:
            self.loads.append(a["src"])


def anchors(markdown: str) -> set[str]:
    """The anchors GitHub gives to the headings of a Markdown file."""
    found: set[str] = set()
    fence = ""
    for line in markdown.splitlines():
        mark = re.match(r"\s*(```+|~~~+)", line)
        if mark and not fence:
            fence = mark[1]
        elif mark and mark[1].startswith(fence):
            fence = ""
        elif not fence and (heading := re.match(r"#{1,6}\s+(.*?)\s*#*\s*$", line)):
            text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading[1])
            slug = re.sub(r"[^\w\- ]", "", text.lower().replace("`", "")).replace(" ", "-")
            name, n = slug, 0
            while name in found:
                n += 1
                name = f"{slug}-{n}"
            found.add(name)
    return found


def _wrong_in_repo(link: str, tree: Path) -> str:
    """Why a link into the repository is wrong; "" when it is right."""
    rest = link.removeprefix(REPO)
    if rest in ("", "/") or _ISSUE.fullmatch(rest):
        return ""
    m = re.fullmatch(r"/(blob|tree)/main/([^#?]+)(?:#(.+))?", rest)
    if m is None:
        return "a link into the repository must be /blob/main/<file>, /tree/main/<folder> or an issue"
    kind, path, anchor = m[1], tree / unquote(m[2]), m[3]
    if not path.resolve().is_relative_to(tree.resolve()) or not (path.is_file() if kind == "blob" else path.is_dir()):
        return "no such file" if kind == "blob" else "no such folder"
    if anchor and (path.suffix != ".md" or anchor not in anchors(path.read_text(encoding="utf-8"))):
        return "no such heading"
    return ""


def _wrong(link: str, page: Path, site: Path, tree: Path, pages: dict[Path, Page]) -> str:
    if link == REPO or link.startswith(REPO + "/"):
        return _wrong_in_repo(link, tree)
    if link.startswith(OUTSIDE):
        return ""
    parts = urlsplit(link)
    if parts.scheme or parts.netloc:
        return "outside address that is not on the list"
    if parts.path.startswith("/"):
        return "must be relative, so that it works under /onmysayso/ too"
    target = (page.parent / unquote(parts.path)).resolve() if parts.path else page.resolve()
    if not target.is_relative_to(site.resolve()) or not target.is_file():
        return "no such file in the site"
    if parts.fragment and (target not in pages or parts.fragment not in pages[target].ids):
        return "no such place in that page"
    return ""


def problems(site: Path, tree: Path, *, allow_placeholders: bool = False) -> list[str]:
    files = sorted(site.rglob("*.html"))
    if not files:
        return [f"{site}: no pages"]
    pages = {f.resolve(): Page(f.read_text(encoding="utf-8")) for f in files}
    out: list[str] = []
    for f in files:
        name, page = f.relative_to(site).as_posix(), pages[f.resolve()]
        left = _PLACEHOLDER.findall(f.read_text(encoding="utf-8"))
        if left and not allow_placeholders:
            out.append(f"{name}: not filled in: {', '.join(sorted(set(left)))}")
        for link in page.links:
            if _PLACEHOLDER.search(link) and link.startswith(f"{REPO}/issues/"):
                continue
            if why := _wrong(link, f, site, tree, pages):
                out.append(f"{name}: {link}: {why}")
        for load in page.loads:
            if urlsplit(load).scheme or urlsplit(load).netloc:
                out.append(f"{name}: loads {load} from elsewhere")
            elif why := _wrong(load, f, site, tree, pages):
                out.append(f"{name}: {load}: {why}")
        out += [f"{name}: id {i} twice" for i in sorted({i for i in page.ids if page.ids.count(i) > 1})]
        if name != NO_ADDRESS:
            own = BASE + ("" if name == "index.html" else name)
            out += [f"{name}: {k} must be {own}" for k in ("canonical", "og:url") if page.own.get(k) != own]
    return out


def main(argv: list[str]) -> int:
    allow = "--allow-placeholders" in argv
    where = [a for a in argv if a != "--allow-placeholders"]
    if len(where) not in (0, 2) or any(a.startswith("-") for a in where):
        print(__doc__, file=sys.stderr)
        return 2
    root = Path(__file__).resolve().parents[1]
    site, tree = (Path(where[0]), Path(where[1])) if where else (root / "site", root)
    bad = problems(site, tree, allow_placeholders=allow)
    for b in bad:
        print(b)
    if not bad:
        print(f"site links: all {sum(len(Page(f.read_text(encoding='utf-8')).links) for f in site.rglob('*.html'))} links are right")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
