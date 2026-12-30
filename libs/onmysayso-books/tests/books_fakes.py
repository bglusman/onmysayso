"""Shared EPUB builders and fake speech server for onmysayso-books tests.

Uses invented titles and words only (no personal names or copyrighted text).
"""

from __future__ import annotations

import struct
import urllib.parse
import zipfile
from collections.abc import AsyncGenerator, Callable
from pathlib import Path

from onmysayso_client.wyoming_client import WyomingError

from onmysayso_books.speak import SAMPLE_RATE

# Minimal valid 1x1 PNG (67 bytes).
TINY_PNG = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
    b"\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


def write_zip(path: Path, files: dict[str, bytes], *, symlinks: dict[str, str] | None = None) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            if name == "mimetype":
                zf.writestr(name, data, compress_type=zipfile.ZIP_STORED)
            else:
                zf.writestr(name, data)
        for name, target in (symlinks or {}).items():
            info = zipfile.ZipInfo(name)
            info.external_attr = 0o120777 << 16
            zf.writestr(info, target.encode("utf-8"))
    return path


def make_epub3(
    path: Path,
    *,
    title: str = "The Harbor Bell",
    author: str = "A. Lantern",
    language: str = "en",
    chapters: list[tuple[str, str, str]] | None = None,
    extra_files: dict[str, bytes] | None = None,
    include_cover: bool = True,
    landmarks: list[tuple[str, str, str]] | None = None,
    spine_attrs: dict[str, dict[str, str]] | None = None,
    extra_spine_refs: list[tuple[str, str]] | None = None,
    extra_manifest_items: list[tuple[str, str, str, str]] | None = None,
) -> Path:
    """Build an EPUB 3 archive. ``chapters`` is a list of ``(id, filename, xhtml_body)``."""
    if chapters is None:
        chapters = [
            ("c1", "ch1.xhtml", "<h1>One: The Fog</h1><p>The harbor bell rang at dawn. No ship moved in the bay.</p>"),
            ("c2", "ch2.xhtml", "<h1>Two: The Tide</h1><p>The tide turned slowly past the stone pier.</p>"),
        ]
    manifest_items = [
        '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
    ]
    if include_cover:
        manifest_items.append('<item id="cover-img" href="images/cover.png" media-type="image/png" properties="cover-image"/>')
    spine_items: list[str] = []
    toc_links: list[str] = []
    for item_id, fname, _body in chapters:
        manifest_items.append(f'<item id="{item_id}" href="text/{fname}" media-type="application/xhtml+xml"/>')
        attrs = (spine_attrs or {}).get(item_id, {})
        attr_str = "".join(f' {k}="{v}"' for k, v in attrs.items())
        spine_items.append(f'<itemref idref="{item_id}"{attr_str}/>')
        toc_links.append(f'<li><a href="text/{fname}">Title for {item_id}</a></li>')

    for item_id, href, mt, props in (extra_manifest_items or []):
        prop_attr = f' properties="{props}"' if props else ""
        manifest_items.append(f'<item id="{item_id}" href="{href}" media-type="{mt}"{prop_attr}/>')
    for idref, extra_attr in (extra_spine_refs or []):
        spine_items.append(f'<itemref idref="{idref}" {extra_attr}/>'.replace(" />", "/>"))

    lm_html = ""
    if landmarks:
        li = "".join(f'<li><a epub:type="{etype}" href="text/{href}">{label}</a></li>' for etype, href, label in landmarks)
        lm_html = f'<nav epub:type="landmarks"><ol>{li}</ol></nav>'

    opf = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        '<dc:identifier id="uid">urn:uuid:00000000-0000-0000-0000-000000000001</dc:identifier>'
        f'<dc:title>{title}</dc:title>'
        f'<dc:creator>{author}</dc:creator>'
        f'<dc:language>{language}</dc:language>'
        '</metadata>'
        f'<manifest>{"".join(manifest_items)}</manifest>'
        f'<spine>{"".join(spine_items)}</spine>'
        '</package>'
    )
    nav = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
        '<head><title>Navigation</title></head><body>'
        f'<nav epub:type="toc"><ol>{"".join(toc_links)}</ol></nav>'
        f'{lm_html}'
        '</body></html>'
    )
    container = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>'
        '</container>'
    )
    files: dict[str, bytes] = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": container.encode("utf-8"),
        "OEBPS/content.opf": opf.encode("utf-8"),
        "OEBPS/nav.xhtml": nav.encode("utf-8"),
    }
    if include_cover:
        files["OEBPS/images/cover.png"] = TINY_PNG
    for _item_id, fname, body in chapters:
        doc = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">'
            f'<head><title>Doc</title></head><body>{body}</body></html>'
        )
        files[f"OEBPS/text/{urllib.parse.unquote(fname)}"] = doc.encode("utf-8")
    if extra_files:
        files.update(extra_files)
    return write_zip(path, files)


def make_epub2(
    path: Path,
    *,
    title: str = "The Stone Lighthouse",
    author: str = "B. Beacon",
    language: str = "en",
) -> Path:
    """Build an EPUB 2 archive using NCX, OPF cover meta, and guide references."""
    container = (
        '<?xml version="1.0"?>'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        '<rootfiles><rootfile full-path="content.opf" media-type="application/oebps-package+xml"/></rootfiles>'
        '</container>'
    )
    opf = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="bookid">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        f'<dc:title>{title}</dc:title>'
        f'<dc:creator>{author}</dc:creator>'
        f'<dc:language>{language}</dc:language>'
        '<dc:identifier id="bookid">id-epub2-001</dc:identifier>'
        '<meta name="cover" content="cov"/>'
        '</metadata>'
        '<manifest>'
        '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
        '<item id="cov" href="cover.png" media-type="image/png"/>'
        '<item id="copy" href="copyright.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
        '<item id="notes" href="notes.xhtml" media-type="application/xhtml+xml"/>'
        '</manifest>'
        '<spine toc="ncx">'
        '<itemref idref="copy"/>'
        '<itemref idref="ch1"/>'
        '<itemref idref="notes"/>'
        '</spine>'
        '<guide>'
        '<reference type="copyright-page" title="Copyright" href="copyright.xhtml"/>'
        '<reference type="notes" title="Notes" href="notes.xhtml"/>'
        '</guide>'
        '</package>'
    )
    ncx = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">'
        '<navMap>'
        '<navPoint id="n1" playOrder="1"><navLabel><text>Copyright</text></navLabel><content src="copyright.xhtml"/></navPoint>'
        '<navPoint id="n2" playOrder="2"><navLabel><text>First Watch</text></navLabel><content src="ch1.xhtml"/></navPoint>'
        '<navPoint id="n3" playOrder="3"><navLabel><text>Endnotes</text></navLabel><content src="notes.xhtml"/></navPoint>'
        '</navMap></ncx>'
    )
    doctype = '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN" "http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">'
    files = {
        "mimetype": b"application/epub+zip",
        "META-INF/container.xml": container.encode("utf-8"),
        "content.opf": opf.encode("utf-8"),
        "toc.ncx": ncx.encode("utf-8"),
        "cover.png": TINY_PNG,
        "copyright.xhtml": (
            f'{doctype}<html><head><title>Copy</title></head><body><p>All rights reserved. ISBN 0-000-00000-0.</p></body></html>'
        ).encode("utf-8"),
        "ch1.xhtml": (
            f'{doctype}<html><head><title>Ch1</title></head><body>'
            '<p>The lantern flickered once.<sup>1</sup> Darkness held the coast.</p>'
            '</body></html>'
        ).encode("utf-8"),
        "notes.xhtml": (
            f'{doctype}<html><head><title>Notes</title></head><body><p>1. Historical note about oil lamps.</p></body></html>'
        ).encode("utf-8"),
    }
    return write_zip(path, files)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeSynthesizer:
    """Deterministic fake WyomingSynthesizer producing PCM proportional to text length."""

    def __init__(
        self,
        *,
        clock: FakeClock | None = None,
        ttfa_plan: list[float] | None = None,
        fail_on_call: int | None = None,
        retryable_error: bool = False,
        samples_per_char: int = 240,
        chunk_samples: int = 480,
    ) -> None:
        self.clock = clock
        self.ttfa_plan = list(ttfa_plan or [])
        self.fail_on_call = fail_on_call
        self.retryable_error = retryable_error
        self.samples_per_char = samples_per_char
        self.chunk_samples = chunk_samples
        self.calls: list[str] = []
        self.audio_format: tuple[int, int, int] | None = None

    async def synthesize_pcm(self, text: str, on_start: Callable[[], None] | None = None) -> AsyncGenerator[bytes]:
        call_num = len(self.calls) + 1
        self.calls.append(text)
        if self.fail_on_call is not None and call_num == self.fail_on_call:
            raise WyomingError("simulated server failure", retryable=self.retryable_error)

        delay = self.ttfa_plan.pop(0) if self.ttfa_plan else 0.05
        if self.clock is not None:
            self.clock.now += delay
        self.audio_format = (SAMPLE_RATE, 1, 2)
        if on_start is not None:
            on_start()

        n_samples = max(self.samples_per_char * max(len(text), 1), self.chunk_samples)
        # Non-zero deterministic amplitude keyed by call number so pieces are distinguishable.
        amp = 100 + (call_num * 37) % 5000
        pcm = struct.pack("<" + "h" * n_samples, *([amp] * n_samples))
        step = self.chunk_samples * 2
        for i in range(0, len(pcm), step):
            if self.clock is not None:
                self.clock.now += 0.005
            yield pcm[i:i + step]
