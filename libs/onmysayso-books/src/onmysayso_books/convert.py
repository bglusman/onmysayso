"""A MOBI or AZW3 file the reader here cannot unpack (Huffman-compressed ones, odd ones) is made into a private EPUB copy by
Calibre's ``ebook-convert``, when that is installed. Calibre (GPL-3.0) is run as a program of its own, never bundled. The
original is not touched, and a protected (DRM) book is refused before it gets here."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

from onmysayso_books.speak import write_private_bytes

CONVERT_TIMEOUT = 60.0
MAX_BOOK_BYTES = 50 * 1024 * 1024
KEPT_COPIES = 5
_MAC_APP = "/Applications/calibre.app/Contents/MacOS/ebook-convert"


class ConversionError(RuntimeError):
    """The message is for the person who asked."""


def find_converter() -> tuple[str, ...]:
    found = shutil.which("ebook-convert") or (_MAC_APP if Path(_MAC_APP).is_file() else "")
    return (found,) if found else ()


class Converter:
    def __init__(self, cache: Path, command: Sequence[str] | None = None, *, timeout: float = CONVERT_TIMEOUT) -> None:
        self.cache, self.timeout = cache, timeout
        self.command = tuple(find_converter() if command is None else command)

    def epub_of(self, path: Path) -> Path:
        if not self.command:
            raise ConversionError("That book is in a format I can't read by myself. With Calibre installed on this computer I could.")
        if path.stat().st_size > MAX_BOOK_BYTES:
            raise ConversionError("That book is too large for me to convert.")
        data = path.read_bytes()
        target = self.cache / f"{hashlib.sha256(data).hexdigest()[:24]}.epub"
        if target.is_file():
            return target
        self.cache.mkdir(parents=True, exist_ok=True, mode=0o700)
        with tempfile.TemporaryDirectory(dir=self.cache) as work:  # private, and gone afterwards
            source, made = Path(work, "book" + (path.suffix.lower() or ".mobi")), Path(work, "book.epub")
            write_private_bytes(source, data)
            try:
                done = subprocess.run([*self.command, str(source), str(made)], cwd=work, stdin=subprocess.DEVNULL,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=self.timeout, check=False)
            except subprocess.TimeoutExpired:
                raise ConversionError("Converting that book took too long, so I stopped.") from None
            except OSError:
                raise ConversionError("The book converter on this computer does not start.") from None
            if done.returncode != 0 or not made.is_file() or made.stat().st_size > MAX_BOOK_BYTES:
                raise ConversionError("That book could not be converted into something I can read.")
            write_private_bytes(target, made.read_bytes())
        for old in sorted((p for p in self.cache.glob("*.epub") if p != target), key=lambda p: p.stat().st_mtime)[:-(KEPT_COPIES - 1)]:
            old.unlink(missing_ok=True)
        return target
