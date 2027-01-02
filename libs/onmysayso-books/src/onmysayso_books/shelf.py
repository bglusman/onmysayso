"""Local EPUB shelf for read-aloud streaming: search, DRM detection, chapter streaming, and saved place.

Uses ``onmysayso_books.read_epub`` (standard library only, safe zip/XML limits). Copy-protected ebooks (LCP or
non-obfuscated ``META-INF/encryption.xml``) are detected and refused honestly without attempting any workaround.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import struct
import threading
import time
import urllib.parse
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from onmysayso_client.settings import Endpoint, endpoint
from onmysayso_client.wyoming_client import WyomingSynthesizer

from onmysayso_books.epub import Book, EpubError, EpubLimits, read_epub, _safe_parse_xml
from onmysayso_books.speak import SAMPLE_RATE, SynthesizerLike, split_into_pieces

log = logging.getLogger(__name__)

_FONT_OBFUSCATION = frozenset({
    "http://www.idpf.org/2008/embedding",
    "http://ns.adobe.com/pdf/enc#RC",
})
_FONT_EXTS = (".ttf", ".otf", ".woff", ".woff2")
_LCP_LICENSE = "META-INF/license.lcpl"
_ENCRYPTION_XML = "META-INF/encryption.xml"


class EpubDrmError(EpubError):
    """Raised when an EPUB is copy-protected (DRM / LCP / encrypted content)."""


@dataclass(frozen=True)
class EbookEntry:
    item_id: str
    title: str
    author: str
    path: Path
    protected: bool = False


SHELF_KEYS = frozenset({"folder", "tts", "voice", "sample_rate"})


@dataclass(frozen=True)
class ShelfConfig:
    """EPUB files of the household that are read aloud on the device somebody asks at, with the voice of a Wyoming server."""

    folder: Path
    tts: Endpoint
    voice: str | None = None
    sample_rate: int = SAMPLE_RATE

    def open(self, places: Path) -> EbookShelf:
        """``places``: the file that keeps how far each book was heard."""
        return EbookShelf(self.folder, progress_path=places, synth_factory=lambda: WyomingSynthesizer(
            self.tts.host, self.tts.port, voice=self.voice, sample_rate=self.sample_rate))


def parse_shelf(raw: Any) -> ShelfConfig | None:
    """``media.ebooks`` of the household file; None without one. ValueError says what is wrong with it."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) - SHELF_KEYS or not isinstance(raw.get("tts"), dict):
        raise ValueError("media.ebooks must be an object with folder, tts (host and port of a Wyoming speech server), voice and sample_rate")
    folder, voice, rate = raw.get("folder"), raw.get("voice"), raw.get("sample_rate", SAMPLE_RATE)
    if not isinstance(folder, str) or not folder.strip():
        raise ValueError("media.ebooks.folder is required: where the EPUB files are")
    errors: list[str] = []
    tts = endpoint(raw, "tts", errors)
    if errors:
        raise ValueError(f"media.ebooks: {errors[0]}")
    if voice is not None and not (isinstance(voice, str) and voice.strip()):
        raise ValueError("media.ebooks.voice must be the name of a voice")
    if isinstance(rate, bool) or not isinstance(rate, int) or rate <= 0:
        raise ValueError("media.ebooks.sample_rate must be a positive whole number")
    return ShelfConfig(Path(folder).expanduser(), tts, voice, rate)


def _plain(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))


def _title_key(title: str) -> str:
    head = re.split(r": | - | \(", (title or "").strip(), maxsplit=1)[0]
    return re.sub(r"^(?:the|a|an) ", "", _plain(head))


def _wav_header(sample_rate: int) -> bytes:
    return (
        b"RIFF" + struct.pack("<I", 0) + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16)
        + b"data" + struct.pack("<I", 0)
    )


def _ebook_id(path: Path) -> str:
    return "eb-" + hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:12]


def is_drm_protected(path: Path, *, limits: EpubLimits | None = None) -> bool:
    """Return True if an EPUB carries LCP licensing or encrypted non-font content. Never attempts decryption."""
    lim = EpubLimits() if limits is None else limits
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = set(zf.namelist())
            if _LCP_LICENSE in names:
                return True
            if _ENCRYPTION_XML not in names:
                return False
            info = zf.getinfo(_ENCRYPTION_XML)
            if info.file_size > lim.max_file_bytes:
                return True
            raw = zf.read(_ENCRYPTION_XML)
        root = _safe_parse_xml(raw, lim, label=_ENCRYPTION_XML)
        for node in root.iter_nodes():
            if node.local != "encrypteddata":
                continue
            algorithm = ""
            uri = ""
            for sub in node.iter_nodes():
                if sub.local == "encryptionmethod":
                    algorithm = (sub.attr_local("algorithm") or sub.attr_local("Algorithm")).strip()
                elif sub.local == "cipherreference":
                    uri = urllib.parse.unquote(sub.attr_local("uri") or sub.attr_local("URI")).strip().lower()
            if algorithm in _FONT_OBFUSCATION and uri.endswith(_FONT_EXTS):
                continue
            return True
    except (zipfile.BadZipFile, OSError, EpubError):
        return False
    return False


def inside(folder: Path, path: Path) -> bool:
    """``path`` is a file that really lies in ``folder``: no ``..`` and no link that leads out of it."""
    try:
        return path.resolve(strict=True).is_relative_to(folder.resolve(strict=True)) and path.is_file()
    except (OSError, RuntimeError, ValueError):
        return False


def _read_metadata_fast(path: Path) -> tuple[str, str, bool]:
    """Read title, author, and DRM status without parsing every chapter."""
    protected = is_drm_protected(path)
    if protected:
        # Still try to read unencrypted OPF title/author so we can name the book honestly.
        try:
            with zipfile.ZipFile(path, "r") as zf:
                container = _safe_parse_xml(zf.read("META-INF/container.xml"), EpubLimits(), label="container.xml")
                opf_path = ""
                for n in container.iter_nodes():
                    if n.local == "rootfile":
                        opf_path = n.attr_local("full-path")
                        break
                if opf_path and opf_path in zf.namelist():
                    opf = _safe_parse_xml(zf.read(opf_path), EpubLimits(), label=opf_path)
                    title, author = "", ""
                    for n in opf.iter_nodes():
                        if n.local == "title" and not title:
                            title = n.text().strip()
                        elif n.local == "creator" and not author:
                            author = n.text().strip()
                    if title:
                        return title, author, True
        except (zipfile.BadZipFile, OSError, EpubError, KeyError) as exc:  # fall back to filename
            log.debug("could not read protected ebook metadata: %s", type(exc).__name__)
        return path.stem.replace("_", " ").strip(), "", True
    try:
        book = read_epub(path)
        return book.title or path.stem, ", ".join(book.authors), False
    except EpubError:
        return path.stem.replace("_", " ").strip(), "", False


def _synthesize_piece_sync(synth: SynthesizerLike, text: str) -> bytes:
    """Run an async ``SynthesizerLike.synthesize_pcm`` call synchronously in its own event loop."""
    async def collect() -> bytes:
        buf = bytearray()
        async for chunk in synth.synthesize_pcm(text):
            buf.extend(chunk)
        return bytes(buf)

    return asyncio.run(collect())


class EbookShelf:
    """Directory of local EPUB files with saved reading positions (0600 JSON)."""

    def __init__(self, root: Path | None = None, *, progress_path: Path | None = None,
                 entries: list[EbookEntry] | None = None,
                 synth_factory: Callable[[], SynthesizerLike] | None = None,
                 sample_rate: int = SAMPLE_RATE) -> None:
        self.root = root
        self.progress_path = progress_path
        self._explicit_entries = entries
        self._synth_factory = synth_factory
        self.sample_rate = sample_rate
        self._lock = threading.Lock()
        self._progress: dict[str, dict[str, Any]] = {}
        self._cache: list[EbookEntry] | None = None
        self._marks: dict[tuple[str, int, str], tuple[int, list[tuple[float, int]]]] = {}  # (item, chapter, stream) -> (chapters, [(second, sentence)])
        if progress_path is not None and progress_path.exists():
            try:
                raw = json.loads(progress_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._progress = {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}
            except (OSError, ValueError):
                log.warning("could not read ebook progress file")

    def problem(self) -> str:
        """Why no book can be read aloud, "" when nothing is known to stand in the way."""
        return "" if self.root is None or self.root.is_dir() else f"there is no folder {self.root}: no ebook can be read aloud"

    def list_books(self) -> list[EbookEntry]:
        if self._explicit_entries is not None:
            return list(self._explicit_entries)
        if self._cache is not None:
            return list(self._cache)
        if self.root is None or not self.root.is_dir():
            return []
        found: list[EbookEntry] = []
        for path in sorted(self.root.rglob("*.epub")):
            if not inside(self.root, path):
                continue
            title, author, protected = _read_metadata_fast(path)
            found.append(EbookEntry(_ebook_id(path), title, author, path, protected=protected))
        self._cache = found
        return list(found)

    def refresh(self) -> list[EbookEntry]:
        self._cache = None
        return self.list_books()

    def get(self, item_id: str) -> EbookEntry | None:
        return next((e for e in self.list_books() if e.item_id == item_id), None)

    def search(self, query: str, limit: int = 4) -> list[EbookEntry]:
        raw = (query or "").strip()
        if not raw:
            return []
        title_part, by, author_part = raw.rpartition(" by ")
        q_key = _title_key(title_part if by else raw)
        q_plain = _plain(title_part if by else raw)
        author_tokens = set(_plain(author_part).split()) if by else set()
        exact: list[EbookEntry] = []
        partial: list[EbookEntry] = []
        for entry in self.list_books():
            t_key = _title_key(entry.title)
            t_plain = _plain(entry.title)
            a_tokens = set(_plain(entry.author).split())
            author_ok = not author_tokens or bool(author_tokens & a_tokens)
            if t_key == q_key and author_ok:
                exact.append(entry)
            elif q_plain and f" {q_plain} " in f" {t_plain} " and author_ok:
                partial.append(entry)
        return (exact + partial)[:limit]

    def get_progress(self, item_id: str) -> dict[str, Any]:
        with self._lock:
            return dict(self._progress.get(item_id) or {})

    def save_progress(self, item_id: str, *, chapter_index: int, sentence_index: int = 0,
                      position_s: float = 0.0, total_chapters: int = 0, pct: float | None = None,
                      finished: bool = False) -> None:
        with self._lock:
            self._progress[item_id] = {
                "chapter_index": max(0, int(chapter_index)),
                "sentence_index": max(0, int(sentence_index)),
                "position_s": round(max(0.0, float(position_s)), 1),
                "total_chapters": max(0, int(total_chapters)),
                "at": round(time.time(), 1),
                "pct": round(float(pct), 2) if pct is not None else None,
                "finished": bool(finished),
            }
            snapshot = dict(self._progress)
        if self.progress_path is None:
            return
        try:
            self.progress_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.progress_path.with_suffix(self.progress_path.suffix + ".tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(snapshot, fh, separators=(",", ":"))
            os.replace(tmp, self.progress_path)
        except OSError as exc:
            log.warning("could not save ebook progress: %s", type(exc).__name__)

    def heard(self, item_id: str, chapter_index: int, position_s: float, *, ended: bool, marks_key: str = "") -> None:
        """So far was this chapter heard: kept as the beginning of the sentence, or of the next chapter once it has ended."""
        with self._lock:
            chapters, marks = self._marks.get((item_id, chapter_index, marks_key), (0, []))
            sentence = max((i for at, i in list(marks) if at <= position_s), default=None)
        if ended:  # after the last one, the book begins again
            self.save_progress(item_id, chapter_index=(chapter_index + 1) % max(1, chapters), total_chapters=chapters,
                               finished=chapter_index + 1 >= chapters > 0)
        elif sentence is not None:
            self.save_progress(item_id, chapter_index=chapter_index, sentence_index=sentence, position_s=position_s, total_chapters=chapters)

    def read_book(self, entry: EbookEntry) -> Book:
        if self.root is not None and not inside(self.root, entry.path):
            raise EpubError("That file is not in the ebook folder.")
        if entry.protected or is_drm_protected(entry.path):
            raise EpubDrmError("This ebook is copy-protected (DRM), so I cannot read it aloud.")
        return read_epub(entry.path)

    def chapter_plan(self, entry: EbookEntry, *, chapter_index: int | None = None,
                     marks_key: str = "") -> tuple[int, int]:
        """Validate DRM and readable chapters and return ``(chapter_index, total_chapters)`` without synthesizing audio."""
        book = self.read_book(entry)
        chapters = list(book.active_chapters)
        if not chapters:
            raise EpubError("This ebook has no readable chapters.")
        saved = self.get_progress(entry.item_id)
        ch_idx = int(saved.get("chapter_index", 0)) if chapter_index is None else int(chapter_index)
        ch_idx = max(0, min(ch_idx, len(chapters) - 1))
        if marks_key:
            same = ch_idx == int(saved.get("chapter_index", 0))
            sent_idx = max(0, int(saved.get("sentence_index", 0)) if same else 0)
            if sent_idx >= len(chapters[ch_idx].sentences):
                sent_idx = 0
            with self._lock:
                self._marks = {k: v for k, v in self._marks.items() if not (k[0] == entry.item_id and k[2] == marks_key)} | {
                    (entry.item_id, ch_idx, marks_key): (len(chapters), [(0.0, sent_idx)])
                }
        return ch_idx, len(chapters)

    def stream_chapter(
        self,
        entry: EbookEntry,
        *,
        chapter_index: int | None = None,
        sentence_index: int | None = None,
        synth: SynthesizerLike | None = None,
        marks_key: str = "",
        on_done: Callable[[float], None] | None = None,
    ) -> tuple[str, Iterator[bytes], int, int]:
        """Return ``(content_type, wav_chunk_iter, chapter_index, total_chapters)`` for reading ``entry`` aloud.

        Raises ``EpubDrmError`` for protected ebooks. The place is kept by ``heard``: what is made is ahead of what is heard.
        """
        book = self.read_book(entry)
        chapters = list(book.active_chapters)
        if not chapters:
            raise EpubError("This ebook has no readable chapters.")
        saved = self.get_progress(entry.item_id)
        ch_idx = int(saved.get("chapter_index", 0)) if chapter_index is None else int(chapter_index)
        ch_idx = max(0, min(ch_idx, len(chapters) - 1))
        same = ch_idx == int(saved.get("chapter_index", 0))  # the saved sentence is one of the saved chapter
        sent_idx = max(0, (int(saved.get("sentence_index", 0)) if same else 0) if sentence_index is None else int(sentence_index))
        speaker = synth or (self._synth_factory() if self._synth_factory is not None else None)
        if speaker is None:
            raise EpubError("No voice synthesizer is configured to read ebooks aloud.")
        rate = int(getattr(speaker, "sample_rate", self.sample_rate) or self.sample_rate)
        chapter = chapters[ch_idx]
        sentences = list(chapter.sentences)
        if sent_idx >= len(sentences):
            sent_idx = 0

        marks: list[tuple[float, int]] = [(0.0, sent_idx)]
        with self._lock:
            self._marks = {k: v for k, v in self._marks.items() if not (k[0] == entry.item_id and k[2] == marks_key)} | {
                (entry.item_id, ch_idx, marks_key): (len(chapters), marks)
            }

        def generate() -> Iterator[bytes]:
            yield _wav_header(rate)
            pos_s = 0.0
            # Announce the chapter title once when starting at sentence 0.
            if sent_idx == 0 and chapter.title and not (sentences and _plain(sentences[0].text) == _plain(chapter.title)):
                pcm = _synthesize_piece_sync(speaker, chapter.title)
                if pcm:
                    yield pcm
                    pos_s += len(pcm) / (2 * rate)
            for idx in range(sent_idx, len(sentences)):
                marks.append((pos_s, idx))
                for piece in split_into_pieces(sentences[idx].text):
                    if not piece.strip():
                        continue
                    pcm = _synthesize_piece_sync(speaker, piece)
                    if pcm:
                        yield pcm
                        pos_s += len(pcm) / (2 * rate)
            if on_done is not None:
                on_done(pos_s)

        return "audio/wav", generate(), ch_idx, len(chapters)
