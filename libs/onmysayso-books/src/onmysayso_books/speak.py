"""Resumable sentence-to-speech synthesis over Wyoming TTS with exact audio-measured timestamps."""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import logging
import os
import re
import threading
import time
import wave
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol

from onmysayso_client.wyoming_client import WyomingError, WyomingSynthesizer

from onmysayso_books.epub import Book, Chapter, Sentence
from onmysayso_books.place import TextPlace, choose_start_sentence

SAMPLE_RATE = 24000
CHANNELS = 1
SAMPLE_WIDTH = 2
BYTES_PER_FRAME = CHANNELS * SAMPLE_WIDTH
BYTES_PER_SECOND = SAMPLE_RATE * BYTES_PER_FRAME
EMPTY_SENTENCE_SILENCE_S = 0.50

DIR_MODE = 0o700
FILE_MODE = 0o600
MAX_EMPTY_AUDIO_STREAK = 3

_LOGGER = logging.getLogger(__name__)
_TMP_SEQ = itertools.count(1)
_APPEND_LOCK = threading.Lock()


class SpeakError(RuntimeError):
    """Raised when synthesis or audio assembly fails."""


class SynthesizerLike(Protocol):
    audio_format: tuple[int, int, int] | None

    def synthesize_pcm(self, text: str, on_start: Callable[[], None] | None = None) -> AsyncGenerator[bytes, None]: ...


@dataclass(frozen=True)
class SpeakOptions:
    sentence_pause_s: float = 0.30
    paragraph_pause_s: float = 0.75
    chapter_pause_s: float = 1.50
    max_piece_chars: int = 240
    chapters: frozenset[int] | None = None  # the numbers that `inspect` shows
    from_percent: float = 0.0
    from_sentence_id: str | None = None
    max_hours: float | None = None
    gentle: bool = False
    gentle_ttfa_floor_s: float = 0.50
    gentle_rtf_floor: float = 2.0
    gentle_min_wait_s: float = 2.0
    gentle_max_wait_s: float = 60.0
    max_retries: int = 3
    retry_wait_s: float = 1.0
    voice: str | None = None
    speaker: str | None = None
    include_skipped: bool = False


@dataclass(frozen=True)
class SpokenSentence:
    """Speech PCM, exact duration, and reading place for one sentence."""

    chapter_index: int
    chapter_title: str
    sentence: Sentence
    pcm: bytes
    duration_s: float
    place: TextPlace
    pause_before_s: float = 0.0
    synthesized_pieces: int = 0
    reused_pieces: int = 0


@dataclass(frozen=True)
class ChapterAudio:
    chapter_index: int
    title: str
    wav_path: Path
    map_path: Path
    start_s: float
    duration_s: float
    sentence_count: int


@dataclass
class SpeakResult:
    work_dir: Path
    map_path: Path
    chapters: list[ChapterAudio] = field(default_factory=list)
    synthesized_pieces: int = 0
    reused_pieces: int = 0
    skipped_chapters: int = 0
    run_audio_s: float = 0.0
    total_audio_s: float = 0.0
    stopped_early: bool = False
    stop_reason: str = ""
    gentle_waits: int = 0
    gentle_wait_s: float = 0.0


def check_dir_writable(path: Path, *, label: str = "folder") -> None:
    """Verify ``path`` (or its nearest existing ancestor) is a writable directory without changing its mode."""
    target = path
    while not target.exists():
        parent = target.parent
        if parent == target:
            break
        target = parent
    if not target.is_dir():
        raise SpeakError(f"{label} is not a directory: {target}")
    probe = target / f".onmysayso-write-check-{os.getpid()}-{next(_TMP_SEQ)}"
    try:
        fd = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL, FILE_MODE)
    except OSError as exc:
        raise SpeakError(f"{label} is not writable: {target}") from exc
    else:
        os.close(fd)
        probe.unlink(missing_ok=True)


def ensure_private_dir(path: Path) -> Path:
    """Create missing directories with mode ``0o700`` without changing the mode of any existing directory."""
    if path.exists():
        if not path.is_dir():
            raise OSError(f"not a directory: {path}")
        return path
    missing: list[Path] = []
    cur = path
    while not cur.exists():
        missing.append(cur)
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    for d in reversed(missing):
        try:
            d.mkdir(mode=DIR_MODE)
        except FileExistsError:
            if not d.is_dir():
                raise OSError(f"not a directory: {d}") from None
        else:
            os.chmod(d, DIR_MODE)
    return path


def write_private_bytes(path: Path, data: bytes, *, sync: bool = True) -> None:
    ensure_private_dir(path.parent)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{next(_TMP_SEQ)}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, FILE_MODE)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            if sync:
                os.fsync(fh.fileno())
        os.chmod(tmp, FILE_MODE)
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def write_private_text(path: Path, text: str, *, sync: bool = True) -> None:
    write_private_bytes(path, text.encode("utf-8"), sync=sync)


def append_private_line(path: Path, line: str) -> None:
    ensure_private_dir(path.parent)
    payload = (line if line.endswith("\n") else line + "\n").encode("utf-8")
    with _APPEND_LOCK:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, FILE_MODE)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)


def parse_chapter_spec(spec: str) -> frozenset[int]:
    """Parse ``'1-3'``, ``'2'``, or ``'1,3-5'`` into 1-based chapter numbers."""
    result: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            bounds = token.split("-", 1)
            if len(bounds) != 2 or not bounds[0].strip().isdigit() or not bounds[1].strip().isdigit():
                raise ValueError(f"invalid chapter range: {token!r}")
            lo, hi = int(bounds[0].strip()), int(bounds[1].strip())
            if lo < 1 or hi < lo:
                raise ValueError(f"invalid chapter range: {token!r}")
            result.update(range(lo, hi + 1))
        else:
            if not token.isdigit() or int(token) < 1:
                raise ValueError(f"invalid chapter number: {token!r}")
            result.add(int(token))
    if not result:
        raise ValueError("chapter spec is empty")
    return frozenset(result)


def load_pronunciations(path: str | Path) -> list[tuple[str, str]]:
    """Load ``word = say it like this`` rules from a UTF-8 file (``#`` comments allowed)."""
    rules: list[tuple[str, str]] = []
    for lineno, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise SpeakError(f"pronunciation line {lineno} missing '=': {line!r}")
        src, dst = line.split("=", 1)
        src = src.strip()
        dst = dst.strip()
        if not src:
            continue
        rules.append((src, dst))
    return rules


def compile_pronunciations(rules: list[tuple[str, str]]) -> Callable[[str], str]:
    """Compile rules into a single-pass case-insensitive whole-word replacer."""
    if not rules:
        return lambda text: text
    # Longest key first so multi-word phrases win over shorter words inside them.
    mapping: dict[str, str] = {}
    ordered: list[str] = []
    for src, dst in sorted(rules, key=lambda pair: len(pair[0]), reverse=True):
        key = src.lower()
        if key not in mapping:
            mapping[key] = dst
            ordered.append(src)
    pattern = re.compile(
        r"(?<![A-Za-z0-9'])(?:" + "|".join(re.escape(src) for src in ordered) + r")(?![A-Za-z0-9'])",
        re.IGNORECASE,
    )
    return lambda text: pattern.sub(lambda m: mapping[m.group(0).lower()], text)


def split_into_pieces(text: str, max_chars: int = 240) -> list[str]:
    """Split long text on natural clause boundaries so each piece stays near ``max_chars``."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return [cleaned]

    pieces: list[str] = []
    remaining = cleaned
    while len(remaining) > max_chars:
        window = remaining[: max_chars + 1]
        cut = -1
        for sep_re in (r"[;:—]\s+", r"--\s+", r",\s+"):
            matches = list(re.finditer(sep_re, window))
            if matches:
                last = matches[-1]
                # Avoid tiny leading fragments when a better break exists later.
                if last.end() >= max_chars // 4 or len(matches) == 1:
                    cut = last.end()
                    break
        if cut <= 0:
            ws = window.rfind(" ")
            cut = ws + 1 if ws > 0 else max_chars
        head = remaining[:cut].strip()
        if head:
            pieces.append(head)
        remaining = remaining[cut:].strip()
    if remaining:
        pieces.append(remaining)
    return pieces


def _silence_bytes(seconds: float) -> bytes:
    if seconds <= 0:
        return b""
    frames = round(seconds * SAMPLE_RATE)
    return b"\x00" * (frames * BYTES_PER_FRAME)


def _has_speakable_text(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


def book_content_id(book: Book) -> str:
    """Return a stable content identity for ``book`` (EPUB SHA-256 or deterministic text hash)."""
    if book.content_id:
        return book.content_id
    h = hashlib.sha256()
    h.update(f"{book.title}|{book.author}|{book.language}|{book.identifier}".encode("utf-8"))
    for ch in book.chapters:
        h.update(f"|{ch.index}:{ch.spine_path}:{ch.title}".encode("utf-8"))
        for s in ch.sentences:
            h.update(f"|{s.id}:{s.text}".encode("utf-8"))
    return h.hexdigest()


def _check_work_book(work: Path, book: Book) -> str:
    bid = book_content_id(book)
    marker = work / "book.json"
    if marker.is_file():
        try:
            existing = json.loads(marker.read_text(encoding="utf-8"))
        except ValueError:
            existing = {}
        existing_id = existing.get("book_id")
        if existing_id and existing_id != bid:
            raise SpeakError("work folder already belongs to a different book")
    if not marker.is_file():
        write_private_text(marker, json.dumps({"book_id": bid}, ensure_ascii=False) + "\n")
    return bid


def _piece_digest(text: str, voice: str | None, speaker: str | None) -> str:
    h = hashlib.sha256()
    h.update(f"{SAMPLE_RATE}|{voice or ''}|{speaker or ''}|{text}".encode("utf-8"))
    return h.hexdigest()[:16]


def _chapter_signature(
    chapter: Chapter,
    sentence_plan: list[tuple[Sentence, list[tuple[str, str]]]],
    options: SpeakOptions,
) -> str:
    h = hashlib.sha256()
    h.update(
        f"{chapter.index}|{chapter.title}|{SAMPLE_RATE}|{options.sentence_pause_s}|{options.paragraph_pause_s}|{options.chapter_pause_s}".encode("utf-8")
    )
    for sent, pieces in sentence_plan:
        h.update(f"|{sent.id}:".encode("utf-8"))
        for _spoken, digest in pieces:
            h.update(f"{digest},".encode("utf-8"))
    return h.hexdigest()


def _wav_duration_s(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        if (wf.getframerate(), wf.getnchannels(), wf.getsampwidth()) != (SAMPLE_RATE, CHANNELS, SAMPLE_WIDTH):
            raise SpeakError(f"{wav_path}: unexpected WAV format")
        return wf.getnframes() / wf.getframerate()


class _GentleController:
    def __init__(self, options: SpeakOptions) -> None:
        self._opts = options
        self._baseline_ttfa: float | None = None
        self._baseline_rtf: float | None = None
        self._current_wait: float = 0.0

    def record(self, ttfa_s: float, total_s: float, audio_s: float) -> float:
        rtf = total_s / max(audio_s, 0.001)
        if self._baseline_ttfa is None:
            self._baseline_ttfa = max(ttfa_s, 0.01)
            self._baseline_rtf = max(rtf, 0.05)
            # First call may itself be slow if another caller is already keeping the server busy.
            if ttfa_s > self._opts.gentle_ttfa_floor_s or rtf > self._opts.gentle_rtf_floor:
                self._current_wait = self._opts.gentle_min_wait_s
                return self._current_wait
            return 0.0

        ttfa_limit = max(self._baseline_ttfa * 2.5, self._opts.gentle_ttfa_floor_s)
        rtf_limit = max((self._baseline_rtf or 0.05) * 2.5, self._opts.gentle_rtf_floor)
        if ttfa_s > ttfa_limit or rtf > rtf_limit:
            if self._current_wait <= 0.0:
                self._current_wait = self._opts.gentle_min_wait_s
            else:
                self._current_wait = min(self._current_wait * 2.0, self._opts.gentle_max_wait_s)
            return self._current_wait

        # Server responded promptly: learn baseline gently and clear backoff.
        self._baseline_ttfa = min(self._baseline_ttfa, ttfa_s) if ttfa_s > 0 else self._baseline_ttfa
        self._baseline_rtf = min(self._baseline_rtf or rtf, rtf) if rtf > 0 else self._baseline_rtf
        self._current_wait = 0.0
        return 0.0


async def _call_tts(
    synth: SynthesizerLike,
    text: str,
    options: SpeakOptions,
    clock: Callable[[], float],
    sleeper: Callable[[float], Awaitable[None]],
) -> tuple[bytes, float, float]:
    last_exc: Exception | None = None
    empty_retried = False
    attempt = 0
    while True:
        req_start = clock()
        first_audio_at: float | None = None

        def _on_start() -> None:
            nonlocal first_audio_at
            first_audio_at = clock()

        chunks: list[bytes] = []
        try:
            async for chunk in synth.synthesize_pcm(text, on_start=_on_start):
                chunks.append(chunk)
            req_end = clock()
            pcm = b"".join(chunks)
            ttfa = max((first_audio_at if first_audio_at is not None else req_end) - req_start, 0.0)
            total = max(req_end - req_start, 0.0)
            if not pcm:
                if not empty_retried:
                    empty_retried = True
                    continue
                return b"", ttfa, total
            if len(pcm) % BYTES_PER_FRAME != 0:
                raise SpeakError("speech server returned misaligned PCM bytes")
            return pcm, ttfa, total
        except WyomingError as exc:
            last_exc = exc
            if not exc.retryable or attempt >= options.max_retries:
                raise SpeakError(f"speech server failed: {exc}") from exc
            wait = options.retry_wait_s * (2 ** attempt)
            attempt += 1
            await sleeper(wait)
    raise SpeakError(f"speech server failed: {last_exc}")


def _write_chapter_wav(
    wav_path: Path,
    ch_map_path: Path,
    meta_path: Path,
    chapter: Chapter,
    sig: str,
    sentence_pcm: list[tuple[Sentence, bytes]],
    options: SpeakOptions,
    *,
    sentence_digests: dict[str, list[str]],
    book_id: str,
) -> list[dict[str, object]]:
    ensure_private_dir(wav_path.parent)
    wav_tmp = wav_path.with_name(f".{wav_path.name}.tmp.{os.getpid()}.{next(_TMP_SEQ)}")
    entries: list[dict[str, object]] = []
    frames_written = 0

    try:
        with wave.open(str(wav_tmp), "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(SAMPLE_WIDTH)
            wf.setframerate(SAMPLE_RATE)

            for idx, (sent, pcm) in enumerate(sentence_pcm):
                if idx > 0:
                    prev_para = sentence_pcm[idx - 1][0].anchor.paragraph
                    pause_s = options.paragraph_pause_s if sent.anchor.paragraph != prev_para else options.sentence_pause_s
                    pause = _silence_bytes(pause_s)
                    if pause:
                        wf.writeframesraw(pause)
                        frames_written += len(pause) // BYTES_PER_FRAME

                start_s = frames_written / SAMPLE_RATE
                wf.writeframesraw(pcm)
                frames_written += len(pcm) // BYTES_PER_FRAME
                end_s = frames_written / SAMPLE_RATE

                entries.append({
                    "id": sent.id,
                    "chapter_index": chapter.index,
                    "chapter_title": chapter.title,
                    "spine_path": sent.anchor.spine_path,
                    "paragraph": sent.anchor.paragraph,
                    "char_start": sent.anchor.char_start,
                    "char_end": sent.anchor.char_end,
                    "text": sent.text,
                    "share": round(sent.share, 8),
                    "pct_start": round(sent.pct_start, 6),
                    "pct_end": round(sent.pct_end, 6),
                    "chapter_start_s": round(start_s, 6),
                    "chapter_end_s": round(end_s, 6),
                    "book_id": book_id,
                })

            tail = _silence_bytes(options.chapter_pause_s)
            if tail:
                wf.writeframesraw(tail)
                frames_written += len(tail) // BYTES_PER_FRAME

        os.chmod(wav_tmp, FILE_MODE)
        # Mark chapter unfinished while replacing sound, map, and signature so a stop never pairs
        # an old WAV with a new map/signature (or vice versa).
        meta_path.unlink(missing_ok=True)
        os.replace(wav_tmp, wav_path)
        write_private_text(ch_map_path, "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries))
        write_private_text(meta_path, json.dumps({
            "book_id": book_id,
            "chapter_index": chapter.index,
            "title": chapter.title,
            "sig": sig,
            "pauses": [options.sentence_pause_s, options.paragraph_pause_s, options.chapter_pause_s],
            "sentence_ids": [s.id for s, _ in sentence_pcm],
            "sentence_digests": sentence_digests,
            "duration_s": frames_written / SAMPLE_RATE,
            "sentence_count": len(entries),
        }, ensure_ascii=False, indent=2) + "\n")
    except BaseException:
        if wav_tmp.exists():
            wav_tmp.unlink(missing_ok=True)
        raise

    return entries


class _StopEarly(Exception):
    """Internal signal to stop before synthesizing a new piece when a time budget is reached."""


def _prepare_work_dir(work_dir: Path, book: Book) -> tuple[Path, str]:
    check_dir_writable(work_dir, label="work folder")
    work = ensure_private_dir(work_dir)
    bid = _check_work_book(work, book)
    ensure_private_dir(work / "parts")
    ensure_private_dir(work / "chapters")
    return work, bid


def _append_sentence_map_line(
    ch_parts_dir: Path,
    chapter: Chapter,
    sent: Sentence,
    duration_s: float,
    options: SpeakOptions,
    *,
    book_id: str,
) -> None:
    rec = {
        "id": sent.id,
        "book_id": book_id,
        "chapter_index": chapter.index,
        "chapter_title": chapter.title,
        "spine_path": sent.anchor.spine_path,
        "paragraph": sent.anchor.paragraph,
        "char_start": sent.anchor.char_start,
        "char_end": sent.anchor.char_end,
        "text": sent.text,
        "share": round(sent.share, 8),
        "pct_start": round(sent.pct_start, 6),
        "pct_end": round(sent.pct_end, 6),
        "duration_s": round(duration_s, 6),
        "sentence_pause_s": options.sentence_pause_s,
        "paragraph_pause_s": options.paragraph_pause_s,
        "chapter_pause_s": options.chapter_pause_s,
    }
    append_private_line(ch_parts_dir / "map.jsonl", json.dumps(rec, ensure_ascii=False))


def _rebuild_book_map(chapters_dir: Path, map_path: Path) -> tuple[list[ChapterAudio], float]:
    """Assemble ``map.jsonl`` with exact global timestamps from completed chapters only."""
    completed: list[ChapterAudio] = []
    lines: list[str] = []
    offset_s = 0.0

    if chapters_dir.is_dir():
        for wav_path in sorted(chapters_dir.glob("c[0-9][0-9][0-9].wav")):
            stem = wav_path.stem
            ch_map_path = chapters_dir / f"{stem}.map.jsonl"
            meta_path = chapters_dir / f"{stem}.meta.json"
            if not (ch_map_path.is_file() and meta_path.is_file()):
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            duration_s = _wav_duration_s(wav_path)
            count = 0
            for raw in ch_map_path.read_text(encoding="utf-8").splitlines():
                if not raw.strip():
                    continue
                row = json.loads(raw)
                row["start_s"] = round(offset_s + float(row["chapter_start_s"]), 6)
                row["end_s"] = round(offset_s + float(row["chapter_end_s"]), 6)
                lines.append(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
            completed.append(ChapterAudio(
                chapter_index=int(meta["chapter_index"]),
                title=str(meta["title"]),
                wav_path=wav_path,
                map_path=ch_map_path,
                start_s=offset_s,
                duration_s=duration_s,
                sentence_count=count,
            ))
            offset_s += duration_s

    write_private_text(map_path, "".join(lines))
    return completed, offset_s


def _read_pcm_if_valid(path: Path) -> bytes | None:
    if not path.is_file():
        return None
    data = path.read_bytes()
    if not data or len(data) % BYTES_PER_FRAME != 0:
        return None
    return data


def _resolve_chapter_sentence(
    book: Book,
    chapter: Chapter | int,
    sentence: Sentence | int | str,
) -> tuple[Chapter, Sentence]:
    if isinstance(chapter, int):
        ch = next((c for c in book.chapters if c.index == chapter), None)
        if ch is None:
            raise ValueError(f"chapter {chapter} not found in book")
    else:
        ch = chapter
    if isinstance(sentence, Sentence):
        sent = sentence
    elif isinstance(sentence, int):
        if not 0 <= sentence < len(ch.sentences):
            raise ValueError(f"sentence index {sentence} out of range for chapter {ch.index}")
        sent = ch.sentences[sentence]
    else:
        found = next((s for s in ch.sentences if s.id == sentence), None)
        if found is None:
            raise ValueError(f"sentence {sentence!r} not found in chapter {ch.index}")
        sent = found
    return ch, sent


def _place_for_sentence(chapter: Chapter, sent: Sentence) -> TextPlace:
    return TextPlace(
        chapter_index=chapter.index,
        paragraph=sent.anchor.paragraph,
        char=sent.anchor.char_start,
        sentence_id=sent.id,
        pct=round(sent.pct_start, 4),
        exact=True,
    )


def _select_sentences_from(
    book: Book,
    *,
    place: TextPlace | None = None,
    options: SpeakOptions = SpeakOptions(),
) -> list[tuple[Chapter, Sentence]]:
    if not 0.0 <= options.from_percent <= 100.0:
        raise ValueError("from_percent must be between 0 and 100")
    candidates = book.chapters if options.include_skipped else book.active_chapters
    selected: list[Chapter] = [ch for ch in candidates if options.chapters is None or ch.index in options.chapters]
    if options.chapters is not None and (missing := options.chapters - {ch.index for ch in selected}):
        raise ValueError(
            f"no chapter {', '.join(map(str, sorted(missing)))} to read: `inspect` shows the numbers and what is left out"
        )

    from_sentence_id = options.from_sentence_id
    if place is not None:
        start_sent, _rewound = choose_start_sentence(book, place, include_skipped=options.include_skipped)
        from_sentence_id = start_sent.id

    if from_sentence_id is not None and not any(
        s.id == from_sentence_id for ch in selected for s in ch.sentences
    ):
        raise ValueError(f"start sentence {from_sentence_id!r} not found in selected chapters")

    items: list[tuple[Chapter, Sentence]] = []
    reached_start = from_sentence_id is None
    for ch in selected:
        for sent in ch.sentences:
            if not reached_start:
                if sent.id == from_sentence_id:
                    reached_start = True
                else:
                    continue
            elif from_sentence_id is None and sent.pct_end <= options.from_percent:
                continue
            items.append((ch, sent))
    return items


async def speak_sentence_async(
    book: Book,
    chapter: Chapter | int,
    sentence: Sentence | int | str,
    work_dir: str | Path,
    synthesizer: SynthesizerLike,
    *,
    options: SpeakOptions = SpeakOptions(),
    pronunciations: list[tuple[str, str]] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
    pause_before_s: float = 0.0,
    _apply_pron: Callable[[str], str] | None = None,
    _gentle: _GentleController | None = None,
    _gentle_stats: list[float] | None = None,
    _progress: Callable[[str], None] | None = None,
    _stop_before_tts: Callable[[], bool] | None = None,
    _work_ready: tuple[Path, str] | None = None,
    _empty_streak: list[int] | None = None,
) -> SpokenSentence:
    """Return PCM, exact duration, and reading place for one sentence (cached or synthesized now)."""
    ch, sent = _resolve_chapter_sentence(book, chapter, sentence)
    if _work_ready is None:
        work, bid = await asyncio.to_thread(_prepare_work_dir, Path(work_dir), book)
    else:
        work, bid = _work_ready
    ch_parts_dir = work / "parts" / f"c{ch.index:03d}"

    apply_pron = _apply_pron if _apply_pron is not None else compile_pronunciations(pronunciations or [])
    planned_pieces = _plan_sentence_pieces(sent.text, apply_pron, options)

    piece_blobs: list[bytes] = []
    synthesized = reused = 0
    empty_fallback = False
    had_speakable = any(spoken_text for spoken_text, _ in planned_pieces)
    for p_idx, (spoken_text, digest) in enumerate(planned_pieces, 1):
        if not spoken_text:
            piece_blobs.append(_silence_bytes(EMPTY_SENTENCE_SILENCE_S))
            continue
        piece_path = ch_parts_dir / f"{sent.id}_p{p_idx:03d}_{digest}.pcm"
        cached = await asyncio.to_thread(_read_pcm_if_valid, piece_path)
        if cached is not None:
            piece_blobs.append(cached)
            reused += 1
            continue
        if _stop_before_tts is not None and _stop_before_tts():
            raise _StopEarly
        pcm_piece, ttfa_s, total_s = await _call_tts(synthesizer, spoken_text, options, clock, sleeper)
        if not pcm_piece:
            empty_fallback = True
            piece_blobs.append(_silence_bytes(EMPTY_SENTENCE_SILENCE_S))
            continue
        await asyncio.to_thread(write_private_bytes, piece_path, pcm_piece, sync=False)
        piece_blobs.append(pcm_piece)
        synthesized += 1
        if _gentle is not None:
            wait_s = _gentle.record(ttfa_s, total_s, len(pcm_piece) / BYTES_PER_SECOND)
            if wait_s > 0.0:
                if _gentle_stats is not None:
                    _gentle_stats[0] += 1
                    _gentle_stats[1] += wait_s
                if _progress:
                    _progress(f"gentle backoff: server delay {ttfa_s:.2f}s, waiting {wait_s:.1f}s")
                await sleeper(wait_s)

    if empty_fallback:
        streak = (_empty_streak[0] + 1) if _empty_streak is not None else 1
        if _empty_streak is not None:
            _empty_streak[0] = streak
        _LOGGER.warning(
            "chapter %d sentence %s: speech server returned no audio after retry; using %.2fs silence",
            ch.index,
            sent.id,
            EMPTY_SENTENCE_SILENCE_S,
        )
        if _progress:
            _progress(f"chapter {ch.index} sentence {sent.id}: no audio after retry, using silence")
        if streak >= MAX_EMPTY_AUDIO_STREAK:
            raise SpeakError(f"speech server returned no audio for {MAX_EMPTY_AUDIO_STREAK} sentences in a row")
    elif had_speakable and _empty_streak is not None:
        _empty_streak[0] = 0

    pcm = b"".join(piece_blobs)
    duration_s = len(pcm) / BYTES_PER_SECOND
    await asyncio.to_thread(_append_sentence_map_line, ch_parts_dir, ch, sent, duration_s, options, book_id=bid)

    return SpokenSentence(
        chapter_index=ch.index,
        chapter_title=ch.title,
        sentence=sent,
        pcm=pcm,
        duration_s=duration_s,
        place=_place_for_sentence(ch, sent),
        pause_before_s=pause_before_s,
        synthesized_pieces=synthesized,
        reused_pieces=reused,
    )


def _plan_sentence_pieces(
    text: str, apply_pron: Callable[[str], str], options: SpeakOptions
) -> list[tuple[str, str]]:
    spoken = apply_pron(text)
    pieces = split_into_pieces(spoken, options.max_piece_chars)
    silence = ("", f"silence_{EMPTY_SENTENCE_SILENCE_S:g}")
    if not pieces or not _has_speakable_text(spoken):
        return [silence]
    return [
        silence if not _has_speakable_text(p) else (p, _piece_digest(p, options.voice, options.speaker))
        for p in pieces
    ]


def _default_synthesizer(tts_host: str, tts_port: int, options: SpeakOptions) -> SynthesizerLike:
    return WyomingSynthesizer(
        tts_host,
        tts_port,
        voice=options.voice,
        speaker=options.speaker,
        sample_rate=SAMPLE_RATE,
        accept_server_format=False,
    )


def speak_sentence(
    book: Book,
    chapter: Chapter | int,
    sentence: Sentence | int | str,
    work_dir: str | Path,
    *,
    tts_host: str,
    tts_port: int,
    options: SpeakOptions = SpeakOptions(),
    pronunciations: list[tuple[str, str]] | None = None,
    synthesizer: SynthesizerLike | None = None,
) -> SpokenSentence:
    """Synchronous entry point returning PCM, duration, and place for one sentence."""
    synth = synthesizer or _default_synthesizer(tts_host, tts_port, options)
    return asyncio.run(
        speak_sentence_async(
            book, chapter, sentence, work_dir, synth, options=options, pronunciations=pronunciations,
        )
    )


def _pause_between(
    prev: tuple[Chapter, Sentence] | None,
    cur: tuple[Chapter, Sentence],
    options: SpeakOptions,
) -> float:
    if prev is None:
        return 0.0
    prev_ch, prev_sent = prev
    cur_ch, cur_sent = cur
    if cur_ch.index != prev_ch.index:
        return options.chapter_pause_s
    if cur_sent.anchor.paragraph != prev_sent.anchor.paragraph:
        return options.paragraph_pause_s
    return options.sentence_pause_s


async def speak_from_place_async(
    book: Book,
    work_dir: str | Path,
    synthesizer: SynthesizerLike,
    *,
    place: TextPlace | None = None,
    lookahead: int = 2,
    options: SpeakOptions = SpeakOptions(),
    pronunciations: list[tuple[str, str]] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
    progress: Callable[[str], None] | None = None,
    _gentle: _GentleController | None = None,
    _gentle_stats: list[float] | None = None,
    _stop_before_tts: Callable[[], bool] | None = None,
    _work_ready: tuple[Path, str] | None = None,
    _empty_streak: list[int] | None = None,
) -> AsyncGenerator[SpokenSentence, None]:
    """Walk from ``place`` sentence by sentence across chapters, holding at most ``lookahead`` sentences ahead."""
    if lookahead < 0:
        raise ValueError("lookahead must be non-negative")

    plan = _select_sentences_from(book, place=place, options=options)
    work_ready = _work_ready if _work_ready is not None else await asyncio.to_thread(_prepare_work_dir, Path(work_dir), book)
    apply_pron = compile_pronunciations(pronunciations or [])
    gentle = _gentle if _gentle is not None else (_GentleController(options) if options.gentle else None)
    empty_streak = _empty_streak if _empty_streak is not None else [0]

    async def _speak_one(ch: Chapter, sent: Sentence, pause_s: float) -> SpokenSentence:
        return await speak_sentence_async(
            book, ch, sent, work_dir, synthesizer,
            options=options, clock=clock, sleeper=sleeper, pause_before_s=pause_s,
            _apply_pron=apply_pron, _gentle=gentle, _gentle_stats=_gentle_stats,
            _progress=progress, _stop_before_tts=_stop_before_tts,
            _work_ready=work_ready, _empty_streak=empty_streak,
        )

    if lookahead == 0:
        prev: tuple[Chapter, Sentence] | None = None
        for ch, sent in plan:
            spoken = await _speak_one(ch, sent, _pause_between(prev, (ch, sent), options))
            prev = (ch, sent)
            yield spoken
        return

    sem = asyncio.Semaphore(lookahead)
    queue: asyncio.Queue[SpokenSentence | None] = asyncio.Queue()

    cur_item: list[tuple[int, str] | None] = [None]

    async def _produce() -> None:
        prev_item: tuple[Chapter, Sentence] | None = None
        try:
            for ch, sent in plan:
                await sem.acquire()
                cur_item[0] = (ch.index, sent.id)
                spoken = await _speak_one(ch, sent, _pause_between(prev_item, (ch, sent), options))
                prev_item = (ch, sent)
                await queue.put(spoken)
        finally:
            await queue.put(None)

    producer = asyncio.create_task(_produce())
    exhausted = False
    try:
        while True:
            item = await queue.get()
            if item is None:
                exhausted = True
                await producer
                break
            sem.release()
            yield item
    finally:
        if not producer.done():
            producer.cancel()
        if not exhausted:
            try:
                await producer
            except asyncio.CancelledError:
                pass
            except Exception as exc:  # noqa: BLE001
                where = cur_item[0]
                if where is not None:
                    _LOGGER.warning(
                        "chapter %d sentence %s: stopping reader after background speech error (%s)",
                        where[0],
                        where[1],
                        type(exc).__name__,
                    )
                else:
                    _LOGGER.warning("stopping reader after background speech error (%s)", type(exc).__name__)


async def synthesize_book_async(
    book: Book,
    work_dir: str | Path,
    synthesizer: SynthesizerLike,
    *,
    options: SpeakOptions = SpeakOptions(),
    pronunciations: list[tuple[str, str]] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
    progress: Callable[[str], None] | None = None,
) -> SpeakResult:
    """Synthesize ``book`` chapters to 24 kHz mono WAV files and exact ``map.jsonl``."""
    if not 0.0 <= options.from_percent <= 100.0:
        raise ValueError("from_percent must be between 0 and 100")
    if options.max_hours is not None and options.max_hours <= 0:
        raise ValueError("max_hours must be positive")

    work, bid = await asyncio.to_thread(_prepare_work_dir, Path(work_dir), book)
    chapters_dir = work / "chapters"
    map_path = work / "map.jsonl"

    apply_pron = compile_pronunciations(pronunciations or [])
    gentle = _GentleController(options) if options.gentle else None
    gentle_stats: list[float] = [0.0, 0.0]
    empty_streak: list[int] = [0]
    max_audio_s = options.max_hours * 3600.0 if options.max_hours is not None else None

    result = SpeakResult(work_dir=work, map_path=map_path)
    candidates = book.chapters if options.include_skipped else book.active_chapters
    selected: list[Chapter] = [ch for ch in candidates if options.chapters is None or ch.index in options.chapters]
    if options.chapters is not None and (missing := options.chapters - {ch.index for ch in selected}):
        raise ValueError(f"no chapter {', '.join(map(str, sorted(missing)))} to read: `inspect` shows the numbers and what is left out")
    if options.from_sentence_id is not None and not any(
        s.id == options.from_sentence_id for ch in selected for s in ch.sentences
    ):
        raise ValueError(f"start sentence {options.from_sentence_id!r} not found in selected chapters")

    reached_start = options.from_sentence_id is None
    for chapter in selected:
        if not reached_start:
            chosen_sents = []
            for s in chapter.sentences:
                if s.id == options.from_sentence_id:
                    reached_start = True
                if reached_start:
                    chosen_sents.append(s)
        else:
            chosen_sents = [s for s in chapter.sentences if s.pct_end > options.from_percent]
        if not chosen_sents:
            result.skipped_chapters += 1
            continue

        sentence_plan = [(sent, _plan_sentence_pieces(sent.text, apply_pron, options)) for sent in chosen_sents]

        stem = f"c{chapter.index:03d}"
        wav_path = chapters_dir / f"{stem}.wav"
        ch_map_path = chapters_dir / f"{stem}.map.jsonl"
        meta_path = chapters_dir / f"{stem}.meta.json"
        sig = _chapter_signature(chapter, sentence_plan, options)
        sentence_digests = {sent.id: [d for _, d in pieces] for sent, pieces in sentence_plan}
        want_pauses = [options.sentence_pause_s, options.paragraph_pause_s, options.chapter_pause_s]
        is_partial = len(chosen_sents) < len(chapter.sentences) and chosen_sents[0].id != chapter.sentences[0].id

        # Resume check: skip chapter completely if WAV, map, and matching signature (or superset) exist.
        if wav_path.is_file() and ch_map_path.is_file() and meta_path.is_file():
            try:
                existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except ValueError:
                existing_meta = {}
            if existing_meta.get("sig") == sig:
                result.skipped_chapters += 1
                if progress:
                    progress(f"chapter {chapter.index}: already complete, skipping")
                continue
            existing_digests = existing_meta.get("sentence_digests")
            existing_ids = existing_meta.get("sentence_ids")
            if (
                is_partial
                and isinstance(existing_digests, dict)
                and existing_meta.get("title") == chapter.title
                and existing_meta.get("pauses") == want_pauses
                and all(existing_digests.get(sid) == digs for sid, digs in sentence_digests.items())
            ):
                result.skipped_chapters += 1
                if progress:
                    progress(f"chapter {chapter.index}: already complete, keeping existing chapter")
                continue
            if (
                is_partial
                and isinstance(existing_ids, list)
                and existing_ids
                and existing_ids[0] != chosen_sents[0].id
            ):
                sent_order = {s.id: idx for idx, s in enumerate(chapter.sentences)}
                existing_start = sent_order.get(existing_ids[0])
                chosen_start = sent_order.get(chosen_sents[0].id)
                if existing_start is not None and chosen_start is not None and existing_start < chosen_start:
                    raise SpeakError(
                        f"chapter {chapter.index} is already finished from an earlier sentence with different settings; "
                        "run without --from-place or use a different work folder"
                    )

        sentence_pcm: list[tuple[Sentence, bytes]] = []
        chapter_incomplete = False
        ch_opts = replace(
            options,
            chapters=frozenset({chapter.index}),
            from_percent=0.0,
            from_sentence_id=sentence_plan[0][0].id,
        )

        def _budget_reached() -> bool:
            return max_audio_s is not None and result.run_audio_s >= max_audio_s

        try:
            async for spoken_sent in speak_from_place_async(
                book,
                work,
                synthesizer,
                lookahead=0,
                options=ch_opts,
                pronunciations=pronunciations,
                clock=clock,
                sleeper=sleeper,
                progress=progress,
                _gentle=gentle,
                _gentle_stats=gentle_stats,
                _stop_before_tts=_budget_reached,
                _work_ready=(work, bid),
                _empty_streak=empty_streak,
            ):
                result.reused_pieces += spoken_sent.reused_pieces
                result.synthesized_pieces += spoken_sent.synthesized_pieces
                if spoken_sent.synthesized_pieces:
                    result.run_audio_s += spoken_sent.duration_s
                sentence_pcm.append((spoken_sent.sentence, spoken_sent.pcm))
        except _StopEarly:
            chapter_incomplete = True
            result.stopped_early = True
            result.stop_reason = f"reached --max-hours ({options.max_hours:g}h)"
            if progress:
                progress(f"stopping before chapter {chapter.index} sentence {len(sentence_pcm) + 1}: {result.stop_reason}")

        if chapter_incomplete:
            # Never leave a half-finished chapter WAV looking complete.
            break

        await asyncio.to_thread(
            _write_chapter_wav,
            wav_path,
            ch_map_path,
            meta_path,
            chapter,
            sig,
            sentence_pcm,
            options,
            sentence_digests=sentence_digests,
            book_id=bid,
        )
        if progress:
            progress(f"chapter {chapter.index} complete: {len(sentence_pcm)} sentences")

    result.gentle_waits = int(gentle_stats[0])
    result.gentle_wait_s = gentle_stats[1]
    completed, total_audio_s = await asyncio.to_thread(_rebuild_book_map, chapters_dir, map_path)
    result.chapters = completed
    result.total_audio_s = total_audio_s
    return result


def synthesize_book(
    book: Book,
    work_dir: str | Path,
    *,
    tts_host: str,
    tts_port: int,
    options: SpeakOptions = SpeakOptions(),
    pronunciations: list[tuple[str, str]] | None = None,
    synthesizer: SynthesizerLike | None = None,
    progress: Callable[[str], None] | None = None,
) -> SpeakResult:
    """Synchronous entry point wrapping ``WyomingSynthesizer``."""
    synth = synthesizer or _default_synthesizer(tts_host, tts_port, options)
    return asyncio.run(
        synthesize_book_async(
            book, work_dir, synth, options=options, pronunciations=pronunciations, progress=progress,
        )
    )
