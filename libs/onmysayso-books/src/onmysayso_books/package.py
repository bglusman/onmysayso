"""Package synthesized chapter WAVs into Audiobookshelf layout (M4B via ffmpeg, or WAV fallback)."""

from __future__ import annotations

import itertools
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path

from onmysayso_books.epub import Book
from onmysayso_books.speak import (
    FILE_MODE,
    ChapterAudio,
    SpeakError,
    book_content_id,
    check_dir_writable,
    ensure_private_dir,
    write_private_bytes,
    write_private_text,
)

_UNSAFE_NAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_MULTI_SPACE_RE = re.compile(r"\s+")
_MAX_NAME_LEN = 120
_OWNER_FILE = ".onmysayso-book.json"
_TMP_SEQ = itertools.count(1)


class PackageError(RuntimeError):
    """Raised when packaging fails."""


@dataclass(frozen=True)
class PackageResult:
    book_dir: Path
    format: str  # "m4b" or "wav"
    metadata_path: Path
    audio_files: tuple[Path, ...]
    cover_path: Path | None
    map_path: Path | None
    message: str
    chapters: tuple[dict[str, object], ...] = field(default_factory=tuple)


def sanitize_name(name: str, fallback: str) -> str:
    cleaned = _UNSAFE_NAME_RE.sub(" ", name or "")
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip(" .")
    if not cleaned or cleaned in (".", ".."):
        return fallback
    return cleaned[:_MAX_NAME_LEN].rstrip(" .") or fallback


def _escape_ffmetadata(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("=", "\\=")
        .replace(";", "\\;")
        .replace("#", "\\#")
        .replace("\n", "\\\n")
    )


def _escape_concat_path(path: Path) -> str:
    return str(path.resolve()).replace("'", "'\\''")


def _rebase_chapters(chapters: list[ChapterAudio]) -> list[ChapterAudio]:
    rebased: list[ChapterAudio] = []
    offset_s = 0.0
    for ch in chapters:
        rebased.append(replace(ch, start_s=offset_s))
        offset_s += ch.duration_s
    return rebased


def _build_package_map(chapters: list[ChapterAudio]) -> str | None:
    if not all(ch.map_path.is_file() for ch in chapters):
        return None
    lines: list[str] = []
    for ch in chapters:
        for raw in ch.map_path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            row = json.loads(raw)
            row["start_s"] = round(ch.start_s + float(row["chapter_start_s"]), 6)
            row["end_s"] = round(ch.start_s + float(row["chapter_end_s"]), 6)
            lines.append(json.dumps(row, ensure_ascii=False) + "\n")
    return "".join(lines)


def build_ffmetadata(book: Book, chapters: list[ChapterAudio]) -> str:
    lines = [
        ";FFMETADATA1",
        f"title={_escape_ffmetadata(book.title)}",
        f"artist={_escape_ffmetadata(book.author)}",
        f"album={_escape_ffmetadata(book.title)}",
        f"album_artist={_escape_ffmetadata(book.author)}",
    ]
    for ch in _rebase_chapters(chapters):
        start_ms = round(ch.start_s * 1000)
        end_ms = round((ch.start_s + ch.duration_s) * 1000)
        lines.extend([
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={start_ms}",
            f"END={max(end_ms, start_ms + 1)}",
            f"title={_escape_ffmetadata(ch.title)}",
        ])
    return "\n".join(lines) + "\n"


def build_metadata_json(book: Book, chapters: list[ChapterAudio]) -> dict[str, object]:
    abs_chapters = [
        {"id": idx, "start": round(ch.start_s, 3), "end": round(ch.start_s + ch.duration_s, 3), "title": ch.title}
        for idx, ch in enumerate(_rebase_chapters(chapters))
    ]
    return {
        "tags": [], "chapters": abs_chapters, "title": book.title, "subtitle": None,
        "authors": list(book.authors), "narrators": [], "series": [], "genres": [],
        "publishedYear": None, "publishedDate": None, "publisher": None,
        "description": None, "isbn": None, "asin": None, "language": book.language, "explicit": False,
    }


def _copy_private(src: Path, dst: Path) -> None:
    write_private_bytes(dst, src.read_bytes())


def _is_ignored_file(name: str) -> bool:
    return name.startswith(".") or name.lower() == "thumbs.db"


def _owned_files(book_dir: Path, book_id: str) -> set[str]:
    marker = book_dir / _OWNER_FILE
    if not marker.is_file():
        return set()
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except ValueError:
        return set()
    if data.get("book_id") != book_id or not isinstance(data.get("files"), list):
        return set()
    return {str(name) for name in data["files"]}


def check_package_target(
    book: Book,
    out_root: str | Path,
    *,
    overwrite: bool = False,
    planned_names: list[str] | None = None,
) -> tuple[Path, Path, str, str]:
    """Check writability and refuse foreign files in ``Author/Title`` before any speech or writes."""
    out_path = Path(out_root)
    author_dir = out_path / sanitize_name(book.author, "Unknown Author")
    title_dir_name = sanitize_name(book.title, "Untitled")
    target_book_dir = author_dir / title_dir_name
    bid = book_content_id(book)

    targets = [p for p in (out_path, author_dir, target_book_dir) if p.exists()] or [out_path]
    for candidate in targets:
        try:
            check_dir_writable(candidate, label="output folder")
        except SpeakError as exc:
            raise PackageError(str(exc)) from exc

    if not overwrite and target_book_dir.is_dir():
        owned = _owned_files(target_book_dir, bid)
        names = (
            planned_names
            if planned_names is not None
            else [p.name for p in sorted(target_book_dir.iterdir()) if not _is_ignored_file(p.name)]
        )
        foreign = [n for n in names if (target_book_dir / n).exists() and n not in owned]
        if foreign:
            raise PackageError(
                f"output folder already contains existing file(s) ({foreign[0]}); pass --overwrite to replace them"
            )

    return out_path, target_book_dir, title_dir_name, bid


def package_book(
    book: Book,
    chapters: list[ChapterAudio],
    out_root: str | Path,
    *,
    map_path: Path | None = None,
    ffmpeg: str | None = None,
    overwrite: bool = False,
) -> PackageResult:
    """Write ``<out_root>/<Author>/<Title>/`` with metadata.json, cover, map, and M4B or WAV files."""
    if not chapters:
        raise PackageError("no completed chapters to package")

    packaged_chapters = _rebase_chapters(chapters)
    ffmpeg_bin = ffmpeg if ffmpeg is not None else shutil.which("ffmpeg")
    title_dir_name = sanitize_name(book.title, "Untitled")

    planned_names: list[str] = ["metadata.json"]
    if book.cover is not None:
        planned_names.append(book.cover.filename)
    want_map = map_path is not None and (map_path.is_file() or all(ch.map_path.is_file() for ch in packaged_chapters))
    if want_map:
        planned_names.append("map.jsonl")
    if ffmpeg_bin:
        planned_names.append(f"{title_dir_name}.m4b")
    else:
        for idx, ch in enumerate(packaged_chapters, 1):
            safe_ch = sanitize_name(ch.title, f"Chapter {ch.chapter_index}")
            planned_names.append(f"{idx:03d} - {safe_ch}.wav")

    out_path, target_book_dir, title_dir_name, bid = check_package_target(
        book, out_root, overwrite=overwrite, planned_names=planned_names
    )

    root = ensure_private_dir(out_path)
    book_dir = ensure_private_dir(target_book_dir)
    if not book_dir.resolve().is_relative_to(root.resolve()):
        raise PackageError("sanitized output path escaped output directory")

    meta = build_metadata_json(book, packaged_chapters)
    pkg_map_text = _build_package_map(packaged_chapters) if want_map else None

    def _commit_sidecars(
        extra_files: list[str],
        fallback_map_bytes: bytes | None = None,
    ) -> tuple[Path, Path | None, Path | None]:
        cov_p: Path | None = None
        written = list(extra_files)
        prev_owned = _owned_files(book_dir, bid)
        if book.cover is not None:
            cov_p = book_dir / book.cover.filename
            write_private_bytes(cov_p, book.cover.data)
            written.append(cov_p.name)
        map_p: Path | None = None
        if want_map:
            map_p = book_dir / "map.jsonl"
            if pkg_map_text is not None:
                write_private_text(map_p, pkg_map_text)
            elif fallback_map_bytes is not None:
                write_private_bytes(map_p, fallback_map_bytes)
            else:
                assert map_path is not None
                _copy_private(map_path, map_p)
            written.append(map_p.name)
        meta_p = book_dir / "metadata.json"
        write_private_text(meta_p, json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        written.append(meta_p.name)
        new_owned = sorted(set(written))
        write_private_text(book_dir / _OWNER_FILE, json.dumps({"book_id": bid, "files": new_owned}) + "\n")
        for stale_name in sorted(prev_owned - set(new_owned)):
            if stale_name != Path(stale_name).name or _is_ignored_file(stale_name):
                continue
            stale = book_dir / stale_name
            if stale.is_file() and not stale.is_symlink():
                stale.unlink(missing_ok=True)
        return meta_p, cov_p, map_p

    if ffmpeg_bin:
        m4b_name = f"{title_dir_name}.m4b"
        m4b_path = book_dir / m4b_name
        m4b_tmp = book_dir / f".{m4b_name}.tmp.{os.getpid()}.{next(_TMP_SEQ)}"
        tmpdir = Path(tempfile.mkdtemp(prefix="onmysayso-books-"))
        os.chmod(tmpdir, 0o700)
        try:
            concat_file = tmpdir / "concat.txt"
            ffmeta_file = tmpdir / "ffmetadata.txt"
            concat_lines = [f"file '{_escape_concat_path(ch.wav_path)}'" for ch in packaged_chapters]
            write_private_text(concat_file, "\n".join(concat_lines) + "\n")
            write_private_text(ffmeta_file, build_ffmetadata(book, packaged_chapters))

            tmp_cover: Path | None = None
            if book.cover is not None and Path(book.cover.filename).suffix.lower() in (".jpg", ".jpeg", ".png"):
                tmp_cover = tmpdir / book.cover.filename
                write_private_bytes(tmp_cover, book.cover.data)

            cmd: list[str] = [
                ffmpeg_bin,
                "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", str(concat_file),
                "-i", str(ffmeta_file),
            ]
            if tmp_cover is not None:
                cmd.extend(["-i", str(tmp_cover)])
            cmd.extend([
                "-map", "0:a",
                "-map_metadata", "1",
                "-map_chapters", "1",
            ])
            if tmp_cover is not None:
                cmd.extend(["-map", "2:v", "-c:v", "copy", "-disposition:v:0", "attached_pic"])
            cmd.extend([
                "-c:a", "aac",
                "-b:a", "64k",
                "-movflags", "+faststart",
                "-f", "mp4",
                str(m4b_tmp),
            ])

            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            except OSError as exc:
                raise PackageError(f"failed to run ffmpeg: {exc}") from exc
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout).strip().splitlines()
                tail = detail[-1] if detail else f"exit {proc.returncode}"
                raise PackageError(f"ffmpeg failed ({tail})")
            if not m4b_tmp.is_file():
                raise PackageError("ffmpeg exited 0 without creating output M4B")
            fallback_map_bytes = (
                map_path.read_bytes() if (want_map and pkg_map_text is None and map_path is not None) else None
            )
            os.chmod(m4b_tmp, FILE_MODE)
            os.replace(m4b_tmp, m4b_path)
            metadata_path, cover_path, out_map_path = _commit_sidecars([m4b_name], fallback_map_bytes)
        except BaseException:
            if m4b_tmp.exists():
                m4b_tmp.unlink(missing_ok=True)
            raise
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

        return PackageResult(
            book_dir=book_dir,
            format="m4b",
            metadata_path=metadata_path,
            audio_files=(m4b_path,),
            cover_path=cover_path,
            map_path=out_map_path,
            message=f"Packaged M4B audiobook at {m4b_path}",
            chapters=tuple(meta["chapters"]),  # type: ignore[arg-type]
        )

    # No ffmpeg: stage chapter WAV files first so a failure leaves the old package whole.
    staged: list[tuple[Path, Path]] = []
    audio_files: list[Path] = []
    try:
        for idx, ch in enumerate(packaged_chapters, 1):
            safe_ch = sanitize_name(ch.title, f"Chapter {ch.chapter_index}")
            dst = book_dir / f"{idx:03d} - {safe_ch}.wav"
            tmp = book_dir / f".{dst.name}.tmp.{os.getpid()}.{next(_TMP_SEQ)}"
            _copy_private(ch.wav_path, tmp)
            staged.append((tmp, dst))
        fallback_map_bytes = (
            map_path.read_bytes() if (want_map and pkg_map_text is None and map_path is not None) else None
        )
        for tmp, dst in staged:
            os.replace(tmp, dst)
            audio_files.append(dst)
        metadata_path, cover_path, out_map_path = _commit_sidecars([p.name for p in audio_files], fallback_map_bytes)
    except BaseException:
        for tmp, _dst in staged:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        raise

    return PackageResult(
        book_dir=book_dir,
        format="wav",
        metadata_path=metadata_path,
        audio_files=tuple(audio_files),
        cover_path=cover_path,
        map_path=out_map_path,
        message=(
            f"ffmpeg was not found on this machine, so {len(audio_files)} chapter WAV file(s) "
            f"were written in Audiobookshelf layout at {book_dir}. Install ffmpeg to build a single .m4b."
        ),
        chapters=tuple(meta["chapters"]),  # type: ignore[arg-type]
    )
