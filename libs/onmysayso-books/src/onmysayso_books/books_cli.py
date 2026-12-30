"""Command-line interface: ``onmysayso-books inspect|make|where|place``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from onmysayso_books.epub import EpubError, read_epub
from onmysayso_books.package import PackageError, check_package_target, package_book, sanitize_name
from onmysayso_books.place import (
    DEFAULT_TIMEOUT,
    KoreaderSync,
    PlaceConfigError,
    PlaceError,
    PlaceNotFoundError,
    SyncAction,
    TextPlace,
    choose_start_sentence,
    decide,
    partial_md5,
    place_from_dict,
    place_to_dict,
    xpointer_to_position,
)
from onmysayso_books.speak import (
    SpeakError,
    SpeakOptions,
    book_content_id,
    check_dir_writable,
    load_pronunciations,
    parse_chapter_spec,
    synthesize_book,
)
from onmysayso_books.where import at_chapter, at_percent, at_place, at_second, find_phrase, load_map


def _fmt_time(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _approx_note(prefix: str, rewound: int, reason: str) -> str:
    parts = [prefix]
    if rewound:
        parts.append(f"{rewound} {'sentence' if rewound == 1 else 'sentences'} earlier")
    if reason:
        parts.append(reason)
    return ", ".join(parts)


def _add_sync_args(p: argparse.ArgumentParser, *, required: bool) -> None:
    p.add_argument("--server", required=required, help="KOReader sync base URL (http:// private/localhost only, else https://).")
    p.add_argument("--user", required=required, help="Sync server username.")
    p.add_argument("--password-env", required=required, help="Environment variable holding the sync password.")
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help=f"HTTP timeout in seconds (default: {DEFAULT_TIMEOUT:g}).")
    p.add_argument("--device", default="onmysayso-books", help="Device name sent to the sync server.")
    p.add_argument("--device-id", default="onmysayso-books", help="Device ID sent to the sync server.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="onmysayso-books",
        description="Make a private audiobook from an EPUB with an exact text-to-time map.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Show chapters, skipped parts, and estimated listening time.")
    p_inspect.add_argument("book", help="Path to the EPUB file.")
    p_inspect.add_argument("--wpm", type=float, default=150.0, help="Words per minute for hour estimate (default: 150).")
    p_inspect.add_argument("--include-skipped", action="store_true", help="Do not skip front/back matter.")
    p_inspect.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_make = sub.add_parser("make", help="Synthesize chapters over Wyoming TTS and package them.")
    p_make.add_argument("book", help="Path to the EPUB file.")
    p_make.add_argument("--out", required=True, help="Output library root (Author/Title/...).")
    p_make.add_argument("--work", help="Work directory for WAV parts and map.jsonl (default: <out>/.work/<stem>).")
    p_make.add_argument("--tts-host", required=True, help="Wyoming TTS server host.")
    p_make.add_argument("--tts-port", type=int, required=True, help="Wyoming TTS server port.")
    p_make.add_argument("--voice", help="Optional TTS voice name.")
    p_make.add_argument("--speaker", help="Optional TTS speaker name.")
    p_make.add_argument("--pronunciation", help="Per-book pronunciation file ('word = say it like this').")
    p_make.add_argument("--chapters", help="Chapter selection (e.g. '1-3' or '1,4-6').")
    start_group = p_make.add_mutually_exclusive_group()
    start_group.add_argument("--from-percent", type=float, default=None, help="Start at this percent of the text (0-100).")
    start_group.add_argument(
        "--from-place",
        nargs="?",
        const="",
        default=None,
        metavar="PLACE_JSON",
        help="Start from the reading place (fetch from --server/--user/--password-env, or pass a place JSON file).",
    )
    _add_sync_args(p_make, required=False)
    p_make.add_argument("--max-hours", type=float, help="Stop cleanly after synthesizing this many hours of audio.")
    p_make.add_argument("--gentle", action="store_true", help="Measure TTS delay and back off when the server is busy.")
    p_make.add_argument("--include-skipped", action="store_true", help="Do not skip copyright, contents, notes, or index.")
    p_make.add_argument("--no-package", action="store_true", help="Stop after writing chapter WAVs and map.jsonl.")
    p_make.add_argument("--overwrite", action="store_true", help="Replace existing packaged files in Author/Title.")
    p_make.add_argument("--ffmpeg", help="Explicit path to ffmpeg binary.")

    p_where = sub.add_parser("where", help="Map between audio time and text position using map.jsonl.")
    p_where.add_argument("map_path", help="Path to map.jsonl or a book directory containing it.")
    group = p_where.add_mutually_exclusive_group(required=True)
    group.add_argument("--second", type=float, help="Audio second -> sentence, chapter, and percent.")
    group.add_argument("--percent", type=float, help="Text percent (0-100) -> starting second.")
    group.add_argument("--chapter", help="Chapter number or title -> starting second.")
    group.add_argument("--phrase", help="Phrase (tolerant of small mistakes) -> all matching seconds with context.")
    group.add_argument(
        "--from-place",
        nargs="?",
        const="",
        default=None,
        metavar="PLACE_JSON",
        help="Reading place (from --book + --server/--user/--password-env, or a place JSON file) -> starting second.",
    )
    p_where.add_argument("--book", help="EPUB path for live --from-place lookup.")
    p_where.add_argument("--include-skipped", action="store_true", help="Include skipped sections when mapping --from-place.")
    _add_sync_args(p_where, required=False)
    p_where.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_place = sub.add_parser("place", help="Read, write, or check reading place over KOReader sync.")
    place_sub = p_place.add_subparsers(dest="place_command", required=True)

    p_check = place_sub.add_parser("check", help="Check login against the sync server.")
    p_check.add_argument("book", nargs="?", help="Optional EPUB path to verify locally.")
    _add_sync_args(p_check, required=True)
    p_check.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_get = place_sub.add_parser("get", help="Fetch the current reading place for an EPUB.")
    p_get.add_argument("book", help="Path to the EPUB file.")
    _add_sync_args(p_get, required=True)
    p_get.add_argument("--include-skipped", action="store_true", help="Do not skip front/back matter.")
    p_get.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_put = place_sub.add_parser("put", help="Write a reading place for an EPUB to the sync server.")
    p_put.add_argument("book", help="Path to the EPUB file.")
    _add_sync_args(p_put, required=True)
    p_put.add_argument("--chapter", type=int, help="1-based chapter index.")
    p_put.add_argument("--paragraph", type=int, default=0, help="0-based paragraph index within chapter (default: 0).")
    p_put.add_argument("--char", type=int, default=0, help="0-based character offset within paragraph (default: 0).")
    p_put.add_argument("--percent", type=float, help="Text percent (0-100) to map onto the EPUB.")
    p_put.add_argument("--map", dest="map_path", help="Path to map.jsonl (used with --second).")
    p_put.add_argument("--second", type=float, help="Audio second in --map to convert to a reading place.")
    p_put.add_argument("--before", help="Earlier place JSON file (or 'none'); a move by another device is only noticed with --before.")
    p_put.add_argument("--back", action="store_true", help="Allow moving backwards when the server did not move.")
    p_put.add_argument("--force", action="store_true", help="Write even if the server moved or is further ahead.")
    p_put.add_argument("--include-skipped", action="store_true", help="Do not skip front/back matter.")
    p_put.add_argument("--json", action="store_true", help="Emit JSON output.")
    return parser


def _cmd_inspect(args: argparse.Namespace) -> int:
    book = read_epub(args.book, include_skipped=args.include_skipped)
    est_hours = book.estimate_hours(args.wpm)
    if args.json:
        payload = {
            "title": book.title,
            "author": book.author,
            "authors": list(book.authors),
            "language": book.language,
            "identifier": book.identifier,
            "has_cover": book.cover is not None,
            "word_count": book.word_count,
            "estimated_hours": round(est_hours, 3),
            "chapters": [
                {
                    "index": ch.index,
                    "title": ch.title,
                    "spine_path": ch.spine_path,
                    "linear": ch.linear,
                    "skipped": ch.skipped,
                    "skip_reason": ch.skip_reason,
                    "sentences": len(ch.sentences),
                    "words": ch.word_count,
                    "skipped_inline": ch.skipped_inline,
                    "skipped_parts": list(ch.skipped_parts),
                }
                for ch in book.chapters
            ],
            "warnings": list(book.warnings),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(f"Title:    {book.title}")
    print(f"Author:   {book.author}")
    print(f"Language: {book.language}")
    print(f"Cover:    {'yes (' + book.cover.media_type + ')' if book.cover else 'no'}")
    print(f"Words:    {book.word_count:,} (active)")
    print(f"Estimate: {est_hours:.2f} hours at {args.wpm:g} wpm")
    print()
    for ch in book.chapters:
        status = f"SKIP ({ch.skip_reason})" if ch.skipped else "READ"
        extra = (
            f", skipped: {', '.join(ch.skipped_parts)} ({ch.skipped_inline})"
            if ch.skipped_parts
            else (f", {ch.skipped_inline} inline mark(s) skipped" if ch.skipped_inline else "")
        )
        print(f"  {ch.index:3d}. [{status}] {ch.title} — {len(ch.sentences)} sentences, {ch.word_count} words{extra}")
    for warn in book.warnings:
        print(f"Warning: {warn}", file=sys.stderr)
    return 0


def _client_from_args(args: argparse.Namespace) -> KoreaderSync:
    if not args.server or not args.user or not args.password_env:
        raise PlaceConfigError("--server, --user, and --password-env are required to talk to the sync server")
    password = os.environ.get(args.password_env, "")
    if not password:
        raise PlaceConfigError(f"environment variable {args.password_env!r} is not set or empty")
    return KoreaderSync(
        args.server,
        args.user,
        password,
        device=args.device,
        device_id=args.device_id,
        timeout=args.timeout,
    )


def _load_place_json(spec: str) -> TextPlace:
    raw = sys.stdin.read() if spec == "-" else (spec if spec.lstrip().startswith("{") else Path(spec).read_text(encoding="utf-8"))
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise PlaceError(f"could not parse reading place JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise PlaceError("reading place JSON must be an object")
    return place_from_dict(data)


def _resolve_from_place(args: argparse.Namespace, book_path: str | None) -> TextPlace:
    if args.from_place:
        return _load_place_json(args.from_place)
    if not book_path:
        raise PlaceConfigError("--book is required when fetching --from-place live from a sync server")
    client = _client_from_args(args)
    return client.get(book_path, include_skipped=args.include_skipped)


def _cmd_make(args: argparse.Namespace) -> int:
    book = read_epub(args.book, include_skipped=args.include_skipped)
    for ch in book.chapters:
        if ch.skipped:
            print(f"  {ch.index:3d}. [SKIP ({ch.skip_reason})] {ch.title}", flush=True)
    for warn in book.warnings:
        print(f"Warning: {warn}", file=sys.stderr)
    chapters = parse_chapter_spec(args.chapters) if args.chapters else None
    pron = load_pronunciations(args.pronunciation) if args.pronunciation else []
    work_dir = (
        Path(args.work)
        if args.work
        else Path(args.out) / ".work" / f"{sanitize_name(Path(args.book).stem, 'book')}-{book_content_id(book)[:16]}"
    )

    # Verify target folders are writable and not occupied by another book's files before making any speech.
    check_dir_writable(work_dir, label="work folder")
    if not args.no_package:
        check_package_target(book, args.out, overwrite=args.overwrite)

    from_sentence_id: str | None = None
    if args.from_place is not None:
        if args.from_percent is not None:
            raise ValueError("cannot pass both --from-place and --from-percent")
        place = _resolve_from_place(args, args.book)
        start_sent, rewound = choose_start_sentence(book, place, include_skipped=args.include_skipped)
        from_sentence_id = start_sent.id
        kind = "exact" if place.exact else _approx_note(f"approximate {place.pct:.1f}%", rewound, place.fallback_reason)
        print(f"Starting from place ({kind}): chapter {start_sent.chapter_index}, sentence {start_sent.id}.", flush=True)

    opts = SpeakOptions(
        chapters=chapters,
        from_percent=0.0 if args.from_percent is None else args.from_percent,
        from_sentence_id=from_sentence_id,
        max_hours=args.max_hours,
        gentle=args.gentle,
        voice=args.voice,
        speaker=args.speaker,
        include_skipped=args.include_skipped,
    )
    res = synthesize_book(
        book,
        work_dir,
        tts_host=args.tts_host,
        tts_port=args.tts_port,
        options=opts,
        pronunciations=pron,
        progress=lambda msg: print(msg, flush=True),
    )

    print(
        f"Synthesized {res.synthesized_pieces} piece(s), reused {res.reused_pieces}, "
        f"completed {len(res.chapters)} chapter(s) ({_fmt_time(res.total_audio_s)} total)."
    )
    if res.gentle_waits:
        print(f"Gentle backoff waited {res.gentle_waits} time(s) ({res.gentle_wait_s:.1f}s total).")
    if res.stopped_early:
        print(f"Stopped early: {res.stop_reason}. Run the same command again to resume.")
        return 0
    if args.no_package:
        print(f"Chapter WAVs and map saved at {res.work_dir}")
        return 0

    pkg = package_book(
        book, res.chapters, args.out, map_path=res.map_path, ffmpeg=args.ffmpeg, overwrite=args.overwrite
    )
    print(pkg.message)
    return 0


def _cmd_where(args: argparse.Namespace) -> int:
    entries = load_map(args.map_path)
    if args.phrase is not None:
        matches = find_phrase(entries, args.phrase)
        if args.json:
            print(json.dumps([
                {
                    "second": m.second,
                    "time": _fmt_time(m.second),
                    "sentence_id": m.sentence_id,
                    "chapter_index": m.chapter_index,
                    "chapter_title": m.chapter_title,
                    "pct": m.pct,
                    "errors": m.errors,
                    "score": m.score,
                    "matched_text": m.matched_text,
                    "context": m.context,
                }
                for m in matches
            ], ensure_ascii=False, indent=2))
            return 0 if matches else 1
        if not matches:
            print("No matches found.")
            return 1
        for i, m in enumerate(matches, 1):
            err_note = "exact" if m.errors == 0 else f"{m.errors} edit(s)"
            print(f"{i}. {_fmt_time(m.second)} ({m.second:.2f}s) | Ch {m.chapter_index}: {m.chapter_title} | {m.pct:.1f}% | {err_note}")
            print(f"   {m.context}")
        return 0

    place_exact: bool | None = None
    if args.from_place is not None:
        place = _resolve_from_place(args, args.book)
        place_exact = place.exact
        loc = at_place(entries, place)
    elif args.second is not None:
        loc = at_second(entries, args.second)
    elif args.percent is not None:
        loc = at_percent(entries, args.percent)
    else:
        loc = at_chapter(entries, args.chapter)

    if loc is None:
        if args.from_place is not None or args.percent is not None:
            if args.json:
                print(json.dumps({"found": False, "reason": "no sound yet"}, ensure_ascii=False, indent=2))
            else:
                what = "reading place" if args.from_place is not None else "percent"
                print(f"No sound yet for that {what}.")
            return 1
        if args.json:
            print("null")
        else:
            print("Not found.")
        return 1

    if args.json:
        payload: dict[str, object] = {
            "second": loc.second,
            "time": _fmt_time(loc.second),
            "sentence_id": loc.sentence_id,
            "chapter_index": loc.chapter_index,
            "chapter_title": loc.chapter_title,
            "pct": loc.pct,
            "text": loc.text,
            "spine_path": loc.spine_path,
            "paragraph": loc.paragraph,
            "char_start": loc.char_start,
            "char_end": loc.char_end,
            "in_pause": loc.in_pause,
        }
        if place_exact is not None:
            payload["exact"] = place_exact
            payload["rewound_sentences"] = loc.rewound_sentences
            if loc.fallback_reason or place_exact is False:
                payload["fallback_reason"] = loc.fallback_reason
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    pause_note = " (pause)" if loc.in_pause else ""
    approx_note = f" ({_approx_note('approx', loc.rewound_sentences, loc.fallback_reason)})" if place_exact is False else ""
    print(f"{_fmt_time(loc.second)} ({loc.second:.2f}s){pause_note}{approx_note} | Ch {loc.chapter_index}: {loc.chapter_title} | {loc.pct:.1f}%")
    print(loc.text)
    return 0


def _cmd_place(args: argparse.Namespace) -> int:
    client = _client_from_args(args)
    if args.place_command == "check":
        doc_id = partial_md5(args.book) if args.book else None
        client.check()
        if args.json:
            out: dict[str, object] = {"ok": True, "server": client.server}
            if doc_id is not None:
                out["document"] = doc_id
            print(json.dumps(out, ensure_ascii=False, indent=2))
        else:
            extra = f" (document {doc_id})" if doc_id else ""
            print(f"Sync login OK: {client.server}{extra}")
        return 0

    if args.place_command == "get":
        place = client.get(args.book, include_skipped=args.include_skipped)
        if args.json:
            print(json.dumps(place_to_dict(place), ensure_ascii=False, indent=2))
        else:
            mode = "exact" if place.exact else f"approximate ({place.fallback_reason or 'percentage fallback'})"
            dev = f" | device: {place.device}" if place.device else ""
            print(f"Ch {place.chapter_index}, para {place.paragraph}, char {place.char} | {place.pct:.1f}% | {mode}{dev}")
            if place.xpointer:
                print(place.xpointer)
        return 0

    # put
    if args.map_path is not None:
        if args.second is None:
            raise ValueError("--second is required when using --map")
        entries = load_map(args.map_path)
        book = read_epub(args.book, include_skipped=args.include_skipped)
        expected_bid = book_content_id(book)
        if any(e.book_id and e.book_id != expected_bid for e in entries):
            raise PlaceError("map belongs to a different book")
        loc = at_second(entries, args.second)
        if loc is None:
            raise PlaceError("map has no entries")
        matched_ch = next((c for c in book.chapters if c.index == loc.chapter_index and c.spine_path == loc.spine_path), None)
        if matched_ch is None or not any(
            s.anchor.paragraph == loc.paragraph
            and s.anchor.char_start == loc.char_start
            and s.anchor.char_end == loc.char_end
            and s.text == loc.text
            for s in matched_ch.sentences
        ):
            raise PlaceError("map does not match this EPUB (different book)")
        ours = TextPlace(chapter_index=loc.chapter_index, paragraph=loc.paragraph, char=loc.char_start, pct=loc.pct)
    elif args.percent is not None:
        if not 0.0 <= args.percent <= 100.0:
            raise ValueError("percent must be between 0 and 100")
        ours = xpointer_to_position(args.book, "", args.percent / 100.0, include_skipped=args.include_skipped)
    elif args.chapter is not None:
        ours = TextPlace(chapter_index=args.chapter, paragraph=args.paragraph, char=args.char)
    else:
        raise ValueError("specify one of --chapter, --percent, or --map with --second")

    try:
        server_now: TextPlace | None = client.get(args.book, include_skipped=args.include_skipped)
    except PlaceNotFoundError:
        server_now = None
    before = (
        server_now
        if args.before is None
        else (None if args.before.strip().lower() == "none" else _load_place_json(args.before))
    )
    action = decide(before, server_now, ours, allow_back=args.back)
    if args.force:
        action = SyncAction.WRITE
    elif action is SyncAction.KEEP:
        if args.json:
            print(json.dumps({"action": action.value, "written": False}, ensure_ascii=False, indent=2))
        else:
            print("Kept server reading place (not further ahead).")
        return 0
    elif action is SyncAction.ASK:
        inexact_guess = server_now is not None and not server_now.exact and before == server_now
        if args.json:
            payload_ask: dict[str, object] = {"action": action.value, "written": False}
            if inexact_guess:
                payload_ask["reason"] = (
                    "server reading place is only a guess from percentage; pass --back or --force to overwrite"
                )
            print(json.dumps(payload_ask, ensure_ascii=False, indent=2))
        elif inexact_guess:
            print(
                "Server reading place did not fit our text (only a guess from percentage); "
                "pass --back or --force to overwrite.",
                file=sys.stderr,
            )
        else:
            print("Server reading place moved meanwhile; not overwriting.", file=sys.stderr)
        return 3

    remote = client.put(args.book, ours, include_skipped=args.include_skipped)
    if args.json:
        print(json.dumps({
            "action": action.value,
            "written": True,
            "document": remote.document,
            "progress": remote.progress,
            "percentage": remote.percentage,
            "chapter_index": ours.chapter_index,
            "paragraph": ours.paragraph,
            "char": ours.char,
        }, ensure_ascii=False, indent=2))
    else:
        print(f"Wrote reading place: Ch {ours.chapter_index}, para {ours.paragraph}, char {ours.char} ({remote.percentage * 100:.1f}%)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            return _cmd_inspect(args)
        if args.command == "make":
            return _cmd_make(args)
        if args.command == "where":
            return _cmd_where(args)
        if args.command == "place":
            return _cmd_place(args)
        parser.error(f"unknown command: {args.command}")
    except (EpubError, SpeakError, PackageError, PlaceError, FileNotFoundError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0
