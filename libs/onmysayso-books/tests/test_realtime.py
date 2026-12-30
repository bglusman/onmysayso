"""Tests for real-time sentence speech API (A): one sentence, streaming from place, bounded lookahead, immediate map."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from books_fakes import FakeSynthesizer, make_epub3

from onmysayso_books import (
    SpokenSentence,
    TextPlace,
    load_map,
    read_epub,
    speak_from_place_async,
    speak_sentence,
    speak_sentence_async,
)
from onmysayso_books.speak import BYTES_PER_SECOND, SpeakOptions, synthesize_book_async


def _two_chapter_epub(tmp_path: Path) -> Path:
    return make_epub3(
        tmp_path / "harbor.epub",
        chapters=[
            ("c1", "ch1.xhtml", "<p>One bell rang. Two ships sailed.</p><p>Three lamps lit.</p>"),
            ("c2", "ch2.xhtml", "<p>Four waves rolled. Five gulls cried.</p>"),
        ],
    )


def test_speak_one_sentence_returns_pcm_length_place_caches_and_writes_map_immediately(tmp_path: Path) -> None:
    book = read_epub(_two_chapter_epub(tmp_path))
    work = tmp_path / "work"
    synth = FakeSynthesizer(samples_per_char=240, chunk_samples=240)

    ch1 = book.active_chapters[0]
    sent0 = ch1.sentences[0]

    spoken = asyncio.run(speak_sentence_async(book, ch1, sent0, work, synth))
    assert isinstance(spoken, SpokenSentence)
    assert spoken.chapter_index == 1
    assert spoken.chapter_title == ch1.title
    assert spoken.sentence == sent0
    assert spoken.pcm and len(spoken.pcm) == len(sent0.text) * 240 * 2
    assert spoken.duration_s == pytest.approx(len(spoken.pcm) / BYTES_PER_SECOND)
    assert spoken.place == TextPlace(
        chapter_index=1,
        paragraph=sent0.anchor.paragraph,
        char=sent0.anchor.char_start,
        sentence_id=sent0.id,
        pct=round(sent0.pct_start, 4),
        exact=True,
    )
    assert spoken.synthesized_pieces == 1
    assert spoken.reused_pieces == 0

    # Time map exists immediately after this single sentence, before the chapter WAV is built.
    assert not (work / "chapters" / "c001.wav").exists()
    entries = load_map(work)
    assert len(entries) == 1
    assert entries[0].id == sent0.id
    assert entries[0].start_s == 0.0
    assert entries[0].end_s == pytest.approx(spoken.duration_s, abs=1e-5)

    # Second call returns stored PCM with zero new TTS calls (also accepts int chapter + str sentence id).
    synth2 = FakeSynthesizer(samples_per_char=240, chunk_samples=240)
    cached = speak_sentence(book, 1, sent0.id, work, tts_host="127.0.0.1", tts_port=10200, synthesizer=synth2)
    assert cached.pcm == spoken.pcm
    assert cached.duration_s == spoken.duration_s
    assert cached.place == spoken.place
    assert synth2.calls == []
    assert cached.synthesized_pieces == 0
    assert cached.reused_pieces == 1


def test_speak_from_place_walks_across_chapters_stoppable_and_bounded_lookahead(tmp_path: Path) -> None:
    book = read_epub(_two_chapter_epub(tmp_path))

    # Start at sentence 2 of chapter 1 and walk into chapter 2, stopping early after 3 sentences.
    start_sent = book.active_chapters[0].sentences[1]
    start_place = TextPlace(
        chapter_index=1,
        paragraph=start_sent.anchor.paragraph,
        char=start_sent.anchor.char_start,
        sentence_id=start_sent.id,
        pct=start_sent.pct_start,
        exact=True,
    )

    async def _run_lookahead(lookahead: int) -> tuple[list[str], int, int]:
        work = tmp_path / f"work_la_{lookahead}"
        synth = FakeSynthesizer(samples_per_char=240, chunk_samples=240)
        got: list[str] = []
        calls_after_first = 0
        gen = speak_from_place_async(book, work, synth, place=start_place, lookahead=lookahead)
        try:
            async for item in gen:
                got.append(item.sentence.text)
                # Map already contains this sentence as soon as it is yielded (before chapter completes).
                entries = load_map(work)
                assert any(e.id == item.sentence.id for e in entries)
                if len(got) == 1:
                    # Wait briefly so background lookahead producer + off-loop file I/O can fill up to lookahead and block.
                    await asyncio.sleep(0.05)
                    calls_after_first = len(synth.calls)
                if len(got) == 3:
                    break
        finally:
            await gen.aclose()
        return got, calls_after_first, len(synth.calls)

    # lookahead=0: strictly lazy — only sentence 1 synthesized after pulling 1.
    got0, after1_0, total0 = asyncio.run(_run_lookahead(0))
    assert got0 == ["Two ships sailed.", "Three lamps lit.", "Four waves rolled."]
    assert after1_0 == 1
    assert total0 == 3

    # lookahead=1: prefetches 1 ahead and stops at 1 ahead (1 yielded + 1 buffered = 2).
    got1, after1_1, total1 = asyncio.run(_run_lookahead(1))
    assert got1 == ["Two ships sailed.", "Three lamps lit.", "Four waves rolled."]
    assert after1_1 == 2
    assert total1 <= 4  # 3 yielded + at most 1 lookahead before close

    # lookahead=2: prefetches 2 ahead and stops at 2 ahead (1 yielded + 2 buffered = 3).
    got2, after1_2, _total2 = asyncio.run(_run_lookahead(2))
    assert got2 == ["Two ships sailed.", "Three lamps lit.", "Four waves rolled."]
    assert after1_2 == 3

    # Negative lookahead rejected.
    with pytest.raises(ValueError, match="lookahead"):
        asyncio.run(_run_lookahead(-1))


def test_whole_book_uses_realtime_sentence_function(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import onmysayso_books.speak as speak_mod

    book = read_epub(_two_chapter_epub(tmp_path))
    work = tmp_path / "work_whole"
    seen_ids: list[str] = []
    stream_calls = 0
    orig_sent = speak_mod.speak_sentence_async
    orig_stream = speak_mod.speak_from_place_async

    async def _spy_sent(*args, **kwargs):
        res = await orig_sent(*args, **kwargs)
        seen_ids.append(res.sentence.id)
        return res

    async def _spy_stream(*args, **kwargs):
        nonlocal stream_calls
        stream_calls += 1
        async for item in orig_stream(*args, **kwargs):
            yield item

    monkeypatch.setattr(speak_mod, "speak_sentence_async", _spy_sent)
    monkeypatch.setattr(speak_mod, "speak_from_place_async", _spy_stream)
    res = asyncio.run(synthesize_book_async(book, work, FakeSynthesizer(), options=SpeakOptions()))
    expected_ids = [s.id for ch in book.active_chapters for s in ch.sentences]
    assert stream_calls == 2
    assert seen_ids == expected_ids
    assert len(res.chapters) == 2


def test_only_async_reader_exists_and_lookahead_waits_only_on_first_sentence(tmp_path: Path) -> None:
    import time

    import onmysayso_books
    import onmysayso_books.speak as speak_mod

    assert not hasattr(onmysayso_books, "speak_from_place")
    assert not hasattr(speak_mod, "speak_from_place")

    book = read_epub(_two_chapter_epub(tmp_path))
    work = tmp_path / "work_timing"

    class _SlowSynth(FakeSynthesizer):
        async def synthesize_pcm(self, text: str, on_start=None):
            await asyncio.sleep(0.30)
            async for chunk in super().synthesize_pcm(text, on_start=on_start):
                yield chunk

    async def _measure() -> list[float]:
        waits: list[float] = []
        gen = speak_from_place_async(book, work, _SlowSynth(samples_per_char=240, chunk_samples=240), lookahead=2)
        try:
            for idx in range(4):
                t0 = time.monotonic()
                await gen.__anext__()
                waits.append(time.monotonic() - t0)
                if idx < 3:
                    await asyncio.sleep(0.80)
        finally:
            await gen.aclose()
        return waits

    waits = asyncio.run(_measure())
    assert waits[0] >= 0.25
    assert all(w < 0.12 for w in waits[1:]), f"expected only first sentence to wait, got {waits}"


def test_time_map_writes_constant_bytes_at_sentence_10_and_3000_off_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    sents_html = " ".join(f"Harbor sentence number {i} rang." for i in range(1, 3006))
    epub = make_epub3(tmp_path / "big.epub", chapters=[("c1", "ch1.xhtml", f"<p>{sents_html}</p>")], include_cover=False)
    book = read_epub(epub)
    work = tmp_path / "work_big"

    # Count bytes written to disk per sentence via os.write and Path/io writes.
    written_this_sentence = 0
    orig_os_write = os.write
    orig_fdopen = os.fdopen

    class _CountingFile:
        def __init__(self, inner) -> None:
            self._inner = inner

        def write(self, data):
            nonlocal written_this_sentence
            written_this_sentence += len(data)
            return self._inner.write(data)

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *a):
            return self._inner.__exit__(*a)

    def _spy_os_write(fd: int, data: bytes) -> int:
        nonlocal written_this_sentence
        written_this_sentence += len(data)
        return orig_os_write(fd, data)

    def _spy_fdopen(fd: int, mode: str = "r", *a, **kw):
        fh = orig_fdopen(fd, mode, *a, **kw)
        return _CountingFile(fh) if "w" in mode or "a" in mode else fh

    monkeypatch.setattr(os, "write", _spy_os_write)
    monkeypatch.setattr(os, "fdopen", _spy_fdopen)

    to_thread_calls = 0
    orig_to_thread = asyncio.to_thread

    async def _spy_to_thread(func, /, *args, **kwargs):
        nonlocal to_thread_calls
        to_thread_calls += 1
        return await orig_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", _spy_to_thread)

    synth = FakeSynthesizer(samples_per_char=10, chunk_samples=10)
    bytes_by_idx: dict[int, int] = {}

    async def _run() -> None:
        nonlocal written_this_sentence
        idx = 0
        async for _item in speak_from_place_async(book, work, synth, lookahead=0):
            idx += 1
            if idx in (10, 3000):
                bytes_by_idx[idx] = written_this_sentence
            written_this_sentence = 0
            if idx >= 3001:
                break

    asyncio.run(_run())
    assert bytes_by_idx[10] > 0
    assert bytes_by_idx[3000] <= bytes_by_idx[10] * 2, (
        f"bytes written grew with book size: at 10 = {bytes_by_idx[10]}, at 3000 = {bytes_by_idx[3000]}"
    )
    assert to_thread_calls >= 3000, "file work must run off the event loop via asyncio.to_thread"
    entries = load_map(work)
    assert len(entries) == 3001


def test_two_readers_in_two_threads_share_one_work_folder(tmp_path: Path) -> None:
    import threading

    book = read_epub(_two_chapter_epub(tmp_path))
    work = tmp_path / "shared_work"
    errors: list[BaseException] = []
    results: dict[int, list[str]] = {}

    def _worker(tid: int) -> None:
        try:
            synth = FakeSynthesizer(samples_per_char=240, chunk_samples=240)

            async def _read_all() -> list[str]:
                out: list[str] = []
                async for item in speak_from_place_async(book, work, synth, lookahead=2):
                    out.append(item.sentence.text)
                return out

            results[tid] = asyncio.run(_read_all())
        except Exception as exc:  # noqa: BLE001  # pragma: no cover - asserted empty below
            errors.append(exc)

    t1 = threading.Thread(target=_worker, args=(1,))
    t2 = threading.Thread(target=_worker, args=(2,))
    t1.start()
    t2.start()
    t1.join(timeout=15)
    t2.join(timeout=15)
    assert errors == []
    expected = [s.text for ch in book.active_chapters for s in ch.sentences]
    assert results[1] == expected and results[2] == expected
    entries = load_map(work)
    assert [e.text for e in entries] == expected


def test_speak_from_place_async_server_error_stop_and_chapter_pause(tmp_path: Path) -> None:
    import time

    from onmysayso_books.speak import SpeakError

    book = read_epub(_two_chapter_epub(tmp_path))

    # 1. Server error is raised, NEVER mistaken for end of book (both lookahead=0 and lookahead=2).
    for la in (0, 2):
        synth = FakeSynthesizer(fail_on_call=2, retryable_error=False)
        got: list[str] = []

        async def _consume(lookahead: int = la, s: FakeSynthesizer = synth, acc: list[str] = got) -> None:
            async for item in speak_from_place_async(book, tmp_path / f"err_{lookahead}", s, lookahead=lookahead):
                acc.append(item.sentence.text)

        with pytest.raises(SpeakError, match="simulated server failure"):
            asyncio.run(_consume())
        assert got == ["One bell rang."]

    # 2. Stopping (aclose / break) cancels an in-flight slow producer promptly without synthesizing more.
    class _VerySlowSynth(FakeSynthesizer):
        def __init__(self) -> None:
            super().__init__(samples_per_char=240, chunk_samples=240)
            self.started: list[str] = []

        async def synthesize_pcm(self, text: str, on_start=None):
            self.started.append(text)
            if len(self.started) >= 2:
                await asyncio.Event().wait()
            async for chunk in super().synthesize_pcm(text, on_start=on_start):
                yield chunk

    slow = _VerySlowSynth()

    async def _stop_fast() -> float:
        gen = speak_from_place_async(book, tmp_path / "stop_fast", slow, lookahead=2)
        first = await gen.__anext__()
        assert first.sentence.text == "One bell rang."
        await asyncio.sleep(0.05)  # let producer begin sentence 2 and block indefinitely
        t0 = time.monotonic()
        try:
            await asyncio.wait_for(gen.aclose(), timeout=1.0)
        except TimeoutError:
            pytest.fail("aclose did not cancel in-flight producer within 1.0s")
        return time.monotonic() - t0

    close_elapsed = asyncio.run(_stop_fast())
    assert close_elapsed < 0.5, f"aclose waited on producer instead of cancelling: {close_elapsed:.2f}s"
    assert len(slow.calls) == 1

    # 3. Exact pause_before_s across sentence, paragraph, and chapter boundaries (lookahead=0 and lookahead=2).
    opts = SpeakOptions(sentence_pause_s=0.25, paragraph_pause_s=0.70, chapter_pause_s=1.40)
    for la in (0, 2):
        async def _pauses(lookahead: int = la) -> list[float]:
            out: list[float] = []
            async for item in speak_from_place_async(
                book, tmp_path / f"pause_{lookahead}", FakeSynthesizer(), lookahead=lookahead, options=opts
            ):
                out.append(item.pause_before_s)
            return out

        assert asyncio.run(_pauses()) == [0.0, 0.25, 0.70, 1.40, 0.25]


def test_stop_wins_when_background_voice_fails_for_later_sentence(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    book = read_epub(_two_chapter_epub(tmp_path))
    synth = FakeSynthesizer(fail_on_call=2, retryable_error=False)
    second_id = book.active_chapters[0].sentences[1].id

    async def _stop_after_bg_fail() -> str:
        gen = speak_from_place_async(book, tmp_path / "stop_bg_fail", synth, lookahead=2)
        first = await gen.__anext__()
        await asyncio.sleep(0.05)  # let background producer fail on sentence 2
        await gen.aclose()
        return first.sentence.text

    with caplog.at_level(logging.WARNING, logger="onmysayso_books.speak"):
        got = asyncio.run(_stop_after_bg_fail())

    assert got == "One bell rang."
    assert second_id in caplog.text
    assert "Two ships sailed." not in caplog.text
