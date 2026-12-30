"""Tests for onmysayso_books.speak: pauses, pronunciations, exact map, resume, limits, and gentle backoff."""

from __future__ import annotations

import asyncio
import json
import math
import os
import wave
from pathlib import Path

import pytest
from books_fakes import FakeClock, FakeSynthesizer, make_epub3

from onmysayso_books.epub import read_epub
from onmysayso_books.speak import (
    BYTES_PER_SECOND,
    CHANNELS,
    SAMPLE_RATE,
    SAMPLE_WIDTH,
    SpeakError,
    SpeakOptions,
    compile_pronunciations,
    load_pronunciations,
    parse_chapter_spec,
    split_into_pieces,
    synthesize_book_async,
)


def _mode(path: Path) -> int:
    return os.stat(path).st_mode & 0o777


def test_pronunciations_and_piece_splitting(tmp_path: Path) -> None:
    pfile = tmp_path / "pron.txt"
    pfile.write_text("# comment\n\nNorthbrook = north brook\nKestrel = KES trell\nbell = brass bell\n")
    rules = load_pronunciations(pfile)
    apply = compile_pronunciations(rules)
    assert apply("The bell in Northbrook rang for kestrel and bells.") == "The brass bell in north brook rang for KES trell and bells."

    # Single-pass substitution must not loop when replacement contains original key.
    assert compile_pronunciations([("fog", "thick fog")])("fog rolled in") == "thick fog rolled in"

    pieces = split_into_pieces(
        "The lantern keeper climbed the spiral stair carefully, listening to the gale outside; "
        "every pane rattled against the iron frame, and far below the breakers thundered over the dark reef.",
        max_chars=80,
    )
    assert len(pieces) >= 3
    assert all(len(p) <= 85 for p in pieces)
    assert pieces[0].startswith("The lantern keeper")


def test_parse_chapter_spec() -> None:
    assert parse_chapter_spec("2") == frozenset({2})
    assert parse_chapter_spec("1-3") == frozenset({1, 2, 3})
    assert parse_chapter_spec("1, 3-4") == frozenset({1, 3, 4})
    for bad in ("", "0", "3-1", "a-b", "1-"):
        with pytest.raises(ValueError):
            parse_chapter_spec(bad)


def test_synthesizes_24khz_mono_wav_with_exact_measured_map_and_pauses(tmp_path: Path) -> None:
    epub = make_epub3(
        tmp_path / "book.epub",
        chapters=[
            ("c1", "ch1.xhtml", "<p>Alpha one. Beta two.</p><p>Gamma three.</p>"),
            ("c2", "ch2.xhtml", "<p>Delta four.</p>"),
        ],
    )
    book = read_epub(epub)
    work = tmp_path / "work"
    synth = FakeSynthesizer(samples_per_char=240, chunk_samples=240)
    opts = SpeakOptions(sentence_pause_s=0.25, paragraph_pause_s=0.60, chapter_pause_s=1.0)
    res = asyncio.run(
        synthesize_book_async(
            book, work, synth, options=opts, pronunciations=[("Alpha", "AL fah")],
        )
    )

    assert len(res.chapters) == 2
    assert res.synthesized_pieces == 4
    assert res.reused_pieces == 0
    # Pronunciation applied to spoken text only; map keeps original text.
    assert synth.calls[0] == "AL fah one."

    # Private modes on dirs (0700) and files (0600).
    assert _mode(work) == 0o700
    assert _mode(work / "chapters") == 0o700
    assert _mode(work / "map.jsonl") == 0o600
    for ch in res.chapters:
        assert _mode(ch.wav_path) == 0o600
        with wave.open(str(ch.wav_path), "rb") as wf:
            assert (wf.getframerate(), wf.getnchannels(), wf.getsampwidth()) == (SAMPLE_RATE, CHANNELS, SAMPLE_WIDTH)
            assert math.isclose(wf.getnframes() / SAMPLE_RATE, ch.duration_s, rel_tol=1e-9)

    rows = [json.loads(line) for line in res.map_path.read_text(encoding="utf-8").splitlines()]
    assert [r["text"] for r in rows] == ["Alpha one.", "Beta two.", "Gamma three.", "Delta four."]
    # Sentence pause between Alpha and Beta; paragraph pause between Beta and Gamma.
    assert math.isclose(rows[1]["start_s"] - rows[0]["end_s"], 0.25, abs_tol=1e-5)
    assert math.isclose(rows[2]["start_s"] - rows[1]["end_s"], 0.60, abs_tol=1e-5)
    # Chapter 2 starts after chapter 1 duration including trailing chapter pause.
    assert math.isclose(rows[3]["start_s"], res.chapters[0].duration_s, abs_tol=1e-5)
    # Audio duration of each sentence equals exact spoken text length * samples_per_char / SAMPLE_RATE.
    assert math.isclose(rows[0]["end_s"] - rows[0]["start_s"], len("AL fah one.") * 240 / SAMPLE_RATE, abs_tol=1e-5)
    assert res.total_audio_s == pytest.approx(sum(c.duration_s for c in res.chapters))


def test_resumes_after_mid_chapter_failure_without_half_chapter_wav(tmp_path: Path) -> None:
    epub = make_epub3(
        tmp_path / "resume.epub",
        chapters=[
            ("c1", "ch1.xhtml", "<p>One. Two. Three.</p>"),
            ("c2", "ch2.xhtml", "<p>Four.</p>"),
        ],
    )
    book = read_epub(epub)
    work = tmp_path / "work"

    # Fail on sentence 3 of chapter 1 (non-retryable so it stops immediately).
    failing = FakeSynthesizer(fail_on_call=3, retryable_error=False)
    with pytest.raises(SpeakError):
        asyncio.run(synthesize_book_async(book, work, failing))

    # Chapter 1 WAV must NOT exist after failing mid-chapter!
    assert not (work / "chapters" / "c001.wav").exists()
    assert not (work / "chapters" / "c002.wav").exists()
    saved_parts = list((work / "parts" / "c001").glob("*.pcm"))
    assert len(saved_parts) == 2

    # Resume: reuses the 2 finished pieces and only calls TTS for sentences 3 and 4.
    resumed = FakeSynthesizer()
    res = asyncio.run(synthesize_book_async(book, work, resumed))
    assert res.reused_pieces == 2
    assert res.synthesized_pieces == 2
    assert resumed.calls == ["Three.", "Four."]
    assert len(res.chapters) == 2

    # Running a third time over the completed book makes ZERO TTS calls.
    noop = FakeSynthesizer()
    res3 = asyncio.run(synthesize_book_async(book, work, noop))
    assert noop.calls == []
    assert res3.synthesized_pieces == 0
    assert len(res3.chapters) == 2


def test_chapters_from_percent_and_max_hours_options(tmp_path: Path) -> None:
    epub = make_epub3(
        tmp_path / "opts.epub",
        chapters=[
            ("c1", "ch1.xhtml", "<p>First chapter words here.</p>"),
            ("c2", "ch2.xhtml", "<p>Second chapter words here.</p>"),
            ("c3", "ch3.xhtml", "<p>Third chapter words here.</p>"),
        ],
    )
    book = read_epub(epub)
    work1 = tmp_path / "work_ch"
    s1 = FakeSynthesizer()
    r1 = asyncio.run(synthesize_book_async(book, work1, s1, options=SpeakOptions(chapters=frozenset({2}))))
    assert [c.chapter_index for c in r1.chapters] == [2]

    # --from-percent skips sentences wholly before threshold.
    work2 = tmp_path / "work_pct"
    s2 = FakeSynthesizer()
    r2 = asyncio.run(synthesize_book_async(book, work2, s2, options=SpeakOptions(from_percent=50.0)))
    assert len(r2.chapters) == 2  # chapter 2 crosses 50%, chapter 3 is after 50%

    # --max-hours stops cleanly mid-chapter without marking a half chapter finished, then resumes.
    epub_mid = make_epub3(
        tmp_path / "opts_mid.epub",
        chapters=[
            ("c1", "ch1.xhtml", "<p>First sentence words here. Second sentence words here.</p>"),
            ("c2", "ch2.xhtml", "<p>Third sentence words here.</p>"),
        ],
    )
    book_mid = read_epub(epub_mid)
    work3 = tmp_path / "work_max"
    # Each sentence is ~27 chars * 2400 samples = 64,800 samples = 2.7s. Limit 2.0s -> stops after 1st piece.
    s3 = FakeSynthesizer(samples_per_char=2400, chunk_samples=2400)
    r3 = asyncio.run(synthesize_book_async(book_mid, work3, s3, options=SpeakOptions(max_hours=2.0 / 3600.0)))
    assert r3.stopped_early is True
    assert r3.synthesized_pieces == 1
    assert r3.chapters == []
    assert not (work3 / "chapters" / "c001.wav").exists()

    # Resume without limit: reuses piece 1 and finishes both chapters.
    s4 = FakeSynthesizer(samples_per_char=2400, chunk_samples=2400)
    r4 = asyncio.run(synthesize_book_async(book_mid, work3, s4))
    assert r4.reused_pieces == 1
    assert r4.synthesized_pieces == 2
    assert len(r4.chapters) == 2


def test_gentle_mode_measures_delay_and_backs_off(tmp_path: Path) -> None:
    epub = make_epub3(
        tmp_path / "gentle.epub",
        chapters=[("c1", "ch1.xhtml", "<p>One line. Two line. Three line. Four line. Five line.</p>")],
    )
    book = read_epub(epub)
    clock = FakeClock()
    # Fast baseline (0.05s), then two slow responses (1.2s, 1.8s), then fast again (0.05s, 0.05s).
    synth = FakeSynthesizer(clock=clock, ttfa_plan=[0.05, 1.2, 1.8, 0.05, 0.05])
    opts = SpeakOptions(gentle=True, gentle_ttfa_floor_s=0.4, gentle_min_wait_s=2.0, gentle_max_wait_s=16.0)
    res = asyncio.run(synthesize_book_async(book, tmp_path / "w", synth, options=opts, clock=clock, sleeper=clock.sleep))
    assert res.gentle_waits == 2
    assert clock.sleeps == [2.0, 4.0]
    assert res.gentle_wait_s == pytest.approx(6.0)
    assert res.total_audio_s > BYTES_PER_SECOND / BYTES_PER_SECOND


def test_chapters_are_chosen_by_the_numbers_that_inspect_shows(tmp_path: Path) -> None:
    """An empty first chapter once moved every number by one, and the licence was read out in place of the story."""
    epub = make_epub3(tmp_path / "book.epub", chapters=[
        ("c1", "ch1.xhtml", "<div> </div>"),
        ("c2", "ch2.xhtml", "<h1>The Story</h1><p>Once there was a house.</p>"),
        ("c3", "ch3.xhtml", "<h1>THE FULL PROJECT GUTENBERG\u2122 LICENSE</h1><p>Please read this before you use this work.</p>"),
    ])
    book = read_epub(epub)
    options = SpeakOptions(chapters=frozenset({2}))
    done = asyncio.run(synthesize_book_async(book, tmp_path / "work", FakeSynthesizer(), options=options))
    assert [c.chapter_index for c in done.chapters] == [2]
    for left_out in (1, 9):  # empty, and not there at all
        with pytest.raises(ValueError, match=f"no chapter {left_out} "):
            asyncio.run(synthesize_book_async(book, tmp_path / "other", FakeSynthesizer(),
                                              options=SpeakOptions(chapters=frozenset({left_out}))))


@pytest.mark.parametrize("title", ["THE FULL PROJECT GUTENBERG\u2122 LICENSE", "The Full Project Gutenberg License"])
def test_the_licence_of_the_library_is_not_part_of_the_story(tmp_path: Path, title: str) -> None:
    epub = make_epub3(tmp_path / "book.epub", chapters=[("c1", "ch1.xhtml", "<p>Story.</p>"), ("c2", "ch2.xhtml", f"<h1>{title}</h1><p>Terms.</p>")])
    assert [c.index for c in read_epub(epub).active_chapters] == [1]


def test_run_from_place_does_not_rewrite_finished_chapter_without_first_sentences(tmp_path: Path) -> None:
    epub = make_epub3(
        tmp_path / "finished.epub",
        chapters=[
            ("c1", "ch1.xhtml", "<p>One begins. Two continues. Three middle. Four ends.</p>"),
            ("c2", "ch2.xhtml", "<p>Five next chapter.</p>"),
        ],
    )
    book = read_epub(epub)
    work = tmp_path / "work"

    # First run completes chapter 1 fully (all 4 sentences).
    r1 = asyncio.run(
        synthesize_book_async(book, work, FakeSynthesizer(), options=SpeakOptions(chapters=frozenset({1})))
    )
    assert r1.chapters[0].sentence_count == 4
    ch1_wav_before = (work / "chapters" / "c001.wav").read_bytes()
    ch1_map_before = (work / "chapters" / "c001.map.jsonl").read_text(encoding="utf-8")

    # Second run starts from sentence 3 of chapter 1 (into chapter 2).
    third_id = book.active_chapters[0].sentences[2].id
    synth2 = FakeSynthesizer()
    r2 = asyncio.run(
        synthesize_book_async(book, work, synth2, options=SpeakOptions(from_sentence_id=third_id))
    )
    assert (work / "chapters" / "c001.wav").read_bytes() == ch1_wav_before
    assert (work / "chapters" / "c001.map.jsonl").read_text(encoding="utf-8") == ch1_map_before
    assert synth2.calls == ["Five next chapter."]
    assert [c.sentence_count for c in r2.chapters] == [4, 1]


def test_different_book_refuses_to_reuse_same_work_folder(tmp_path: Path) -> None:
    book_a = read_epub(
        make_epub3(tmp_path / "a" / "book.epub", title="Book One", chapters=[("c1", "ch1.xhtml", "<p>Harbor one.</p>")])
        if (tmp_path / "a").mkdir() or True else tmp_path / "a" / "book.epub"
    )
    (tmp_path / "b").mkdir()
    book_b = read_epub(
        make_epub3(tmp_path / "b" / "book.epub", title="Book Two", chapters=[("c1", "ch1.xhtml", "<p>Lantern two.</p>")])
    )
    shared_work = tmp_path / "shared_work"
    asyncio.run(synthesize_book_async(book_a, shared_work, FakeSynthesizer()))

    with pytest.raises(SpeakError, match="different book"):
        asyncio.run(synthesize_book_async(book_b, shared_work, FakeSynthesizer()))


def test_silent_punctuation_sentence_becomes_short_silence_and_book_continues(tmp_path: Path) -> None:
    class _EmptyOnSymbolsSynth(FakeSynthesizer):
        async def synthesize_pcm(self, text: str, on_start=None):
            if not any(ch.isalnum() for ch in text):
                self.calls.append(text)
                if False:
                    yield b""
                return
            async for chunk in super().synthesize_pcm(text, on_start=on_start):
                yield chunk

    epub = make_epub3(
        tmp_path / "breaks.epub",
        chapters=[
            ("c1", "ch1.xhtml", "<p>First scene ends.</p><p>* * *</p><p>Second scene begins.</p>"),
        ],
    )
    book = read_epub(epub)
    work = tmp_path / "work"
    synth = _EmptyOnSymbolsSynth(samples_per_char=240, chunk_samples=240)
    res = asyncio.run(synthesize_book_async(book, work, synth))
    assert len(res.chapters) == 1
    assert res.chapters[0].sentence_count == 3
    assert synth.calls == ["First scene ends.", "Second scene begins."]
    rows = [json.loads(line) for line in res.map_path.read_text(encoding="utf-8").splitlines()]
    assert [r["text"] for r in rows] == ["First scene ends.", "* * *", "Second scene begins."]
    assert rows[1]["end_s"] > rows[1]["start_s"]


def test_voice_speaker_or_text_change_never_reuses_old_speech(tmp_path: Path) -> None:
    from onmysayso_books.speak import speak_sentence_async

    epub = make_epub3(tmp_path / "voice_change.epub", chapters=[("c1", "ch1.xhtml", "<p>One bell rang. Two ships passed.</p>")])
    book = read_epub(epub)
    work = tmp_path / "work"

    s1 = FakeSynthesizer(samples_per_char=240, chunk_samples=240)
    r1 = asyncio.run(synthesize_book_async(book, work, s1, options=SpeakOptions(voice="voice-a", speaker="spk-a")))
    assert r1.synthesized_pieces == 2 and r1.reused_pieces == 0
    wav_a = (work / "chapters" / "c001.wav").read_bytes()

    # Changing voice on the same work folder must NOT reuse cached speech.
    s2 = FakeSynthesizer(samples_per_char=250, chunk_samples=250)
    r2 = asyncio.run(synthesize_book_async(book, work, s2, options=SpeakOptions(voice="voice-b", speaker="spk-a")))
    assert r2.reused_pieces == 0 and r2.synthesized_pieces == 2
    assert s2.calls == ["One bell rang.", "Two ships passed."]
    assert (work / "chapters" / "c001.wav").read_bytes() != wav_a

    # Changing speaker must NOT reuse cached speech.
    s3 = FakeSynthesizer(samples_per_char=260, chunk_samples=260)
    r3 = asyncio.run(synthesize_book_async(book, work, s3, options=SpeakOptions(voice="voice-b", speaker="spk-b")))
    assert r3.reused_pieces == 0 and r3.synthesized_pieces == 2

    # Changing spoken text (pronunciation) must NOT reuse cached speech in either whole-book or single-sentence calls.
    s4 = FakeSynthesizer(samples_per_char=240, chunk_samples=240)
    spoken_p1 = asyncio.run(
        speak_sentence_async(
            book, 1, 0, work, s4,
            options=SpeakOptions(voice="voice-b", speaker="spk-b"),
            pronunciations=[("bell", "brass bell")],
        )
    )
    assert spoken_p1.reused_pieces == 0 and spoken_p1.synthesized_pieces == 1
    assert s4.calls == ["One brass bell rang."]

    s5 = FakeSynthesizer(samples_per_char=240, chunk_samples=240)
    spoken_p2 = asyncio.run(
        speak_sentence_async(
            book, 1, 0, work, s5,
            options=SpeakOptions(voice="voice-b", speaker="spk-b"),
            pronunciations=[("bell", "iron bell")],
        )
    )
    assert spoken_p2.reused_pieces == 0 and spoken_p2.synthesized_pieces == 1
    assert s5.calls == ["One iron bell rang."]
    assert spoken_p2.pcm != spoken_p1.pcm


def test_retryable_tts_error_retries_with_backoff_and_stops_at_max_retries(tmp_path: Path) -> None:
    from onmysayso_client.wyoming_client import WyomingError

    class _FlakySynth(FakeSynthesizer):
        def __init__(self, fail_calls: set[int], *, retryable: bool, clock: FakeClock) -> None:
            super().__init__(clock=clock)
            self.fail_calls = fail_calls
            self.retryable = retryable

        async def synthesize_pcm(self, text: str, on_start=None):
            call_num = len(self.calls) + 1
            if call_num in self.fail_calls:
                self.calls.append(text)
                raise WyomingError(f"transient failure #{call_num}", retryable=self.retryable)
            async for chunk in super().synthesize_pcm(text, on_start=on_start):
                yield chunk

    epub = make_epub3(tmp_path / "retry.epub", chapters=[("c1", "ch1.xhtml", "<p>Hold fast.</p>")])
    book = read_epub(epub)

    # Fails twice retryably, succeeds on attempt 3 with exponential backoff sleeps.
    clock1 = FakeClock()
    flaky_ok = _FlakySynth({1, 2}, retryable=True, clock=clock1)
    opts = SpeakOptions(max_retries=2, retry_wait_s=0.5)
    res = asyncio.run(
        synthesize_book_async(book, tmp_path / "w1", flaky_ok, options=opts, clock=clock1, sleeper=clock1.sleep)
    )
    assert len(res.chapters) == 1
    assert len(flaky_ok.calls) == 3
    assert clock1.sleeps == [0.5, 1.0]

    # Fails past max_retries -> raises SpeakError after max_retries + 1 attempts.
    clock2 = FakeClock()
    flaky_fail = _FlakySynth({1, 2, 3}, retryable=True, clock=clock2)
    with pytest.raises(SpeakError, match="transient failure #3"):
        asyncio.run(
            synthesize_book_async(book, tmp_path / "w2", flaky_fail, options=opts, clock=clock2, sleeper=clock2.sleep)
        )
    assert len(flaky_fail.calls) == 3
    assert clock2.sleeps == [0.5, 1.0]

    # Non-retryable error stops immediately with zero retries and zero sleeps.
    clock3 = FakeClock()
    non_retry = _FlakySynth({1}, retryable=False, clock=clock3)
    with pytest.raises(SpeakError, match="transient failure #1"):
        asyncio.run(
            synthesize_book_async(book, tmp_path / "w3", non_retry, options=opts, clock=clock3, sleeper=clock3.sleep)
        )
    assert len(non_retry.calls) == 1
    assert clock3.sleeps == []


def test_empty_audio_retries_once_then_silence_logs_number_not_words_and_stops_at_three(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    class _EmptyPlanSynth(FakeSynthesizer):
        def __init__(self, empty_calls: set[int]) -> None:
            super().__init__(samples_per_char=240, chunk_samples=240)
            self.empty_calls = empty_calls

        async def synthesize_pcm(self, text: str, on_start=None):
            call_num = len(self.calls) + 1
            if call_num in self.empty_calls:
                self.calls.append(text)
                if False:
                    yield b""
                return
            async for chunk in super().synthesize_pcm(text, on_start=on_start):
                yield chunk

    secret_words = "QUARTZ LANTERN BEACON"
    epub = make_epub3(
        tmp_path / "empty_audio.epub",
        chapters=[
            (
                "c1",
                "ch1.xhtml",
                f"<p>{secret_words} one. Normal two. Retry three. Fail four. Fail five. Fail six.</p>",
            )
        ],
    )
    book = read_epub(epub)

    # Calls:
    # 1, 2 -> sentence 1 fails twice -> retried once, becomes silence, logged by number NOT words, reading continues.
    # 3    -> sentence 2 succeeds (resets streak).
    # 4, 5 -> sentence 3 fails on 4, succeeds on 5 (real audio, not silence).
    # 6, 7 -> sentence 4 fails twice (streak=1).
    # 8, 9 -> sentence 5 fails twice (streak=2).
    # 10,11-> sentence 6 fails twice (streak=3 -> stops with plain SpeakError!).
    synth = _EmptyPlanSynth(empty_calls={1, 2, 4, 6, 7, 8, 9, 10, 11})
    progress_lines: list[str] = []
    with caplog.at_level(logging.WARNING, logger="onmysayso_books.speak"):
        with pytest.raises(SpeakError, match="3.*row|three.*row") as exc_info:
            asyncio.run(synthesize_book_async(book, tmp_path / "w_empty", synth, progress=progress_lines.append))

    # Sentence 1 was tried twice; sentence 3 was retried and succeeded; streak of 3 stopped at sentence 6.
    assert synth.calls[:2] == [f"{secret_words} one.", f"{secret_words} one."]
    assert len(synth.calls) == 11
    # Logs, progress, and error NEVER leak sentence words, and DO cite the sentence number.
    all_messages = "\n".join([caplog.text, *progress_lines, str(exc_info.value)])
    assert "c001-s00001" in all_messages
    for forbidden in ("QUARTZ", "LANTERN", "BEACON", "Fail four", "Fail five", "Fail six"):
        assert forbidden not in all_messages

    # Also verify a book with 2 empty sentences in a row (fewer than 3) succeeds with short silence.
    epub2 = make_epub3(
        tmp_path / "two_empty.epub",
        chapters=[("c1", "ch1.xhtml", f"<p>{secret_words} alpha. Quiet beta. Loud gamma.</p>")],
    )
    book2 = read_epub(epub2)
    synth2 = _EmptyPlanSynth(empty_calls={1, 2, 3, 4})
    res2 = asyncio.run(synthesize_book_async(book2, tmp_path / "w_two", synth2))
    assert len(res2.chapters) == 1 and res2.chapters[0].sentence_count == 3


def test_stop_between_writing_map_and_sound_leaves_nothing_wrong(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from onmysayso_books.where import load_map

    epub = make_epub3(
        tmp_path / "crash.epub",
        chapters=[("c1", "ch1.xhtml", "<p>First bell. Second lantern.</p>")],
    )
    book = read_epub(epub)
    work = tmp_path / "work_crash"

    # 1. Interrupt right between writing c001.map.jsonl and replacing c001.wav.
    orig_replace = os.replace

    def _boom_on_wav(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if str(dst).endswith("c001.wav"):
            raise RuntimeError("simulated stop before wav replace")
        orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", _boom_on_wav)
    with pytest.raises(RuntimeError, match="simulated stop"):
        asyncio.run(synthesize_book_async(book, work, FakeSynthesizer()))

    assert not (work / "chapters" / "c001.wav").exists()
    monkeypatch.setattr(os, "replace", orig_replace)

    # Re-running completes chapter 1 cleanly with zero new TTS calls.
    synth_resume = FakeSynthesizer()
    res = asyncio.run(synthesize_book_async(book, work, synth_resume))
    assert synth_resume.calls == []
    assert len(res.chapters) == 1 and res.chapters[0].sentence_count == 2
    assert [e.text for e in load_map(work)] == ["First bell.", "Second lantern."]

    # 2. Interrupt between writing PCM sound and appending live map line, then resume with 0 TTS calls.
    import onmysayso_books.speak as speak_mod

    work_live = tmp_path / "work_live_trunc"
    orig_append = speak_mod.append_private_line

    def _boom_append(*_a, **_kw) -> None:
        raise RuntimeError("simulated stop before live map append")

    monkeypatch.setattr(speak_mod, "append_private_line", _boom_append)
    with pytest.raises(RuntimeError, match="simulated stop before live map append"):
        asyncio.run(speak_mod.speak_sentence_async(book, 1, 0, work_live, FakeSynthesizer()))
    monkeypatch.setattr(speak_mod, "append_private_line", orig_append)

    synth_live_resume = FakeSynthesizer()
    asyncio.run(speak_mod.speak_sentence_async(book, 1, 0, work_live, synth_live_resume))
    assert synth_live_resume.calls == []
    part_map = work_live / "parts" / "c001" / "map.jsonl"
    assert part_map.is_file()
    with open(part_map, "a", encoding="utf-8") as fh:
        fh.write('{"id": "c001-s00002", "truncated')
    entries = load_map(work_live)
    assert [e.text for e in entries] == ["First bell."]


def test_from_place_earlier_sentence_fills_missing_sentences_without_refusal(tmp_path: Path) -> None:
    epub = make_epub3(
        tmp_path / "fill_earlier.epub",
        chapters=[("c1", "ch1.xhtml", "<p>One begins. Two follows. Three middle. Four ends.</p>")],
    )
    book = read_epub(epub)
    sents = book.active_chapters[0].sentences
    work = tmp_path / "work"

    # First run starts at sentence 3.
    s1 = FakeSynthesizer()
    r1 = asyncio.run(synthesize_book_async(book, work, s1, options=SpeakOptions(from_sentence_id=sents[2].id)))
    assert s1.calls == ["Three middle.", "Four ends."]
    assert r1.chapters[0].sentence_count == 2

    # Second run starts earlier, at sentence 2: must synthesize only sentence 2 and reuse 3 & 4.
    s2 = FakeSynthesizer()
    r2 = asyncio.run(synthesize_book_async(book, work, s2, options=SpeakOptions(from_sentence_id=sents[1].id)))
    assert s2.calls == ["Two follows."]
    assert r2.reused_pieces == 2
    assert r2.synthesized_pieces == 1
    assert r2.chapters[0].sentence_count == 3
    rows = [json.loads(line) for line in r2.map_path.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == [sents[1].id, sents[2].id, sents[3].id]

    # Starting later (sentence 3) with a different voice than the existing earlier chapter (sentence 2) still refuses.
    with pytest.raises(SpeakError, match="earlier sentence"):
        asyncio.run(
            synthesize_book_async(
                book, work, FakeSynthesizer(), options=SpeakOptions(from_sentence_id=sents[2].id, voice="voice-b")
            )
        )


def test_stop_while_remaking_chapter_leaves_no_mismatched_map_and_sound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import onmysayso_books.speak as speak_mod
    from onmysayso_books.where import load_map

    epub = make_epub3(
        tmp_path / "remake_crash.epub",
        chapters=[("c1", "ch1.xhtml", "<p>First bell. Second lantern.</p>")],
    )
    book = read_epub(epub)
    work = tmp_path / "work"

    # Build initial chapter with voice-a.
    r1 = asyncio.run(
        synthesize_book_async(book, work, FakeSynthesizer(samples_per_char=240, chunk_samples=240), options=SpeakOptions(voice="voice-a"))
    )
    assert len(r1.chapters) == 1
    orig_write_text = speak_mod.write_private_text

    # 1. Crash between writing map and replacing WAV (or after replacing WAV before writing map).
    def _boom_on_map_or_meta(path: Path, text: str, *, sync: bool = True) -> None:
        if path.name == "c001.map.jsonl":
            raise RuntimeError("simulated stop before c001.map.jsonl")
        orig_write_text(path, text, sync=sync)

    monkeypatch.setattr(speak_mod, "write_private_text", _boom_on_map_or_meta)
    with pytest.raises(RuntimeError, match="simulated stop"):
        asyncio.run(
            synthesize_book_async(book, work, FakeSynthesizer(samples_per_char=300, chunk_samples=300), options=SpeakOptions(voice="voice-b"))
        )
    monkeypatch.setattr(speak_mod, "write_private_text", orig_write_text)

    # Chapter must NOT still look complete (meta.json removed) while sound/map could disagree.
    assert not (work / "chapters" / "c001.meta.json").exists()

    # Re-running with voice-b finishes cleanly from cached PCM (0 TTS calls) and rebuilds consistent map + sound.
    synth_resume = FakeSynthesizer(samples_per_char=300, chunk_samples=300)
    r2 = asyncio.run(synthesize_book_async(book, work, synth_resume, options=SpeakOptions(voice="voice-b")))
    assert synth_resume.calls == []
    assert len(r2.chapters) == 1
    entries = load_map(work)
    assert [e.text for e in entries] == ["First bell.", "Second lantern."]
    assert entries[0].end_s == pytest.approx(len("First bell.") * 300 / SAMPLE_RATE, abs=1e-5)

    # 2. Also test crash right before os.replace on a re-make (old WAV already exists).
    orig_replace = os.replace

    def _boom_on_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if str(dst).endswith("c001.wav"):
            raise RuntimeError("simulated stop before wav replace on remake")
        orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", _boom_on_replace)
    with pytest.raises(RuntimeError, match="simulated stop before wav replace on remake"):
        asyncio.run(
            synthesize_book_async(book, work, FakeSynthesizer(samples_per_char=360, chunk_samples=360), options=SpeakOptions(voice="voice-c"))
        )
    monkeypatch.setattr(os, "replace", orig_replace)

    assert not (work / "chapters" / "c001.meta.json").exists()
    synth_resume2 = FakeSynthesizer(samples_per_char=360, chunk_samples=360)
    r3 = asyncio.run(synthesize_book_async(book, work, synth_resume2, options=SpeakOptions(voice="voice-c")))
    assert synth_resume2.calls == []
    assert len(r3.chapters) == 1
    entries3 = load_map(work)
    assert entries3[0].end_s == pytest.approx(len("First bell.") * 360 / SAMPLE_RATE, abs=1e-5)
