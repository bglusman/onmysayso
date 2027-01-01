"""Tests for evals.audio_loop.pause_eval."""

from __future__ import annotations

from evals.audio_loop.pause_eval import default_corpus, evaluate_clips, format_report, synthesize


def test_longer_pause_waits_cut_fewer_sentences_and_report_added_wait() -> None:
    clips = [(s.name, s.category, synthesize(s, seed=idx), 1) for idx, s in enumerate(default_corpus())]
    report = evaluate_clips(clips, (0.6, 0.9, 1.2))
    r06, r09, r12 = report["results"]["0.6s"], report["results"]["0.9s"], report["results"]["1.2s"]

    assert r06["cut_off_sentences"] > r09["cut_off_sentences"] > r12["cut_off_sentences"]
    assert (r06["added_wait_ms"], r09["added_wait_ms"], r12["added_wait_ms"]) == (0, 300, 600)
    assert r06["by_category"]["thinking_600_840ms"]["cut_off"] == 12
    assert r09["by_category"]["thinking_600_840ms"]["cut_off"] == 0
    assert r09["by_category"]["long_900_1140ms"]["cut_off"] == 12
    assert r12["by_category"]["long_900_1140ms"]["cut_off"] == 0
    assert r12["by_category"]["very_long_1200_1470ms"]["cut_off"] == 8

    text = format_report(report)
    assert "0.6s" in text and "0.9s" in text and "1.2s" in text and "+   600 ms" in text


def test_long_wait_outlasts_the_clip_tail() -> None:
    # The default 1.8 s tail ends before the room's maximum wait.
    sample = default_corpus()[0]
    report = evaluate_clips([(sample.name, sample.category, synthesize(sample, seed=0), 1)], (3.0,))
    row = report["results"]["3.0s"]
    assert row["total_utterances"] == 1
    assert row["mean_uncut_end_silence_ms"] == row["effective_hang_ms"] == 3000
