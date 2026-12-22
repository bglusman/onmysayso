import json
import wave

import pytest

from scripts.diagnose_call_audio import intervals, summarize


def test_call_summary_counts_speech_during_assistant(tmp_path):
    path = tmp_path / "mic.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes((1000).to_bytes(2, "little", signed=True) * 32000)
    base = 1_000_000_000
    events = [
        {"event": "microphone_start", "file": path.name, "identity": "example", "time_ns": base},
        {"event": "reply_start", "time_ns": base + 500_000_000},
        {"event": "reply_drained", "time_ns": base + 1_500_000_000},
        {"event": "training_attempt", "time_ns": base + 1_600_000_000},
    ]
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps(event) for event in events))
    result = summarize(tmp_path)
    assert result["assistant_replies_completed"] == 1
    assert result["training_attempts"] == 1
    assert result["microphones"][0]["speech_while_assistant_s_approx"] == 1.0
    assert result["microphones"][0]["speech_outside_assistant_s_approx"] == 1.0


def test_an_interrupted_reply_is_not_paired_with_the_next_drain():
    events = [
        {"event": "reply_start", "time_ns": 1},  # barge-in: never drained
        {"event": "reply_start", "time_ns": 10},
        {"event": "reply_drained", "time_ns": 20},
    ]
    assert intervals(events) == [(10, 20)]


def test_a_truncated_log_and_blank_lines_are_counted_not_fatal(tmp_path):
    path = tmp_path / "mic.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 320)
    lines = [json.dumps({"event": "microphone_start", "file": path.name, "time_ns": 0}), "", '{"event": "reply_st']
    (tmp_path / "events.jsonl").write_text("\n".join(lines))
    result = summarize(tmp_path)
    assert result["malformed_event_lines"] == 1
    assert result["microphones"][0]["header_unfinalized"] is False


def test_a_microphone_file_outside_the_call_directory_is_refused(tmp_path):
    line = json.dumps({"event": "microphone_start", "file": "../other.wav", "time_ns": 0})
    (tmp_path / "events.jsonl").write_text(line)
    with pytest.raises(ValueError, match="plain name"):
        summarize(tmp_path)
