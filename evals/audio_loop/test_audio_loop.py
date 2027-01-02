"""The benchmark's own correctness: its statistics, and a short smoke run (idle level, no sockets) on a made-up clock.
How late frames really are is the benchmark's to measure, on a quiet machine; a test cannot ask it of a busy one."""

import time

from onmysayso_voice.transport.fake import run_simulated

from evals.audio_loop import run as bench


def test_summary_percentiles():
    s = bench.summary([float(i) for i in range(1, 101)])
    assert s["n"] == 100 and s["max"] == 100.0 and 49 < s["p50"] < 52 and 98 < s["p99"] <= 100
    assert bench.summary([])["n"] == 0


def test_spread_across_runs():
    s = bench.spread([1.0, 2.0, 3.0])
    assert (s["mean"], s["min"], s["max"]) == (2.0, 1.0, 3.0) and s["sd"] == 1.0


def test_frames_are_the_size_the_livekit_transport_delivers():
    assert bench.FRAME_MS == 10 and bench.FRAME_BYTES == 320


def test_an_idle_run_measures_frames_a_barge_in_and_no_false_cut(monkeypatch):
    monkeypatch.setattr(bench, "perf", lambda: time.perf_counter())  # looked up at each use, so that it is the made-up one
    worked = time.process_time()
    r = run_simulated(bench.one_run("idle", 12.0, {}, stream_first_sentence=False, speech=None))
    # The core keeps up: 12 s of audio costs it well under 12 s of processor time, however long it had to wait for one.
    assert time.process_time() - worked < 6.0
    assert r["frames"] >= 600  # 12 s at 100 per second, less the 2 s warm-up
    assert r["lateness_ms"]["p99"] < 50 and r["barge_in"]["false_cuts"] == 0
    assert r["barge_in"]["events"] >= 1 and r["barge_in"]["missed"] == 0
    assert 400 < r["barge_in"]["reaction_ms"]["p50"] < 800  # the policy needs 600 ms of speech over the reply
    assert r["turns"]["speech_end_to_first_audio_ms"]["n"] >= 1  # the core's own voice_turn timings were collected
    agg = bench.aggregate([r, r])
    assert agg["runs"] == 2 and "p99" in agg["lateness_ms"]
    assert "idle" in bench.render("idle", agg)


def _tone(ms: int, amp: int = 4000) -> bytes:
    import array
    return array.array("h", [amp if i % 2 else -amp for i in range(16 * ms)]).tobytes()


def _quiet(ms: int) -> bytes:
    return bytes(32 * ms)


def test_a_500_ms_pause_is_split_by_a_400_ms_hang_and_not_by_a_600_ms_one():
    from evals.audio_loop import vad_hang
    pcm = _quiet(300) + _tone(900) + _quiet(500) + _tone(900) + _quiet(1500) + _tone(900) + _quiet(1500)
    r = vad_hang.analyse([pcm], (600, 400))
    assert r["per_hang"]["600"]["utterances"] == 2 and r["per_hang"]["400"]["utterances"] == 3
    assert r["extra_utterances_with_short_hang"] == 1 and r["pauses_between_speech"]["split_by_short_hang_only"] == 1
    assert r["pauses_between_speech"]["400_to_600_ms"] == 1 and r["endpoint_time_saved_ms"] == 210


def test_only_microphone_tracks_are_read_and_nothing_identifying_is_reported(tmp_path):
    import json
    import wave

    from evals.audio_loop import vad_hang
    call = tmp_path / "call1"
    call.mkdir()
    for name, rate in (("mic.wav", 16000), ("reply.wav", 24000)):
        with wave.open(str(call / name), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(_quiet(500))
    (call / "events.jsonl").write_text(json.dumps({"event": "microphone_start", "file": "mic.wav", "identity": "@x:y"}) + "\n"
                                       + json.dumps({"event": "call_start", "reply_file": "reply.wav"}) + "\n")
    assert [p.name for p in vad_hang.mic_tracks(tmp_path)] == ["mic.wav"]
    pcm = vad_hang.read_pcm(call / "mic.wav")
    assert pcm is not None
    assert "@x:y" not in json.dumps(vad_hang.analyse([pcm], (600, 400)))
