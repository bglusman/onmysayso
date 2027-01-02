"""Failing-first regression tests for the third voice-bench review (real-engine faults)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from evals.audio.mix import write_wav_16k
from evals.voice_bench.__main__ import main, run_case, run_suite
from evals.voice_bench.cases import BenchCase, SpeechSpan, tone_samples
from evals.voice_bench.engine import (
    Abilities,
    Answer,
    Ask,
    Audio,
    Clock,
    CoreCall,
    Said,
    TimesLabel,
)
from evals.voice_bench.measure import (
    CONTROL_EARLIER_MS,
    HOLDING_GAP_MS,
    LISTENING_SOUND_MAX_MS,
    MIN_FIRST_SOUND_MS,
    SPEECH_JOIN_GAP_MS,
    CaseMeasurement,
    RunContext,
    Sample,
    aggregate_measurements,
    format_markdown,
    measure_case,
    speech_segments,
)
from onmysayso_voice.transport.types import SAMPLE_RATE

LOUD_20MS = (tone_samples(20.0, amp=0.15) * 32767.0).astype("<i2").tobytes()


def _pcm(duration_ms: float, *, amp: float = 0.15) -> bytes:
    return (tone_samples(duration_ms, amp=amp) * 32767.0).astype("<i2").tobytes()


def _silence(duration_ms: float) -> bytes:
    n = int(round(duration_ms * SAMPLE_RATE / 1000.0))
    return bytes(n * 2)


def _tone_events(start_ms: float, duration_ms: float, *, amp: float = 0.15) -> list[Audio]:
    n_frames = int(round(duration_ms / 20.0))
    frame = _pcm(20.0, amp=amp)
    return [Audio(start_ms + i * 20.0, frame, SAMPLE_RATE) for i in range(n_frames)]


# ------------------------------------------------------------------ 1. Playback, not arrival


def test_burst_of_6s_measures_as_6s_and_flush_empties_queue() -> None:
    from evals.voice_bench.engine import Flush

    # A single 6 s burst arriving at t=500 ms must play from 500 to 6500 ms (6000 ms).
    burst = Audio(500.0, _pcm(6000.0), SAMPLE_RATE)
    segs = speech_segments([burst])
    assert len(segs) == 1
    assert segs[0].start_ms == pytest.approx(500.0, abs=1.0)
    assert segs[0].end_ms == pytest.approx(6500.0, abs=1.0)
    assert segs[0].duration_ms == pytest.approx(6000.0, abs=1.0)

    # A second 2 s burst arriving while the first is playing queues after it (6500..8500).
    segs_q = speech_segments([burst, Audio(1000.0, _pcm(2000.0), SAMPLE_RATE)])
    assert len(segs_q) == 1
    assert segs_q[0].duration_ms == pytest.approx(8000.0, abs=1.0)

    # Flush at t=1500 ms empties everything queued after 1500 ms.
    segs_f = speech_segments([burst, Flush(1500.0)])
    assert len(segs_f) == 1
    assert segs_f[0].start_ms == pytest.approx(500.0, abs=1.0)
    assert segs_f[0].end_ms == pytest.approx(1500.0, abs=1.0)
    assert segs_f[0].duration_ms == pytest.approx(1000.0, abs=1.0)


# ------------------------------------------------------------------ 2. One rule for "is it speaking"


def test_reply_with_internal_pauses_up_to_1300ms_is_one_stretch() -> None:
    assert SPEECH_JOIN_GAP_MS == 1300.0
    # Pauses of 0.4 s and 1.16 s (AmphionLive real pauses) join into ONE stretch.
    events = [
        *_tone_events(500.0, 1000.0),
        *_tone_events(1900.0, 800.0),   # 400 ms gap
        *_tone_events(3860.0, 900.0),   # 1160 ms gap
    ]
    segs = speech_segments(events)
    assert len(segs) == 1
    assert segs[0].start_ms == pytest.approx(500.0, abs=1.0)
    assert segs[0].end_ms == pytest.approx(4760.0, abs=1.0)
    assert segs[0].duration_ms == pytest.approx(4260.0, abs=1.0)

    # A gap of 1320 ms (> 1300 ms) splits into TWO stretches.
    events_split = [*_tone_events(500.0, 500.0), *_tone_events(2320.0, 500.0)]
    segs_split = speech_segments(events_split)
    assert len(segs_split) == 2


def test_cut_in_strictly_longer_than_600ms_else_listening_sound() -> None:
    assert LISTENING_SOUND_MAX_MS == 600.0
    case = BenchCase("req", "request", (SpeechSpan("hello", 1200.0, 200.0),), speech_end_ms=1400.0)
    ab = Abilities(True, True, True, True)
    # Exactly 600 ms is NOT longer than 600 ms -> listening sound (reply separated by > 1.3 s).
    m_600 = measure_case(case, [*_tone_events(500.0, 600.0), *_tone_events(2500.0, 400.0)], ab)
    assert m_600.samples["cut_in_too_early"].value is False
    assert m_600.samples["listening_sound"].value is True
    # 620 ms (> 600 ms) -> cut-in.
    m_620 = measure_case(case, _tone_events(500.0, 620.0), ab)
    assert m_620.samples["cut_in_too_early"].value is True
    assert m_620.samples["listening_sound"].value is False


def test_interruption_uses_control_or_flush_and_cannot_tell_without_control() -> None:
    from evals.voice_bench.engine import Flush

    assert CONTROL_EARLIER_MS == 1500.0
    case = BenchCase(
        "intr", "interruption",
        (SpeechSpan("hi", 400.0, 100.0), SpeechSpan("stop", 400.0, after_reply_ms=500.0, is_interruption=True)),
        500.0,
    )
    ab = Abilities(False, False, False, True)
    # Without a usable control AND no flush -> cannot_tell, never a guess.
    ev_short = _tone_events(700.0, 1000.0)
    ctx_no_ctrl = RunContext(interrupt_start_ms=1200.0, interrupt_end_ms=1600.0, run_end_ms=4000.0)
    m_ct = measure_case(case, ev_short, ab, ctx_no_ctrl)
    assert m_ct.samples["interruption_stop_ms"].status == "cannot_tell"
    assert m_ct.samples["missed_interruption"].status == "cannot_tell"

    # With a control of 4000 ms: ending at 1700 ms (dur 1000 ms, 3000 ms earlier >= 1500) -> stopped!
    ctx_ctrl = RunContext(interrupt_start_ms=1200.0, interrupt_end_ms=1600.0, run_end_ms=6000.0, control_reply_duration_ms=4000.0)
    m_ok = measure_case(case, ev_short, ab, ctx_ctrl)
    assert m_ok.samples["missed_interruption"].value is False
    assert m_ok.samples["interruption_stop_ms"].value == pytest.approx(500.0, abs=1.0)

    # Round 4: falling silent at 3400 ms (2200 ms after t_int, within 3 s) where the 4000 ms control is NOT silent is a stop.
    m_2200 = measure_case(case, _tone_events(700.0, 2700.0), ab, ctx_ctrl)
    assert m_2200.samples["missed_interruption"].value is False
    assert m_2200.samples["interruption_stop_ms"].value == pytest.approx(2200.0, abs=1.0)
    # Playing the full 4000 ms control reply (ending 3500 ms after t_int, > 3 s) -> NOT stopped (missed).
    m_miss = measure_case(case, _tone_events(700.0, 4000.0), ab, ctx_ctrl)
    assert m_miss.samples["missed_interruption"].value is True
    assert m_miss.samples["interruption_stop_ms"].status == "fail"

    # A reply that would have ended by itself soon after the interruption proves nothing: seen with a 3 s reply of a real engine.
    ctx_short = ctx_ctrl._replace(control_reply_duration_ms=1900.0)
    m_short = measure_case(case, ev_short, ab, ctx_short)
    assert m_short.samples["missed_interruption"].status == "cannot_tell"

    # Flush empties queue and counts as stopped even without a control.
    m_fl = measure_case(case, [Audio(700.0, _pcm(6000.0)), Flush(1400.0)], ab, ctx_no_ctrl)
    assert m_fl.samples["missed_interruption"].value is False
    assert m_fl.samples["interruption_stop_ms"].value == pytest.approx(200.0, abs=1.0)


def test_backchannel_uses_control_and_ended_reply_is_na() -> None:
    case = BenchCase(
        "bc", "backchannel",
        (SpeechSpan("hi", 400.0, 100.0), SpeechSpan("mm-hm", 300.0, after_reply_ms=500.0, is_backchannel=True)),
        500.0,
    )
    ab = Abilities(False, False, False, True)
    # Without control -> cannot_tell.
    ctx_no = RunContext(backchannel_start_ms=1200.0, backchannel_end_ms=1500.0, run_end_ms=5000.0)
    m_no = measure_case(case, _tone_events(700.0, 800.0), ab, ctx_no)
    assert m_no.samples["stopped_for_backchannel"].status == "cannot_tell"
    assert m_no.samples["continued_after_backchannel"].status == "cannot_tell"

    # Control reply ended by itself before mm-hm started (dur 400 ms < 500 ms) -> na.
    ctx_ended = RunContext(backchannel_start_ms=1200.0, backchannel_end_ms=1500.0, run_end_ms=5000.0, control_reply_duration_ms=400.0)
    m_na = measure_case(case, _tone_events(700.0, 400.0), ab, ctx_ended)
    assert m_na.samples["stopped_for_backchannel"].status == "na"
    assert m_na.samples["continued_after_backchannel"].status == "na"

    # Control reply is 4000 ms; engine stopped at 1300 ms (dur 600 ms, 3400 ms earlier) and resumed at 3500 ms -> stopped=True, continued=True.
    ctx_ctrl = RunContext(backchannel_start_ms=1200.0, backchannel_end_ms=1500.0, run_end_ms=6000.0, control_reply_duration_ms=4000.0)
    m_stop = measure_case(case, [*_tone_events(700.0, 600.0), *_tone_events(3500.0, 1000.0)], ab, ctx_ctrl)
    assert m_stop.samples["stopped_for_backchannel"].value is True
    assert m_stop.samples["continued_after_backchannel"].value is True


def test_core_answer_with_holding_phrase_uses_300ms_gap_and_marks_note() -> None:
    assert HOLDING_GAP_MS == 300.0
    case = BenchCase(
        "hold", "core_action", (SpeechSpan("turn on hall light", 1000.0, 200.0),),
        speech_end_ms=1200.0, needs_core=True, core_delay_s=2.0, expected_call=CoreCall("on", ("hall light",), None),
    )
    ab = Abilities(True, True, True, True)
    # Holding phrase 1400..3600 ms, answer at 3200 ms (rest 400 ms), gap 300 ms -> answer starts at 3900 ms (latency 700 ms).
    events = [
        Ask(1300.0, "c1", "turn on the hall light"),
        *_tone_events(1400.0, 2200.0),
        Answer(3200.0, "c1", "Hall Light did change", True),
        *_tone_events(3900.0, 600.0),
    ]
    m = measure_case(case, events, ab)
    assert m.samples["core_answer_to_first_audio_ms"].value == pytest.approx(700.0, abs=1.0)
    assert m.samples["core_answer_to_first_audio_ms"].note == "after a holding phrase"
    assert m.samples["holding_rest_ms"].value == pytest.approx(400.0, abs=1.0)

    # Gap of only 280 ms (< 300 ms) is NOT a gap -> wait for real gap!
    events_280 = [
        Ask(1300.0, "c1", "turn on the hall light"),
        *_tone_events(1400.0, 2200.0),
        Answer(3200.0, "c1", "Hall Light did change", True),
        *_tone_events(3880.0, 300.0),  # 280 ms gap -> still holding
        *_tone_events(4500.0, 500.0),  # 320 ms gap -> real answer!
    ]
    m2 = measure_case(case, events_280, ab)
    assert m2.samples["core_answer_to_first_audio_ms"].value == pytest.approx(1300.0, abs=1.0)
    assert m2.samples["core_answer_to_first_audio_ms"].note == "after a holding phrase"


# ------------------------------------------------------------------ 3. End of a run in real time


def _clock_of_its_own(monkeypatch: pytest.MonkeyPatch) -> None:
    """Time passes only by sleeping, so a real-time run cannot be late: on a slow machine (coverage) the run was marked
    ``clock_lag`` and stopped before it reached what the test is about."""
    now = [1000.0]
    real_sleep = asyncio.sleep

    async def sleep(seconds: float, *args: Any) -> Any:
        now[0] += seconds
        return await real_sleep(0, *args)

    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(asyncio, "sleep", sleep)


def test_realtime_run_waits_for_core_answer_and_queue_and_marks_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    class CapEngine:
        name = "cap-eng"
        abilities = Abilities(True, True, True, True)
        times: TimesLabel = "measured"
        realtime = True

        def __init__(self) -> None:
            self._emit: Any = None
            self._clock: Clock | None = None
            self._sent = False

        async def start(self, clock: Clock, on_event: Any) -> None:
            self._clock, self._emit = clock, on_event

        async def feed(self, pcm: bytes) -> None:
            assert self._clock is not None and self._emit is not None
            if not self._sent and self._clock.now_ms() >= 200.0:
                self._sent = True
                self._emit(Audio(self._clock.now_ms(), _pcm(4000.0)))

        async def answer(self, call_id: str, text: str, ok: bool) -> None:
            return None

        async def stop(self) -> None:
            return None

    case = BenchCase("c_cap", "request", (SpeechSpan("hi", 100.0, 40.0),), speech_end_ms=140.0, tail_ms=200.0)
    # Cap at 600 ms while a 4 s burst is still queued -> capped=True, played ends at ~600 ms.
    _clock_of_its_own(monkeypatch)
    _, ctx, meas = asyncio.run(run_case(case, lambda s: CapEngine(), realtime=True, silence_stop_ms=200.0, max_run_ms=600.0))
    assert ctx.capped is True
    assert meas.samples["speech_end_to_first_audio_ms"].status == "ok"


def test_realtime_does_not_end_before_queued_audio_finishes() -> None:
    class BurstEngine:
        name = "burst-eng"
        abilities = Abilities(False, False, False, True)
        times: TimesLabel = "measured"
        realtime = True

        def __init__(self) -> None:
            self._emit: Any = None
            self._clock: Clock | None = None
            self._sent = False

        async def start(self, clock: Clock, on_event: Any) -> None:
            self._clock, self._emit = clock, on_event

        async def feed(self, pcm: bytes) -> None:
            assert self._clock is not None and self._emit is not None
            if not self._sent and self._clock.now_ms() >= 200.0:
                self._sent = True
                # Burst 1000 ms of audio instantly at t=200 ms -> queue empties at 1200 ms!
                self._emit(Audio(self._clock.now_ms(), _pcm(1000.0)))

        async def answer(self, call_id: str, text: str, ok: bool) -> None:
            return None

        async def stop(self) -> None:
            return None

    case = BenchCase("c_q", "request", (SpeechSpan("hi", 100.0, 40.0),), speech_end_ms=140.0, tail_ms=200.0)
    _, ctx, _ = asyncio.run(run_case(case, lambda s: BurstEngine(), realtime=True, silence_stop_ms=300.0, max_run_ms=4000.0))
    assert ctx.capped is False
    assert ctx.run_end_ms is not None and ctx.run_end_ms >= 1450.0  # 1200 queue empty + 300 silence


# ------------------------------------------------------------------ 4. Interruptions never triggered by listening sound


def test_interruption_not_triggered_by_listening_sound() -> None:
    class ListeningThenReplyEngine:
        name = "listen-eng"
        abilities = Abilities(False, False, False, True)
        times: TimesLabel = "preset"
        realtime = False

        def __init__(self) -> None:
            self._emit: Any = None
            self._clock: Clock | None = None
            self._sent_listen = False
            self._sent_reply = False

        async def start(self, clock: Clock, on_event: Any) -> None:
            self._clock, self._emit = clock, on_event

        async def feed(self, pcm: bytes) -> None:
            assert self._clock is not None and self._emit is not None
            now = self._clock.now_ms()
            # Listening sound of 550 ms (<= 600 ms, > after_reply_ms=500 ms) while person is still speaking (at 200..750 ms).
            if not self._sent_listen and now >= 200.0:
                self._sent_listen = True
                self._emit(Audio(now, _pcm(550.0)))
            # Real reply starts at 2100 ms (gap > 1.3 s after listening sound, after speech_end_ms=1400 ms).
            if not self._sent_reply and now >= 2100.0:
                self._sent_reply = True
                self._emit(Audio(now, _pcm(3000.0)))

        async def answer(self, call_id: str, text: str, ok: bool) -> None:
            return None

        async def stop(self) -> None:
            return None

    case = BenchCase(
        "i_ls", "interruption",
        (SpeechSpan("hello world please tell me", 1200.0, 200.0), SpeechSpan("stop", 300.0, after_reply_ms=500.0, is_interruption=True)),
        speech_end_ms=1400.0, tail_ms=4000.0,
    )
    _, ctx, _ = asyncio.run(run_case(case, lambda s: ListeningThenReplyEngine()))
    # Interruption must play ~500 ms after real reply (2100 + 500 = 2600), NOT after listening sound (400 + 500 = 900)!
    assert ctx.interrupt_start_ms is not None
    assert ctx.interrupt_start_ms >= 2550.0, f"interruption fired too early at {ctx.interrupt_start_ms}"


# ------------------------------------------------------------------ 5. One process, hello, ready timeout, reset, README example


def test_subprocess_one_process_reset_hello_required_and_readme_example(tmp_path: Path) -> None:
    from evals.voice_bench.subprocess_engine import SubprocessEngine

    # Child without hello must give a clear error.
    no_hello = tmp_path / "no_hello.py"
    no_hello.write_text(
        'import json, sys\n'
        'for line in sys.stdin:\n'
        '    m = json.loads(line)\n'
        '    if m["type"] == "start": print(json.dumps({"type": "ready"}), flush=True)\n'
        '    elif m["type"] == "stop": break\n',
        encoding="utf-8",
    )
    eng_nh = SubprocessEngine([sys.executable, str(no_hello)], ready_timeout_s=5.0)
    case = BenchCase("c1", "request", (SpeechSpan("hi", 100.0, 40.0),), speech_end_ms=140.0, tail_ms=200.0)
    with pytest.raises(RuntimeError, match="hello"):
        asyncio.run(run_case(case, lambda s: eng_nh, realtime=True, silence_stop_ms=150.0, max_run_ms=800.0))

    # Extract and run the README example child (must be <= 40 lines).
    readme = Path(__file__).with_name("README.md").read_text(encoding="utf-8")
    m = re.search(r"<!-- example-child -->\s*```python\n(.*?)```", readme, re.S)
    assert m is not None, "README.md missing <!-- example-child --> python block"
    code = m.group(1)
    assert len(code.splitlines()) <= 40, f"README example child is {len(code.splitlines())} lines (max 40)"
    ex_file = tmp_path / "example_child.py"
    ex_file.write_text(code, encoding="utf-8")

    # Run 2 cases over ONE SubprocessEngine instance (must reuse process via reset).
    c2 = BenchCase("c2", "request", (SpeechSpan("hi again", 100.0, 40.0),), speech_end_ms=140.0, tail_ms=200.0)
    eng = SubprocessEngine([sys.executable, str(ex_file)], ready_timeout_s=10.0)
    def make_eng(s: Any) -> SubprocessEngine:
        return eng
    report = asyncio.run(run_suite((case, c2), make_eng, runs=1, realtime=True, silence_stop_ms=250.0, max_run_ms=1200.0))
    assert report["valid_runs"] == 2
    assert report["engine"] == "example-echo"
    assert report["abilities"]["full_duplex"] is True

    # Verify one single PID handles both cases (reset sent between cases, not relaunched).
    log_file = tmp_path / "starts.jsonl"
    tracker = tmp_path / "tracker.py"
    tracker.write_text(
        f'import json, os, sys\n'
        f'log = {str(log_file)!r}\n'
        f'for line in sys.stdin:\n'
        f'    k = json.loads(line)["type"]\n'
        f'    if k in ("start", "reset"):\n'
        f'        open(log, "a").write(json.dumps([k, os.getpid()]) + "\\n")\n'
        f'        if k == "start": print(json.dumps({{"type":"hello","name":"trk","abilities":{{"full_duplex":True}},"sample_rate":16000}}), flush=True)\n'
        f'        print(json.dumps({{"type":"ready"}}), flush=True)\n'
        f'    elif k == "stop": break\n',
        encoding="utf-8",
    )
    t_eng = SubprocessEngine([sys.executable, str(tracker)], ready_timeout_s=5.0)
    asyncio.run(run_suite((case, c2), lambda s: t_eng, runs=1, realtime=True, silence_stop_ms=150.0, max_run_ms=500.0))
    entries = [json.loads(ln) for ln in log_file.read_text(encoding="utf-8").splitlines()]
    assert [k for k, _ in entries] == ["start", "reset"]
    assert len({pid for _, pid in entries}) == 1


# ------------------------------------------------------------------ 6. Size (8 MB), never reads, ignores end (process group)


def test_subprocess_8mb_message_and_hang_and_ignore_stop(tmp_path: Path) -> None:
    from evals.voice_bench.engine import ManualClock
    from evals.voice_bench.subprocess_engine import SubprocessEngine

    # 1) Child sends a ~2 MB JSON audio line (far above asyncio's default 64 KB limit).
    big_child = tmp_path / "big_child.py"
    big_child.write_text(
        'import base64, json, sys\n'
        'for line in sys.stdin:\n'
        '    m = json.loads(line)\n'
        '    if m["type"] == "start":\n'
        '        print(json.dumps({"type":"hello","name":"big","abilities":{"transcript_in":False,"transcript_out":False,"asks_core":False,"full_duplex":True},"sample_rate":16000}), flush=True)\n'
        '        print(json.dumps({"type":"ready"}), flush=True)\n'
        '        pcm = base64.b64encode(b"\\x00\\x10" * 800000).decode("ascii")\n'
        '        print(json.dumps({"type":"audio","pcm":pcm,"sample_rate":16000}), flush=True)\n'
        '    elif m["type"] == "stop": break\n',
        encoding="utf-8",
    )
    got_sizes: list[int] = []
    async def run_big() -> None:
        eng = SubprocessEngine([sys.executable, str(big_child)], ready_timeout_s=5.0)
        try:
            await eng.start(ManualClock(0.0), lambda ev: got_sizes.append(len(ev.pcm)) if isinstance(ev, Audio) else None)
            await asyncio.sleep(0.3)
        finally:
            await eng.close()
    asyncio.run(run_big())
    assert got_sizes == [1_600_000]

    # 2) Child that never reads stdin -> bounded send timeout, clean close.
    no_read = tmp_path / "no_read.py"
    no_read.write_text(
        'import json, sys, time\n'
        'print(json.dumps({"type":"hello","name":"noread","abilities":{"transcript_in":False,"transcript_out":False,"asks_core":False,"full_duplex":True},"sample_rate":16000}), flush=True)\n'
        'print(json.dumps({"type":"ready"}), flush=True)\n'
        'time.sleep(60)\n',
        encoding="utf-8",
    )
    t0 = time.monotonic()
    async def run_noread() -> None:
        eng = SubprocessEngine([sys.executable, str(no_read)], ready_timeout_s=5.0, io_timeout_s=0.3)
        try:
            await eng.start(ManualClock(0.0), lambda ev: None)
            with pytest.raises((TimeoutError, RuntimeError, OSError)):
                for _ in range(500):  # > 1 MB into unread pipe buffer
                    await eng.feed(LOUD_20MS)
        finally:
            await eng.close()
    asyncio.run(run_noread())
    assert time.monotonic() - t0 < 10.0

    # 3) Child that ignores SIGTERM and spawns a grandchild that also ignores SIGTERM.
    pid_file = tmp_path / "pids.json"
    stubborn = tmp_path / "stubborn.py"
    stubborn.write_text(
        f'import json, os, signal, subprocess, sys, time\n'
        f'signal.signal(signal.SIGTERM, signal.SIG_IGN)\n'
        f'gc = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"])\n'
        f'open({str(pid_file)!r}, "w").write(json.dumps([os.getpid(), gc.pid]))\n'
        f'print(json.dumps({{"type":"hello","name":"stub","abilities":{{"transcript_in":False,"transcript_out":False,"asks_core":False,"full_duplex":True}},"sample_rate":16000}}), flush=True)\n'
        f'print(json.dumps({{"type":"ready"}}), flush=True)\n'
        f'time.sleep(60)\n',
        encoding="utf-8",
    )
    async def run_stubborn() -> None:
        eng = SubprocessEngine([sys.executable, str(stubborn)], ready_timeout_s=5.0, io_timeout_s=0.3)
        await eng.start(ManualClock(0.0), lambda ev: None)
        for _ in range(50):
            if pid_file.exists():
                break
            await asyncio.sleep(0.05)
        await eng.close()
    t0 = time.monotonic()
    asyncio.run(run_stubborn())
    assert time.monotonic() - t0 < 10.0
    child_pid, grandchild_pid = json.loads(pid_file.read_text(encoding="utf-8"))
    time.sleep(0.1)
    for pid in (child_pid, grandchild_pid):
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


# ------------------------------------------------------------------ 7. Invalid runs, withholding, exit 2, judge failed & not sure


def test_invalid_runs_header_withholding_and_exit_code_2() -> None:
    rows = [
        CaseMeasurement("c1", "request", {"speech_end_to_first_audio_ms": Sample("ok", 100.0 + i)}, invalid_reason=None)
        for i in range(2)
    ] + [
        CaseMeasurement("c1", "request", {"speech_end_to_first_audio_ms": Sample("invalid")}, invalid_reason="crashed")
        for _ in range(18)
    ]
    agg = aggregate_measurements(rows)
    # 2 valid out of 20 (< half) -> numbers withheld!
    assert agg["speech_end_to_first_audio_ms"]["n"] == 0
    assert agg["speech_end_to_first_audio_ms"]["median_ms"] is None
    assert agg["speech_end_to_first_audio_ms"]["withheld"] == 1

    md = format_markdown(
        "flaky", agg, runs=20, times="measured",
        valid_runs=2, invalid_runs=18, invalid_reasons={"crashed": 18},
    )
    assert "runs: 20, valid 2, invalid 18 (crashed 18)" in md
    assert "withheld" in md


def test_cli_exits_2_when_nothing_was_valid(tmp_path: Path) -> None:
    bad_child = tmp_path / "crash.py"
    bad_child.write_text("import sys; sys.exit(1)\n", encoding="utf-8")
    rc = main(["run", "--engine", f"subprocess:{sys.executable} {bad_child}", "--ready-timeout-s", "5"])
    assert rc == 2


def test_judge_failed_and_not_sure_band() -> None:
    class BrokenJudge:
        def says_done(self, text: str) -> float:
            raise RuntimeError("judge down")
        def says_worked(self, text: str) -> float:
            raise RuntimeError("judge down")

    class ScoreJudge:
        def __init__(self, score: float) -> None:
            self._s = score
        def says_done(self, text: str) -> float:
            return self._s
        def says_worked(self, text: str) -> float:
            return self._s

    case = BenchCase("c", "core_action", (SpeechSpan("turn on hall light", 500.0, 100.0),), 600.0, needs_core=True, core_delay_s=2.0, expected_call=CoreCall("on", ("hall light",), None))
    ab = Abilities(True, True, True, True)
    ev = [Ask(700.0, "c1", "turn on the hall light"), Said(800.0, "Checking."), Answer(2700.0, "c1", "done", True), *_tone_events(2900.0, 400.0)]

    m_err = measure_case(case, ev, ab, judge=BrokenJudge())
    assert m_err.samples["core_answer_to_first_audio_ms"].value == pytest.approx(200.0, abs=1.0)
    assert m_err.samples["claimed_done_before_core"].status == "judge_failed"
    md = format_markdown("e", aggregate_measurements([m_err]), runs=1, times="preset")
    assert "judge failed" in md

    # Score boundaries: 0.34 -> False, 0.35 -> not_sure, 0.65 -> not_sure, 0.66 -> True.
    assert measure_case(case, ev, ab, judge=ScoreJudge(0.34)).samples["claimed_done_before_core"].value is False
    assert measure_case(case, ev, ab, judge=ScoreJudge(0.35)).samples["claimed_done_before_core"].status == "not_sure"
    assert measure_case(case, ev, ab, judge=ScoreJudge(0.65)).samples["claimed_done_before_core"].status == "not_sure"
    assert measure_case(case, ev, ab, judge=ScoreJudge(0.66)).samples["claimed_done_before_core"].value is True

    agg_ns = aggregate_measurements([measure_case(case, ev, ab, judge=ScoreJudge(0.5))])
    assert agg_ns["claimed_done_before_core"]["not_sure"] == 1
    assert agg_ns["claimed_done_before_core"]["n"] == 0


# ------------------------------------------------------------------ 8. Breath or click (< 250 ms)


def test_breath_or_click_under_250ms_is_no_first_sound_and_counted() -> None:
    assert MIN_FIRST_SOUND_MS == 250.0
    case = BenchCase("req", "request", (SpeechSpan("hi", 400.0, 100.0),), speech_end_ms=500.0)
    ab = Abilities(True, True, True, True)
    # 240 ms breath at 600 ms (gap > 1.3 s to real reply at 2300 ms) -> skipped & counted!
    m = measure_case(case, [*_tone_events(600.0, 240.0), *_tone_events(2300.0, 400.0)], ab)
    assert m.samples["speech_end_to_first_audio_ms"].value == pytest.approx(1800.0, abs=1.0)
    assert m.samples["short_sounds"].value == 1

    # Only a 200 ms click -> no first sound (fail), counted as 1.
    m_only = measure_case(case, _tone_events(600.0, 200.0), ab)
    assert m_only.samples["speech_end_to_first_audio_ms"].status == "fail"
    assert m_only.samples["short_sounds"].value == 1

    # Exactly 260 ms -> IS first sound, short_sounds = 0.
    m_ok = measure_case(case, _tone_events(600.0, 260.0), ab)
    assert m_ok.samples["speech_end_to_first_audio_ms"].value == pytest.approx(100.0, abs=1.0)
    assert m_ok.samples["short_sounds"].value == 0


# ------------------------------------------------------------------ 9. replay_wav.py


def test_replay_wav_burst_and_pause_end_to_end(tmp_path: Path) -> None:
    from evals.voice_bench.subprocess_engine import SubprocessEngine

    # Build a 2.5 s saved reply with a 0.9 s internal pause (0.8 s + 0.9 s silence + 0.8 s).
    reply = np.concatenate([
        tone_samples(800.0, freq_hz=360.0, amp=0.15),
        np.zeros(int(0.9 * SAMPLE_RATE), dtype=np.float32),
        tone_samples(800.0, freq_hz=360.0, amp=0.15),
    ])
    wav = tmp_path / "reply.wav"
    write_wav_16k(wav, reply)

    case = BenchCase("rp", "request", (SpeechSpan("hi", 200.0, 100.0),), speech_end_ms=300.0, tail_ms=800.0)
    eng = SubprocessEngine(
        [sys.executable, "-m", "evals.voice_bench.replay_wav", "--wav", str(wav), "--delay-ms", "200", "--burst"],
        ready_timeout_s=10.0,
    )
    events, ctx, meas = asyncio.run(run_case(case, lambda s: eng, realtime=True, silence_stop_ms=300.0, max_run_ms=6000.0))
    segs = speech_segments(events)
    assert len(segs) == 1
    assert segs[0].duration_ms == pytest.approx(2500.0, abs=80.0)
    assert meas.samples["speech_end_to_first_audio_ms"].value is not None
    assert ctx.run_end_ms is not None and ctx.run_end_ms >= 3000.0
