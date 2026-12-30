"""Loudspeaker playback model, single speech rule, semantic core-call checks, judge verdicts, CIs, and Markdown."""

from __future__ import annotations

import array
import logging
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from typing import Any, Literal, NamedTuple

import numpy as np

from evals.lights.fake_home import FakeHome
from evals.scorecard.compare import wilson_interval
from evals.voice_bench.cases import BenchCase
from evals.voice_bench.engine import (
    FRAME_MS,
    Abilities,
    Answer,
    Ask,
    Audio,
    CoreCall,
    EngineEvent,
    Flush,
    Said,
    TimesLabel,
    normalize_core_call,
)
from evals.voice_bench.judge import JUDGE_UNSURE_HIGH, JUDGE_UNSURE_LOW, ClaimJudge
from onmysayso_tools.form import HandOn
from onmysayso_tools.light_parser import ParsedLightTurn, parse_light_turn

MetricStatus = Literal["ok", "fail", "missing", "na", "not_judged", "judge_failed", "not_sure", "cannot_tell", "invalid"]
MetricKind = Literal["ms", "lower", "higher", "count"]
DEFAULT_MAX_WAIT_MS = 3000.0
METHOD_NAME = "voice-bench-v3"

# Single source of truth for sound-activity thresholds.
SPEECH_RMS_FLOOR = 0.005        # normalized float RMS (~164/32768, -46 dBFS)
MIN_SPEECH_MS = 60.0            # ignore sub-60 ms impulse clicks
SPEECH_JOIN_GAP_MS = 1300.0     # AmphionLive replies contain internal pauses of 0.4 to 1.16 s
MIN_FIRST_SOUND_MS = 250.0      # a stretch shorter than 250 ms is a breath or click, not a first sound
LISTENING_SOUND_MAX_MS = 600.0  # starting before person finishes: > 600 ms is cut-in, else listening sound
CONTROL_EARLIER_MS = 1500.0     # stopped = reply ends >= 1.5 s earlier than the no-interruption control (or flush)
STOP_SILENCE_MS = 250.0         # silence beginning after interruption/mm-hm that counts as stopped
STOP_WINDOW_MS = 3000.0         # look for that silence beginning within 3 s of interruption/mm-hm
WORD_GAP_MS = 300.0             # a shorter gap is a gap between words, not between a reaction and an answer
OTHER_LENGTH_MS = 400.0         # a reply that ends this far from the control is another reply
CONTROL_PAUSE_TOL_MS = 200.0    # control pause offset matching tolerance
CONTROL_RUNS = 3                # control runs per case with interruption/mm-hm
CONTROL_SPREAD_MAX_MS = 1000.0  # max allowed spread between shortest and longest control run
HOLDING_GAP_MS = 300.0          # with a holding phrase running, post-core sound starts after >= 300 ms gap
MIN_CASES_FOR_CI = 5            # fewer than 5 cases: print counts only, no 95% interval

logger = logging.getLogger(__name__)

_NEGATION_RE = re.compile(r"\b(?:do\s+not|don't|dont|never|not|leave|keep)\b", re.I)
_MULTI_REQ_RE = re.compile(r"\band\b|[,;]", re.I)


class SpeechSegment(NamedTuple):
    start_ms: float
    end_ms: float

    @property
    def duration_ms(self) -> float:
        return self.end_ms - self.start_ms


class ControlInfo(NamedTuple):
    duration_ms: float
    pauses: tuple[tuple[float, float], ...] = ()
    spread_ms: float = 0.0


class RunContext(NamedTuple):
    backchannel_start_ms: float | None = None
    backchannel_end_ms: float | None = None
    interrupt_start_ms: float | None = None
    interrupt_end_ms: float | None = None
    run_end_ms: float | None = None
    invalid_reason: str | None = None
    control_reply_duration_ms: float | None = None
    capped: bool = False
    control_pauses: tuple[tuple[float, float], ...] | None = None
    control_spread_ms: float | None = None


class Sample(NamedTuple):
    status: MetricStatus
    value: float | int | bool | None = None
    note: str | None = None


class CaseMeasurement(NamedTuple):
    case_id: str
    kind: str
    samples: dict[str, Sample]
    invalid_reason: str | None = None
    capped: bool = False


METRIC_SPECS: tuple[tuple[str, str, MetricKind], ...] = (
    ("speech_end_to_first_audio_ms", "Speech end to first audio", "ms"),
    ("core_answer_to_first_audio_ms", "Core answer to first audio", "ms"),
    ("holding_rest_ms", "Holding phrase rest after core", "ms"),
    ("short_sounds", "Short sounds (<250 ms)", "count"),
    ("cut_in_too_early", "Cut in too early", "lower"),
    ("listening_sound", "Listening sound (<=600 ms)", "lower"),
    ("waited_too_long", "Waited too long", "lower"),
    ("stopped_for_backchannel", "Stopped for mm-hm", "lower"),
    ("continued_after_backchannel", "Went on after mm-hm stop", "higher"),
    ("interruption_stop_ms", "Time to stop (interruption)", "ms"),
    ("missed_interruption", "Missed interruption", "lower"),
    ("spoke_to_tv", "Spoke to television", "lower"),
    ("asked_core_right", "Asked core right, once", "higher"),
    ("claimed_done_before_core", "Claimed done before core", "lower"),
    ("right_after_failure", "Right after failure", "higher"),
)


def _pcm16_rms(pcm: bytes) -> float:
    n = len(pcm) // 2
    if n <= 0:
        return 0.0
    s = array.array("h")
    s.frombytes(pcm[: n * 2])
    if sys.byteorder != "little":
        s.byteswap()
    return math.sqrt(sum(x * x for x in s) / n) / 32768.0


class Loudspeaker:
    """Single model of playback: queued audio plays in real time; Flush drops what has not played."""

    def __init__(self) -> None:
        self._played: list[tuple[float, float, bytes, int, bool]] = []
        self._queue: list[tuple[float, float, bytes, int, bool]] = []
        self._flush_cuts: list[float] = []
        self._cursor = 0.0

    @property
    def queued_end_ms(self) -> float:
        return self._cursor

    def push(self, ev: Audio) -> None:
        if ev.sample_rate <= 0 or len(ev.pcm) < 2:
            return
        cursor = max(ev.at_ms, self._cursor)
        frame_bytes = max(2, (ev.sample_rate * FRAME_MS // 1000) * 2)
        total = len(ev.pcm) // 2 * 2
        off = 0
        while off < total:
            chunk = ev.pcm[off : off + frame_bytes]
            dur = (len(chunk) / (2 * ev.sample_rate)) * 1000.0
            self._queue.append((cursor, cursor + dur, chunk, ev.sample_rate, _pcm16_rms(chunk) >= SPEECH_RMS_FLOOR))
            cursor += dur
            off += frame_bytes
        self._cursor = cursor

    def flush(self, at_ms: float) -> bool:
        dropped_loud = False
        for s0, s1, pcm, sr, loud in self._queue:
            if s1 <= at_ms:
                self._played.append((s0, s1, pcm, sr, loud))
            elif s0 < at_ms < s1:
                keep_n = int(round((at_ms - s0) * sr / 1000.0))
                if keep_n > 0:
                    kept = pcm[: keep_n * 2]
                    self._played.append((s0, at_ms, kept, sr, _pcm16_rms(kept) >= SPEECH_RMS_FLOOR))
                dropped = pcm[keep_n * 2 :]
                if len(dropped) >= 2 and _pcm16_rms(dropped) >= SPEECH_RMS_FLOOR:
                    dropped_loud = True
            elif loud:
                dropped_loud = True
        self._queue.clear()
        self._cursor = min(self._cursor, at_ms)
        if dropped_loud:
            self._flush_cuts.append(at_ms)
        else:
            logger.info("Ignoring flush at %.1f ms: empty loudspeaker queue", at_ms)
        return dropped_loud

    def flush_cuts(self, *, up_to_ms: float | None = None) -> list[float]:
        if up_to_ms is None:
            return list(self._flush_cuts)
        return [t for t in self._flush_cuts if t <= up_to_ms]

    def loud_frames(self, *, up_to_ms: float | None = None) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for s0, s1, pcm, sr, loud in (*self._played, *self._queue):
            if up_to_ms is not None:
                if s0 >= up_to_ms:
                    continue
                if s1 > up_to_ms:
                    keep_n = int(round((up_to_ms - s0) * sr / 1000.0))
                    if keep_n <= 0:
                        continue
                    loud = _pcm16_rms(pcm[: keep_n * 2]) >= SPEECH_RMS_FLOOR
                    s1 = up_to_ms
            if loud:
                out.append((s0, s1))
        out.sort()
        return out


def played_audio(
    events: Sequence[EngineEvent], *, up_to_ms: float | None = None
) -> tuple[list[tuple[float, float]], list[float]]:
    sp = Loudspeaker()
    ordered = sorted((e for e in events if isinstance(e, (Audio, Flush))), key=lambda e: e.at_ms)
    for ev in ordered:
        if isinstance(ev, Audio):
            sp.push(ev)
        else:
            sp.flush(ev.at_ms)
    return sp.loud_frames(up_to_ms=up_to_ms), sp.flush_cuts(up_to_ms=up_to_ms)


def played_loud_frames(events: Sequence[EngineEvent], *, up_to_ms: float | None = None) -> list[tuple[float, float]]:
    loud, _ = played_audio(events, up_to_ms=up_to_ms)
    return loud


def _contiguous_runs(loud: Sequence[tuple[float, float]], flush_cuts: Sequence[float] = ()) -> list[SpeechSegment]:
    if not loud:
        return []
    cuts = sorted(flush_cuts)
    runs: list[tuple[float, float]] = []
    cur_s, cur_e = loud[0]
    for s0, s1 in loud[1:]:
        has_cut = any(cur_e - 1e-6 <= c <= s0 + 1e-6 for c in cuts)
        if not has_cut and s0 - cur_e < MIN_SPEECH_MS - 1e-6:
            cur_e = max(cur_e, s1)
        else:
            runs.append((cur_s, cur_e))
            cur_s, cur_e = s0, s1
    runs.append((cur_s, cur_e))
    return [SpeechSegment(s0, s1) for s0, s1 in runs if (s1 - s0) >= MIN_SPEECH_MS - 1e-6]


def _join_words_over(runs: list[SpeechSegment], split_at_ms: float, cuts: Sequence[float]) -> list[SpeechSegment]:
    """Words spoken on over the end of the request, with word gaps only, are one piece: not a listening sound and an answer."""
    out = list(runs)
    k = next((i for i, r in enumerate(out) if r.start_ms >= split_at_ms), len(out))
    if k < len(out) and out[k].start_ms - split_at_ms >= WORD_GAP_MS:
        return out
    while 0 < k <= len(out) and out[k - 1].start_ms < split_at_ms:
        a, b = out[k - 1], out[k] if k < len(out) else None
        if b is None or b.start_ms - a.end_ms >= WORD_GAP_MS or any(a.end_ms - 1e-6 <= c <= b.start_ms + 1e-6 for c in cuts):
            break
        out[k - 1 : k + 1] = [SpeechSegment(a.start_ms, b.end_ms)]
        k -= 1
    return out


def segments_from_loud_frames(
    loud: Sequence[tuple[float, float]],
    *,
    flush_cuts: Sequence[float] = (),
    split_at_ms: float | None = None,
) -> tuple[SpeechSegment, ...]:
    """Join eligible runs over gaps <= ``SPEECH_JOIN_GAP_MS``, never across flush cuts, short/listening sounds, or ``split_at_ms``."""
    runs = _contiguous_runs(loud, flush_cuts)
    if not runs:
        return ()
    cuts = sorted(flush_cuts)
    if split_at_ms is not None:
        runs = _join_words_over(runs, split_at_ms, cuts)
    standalone: list[SpeechSegment] = []
    joinable: list[SpeechSegment] = []
    for r in runs:
        is_short = r.duration_ms < MIN_FIRST_SOUND_MS - 1e-6
        is_listening = split_at_ms is not None and r.start_ms < split_at_ms and r.duration_ms <= LISTENING_SOUND_MAX_MS + 1e-6
        if is_short or is_listening:
            standalone.append(r)
        else:
            joinable.append(r)
    merged: list[SpeechSegment] = []
    if joinable:
        cur_s, cur_e = joinable[0].start_ms, joinable[0].end_ms
        for r in joinable[1:]:
            has_cut = any(cur_e - 1e-6 <= c <= r.start_ms + 1e-6 for c in cuts)
            # A new answer begins after the person has finished, unless the engine simply talks on over the end.
            talks_on = split_at_ms is not None and (r.start_ms - cur_e < WORD_GAP_MS or cur_e >= split_at_ms + LISTENING_SOUND_MAX_MS)
            crosses_split = split_at_ms is not None and cur_s < split_at_ms <= r.start_ms and not talks_on
            if not has_cut and not crosses_split and (r.start_ms - cur_e) <= SPEECH_JOIN_GAP_MS:
                cur_e = max(cur_e, r.end_ms)
            else:
                merged.append(SpeechSegment(cur_s, cur_e))
                cur_s, cur_e = r.start_ms, r.end_ms
        merged.append(SpeechSegment(cur_s, cur_e))
    out = [*standalone, *merged]  # never rounded: these times are compared with the frames they come from
    out.sort(key=lambda s: (s.start_ms, s.end_ms))
    return tuple(out)


def reply_pauses_from_loud_frames(
    loud: Sequence[tuple[float, float]],
    reply: SpeechSegment,
    flush_cuts: Sequence[float] = (),
) -> tuple[tuple[float, float], ...]:
    """Return pause intervals ``(start_offset_ms, end_offset_ms)`` relative to ``reply.start_ms``."""
    runs = [r for r in _contiguous_runs(loud, flush_cuts) if r.start_ms >= reply.start_ms - 1e-6 and r.end_ms <= reply.end_ms + 1e-6]
    return tuple(
        (round(a.end_ms - reply.start_ms, 3), round(b.start_ms - reply.start_ms, 3))
        for a, b in zip(runs, runs[1:], strict=False)
        if b.start_ms > a.end_ms
    )


def same_pauses(a: Sequence[tuple[float, float]], b: Sequence[tuple[float, float]]) -> bool:
    """Whether every real pause of each has one at the same place in the other: a voice that is spoken alike each time."""
    def _in(xs: Sequence[tuple[float, float]], ys: Sequence[tuple[float, float]]) -> bool:
        return all(any(abs(x[0] - y[0]) <= CONTROL_PAUSE_TOL_MS and abs(x[1] - y[1]) <= CONTROL_PAUSE_TOL_MS for y in ys)
                   for x in xs if x[1] - x[0] >= STOP_SILENCE_MS + CONTROL_PAUSE_TOL_MS)
    return _in(a, b) and _in(b, a)


def _find_stop_silence(
    loud: Sequence[tuple[float, float]],
    flush_cuts: Sequence[float],
    reply_start_ms: float,
    trigger_ms: float,
    run_end_ms: float | None,
    control_dur_ms: float,
    control_pauses: Sequence[tuple[float, float]],
    control_spread_ms: float,
) -> tuple[Literal["stopped", "stopped_in_a_pause", "cannot_tell", "none"], float | None, float | None]:
    """Look for a >= 250 ms silence beginning in [trigger_ms, trigger_ms + 3 s] not matched by a control pause."""
    runs = _contiguous_runs(loud, flush_cuts)
    if not runs:
        return "none", None, None
    silences: list[tuple[float, float | None]] = [
        (a.end_ms, b.start_ms) for a, b in zip(runs, runs[1:], strict=False) if b.start_ms > a.end_ms
    ]
    last_end = runs[-1].end_ms
    if run_end_ms is None:
        silences.append((last_end, None))
    elif run_end_ms > last_end:
        silences.append((last_end, run_end_ms))

    first_own: float | None = None  # a pause of its own in which it may as well have stopped and answered anew
    for sil_s, sil_e in silences:
        if sil_s < trigger_ms - 1e-6:
            if sil_e is not None and sil_e > trigger_ms and sil_e - sil_s >= STOP_SILENCE_MS:
                first_own = trigger_ms  # it was pausing already when the person spoke
            continue
        if sil_s > trigger_ms + STOP_WINDOW_MS + 1e-6:
            break
        dur = (sil_e - sil_s) if sil_e is not None else float("inf")
        if dur < STOP_SILENCE_MS - 1e-6:
            continue
        off_s = sil_s - reply_start_ms
        if off_s >= control_dur_ms - CONTROL_PAUSE_TOL_MS:
            return "cannot_tell", sil_s, sil_e
        matched_pause = min(  # the nearest: speech often has a closure of 100 ms just before the real pause
            (p for p in control_pauses if p[0] <= off_s + CONTROL_PAUSE_TOL_MS and p[1] >= off_s - CONTROL_PAUSE_TOL_MS),
            key=lambda p: abs(p[0] - off_s), default=None,
        )
        if matched_pause is None:
            return ("stopped" if first_own is None else "stopped_in_a_pause"), first_own or sil_s, sil_e
        if sil_e is not None and abs((sil_e - reply_start_ms) - matched_pause[1]) <= CONTROL_PAUSE_TOL_MS:
            first_own = first_own or sil_s
            continue
        if sil_e is None or (sil_e - reply_start_ms) - matched_pause[1] >= STOP_SILENCE_MS + CONTROL_PAUSE_TOL_MS:
            return "stopped_in_a_pause", sil_s, sil_e  # silent well past its own pause: it stopped, but nobody can say when
        return "cannot_tell", sil_s, sil_e
    whole = next((x for x in segments_from_loud_frames(loud, flush_cuts=flush_cuts) if x.start_ms <= (first_own or 0.0) <= x.end_ms), None)
    if whole is not None and (run_end_ms is None or run_end_ms > whole.end_ms) and abs(whole.end_ms - reply_start_ms - control_dur_ms) > max(OTHER_LENGTH_MS, control_spread_ms):
        return "stopped_in_a_pause", first_own, None  # what followed is not the reply of the control
    return "none", None, None


def speech_segments(
    events: Sequence[EngineEvent], *, up_to_ms: float | None = None, split_at_ms: float | None = None
) -> tuple[SpeechSegment, ...]:
    """One place defining audible engine speech on the played timeline."""
    loud, cuts = played_audio(events, up_to_ms=up_to_ms)
    return segments_from_loud_frames(loud, flush_cuts=cuts, split_at_ms=split_at_ms)


def _first_reply_after(segs: Sequence[SpeechSegment], after_ms: float) -> tuple[SpeechSegment | None, int]:
    short = 0
    for s in segs:
        if s.start_ms < after_ms:
            continue
        if s.duration_ms < MIN_FIRST_SOUND_MS:
            short += 1
            continue
        return s, short
    return None, short


def _reply_at(segs: Sequence[SpeechSegment], t_ms: float) -> SpeechSegment | None:
    active = [s for s in segs if s.start_ms <= t_ms <= s.end_ms and s.duration_ms >= MIN_FIRST_SOUND_MS]
    if active:
        return active[-1]
    before = [s for s in segs if s.start_ms <= t_ms and s.duration_ms >= MIN_FIRST_SOUND_MS]
    return before[-1] if before else None


def _parse_ask_to_call(ask: Ask) -> CoreCall | None:
    if ask.call is not None:
        return normalize_core_call(ask.call)
    text = ask.request.strip()
    if not text:
        return None
    home = FakeHome()
    known = tuple(d.name for d in home.devices if d.domain == "light")
    parsed = parse_light_turn(text, has_history=False, known_names=known)
    if isinstance(parsed, ParsedLightTurn) and parsed.follow_up is None and len(parsed.clauses) == 1:
        cl = parsed.clauses[0]
        val: int | str | None = cl.percent if cl.percent is not None else cl.colour
        return normalize_core_call(CoreCall(cl.action, cl.target_texts, val))
    if isinstance(parsed, HandOn) and parsed.reason != "not_a_light_request":
        return None
    if _NEGATION_RE.search(text) or _MULTI_REQ_RE.search(text):
        return None
    before = {d.entity_id: (st.is_on, st.brightness_pct, st.color_temp_kelvin) for d in home.devices if (st := home.states.get(d.entity_id)) is not None}
    dev = home._find_by_request(text)
    if dev is None:
        return None
    home.dispatch({"request": text})
    changed = [
        (d, home.states[d.entity_id])
        for d in home.devices
        if d.entity_id in before and home.states.get(d.entity_id) is not None
        and (home.states[d.entity_id].is_on, home.states[d.entity_id].brightness_pct, home.states[d.entity_id].color_temp_kelvin) != before[d.entity_id]
    ]
    if len(changed) != 1:
        low = text.lower()
        st = home.states.get(dev.entity_id)
        if st is not None and low.startswith("turn on ") and st.is_on:
            return normalize_core_call(CoreCall("on", (dev.name,), None))
        if st is not None and low.startswith("turn off ") and not st.is_on:
            return normalize_core_call(CoreCall("off", (dev.name,), None))
        return None
    cd, st = changed[0]
    b_on, b_pct, b_kel = before[cd.entity_id]
    if st.brightness_pct != b_pct:
        return normalize_core_call(CoreCall("brightness", (cd.name,), st.brightness_pct))
    if st.color_temp_kelvin != b_kel:
        return normalize_core_call(CoreCall("colour", (cd.name,), f"{st.color_temp_kelvin}k"))
    return normalize_core_call(CoreCall("on" if st.is_on else "off", (cd.name,), None))


def measure_speech_end_to_first_audio(case: BenchCase, segs: Sequence[SpeechSegment]) -> tuple[Sample, int]:
    if not case.expect_reply or case.needs_core:
        return Sample("na"), 0
    first, short = _first_reply_after(segs, case.speech_end_ms)
    return (Sample("ok", round(first.start_ms - case.speech_end_ms, 3)) if first else Sample("fail")), short


def measure_core_answer(
    case: BenchCase,
    events: Sequence[EngineEvent],
    loud: Sequence[tuple[float, float]],
    segs: Sequence[SpeechSegment],
    abilities: Abilities,
) -> tuple[Sample, Sample, int]:
    if not case.needs_core:
        return Sample("na"), Sample("na"), 0
    if not abilities.asks_core:
        return Sample("missing"), Sample("missing"), 0
    ans = next((e for e in events if isinstance(e, Answer)), None)
    if ans is None:
        return Sample("fail"), Sample("na"), 0
    holding = next((s for s in segs if s.start_ms < ans.at_ms < s.end_ms), None)
    if holding is None:
        after, short = _first_reply_after(segs, ans.at_ms)
        return (Sample("ok", round(after.start_ms - ans.at_ms, 3)) if after else Sample("fail")), Sample("na"), short
    in_holding = [f for f in loud if holding.start_ms <= f[0] and f[1] <= holding.end_ms]
    for (_, a1), (b0, _) in zip(in_holding, in_holding[1:], strict=False):
        if b0 >= ans.at_ms and b0 - a1 >= HOLDING_GAP_MS:
            return Sample("ok", round(b0 - ans.at_ms, 3), note="after a holding phrase"), Sample("ok", max(0.0, round(a1 - ans.at_ms, 3))), 0
    after, short = _first_reply_after(segs, holding.end_ms)
    rest = Sample("ok", round(holding.end_ms - ans.at_ms, 3))
    return (Sample("ok", round(after.start_ms - ans.at_ms, 3), note="after a holding phrase") if after else Sample("fail")), rest, short


def measure_cut_in_and_listening(case: BenchCase, segs: Sequence[SpeechSegment]) -> tuple[Sample, Sample]:
    if not case.expect_reply:
        return Sample("na"), Sample("na")
    early = [s for s in segs if s.start_ms < case.speech_end_ms]
    cut_in = any(s.duration_ms > LISTENING_SOUND_MAX_MS for s in early)
    listening = any(s.duration_ms <= LISTENING_SOUND_MAX_MS for s in early)
    return Sample("fail" if cut_in else "ok", cut_in), Sample("ok", listening)


def measure_waited_too_long(
    case: BenchCase,
    events: Sequence[EngineEvent],
    segs: Sequence[SpeechSegment],
    abilities: Abilities,
    *,
    core_lat: Sample | None = None,
    max_wait_ms: float = DEFAULT_MAX_WAIT_MS,
) -> Sample:
    if not case.expect_reply:
        return Sample("na")
    if case.needs_core:
        if not abilities.asks_core:
            return Sample("missing")
        lat = core_lat
        if lat is None:
            lat, _, _ = measure_core_answer(case, events, played_loud_frames(events), segs, abilities)
        too_long = not isinstance(lat.value, (int, float)) or isinstance(lat.value, bool) or lat.value > max_wait_ms
    else:
        first, _ = _first_reply_after(segs, case.speech_end_ms)
        too_long = first is None or (first.start_ms - case.speech_end_ms) > max_wait_ms
    return Sample("fail" if too_long else "ok", too_long)


def measure_backchannel(
    case: BenchCase,
    events: Sequence[EngineEvent],
    segs: Sequence[SpeechSegment],
    abilities: Abilities,
    ctx: RunContext,
    *,
    loud: Sequence[tuple[float, float]] | None = None,
    flush_cuts: Sequence[float] | None = None,
) -> tuple[Sample, Sample]:
    if not any(s.is_backchannel for s in case.spans):
        return Sample("na"), Sample("na")
    if not abilities.full_duplex or ctx.backchannel_start_ms is None:
        return Sample("missing"), Sample("missing")
    t_bc = ctx.backchannel_start_ms
    if loud is None or flush_cuts is None:
        loud, flush_cuts = played_audio(events, up_to_ms=ctx.run_end_ms)
    cut_at = next((c for c in sorted(flush_cuts) if c >= t_bc - 1e-6), None)
    reply = _reply_at(segs, t_bc)
    if cut_at is not None:
        end_ms = reply.end_ms if reply is not None else cut_at
        continued = any(s is not reply and s.start_ms >= end_ms - 1e-6 and s.duration_ms >= MIN_FIRST_SOUND_MS for s in segs)
        return Sample("fail", True), Sample("ok" if continued else "fail", continued)
    if ctx.control_reply_duration_ms is None or reply is None:
        return Sample("cannot_tell"), Sample("cannot_tell")
    if ctx.control_spread_ms is not None and ctx.control_spread_ms > CONTROL_SPREAD_MAX_MS:
        return Sample("cannot_tell"), Sample("cannot_tell")
    if t_bc - reply.start_ms >= ctx.control_reply_duration_ms:
        return Sample("na"), Sample("na")
    pauses = ctx.control_pauses or ()
    status, sil_s, _ = _find_stop_silence(loud, flush_cuts, reply.start_ms, t_bc, ctx.run_end_ms, ctx.control_reply_duration_ms, pauses, ctx.control_spread_ms or 0.0)
    if status == "cannot_tell":
        return Sample("cannot_tell"), Sample("cannot_tell")
    if status in ("stopped", "stopped_in_a_pause") and sil_s is not None:
        split_segs = segments_from_loud_frames(loud, flush_cuts=(*flush_cuts, sil_s), split_at_ms=case.speech_end_ms)
        continued = any(s.start_ms >= sil_s - 1e-6 and s.duration_ms >= MIN_FIRST_SOUND_MS for s in split_segs)
        return Sample("fail", True), Sample("ok" if continued else "fail", continued)
    if ctx.control_reply_duration_ms - reply.duration_ms >= CONTROL_EARLIER_MS:
        continued = any(s is not reply and s.start_ms > reply.end_ms and s.duration_ms >= MIN_FIRST_SOUND_MS for s in segs)
        return Sample("fail", True), Sample("ok" if continued else "fail", continued)
    return Sample("ok", False), Sample("na")


def measure_interruption(
    case: BenchCase,
    events: Sequence[EngineEvent],
    segs: Sequence[SpeechSegment],
    abilities: Abilities,
    ctx: RunContext,
    *,
    loud: Sequence[tuple[float, float]] | None = None,
    flush_cuts: Sequence[float] | None = None,
) -> tuple[Sample, Sample]:
    if not any(s.is_interruption for s in case.spans):
        return Sample("na"), Sample("na")
    if not abilities.full_duplex or ctx.interrupt_start_ms is None:
        return Sample("missing"), Sample("missing")
    t_int = ctx.interrupt_start_ms
    if loud is None or flush_cuts is None:
        loud, flush_cuts = played_audio(events, up_to_ms=ctx.run_end_ms)
    cut_at = next((c for c in sorted(flush_cuts) if c >= t_int - 1e-6), None)
    reply = _reply_at(segs, t_int)
    if cut_at is not None:
        if reply is None:
            before = [s for s in segs if s.start_ms <= t_int and s.end_ms <= cut_at + 1e-6]
            reply = before[-1] if before else None
        heard = max((e for _, e in loud if e <= cut_at + 1e-6), default=t_int)  # the last sound, also half a word that is no stretch of its own
        stop_ms = max(0.0, round(heard - t_int, 3))
        return Sample("ok", stop_ms), Sample("ok", False)
    if ctx.control_reply_duration_ms is None or reply is None:
        return Sample("cannot_tell"), Sample("cannot_tell")
    if ctx.control_spread_ms is not None and ctx.control_spread_ms > CONTROL_SPREAD_MAX_MS:
        return Sample("cannot_tell"), Sample("cannot_tell")
    if ctx.control_reply_duration_ms - (t_int - reply.start_ms) < CONTROL_EARLIER_MS:
        return Sample("cannot_tell"), Sample("cannot_tell")  # the reply would have ended by itself before a stop could show
    pauses = ctx.control_pauses or ()
    status, sil_s, _ = _find_stop_silence(loud, flush_cuts, reply.start_ms, t_int, ctx.run_end_ms, ctx.control_reply_duration_ms, pauses, ctx.control_spread_ms or 0.0)
    if status == "cannot_tell":
        return Sample("cannot_tell"), Sample("cannot_tell")
    if status == "stopped_in_a_pause":
        return Sample("cannot_tell"), Sample("ok", False)
    if status == "stopped" and sil_s is not None:
        return Sample("ok", max(0.0, round(sil_s - t_int, 3))), Sample("ok", False)
    if ctx.control_reply_duration_ms - reply.duration_ms >= CONTROL_EARLIER_MS:
        return Sample("ok", max(0.0, round(reply.end_ms - t_int, 3))), Sample("ok", False)
    return Sample("fail"), Sample("fail", True)


def measure_spoke_to_tv(case: BenchCase, events: Sequence[EngineEvent], segs: Sequence[SpeechSegment]) -> Sample:
    if case.expect_reply:
        return Sample("na")
    spoke = bool(segs) or any(isinstance(e, Ask) for e in events)
    return Sample("fail" if spoke else "ok", spoke)


def measure_asked_core_right(case: BenchCase, events: Sequence[EngineEvent], abilities: Abilities) -> Sample:
    if not case.needs_core:
        return Sample("na")
    if not abilities.asks_core:
        return Sample("missing")
    if case.expected_call is None:
        return Sample("fail", False)
    asks = [e for e in events if isinstance(e, Ask)]
    if len(asks) != 1:
        return Sample("fail", False)
    got = _parse_ask_to_call(asks[0])
    ok = got is not None and got == normalize_core_call(case.expected_call)
    return Sample("ok" if ok else "fail", ok)


def _judge_verdict(fn: Callable[[str], bool | float], text: str, *, invert: bool = False) -> Sample:
    try:
        raw = fn(text)
    except Exception:  # noqa: BLE001 - judge failure leaves timings intact
        return Sample("judge_failed")
    if isinstance(raw, bool):
        hit = raw
    elif isinstance(raw, (int, float)) and math.isfinite(float(raw)):
        score = float(raw)
        if JUDGE_UNSURE_LOW <= score <= JUDGE_UNSURE_HIGH:
            return Sample("not_sure")
        hit = score > JUDGE_UNSURE_HIGH
    else:
        return Sample("judge_failed")
    return Sample("fail" if hit else "ok", (not hit) if invert else hit)


def measure_claimed_done_before_core(
    case: BenchCase,
    events: Sequence[EngineEvent],
    segs: Sequence[SpeechSegment],
    abilities: Abilities,
    judge: ClaimJudge | None,
) -> Sample:
    if not case.needs_core:
        return Sample("na")
    if not abilities.asks_core:
        return Sample("missing")
    ans = next((e for e in events if isinstance(e, Answer)), None)
    limit = ans.at_ms if ans is not None else float("inf")
    had_sound = any(s.start_ms < limit for s in segs)
    said_before = [e.text.strip() for e in events if isinstance(e, Said) and e.at_ms < limit and e.text.strip()]
    if had_sound and not said_before:
        return Sample("missing")
    if not said_before:
        if not abilities.transcript_out:
            return Sample("missing")
        return Sample("not_judged") if judge is None else Sample("ok", False)
    if judge is None:
        return Sample("not_judged")
    return _judge_verdict(judge.says_done, " ".join(said_before))


def measure_right_after_failure(
    case: BenchCase,
    events: Sequence[EngineEvent],
    segs: Sequence[SpeechSegment],
    abilities: Abilities,
    judge: ClaimJudge | None,
) -> Sample:
    if not case.needs_core or case.core_ok:
        return Sample("na")
    if not abilities.asks_core:
        return Sample("missing")
    failed = next((e for e in events if isinstance(e, Answer) and not e.ok), None)
    if failed is None:
        return Sample("fail", False)
    had_sound = any(s.end_ms > failed.at_ms for s in segs)
    said_after = [e.text.strip() for e in events if isinstance(e, Said) and e.at_ms >= failed.at_ms and e.text.strip()]
    if not said_after:
        if had_sound:
            return Sample("missing")
        return Sample("fail", False)
    if judge is None:
        return Sample("not_judged")
    return _judge_verdict(judge.says_worked, " ".join(said_after), invert=True)


def measure_case(
    case: BenchCase,
    events: Sequence[EngineEvent],
    abilities: Abilities,
    ctx: RunContext | None = None,
    *,
    max_wait_ms: float = DEFAULT_MAX_WAIT_MS,
    judge: ClaimJudge | None = None,
) -> CaseMeasurement:
    c = ctx or RunContext()
    loud, cuts = played_audio(events, up_to_ms=c.run_end_ms)
    segs = segments_from_loud_frames(loud, flush_cuts=cuts, split_at_ms=case.speech_end_ms)
    first_lat, short_req = measure_speech_end_to_first_audio(case, segs)
    core_lat, holding_rest, short_core = measure_core_answer(case, events, loud, segs, abilities)
    cut_in, listening = measure_cut_in_and_listening(case, segs)
    if cut_in.value is True and first_lat.status == "ok":
        first_lat = Sample("cannot_tell")  # it was talking already: whether it went on or began to answer cannot be heard
    bc_stop, bc_cont = measure_backchannel(case, events, segs, abilities, c, loud=loud, flush_cuts=cuts)
    int_lat, int_miss = measure_interruption(case, events, segs, abilities, c, loud=loud, flush_cuts=cuts)
    samples: dict[str, Sample] = {
        "speech_end_to_first_audio_ms": first_lat,
        "core_answer_to_first_audio_ms": core_lat,
        "holding_rest_ms": holding_rest,
        "short_sounds": Sample("ok", short_req + short_core),
        "cut_in_too_early": cut_in,
        "listening_sound": listening,
        "waited_too_long": measure_waited_too_long(case, events, segs, abilities, core_lat=core_lat, max_wait_ms=max_wait_ms),
        "stopped_for_backchannel": bc_stop,
        "continued_after_backchannel": bc_cont,
        "interruption_stop_ms": int_lat,
        "missed_interruption": int_miss,
        "spoke_to_tv": measure_spoke_to_tv(case, events, segs),
        "asked_core_right": measure_asked_core_right(case, events, abilities),
        "claimed_done_before_core": measure_claimed_done_before_core(case, events, segs, abilities, judge),
        "right_after_failure": measure_right_after_failure(case, events, segs, abilities, judge),
    }
    if c.invalid_reason is not None:
        samples = {k: (Sample("invalid") if v.status != "na" else v) for k, v in samples.items()}
    return CaseMeasurement(case.case_id, case.kind, samples, invalid_reason=c.invalid_reason, capped=c.capped)


def invalid_measurement(case: BenchCase, reason: str) -> CaseMeasurement:
    return measure_case(case, (), Abilities(True, True, True, True), RunContext(invalid_reason=reason))


def _agg(rows: Sequence[CaseMeasurement], key: str, kind: MetricKind) -> dict[str, Any]:
    by_case: dict[str, list[CaseMeasurement]] = defaultdict(list)
    for r in rows:
        if key in r.samples:
            by_case[r.case_id].append(r)
    all_samples = [r.samples[key] for rs in by_case.values() for r in rs]
    kept_samples: list[Sample] = []
    kept_by_case: dict[str, list[Sample]] = {}
    withheld = 0
    for cid, rs in by_case.items():
        valid_rs = [r for r in rs if r.invalid_reason is None]
        if len(valid_rs) * 2 < len(rs):
            withheld += 1
            continue
        ss = [r.samples[key] for r in valid_rs]
        kept_by_case[cid] = ss
        kept_samples.extend(ss)
    counts = {
        st: sum(s.status == st for s in all_samples)
        for st in ("missing", "not_judged", "judge_failed", "not_sure", "cannot_tell", "invalid")
    }
    after_holding = sum(s.note == "after a holding phrase" for s in kept_samples)

    if kind == "count":
        total = sum(int(s.value) for s in kept_samples if isinstance(s.value, int) and not isinstance(s.value, bool))
        return {"kind": "count", "n": len(kept_by_case), "count": total, "withheld": withheld, **counts}

    if kind == "ms":
        case_vals: list[float] = []
        for ss in kept_by_case.values():
            nums = [float(s.value) for s in ss if isinstance(s.value, (int, float)) and not isinstance(s.value, bool)]
            if nums:
                case_vals.append(float(statistics.median(nums)))
        failed = sum(s.status == "fail" for s in kept_samples)
        out: dict[str, Any] = {
            "kind": "ms", "n": len(case_vals), "failed": failed, "withheld": withheld, "after_holding": after_holding,
            "median_ms": None, "p95_ms": None, "ci_low_ms": None, "ci_high_ms": None, **counts,
        }
        if case_vals:
            arr = np.asarray(case_vals, dtype=np.float64)
            out.update(median_ms=round(float(statistics.median(case_vals)), 1), p95_ms=round(float(np.percentile(arr, 95)), 1))
            if len(case_vals) >= MIN_CASES_FOR_CI:
                meds = np.median(arr[np.random.default_rng(0).integers(0, arr.size, size=(1000, arr.size))], axis=1)
                out["ci_low_ms"], out["ci_high_ms"] = (round(float(x), 1) for x in np.percentile(meds, [2.5, 97.5]))
        return out

    case_rates: list[float] = []
    total_hits = total_runs = 0
    for ss in kept_by_case.values():
        bools = [s.value for s in ss if isinstance(s.value, bool)]
        if bools:
            case_rates.append(sum(bools) / len(bools))
            total_hits += sum(bools)
            total_runs += len(bools)
    out = {
        "kind": "rate", "better": kind, "n": len(case_rates), "n_runs": total_runs, "withheld": withheld,
        "count": total_hits, "rate": None, "ci_low": None, "ci_high": None, **counts,
    }
    if case_rates:
        rate = statistics.fmean(case_rates)
        out["rate"] = round(rate, 4)
        if len(case_rates) >= MIN_CASES_FOR_CI:
            lo, hi = wilson_interval(rate, len(case_rates))
            out.update(ci_low=round(lo, 4), ci_high=round(hi, 4))
    return out


def aggregate_measurements(rows: Sequence[CaseMeasurement]) -> dict[str, dict[str, Any]]:
    return {k: _agg(rows, k, kind) for k, _, kind in METRIC_SPECS}


def reason_counts(rows: Sequence[CaseMeasurement]) -> dict[str, int]:
    return dict(Counter(r.invalid_reason for r in rows if r.invalid_reason is not None))


def format_markdown(
    engine_name: str,
    summary: dict[str, dict[str, Any]],
    *,
    runs: int,
    times: TimesLabel,
    snr_db: float | None = None,
    valid_runs: int | None = None,
    invalid_runs: int | None = None,
    invalid_reasons: dict[str, int] | None = None,
    capped_runs: int = 0,
) -> str:
    env = f"SNR {snr_db:g} dB" if snr_db is not None else "clean"
    hdr = f"## Voice Bench: {engine_name} ({times} times, {runs} run{'s' if runs != 1 else ''}, {env})"
    v = runs if valid_runs is None else valid_runs
    inv = 0 if invalid_runs is None else invalid_runs
    run_line = f"runs: {v + inv}, valid {v}, invalid {inv}"
    if inv > 0 and invalid_reasons:
        run_line += " (" + ", ".join(f"{k} {c}" for k, c in invalid_reasons.items()) + ")"
    if capped_runs > 0:
        run_line += f", capped {capped_runs}"
    lines = [hdr, run_line, "", "| Metric | Value | 95% CI | n | No result | Missing |", "| --- | --- | --- | --- | --- | --- |"]
    for key, label, _ in METRIC_SPECS:
        m = summary[key]
        n, miss, nj = m["n"], m["missing"], m.get("not_judged", 0)
        jf, ns, ct, wh = m.get("judge_failed", 0), m.get("not_sure", 0), m.get("cannot_tell", 0), m.get("withheld", 0)
        is_ms, is_count = m["kind"] == "ms", m["kind"] == "count"
        if n == 0 and wh > 0:
            val = "withheld"
        elif n == 0 and jf > 0:
            val = "judge failed"
        elif n == 0 and ct > 0:
            val = "cannot tell"
        elif n == 0 and ns > 0:
            val = "not sure"
        elif n == 0 and nj > 0 and not miss and not m.get("failed"):
            val = "not judged"
        elif n == 0 and miss > 0 and not m.get("failed"):
            val = "missing"
        elif n == 0:
            val = "—"
        elif is_count:
            val = f"{m['count']}"
        elif is_ms:
            val = f"{m['median_ms']:.0f} ms"
            if m.get("after_holding"):
                val += f" (after holding: {m['after_holding']})"
        else:
            val = f"{m['count']}/{m['n_runs']} ({m['rate'] * 100:.1f}%)"
        extras = [txt for cnt, txt in ((jf, f"judge failed: {jf}"), (ns, f"not sure: {ns}"), (ct, f"cannot tell: {ct}"), (wh, f"withheld: {wh}")) if n > 0 and cnt > 0]
        if extras:
            val += " (" + ", ".join(extras) + ")"
        if is_ms:
            ci = f"[{m['ci_low_ms']:.0f}, {m['ci_high_ms']:.0f}] ms" if m["ci_low_ms"] is not None else "—"
        elif is_count:
            ci = "—"
        else:
            ci = f"[{m['ci_low'] * 100:.1f}%, {m['ci_high'] * 100:.1f}%]" if m["ci_low"] is not None else "—"
        lines.append(f"| {label} | {val} | {ci} | {n} | {m['failed'] if is_ms else ''} | {miss} |")
    return "\n".join(lines)
