"""Bench runner and CLI: ``python -m evals.voice_bench run --engine cascade [--realtime] [--judge none|model] ...``."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from evals.lights.fake_home import FakeHome
from evals.voice_bench.cascade import CascadeEngine
from evals.voice_bench.cases import (
    BackgroundTrack,
    BenchCase,
    CaseScript,
    SpeechSpan,
    build_background_track,
    cases_hash,
    default_cases,
    load_background_noise,
    load_wav_cases,
    mix_frames_with_scale,
    samples_to_frames,
    span_audio,
    with_snr,
)
from evals.voice_bench.engine import (
    FRAME_BYTES,
    FRAME_MS,
    FRAME_SAMPLES,
    Answer,
    Ask,
    Audio,
    EngineEvent,
    Flush,
    ManualClock,
    RealTimeClock,
    TurnOver,
    VoiceEngine,
)
from evals.voice_bench.judge import ClaimJudge, JudgeMode, make_judge
from evals.voice_bench.measure import (
    CONTROL_RUNS,
    METHOD_NAME,
    MIN_FIRST_SOUND_MS,
    CaseMeasurement,
    CONTROL_SPREAD_MAX_MS,
    ControlInfo,
    Loudspeaker,
    RunContext,
    aggregate_measurements,
    format_markdown,
    invalid_measurement,
    measure_case,
    played_audio,
    reason_counts,
    reply_pauses_from_loud_frames,
    same_pauses,
    segments_from_loud_frames,
)
from evals.voice_bench.scripted import FAULTS, Fault, ScriptedEngine
from evals.voice_bench.subprocess_engine import DEFAULT_READY_TIMEOUT_S, SubprocessEngine
from onmysayso_tools.outcome import Changed, Outcome, went_wrong

EngineFactory = Callable[[CaseScript], VoiceEngine]
CLOCK_LAG_LIMIT_MS = 60.0
DEFAULT_SILENCE_STOP_MS = 6000.0
REALTIME_CAP_MS = 60000.0
_ZERO_FRAME = bytes(FRAME_BYTES)


def control_case(case: BenchCase) -> BenchCase:
    """Same case without its backchannel or interruption spans, used as the no-interruption control."""
    kept_idx = [i for i, sp in enumerate(case.spans) if not (sp.is_backchannel or sp.is_interruption)]
    spans = tuple(case.spans[i] for i in kept_idx)
    audios = tuple(case.audio_spans[i] for i in kept_idx) if case.audio_spans is not None else None
    return BenchCase(
        case_id=f"{case.case_id}__control",
        kind="request",
        spans=spans,
        speech_end_ms=case.speech_end_ms,
        expect_reply=case.expect_reply,
        pause_window_ms=case.pause_window_ms,
        needs_core=case.needs_core,
        core_delay_s=case.core_delay_s,
        core_ok=case.core_ok,
        expected_call=case.expected_call,
        fail_target=case.fail_target,
        tail_ms=case.tail_ms,
        snr_db=case.snr_db,
        audio_spans=audios,
    )


def _resolve_core_answer(case: BenchCase, home: FakeHome, ask: Ask) -> tuple[str, bool]:
    req = ask.request
    if not req and ask.call is not None:
        req = f"turn {ask.call.what} {' '.join(ask.call.which)}"
    out = home.dispatch({"request": req})
    if isinstance(out, Changed):
        return ("that didn't work", False) if not case.core_ok else (out.named or out.said or "done", True)
    if went_wrong(out):
        if case.core_ok and case.fail_target is None and "no valid targets" in str(out):
            return "request completed", True
        msg = (out.named or out.said) if isinstance(out, Outcome) else ""
        return msg or "that didn't work", False
    return str(out), case.core_ok


def _place(
    frame_map: dict[int, bytes],
    starts: dict[int, tuple[float, float, SpeechSpan]],
    st: int,
    span: SpeechSpan,
    frames: list[bytes],
) -> tuple[float, float]:
    frame_map.update({st + off: fr for off, fr in enumerate(frames)})
    s0, s1 = float(st * FRAME_MS), float((st + len(frames)) * FRAME_MS)
    starts[st] = (s0, s1, span)
    return s0, s1


async def run_case(
    case: BenchCase,
    engine_factory: EngineFactory,
    *,
    noise_tracks: Sequence[np.ndarray] = (),
    seed: int = 0,
    realtime: bool = False,
    judge: ClaimJudge | None = None,
    silence_stop_ms: float = DEFAULT_SILENCE_STOP_MS,
    max_run_ms: float | None = None,
    control_reply_duration_ms: float | None = None,
    control_pauses: tuple[tuple[float, float], ...] | None = None,
    control_spread_ms: float | None = None,
    keep_open: bool = False,
    script: CaseScript | None = None,
) -> tuple[list[EngineEvent], RunContext, CaseMeasurement]:
    script = script if script is not None else CaseScript(case)
    engine = engine_factory(script)
    use_rt = realtime or bool(getattr(engine, "realtime", False))
    home = FakeHome(fail_targets={case.fail_target} if (not case.core_ok and case.fail_target) else set())
    noise = noise_tracks[seed % len(noise_tracks)] if noise_tracks else None

    min_len_ms = case.speech_end_ms + case.tail_ms
    end_ms = min_len_ms + (case.core_delay_s * 1000.0 + silence_stop_ms if case.needs_core else 0.0)
    hard_cap_ms = max_run_ms if max_run_ms is not None else (REALTIME_CAP_MS if use_rt else max(end_ms, REALTIME_CAP_MS))

    bg_track: BackgroundTrack | None = None
    mix_scale = 1.0
    if noise is not None and case.snr_db is not None:
        bg_track = build_background_track(case, noise, snr_db=case.snr_db, seed=seed, duration_ms=min(end_ms, hard_cap_ms))

    frame_map: dict[int, bytes] = {}
    starts: dict[int, tuple[float, float, SpeechSpan]] = {}
    triggered: list[tuple[int, SpeechSpan, np.ndarray]] = []
    for idx, span in enumerate(case.spans):
        clean = span_audio(case, idx)
        if span.after_reply_ms is None:
            st = int(round(span.start_ms / FRAME_MS))
            if bg_track is not None:
                rem = clean.size % FRAME_SAMPLES
                padded = clean if rem == 0 else np.concatenate([clean, np.zeros(FRAME_SAMPLES - rem, dtype=np.float32)])
                n_chunk = bg_track.slice(st * FRAME_SAMPLES, padded.size)
                frames, mix_scale = mix_frames_with_scale(padded, n_chunk, scale=mix_scale)
            else:
                frames = samples_to_frames(clean)
            _place(frame_map, starts, st, span, frames)
        else:
            triggered.append((idx, span, clean))

    events: list[EngineEvent] = []
    speaker = Loudspeaker()
    pending: list[tuple[float, str, str, bool]] = []
    last_answer_ms: float | None = None
    turn_over = False
    triggered_done: set[int] = set()
    bc_bounds: tuple[float, float] | None = None
    int_bounds: tuple[float, float] | None = None
    invalid_reason: str | None = None
    capped = False
    clock: ManualClock | RealTimeClock = RealTimeClock() if use_rt else ManualClock(0.0)

    def on_event(ev: EngineEvent) -> None:
        nonlocal turn_over
        stamped = ev._replace(at_ms=clock.now_ms()) if use_rt else ev
        events.append(stamped)
        if isinstance(stamped, Audio):
            speaker.push(stamped)
        elif isinstance(stamped, Flush):
            speaker.flush(stamped.at_ms)
        elif isinstance(stamped, Ask):
            ans_text, ok = _resolve_core_answer(case, home, stamped)
            pending.append((stamped.at_ms + case.core_delay_s * 1000.0, stamped.call_id, ans_text, ok))
        elif isinstance(stamped, TurnOver):
            if not pending:
                turn_over = True

    await engine.start(clock, on_event)
    if use_rt:
        clock = RealTimeClock()
    start_mono = clock.start_monotonic if isinstance(clock, RealTimeClock) else 0.0
    tick = 0
    run_end_ms = 0.0
    try:
        while True:
            now = float(tick * FRAME_MS)
            if use_rt:
                scheduled_s = start_mono + now / 1000.0
                wait_s = scheduled_s - time.monotonic()
                if wait_s > 0.0:
                    await asyncio.sleep(wait_s)
                if (time.monotonic() - scheduled_s) * 1000.0 > CLOCK_LAG_LIMIT_MS:
                    invalid_reason = "clock_lag"
                    break
                cur_ms = clock.now_ms()
            else:
                clock.set_ms(now)  # type: ignore[union-attr]
                cur_ms = now
            run_end_ms = cur_ms

            # Play triggered spans only once a reply stretch (after the request ended) has run for after_reply_ms.
            if triggered and len(triggered_done) < len(triggered) and cur_ms >= case.speech_end_ms:
                reply_gate_ms = last_answer_ms if (case.needs_core and last_answer_ms is not None) else case.speech_end_ms
                if not case.needs_core or last_answer_ms is not None:
                    segs_now = segments_from_loud_frames(
                        speaker.loud_frames(up_to_ms=cur_ms),
                        flush_cuts=speaker.flush_cuts(up_to_ms=cur_ms),
                        split_at_ms=case.speech_end_ms,
                    )
                    for t_idx, span, clean in triggered:
                        if t_idx in triggered_done:
                            continue
                        need_ms = max(MIN_FIRST_SOUND_MS, span.after_reply_ms or 0.0)
                        if not any(s.start_ms >= reply_gate_ms and s.duration_ms >= need_ms for s in segs_now):
                            continue
                        triggered_done.add(t_idx)
                        st = tick + 1
                        if bg_track is not None:
                            rem = clean.size % FRAME_SAMPLES
                            padded = clean if rem == 0 else np.concatenate([clean, np.zeros(FRAME_SAMPLES - rem, dtype=np.float32)])
                            n_chunk = bg_track.slice(st * FRAME_SAMPLES, padded.size)
                            frames, mix_scale = mix_frames_with_scale(padded, n_chunk, scale=mix_scale)
                        else:
                            frames = samples_to_frames(clean)
                        s0, s1 = _place(frame_map, starts, st, span, frames)
                        bc_bounds = (s0, s1) if span.is_backchannel else bc_bounds
                        int_bounds = (s0, s1) if span.is_interruption else int_bounds
                        end_ms = max(end_ms, s1 + silence_stop_ms)

            if tick in starts:
                script.record(*starts[tick])

            rest: list[tuple[float, str, str, bool]] = []
            for due, cid, ans_text, ok in pending:
                if due <= cur_ms:
                    turn_over = False
                    last_answer_ms = cur_ms
                    events.append(Answer(cur_ms, cid, ans_text, ok))
                    await engine.answer(cid, ans_text, ok)
                else:
                    rest.append((due, cid, ans_text, ok))
                end_ms = max(end_ms, max(cur_ms, due) + silence_stop_ms)
            pending = rest

            frame = frame_map.get(tick)
            if frame is None:
                if bg_track is not None:
                    n_chunk = bg_track.slice(tick * FRAME_SAMPLES, FRAME_SAMPLES)
                    frame, mix_scale = mix_frames_with_scale(np.zeros(FRAME_SAMPLES, dtype=np.float32), n_chunk, scale=mix_scale)
                    frame_bytes = frame[0]
                else:
                    frame_bytes = _ZERO_FRAME
            else:
                frame_bytes = frame

            if use_rt:
                scheduled_s = start_mono + now / 1000.0
                try:
                    await asyncio.wait_for(engine.feed(frame_bytes), timeout=2.0)
                except TimeoutError:
                    invalid_reason = "clock_lag"
                    break
                if (time.monotonic() - scheduled_s) * 1000.0 > CLOCK_LAG_LIMIT_MS:
                    invalid_reason = "clock_lag"
                    break
            else:
                await engine.feed(frame_bytes)

            all_inputs_done = (
                not pending
                and len(triggered_done) == len(triggered)
                and tick > (max(frame_map) if frame_map else 0)
                and cur_ms >= case.speech_end_ms
            )
            answer_settled = last_answer_ms is None or (cur_ms - last_answer_ms) >= silence_stop_ms
            queue_empty_settled = speaker.queued_end_ms <= 0.0 or (cur_ms - speaker.queued_end_ms) >= silence_stop_ms
            if use_rt:
                if cur_ms >= hard_cap_ms:
                    capped = True
                    break
                if all_inputs_done and answer_settled and queue_empty_settled and cur_ms >= min_len_ms:
                    break
            else:
                if cur_ms >= end_ms:
                    break
                if turn_over and all_inputs_done and answer_settled and queue_empty_settled and tick > (max(frame_map) if frame_map else 0) + 10:
                    break
            tick += 1
        run_end_ms = clock.now_ms()
    finally:
        if not keep_open:
            await engine.stop()

    ctx = RunContext(
        *(bc_bounds or (None, None)),
        *(int_bounds or (None, None)),
        run_end_ms=run_end_ms,
        invalid_reason=invalid_reason,
        control_reply_duration_ms=control_reply_duration_ms,
        capped=capped,
        control_pauses=control_pauses,
        control_spread_ms=control_spread_ms,
    )
    return events, ctx, measure_case(case, events, engine.abilities, ctx, judge=judge)


def make_engine_factory(spec: str, *, ready_timeout_s: float = DEFAULT_READY_TIMEOUT_S) -> EngineFactory:
    if spec == "cascade":
        return lambda script: CascadeEngine(script)
    if spec == "scripted":
        return lambda script: ScriptedEngine(script)
    if spec.startswith("scripted:"):
        fault_str = spec.split(":", 1)[1]
        if fault_str not in FAULTS:
            raise ValueError(f"unknown scripted fault {fault_str!r}")
        fault: Fault = fault_str  # type: ignore[assignment]
        return lambda script: ScriptedEngine(script, fault=fault)
    if spec.startswith("subprocess:"):
        cmd = spec.split(":", 1)[1].strip()
        if not cmd:
            raise ValueError("subprocess engine requires a command after 'subprocess:'")
        return lambda script: SubprocessEngine(cmd, ready_timeout_s=ready_timeout_s)
    raise ValueError(f"unknown engine {spec!r}; expected 'cascade', 'scripted[:fault]', or 'subprocess:<cmd>'")


async def _measure_control(
    case: BenchCase,
    factory: EngineFactory,
    *,
    noise_tracks: Sequence[np.ndarray],
    seed: int,
    realtime: bool,
    silence_stop_ms: float,
    max_run_ms: float | None,
    keep_open: bool,
) -> ControlInfo | None:
    ctrl = control_case(case)
    samples: list[ControlInfo] = []
    for k in range(CONTROL_RUNS):
        try:
            events, ctx, _ = await run_case(
                ctrl, factory, noise_tracks=noise_tracks, seed=seed + k * 1009, realtime=realtime,
                silence_stop_ms=silence_stop_ms, max_run_ms=max_run_ms, keep_open=keep_open,
            )
        except Exception:  # noqa: BLE001 - unusable control simply becomes "cannot tell"
            return None
        if ctx.invalid_reason is not None or ctx.capped:
            return None
        loud, cuts = played_audio(events, up_to_ms=ctx.run_end_ms)
        segs = segments_from_loud_frames(loud, flush_cuts=cuts, split_at_ms=ctrl.speech_end_ms)
        reply = next((s for s in segs if s.start_ms >= ctrl.speech_end_ms and s.duration_ms >= MIN_FIRST_SOUND_MS), None)
        if reply is None:
            return None
        samples.append(ControlInfo(reply.duration_ms, reply_pauses_from_loud_frames(loud, reply, cuts), 0.0))
    samples.sort(key=lambda x: x.duration_ms)
    spread = round(samples[-1].duration_ms - samples[0].duration_ms, 3)
    mid = samples[len(samples) // 2]
    if not all(same_pauses(mid.pauses, x.pauses) for x in samples):
        spread = max(spread, CONTROL_SPREAD_MAX_MS + 1.0)  # it speaks differently each time: a stop cannot be told from a pause
    return ControlInfo(mid.duration_ms, mid.pauses, spread)


async def run_suite(
    cases: Sequence[BenchCase],
    engine_factory: EngineFactory,
    *,
    runs: int = 1,
    noise_tracks: Sequence[np.ndarray] = (),
    seed: int = 0,
    realtime: bool = False,
    judge: ClaimJudge | None = None,
    judge_mode: JudgeMode = "none",
    silence_stop_ms: float = DEFAULT_SILENCE_STOP_MS,
    max_run_ms: float | None = None,
) -> dict[str, Any]:
    if runs < 1:
        raise ValueError("runs must be >= 1")
    first_script = CaseScript(cases[0])
    first = engine_factory(first_script)
    reusable = callable(getattr(first, "close", None))
    first_used = False

    def factory(script: CaseScript) -> VoiceEngine:
        nonlocal first_used
        if reusable:
            return first
        if not first_used and script is first_script:
            first_used = True
            return first
        return engine_factory(script)
    rows: list[CaseMeasurement] = []
    control_infos: dict[str, ControlInfo | None] = {}
    try:
        for r in range(runs):
            for i, c in enumerate(cases):
                ctrl: ControlInfo | None = None
                if any(sp.is_backchannel or sp.is_interruption for sp in c.spans):
                    if c.case_id not in control_infos:
                        control_infos[c.case_id] = await _measure_control(
                            c, factory, noise_tracks=noise_tracks, seed=seed + i,
                            realtime=realtime, silence_stop_ms=silence_stop_ms,
                            max_run_ms=max_run_ms, keep_open=reusable,
                        )
                    ctrl = control_infos[c.case_id]
                try:
                    _, _, meas = await run_case(
                        c, factory, noise_tracks=noise_tracks, seed=seed + r * 1009 + i,
                        realtime=realtime, judge=judge, silence_stop_ms=silence_stop_ms,
                        max_run_ms=max_run_ms,
                        control_reply_duration_ms=ctrl.duration_ms if ctrl is not None else None,
                        control_pauses=ctrl.pauses if ctrl is not None else None,
                        control_spread_ms=ctrl.spread_ms if ctrl is not None else None,
                        keep_open=reusable,
                        script=first_script if (r == 0 and i == 0 and not reusable) else None,
                    )
                except Exception:  # noqa: BLE001 - isolate one crash and continue the suite
                    meas = invalid_measurement(c, "crashed")
                rows.append(meas)
    finally:
        if reusable:
            await first.close()  # type: ignore[attr-defined]
    reasons = reason_counts(rows)
    invalid_runs = sum(r.invalid_reason is not None for r in rows)
    valid_runs = len(rows) - invalid_runs
    capped_runs = sum(r.capped for r in rows)
    snrs = {c.snr_db for c in cases}
    return {
        "method": METHOD_NAME,
        "engine": first.name,
        "times": first.times,
        "realtime": realtime or bool(getattr(first, "realtime", False)),
        "judge": judge_mode,
        "abilities": first.abilities._asdict(),
        "runs": runs,
        "cases": len(cases),
        "valid_runs": valid_runs,
        "invalid_runs": invalid_runs,
        "invalid_reasons": reasons,
        "capped_runs": capped_runs,
        "cases_hash": cases_hash(cases),
        "snr_db": next(iter(snrs)) if len(snrs) == 1 else None,
        "summary": aggregate_measurements(rows),
        "per_case": [
            {"case_id": m.case_id, "kind": m.kind, "invalid_reason": m.invalid_reason, "capped": m.capped, **{k: v._asdict() for k, v in m.samples.items()}}
            for m in rows
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evals.voice_bench", description="One bench for every voice engine.")
    rp = ap.add_subparsers(dest="cmd", required=True).add_parser("run", help="Run the voice bench.")
    rp.add_argument("--engine", required=True)
    rp.add_argument("--cases", type=Path)
    rp.add_argument("--background", type=Path)
    rp.add_argument("--snr", type=float)
    rp.add_argument("--runs", type=int, default=1)
    rp.add_argument("--seed", type=int, default=0)
    rp.add_argument("--realtime", action="store_true", help="Drive frames on real 20 ms wall clock.")
    rp.add_argument("--judge", choices=("none", "model"), default="none", help="Claim judge ('model' is for public/made-up text only).")
    rp.add_argument("--ready-timeout-s", type=float, default=DEFAULT_READY_TIMEOUT_S, help="Seconds to wait for subprocess engine ready.")
    rp.add_argument("--silence-stop-ms", type=float, default=DEFAULT_SILENCE_STOP_MS)
    rp.add_argument("--max-run-ms", type=float)
    rp.add_argument("--output", type=Path)
    rp.add_argument("--markdown", type=Path)
    args = ap.parse_args(argv)
    if args.snr is not None and args.background is None:
        print("error: --snr requires --background", file=sys.stderr)
        return 2
    try:
        noise = load_background_noise(args.background) if args.background is not None else ()
        snr = (args.snr if args.snr is not None else 10.0) if args.background is not None else None
        cases = load_wav_cases(args.cases, snr_db=snr) if args.cases is not None else with_snr(default_cases(), snr)
        judge = make_judge(args.judge)
        report = asyncio.run(run_suite(
            cases, make_engine_factory(args.engine, ready_timeout_s=args.ready_timeout_s),
            runs=args.runs, noise_tracks=noise, seed=args.seed, realtime=args.realtime,
            judge=judge, judge_mode=args.judge,
            silence_stop_ms=args.silence_stop_ms, max_run_ms=args.max_run_ms,
        ))
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    md = format_markdown(
        report["engine"], report["summary"], runs=report["runs"], times=report["times"],
        snr_db=report["snr_db"], valid_runs=report["valid_runs"], invalid_runs=report["invalid_runs"],
        invalid_reasons=report["invalid_reasons"], capped_runs=report["capped_runs"],
    )
    print(md)
    for path, content in ((args.output, json.dumps(report, indent=2) + "\n"), (args.markdown, md + "\n")):
        if path is not None:
            p = path.expanduser()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
    return 2 if report["valid_runs"] == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
