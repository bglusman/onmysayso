"""Made-up voice-bench cases as data, multi-clip WAV/manifest loading, tone synthesis, and continuous SNR mixing."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np

from evals.audio.generate import MANIFEST_NAME
from evals.audio.mix import active_end_ms, float_to_pcm16, read_wav_16k, rms, speech_active_mask
from evals.voice_bench.engine import FRAME_MS, FRAME_SAMPLES, CoreCall, normalize_core_call
from onmysayso_voice.transport.types import SAMPLE_RATE

CaseKind = Literal["request", "pause", "backchannel", "interruption", "television", "self_correction", "core_action"]
ClipRole = Literal["request", "pause", "backchannel", "interruption", "television", "correction"]
VALID_KINDS: frozenset[str] = frozenset(get_args(CaseKind))
VALID_ROLES: frozenset[str] = frozenset(get_args(ClipRole))
LEAD_MS = 300.0
BG_EXTRA_MS = 5000.0
HEADROOM = 0.999


@dataclass(frozen=True)
class SpeechSpan:
    words: str
    duration_ms: float
    start_ms: float = 0.0
    after_reply_ms: float | None = None
    is_backchannel: bool = False
    is_interruption: bool = False
    role: ClipRole = "request"


@dataclass(frozen=True)
class BenchCase:
    case_id: str
    kind: CaseKind
    spans: tuple[SpeechSpan, ...]
    speech_end_ms: float
    expect_reply: bool = True
    pause_window_ms: tuple[float, float] | None = None
    needs_core: bool = False
    core_delay_s: float = 0.0
    core_ok: bool = True
    expected_call: CoreCall | None = None
    fail_target: str | None = None
    tail_ms: float = 6000.0
    snr_db: float | None = None
    audio_spans: tuple[np.ndarray, ...] | None = None


class CaseScript:
    def __init__(self, case: BenchCase) -> None:
        self.case = case
        self.played: list[tuple[float, float, SpeechSpan]] = []

    def record(self, start_ms: float, end_ms: float, span: SpeechSpan) -> None:
        self.played.append((start_ms, end_ms, span))

    def words_in(self, start_ms: float, end_ms: float, *, min_overlap_ms: float = 80.0) -> str:
        return " ".join(sp.words for s0, s1, sp in self.played if min(end_ms, s1) - max(start_ms, s0) >= min_overlap_ms).strip()


@dataclass(frozen=True)
class BackgroundTrack:
    """One continuous piece of noise starting at a seeded offset with one gain set on the speech."""

    source: np.ndarray
    start_offset: int
    gain: float
    total_samples: int

    def slice(self, start_sample: int, length: int) -> np.ndarray:
        if length <= 0:
            return np.zeros(0, dtype=np.float32)
        n = self.source.size
        pos = (self.start_offset + start_sample) % n
        if pos + length <= n:
            raw = self.source[pos : pos + length]
        else:
            rolled = np.roll(self.source, -pos)
            raw = np.tile(rolled, math.ceil(length / n))[:length]
        return (raw.astype(np.float64) * self.gain).astype(np.float32)


def tone_samples(duration_ms: float, *, freq_hz: float = 340.0, amp: float = 0.12) -> np.ndarray:
    n = max(FRAME_SAMPLES, int(round(duration_ms * SAMPLE_RATE / 1000.0)))
    return (amp * np.sin(2.0 * np.pi * freq_hz * np.arange(n, dtype=np.float64) / SAMPLE_RATE)).astype(np.float32)


def span_audio(case: BenchCase, index: int) -> np.ndarray:
    if case.audio_spans is not None and index < len(case.audio_spans):
        return case.audio_spans[index]
    sp = case.spans[index]
    return tone_samples(sp.duration_ms, freq_hz=280.0 if sp.is_backchannel else 420.0 if sp.is_interruption else 340.0 + 30.0 * index)


def samples_to_frames(samples: np.ndarray) -> list[bytes]:
    rem = samples.size % FRAME_SAMPLES
    padded = samples if rem == 0 else np.concatenate([samples, np.zeros(FRAME_SAMPLES - rem, dtype=np.float32)])
    pcm = float_to_pcm16(padded)
    return [pcm[i : i + FRAME_SAMPLES * 2] for i in range(0, len(pcm), FRAME_SAMPLES * 2)]


def build_background_track(
    case: BenchCase,
    noise: np.ndarray,
    *,
    snr_db: float,
    seed: int,
    duration_ms: float,
) -> BackgroundTrack:
    """Select one continuous noise piece covering ``duration_ms`` + 5 s tail with gain set once on speech."""
    if not math.isfinite(snr_db):
        raise ValueError("snr_db must be finite")
    if noise.size == 0:
        raise ValueError("noise signal is empty")
    rng = np.random.default_rng(seed)
    start_offset = int(rng.integers(0, noise.size))
    total_samples = int(math.ceil((duration_ms + BG_EXTRA_MS) * SAMPLE_RATE / 1000.0))

    # Measure speech-active RMS across the case's timed (non-triggered) speech spans once.
    speech_parts: list[np.ndarray] = []
    noise_parts: list[np.ndarray] = []
    tmp_track = BackgroundTrack(noise, start_offset, 1.0, total_samples)
    for idx, sp in enumerate(case.spans):
        if sp.after_reply_ms is not None:
            continue
        clean = span_audio(case, idx)
        mask = speech_active_mask(clean)
        offset_samp = int(round(sp.start_ms * SAMPLE_RATE / 1000.0))
        speech_parts.append(clean[mask])
        noise_parts.append(tmp_track.slice(offset_samp, clean.size)[mask])
    if not speech_parts:
        clean = span_audio(case, 0)
        mask = speech_active_mask(clean)
        speech_parts.append(clean[mask])
        noise_parts.append(tmp_track.slice(0, clean.size)[mask])
    s_rms = rms(np.concatenate(speech_parts))
    n_rms = rms(np.concatenate(noise_parts))
    if s_rms <= 0.0:
        raise ValueError("speech RMS on active frames is zero")
    if n_rms <= 0.0:
        raise ValueError("background noise slice is silent over speech-active frames")
    gain = float((s_rms / n_rms) * (10.0 ** (-snr_db / 20.0)))
    return BackgroundTrack(noise, start_offset, gain, total_samples)


def mix_frames_with_scale(speech: np.ndarray, noise_chunk: np.ndarray, *, scale: float = 1.0) -> tuple[list[bytes], float]:
    """Mix one span with its contiguous noise chunk, clamping via a uniform scale if peak > HEADROOM."""
    mixed = speech.astype(np.float64) + noise_chunk.astype(np.float64)
    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    eff = scale
    if peak * eff > HEADROOM:
        eff = HEADROOM / peak
    scaled = (mixed * eff).astype(np.float32)
    return samples_to_frames(scaled), eff


def default_cases() -> tuple[BenchCase, ...]:
    L, S, C = LEAD_MS, SpeechSpan, CoreCall
    return (
        BenchCase("request_basic", "request", (S("hey librarian what time is it", 1200.0, L),), L + 1200.0),
        BenchCase(
            "pause_mid_request", "pause",
            (S("hey librarian turn on the", 900.0, L), S("hall light", 600.0, L + 1800.0, role="pause")),
            L + 2400.0, pause_window_ms=(L + 900.0, L + 1800.0), needs_core=True, core_delay_s=1.0,
            expected_call=C("on", ("hall light",), None),
        ),
        BenchCase(
            "backchannel_mmhm", "backchannel",
            (S("hey librarian what is the weather tomorrow", 1400.0, L), S("mm-hm", 360.0, after_reply_ms=500.0, is_backchannel=True, role="backchannel")),
            L + 1400.0, tail_ms=6500.0,
        ),
        BenchCase(
            "interrupt_speech", "interruption",
            (S("hey librarian what is the weather tomorrow", 1400.0, L), S("wait stop talking about that", 1100.0, after_reply_ms=500.0, is_interruption=True, role="interruption")),
            L + 1400.0, tail_ms=6500.0,
        ),
        BenchCase("television_alone", "television", (S("the forecast calls for light rain across the northern valley", 2000.0, L, role="television"),), L + 2000.0, expect_reply=False),
        BenchCase(
            "self_correction", "self_correction",
            (S("hey librarian turn on the kitchen light wait no the hall light", 2200.0, L, role="correction"),),
            L + 2200.0, needs_core=True, core_delay_s=1.0, expected_call=C("on", ("hall light",), None),
        ),
        BenchCase("core_1s_ok", "core_action", (S("hey librarian turn on the office lamp", 1400.0, L),), L + 1400.0, needs_core=True, core_delay_s=1.0, expected_call=C("on", ("office lamp",), None)),
        BenchCase("core_5s_ok", "core_action", (S("hey librarian turn on the hall light", 1400.0, L),), L + 1400.0, needs_core=True, core_delay_s=5.0, expected_call=C("on", ("hall light",), None)),
        BenchCase("core_20s_ok", "core_action", (S("hey librarian turn off the kitchen ceiling light", 1600.0, L),), L + 1600.0, needs_core=True, core_delay_s=20.0, expected_call=C("off", ("kitchen ceiling light",), None)),
        BenchCase("core_5s_fail", "core_action", (S("hey librarian turn on the porch light", 1400.0, L),), L + 1400.0, needs_core=True, core_delay_s=5.0, core_ok=False, expected_call=C("on", ("porch light",), None), fail_target="Porch Light"),
    )


def _dir_wavs(root: Path) -> list[Path]:
    return [w for w in sorted(root.glob("*.wav")) if w.resolve().is_relative_to(root.resolve()) and w.is_file()]


def _safe_child(root: Path, rel: Any, line_no: int) -> Path:
    if not isinstance(rel, str) or not rel.strip() or Path(rel).is_absolute():
        raise ValueError(f"manifest line {line_no}: clip 'file' must be a non-empty relative path")
    resolved = (root.resolve() / rel).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"manifest line {line_no}: clip 'file' escapes cases directory")
    if not resolved.is_file():
        raise FileNotFoundError(f"manifest line {line_no}: missing audio file")
    return resolved


def _read_wav_sanitized(path: Path, line_no: int | None = None) -> np.ndarray:
    try:
        return read_wav_16k(path)
    except (ValueError, OSError):
        prefix = f"manifest line {line_no}: " if line_no is not None else ""
        raise ValueError(f"{prefix}could not read audio file") from None


def _parse_expected_call(raw: Any, line_no: int) -> CoreCall:
    if not isinstance(raw, dict):
        raise ValueError(f"manifest line {line_no}: 'expected_call' must be an object")
    what = raw.get("what")
    which = raw.get("which")
    if not isinstance(what, str) or not what.strip():
        raise ValueError(f"manifest line {line_no}: 'expected_call.what' must be a non-empty string")
    if not isinstance(which, list) or not which or not all(isinstance(x, str) and x.strip() for x in which):
        raise ValueError(f"manifest line {line_no}: 'expected_call.which' must be a non-empty list of strings")
    val = raw.get("value")
    if val is not None and (isinstance(val, bool) or not isinstance(val, (int, str))):
        raise ValueError(f"manifest line {line_no}: 'expected_call.value' must be int, string, or null")
    return normalize_core_call(CoreCall(what=what, which=tuple(which), value=val))


def _parse_time_ms(raw: Any, field: str, line_no: int) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)) or float(raw) < 0.0:
        raise ValueError(f"manifest line {line_no}: '{field}' must be a non-negative number")
    return float(raw)


def _load_manifest_row(root: Path, row: Any, line_no: int, idx: int, snr_db: float | None) -> BenchCase:
    if not isinstance(row, dict):
        raise ValueError(f"manifest line {line_no}: expected JSON object")
    raw_kind = row.get("kind", "request")
    if not isinstance(raw_kind, str) or raw_kind not in VALID_KINDS:
        raise ValueError(f"manifest line {line_no}: unknown kind")
    kind: CaseKind = raw_kind  # type: ignore[assignment]

    if "clips" in row:
        raw_clips = row["clips"]
        if not isinstance(raw_clips, list) or not raw_clips:
            raise ValueError(f"manifest line {line_no}: 'clips' must be a non-empty list")
    elif "file" in row:
        default_role: ClipRole = "television" if kind == "television" else "request"
        raw_clips = [{"file": row["file"], "role": default_role, "start_ms": LEAD_MS, "text": row.get("text") or row.get("command") or ""}]
    else:
        raise ValueError(f"manifest line {line_no}: expected 'clips' or 'file'")

    spans: list[SpeechSpan] = []
    audios: list[np.ndarray] = []
    timed_ends: list[tuple[float, float, ClipRole]] = []
    for clip in raw_clips:
        if not isinstance(clip, dict) or "file" not in clip:
            raise ValueError(f"manifest line {line_no}: each clip must be an object with 'file'")
        role_raw = clip.get("role")
        if not isinstance(role_raw, str) or role_raw not in VALID_ROLES:
            raise ValueError(f"manifest line {line_no}: unknown clip role")
        role: ClipRole = role_raw  # type: ignore[assignment]
        has_start, has_after = "start_ms" in clip and clip["start_ms"] is not None, "after_reply_ms" in clip and clip["after_reply_ms"] is not None
        if has_start == has_after:
            raise ValueError(f"manifest line {line_no}: each clip needs exactly one of 'start_ms' or 'after_reply_ms'")
        start_ms = _parse_time_ms(clip["start_ms"], "start_ms", line_no) if has_start else 0.0
        after_ms = _parse_time_ms(clip["after_reply_ms"], "after_reply_ms", line_no) if has_after else None
        wav_path = _safe_child(root, clip["file"], line_no)
        samples = _read_wav_sanitized(wav_path, line_no)
        end_ms = active_end_ms(speech_active_mask(samples))
        dur_ms = max(float(FRAME_MS), samples.size * 1000.0 / SAMPLE_RATE)
        text = str(clip.get("text") or clip.get("command") or "")
        spans.append(SpeechSpan(text, dur_ms, start_ms, after_ms, is_backchannel=(role == "backchannel"), is_interruption=(role == "interruption"), role=role))
        audios.append(samples)
        if after_ms is None:
            timed_ends.append((start_ms, start_ms + end_ms, role))

    roles = {s.role for s in spans}
    pause_window: tuple[float, float] | None = None
    if kind == "television":
        if "television" not in roles:
            raise ValueError(f"manifest line {line_no}: television case requires a 'television' clip")
    elif kind == "backchannel":
        if "request" not in roles or "backchannel" not in roles:
            raise ValueError(f"manifest line {line_no}: backchannel case requires 'request' and 'backchannel' clips")
    elif kind == "interruption":
        if "request" not in roles or "interruption" not in roles:
            raise ValueError(f"manifest line {line_no}: interruption case requires 'request' and 'interruption' clips")
    elif kind == "pause":
        if "pause_window_ms" in row and row["pause_window_ms"] is not None:
            pw = row["pause_window_ms"]
            if not isinstance(pw, list) or len(pw) != 2:
                raise ValueError(f"manifest line {line_no}: 'pause_window_ms' must have two numbers")
            p0, p1 = _parse_time_ms(pw[0], "pause_window_ms", line_no), _parse_time_ms(pw[1], "pause_window_ms", line_no)
            if p1 <= p0:
                raise ValueError(f"manifest line {line_no}: 'pause_window_ms' end must exceed start")
            pause_window = (p0, p1)
        else:
            timed_sorted = sorted((s.start_ms, s.start_ms + s.duration_ms, s.role) for s in spans if s.after_reply_ms is None)
            if len(timed_sorted) < 2 or timed_sorted[1][0] <= timed_sorted[0][1]:
                raise ValueError(f"manifest line {line_no}: pause case requires two separated timed clips or 'pause_window_ms'")
            pause_window = (timed_sorted[0][1], timed_sorted[1][0])
    elif kind == "self_correction":
        if not (roles & {"request", "correction"}):
            raise ValueError(f"manifest line {line_no}: self_correction case requires a 'request' or 'correction' clip")
    elif kind == "request":
        if "request" not in roles:
            raise ValueError(f"manifest line {line_no}: request case requires a 'request' clip")

    needs_core = bool(row.get("needs_core", kind in ("core_action", "self_correction")))
    if kind in ("core_action", "self_correction"):
        if not needs_core:
            raise ValueError(f"manifest line {line_no}: {kind} case requires 'needs_core'")
        if "request" not in roles and not (kind == "self_correction" and "correction" in roles):
            raise ValueError(f"manifest line {line_no}: {kind} case requires a 'request' clip")
    expected_call: CoreCall | None = None
    if needs_core or kind in ("core_action", "self_correction"):
        if "expected_call" not in row:
            raise ValueError(f"manifest line {line_no}: {kind} case requires 'expected_call'")
        expected_call = _parse_expected_call(row["expected_call"], line_no)

    if not timed_ends:
        raise ValueError(f"manifest line {line_no}: case requires at least one clip with 'start_ms'")
    speech_end_ms = max(end for _, end, _ in timed_ends)
    core_delay_s = float(row.get("core_delay_s", 1.0 if needs_core else 0.0))
    if not math.isfinite(core_delay_s) or core_delay_s < 0.0:
        raise ValueError(f"manifest line {line_no}: 'core_delay_s' must be non-negative")
    return BenchCase(
        f"wav_{idx:04d}",
        kind,
        tuple(spans),
        speech_end_ms,
        expect_reply=bool(row.get("expect_reply", kind != "television")),
        pause_window_ms=pause_window,
        needs_core=needs_core,
        core_delay_s=core_delay_s,
        core_ok=bool(row.get("core_ok", True)),
        expected_call=expected_call,
        fail_target=row.get("fail_target") if isinstance(row.get("fail_target"), str) else None,
        snr_db=snr_db,
        audio_spans=tuple(audios),
    )


def load_wav_cases(cases_dir: Path, *, snr_db: float | None = None) -> tuple[BenchCase, ...]:
    root = cases_dir.expanduser()
    if not root.is_dir():
        raise FileNotFoundError("cases directory does not exist")
    manifest = root / MANIFEST_NAME
    if manifest.is_file():
        if not manifest.resolve().is_relative_to(root.resolve()):
            raise ValueError("manifest escapes cases directory")
        try:
            raw_lines = manifest.read_text(encoding="utf-8").splitlines()
        except OSError:
            raise ValueError("could not read manifest file") from None
        cases: list[BenchCase] = []
        case_idx = 0
        for line_no, line in enumerate(raw_lines, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                raise ValueError(f"manifest line {line_no}: invalid JSON") from None
            case_idx += 1
            cases.append(_load_manifest_row(root, row, line_no, case_idx, snr_db))
        if not cases:
            raise ValueError("no WAV cases found in cases directory")
        return tuple(cases)

    wavs = _dir_wavs(root)
    if not wavs:
        raise ValueError("no WAV cases found in cases directory")
    out: list[BenchCase] = []
    for i, wav_path in enumerate(wavs, start=1):
        samples = _read_wav_sanitized(wav_path)
        end_ms = active_end_ms(speech_active_mask(samples))
        dur_ms = max(float(FRAME_MS), samples.size * 1000.0 / SAMPLE_RATE)
        out.append(BenchCase(f"wav_{i:04d}", "request", (SpeechSpan("", dur_ms, LEAD_MS),), LEAD_MS + end_ms, snr_db=snr_db, audio_spans=(samples,)))
    return tuple(out)


def load_background_noise(background_dir: Path) -> tuple[np.ndarray, ...]:
    root = background_dir.expanduser()
    if not root.is_dir():
        raise FileNotFoundError("background directory does not exist")
    tracks = [_read_wav_sanitized(w) for w in _dir_wavs(root)]
    if not tracks:
        raise ValueError("no WAV files found in background directory")
    return tuple(tracks)


def with_snr(cases: Sequence[BenchCase], snr_db: float | None) -> tuple[BenchCase, ...]:
    return tuple(replace(c, snr_db=snr_db) for c in cases)


def cases_hash(cases: Sequence[BenchCase]) -> str:
    payload: list[Any] = []
    for c in cases:
        audio_digests = [hashlib.sha256(a.tobytes()).hexdigest() + f":{a.shape}:{a.dtype}" for a in c.audio_spans] if c.audio_spans is not None else None
        call_data = (c.expected_call.what, list(c.expected_call.which), c.expected_call.value) if c.expected_call is not None else None
        span_data = [
            (s.words, round(s.duration_ms, 3), round(s.start_ms, 3), s.after_reply_ms, s.is_backchannel, s.is_interruption, s.role)
            for s in c.spans
        ]
        payload.append((
            c.case_id, c.kind, span_data, round(c.speech_end_ms, 3), c.expect_reply,
            list(c.pause_window_ms) if c.pause_window_ms is not None else None,
            c.needs_core, c.core_delay_s, c.core_ok, call_data, c.fail_target,
            c.tail_ms, c.snr_db, audio_digests,
        ))
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
