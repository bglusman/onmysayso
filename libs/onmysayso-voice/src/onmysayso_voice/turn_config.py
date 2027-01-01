"""Shared, detector-agnostic turn-detector config parsing and ``Segmenter`` factory wiring.

Every voice transport (``local-satellite``, ``esphome-satellite``, ``livekit-agent``) reads the same
opt-in turn-detector settings and builds its ``Segmenter`` factory through this module so defaults,
validation, license notices, and startup preload behave identically everywhere.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from onmysayso_voice.transport.segment import Segmenter
from onmysayso_voice.turn_detector import StreamingTurnDetector
from onmysayso_voice.voxturn import (
    VOXTURN_DEFAULT_EOT_THRESHOLD,
    VOXTURN_DEFAULT_MIN_SILENCE_MS,
    VOXTURN_LICENSE,
    make_voxturn_factory,
)

TURN_DETECTORS = ("silence", "voxturn")
HANG_MS = 600  # the default silence rule's limit (``Segmenter``'s hang_ms)
HEADROOM_MS = 150  # a detector first asked later than this before the limit would never get a say
DEFAULT_TURN_SILENCE_S = HANG_MS / 1000
MIN_TURN_SILENCE_S = 0.3  # shorter cuts sentences on ordinary inter-word pauses
MAX_TURN_SILENCE_S = 3.0  # stays below SLOW_MAX_HOLD_MS (3.99 s) and stale_turn_s (6.0 s)


class TurnDetectorError(ValueError):
    """The chosen detector cannot be used here. The message is for whoever set it up."""


@dataclass(frozen=True)
class TurnDetectorSettings:
    """Opt-in turn-detector configuration shared by all voice apps."""

    detector: str = "silence"
    voxturn_model_dir: Path | None = None
    eot_threshold: float = VOXTURN_DEFAULT_EOT_THRESHOLD
    min_silence_ms: int = VOXTURN_DEFAULT_MIN_SILENCE_MS
    turn_silence_s: float = DEFAULT_TURN_SILENCE_S

    @property
    def hang_ms(self) -> int:
        return round(self.turn_silence_s * 1000)


def turn_patience(
    settings: TurnDetectorSettings,
    unfinished_wait_s: float,
    *,
    voices_apart: bool,
) -> tuple[int, float]:
    """Split ``turn_silence_s`` into ``(segmenter hang_ms, unfinished_wait_s)``.

    Where voices are told apart (``voices_apart=True``), a recording is cut at most at ``HANG_MS`` (600 ms) so two
    people speaking across a longer pause are never merged into one recording before speaker checking. Any silence
    configured beyond ``HANG_MS`` moves into ``unfinished_wait_s``, where ``VoiceCore._whole`` joins the halves only
    when both are clearly the same person. Without ``voices_apart``, both values are returned unchanged.
    """
    if not voices_apart or settings.hang_ms <= HANG_MS:
        return settings.hang_ms, unfinished_wait_s
    return HANG_MS, max(unfinished_wait_s, (settings.hang_ms - HANG_MS) / 1000)


def parse_turn_detector_settings(
    section: Mapping[str, Any],
    where: str,
    errors: list[str],
    *,
    voices_apart: bool = False,
) -> TurnDetectorSettings:
    """Validate turn-detector keys from a TOML section, appending plain errors on invalid values."""
    detector = str(section.get("turn_detector") or "silence").strip().lower()
    if detector not in TURN_DETECTORS:
        errors.append(f"{where} turn_detector must be one of {', '.join(TURN_DETECTORS)}, got {detector!r}")
        detector = "silence"

    turn_silence_s = DEFAULT_TURN_SILENCE_S
    if "turn_silence_s" in section:
        raw_sil = section.get("turn_silence_s")
        parsed_sil: float | None = None
        if isinstance(raw_sil, str):
            try:
                parsed_sil = float(raw_sil.strip())
            except ValueError:
                parsed_sil = None
        elif not isinstance(raw_sil, bool) and isinstance(raw_sil, (int, float)):
            parsed_sil = float(raw_sil)
        if parsed_sil is None or not math.isfinite(parsed_sil) or not (MIN_TURN_SILENCE_S <= parsed_sil <= MAX_TURN_SILENCE_S):
            errors.append(
                f"{where} turn_silence_s must be a number between {MIN_TURN_SILENCE_S} and {MAX_TURN_SILENCE_S} seconds, "
                f"got {raw_sil!r}"
            )
        else:
            turn_silence_s = parsed_sil
    raw_hang_ms = round(turn_silence_s * 1000)
    hang_ms = min(raw_hang_ms, HANG_MS) if voices_apart else raw_hang_ms

    raw_dir = section.get("voxturn_model_dir")
    model_dir: Path | None = None
    if raw_dir is not None and str(raw_dir).strip():
        model_dir = Path(str(raw_dir).strip()).expanduser()
    if detector == "voxturn" and model_dir is None:
        errors.append(
            f"{where} turn_detector = 'voxturn' requires voxturn_model_dir pointing to local weights and code "
            f"({VOXTURN_LICENSE}; weights are never downloaded automatically)"
        )

    raw_thr = section.get("turn_detector_eot_threshold", VOXTURN_DEFAULT_EOT_THRESHOLD)
    eot_threshold = VOXTURN_DEFAULT_EOT_THRESHOLD
    if isinstance(raw_thr, bool) or not isinstance(raw_thr, (int, float)) or not (0.0 < float(raw_thr) <= 1.0):
        errors.append(f"{where} turn_detector_eot_threshold must be a number above 0 and at most 1, got {raw_thr!r}")
    else:
        eot_threshold = float(raw_thr)

    raw_min_sil = section.get("turn_detector_min_silence_ms", VOXTURN_DEFAULT_MIN_SILENCE_MS)
    min_silence_ms = VOXTURN_DEFAULT_MIN_SILENCE_MS
    if isinstance(raw_min_sil, bool) or not isinstance(raw_min_sil, int) or raw_min_sil < 0:
        errors.append(f"{where} turn_detector_min_silence_ms must be a non-negative integer, got {raw_min_sil!r}")
    elif ("turn_detector_min_silence_ms" in section or detector != "silence") and raw_min_sil > hang_ms - HEADROOM_MS:
        why = (
            f"when voices are told apart, each recording ends after at most {hang_ms} ms"
            if voices_apart and raw_hang_ms > HANG_MS
            else f"the silence rule ends a turn after {hang_ms} ms"
        )
        errors.append(
            f"{where} turn_detector_min_silence_ms must be at most {hang_ms - HEADROOM_MS}, got {raw_min_sil}: "
            f"{why}, before the detector could be asked"
        )
    else:
        min_silence_ms = raw_min_sil

    return TurnDetectorSettings(
        detector=detector,
        voxturn_model_dir=model_dir,
        eot_threshold=eot_threshold,
        min_silence_ms=min_silence_ms,
        turn_silence_s=turn_silence_s,
    )


def build_turn_detector_factory(
    settings: TurnDetectorSettings,
    *,
    preload: bool = False,
) -> Callable[[], StreamingTurnDetector] | None:
    """Return a per-speaker detector factory for ``settings``, or ``None`` for default silence hang."""
    if settings.detector == "silence":
        return None
    if settings.detector == "voxturn":
        model_dir = settings.voxturn_model_dir
        if model_dir is None or not model_dir.is_dir():
            raise TurnDetectorError(
                f"the VoxTurn model directory is not at {model_dir} "
                f"({VOXTURN_LICENSE}; weights are never downloaded automatically)"
            )
        factory = make_voxturn_factory(model_dir, min_silence_ms=settings.min_silence_ms)
        if preload:
            try:
                factory()
            except Exception as exc:  # the model's code is the user's own download: it can fail in any way
                raise TurnDetectorError(f"the VoxTurn model in {model_dir} did not load: {type(exc).__name__}: {exc}") from exc
        return factory
    raise ValueError(f"unknown turn detector {settings.detector!r}; expected one of {TURN_DETECTORS}")


def build_segmenter_factory(
    settings: TurnDetectorSettings,
    *,
    preload: bool = True,
    voices_apart: bool = False,
) -> type[Segmenter] | Callable[..., Segmenter]:
    """Return ``Segmenter`` (default silence and hang) or a partial configured with the selected settings.

    When ``voices_apart`` is True, ``hang_ms`` is capped at ``HANG_MS`` (600 ms) so two speakers are never merged into
    one recording before speaker verification.
    """
    hang_ms, _ = turn_patience(settings, 0.0, voices_apart=voices_apart)
    factory = build_turn_detector_factory(settings, preload=preload)
    if factory is None and hang_ms == HANG_MS:
        return Segmenter
    if factory is None:
        return functools.partial(Segmenter, hang_ms=hang_ms)
    return functools.partial(
        Segmenter,
        hang_ms=hang_ms,
        turn_detector_factory=factory,
        eot_threshold=settings.eot_threshold,
    )
