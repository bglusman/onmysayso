"""Offline turn-detector evaluation over a local folder of labelled WAV files.

Compares ``silence_hang`` and opt-in ``voxturn`` (CC BY-NC 4.0, non-commercial use only; local
weights directory required, never downloaded) through ``onmysayso_voice.turn_detector.evaluate_detector``
so both detectors run through the exact live ``Segmenter`` framing and end-of-turn path.

Supported folder layouts (inside ``--data-dir``):
1. ``labels.jsonl`` manifest with one JSON object per line:
   ``{"file": "rel/path.wav", "end_of_turn": true, "backchannel": null, "interrupt": null}``
2. Subfolders ``eot/*.wav`` (``end_of_turn=True``) and ``hold/*.wav`` (``end_of_turn=False``).

Privacy: clip file names, audio samples, and transcripts are never printed or written in reports.

Example on a GPU machine:
    uv run python -m evals.audio_loop.turn_eval --data-dir /path/to/clips \\
        --detectors silence voxturn --voxturn-model-dir /path/to/voxturn --voxturn-device cuda
"""

from __future__ import annotations

import argparse
import array
import json
import math
import sys
import wave
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from onmysayso_voice.transport.segment import VoiceActivity
from onmysayso_voice.transport.types import SAMPLE_RATE
from onmysayso_voice.turn_detector import EvalReport, SilenceHangDetector, TurnExample, evaluate_detector
from onmysayso_voice.voxturn import (
    VOXTURN_DEFAULT_EOT_THRESHOLD,
    VOXTURN_DEFAULT_REQUERY_MS,
    VOXTURN_LICENSE,
    VoxTurnModel,
    make_voxturn_factory,
)

MANIFEST_NAME = "labels.jsonl"
CHOICES = ("silence", "voxturn")


def _check_optional_bool(value: Any, field: str) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be a boolean or null")
    return value


def _clamp_samples(values: Sequence[float]) -> tuple[float, ...]:
    out: list[float] = []
    for x in values:
        v = float(x)
        if not math.isfinite(v):
            raise ValueError("audio file contains non-finite samples")
        out.append(max(-1.0, min(1.0, v)))
    return tuple(out)


def load_wav_16k_mono(path: Path) -> tuple[float, ...]:
    """Read a WAV file as normalized mono float samples in ``[-1, 1]`` at 16 kHz.

    Uses stdlib ``wave`` for 16 kHz mono signed 16-bit PCM WAVs and falls back lazily to
    ``soundfile`` + ``soxr`` for other sample rates, channel counts, or bit depths.
    """
    if not path.is_file():
        raise ValueError("could not read audio file")
    try:
        with wave.open(str(path), "rb") as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (SAMPLE_RATE, 1, 2):
                raw = w.readframes(w.getnframes())
                pcm = array.array("h")
                pcm.frombytes(raw[: len(raw) // 2 * 2])
                if sys.byteorder != "little":
                    pcm.byteswap()
                return tuple(max(-1.0, min(1.0, s / 32768.0)) for s in pcm)
    except (wave.Error, EOFError):
        pass
    except OSError:
        raise ValueError("could not read audio file") from None

    import numpy as np
    import soundfile as sf

    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        raise ValueError("could not decode audio file") from None
    except OSError:
        raise ValueError("could not read audio file") from None
    mono = np.mean(audio, axis=1)
    if sr != SAMPLE_RATE:
        import soxr

        mono = soxr.resample(mono, sr, SAMPLE_RATE).astype(np.float32)
    return _clamp_samples(mono.tolist())


def _safe_child_path(root: Path, rel: str) -> Path:
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError("manifest entry 'file' must be a non-empty relative path")
    candidate = Path(rel)
    if candidate.is_absolute():
        raise ValueError("manifest entry 'file' must be relative to data_dir")
    resolved_root = root.resolve()
    resolved = (resolved_root / candidate).resolve()
    if not resolved.is_relative_to(resolved_root):
        raise ValueError("manifest entry 'file' escapes data_dir")
    if not resolved.is_file():
        raise FileNotFoundError("manifest entry references a missing audio file")
    return resolved


def load_examples(data_dir: Path) -> list[TurnExample]:
    """Load labelled WAV clips from ``data_dir`` using pseudonymous IDs (no file names exposed)."""
    root = data_dir.expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"data_dir {root} does not exist or is not a directory")

    manifest = root / MANIFEST_NAME
    examples: list[TurnExample] = []
    if manifest.is_file():
        if not manifest.resolve().is_relative_to(root.resolve()):
            raise ValueError("manifest escapes data_dir")
        for idx, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                entry = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{MANIFEST_NAME} line {idx}: invalid JSON") from exc
            if not isinstance(entry, dict) or not isinstance(entry.get("end_of_turn"), bool):
                raise ValueError(f"{MANIFEST_NAME} line {idx}: requires boolean 'end_of_turn'")
            wav_path = _safe_child_path(root, entry.get("file", ""))
            examples.append(
                TurnExample(
                    id=f"clip_{len(examples) + 1:05d}",
                    pcm=load_wav_16k_mono(wav_path),
                    sample_rate_hz=SAMPLE_RATE,
                    end_of_turn=entry["end_of_turn"],
                    backchannel=_check_optional_bool(entry.get("backchannel"), "backchannel"),
                    interrupt=_check_optional_bool(entry.get("interrupt"), "interrupt"),
                )
            )
    else:
        resolved_root = root.resolve()
        for label_dir, eot_label in (("eot", True), ("hold", False)):
            folder = root / label_dir
            if not folder.is_dir():
                continue
            for wav_path in sorted(folder.glob("*.wav")):
                resolved = wav_path.resolve()
                if not resolved.is_relative_to(resolved_root):
                    raise ValueError("audio file escapes data_dir")
                if not wav_path.is_file():
                    continue
                examples.append(
                    TurnExample(
                        id=f"clip_{len(examples) + 1:05d}",
                        pcm=load_wav_16k_mono(resolved),
                        sample_rate_hz=SAMPLE_RATE,
                        end_of_turn=eot_label,
                    )
                )

    if not examples:
        raise ValueError(
            f"no labelled WAV clips found in {root} (expected {MANIFEST_NAME} or eot/ + hold/ subfolders)"
        )
    return examples


def _make_silero_vad_factory(model_path: Path) -> Callable[[], VoiceActivity]:
    resolved = model_path.expanduser()
    if not resolved.is_file():
        raise FileNotFoundError(f"Silero VAD model not found at {resolved}")

    def _factory() -> VoiceActivity:
        import numpy as np

        from onmysayso_voice.wakeword import StreamVad

        vad = StreamVad(model=resolved)

        class _SileroVad:
            def is_speech(self, frame: bytes) -> bool:
                return vad.feed(np.frombuffer(frame[: len(frame) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0)

        return _SileroVad()

    return _factory


def run_eval(
    examples: Sequence[TurnExample],
    detectors: Sequence[str],
    *,
    hang_ms: int = 600,
    min_ms: int = 240,
    max_s: float = 15.0,
    eot_threshold: float = 0.5,
    voxturn_eot_threshold: float = VOXTURN_DEFAULT_EOT_THRESHOLD,
    voxturn_model_dir: Path | None = None,
    voxturn_device: str | None = None,
    voxturn_requery_ms: int = VOXTURN_DEFAULT_REQUERY_MS,
    voxturn_model: VoxTurnModel | None = None,
    vad_factory: Callable[[], VoiceActivity] | None = None,
) -> list[EvalReport]:
    """Run ``evaluate_detector`` for each requested detector and return their reports."""
    if not detectors:
        raise ValueError("detectors must not be empty")
    for label, val in (("eot_threshold", eot_threshold), ("voxturn_eot_threshold", voxturn_eot_threshold)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not (0.0 < float(val) <= 1.0):
            raise ValueError(f"{label} must be a finite number in (0, 1], got {val!r}")
    if isinstance(hang_ms, bool) or hang_ms < 0:
        raise ValueError(f"hang_ms must be a non-negative int, got {hang_ms!r}")
    if isinstance(min_ms, bool) or min_ms < 0:
        raise ValueError(f"min_ms must be a non-negative int, got {min_ms!r}")
    if isinstance(max_s, bool) or not isinstance(max_s, (int, float)) or not math.isfinite(max_s) or float(max_s) <= 0.0:
        raise ValueError(f"max_s must be a positive finite number, got {max_s!r}")
    reports: list[EvalReport] = []
    for name in detectors:
        if name == "silence":
            reports.append(
                evaluate_detector(
                    lambda: SilenceHangDetector(hang_ms=hang_ms),
                    examples,
                    vad_factory=vad_factory,
                    hang_ms=hang_ms,
                    min_ms=min_ms,
                    max_s=max_s,
                    eot_threshold=eot_threshold,
                )
            )
        elif name == "voxturn":
            factory = make_voxturn_factory(
                voxturn_model_dir,
                device=voxturn_device,
                model=voxturn_model,
                requery_ms=voxturn_requery_ms,
            )
            reports.append(
                evaluate_detector(
                    factory,
                    examples,
                    vad_factory=vad_factory,
                    hang_ms=hang_ms,
                    min_ms=min_ms,
                    max_s=max_s,
                    eot_threshold=voxturn_eot_threshold,
                )
            )
        else:
            raise ValueError(f"unknown detector {name!r}; expected one of {CHOICES}")
    return reports


def format_reports(reports: Sequence[EvalReport]) -> str:
    header = f"{'detector':<14} {'n':>5} {'eot_acc':>8} {'false_cut':>10} {'miss_eot':>9} {'p50_ms':>8} {'p95_ms':>8} {'max_ms':>8}"
    lines = [header, "-" * len(header)]
    for r in reports:
        lines.append(
            f"{r.detector:<14} {r.total:>5d} {r.eot_accuracy:>8.3f} {r.false_cutoff_rate:>10.3f} "
            f"{r.missed_eot_rate:>9.3f} {r.p50_ms:>8.2f} {r.p95_ms:>8.2f} {r.max_ms:>8.2f}"
        )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m evals.audio_loop.turn_eval",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--data-dir", required=True, type=Path, help="folder with labels.jsonl or eot/ + hold/ wav files")
    ap.add_argument(
        "--detectors",
        nargs="+",
        choices=CHOICES,
        default=["silence"],
        help=f"detectors to score (voxturn weights & code are {VOXTURN_LICENSE})",
    )
    ap.add_argument("--hang-ms", type=int, default=600, help="Segmenter silence hang_ms (default: 600)")
    ap.add_argument("--min-ms", type=int, default=240, help="Segmenter min_ms (default: 240)")
    ap.add_argument("--max-s", type=float, default=15.0, help="Segmenter max_s (default: 15.0)")
    ap.add_argument("--eot-threshold", type=float, default=0.5, help="EOT threshold for silence detector (default: 0.5)")
    ap.add_argument(
        "--voxturn-model-dir",
        type=Path,
        default=None,
        help=f"local directory with VoxTurn weights and code ({VOXTURN_LICENSE}; never downloaded)",
    )
    ap.add_argument("--voxturn-device", default=None, help="optional device passed to VoxTurn.from_pretrained (e.g. cuda, cpu)")
    ap.add_argument(
        "--voxturn-eot-threshold",
        type=float,
        default=VOXTURN_DEFAULT_EOT_THRESHOLD,
        help=f"EOT threshold for VoxTurn (default: {VOXTURN_DEFAULT_EOT_THRESHOLD})",
    )
    ap.add_argument(
        "--voxturn-requery-ms",
        type=int,
        default=VOXTURN_DEFAULT_REQUERY_MS,
        help=f"minimum silence ms between VoxTurn re-queries (default: {VOXTURN_DEFAULT_REQUERY_MS})",
    )
    ap.add_argument(
        "--silero-vad-model",
        type=Path,
        default=None,
        help="optional local path to silero_vad.onnx (defaults to EnergyVad)",
    )
    ap.add_argument("--output", type=Path, default=None, help="optional path to write aggregate JSON report")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if "voxturn" in args.detectors and args.voxturn_model_dir is None:
        print(
            f"error: --detectors voxturn ({VOXTURN_LICENSE}) requires --voxturn-model-dir pointing to local weights and code",
            file=sys.stderr,
        )
        return 2
    try:
        examples = load_examples(args.data_dir)
        vad_factory = _make_silero_vad_factory(args.silero_vad_model) if args.silero_vad_model is not None else None
        if "voxturn" in args.detectors:
            print(f"note: voxturn weights and code are licensed under {VOXTURN_LICENSE}.")
        reports = run_eval(
            examples,
            args.detectors,
            hang_ms=args.hang_ms,
            min_ms=args.min_ms,
            max_s=args.max_s,
            eot_threshold=args.eot_threshold,
            voxturn_eot_threshold=args.voxturn_eot_threshold,
            voxturn_model_dir=args.voxturn_model_dir,
            voxturn_device=args.voxturn_device,
            voxturn_requery_ms=args.voxturn_requery_ms,
            vad_factory=vad_factory,
        )
    except (AttributeError, ImportError, OSError, RuntimeError, SyntaxError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(format_reports(reports))
    if args.output is not None:
        payload = {
            "clips": len(examples),
            "vad": "silero" if args.silero_vad_model is not None else "energy",
            "licenses": {"voxturn": VOXTURN_LICENSE} if "voxturn" in args.detectors else {},
            "reports": [asdict(r) for r in reports],
        }
        try:
            args.output.expanduser().write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
