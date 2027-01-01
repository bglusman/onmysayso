"""CLI entry point: ``python -m evals.voice_id run ...``."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from evals.voice_id.bench import (
    DEFAULT_ASNORM_TOP,
    DEFAULT_ENROLL_SECONDS,
    DEFAULT_HOUSEHOLD_SIZE,
    DEFAULT_HOUSEHOLDS,
    DEFAULT_UNENROLLED_FRACTION,
    BenchConfig,
    NormMode,
    format_markdown,
    run_benchmark,
)
from onmysayso_voice.speakerid.embedders import MODELS


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evals.voice_id", description="Benchmark telling voices apart.")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Run the benchmark over a corpus directory.")
    run.add_argument("--root", type=Path, required=True, help="Corpus directory: DIR/<speaker>/**/*.{wav,flac}")
    run.add_argument("--model", action="append", dest="models", choices=MODELS, help="Model to evaluate (repeatable).")
    run.add_argument("--enroll-seconds", type=float, default=DEFAULT_ENROLL_SECONDS)
    run.add_argument("--norm", choices=tuple(m.value for m in NormMode), default=NormMode.NONE.value)
    run.add_argument("--cohort-size", type=int, default=None)
    run.add_argument("--cohort-root", type=Path, default=None, help="Optional separate corpus directory for AS-Norm cohort.")
    run.add_argument("--asnorm-top", type=int, default=DEFAULT_ASNORM_TOP)
    run.add_argument("--unenrolled-fraction", type=float, default=DEFAULT_UNENROLLED_FRACTION)
    run.add_argument("--household-size", type=int, default=DEFAULT_HOUSEHOLD_SIZE)
    run.add_argument("--households", type=int, default=DEFAULT_HOUSEHOLDS)
    run.add_argument("--max-clips-per-speaker", type=int, default=None)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--no-opus", action="store_true", help="Skip the Opus phone-line slice even if ffmpeg/libopus exists.")
    run.add_argument("--out-json", type=Path, default=None)
    run.add_argument("--out-md", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command != "run":
        return 2
    if args.norm == NormMode.NONE.value and (args.cohort_root is not None or args.cohort_size is not None):
        parser.error("--cohort-root and --cohort-size require --norm asnorm")
    config = BenchConfig(
        enroll_seconds=args.enroll_seconds,
        seed=args.seed,
        norm=NormMode(args.norm),
        cohort_size=args.cohort_size,
        cohort_root=args.cohort_root,
        asnorm_top=args.asnorm_top,
        unenrolled_fraction=args.unenrolled_fraction,
        household_size=args.household_size,
        n_households=args.households,
        max_clips_per_speaker=args.max_clips_per_speaker,
        include_opus=not args.no_opus,
        models=tuple(args.models or ("campplus",)),
    )
    report = run_benchmark(args.root, config)
    md = format_markdown(report)
    if args.out_json is not None:
        _atomic_write_text(args.out_json, json.dumps(report, indent=2) + "\n")
    if args.out_md is not None:
        _atomic_write_text(args.out_md, md)
    sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
