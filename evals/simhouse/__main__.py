"""CLI entry point: ``python -m evals.simhouse --skill <name>``."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

from evals.simhouse.report import (
    format_table,
    load_known_failures,
    main_known_limit_with_ref,
    match_known,
    summarize_by_satellite,
    write_failure_reproducer,
)
from evals.simhouse.runner import SceneResult, run_scene
from evals.simhouse.schema import DEFAULT_SCENES_DIR, dump_scene, load_scenes
from evals.simhouse.variations import load_massive_phrasings, vary_scene


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run simulated household whole-conversation scenes.")
    ap.add_argument("--skill", default=None, help="Run only scenes touching this skill.")
    ap.add_argument("--scene", default=None, help="Run only this scene name.")
    ap.add_argument("--satellite", default=None, help="Run only on this satellite.")
    ap.add_argument("--speed", choices=("fast", "full"), default="fast")
    ap.add_argument("--seed", default="20261230", help="Fixed seed integer, or 'random'.")
    ap.add_argument("--variations", type=int, default=0, help="Extra seeded variations per scene.")
    ap.add_argument("--mistake-prob", type=float, default=0.0, help="Probability of applying extra STT mistakes.")
    ap.add_argument("--massive", type=Path, default=None, help="Optional local MASSIVE en-US.jsonl path for variations.")
    ap.add_argument("--config", type=Path, default=None, help="TOML config for --speed full.")
    ap.add_argument("--scenes-dir", type=Path, default=DEFAULT_SCENES_DIR)
    ap.add_argument("--dump-failures", type=Path, default=None, help="Write failing variations as YAML files here.")
    ap.add_argument("--json", type=Path, dest="json_out", default=None, help="Optional JSON report path.")
    ap.add_argument("--print-repro", action="store_true", help="Print failing scene YAML inline.")
    ap.add_argument("--verbose", action="store_true", help="Show core and voice-loop logs.")
    args = ap.parse_args(argv)

    seed = random.SystemRandom().randint(1, 2**31 - 1) if args.seed == "random" else int(args.seed)
    scenes = load_scenes(args.scenes_dir, skill=args.skill, scene=args.scene)
    if not scenes:
        print(f"No scenes matched (skill={args.skill!r}, scene={args.scene!r}).", file=sys.stderr)
        return 1

    massive = load_massive_phrasings(args.massive) if args.massive else {}
    run_list = list(scenes)
    if args.variations > 0:
        for sc in scenes:
            for i in range(1, args.variations + 1):
                run_list.append(vary_scene(sc, seed, variant_index=i, massive_phrasings=massive))

    limit, known = load_known_failures()
    main_limit, main_ref = main_known_limit_with_ref()
    known_by_key = {(k.scene, k.satellite): k for k in known}
    results: list[SceneResult] = []
    t0 = time.monotonic()

    env = dict(os.environ)
    for sc in run_list:
        sats = (args.satellite,) if args.satellite else sc.satellites
        for sat in sats:
            res = run_scene(
                sc,
                sat,
                speed=args.speed,
                seed=seed,
                mistake_prob=args.mistake_prob,
                config_path=args.config,
                environ=env,
            )
            results.append(res)

    elapsed = time.monotonic() - t0
    title = f"simhouse ({args.speed}, seed={seed}, skill={args.skill or 'all'}, {elapsed:.2f}s)"
    print(format_table(results, known, title=title))

    unexpected = 0
    if len(known) > limit:
        print(f"  [FAIL] known_failures.toml has {len(known)} entries > max_known_failures={limit}")
        unexpected += 1
    if main_limit is None or main_ref is None:
        print(
            f"  [WARN] Neither 'origin/main' nor 'main' is available; max_known_failures={limit} "
            "was NOT compared against a base branch!",
            file=sys.stderr,
        )
    elif limit > main_limit:
        print(f"  [FAIL] max_known_failures={limit} grew past {main_ref}'s limit={main_limit}")
        unexpected += 1

    skipped = 0
    for res in results:
        base_name = res.scene.name.split("__var", 1)[0]
        if res.skipped:
            skipped += 1
            print(f"  [SKIP] {res.scene.name} @ {res.satellite}: {res.skip_reason}")
            continue
        if res.ok:
            if (base_name, res.satellite) in known_by_key and args.speed == "fast":
                unexpected += 1
                print(
                    f"  [REPAIRED] {res.scene.name} @ {res.satellite}: pinned known failure now passes — "
                    "remove it from known_failures.toml and lower max_known_failures"
                )
            continue
        kf = match_known(res, known)
        tag = "KNOWN" if kf is not None else ("CRASH" if res.error else "FAIL")
        if kf is None:
            unexpected += 1
        detail = res.error or "; ".join(f"{c.kind}: {c.detail}" for c in res.failed_checks)
        print(f"  [{tag}] {res.scene.name} @ {res.satellite}: {detail}")
        write_failure_reproducer(res, args.dump_failures)
        if args.print_repro and kf is None:
            print("--- reproducer YAML ---")
            print(dump_scene(res.scene))
            print("--- end reproducer ---")

    if args.speed == "full" and skipped > 0:
        print(f"  [REFUSED] full mode could not run {skipped} scene(s) with real models/servers.")
        unexpected += 1

    if args.json_out is not None:
        payload = {
            "speed": args.speed,
            "seed": seed,
            "skill": args.skill,
            "elapsed_s": round(elapsed, 3),
            "summary": summarize_by_satellite(results, known),
            "results": [
                {
                    "scene": r.scene.name,
                    "satellite": r.satellite,
                    "ok": r.ok,
                    "skipped": r.skipped,
                    "skip_reason": r.skip_reason,
                    "bucket": r.bucket,
                    "known": match_known(r, known) is not None if not r.ok and not r.skipped else False,
                    "elapsed_s": round(r.elapsed_s, 3),
                    "first_sound_s": r.first_sound_s,
                    "error": r.error,
                    "checks": [{"kind": c.kind, "ok": c.ok, "bucket": c.bucket, "detail": c.detail} for c in r.results],
                }
                for r in results
            ],
        }
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return 1 if unexpected else 0


if __name__ == "__main__":
    if "--verbose" not in sys.argv:  # only as a program: inside a test run it would silence every test that comes after
        logging.basicConfig(level=logging.CRITICAL)
    raise SystemExit(main())
