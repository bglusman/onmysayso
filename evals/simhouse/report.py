"""Known-failure ratchet loader, summary table formatter, and reproducer YAML dumper."""

from __future__ import annotations

import subprocess
import tomllib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evals.simhouse.checks import ASKED_BACK, CLAIMED_FALSELY, RIGHT, TOO_SLOW, WRONG
from evals.simhouse.runner import SceneResult
from evals.simhouse.schema import CHECK_SPECS, dump_scene

DEFAULT_KNOWN_PATH = Path(__file__).resolve().parent / "known_failures.toml"


@dataclass(frozen=True)
class KnownFailure:
    scene: str
    satellite: str
    check: str
    reason: str


def load_known_failures(path: Path = DEFAULT_KNOWN_PATH) -> tuple[int, list[KnownFailure]]:
    if not path.is_file():
        return 0, []
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    limit = int(raw.get("max_known_failures", 0))
    items: list[KnownFailure] = []
    for i, x in enumerate(raw.get("failure") or ()):
        check = str(x.get("check", "")).strip()
        if not check:
            raise ValueError(f"known_failures.toml failure[{i}]: 'check' is required (never match any failure)")
        if check not in CHECK_SPECS:
            raise ValueError(f"known_failures.toml failure[{i}]: unknown check {check!r}")
        items.append(
            KnownFailure(
                scene=str(x["scene"]),
                satellite=str(x["satellite"]),
                check=check,
                reason=str(x["reason"]),
            )
        )
    return limit, items


def main_known_limit_with_ref(repo_root: Path | None = None) -> tuple[int | None, str | None]:
    """Read ``max_known_failures`` from ``origin/main`` or ``main`` via git.

    Checks both refs and returns the strictest (lowest) limit found together with
    the ref label, or ``(None, None)`` when neither ref exists.
    """
    root = repo_root or Path(__file__).resolve().parents[2]
    found: list[tuple[int, str]] = []
    for ref in ("origin/main", "main"):
        try:
            proc = subprocess.run(
                ["git", "show", "--no-ext-diff", f"{ref}:evals/simhouse/known_failures.toml"],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode != 0 or not proc.stdout.strip():
            continue
        try:
            raw = tomllib.loads(proc.stdout)
        except tomllib.TOMLDecodeError:
            continue
        if "max_known_failures" in raw:
            found.append((int(raw["max_known_failures"]), ref))
    if not found:
        return None, None
    found.sort(key=lambda pair: pair[0])
    return found[0]


def main_known_limit(repo_root: Path | None = None) -> int | None:
    """Read ``max_known_failures`` from ``origin/main`` or ``main`` via git, if available."""
    limit, _ref = main_known_limit_with_ref(repo_root)
    return limit


def match_known(result: SceneResult, known: list[KnownFailure]) -> KnownFailure | None:
    """Match a result against a pinned known failure.

    A crash (``result.error``) is NEVER a known failure: it must always turn the run red.
    """
    if result.error:
        return None
    base_name = result.scene.name.split("__var", 1)[0]
    failed_kinds = {r.kind for r in result.failed_checks}
    for kf in known:
        if kf.scene == base_name and kf.satellite == result.satellite and kf.check in failed_kinds:
            return kf
    return None


def summarize_by_satellite(results: list[SceneResult], known: list[KnownFailure]) -> list[dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            RIGHT: 0,
            ASKED_BACK: 0,
            WRONG: 0,
            CLAIMED_FALSELY: 0,
            TOO_SLOW: 0,
            "known": 0,
            "skipped": 0,
            "repaired": 0,
            "crashed": 0,
        }
    )
    known_keys = {(k.scene, k.satellite) for k in known}
    for res in results:
        slot = rows[res.satellite]
        if res.skipped:
            slot["skipped"] += 1
            continue
        if res.error:
            slot["crashed"] += 1
            slot[WRONG] += 1
            continue
        base_name = res.scene.name.split("__var", 1)[0]
        if res.ok:
            slot[RIGHT] += 1
            if (base_name, res.satellite) in known_keys:
                slot["repaired"] += 1
            continue
        if match_known(res, known) is not None:
            slot["known"] += 1
        slot[res.bucket] += 1
    return [{"satellite": sat, **rows[sat]} for sat in sorted(rows)]


def format_table(results: list[SceneResult], known: list[KnownFailure], *, title: str = "") -> str:
    rows = summarize_by_satellite(results, known)
    lines: list[str] = []
    if title:
        lines.append(title)
    header = f"{'satellite':<14} {'right':>6} {'asked':>6} {'wrong':>6} {'false':>6} {'slow':>6} {'known':>6} {'crash':>6} {'skip':>6}"
    lines.append(header)
    lines.append("-" * len(header))
    totals = {k: 0 for k in (RIGHT, ASKED_BACK, WRONG, CLAIMED_FALSELY, TOO_SLOW, "known", "crashed", "skipped")}
    for r in rows:
        for k in totals:
            totals[k] += int(r[k])
        lines.append(
            f"{r['satellite']:<14} {r[RIGHT]:>6} {r[ASKED_BACK]:>6} {r[WRONG]:>6} "
            f"{r[CLAIMED_FALSELY]:>6} {r[TOO_SLOW]:>6} {r['known']:>6} {r['crashed']:>6} {r['skipped']:>6}"
        )
    lines.append("-" * len(header))
    lines.append(
        f"{'TOTAL':<14} {totals[RIGHT]:>6} {totals[ASKED_BACK]:>6} {totals[WRONG]:>6} "
        f"{totals[CLAIMED_FALSELY]:>6} {totals[TOO_SLOW]:>6} {totals['known']:>6} {totals['crashed']:>6} {totals['skipped']:>6}"
    )
    return "\n".join(lines)


def write_failure_reproducer(result: SceneResult, out_dir: Path | None = None) -> Path | None:
    if out_dir is None:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"fail_{result.scene.name}_{result.satellite}.yaml"
    header = f"# Reproducer for failure on {result.satellite}\n"
    if result.error:
        header += f"# error: {result.error}\n"
    for fc in result.failed_checks:
        header += f"# failed {fc.kind} ({fc.bucket}): {fc.detail}\n"
    path.write_text(header + dump_scene(result.scene), encoding="utf-8")
    return path
