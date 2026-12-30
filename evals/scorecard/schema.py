"""Schema and strict validation for scorecard result files."""

from __future__ import annotations

import datetime as dt
import json
import math
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from checks import privacy_scan as ps

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = Path("docs/eval/scorecard")
BASELINE_DATE = "2026-12-29"
MAX_TEXT_LEN = 300

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_FILE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})-([a-z0-9_]+)\.json$")
_METHOD_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*-v[0-9]+$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
_HASH_RE = re.compile(r"^[0-9a-f]{12,64}$")
_ISSUE_RE = re.compile(r"^#[0-9]+$")
_CMD_PREFIXES = ("python -m evals.", "python -m pytest ", "./scripts/", "pytest ")
_SHELL_BAD_RE = re.compile(r"[;&|`$<>'\"\r\n]|\$\(")
_QUOTE_RE = re.compile(r"['\"`\u2018\u2019\u201c\u201d]")
_ABS_PATH_RE = re.compile(r"(?:^|[\s(=])(?:/[A-Za-z0-9._-]+|~/[A-Za-z0-9._-]+|[A-Za-z]:\\)")
_STREET_RE = re.compile(r"\b\d+\s+(?:[A-Za-z]+\s+){0,2}(?:street|st|avenue|ave|road|rd|boulevard|blvd|lane|ln|drive|dr|court|ct|way|place|pl|parkway|pkwy|circle|cir|terrace|ter)\b\.?", re.I)
_ADDR_RE = re.compile(r"https?://|\b[\w.+-]+@[\w-]+\.[\w.-]+|\b\d{1,3}(?:\.\d{1,3}){3}\b", re.I)
_SLUG_SPLIT_RE = re.compile(r"[-_]+")
_MULTI_SENTENCE_RE = re.compile(r"[.!?]\s+\S")
_REQUIRED = frozenset({"metric", "value", "unit", "better", "n", "method", "limits", "source", "commit", "date"})
_ALLOWED = _REQUIRED | frozenset({"stage", "cases_hash", "parts"})
_SCENE_PARTS = frozenset({"scenarios", "variants", "variants_xfail", "variants_skipped", "variants_failed"})
HH_BUCKETS = ("solo", "couple", "family", "guest")
PERSON_BUCKETS = ("adult", "child", "unknown")
_ALL_BUCKETS = HH_BUCKETS + PERSON_BUCKETS
_BUCKET_PAIRS = tuple((b, f"{b}_passed", f"{b}_total") for b in _ALL_BUCKETS)


def _bucket_part_names(buckets: tuple[str, ...]) -> frozenset[str]:
    return frozenset(f"{b}_{s}" for b in buckets for s in ("passed", "total"))


_RATE_COUNT_PAIRS: dict[tuple[str, str | None], tuple[str, str]] = {
    ("routing_accuracy", None): ("skill_hits", "skill_cases"),
    ("false_refusal_rate", None): ("false_refusals", "cases"),
    ("hosted_only_share", None): ("tasks_passed", "tasks_total"),
    ("missed_request_rate", "addressed_ignored"): ("addressed_ignored_count", "addressed_total"),
    ("missed_request_rate", "missed_wake"): ("missed_wake_count", "missed_wake_clips"),
    ("missed_request_rate", "cut_off"): ("cut_off_count", "cut_off_total"),
}
Better = Literal["lower", "higher"]
Kind = Literal["rate", "per_hour", "continuous"]


class ScorecardError(ValueError):
    """Raised when a scorecard result file is invalid or unsafe."""


@dataclass(frozen=True)
class MetricSpec:
    id: str
    label: str
    unit: str
    better: Better
    kind: Kind
    parts: frozenset[str]
    stages: tuple[str, ...]
    how_to_measure: str


METRIC_SPECS: tuple[MetricSpec, ...] = (
    MetricSpec("first_audio_s", "Time to first audio", "s", "lower", "continuous", frozenset({"ci_low", "ci_high", "p95", "living_bedroom_s", "office_s", "living_bedroom_n", "office_n", "turns_approx"}), (), "add median, n, ci_low, ci_high"),
    MetricSpec("false_wake_per_hour", "False wakes", "per_hour", "lower", "per_hour", frozenset({"wake_wakes", "wake_s", "addressed_caught", "addressed_total", "addressed_cutoff"}), ("wake_stage",), "add wake-stage rate from room recordings"),
    MetricSpec("missed_request_rate", "Missed requests", "rate", "lower", "rate", frozenset({"missed_wake_clips", "missed_wake_count", "cut_off_count", "cut_off_total", "addressed_ignored_count", "addressed_total", "addressed_cutoff", "synthetic_noise_clips"}), ("missed_wake", "cut_off", "addressed_ignored"), "add one named stage rate"),
    MetricSpec("routing_accuracy", "Routing accuracy", "rate", "higher", "rate", frozenset({"requests_per_model", "latency_s", "ci_low", "ci_high", "cases", "correct", "own_cases", "skill_cases", "skill_hits", "none_cases", "wrong_starts", "misses", "stale"}), (), "python -m evals.scorecard produce --only routing_accuracy"),
    MetricSpec("false_refusal_rate", "False refusals", "rate", "lower", "rate", frozenset({"false_refusals", "cases", "skipped", "xfailed"}), (), "python -m evals.scorecard produce --only false_refusal_rate"),
    MetricSpec("task_completion", "Task completion", "rate", "higher", "rate", _SCENE_PARTS | _bucket_part_names(HH_BUCKETS), (), "python -m evals.scorecard produce --only task_completion"),
    MetricSpec("conversation_survives", "Conversation survives", "rate", "higher", "rate", _SCENE_PARTS | _bucket_part_names(PERSON_BUCKETS), (), "python -m evals.scorecard produce --only conversation_survives"),
    MetricSpec("hosted_only_share", "Hosted-only share", "rate", "higher", "rate", frozenset({"tasks_passed", "tasks_total"}) | _bucket_part_names(HH_BUCKETS), (), "add result with zero local models"),
)
METRICS: dict[str, MetricSpec] = {s.id: s for s in METRIC_SPECS}
METRIC_ORDER: tuple[str, ...] = tuple(s.id for s in METRIC_SPECS)


@dataclass(frozen=True)
class Result:
    metric: str
    value: float | None
    unit: str
    better: Better
    n: float
    method: str
    limits: str
    source: str
    commit: str
    date: str
    stage: str | None = None
    cases_hash: str | None = None
    parts: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if k in _REQUIRED or v is not None}


def _is_num(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))


def _text(raw: Any, field: str, where: str) -> str:
    if not isinstance(raw, str):
        raise ScorecardError(f"{where}: field '{field}' must be a string")
    if len(raw) > MAX_TEXT_LEN:
        raise ScorecardError(f"{where}: field '{field}' exceeds {MAX_TEXT_LEN} characters ({len(raw)})")
    if not (s := raw.strip()):
        raise ScorecardError(f"{where}: field '{field}' must not be empty")
    return s


def _check_privacy(text: str, field: str, where: str) -> None:
    for rx, label in ((_QUOTE_RE, "quotation marks"), (_ABS_PATH_RE, "absolute paths"), (_STREET_RE, "street addresses"), (_ADDR_RE, "URLs, emails, or IP addresses")):
        if rx.search(text):
            raise ScorecardError(f"{where}: field '{field}' must not contain {label}")
    name_rx, al = ps.name_regex(ps.load_names()), ps.load_allowlist()
    for view in (text, _SLUG_SPLIT_RE.sub(" ", text)):
        for hit in ps.scan_line(field, 1, view, name_rx, al):
            raise ScorecardError(f"{where}: privacy_scan flagged {hit.kind} in '{field}'")


def _check_source(raw: Any, where: str, repo_root: Path | None) -> str:
    source = _text(raw, "source", where)
    if _ISSUE_RE.fullmatch(source):
        return source
    if source.startswith(_CMD_PREFIXES):
        if _SHELL_BAD_RE.search(source) or _ABS_PATH_RE.search(source) or any(t == ".." or t.startswith("../") or "/../" in t for t in source.split()):
            raise ScorecardError(f"{where}: field 'source' command has disallowed syntax")
        _check_privacy(source, "source", where)
        return source
    if any(c.isspace() for c in source) or _QUOTE_RE.search(source) or _ABS_PATH_RE.search(source):
        raise ScorecardError(f"{where}: field 'source' must be a repo path, repo command, or #1")
    rel = source.split("::", 1)[0]
    p = Path(rel)
    if not rel or p.is_absolute() or ".." in p.parts:
        raise ScorecardError(f"{where}: field 'source' path must stay inside the repository")
    if repo_root is not None and not (repo_root / p).exists():
        raise ScorecardError(f"{where}: field 'source' path does not exist in repo: {rel}")
    _check_privacy(source, "source", where)
    return source


def commit_exists(sha: str, repo_root: Path = REPO_ROOT) -> bool:
    if not _COMMIT_RE.fullmatch(sha):
        return False
    proc = subprocess.run(["git", "cat-file", "-t", sha], cwd=repo_root, capture_output=True, text=True, timeout=5, check=False)
    return proc.returncode == 0 and proc.stdout.strip() == "commit"


def _check_commit(raw: Any, where: str, repo_root: Path | None, *, require_commit: bool = True) -> str:
    sha = _text(raw, "commit", where)
    if not _COMMIT_RE.fullmatch(sha):
        raise ScorecardError(f"{where}: field 'commit' must be a hex commit hash, got {sha!r}")
    if repo_root is not None and require_commit and not commit_exists(sha, repo_root):
        raise ScorecardError(f"{where}: commit {sha} does not exist in git")
    return sha


def _check_count_pair(parts: dict[str, float], num_key: str, den_key: str, where: str) -> tuple[float, float]:
    num, den = parts[num_key], parts[den_key]
    if not float(num).is_integer() or not float(den).is_integer():
        raise ScorecardError(f"{where}: {num_key} and {den_key} must be whole numbers")
    if num < 0 or den < 0 or num > den:
        raise ScorecardError(f"{where}: {num_key} ({num:g}) must be between 0 and {den_key} ({den:g})")
    return num, den


def _check_parts(raw: Any, spec: MetricSpec, value: float | None, n: float, stage: str | None, where: str) -> dict[str, float]:
    if not isinstance(raw, dict):
        raise ScorecardError(f"{where}: field 'parts' must be an object mapping names to numbers")
    parts: dict[str, float] = {}
    for k, v in raw.items():
        key = _text(k, "parts key", where)
        if key not in spec.parts:
            raise ScorecardError(f"{where}: unknown part {key!r} for metric {spec.id!r}")
        if not _is_num(v):
            raise ScorecardError(f"{where}: part {key!r} must be a finite number")
        parts[key] = float(v) if not isinstance(v, int) else v
    if ("ci_low" in parts) != ("ci_high" in parts):
        raise ScorecardError(f"{where}: ci_low and ci_high must be provided together")
    if "ci_low" in parts and (parts["ci_low"] < 0 or parts["ci_low"] > parts["ci_high"] or (value is not None and not (parts["ci_low"] <= value <= parts["ci_high"]))):
        raise ScorecardError(f"{where}: invalid interval [{parts['ci_low']}, {parts['ci_high']}] for value {value}")
    for _, pk, tk in _BUCKET_PAIRS:
        if (pk in parts) != (tk in parts):
            raise ScorecardError(f"{where}: {pk} and {tk} must be provided together")
        if pk in parts:
            _check_count_pair(parts, pk, tk, where)
    if (pair := _RATE_COUNT_PAIRS.get((spec.id, stage))) is not None and pair[0] in parts and pair[1] in parts:
        num, den = _check_count_pair(parts, pair[0], pair[1], where)
        if value is not None:
            if den <= 0:
                raise ScorecardError(f"{where}: {pair[1]} must be > 0 for a measured rate")
            if n != den:
                raise ScorecardError(f"{where}: n ({n:g}) must be the number of cases counted, {pair[1]} ({den:g})")
            expected = num / den
            if not math.isclose(value, expected, rel_tol=0.0, abs_tol=5e-4):
                raise ScorecardError(f"{where}: rate {value:g} does not match {pair[0]}/{pair[1]} ({num:g}/{den:g} = {expected:.4g})")
    return parts


def validate_result(data: Any, *, source_name: str = "<result>", repo_root: Path | None = REPO_ROOT, require_commit: bool = True) -> Result:
    if not isinstance(data, dict):
        raise ScorecardError(f"{source_name}: result must be a JSON object")
    if missing := sorted(_REQUIRED - set(data)):
        raise ScorecardError(f"{source_name}: missing required field(s): {', '.join(missing)}")
    if extra := sorted(set(data) - _ALLOWED):
        raise ScorecardError(f"{source_name}: unknown field(s): {', '.join(extra)}")
    spec = METRICS.get(metric := _text(data["metric"], "metric", source_name))
    if spec is None:
        raise ScorecardError(f"{source_name}: unknown metric {metric!r}")
    if (better := _text(data["better"], "better", source_name)) != spec.better:
        raise ScorecardError(f"{source_name}: metric {metric!r} expects better={spec.better!r}, got {better!r}")
    if (unit := _text(data["unit"], "unit", source_name)) != spec.unit:
        raise ScorecardError(f"{source_name}: metric {metric!r} expects unit={spec.unit!r}, got {unit!r}")
    if not _is_num(raw_n := data["n"]) or float(raw_n) < 0:
        raise ScorecardError(f"{source_name}: field 'n' must be a non-negative finite number")
    n: float = int(raw_n) if isinstance(raw_n, int) else float(raw_n)
    raw_val = data["value"]
    if raw_val is None:
        value: float | None = None
    elif _is_num(raw_val):
        value = float(raw_val)
        if value < 0 or (spec.kind == "rate" and value > 1.0):
            raise ScorecardError(f"{source_name}: value {value!r} out of range for {metric!r}")
        if n <= 0:
            raise ScorecardError(f"{source_name}: measured value requires n > 0")
    else:
        raise ScorecardError(f"{source_name}: field 'value' must be a finite number or null")
    method = _text(data["method"], "method", source_name)
    _check_privacy(method, "method", source_name)
    if not _METHOD_RE.fullmatch(method):
        raise ScorecardError(f"{source_name}: field 'method' must match <id>-v<number>, got {method!r}")
    stage: str | None = None
    if data.get("stage") is not None:
        if (stage := _text(data["stage"], "stage", source_name)) not in spec.stages:
            raise ScorecardError(f"{source_name}: unknown stage {stage!r} for metric {metric!r}")
    elif spec.stages and value is not None:
        raise ScorecardError(f"{source_name}: measured {metric!r} must name its single stage ({', '.join(spec.stages)})")
    cases_hash = _text(data["cases_hash"], "cases_hash", source_name) if data.get("cases_hash") is not None else None
    if cases_hash is not None and not _HASH_RE.fullmatch(cases_hash):
        raise ScorecardError(f"{source_name}: field 'cases_hash' must be 12-64 lowercase hex chars")
    limits = _text(data["limits"], "limits", source_name)
    if "\n" in limits or "\r" in limits or _MULTI_SENTENCE_RE.search(limits):
        raise ScorecardError(f"{source_name}: field 'limits' must be one sentence")
    _check_privacy(limits, "limits", source_name)
    source = _check_source(data["source"], source_name, repo_root)
    commit = _check_commit(data["commit"], source_name, repo_root, require_commit=require_commit)
    if not _DATE_RE.fullmatch(date := _text(data["date"], "date", source_name)):
        raise ScorecardError(f"{source_name}: field 'date' must be YYYY-MM-DD, got {date!r}")
    try:
        dt.date.fromisoformat(date)
    except ValueError as exc:
        raise ScorecardError(f"{source_name}: invalid calendar date {date!r}") from exc
    parts = _check_parts(data["parts"], spec, value, n, stage, source_name) if "parts" in data else None
    if value is not None and spec.kind == "rate" and (n != int(n) or abs(value * n - round(value * n)) > 5e-4 * n):
        raise ScorecardError(f"{source_name}: no whole number of {n:g} cases gives the rate {value:g}")
    return Result(metric, value, unit, spec.better, n, method, limits, source, commit, date, stage, cases_hash, parts)


def result_path(directory: Path, date: str, metric: str) -> Path:
    return directory / f"{date}-{metric}.json"


def load_file(path: Path, *, repo_root: Path | None = REPO_ROOT, require_commit: bool = True) -> Result:
    if (m := _FILE_RE.fullmatch(path.name)) is None:
        raise ScorecardError(f"{path}: filename must match <YYYY-MM-DD>-<metric>.json")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ScorecardError(f"{path}: could not read JSON ({exc})") from exc
    res = validate_result(raw, source_name=str(path), repo_root=repo_root, require_commit=require_commit)
    if (res.date, res.metric) != m.groups():
        raise ScorecardError(f"{path}: filename {m.groups()} does not match body {(res.date, res.metric)}")
    return res


def load_dir(directory: Path, *, repo_root: Path | None = REPO_ROOT, require_commit: bool = True) -> dict[str, dict[str, Result]]:
    if not directory.exists():
        return {}
    if not directory.is_dir():
        raise ScorecardError(f"{directory}: not a directory")
    by_date: dict[str, dict[str, Result]] = {}
    for p in sorted(directory.glob("*.json")):
        res = load_file(p, repo_root=repo_root, require_commit=require_commit)
        by_date.setdefault(res.date, {})[res.metric] = res
    return by_date


def write_result(directory: Path, result: Result, *, replace: bool = False, repo_root: Path | None = REPO_ROOT) -> Path:
    target = result_path(directory, result.date, result.metric)
    validated = validate_result(result.to_dict(), source_name=str(target), repo_root=repo_root)
    if not replace and validated.date == BASELINE_DATE and directory.resolve() == (REPO_ROOT / DEFAULT_DIR).resolve():
        raise ScorecardError(f"{target}: refusing to write baseline date {BASELINE_DATE} without --replace")
    directory.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(validated.to_dict(), indent=2) + "\n"
    if not replace:
        try:
            with target.open("x", encoding="utf-8") as fh:
                fh.write(payload)
        except FileExistsError as exc:
            raise ScorecardError(f"{target}: already exists (pass --replace to overwrite)") from exc
        return target
    if target.exists():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            existing = None
        if isinstance(existing, dict) and existing.get("value") is not None and validated.value is None:
            raise ScorecardError(f"{target}: refusing to overwrite a measured value with null")
        if isinstance(existing, dict) and existing.get("value") is None and validated.value is None and isinstance(existing.get("parts"), dict):
            data = validated.to_dict()
            data["parts"] = {**existing["parts"], **(validated.parts or {})}
            validated = validate_result(data, source_name=str(target), repo_root=repo_root)
            payload = json.dumps(validated.to_dict(), indent=2) + "\n"
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(target)
    return target
