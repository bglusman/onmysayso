"""One command for comparing hardware across all assistant stages with a standard, privacy-safe report.

Usage:
  python -m onmysayso_bench.hardware --out run.json [--markdown-out run.md] [stage options...]
  python -m onmysayso_bench.hardware --compare run_a.json run_b.json ...
  python -m onmysayso_bench.hardware --write-results-table [evals/hardware/results]

Stages: ``chat``, ``decision``, ``stt``, ``tts``, ``speaker_embedding``, ``end_to_end``. Every stage is optional and is
always present in the report (``ok``, ``partial``, ``failed``, or ``skipped`` with a fixed reason code).
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import hashlib
import inspect
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
import wave
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from onmysayso_bench import chat_snapshot, eval_cases, eval_score, household_cases, local_bench, results
from onmysayso_bench.eval_score import median, percentile
from onmysayso_bench.household_cases import CASE_SETS
from onmysayso_client import wyoming_client
from onmysayso_voice.speakerid import embedders as speaker_embedders

SCHEMA_VERSION = 1
SUITE_VERSION = "hw-bench-v2"
DEFAULT_SEED = 42
MIN_P95_SAMPLES = 20
CLIP_THRESHOLD = 32760.0
CLIP_RUN_MIN = 3
DEFAULT_RESULTS_DIR = Path("evals/hardware/results")
DEFAULT_E2E_RUNNER = Path("evals/hardware/e2e.py")
E2E_TIMEOUT_BASE_S = 60.0
E2E_TIMEOUT_PER_CASE_S = 35.0
E2E_DEFAULT_CASE_COUNT = 20
_E2E_KEEP_ENV_EXACT: frozenset[str] = frozenset({
    "PATH", "HOME", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL", "LC_CTYPE",
    "VIRTUAL_ENV", "SSL_CERT_FILE", "SSL_CERT_DIR", "SYSTEMROOT", "TZ", "TERM",
    "USER", "LOGNAME",
})
_E2E_KEEP_ENV_PREFIXES: tuple[str, ...] = ("PYTHON",)
_E2E_BLOCKED_ENV_PREFIXES: tuple[str, ...] = (
    "ONMYSAYSO_", "OPENCODE_", "OPENAI_", "ANTHROPIC_", "GEMINI_", "GOOGLE_",
    "OPENROUTER_", "BRAVE_", "SPOTIFY_", "HOME_ASSISTANT_", "HASS_", "OMLX_",
    "AUDIOBOOKSHELF_", "DUPLEXJEV_", "LAYA_", "ANYJEV_", "DECISIONS_",
    "HOSTED_CAP_", "ROUTER_OPENAI_", "OLLAMA_", "MISTRAL_", "GROQ_", "COHERE_",
    "TOGETHER_", "FIREWORKS_", "PERPLEXITY_", "DEEPSEEK_", "AZURE_OPENAI_",
)
_E2E_BLOCKED_ENV_SUFFIXES: tuple[str, ...] = (
    "_API_KEY", "_API_TOKEN", "_AUTH_TOKEN", "_ACCESS_TOKEN", "_SECRET",
    "_CLIENT_SECRET", "_PRIVATE_KEY",
)
PRIVACY_NOTICE = "This file contains no host names, user names, file paths, or network addresses."

STAGES: tuple[str, ...] = ("chat", "decision", "stt", "tts", "speaker_embedding", "end_to_end")
VALID_STATUSES: frozenset[str] = frozenset({"ok", "partial", "failed", "skipped"})
HARDWARE_WORDS: frozenset[str] = frozenset({"apple", "nvidia", "linux", "darwin", "spark"})
HOSTED_DECISION_PREFIXES: tuple[str, ...] = ("jev", "decisions_", "go=", "struct=", "duplexjev", "openjev")
SPEAKER_MODELS: tuple[str, ...] = speaker_embedders.MODELS
CHAT_CASE_CHOICES: tuple[str, ...] = ("core", *sorted(CASE_SETS))
E2E_DECISION_MODES: frozenset[str] = frozenset({"local", "off"})
E2E_EXPECTED_KINDS: frozenset[str] = frozenset({"skill", "chat", "direct"})

TTS_PHRASES: tuple[str, ...] = (
    "Set a timer for ten minutes.",
    "Turn on the living room light.",
    "What is the weather tomorrow?",
    "Add milk and bread to the shopping list.",
    "It will be mostly sunny with a light breeze this afternoon.",
    "Good morning. You have no alarms set for today, and the kitchen temperature is comfortable.",
)

STT_SYNTHETIC_DURS: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0)
STT_SYNTHETIC_F0S: tuple[float, ...] = (135.0, 160.0, 185.0, 210.0)
SPEAKER_SYNTHETIC_F0S: tuple[float, ...] = (115.0, 185.0, 260.0)
SPEAKER_SYNTHETIC_DURS: tuple[float, ...] = (2.0, 3.0)

CASE_SET_VERSIONS: dict[str, str] = {
    "chat_core": "chat-core-v4",
    "chat_base": "chat-base-v1",
    "chat_extended": "chat-extended-v1",
    "decision": "decision-intents-v1",
    "stt_synthetic": "stt-synthetic-v1",
    "stt_dir": "stt-dir-v1",
    "tts": "tts-phrases-v1",
    "speaker_embedding": "speaker-synthetic-v1",
    "end_to_end": "e2e-household-v1",
}

HARDWARE_KEYS: tuple[str, ...] = ("chip", "arch", "ram_gb", "os", "gpu", "driver", "power_mode")
FORBIDDEN_KEYS: frozenset[str] = frozenset({
    "host", "hostname", "nodename", "username", "user", "url", "base_url",
    "address", "ip", "path", "file", "filename", "audio_dir", "home", "cwd",
})
QUALITY_ALLOWED_KEYS: frozenset[str] = frozenset({
    "metric", "score", "ci95", "arg_acc_mean", "wrong_calls", "missed",
    "invalid_json_calls", "over_cap", "errors", "skill_recall", "wrong_skill_rate",
    "false_fast_path_rate", "param_exact", "ambiguity_detection", "wer",
    "exact_match_rate", "non_empty_rate", "no_clip_rate", "dim",
    "same_minus_diff_cosine", "note", "no_chat_model_rate", "skill_handled_rate",
    "skill_expected_n", "skill_expected_no_chat", "wrong_pick_count", "wrong_pick_rate",
    "decision_calls", "decision_failures", "blocked_egress_attempts",
})
EXTRA_ALLOWED_KEYS: frozenset[str] = frozenset({
    "cases", "snapshot_version", "reasoning", "reasoning_style", "cap", "tokens_p50",
    "reply_total_ms_p50", "reply_total_ms_p95", "reply_runs", "reply_errors",
    "memory_note", "dev_n", "limit", "total_wall_s", "audio_s", "language",
    "ttfa_ms_p50", "ttfa_ms_p95", "threads", "warmup", "probe_failed",
    "decision_mode", "decision_model", "runner_hash", "sources_hash",
    "step_latency_ms", "skill_handons", "wrong_picks", "e2e_cases", "timed_out",
})
TOP_ALLOWED_KEYS: frozenset[str] = frozenset({
    "schema_version", "suite_version", "privacy_notice", "ts", "label", "seed",
    "commit", "commit_dirty", "hardware", "stages",
})
STAGE_ALLOWED_KEYS: frozenset[str] = frozenset({
    "status", "reason", "case_set_version", "case_hash", "fingerprint", "seed", "n",
    "model", "latency", "throughput", "peak_memory_gb", "quality", "extra",
})
MODEL_ALLOWED_KEYS: frozenset[str] = frozenset({
    "name", "file_or_quant", "server", "server_version",
})
LATENCY_ALLOWED_KEYS: frozenset[str] = frozenset({"p50_ms", "p95_ms", "unit"})
THROUGHPUT_ALLOWED_KEYS: frozenset[str] = frozenset({"value", "unit"})
THROUGHPUT_UNITS: frozenset[str] = frozenset({"tok/s", "req/s", "xRT"})
REASONING_VALUES: frozenset[str] = frozenset({"off", "low", "high", "xhigh"})
REASONING_STYLES: frozenset[str] = frozenset({"all", "ds4"})
ALLOWED_QUALITY_NOTES: frozenset[str] = frozenset({
    "synthetic waveform timing probe only; no quality score",
    "synthetic waveform sanity check; not real speaker EER",
})
QUALITY_RATE_KEYS: frozenset[str] = frozenset({
    "arg_acc_mean", "skill_recall", "wrong_skill_rate", "false_fast_path_rate",
    "param_exact", "ambiguity_detection", "exact_match_rate", "non_empty_rate",
    "no_clip_rate", "no_chat_model_rate", "skill_handled_rate", "wrong_pick_rate",
})
QUALITY_INT_KEYS: frozenset[str] = frozenset({
    "wrong_calls", "missed", "invalid_json_calls", "over_cap", "errors",
    "skill_expected_n", "skill_expected_no_chat", "wrong_pick_count",
    "decision_calls", "decision_failures", "blocked_egress_attempts",
})

_SAFE_TAG_RE = re.compile(r"^[A-Za-z0-9._+-]{1,64}$")
_SAFE_MODEL_RE = re.compile(r"^[A-Za-z0-9._+:-]{1,80}$")
_SAFE_REASON_RE = re.compile(r"^[A-Za-z0-9._:-]{1,80}$")
_SAFE_METRIC_RE = re.compile(r"^[A-Za-z0-9._+-]{1,40}$")
_SAFE_COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
_SAFE_HASH_RE = re.compile(r"^[0-9a-f]{16}$")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_MD_EDGE_USCORE_RE = re.compile(r"(?<![A-Za-z0-9])_|_(?![A-Za-z0-9])")
_MD_ESCAPE_TRANS = str.maketrans({
    "\\": r"\\",
    "|": r"\|",
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    "[": "&#91;",
    "]": "&#93;",
    "!": "&#33;",
    "(": "&#40;",
    ")": "&#41;",
    "`": "&#96;",
    "@": "&#64;",
    "*": "&#42;",
    "~": "&#126;",
    "#": "&#35;",
})
_MAX_COUNT = 1_000_000
_MAX_MEM_GB = 1_000_000.0

_URL_RE = re.compile(r"\b(?:https?|tcp|ws|wss|ssh|file)://[^\s'\"<>]+", re.I)
_IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
_UNIX_PATH_RE = re.compile(r"(?<![A-Za-z0-9_.-])/(?:Users|home|root|opt|var|tmp|etc|private|Volumes)/[^\s'\",:)]+")
_HOME_PATH_RE = re.compile(r"(?<![A-Za-z0-9_.-])~/[^\s'\",:)]+")
_WIN_PATH_RE = re.compile(r"\b[A-Za-z]:\\[^\s'\",]+")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_HOST_SUFFIX_RE = re.compile(r"\b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:local|lan|internal|ts\.net|home\.arpa)\b", re.I)


def _runtime_identity_tokens() -> list[str]:
    raw: list[str] = []
    try:
        node = os.uname().nodename.strip()
    except OSError:
        node = ""
    if node:
        raw.append(node)
        raw.append(node.split(".", 1)[0])
    for cand in (os.environ.get("USER", ""), os.environ.get("LOGNAME", "")):
        raw.append(cand.strip())
    try:
        raw.append(getpass.getuser().strip())
    except (OSError, KeyError):
        pass
    out: list[str] = []
    for tok in raw:
        if len(tok) >= 3 and tok.lower() not in HARDWARE_WORDS and tok not in out:
            out.append(tok)
    return out


def _word_re(token: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])", re.I)


def _banned_regexes(extra_banned: Iterable[str] = ()) -> list[re.Pattern[str]]:
    tokens = {
        t for t in (*_runtime_identity_tokens(), *extra_banned)
        if t and len(t) >= 3 and t.lower() not in HARDWARE_WORDS
    }
    return [_word_re(t) for t in sorted(tokens, key=len, reverse=True)]


def _has_structural_leak(val: str) -> list[str]:
    kinds: list[str] = []
    if _URL_RE.search(val):
        kinds.append("url")
    if _EMAIL_RE.search(val):
        kinds.append("email")
    if _IPV4_RE.search(val):
        kinds.append("ipv4")
    if _UNIX_PATH_RE.search(val) or _HOME_PATH_RE.search(val) or _WIN_PATH_RE.search(val):
        kinds.append("path")
    if _HOST_SUFFIX_RE.search(val):
        kinds.append("hostname")
    return kinds


def _validate_caller_tag(value: str | None, field: str, *, extra_banned: Iterable[str] = ()) -> str | None:
    """Validate a short caller-supplied string (letters, digits, ``. _ + -`` only)."""
    if value is None:
        return None
    if value in (".", "..") or not _SAFE_TAG_RE.fullmatch(value):
        raise ValueError(f"invalid {field}: must match [A-Za-z0-9._+-]{{1,64}}")
    if _has_structural_leak(value):
        raise ValueError(f"invalid {field}: contains forbidden address or path pattern")
    if any(rx.search(value) for rx in _banned_regexes(extra_banned)):
        raise ValueError(f"invalid {field}: matches local host or user identity")
    return value


def _sanitize_model_name(value: str | None, field: str = "model", *, extra_banned: Iterable[str] = ()) -> str | None:
    """Reduce a model path or repo/model identifier to its bare name with no directory component."""
    if value is None:
        return None
    raw = value.strip()
    if not raw:
        raise ValueError(f"invalid {field}: empty")
    base = re.split(r"[\\/]", raw)[-1].strip()
    if not base or base in (".", "..") or not _SAFE_MODEL_RE.fullmatch(base):
        raise ValueError(f"invalid {field}: must match [A-Za-z0-9._+:-]{{1,80}} after stripping directory")
    if _has_structural_leak(base):
        raise ValueError(f"invalid {field}: contains forbidden address or path pattern")
    if any(rx.search(base) for rx in _banned_regexes(extra_banned)):
        raise ValueError(f"invalid {field}: matches local host or user identity")
    return base


def _sanitize_server_header(value: str | None, *, extra_banned: Iterable[str] = ()) -> str | None:
    """Accept a server-supplied header only if it matches the strict pattern; otherwise drop it."""
    if not value or not isinstance(value, str):
        return None
    v = value.strip()
    if v in (".", "..") or not _SAFE_TAG_RE.fullmatch(v):
        return None
    if _has_structural_leak(v):
        return None
    if any(rx.search(v) for rx in _banned_regexes(extra_banned)):
        return None
    return v


def _exc_reason(prefix: str, exc: BaseException) -> str:
    """Fixed reason code plus exception class name only — never the exception message."""
    cls = re.sub(r"[^A-Za-z0-9_]", "", type(exc).__name__) or "Error"
    return f"{prefix}:{cls}"


def _try_warmup(fn: Callable[[], Any]) -> None:
    """Run one uncounted warm-up request; ignore failures so timed calls remain authoritative."""
    try:
        fn()
    except Exception:  # noqa: BLE001 - warm-up failure must not abort or contaminate timed runs
        return


def _clean_num(val: Any, ndigits: int = 2) -> float | int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        return round(val, ndigits)
    return None


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(x) for x in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json(x) for x in obj]
    return obj


def _p95(values: list[float]) -> float | None:
    if len(values) < MIN_P95_SAMPLES:
        return None
    return percentile(values, 95)


def _sha256_short(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _file_norm_bytes(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def _chat_case_hash(cases: str, *, snapshot_version: str = chat_snapshot.CURRENT_CHAT_SNAPSHOT) -> str:
    if cases == "core":
        snap = chat_snapshot.load_snapshot(snapshot_version)
        return chat_snapshot.snapshot_digest(snap)
    h = hashlib.sha256()
    h.update(f"chat:{cases}\n".encode("utf-8"))
    h.update(_file_norm_bytes(Path(eval_cases.__file__)))
    if cases == "extended":
        h.update(b"\n--extended--\n")
        h.update(_file_norm_bytes(Path(household_cases.__file__)))
    return h.hexdigest()[:16]


def _source_hash(*objs: Any) -> str:
    h = hashlib.sha256()
    for obj in objs:
        if isinstance(obj, Path):
            h.update(_file_norm_bytes(obj))
        elif isinstance(obj, bytes):
            h.update(obj.replace(b"\r\n", b"\n"))
        elif isinstance(obj, str):
            h.update(obj.replace("\r\n", "\n").encode("utf-8"))
        else:
            try:
                src = inspect.getsource(obj)
            except (OSError, TypeError):
                src = repr(obj)
            h.update(src.replace("\r\n", "\n").encode("utf-8"))
        h.update(b"\n--\n")
    return h.hexdigest()[:16]


def compute_stage_fingerprint(
    stage: str,
    *,
    case_set_version: str,
    case_hash: str | None,
    seed: int,
    settings: dict[str, Any] | None = None,
    code_hash: str | None = None,
) -> str:
    """Deterministic 16-hex fingerprint of a stage's inputs, measuring code, and run settings."""
    payload = {
        "stage": stage,
        "case_set_version": case_set_version,
        "case_hash": case_hash,
        "seed": seed,
        "settings": settings or {},
        "code_hash": code_hash,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return _sha256_short(raw)


def _stage_code_hash(stage: str, *, extra_code_hash: str | None = None) -> str:
    if stage == "chat":
        return _source_hash(
            run_chat_stage,
            Path(local_bench.__file__),
            Path(eval_score.__file__),
            Path(chat_snapshot.__file__),
        )
    if stage == "decision":
        from onmysayso_bench import router_eval
        from onmysayso_router import intents as router_intents
        from onmysayso_router import route as router_route
        return _source_hash(
            run_decision_stage,
            _make_local_decision_router,
            Path(router_intents.__file__),
            Path(router_eval.__file__),
            Path(router_route.__file__),
            Path(eval_score.__file__),
        )
    if stage == "stt":
        return _source_hash(
            run_stt_stage,
            _wyoming_transcribe_client,
            Path(wyoming_client.__file__),
            _load_stt_manifest,
            generate_synthetic_speech,
            _float_to_pcm16,
            repr(STT_SYNTHETIC_DURS),
            repr(STT_SYNTHETIC_F0S),
            word_error_rate,
            _norm_words,
            Path(eval_score.__file__),
        )
    if stage == "tts":
        return _source_hash(
            run_tts_stage,
            _wyoming_synthesize_client,
            Path(wyoming_client.__file__),
            repr(TTS_PHRASES),
            _pcm_signal_stats,
            _has_clipping_run,
            repr((CLIP_THRESHOLD, CLIP_RUN_MIN)),
            Path(eval_score.__file__),
        )
    if stage == "speaker_embedding":
        return _source_hash(
            run_speaker_stage,
            _load_speaker_embedder,
            Path(speaker_embedders.__file__),
            generate_synthetic_speech,
            repr(SPEAKER_SYNTHETIC_F0S),
            repr(SPEAKER_SYNTHETIC_DURS),
            _cosine,
            Path(eval_score.__file__),
        )
    if stage == "end_to_end":
        return _source_hash(run_end_to_end_stage, Path(eval_score.__file__), extra_code_hash or "")
    return _sha256_short(stage.encode("utf-8"))


def _default_case_set_version(stage: str) -> str:
    if stage == "chat":
        return CASE_SET_VERSIONS["chat_core"]
    if stage == "stt":
        return CASE_SET_VERSIONS["stt_synthetic"]
    return CASE_SET_VERSIONS[stage]


def _decision_case_hash(rows: Sequence[dict[str, Any]]) -> str:
    raw = json.dumps(list(rows), sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return _sha256_short(raw)


def _stt_synthetic_case_hash(seed: int) -> str:
    spec = {"durs": STT_SYNTHETIC_DURS, "f0s": STT_SYNTHETIC_F0S, "seed": seed, "sr": 16000}
    return _sha256_short(json.dumps(spec, sort_keys=True).encode("utf-8"))


def _stt_dir_case_hash(clips: Sequence[tuple[bytes, int, str]]) -> str:
    # Hash audio content, sample rate, and reference text only — never filenames or paths.
    entries = [[hashlib.sha256(pcm).hexdigest(), sr, text] for pcm, sr, text in clips]
    return _sha256_short(json.dumps(entries, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _tts_case_hash() -> str:
    return _sha256_short(json.dumps(list(TTS_PHRASES), ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _speaker_case_hash(seed: int) -> str:
    spec = {"f0s": SPEAKER_SYNTHETIC_F0S, "durs": SPEAKER_SYNTHETIC_DURS, "seed": seed, "sr": 16000}
    return _sha256_short(json.dumps(spec, sort_keys=True).encode("utf-8"))


def _is_caller_or_server_loc(loc: str) -> bool:
    if loc == "label" or loc == "backend":
        return True
    if loc.startswith("stages."):
        parts = loc.split(".")
        if len(parts) >= 3 and parts[2] == "model":
            return True
        if len(parts) == 4 and parts[2] == "extra" and parts[3] == "language":
            return True
    return False


def find_private_leaks(obj: Any, *, extra_banned: Iterable[str] = ()) -> list[str]:
    """Return dotted field paths that appear to contain host names, user names, file paths, or addresses.

    Structural leaks (forbidden keys, URLs, emails, IPv4, paths, local host suffixes) are checked everywhere.
    Identity tokens (excluding hardware words such as ``apple``, ``nvidia``, ``linux``, ``darwin``, ``spark``)
    are checked only on caller-supplied and server-supplied fields when scanning a full report, never on the
    ``hardware`` block.
    """
    leaks: list[str] = []
    banned_res = _banned_regexes(extra_banned)
    is_full_report = isinstance(obj, dict) and isinstance(obj.get("stages"), dict) and "hardware" in obj

    def scan(val: Any, loc: str) -> None:
        if isinstance(val, dict):
            for k, v in val.items():
                key = str(k)
                child = f"{loc}.{key}" if loc else key
                if key.lower() in FORBIDDEN_KEYS:
                    leaks.append(f"{child}:forbidden_key")
                scan(v, child)
        elif isinstance(val, (list, tuple)):
            for i, item in enumerate(val):
                scan(item, f"{loc}[{i}]")
        elif isinstance(val, str):
            for kind in _has_structural_leak(val):
                leaks.append(f"{loc}:{kind}")
            in_hw = loc in ("hardware", "machine") or loc.startswith(("hardware.", "machine."))
            check_id = (not in_hw) and (_is_caller_or_server_loc(loc) if is_full_report else True)
            if check_id and any(rx.search(val) for rx in banned_res):
                leaks.append(f"{loc}:identity")

    scan(obj, "")
    return leaks


def assert_privacy_safe(report: dict[str, Any], *, extra_banned: Iterable[str] = ()) -> None:
    leaks = find_private_leaks(report, extra_banned=extra_banned)
    if leaks:
        raise ValueError("privacy check failed for hardware report: " + ", ".join(leaks))


def _allow_hardware(hw: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in HARDWARE_KEYS:
        val = hw.get(k)
        if k == "ram_gb":
            out[k] = _clean_num(val, 1) if val is not None else 0.0
        else:
            out[k] = str(val) if val is not None else (None if k in ("gpu", "driver", "power_mode") else "unknown")
    return out


def _allow_quality(quality: dict[str, Any] | None) -> dict[str, Any] | None:
    if quality is None:
        return None
    return _sanitize_json({k: v for k, v in quality.items() if k in QUALITY_ALLOWED_KEYS})


def _allow_extra(extra: dict[str, Any] | None) -> dict[str, Any]:
    if not extra:
        return {}
    return _sanitize_json({k: v for k, v in extra.items() if k in EXTRA_ALLOWED_KEYS})


def _skip(
    stage: str,
    case_set_version: str,
    seed: int,
    reason: str,
    *,
    case_hash: str | None = None,
    fingerprint: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    del stage
    extra: dict[str, Any] = {"limit": limit} if limit is not None else {}
    return {
        "status": "skipped",
        "reason": reason,
        "case_set_version": case_set_version,
        "case_hash": case_hash,
        "fingerprint": fingerprint,
        "seed": seed,
        "n": 0,
        "model": None,
        "latency": None,
        "throughput": None,
        "peak_memory_gb": None,
        "quality": None,
        "extra": extra,
    }


def _failed(
    case_set_version: str,
    seed: int,
    reason: str,
    *,
    n: int = 0,
    model_name: str | None = None,
    file_or_quant: str | None = None,
    server: str | None = None,
    server_version: str | None = None,
    case_hash: str | None = None,
    fingerprint: str | None = None,
    errors: int | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    model_block = (
        {
            "name": model_name,
            "file_or_quant": file_or_quant,
            "server": server,
            "server_version": server_version,
        }
        if model_name is not None
        else None
    )
    quality = {"metric": "errors", "score": 0.0, "errors": errors} if errors is not None else None
    return {
        "status": "failed",
        "reason": reason,
        "case_set_version": case_set_version,
        "case_hash": case_hash,
        "fingerprint": fingerprint,
        "seed": seed,
        "n": n,
        "model": model_block,
        "latency": None,
        "throughput": None,
        "peak_memory_gb": None,
        "quality": _allow_quality(quality),
        "extra": _allow_extra(extra),
    }


def _ok(
    *,
    case_set_version: str,
    seed: int,
    n: int,
    model_name: str,
    file_or_quant: str | None,
    server: str | None,
    server_version: str | None,
    p50_ms: float | None,
    p95_ms: float | None,
    throughput_value: float | None,
    throughput_unit: str,
    peak_memory_gb: float | None,
    quality: dict[str, Any],
    status: str = "ok",
    reason: str | None = None,
    case_hash: str | None = None,
    fingerprint: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if status not in VALID_STATUSES:
        raise ValueError(f"invalid status: {status}")
    return {
        "status": status,
        "reason": reason,
        "case_set_version": case_set_version,
        "case_hash": case_hash,
        "fingerprint": fingerprint,
        "seed": seed,
        "n": n,
        "model": {
            "name": model_name or "unknown",
            "file_or_quant": file_or_quant,
            "server": server,
            "server_version": server_version,
        },
        "latency": {
            "p50_ms": _clean_num(p50_ms, 2),
            "p95_ms": _clean_num(p95_ms, 2),
            "unit": "ms",
        },
        "throughput": {
            "value": _clean_num(throughput_value, 2),
            "unit": throughput_unit,
        },
        "peak_memory_gb": _clean_num(peak_memory_gb, 4),
        "quality": _allow_quality(quality),
        "extra": _allow_extra(extra),
    }


def _stage_status(ok_calls: int, errors: int) -> str:
    if ok_calls == 0:
        return "failed"
    return "partial" if errors > 0 else "ok"


def _parse_host_port(spec: str) -> tuple[str, int]:
    if ":" not in spec:
        raise ValueError("expected host:port")
    host, port_str = spec.rsplit(":", 1)
    host = host.strip("[] ")
    port = int(port_str)
    if not host or not (1 <= port <= 65535):
        raise ValueError("expected valid host:port")
    return host, port


def _norm_words(text: str) -> list[str]:
    """Unicode-aware word normalization preserving non-Latin scripts and accented letters."""
    s = unicodedata.normalize("NFC", text.replace("\u2019", "'")).casefold()
    kept = "".join(
        ch if (unicodedata.category(ch)[0] in ("L", "M", "N") or ch == "'") else " "
        for ch in s
    )
    return kept.split()


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Standard Levenshtein word error rate (0.0 = exact match), Unicode-aware."""
    ref = _norm_words(reference)
    hyp = _norm_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r_word in enumerate(ref, 1):
        curr = [i] + [0] * len(hyp)
        for j, h_word in enumerate(hyp, 1):
            cost = 0 if r_word == h_word else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return round(prev[-1] / len(ref), 4)


def generate_synthetic_speech(duration_s: float, seed: int, *, f0_hz: float = 150.0,
                              sample_rate: int = 16000) -> np.ndarray:
    """Deterministic float32 voiced-harmonic waveform with a syllable-like envelope (no real audio)."""
    n = int(round(duration_s * sample_rate))
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / sample_rate
    phase_jit = float(rng.uniform(0.0, 2.0 * math.pi))
    sig = (
        0.50 * np.sin(2.0 * math.pi * f0_hz * t + phase_jit)
        + 0.28 * np.sin(2.0 * math.pi * (2.0 * f0_hz) * t + 0.3)
        + 0.14 * np.sin(2.0 * math.pi * (3.0 * f0_hz) * t + 0.7)
        + 0.06 * np.sin(2.0 * math.pi * (5.0 * f0_hz) * t + 1.1)
    )
    mod_hz = float(rng.uniform(2.5, 4.5))
    env = 0.5 * (1.0 - np.cos(2.0 * math.pi * mod_hz * t))
    noise = rng.normal(0.0, 0.015, size=n)
    out = (sig * (0.25 + 0.75 * env) + noise) * 0.45
    return np.clip(out, -0.95, 0.95).astype(np.float32)


def _float_to_pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def _has_clipping_run(arr: np.ndarray, threshold: float = CLIP_THRESHOLD, min_run: int = CLIP_RUN_MIN) -> bool:
    """True when at least ``min_run`` consecutive samples hit full scale (ignores single-sample normalization)."""
    sat = np.abs(arr) >= threshold
    if sat.size < min_run:
        return False
    padded = np.concatenate(([False], sat, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.nonzero(diff == 1)[0]
    ends = np.nonzero(diff == -1)[0]
    return bool(np.any((ends - starts) >= min_run))


def _pcm_signal_stats(pcm: bytes, sample_rate: int, width: int, channels: int) -> tuple[float, bool, bool, bool]:
    if not pcm or width != 2 or channels < 1 or sample_rate <= 0:
        return 0.0, False, False, False
    n_samples = len(pcm) // (width * channels)
    arr = np.frombuffer(pcm[: n_samples * width * channels], dtype="<i2").astype(np.float64)
    duration_s = n_samples / sample_rate
    if arr.size == 0:
        return 0.0, False, False, False
    rms = float(np.sqrt(np.mean(arr * arr)))
    non_empty = duration_s > 0.05
    no_clip = not _has_clipping_run(arr)
    rms_ok = rms >= 50.0
    return duration_s, non_empty, no_clip, (non_empty and no_clip and rms_ok)


def run_chat_stage(
    *,
    base_url: str | None,
    model: str | None,
    quant: str | None = None,
    server: str | None = None,
    server_version: str | None = None,
    api_key_env: str | None = None,
    reasoning: str = "off",
    reasoning_style: str = "all",
    cap: int = 1024,
    cases: str = "core",
    snapshot_version: str = chat_snapshot.CURRENT_CHAT_SNAPSHOT,
    reply_runs: int = 1,
    mem_gb: float | None = None,
    seed: int = DEFAULT_SEED,
    runner: Callable[..., dict[str, Any]] | None = None,
    probe: Callable[..., dict[str, Any]] | None = None,
    warmup_fn: Callable[[], Any] | None = None,
    model_info_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if cases == "core":
        snap_ver, snap_system, snap_tools, snap_tool_results, convos, case_hash = chat_snapshot.chat_case_set(snapshot_version)
        case_ver = snap_ver
    else:
        case_ver = CASE_SET_VERSIONS["chat_extended" if cases == "extended" else "chat_base"]
        snap_system = local_bench.SYSTEM
        snap_tools = None
        snap_tool_results = local_bench.TOOL_RESULTS
        convos = CASE_SETS.get(cases, {})
        case_hash = _chat_case_hash(cases) if cases in CASE_SETS else None
    clean_model = _sanitize_model_name(model, "chat_model") if model is not None else None
    clean_quant = _validate_caller_tag(quant, "chat_quant")
    clean_server = _validate_caller_tag(server, "chat_server")
    clean_version = _validate_caller_tag(server_version, "chat_server_version")
    if mem_gb is not None and (not math.isfinite(mem_gb) or mem_gb < 0):
        raise ValueError("invalid chat_mem_gb: must be finite and non-negative")
    if not base_url:
        return _skip("chat", case_ver, seed, "no_chat_url")
    if not clean_model:
        return _skip("chat", case_ver, seed, "no_chat_model")
    if cases not in CHAT_CASE_CHOICES:
        return _skip("chat", case_ver, seed, "unknown_chat_cases")
    assert case_hash is not None
    fp = compute_stage_fingerprint(
        "chat",
        case_set_version=case_ver,
        case_hash=case_hash,
        seed=seed,
        settings={
            "cases": cases,
            "snapshot_version": snapshot_version if cases == "core" else None,
            "reasoning": reasoning,
            "reasoning_style": reasoning_style,
            "cap": cap,
            "reply_runs": reply_runs,
        },
        code_hash=_stage_code_hash("chat"),
    )
    try:
        hdrs = local_bench.auth_headers(api_key_env)
    except KeyError:
        return _skip("chat", case_ver, seed, "missing_api_key_env", case_hash=case_hash, fingerprint=fp)
    try:
        info = (model_info_fn or local_bench.fetch_model_info)(base_url, hdrs)
    except (OSError, ValueError, RuntimeError, TypeError, KeyError):
        info = {}
    srv = clean_server or _sanitize_server_header(info.get("server_header") if isinstance(info, dict) else None)
    run_fn = runner or local_bench.run
    probe_fn = probe or local_bench.reply_probe
    # One uncounted warm-up request.
    if warmup_fn is not None:
        _try_warmup(warmup_fn)
    elif runner is None:
        _try_warmup(lambda: local_bench.chat(base_url, local_bench.reply_body(clean_model, reasoning, 16, reasoning_style, system=snap_system), hdrs))
    elif probe is not None:
        _try_warmup(lambda: probe_fn(base_url, clean_model, reasoning, hdrs, reasoning_style, 1))
    try:
        if runner is None:
            m = local_bench.run(
                base_url, clean_model, reasoning, cap, hdrs, reasoning_style, convos,
                system=snap_system, tools=snap_tools, tool_results=snap_tool_results,
            )
        else:
            m = run_fn(base_url, clean_model, reasoning, cap, hdrs, reasoning_style, convos)
    except Exception as exc:  # noqa: BLE001 - report fixed code + class name without losing other stages
        return _failed(
            case_ver, seed, _exc_reason("chat_failed", exc),
            model_name=clean_model, file_or_quant=clean_quant, server=srv, server_version=clean_version,
            case_hash=case_hash, fingerprint=fp,
        )
    probe_failed: str | None = None
    rep: dict[str, Any] = {}
    try:
        if probe is None:
            rep = local_bench.reply_probe(base_url, clean_model, reasoning, hdrs, reasoning_style, reply_runs, system=snap_system)
        else:
            rep = probe_fn(base_url, clean_model, reasoning, hdrs, reasoning_style, reply_runs)
    except Exception as exc:  # noqa: BLE001 - keep finished chat turn results if reply probe fails
        probe_failed = _exc_reason("probe_failed", exc)
    turns = int(m.get("turns") or 0)
    errors = int(m.get("errors") or 0)
    reply_errors = int(rep.get("reply_errors") or 0) if isinstance(rep, dict) else 0
    ok_calls = max(0, turns - errors)
    total_errors = errors + (1 if probe_failed is not None else reply_errors)
    status = _stage_status(ok_calls, total_errors)
    reason = (
        "all_calls_failed"
        if status == "failed"
        else (probe_failed if (status == "partial" and probe_failed is not None) else (
            "probe_partial" if (status == "partial" and reply_errors > 0 and errors == 0) else None
        ))
    )
    p95_ms = m.get("ttft_ms_p95") if ok_calls >= MIN_P95_SAMPLES else None
    rep_runs = int(rep.get("reply_runs") or 0) if isinstance(rep, dict) else 0
    rep_ok_runs = int(rep["reply_ok_runs"]) if (isinstance(rep, dict) and rep.get("reply_ok_runs") is not None) else rep_runs
    rep_p95 = rep.get("reply_total_ms_p95") if (isinstance(rep, dict) and rep_ok_runs >= MIN_P95_SAMPLES) else None
    tokens_p50 = m.get("tokens_p50")
    decode_tps = m.get("decode_tps_p50")
    if tokens_p50 is not None and tokens_p50 < local_bench.MIN_DECODE_TOKENS:
        decode_tps = None
    extra: dict[str, Any] = {
        "cases": cases,
        "reasoning": reasoning,
        "reasoning_style": reasoning_style,
        "cap": cap,
        "tokens_p50": _clean_num(tokens_p50, 2),
        "reply_total_ms_p50": _clean_num(rep.get("reply_total_ms") if isinstance(rep, dict) else None, 2),
        "reply_total_ms_p95": _clean_num(rep_p95, 2),
        "reply_runs": rep_runs if rep else None,
        "memory_note": "caller-typed" if mem_gb is not None else None,
        "warmup": True,
    }
    if cases == "core":
        extra["snapshot_version"] = snapshot_version
    if reply_errors > 0:
        extra["reply_errors"] = reply_errors
    if probe_failed is not None:
        extra["probe_failed"] = probe_failed
    return _ok(
        case_set_version=case_ver,
        case_hash=case_hash,
        fingerprint=fp,
        seed=seed,
        n=turns,
        model_name=clean_model,
        file_or_quant=clean_quant,
        server=srv,
        server_version=clean_version,
        p50_ms=m.get("ttft_ms_p50"),
        p95_ms=p95_ms,
        throughput_value=decode_tps,
        throughput_unit="tok/s",
        peak_memory_gb=mem_gb,
        status=status,
        reason=reason,
        quality={
            "metric": "correct_rate",
            "score": m.get("correct_rate"),
            "ci95": m.get("correct_ci95"),
            "arg_acc_mean": m.get("arg_acc_mean"),
            "wrong_calls": m.get("wrong_calls"),
            "missed": m.get("missed"),
            "invalid_json_calls": m.get("invalid_json_calls"),
            "over_cap": m.get("over_cap"),
            "errors": total_errors,
        },
        extra=extra,
    )


def _make_local_decision_router(backend: str, decision_url: str | None, api_key_env: str | None) -> Any:
    from onmysayso_bench.router_eval import make
    from onmysayso_router.route import OpenAISmallLLMRouter

    if backend.startswith("small_llm_oai=") and decision_url:
        model_name = backend.split("=", 1)[1]
        key = os.environ.get(api_key_env) if api_key_env else None
        return OpenAISmallLLMRouter(model_name, base=decision_url, api_key=key)
    return make(backend)


def run_decision_stage(
    *,
    backend: str | None,
    decision_url: str | None = None,
    model: str | None = None,
    quant: str | None = None,
    server: str | None = None,
    server_version: str | None = None,
    api_key_env: str | None = None,
    limit: int | None = None,
    seed: int = DEFAULT_SEED,
    router_factory: Callable[[], Any] | None = None,
    rows_loader: Callable[[], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    import random

    case_ver = CASE_SET_VERSIONS["decision"]
    clean_model = _sanitize_model_name(model, "decision_model") if model is not None else None
    clean_quant = _validate_caller_tag(quant, "decision_quant")
    clean_server = _validate_caller_tag(server, "decision_server")
    clean_version = _validate_caller_tag(server_version, "decision_server_version")
    if limit is not None and limit <= 0:
        raise ValueError("invalid decision_limit: must be positive")
    if not backend and router_factory is None:
        return _skip("decision", case_ver, seed, "no_decision_backend", limit=limit)
    if backend and backend.startswith(HOSTED_DECISION_PREFIXES):
        return _skip("decision", case_ver, seed, "hosted_backend_excluded", limit=limit)
    if api_key_env and api_key_env not in os.environ:
        return _skip("decision", case_ver, seed, "missing_api_key_env", limit=limit)
    from onmysayso_router.intents import load, params_match

    try:
        all_rows = (rows_loader or load)()
        case_hash = _decision_case_hash(all_rows)
    except Exception as exc:  # noqa: BLE001 - report fixed code + class name without losing other stages
        return _skip("decision", case_ver, seed, _exc_reason("decision_load_failed", exc), limit=limit)
    fp = compute_stage_fingerprint(
        "decision",
        case_set_version=case_ver,
        case_hash=case_hash,
        seed=seed,
        settings={"limit": limit},
        code_hash=_stage_code_hash("decision"),
    )

    try:
        router = router_factory() if router_factory is not None else _make_local_decision_router(
            backend or "", decision_url, api_key_env
        )
        dev = [r for r in all_rows if r.get("split") == "dev"]
        test = [r for r in all_rows if r.get("split") == "test"]
        if limit is not None and 0 < limit < len(test):
            rng = random.Random(seed)
            test = rng.sample(test, limit)
        fit = getattr(router, "fit", None)
        if callable(fit) and dev:
            fit([r["text"] for r in dev], [r["skill"] for r in dev])
    except Exception as exc:  # noqa: BLE001 - report fixed code + class name without losing other stages
        return _skip("decision", case_ver, seed, _exc_reason("decision_failed", exc), case_hash=case_hash, fingerprint=fp, limit=limit)

    raw_model = clean_model or getattr(router, "name", None) or (
        backend.split("=", 1)[1] if backend and "=" in backend else backend
    ) or "local-router"
    try:
        safe_model = _sanitize_model_name(str(raw_model), "decision_model") or "local-router"
    except ValueError:
        safe_model = "local-router"

    if not test:
        return _skip("decision", case_ver, seed, "empty_cases", case_hash=case_hash, fingerprint=fp, limit=limit)

    # One uncounted warm-up request.
    _try_warmup(lambda: router.route(test[0]["text"]))

    all_results: list[tuple[dict[str, Any], Any]] = []
    latencies: list[float] = []
    ok_calls = 0
    errors = 0
    t0 = time.perf_counter()
    for r in test:
        try:
            pred = router.route(r["text"])
        except Exception:  # noqa: BLE001 - count per-call failure as wrong without discarding finished rows
            errors += 1
            all_results.append((r, None))
            continue
        ok_calls += 1
        all_results.append((r, pred))
        lat = getattr(pred, "latency_ms", None)
        if isinstance(lat, (int, float)) and not isinstance(lat, bool) and math.isfinite(lat) and lat >= 0:
            latencies.append(float(lat))
    total_s = time.perf_counter() - t0

    if ok_calls == 0:
        return _failed(
            case_ver, seed, "all_calls_failed",
            n=len(test), model_name=safe_model, file_or_quant=clean_quant,
            server=clean_server, server_version=clean_version, case_hash=case_hash, fingerprint=fp,
            errors=errors, extra={"dev_n": len(dev), "limit": limit, "warmup": True},
        )
    skill_rows = [(r, o) for r, o in all_results if r.get("kind") == "skill"]
    nonskill_rows = [(r, o) for r, o in all_results if r.get("kind") != "skill"]
    amb_rows = [(r, o) for r, o in all_results if r.get("kind") == "ambiguous"]
    routed_ok = [(r, o) for r, o in skill_rows if o is not None and o.skill == r.get("skill")]

    def _rate(vals: list[bool]) -> float | None:
        return round(sum(vals) / len(vals), 3) if vals else None

    m = {
        "skill_acc": _rate([o is not None and o.skill == r.get("skill") for r, o in all_results]),
        "skill_recall": _rate([o is not None and o.skill == r.get("skill") for r, o in skill_rows]),
        "wrong_skill_rate": _rate([o is not None and o.skill is not None and o.skill != r.get("skill") for r, o in skill_rows]),
        "false_fast_path_rate": _rate([o is not None and o.skill is not None for _, o in nonskill_rows]),
        "ambiguity_detection": _rate([o is not None and bool(o.ambiguous) for _, o in amb_rows]),
        "param_exact": _rate([params_match(r["params"], o.params) for r, o in routed_ok]),
    }
    denom_s = max(total_s, sum(latencies) / 1000.0)
    throughput = (ok_calls / denom_s) if denom_s > 0 else None
    status = _stage_status(ok_calls, errors)
    return _ok(
        case_set_version=case_ver,
        case_hash=case_hash,
        fingerprint=fp,
        seed=seed,
        n=len(test),
        model_name=safe_model,
        file_or_quant=clean_quant,
        server=clean_server,
        server_version=clean_version,
        p50_ms=median(latencies),
        p95_ms=_p95(latencies),
        throughput_value=throughput,
        throughput_unit="req/s",
        peak_memory_gb=None,
        status=status,
        quality={
            "metric": "skill_acc",
            "score": m.get("skill_acc"),
            "skill_recall": m.get("skill_recall"),
            "wrong_skill_rate": m.get("wrong_skill_rate"),
            "false_fast_path_rate": m.get("false_fast_path_rate"),
            "param_exact": m.get("param_exact"),
            "ambiguity_detection": m.get("ambiguity_detection"),
            "errors": errors,
        },
        extra={
            "dev_n": len(dev),
            "limit": limit,
            "total_wall_s": round(total_s, 3),
            "warmup": True,
        },
    )


def _load_stt_manifest(cases_dir: Path) -> list[tuple[bytes, int, str]]:
    manifest = cases_dir / "manifest.jsonl"
    if not manifest.is_file():
        raise ValueError("missing manifest.jsonl")
    root = cases_dir.resolve()
    items: list[tuple[bytes, int, str]] = []
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rel = str(row.get("wav") or "")
        text = str(row.get("text") or "")
        target = (root / rel).resolve()
        if not rel or root not in target.parents or not target.is_file():
            raise ValueError("invalid wav entry in manifest")
        with wave.open(str(target), "rb") as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != wyoming_client.WIRE_RATE:
                raise ValueError(f"expected {wyoming_client.WIRE_RATE} Hz mono 16-bit PCM wav")
            items.append((wf.readframes(wf.getnframes()), wf.getframerate(), text))
    if not items:
        raise ValueError("empty STT manifest")
    return items


def _wyoming_transcribe_client(
    host: str,
    port: int,
    pcm: bytes,
    *,
    language: str = "en",
    timeout: float = 60.0,
    client_factory: Callable[[str, int], Any] | None = None,
) -> tuple[str, float]:
    """Transcribe 16 kHz mono 16-bit PCM via the product's ``onmysayso_client.wyoming_client.WyomingTranscriber``."""
    kwargs: dict[str, Any] = {"language": language, "timeout": timeout}
    if client_factory is not None:
        kwargs["client_factory"] = client_factory
    client = wyoming_client.WyomingTranscriber(host, port, **kwargs)
    t0 = time.perf_counter()
    res = asyncio.run(client.transcribe_with_hints(pcm))
    return res.text, round((time.perf_counter() - t0) * 1000.0, 1)


def _wyoming_synthesize_client(
    host: str,
    port: int,
    text: str,
    *,
    voice: str | None = None,
    timeout: float = 60.0,
    client_factory: Callable[[str, int], Any] | None = None,
) -> tuple[bytes, int, int, int, float | None, float]:
    """Synthesize text via the product's ``onmysayso_client.wyoming_client.WyomingSynthesizer``."""
    kwargs: dict[str, Any] = {"voice": voice, "accept_server_format": True, "timeout": timeout}
    if client_factory is not None:
        kwargs["client_factory"] = client_factory
    synth = wyoming_client.WyomingSynthesizer(host, port, **kwargs)
    t0 = time.perf_counter()
    ttfa_ms: float | None = None
    chunks: list[bytes] = []

    async def _run() -> None:
        nonlocal ttfa_ms
        async for chunk in synth.synthesize_pcm(text):
            if ttfa_ms is None and chunk:
                ttfa_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            chunks.append(chunk)

    asyncio.run(_run())
    pcm = b"".join(chunks)
    if not pcm:
        raise ValueError("empty_tts_audio")
    rate, channels, width = synth.audio_format or (0, 0, 0)
    return pcm, rate, width, channels, ttfa_ms, round((time.perf_counter() - t0) * 1000.0, 1)


def run_stt_stage(
    *,
    wyoming: str | None = None,
    cases_dir: Path | None = None,
    model: str | None = None,
    quant: str | None = None,
    server: str | None = None,
    server_version: str | None = None,
    language: str = "en",
    seed: int = DEFAULT_SEED,
    transcribe_fn: Callable[[bytes, int], tuple[str, float]] | None = None,
) -> dict[str, Any]:
    has_dir = cases_dir is not None
    case_ver = CASE_SET_VERSIONS["stt_dir" if has_dir else "stt_synthetic"]
    clean_model = _sanitize_model_name(model, "stt_model") if model is not None else "wyoming-stt"
    clean_quant = _validate_caller_tag(quant, "stt_quant")
    clean_server = _validate_caller_tag(server, "stt_server")
    clean_version = _validate_caller_tag(server_version, "stt_server_version")
    clean_lang = _validate_caller_tag(language, "stt_language") or "en"
    if not wyoming and transcribe_fn is None:
        return _skip("stt", case_ver, seed, "no_stt_target")
    if transcribe_fn is None:
        try:
            host, port = _parse_host_port(wyoming or "")
        except ValueError:
            return _skip("stt", case_ver, seed, "invalid_wyoming_target")

        def _call(pcm: bytes, sr: int) -> tuple[str, float]:
            if sr != wyoming_client.WIRE_RATE:
                raise ValueError(f"unsupported sample rate {sr}")
            return _wyoming_transcribe_client(host, port, pcm, language=clean_lang)

        fn = _call
    else:
        fn = transcribe_fn
    if cases_dir is not None:
        try:
            clips = _load_stt_manifest(cases_dir)
        except (OSError, ValueError, wave.Error, EOFError) as exc:
            return _skip("stt", case_ver, seed, _exc_reason("stt_manifest_failed", exc))
        case_hash = _stt_dir_case_hash(clips)
    else:
        clips = [
            (_float_to_pcm16(generate_synthetic_speech(d, seed + i, f0_hz=f0)), 16000, "")
            for i, (d, f0) in enumerate(zip(STT_SYNTHETIC_DURS, STT_SYNTHETIC_F0S, strict=True))
        ]
        case_hash = _stt_synthetic_case_hash(seed)
    fp = compute_stage_fingerprint(
        "stt",
        case_set_version=case_ver,
        case_hash=case_hash,
        seed=seed,
        settings={"language": clean_lang, "has_dir": has_dir},
        code_hash=_stage_code_hash("stt"),
    )

    # One uncounted warm-up request.
    _try_warmup(lambda: fn(clips[0][0], clips[0][1]))

    latencies: list[float] = []
    ok_audio_s = 0.0
    wall_ms = 0.0
    wers: list[float] = []
    exact = 0
    ok_calls = 0
    errors = 0
    for pcm, sr, ref in clips:
        clip_audio_s = (len(pcm) / 2) / sr
        try:
            hyp, elapsed_ms = fn(pcm, sr)
            if isinstance(elapsed_ms, bool) or not isinstance(elapsed_ms, (int, float)) or not math.isfinite(elapsed_ms) or elapsed_ms < 0:
                raise ValueError("invalid_latency")
        except Exception:  # noqa: BLE001 - count per-call failure as wrong without discarding finished clips
            errors += 1
            if has_dir:
                wers.append(1.0)
            continue
        ok_calls += 1
        ok_audio_s += clip_audio_s
        latencies.append(float(elapsed_ms))
        wall_ms += float(elapsed_ms)
        if has_dir:
            w = word_error_rate(ref, hyp)
            wers.append(w)
            if w == 0.0:
                exact += 1
    srv = clean_server or ("wyoming" if wyoming else None)
    if ok_calls == 0:
        return _failed(
            case_ver, seed, "all_calls_failed",
            n=len(clips), model_name=clean_model or "wyoming-stt",
            file_or_quant=clean_quant, server=srv, server_version=clean_version,
            case_hash=case_hash, fingerprint=fp, errors=errors,
            extra={"audio_s": round(ok_audio_s, 2), "language": clean_lang, "warmup": True},
        )
    xrt = (ok_audio_s / (wall_ms / 1000.0)) if wall_ms > 0 else None
    if has_dir:
        mean_wer = round(sum(wers) / len(clips), 4)
        quality: dict[str, Any] = {
            "metric": "1-wer",
            "score": round(max(0.0, 1.0 - mean_wer), 4),
            "wer": mean_wer,
            "exact_match_rate": round(exact / len(clips), 4),
            "errors": errors,
        }
    else:
        quality = {
            "metric": "timing_probe_only",
            "score": None,
            "errors": errors,
            "note": "synthetic waveform timing probe only; no quality score",
        }
    return _ok(
        case_set_version=case_ver,
        case_hash=case_hash,
        fingerprint=fp,
        seed=seed,
        n=len(clips),
        model_name=clean_model or "wyoming-stt",
        file_or_quant=clean_quant,
        server=srv,
        server_version=clean_version,
        p50_ms=median(latencies),
        p95_ms=_p95(latencies),
        throughput_value=xrt,
        throughput_unit="xRT",
        peak_memory_gb=None,
        status=_stage_status(ok_calls, errors),
        quality=quality,
        extra={"audio_s": round(ok_audio_s, 2), "language": clean_lang, "warmup": True},
    )


def run_tts_stage(
    *,
    wyoming: str | None = None,
    voice: str | None = None,
    model: str | None = None,
    quant: str | None = None,
    server: str | None = None,
    server_version: str | None = None,
    seed: int = DEFAULT_SEED,
    synthesize_fn: Callable[[str], tuple[bytes, int, int, int, float | None, float]] | None = None,
) -> dict[str, Any]:
    case_ver = CASE_SET_VERSIONS["tts"]
    case_hash = _tts_case_hash()
    fp = compute_stage_fingerprint(
        "tts",
        case_set_version=case_ver,
        case_hash=case_hash,
        seed=seed,
        settings={},
        code_hash=_stage_code_hash("tts"),
    )
    clean_voice = _validate_caller_tag(voice, "tts_voice")
    clean_model = _sanitize_model_name(model, "tts_model") if model is not None else (clean_voice or "wyoming-tts")
    clean_quant = _validate_caller_tag(quant, "tts_quant")
    clean_server = _validate_caller_tag(server, "tts_server")
    clean_version = _validate_caller_tag(server_version, "tts_server_version")
    if not wyoming and synthesize_fn is None:
        return _skip("tts", case_ver, seed, "no_tts_target", case_hash=case_hash, fingerprint=fp)
    if synthesize_fn is None:
        try:
            host, port = _parse_host_port(wyoming or "")
        except ValueError:
            return _skip("tts", case_ver, seed, "invalid_wyoming_target", case_hash=case_hash, fingerprint=fp)

        def _call(text: str) -> tuple[bytes, int, int, int, float | None, float]:
            return _wyoming_synthesize_client(host, port, text, voice=clean_voice)

        fn = _call
    else:
        fn = synthesize_fn

    # One uncounted warm-up request.
    _try_warmup(lambda: fn(TTS_PHRASES[0]))

    latencies: list[float] = []
    ttfas: list[float] = []
    total_audio_s = 0.0
    total_wall_ms = 0.0
    non_empty = no_clip = signal_ok = errors = 0
    for phrase in TTS_PHRASES:
        try:
            pcm, rate, width, channels, ttfa_ms, total_ms = fn(phrase)
            if isinstance(total_ms, bool) or not isinstance(total_ms, (int, float)) or not math.isfinite(total_ms) or total_ms < 0:
                raise ValueError("invalid_latency")
        except Exception:  # noqa: BLE001 - count per-call failure without discarding finished phrases
            errors += 1
            continue
        dur_s, ne, nc, ok = _pcm_signal_stats(pcm, rate, width, channels)
        if not pcm or not ne:
            errors += 1
            continue
        total_audio_s += dur_s
        total_wall_ms += float(total_ms)
        latencies.append(float(total_ms))
        if ttfa_ms is not None and not isinstance(ttfa_ms, bool) and isinstance(ttfa_ms, (int, float)) and math.isfinite(ttfa_ms) and ttfa_ms >= 0:
            ttfas.append(float(ttfa_ms))
        non_empty += int(ne)
        no_clip += int(nc)
        signal_ok += int(ok)
    n = len(TTS_PHRASES)
    srv = clean_server or ("wyoming" if wyoming else None)
    if not latencies:
        return _failed(
            case_ver, seed, "all_calls_failed",
            n=n, model_name=clean_model or "wyoming-tts",
            file_or_quant=clean_quant, server=srv, server_version=clean_version,
            case_hash=case_hash, fingerprint=fp, errors=errors, extra={"warmup": True},
        )
    xrt = (total_audio_s / (total_wall_ms / 1000.0)) if total_wall_ms > 0 else None
    return _ok(
        case_set_version=case_ver,
        case_hash=case_hash,
        fingerprint=fp,
        seed=seed,
        n=n,
        model_name=clean_model or "wyoming-tts",
        file_or_quant=clean_quant,
        server=srv,
        server_version=clean_version,
        p50_ms=median(latencies),
        p95_ms=_p95(latencies),
        throughput_value=xrt,
        throughput_unit="xRT",
        peak_memory_gb=None,
        status=_stage_status(len(latencies), errors),
        quality={
            "metric": "signal_ok_rate",
            "score": round(signal_ok / n, 4),
            "non_empty_rate": round(non_empty / n, 4),
            "no_clip_rate": round(no_clip / n, 4),
            "errors": errors,
        },
        extra={
            "audio_s": round(total_audio_s, 2),
            "ttfa_ms_p50": _clean_num(median(ttfas), 2),
            "ttfa_ms_p95": _clean_num(_p95(ttfas), 2),
            "warmup": True,
        },
    )


def _load_speaker_embedder(model: str, num_threads: int) -> tuple[Callable[[np.ndarray], np.ndarray], str]:
    if model not in SPEAKER_MODELS:
        raise LookupError("unknown_speaker_model")
    vendor = speaker_embedders.vendor_dir()
    if model in speaker_embedders.SHERPA:
        weights = vendor / "sherpa-models" / speaker_embedders.SHERPA[model]
        if not weights.is_file():
            raise FileNotFoundError("speaker_weights_missing")
        server = "sherpa-onnx" if model == "campplus" else "onnxruntime"
    elif model == "ecapa":
        weights = vendor / "wespeaker-ecapa" / "voxceleb_ECAPA512.onnx"
        if not weights.is_file():
            raise FileNotFoundError("speaker_weights_missing")
        server = "onnxruntime"
    else:
        weights = vendor / "redimnet2" / f"{model.split('_')[1]}-vox2-lm.pt"
        if not weights.is_file():
            raise FileNotFoundError("speaker_weights_missing")
        server = "torch"
    fn = speaker_embedders.load_embedder(model, num_threads=num_threads)
    return fn, server


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0 or not math.isfinite(na) or not math.isfinite(nb):
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def run_speaker_stage(
    *,
    model: str | None = None,
    quant: str | None = None,
    server: str | None = None,
    server_version: str | None = None,
    threads: int = 1,
    seed: int = DEFAULT_SEED,
    embed_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, Any]:
    case_ver = CASE_SET_VERSIONS["speaker_embedding"]
    case_hash = _speaker_case_hash(seed)
    fp = compute_stage_fingerprint(
        "speaker_embedding",
        case_set_version=case_ver,
        case_hash=case_hash,
        seed=seed,
        settings={"threads": threads},
        code_hash=_stage_code_hash("speaker_embedding"),
    )
    clean_model = _sanitize_model_name(model, "speaker_model") if model is not None else None
    clean_quant = _validate_caller_tag(quant, "speaker_quant")
    clean_server = _validate_caller_tag(server, "speaker_server")
    clean_version = _validate_caller_tag(server_version, "speaker_server_version")
    if not clean_model and embed_fn is None:
        return _skip("speaker_embedding", case_ver, seed, "no_speaker_model", case_hash=case_hash, fingerprint=fp)
    detected_server = clean_server
    if embed_fn is None:
        try:
            fn, inferred_server = _load_speaker_embedder(clean_model or "", threads)
            detected_server = clean_server or inferred_server
        except LookupError:
            return _skip("speaker_embedding", case_ver, seed, "unknown_speaker_model", case_hash=case_hash, fingerprint=fp)
        except ImportError:
            return _skip("speaker_embedding", case_ver, seed, "speaker_deps_missing", case_hash=case_hash, fingerprint=fp)
        except FileNotFoundError:
            return _skip("speaker_embedding", case_ver, seed, "speaker_weights_missing", case_hash=case_hash, fingerprint=fp)
        except Exception as exc:  # noqa: BLE001 - corrupt ONNX/sherpa models raise arbitrary runtime errors
            return _skip("speaker_embedding", case_ver, seed, _exc_reason("speaker_load_failed", exc), case_hash=case_hash, fingerprint=fp)
    else:
        fn = embed_fn
    probes = [
        (v, generate_synthetic_speech(dur, seed + v * 10 + j, f0_hz=f0), dur)
        for v, f0 in enumerate(SPEAKER_SYNTHETIC_F0S)
        for j, dur in enumerate(SPEAKER_SYNTHETIC_DURS)
    ]

    # One uncounted warm-up request.
    _try_warmup(lambda: fn(probes[0][1]))

    latencies: list[float] = []
    embeddings: list[tuple[int, np.ndarray]] = []
    ok_audio_s = 0.0
    wall_ms = 0.0
    finite_ok = errors = 0
    dim: int | None = None
    for voice_id, wave_f32, dur in probes:
        t0 = time.perf_counter()
        try:
            emb = np.asarray(fn(wave_f32), dtype=np.float64).ravel()
        except Exception:  # noqa: BLE001 - count per-call failure without discarding finished probes
            errors += 1
            continue
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        norm = float(np.linalg.norm(emb)) if emb.size > 0 else 0.0
        if emb.size == 0 or not bool(np.all(np.isfinite(emb))) or not math.isfinite(norm) or norm <= 0.0:
            errors += 1
            continue
        ok_audio_s += dur
        latencies.append(elapsed_ms)
        wall_ms += elapsed_ms
        finite_ok += 1
        dim = int(emb.size)
        embeddings.append((voice_id, emb))
    if not latencies:
        return _failed(
            case_ver, seed, "all_calls_failed",
            n=len(probes), model_name=clean_model or "custom-embedder",
            file_or_quant=clean_quant or ("fp32" if clean_model == "ecapa" else None),
            server=detected_server, server_version=clean_version,
            case_hash=case_hash, fingerprint=fp, errors=errors, extra={"audio_s": round(ok_audio_s, 2), "threads": threads, "warmup": True},
        )
    same_sims: list[float] = []
    diff_sims: list[float] = []
    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            vi, ei = embeddings[i]
            vj, ej = embeddings[j]
            sim = _cosine(ei, ej)
            (same_sims if vi == vj else diff_sims).append(sim)
    gap = round(float(np.mean(same_sims) - np.mean(diff_sims)), 4) if same_sims and diff_sims else None
    xrt = (ok_audio_s / (wall_ms / 1000.0)) if wall_ms > 0 else None
    return _ok(
        case_set_version=case_ver,
        case_hash=case_hash,
        fingerprint=fp,
        seed=seed,
        n=len(probes),
        model_name=clean_model or "custom-embedder",
        file_or_quant=clean_quant or ("fp32" if clean_model == "ecapa" else None),
        server=detected_server,
        server_version=clean_version,
        p50_ms=median(latencies),
        p95_ms=_p95(latencies),
        throughput_value=xrt,
        throughput_unit="xRT",
        peak_memory_gb=None,
        status=_stage_status(len(latencies), errors),
        quality={
            "metric": "finite_rate",
            "score": round(finite_ok / len(probes), 4),
            "dim": dim,
            "same_minus_diff_cosine": gap,
            "errors": errors,
            "note": "synthetic waveform sanity check; not real speaker EER",
        },
        extra={"audio_s": round(ok_audio_s, 2), "threads": threads, "warmup": True},
    )


def e2e_timeout_s(
    num_cases: int,
    *,
    per_case_s: float = E2E_TIMEOUT_PER_CASE_S,
    base_s: float = E2E_TIMEOUT_BASE_S,
) -> float:
    """Scale end-to-end child timeout linearly with the number of cases."""
    n = max(1, int(num_cases))
    return max(base_s, base_s + n * per_case_s)


def _is_e2e_blocked_env(name: str) -> bool:
    up = name.upper()
    return up.startswith(_E2E_BLOCKED_ENV_PREFIXES) or up.endswith(_E2E_BLOCKED_ENV_SUFFIXES)


def _clean_e2e_env(environ: dict[str, str], *, keep_keys: Sequence[str] = ()) -> dict[str, str]:
    explicit = {k for k in keep_keys if k and not _is_e2e_blocked_env(k)}
    out: dict[str, str] = {}
    for k, v in environ.items():
        if _is_e2e_blocked_env(k):
            continue
        if k in _E2E_KEEP_ENV_EXACT or k.startswith(_E2E_KEEP_ENV_PREFIXES) or k in explicit:
            out[k] = v
    return out


def _probe_e2e_case_count(runner_path: Path, env: dict[str, str]) -> int:
    try:
        res = subprocess.run(
            [sys.executable, str(runner_path), "--case-count"],
            capture_output=True, text=True, env=env, timeout=15, check=False,
        )
        if res.returncode == 0:
            val = int(res.stdout.strip())
            if val > 0:
                return val
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    return E2E_DEFAULT_CASE_COUNT


def _partial_from_cases_jsonl(progress_path: Path, *, fallback_total: int, decision_mode: str, decision_model: str | None) -> dict[str, Any] | None:
    if not progress_path.is_file():
        return None
    meta: dict[str, Any] = {}
    case_rows: list[dict[str, Any]] = []
    try:
        lines = progress_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        if isinstance(obj.get("_meta"), dict):
            meta = obj["_meta"]
        elif isinstance(obj.get("_case"), dict):
            case_rows.append(obj["_case"])
    if not case_rows:
        return None

    total = max(len(case_rows), int(meta.get("total_cases") or fallback_total))
    finished = len(case_rows)
    completed = sum(1 for r in case_rows if r.get("outcome") == "complete")
    errors = sum(1 for r in case_rows if r.get("outcome") not in ("complete", "ignored")) + max(0, total - finished)
    dec_calls = sum(int(r.get("decision_calls") or 0) for r in case_rows)
    dec_failures = sum(int(r.get("decision_failures") or 0) for r in case_rows)
    blocked = sum(int(r.get("blocked_egress_attempts") or 0) for r in case_rows)
    no_chat_count = sum(1 for r in case_rows if r.get("no_chat_model_ok"))
    skill_handled_count = sum(1 for r in case_rows if r.get("skill_handled_ok"))
    skill_expected = [r for r in case_rows if r.get("expected") == "skill"]
    skill_expected_no_chat = sum(1 for r in skill_expected if r.get("no_chat_model_ok"))
    handons: list[dict[str, str | None]] = []
    wrong_picks: list[dict[str, str | None]] = []
    step_samples: dict[str, list[float]] = {}
    for r in case_rows:
        ms = r.get("ms")
        if isinstance(ms, dict):
            for sk, sv in ms.items():
                if isinstance(sv, (int, float)) and not isinstance(sv, bool):
                    step_samples.setdefault(str(sk), []).append(float(sv))
        if r.get("wrong_pick"):
            wrong_picks.append({
                "case_id": r.get("id"),
                "expected": r.get("expected"),
                "expected_skill": r.get("expected_skill"),
                "picked_skill": r.get("skill"),
                "via": r.get("via"),
                "reason": r.get("handon_reason") or "wrong_pick",
            })
        elif r.get("expected") == "skill" and (r.get("needed_chat_model") or not r.get("skill_handled_ok")):
            handons.append({
                "case_id": r.get("id"),
                "expected_skill": r.get("expected_skill"),
                "via": r.get("via"),
                "reason": r.get("handon_reason") or "fell_through_to_chat_model",
            })
    step_latency_ms: dict[str, dict[str, float | int | None]] = {}
    for sk, vals in step_samples.items():
        med = median(vals)
        p95 = _p95(vals)
        step_latency_ms[sk] = {
            "p50_ms": round(med, 2) if med is not None else None,
            "p95_ms": round(float(p95), 2) if p95 is not None else None,
            "n": len(vals),
        }
    return {
        "case_set_version": meta.get("case_set_version") or CASE_SET_VERSIONS["end_to_end"],
        "case_hash": meta.get("case_hash"),
        "runner_hash": meta.get("runner_hash"),
        "sources_hash": meta.get("sources_hash"),
        "decision_mode": meta.get("decision_mode") or decision_mode,
        "decision_model": meta.get("decision_model") or decision_model,
        "decision_calls": dec_calls,
        "decision_failures": dec_failures,
        "blocked_egress_attempts": blocked,
        "timed_out": True,
        "n": total,
        "completed": completed,
        "errors": errors,
        "no_chat_model_count": no_chat_count,
        "no_chat_model_rate": round(no_chat_count / finished, 4) if finished else None,
        "skill_handled_count": skill_handled_count,
        "skill_handled_rate": round(skill_handled_count / finished, 4) if finished else None,
        "skill_expected_n": len(skill_expected),
        "skill_expected_no_chat": skill_expected_no_chat,
        "wrong_pick_count": len(wrong_picks),
        "wrong_pick_rate": round(len(wrong_picks) / finished, 4) if finished else None,
        "wrong_picks": wrong_picks,
        "skill_handons": handons,
        "step_latency_ms": step_latency_ms,
        "cases": case_rows,
    }


def _run_e2e_subprocess(
    runner_path: Path,
    *,
    chat_url: str,
    chat_model: str,
    chat_api_key_env: str | None,
    decision_url: str | None,
    decision_model: str | None,
    decision_api_key_env: str | None,
    timeout_s: float | None = None,
    case_count: int | None = None,
) -> dict[str, Any]:
    keep_keys = [k for k in (chat_api_key_env, decision_api_key_env) if k and not _is_e2e_blocked_env(k)]
    env = _clean_e2e_env(dict(os.environ), keep_keys=keep_keys)
    eff_count = case_count if case_count is not None and case_count > 0 else _probe_e2e_case_count(runner_path, env)
    eff_timeout = timeout_s if timeout_s is not None else e2e_timeout_s(eff_count)
    decision_mode = "local" if (decision_url and decision_model) else "off"

    with tempfile.TemporaryDirectory(prefix="onmysayso-e2e-out-") as td:
        progress_path = Path(td) / "cases.jsonl"
        cmd = [
            sys.executable, str(runner_path),
            "--chat-url", chat_url,
            "--chat-model", chat_model,
            "--cases-out", str(progress_path),
        ]
        if chat_api_key_env and chat_api_key_env in env:
            cmd.extend(["--chat-api-key-env", chat_api_key_env])
        if decision_url and decision_model:
            cmd.extend(["--decision-url", decision_url, "--decision-model", decision_model])
            if decision_api_key_env and decision_api_key_env in env:
                cmd.extend(["--decision-api-key-env", decision_api_key_env])
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=eff_timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            partial = _partial_from_cases_jsonl(
                progress_path,
                fallback_total=eff_count,
                decision_mode=decision_mode,
                decision_model=decision_model,
            )
            if partial is not None:
                return partial
            raise TimeoutError("e2e_timeout") from exc
        if proc.returncode != 0:
            partial = _partial_from_cases_jsonl(
                progress_path,
                fallback_total=eff_count,
                decision_mode=decision_mode,
                decision_model=decision_model,
            )
            if partial is not None:
                partial["timed_out"] = False
                return partial
            raise RuntimeError(f"e2e_exit_{proc.returncode}")
        return json.loads(proc.stdout)


def _sanitize_e2e_tag(val: Any) -> str | None:
    if not isinstance(val, str) or not val or val in (".", ".."):
        return None
    if not _SAFE_REASON_RE.fullmatch(val) or _has_structural_leak(val):
        return None
    return val


def run_end_to_end_stage(
    *,
    chat_url: str | None,
    chat_model: str | None,
    chat_api_key_env: str | None = None,
    decision_backend: str | None = None,
    decision_url: str | None = None,
    decision_model: str | None = None,
    decision_api_key_env: str | None = None,
    quant: str | None = None,
    server: str | None = None,
    server_version: str | None = None,
    seed: int = DEFAULT_SEED,
    e2e_runner: Callable[..., dict[str, Any]] | None = None,
    runner_path: Path = DEFAULT_E2E_RUNNER,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    case_ver = CASE_SET_VERSIONS["end_to_end"]
    clean_model = _sanitize_model_name(chat_model, "chat_model") if chat_model is not None else None
    clean_quant = _validate_caller_tag(quant, "chat_quant")
    clean_server = _validate_caller_tag(server, "chat_server")
    clean_version = _validate_caller_tag(server_version, "chat_server_version")
    dec_model = decision_model
    if not dec_model and decision_backend and decision_backend.startswith("small_llm_oai="):
        dec_model = decision_backend.split("=", 1)[1]
    clean_dec_model = _sanitize_model_name(dec_model, "decision_model") if dec_model is not None else None
    if not chat_url:
        return _skip("end_to_end", case_ver, seed, "no_chat_url")
    if not clean_model:
        return _skip("end_to_end", case_ver, seed, "no_chat_model")
    if decision_backend and decision_backend.startswith(HOSTED_DECISION_PREFIXES):
        return _skip("end_to_end", case_ver, seed, "hosted_backend_excluded")
    if chat_api_key_env and chat_api_key_env not in os.environ:
        return _skip("end_to_end", case_ver, seed, "missing_api_key_env")
    if decision_api_key_env and decision_api_key_env not in os.environ:
        return _skip("end_to_end", case_ver, seed, "missing_api_key_env")
    if e2e_runner is None and not runner_path.is_file():
        return _skip("end_to_end", case_ver, seed, "no_core_runner")

    decision_mode = "local" if (decision_url and clean_dec_model) else "off"
    try:
        raw = (
            e2e_runner(
                chat_url=chat_url,
                chat_model=clean_model,
                chat_api_key_env=chat_api_key_env,
                decision_url=decision_url,
                decision_model=clean_dec_model,
                decision_api_key_env=decision_api_key_env,
            )
            if e2e_runner is not None
            else _run_e2e_subprocess(
                runner_path,
                chat_url=chat_url,
                chat_model=clean_model,
                chat_api_key_env=chat_api_key_env,
                decision_url=decision_url,
                decision_model=clean_dec_model,
                decision_api_key_env=decision_api_key_env,
                timeout_s=timeout_s,
            )
        )
    except Exception as exc:  # noqa: BLE001 - fixed reason + class name only
        return _failed(
            case_ver, seed, _exc_reason("e2e_failed", exc),
            model_name=clean_model, file_or_quant=clean_quant,
            server=clean_server, server_version=clean_version,
        )

    case_ver = _sanitize_e2e_tag(raw.get("case_set_version")) or case_ver
    c_hash = raw.get("case_hash") if isinstance(raw.get("case_hash"), str) and _SAFE_HASH_RE.fullmatch(raw["case_hash"]) else None
    r_hash = raw.get("runner_hash") if isinstance(raw.get("runner_hash"), str) and _SAFE_HASH_RE.fullmatch(raw["runner_hash"]) else None
    s_hash = raw.get("sources_hash") if isinstance(raw.get("sources_hash"), str) and _SAFE_HASH_RE.fullmatch(raw["sources_hash"]) else None
    eff_dec_mode = raw.get("decision_mode") if raw.get("decision_mode") in E2E_DECISION_MODES else decision_mode
    raw_dec_model = raw.get("decision_model")
    eff_dec_model: str | None = None
    if eff_dec_mode == "local":
        cand_dec = raw_dec_model if isinstance(raw_dec_model, str) and raw_dec_model else clean_dec_model
        if cand_dec:
            try:
                eff_dec_model = _sanitize_model_name(cand_dec, "decision_model")
            except ValueError:
                eff_dec_model = clean_dec_model
    fp = compute_stage_fingerprint(
        "end_to_end",
        case_set_version=case_ver,
        case_hash=c_hash,
        seed=seed,
        settings={"decision_mode": eff_dec_mode, "decision_model": eff_dec_model},
        code_hash=_stage_code_hash("end_to_end", extra_code_hash=s_hash or r_hash),
    )

    n = int(raw.get("n") or 0)
    completed = int(raw.get("completed") or 0)
    errors = int(raw.get("errors") or 0)
    dec_calls = max(0, int(raw.get("decision_calls") or 0))
    dec_failures = max(0, int(raw.get("decision_failures") or 0))
    blocked_egress = max(0, int(raw.get("blocked_egress_attempts") or 0))
    timed_out = bool(raw.get("timed_out", False))
    raw_steps_val = raw.get("step_latency_ms")
    raw_steps: dict[str, Any] = raw_steps_val if isinstance(raw_steps_val, dict) else {}
    step_latency: dict[str, dict[str, Any]] = {}
    for k, val in raw_steps.items():
        if not isinstance(k, str) or not _SAFE_TAG_RE.fullmatch(k) or not isinstance(val, dict):
            continue
        sn = int(val.get("n") or 0)
        step_latency[k] = {
            "p50_ms": _clean_num(val.get("p50_ms"), 2),
            "p95_ms": _clean_num(val.get("p95_ms"), 2) if sn >= MIN_P95_SAMPLES else None,
            "n": sn,
        }
    total_step = step_latency.get("core_total") or {}
    raw_handons_val = raw.get("skill_handons")
    raw_handons: list[Any] = raw_handons_val if isinstance(raw_handons_val, list) else []
    handons: list[dict[str, str | None]] = []
    for item in raw_handons:
        if not isinstance(item, dict):
            continue
        cid = _sanitize_e2e_tag(item.get("case_id"))
        if not cid:
            continue
        handons.append({
            "case_id": cid,
            "expected_skill": _sanitize_e2e_tag(item.get("expected_skill")),
            "via": _sanitize_e2e_tag(item.get("via")) or "unknown",
            "reason": _sanitize_e2e_tag(item.get("reason")) or "unknown",
        })
    raw_wrong_val = raw.get("wrong_picks")
    raw_wrong: list[Any] = raw_wrong_val if isinstance(raw_wrong_val, list) else []
    wrong_picks: list[dict[str, str | None]] = []
    for item in raw_wrong:
        if not isinstance(item, dict):
            continue
        cid = _sanitize_e2e_tag(item.get("case_id"))
        if not cid:
            continue
        exp_kind = str(item.get("expected") or "chat")
        wrong_picks.append({
            "case_id": cid,
            "expected": exp_kind if exp_kind in E2E_EXPECTED_KINDS else "chat",
            "expected_skill": _sanitize_e2e_tag(item.get("expected_skill")),
            "picked_skill": _sanitize_e2e_tag(item.get("picked_skill")),
            "via": _sanitize_e2e_tag(item.get("via")) or "unknown",
            "reason": _sanitize_e2e_tag(item.get("reason")) or "wrong_pick",
        })
    raw_cases_val = raw.get("cases")
    raw_cases: list[Any] = raw_cases_val if isinstance(raw_cases_val, list) else []
    e2e_cases: list[dict[str, Any]] = []
    total_ms = 0.0
    for c in raw_cases:
        if not isinstance(c, dict):
            continue
        cid = _sanitize_e2e_tag(c.get("id"))
        if not cid:
            continue
        c_ms_val = c.get("ms")
        c_ms: dict[str, Any] = c_ms_val if isinstance(c_ms_val, dict) else {}
        ct_val = c_ms.get("core_total")
        if isinstance(ct_val, (int, float)) and not isinstance(ct_val, bool):
            total_ms += float(ct_val)
        tools = [t for x in (c.get("tools") or []) if (t := _sanitize_e2e_tag(x))]
        fields = [f for x in (c.get("fields") or []) if (f := _sanitize_e2e_tag(x))]
        exp = str(c.get("expected") or "chat")
        e2e_cases.append({
            "id": cid,
            "expected": exp if exp in E2E_EXPECTED_KINDS else "chat",
            "expected_skill": _sanitize_e2e_tag(c.get("expected_skill")),
            "via": _sanitize_e2e_tag(c.get("via")) or "unknown",
            "skill": _sanitize_e2e_tag(c.get("skill")),
            "tools": tools,
            "fields": fields,
            "handon_reason": _sanitize_e2e_tag(c.get("handon_reason")),
            "needed_chat_model": bool(c.get("needed_chat_model", True)),
            "expected_result_ok": bool(c.get("expected_result_ok", False)),
            "wrong_pick": bool(c.get("wrong_pick", False)),
            "skill_handled_ok": bool(c.get("skill_handled_ok", False)),
            "no_chat_model_ok": bool(c.get("no_chat_model_ok", False)),
            "decision_calls": max(0, int(c.get("decision_calls") or 0)),
            "decision_failures": max(0, int(c.get("decision_failures") or 0)),
            "blocked_egress_attempts": max(0, int(c.get("blocked_egress_attempts") or 0)),
            "outcome": _sanitize_e2e_tag(c.get("outcome")) or "unknown",
            "reply_non_empty": bool(c.get("reply_non_empty", False)),
            "reply_chars": max(0, int(c.get("reply_chars") or 0)),
        })
    if completed == 0:
        return _failed(
            case_ver, seed, "egress_blocked" if blocked_egress > 0 else "all_calls_failed",
            n=n, model_name=clean_model, file_or_quant=clean_quant,
            server=clean_server, server_version=clean_version,
            case_hash=c_hash, fingerprint=fp, errors=errors + blocked_egress or n,
            extra={
                "decision_mode": eff_dec_mode,
                "decision_model": eff_dec_model,
                "runner_hash": r_hash,
                "sources_hash": s_hash,
                "timed_out": timed_out,
                "warmup": False,
            },
        )
    if blocked_egress > 0:
        status, reason = "failed", "egress_blocked"
    elif eff_dec_mode == "local" and dec_calls > 0 and dec_failures >= dec_calls:
        status, reason = "failed", "decision_all_failed"
    elif timed_out:
        status, reason = "partial", "e2e_timeout"
    elif eff_dec_mode == "local" and dec_failures > 0:
        status, reason = "partial", "decision_partial"
    else:
        status, reason = _stage_status(completed, errors), None
    total_errors = errors + dec_failures + blocked_egress
    wall_s = total_ms / 1000.0
    tp = (completed / wall_s) if wall_s > 0 else None
    no_chat_rate = _clean_num(raw.get("no_chat_model_rate"), 4)
    skill_rate = _clean_num(raw.get("skill_handled_rate"), 4)
    wrong_pick_count = len(wrong_picks) if raw_wrong else max(0, int(raw.get("wrong_pick_count") or 0))
    wrong_pick_rate = _clean_num(raw.get("wrong_pick_rate"), 4)
    return _ok(
        case_set_version=case_ver,
        case_hash=c_hash,
        fingerprint=fp,
        seed=seed,
        n=n,
        model_name=clean_model,
        file_or_quant=clean_quant,
        server=clean_server,
        server_version=clean_version,
        p50_ms=total_step.get("p50_ms"),
        p95_ms=total_step.get("p95_ms"),
        throughput_value=tp,
        throughput_unit="req/s",
        peak_memory_gb=None,
        status=status,
        reason=reason,
        quality={
            "metric": "no_chat_model_rate",
            "score": no_chat_rate,
            "no_chat_model_rate": no_chat_rate,
            "skill_handled_rate": skill_rate,
            "skill_expected_n": int(raw.get("skill_expected_n") or 0),
            "skill_expected_no_chat": int(raw.get("skill_expected_no_chat") or 0),
            "wrong_pick_count": wrong_pick_count,
            "wrong_pick_rate": wrong_pick_rate,
            "decision_calls": dec_calls,
            "decision_failures": dec_failures,
            "blocked_egress_attempts": blocked_egress,
            "errors": total_errors,
        },
        extra={
            "decision_mode": eff_dec_mode,
            "decision_model": eff_dec_model,
            "runner_hash": r_hash,
            "sources_hash": s_hash,
            "step_latency_ms": step_latency,
            "skill_handons": handons,
            "wrong_picks": wrong_picks,
            "e2e_cases": e2e_cases,
            "timed_out": timed_out,
            "total_wall_s": round(wall_s, 3),
            "warmup": False,
        },
    )


def build_report(
    stage_results: dict[str, dict[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
    label: str | None = None,
    hardware: dict[str, Any] | None = None,
    commit: str | None = None,
    commit_dirty: bool | None = None,
    extra_banned: Iterable[str] = (),
) -> dict[str, Any]:
    """Assemble and privacy-check one complete hardware benchmark report from an allow-list of fields."""
    clean_label = _validate_caller_tag(label, "label", extra_banned=extra_banned)
    hw = _allow_hardware(hardware if hardware is not None else results.hardware_info())
    if commit is None and commit_dirty is None:
        commit, commit_dirty = results.git_commit()
    if commit is not None and not _SAFE_COMMIT_RE.fullmatch(commit):
        commit = None
    stages: dict[str, dict[str, Any]] = {}
    for name in STAGES:
        if name in stage_results:
            stages[name] = _sanitize_json(stage_results[name])
        else:
            stages[name] = _skip(name, _default_case_set_version(name), seed, "not_selected")
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "suite_version": SUITE_VERSION,
        "privacy_notice": PRIVACY_NOTICE,
        "ts": datetime.now(UTC).isoformat(),
        "label": clean_label,
        "seed": seed,
        "commit": commit,
        "commit_dirty": commit_dirty,
        "hardware": hw,
        "stages": stages,
    }
    assert_privacy_safe(report, extra_banned=extra_banned)
    return report


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _md_cell(val: Any) -> str:
    if val is None:
        return "—"
    cleaned = _CTRL_CHAR_RE.sub(" ", str(val))
    escaped = cleaned.translate(_MD_ESCAPE_TRANS)
    return _MD_EDGE_USCORE_RE.sub("&#95;", escaped)


def _fmt_num_raw(val: Any) -> str:
    if val is None:
        return "—"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            return "—"
        return f"{val:.3g}"
    if isinstance(val, int):
        return str(val)
    return str(val)


def _fmt_num(val: Any) -> str:
    raw = _fmt_num_raw(val)
    return "—" if raw == "—" else _md_cell(raw)


def _stage_model_cell(stage: Any) -> str:
    m = _as_dict(_as_dict(stage).get("model"))
    if not m:
        return "—"
    parts = [_md_cell(m.get("name") or "unknown")]
    if m.get("file_or_quant") is not None and m.get("file_or_quant") != "":
        parts.append(_md_cell(m["file_or_quant"]))
    srv_parts = [_md_cell(x) for x in (m.get("server"), m.get("server_version")) if x is not None and x != ""]
    if srv_parts:
        parts.append(f"({' '.join(srv_parts)})")
    return " ".join(parts)


def _stage_quality_cell(stage: Any) -> str:
    q = _as_dict(_as_dict(stage).get("quality"))
    if not q:
        return "—"
    metric = q.get("metric")
    score = q.get("score")
    if metric == "timing_probe_only" or score is None:
        return "—"
    return _md_cell(f"{metric or 'score'}={_fmt_num_raw(score)}")


def _stage_errors_cell(stage: Any) -> str:
    st = _as_dict(stage)
    if st.get("status") == "skipped":
        return "—"
    q = _as_dict(st.get("quality"))
    if q.get("errors") is not None:
        return _fmt_num(q["errors"])
    return "0"


def _stage_tp_cell(stage: Any) -> str:
    tp = _as_dict(_as_dict(stage).get("throughput"))
    if tp.get("value") is None:
        return "—"
    unit = tp.get("unit")
    text = f"{_fmt_num_raw(tp['value'])} {unit}".strip() if unit is not None else _fmt_num_raw(tp["value"])
    return _md_cell(text)


def _stage_lat_cell(stage: Any) -> str:
    lat = _as_dict(_as_dict(stage).get("latency"))
    if not lat:
        return "—"
    return f"{_fmt_num(lat.get('p50_ms'))} / {_fmt_num(lat.get('p95_ms'))}"


def _hw_label(report: Any) -> str:
    r = _as_dict(report)
    hw = _as_dict(r.get("hardware"))
    name = r.get("label") if r.get("label") is not None else (hw.get("chip") or "unknown")
    ram = f"{_fmt_num_raw(hw['ram_gb'])} GB" if hw.get("ram_gb") else ""
    parts = [x for x in (str(name), str(hw.get("os") or ""), ram) if x]
    return " · ".join(_md_cell(x) for x in parts) if parts else "—"


def _has_typed_mem(reports: Sequence[Any]) -> bool:
    for r in reports:
        stages = _as_dict(_as_dict(r).get("stages"))
        for name in STAGES:
            s = _as_dict(stages.get(name))
            if s.get("peak_memory_gb") is not None:
                return True
    return False


def _commit_cell(report: Any) -> str:
    r = _as_dict(report)
    c = r.get("commit")
    if not isinstance(c, str) or not c:
        return "—"
    short = c[:7]
    if r.get("commit_dirty") is True:
        short += "*"
    return _md_cell(short)


def _fp_cell(stage: Any) -> str:
    fp = _as_dict(stage).get("fingerprint")
    if not isinstance(fp, str) or not fp:
        return "—"
    return _md_cell(fp[:8])


def render_markdown(report: Any) -> str:
    r = _as_dict(report)
    hw = _as_dict(r.get("hardware"))
    stages = _as_dict(r.get("stages"))
    show_mem = _has_typed_mem([r])
    header = "| Stage | Status | Model | p50 / p95 (ms) | Throughput | "
    sep = "| --- | --- | --- | --- | --- | "
    if show_mem:
        header += "Server mem (GB, typed) | "
        sep += "--- | "
    header += "Quality | Errors | Fingerprint | Reason / notes |"
    sep += "--- | --- | --- | --- |"
    lines = [
        f"# Hardware benchmark ({_md_cell(r.get('suite_version'))})",
        "",
        f"> {_md_cell(r.get('privacy_notice', PRIVACY_NOTICE))}",
        "",
        f"- **Hardware:** {_md_cell(hw.get('chip', 'unknown'))} ({_md_cell(hw.get('arch', 'unknown'))}, {_fmt_num(hw.get('ram_gb', 0))} GB RAM)",
        f"- **OS:** {_md_cell(hw.get('os', 'unknown'))}",
        f"- **GPU / Driver / Power:** {_md_cell(hw.get('gpu'))} / {_md_cell(hw.get('driver'))} / {_md_cell(hw.get('power_mode'))}",
        f"- **Commit:** {_commit_cell(r)}",
        f"- **Seed:** {_fmt_num(r.get('seed'))}",
        "",
        header,
        sep,
    ]
    for name in STAGES:
        s = _as_dict(stages.get(name))
        status = _md_cell(s.get("status", "skipped"))
        raw_note = s.get("reason") if s.get("reason") is not None else f"cases={s.get('case_set_version', '—')}, n={_fmt_num_raw(s.get('n', 0))}"
        note = _md_cell(raw_note)
        row = (
            f"| `{name}` | {status} | {_stage_model_cell(s)} | {_stage_lat_cell(s)} | "
            f"{_stage_tp_cell(s)} | "
        )
        if show_mem:
            row += f"{_fmt_num(s.get('peak_memory_gb'))} | "
        row += f"{_stage_quality_cell(s)} | {_stage_errors_cell(s)} | {_fp_cell(s)} | {note} |"
        lines.append(row)
    e2e = _as_dict(stages.get("end_to_end"))
    e2e_extra = _as_dict(e2e.get("extra"))
    e2e_q = _as_dict(e2e.get("quality"))
    if e2e_extra.get("decision_model") is not None or e2e_q.get("decision_calls") is not None:
        lines.extend([
            "",
            "## End-to-end decision accounting",
            "",
            f"- **Decision model:** {_md_cell(e2e_extra.get('decision_model'))}",
            f"- **Decision calls / failures:** {_fmt_num(e2e_q.get('decision_calls'))} / {_fmt_num(e2e_q.get('decision_failures'))}",
            f"- **Wrong picks:** {_fmt_num(e2e_q.get('wrong_pick_count'))}",
            f"- **Blocked egress attempts:** {_fmt_num(e2e_q.get('blocked_egress_attempts'))}",
        ])
    steps = e2e_extra.get("step_latency_ms")
    if isinstance(steps, dict) and steps:
        lines.extend(["", "## End-to-end step latencies", "", "| Step | p50 (ms) | p95 (ms) | n |", "| --- | --- | --- | --- |"])
        for step_name, vals in steps.items():
            vd = _as_dict(vals)
            lines.append(f"| `{_md_cell(step_name)}` | {_fmt_num(vd.get('p50_ms'))} | {_fmt_num(vd.get('p95_ms'))} | {_fmt_num(vd.get('n'))} |")
    handons = e2e_extra.get("skill_handons")
    if isinstance(handons, list) and handons:
        lines.extend(["", "## End-to-end skill hand-ons (still unable)", "", "| Case | Expected skill | Via | Reason |", "| --- | --- | --- | --- |"])
        for item in handons:
            it = _as_dict(item)
            lines.append(f"| `{_md_cell(it.get('case_id'))}` | {_md_cell(it.get('expected_skill'))} | {_md_cell(it.get('via'))} | {_md_cell(it.get('reason'))} |")
    wrong_picks = e2e_extra.get("wrong_picks")
    if isinstance(wrong_picks, list) and wrong_picks:
        lines.extend(["", "## End-to-end wrong picks", "", "| Case | Expected | Expected skill | Picked skill | Reason |", "| --- | --- | --- | --- | --- |"])
        for item in wrong_picks:
            it = _as_dict(item)
            lines.append(f"| `{_md_cell(it.get('case_id'))}` | {_md_cell(it.get('expected'))} | {_md_cell(it.get('expected_skill'))} | {_md_cell(it.get('picked_skill'))} | {_md_cell(it.get('reason'))} |")
    lines.append("")
    return "\n".join(lines)


def _reject_json_constant(val: str) -> Any:
    raise ValueError(f"invalid JSON constant: {val}")


def _load_json_strict(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_num(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val)


def _err(idx: int, msg: str) -> ValueError:
    return ValueError(f"report[{idx}] is malformed: {msg}")


def _check_keys(d: dict[str, Any], allowed: frozenset[str], idx: int, where: str) -> None:
    extra = set(d) - allowed
    if extra:
        raise _err(idx, f"unknown key(s) in {where}: {', '.join(sorted(map(str, extra)))}")


def _check_tag(val: Any, idx: int, where: str, *, allow_none: bool = True, rx: re.Pattern[str] = _SAFE_TAG_RE) -> None:
    if val is None and allow_none:
        return
    if not isinstance(val, str) or val in (".", "..") or not rx.fullmatch(val):
        raise _err(idx, f"invalid {where}")
    if _has_structural_leak(val):
        raise _err(idx, f"forbidden pattern in {where}")


def _check_plain_str(val: Any, idx: int, where: str, *, max_len: int, allow_none: bool = False) -> None:
    if val is None and allow_none:
        return
    if not isinstance(val, str) or not (1 <= len(val) <= max_len):
        raise _err(idx, f"invalid {where}")
    if _CTRL_CHAR_RE.search(val):
        raise _err(idx, f"control character in {where}")


def _validate_stage(stage_name: str, st: Any, idx: int) -> None:
    where = f"stages.{stage_name}"
    if not isinstance(st, dict):
        raise _err(idx, f"stage {stage_name!r} must be an object")
    _check_keys(st, STAGE_ALLOWED_KEYS, idx, where)
    if st.get("status") not in VALID_STATUSES:
        raise _err(idx, f"invalid status for stage {stage_name!r}")
    _check_tag(st.get("reason"), idx, f"{where}.reason", allow_none=True, rx=_SAFE_REASON_RE)
    _check_tag(st.get("case_set_version"), idx, f"{where}.case_set_version", allow_none=False)
    _check_tag(st.get("case_hash"), idx, f"{where}.case_hash", allow_none=True)
    if st.get("fingerprint") is not None:
        _check_tag(st.get("fingerprint"), idx, f"{where}.fingerprint", allow_none=False, rx=_SAFE_HASH_RE)
    if not _is_int(st.get("seed")) or st["seed"] < 0:
        raise _err(idx, f"invalid {where}.seed")
    if not _is_int(st.get("n")) or not (0 <= st["n"] <= _MAX_COUNT):
        raise _err(idx, f"invalid {where}.n")
    mem = st.get("peak_memory_gb")
    if mem is not None and (not _is_finite_num(mem) or not (0.0 <= mem <= _MAX_MEM_GB)):
        raise _err(idx, f"invalid {where}.peak_memory_gb")

    model = st.get("model")
    if model is not None:
        if not isinstance(model, dict):
            raise _err(idx, f"{where}.model must be an object")
        _check_keys(model, MODEL_ALLOWED_KEYS, idx, f"{where}.model")
        _check_tag(model.get("name"), idx, f"{where}.model.name", allow_none=False, rx=_SAFE_MODEL_RE)
        _check_tag(model.get("file_or_quant"), idx, f"{where}.model.file_or_quant")
        _check_tag(model.get("server"), idx, f"{where}.model.server")
        _check_tag(model.get("server_version"), idx, f"{where}.model.server_version")

    lat = st.get("latency")
    if lat is not None:
        if not isinstance(lat, dict):
            raise _err(idx, f"{where}.latency must be an object")
        _check_keys(lat, LATENCY_ALLOWED_KEYS, idx, f"{where}.latency")
        for k in ("p50_ms", "p95_ms"):
            v = lat.get(k)
            if v is not None and (not _is_finite_num(v) or v < 0):
                raise _err(idx, f"invalid {where}.latency.{k}")
        if lat.get("unit") != "ms":
            raise _err(idx, f"invalid {where}.latency.unit")

    tp = st.get("throughput")
    if tp is not None:
        if not isinstance(tp, dict):
            raise _err(idx, f"{where}.throughput must be an object")
        _check_keys(tp, THROUGHPUT_ALLOWED_KEYS, idx, f"{where}.throughput")
        tv = tp.get("value")
        if tv is not None and (not _is_finite_num(tv) or tv < 0):
            raise _err(idx, f"invalid {where}.throughput.value")
        if tp.get("unit") not in THROUGHPUT_UNITS:
            raise _err(idx, f"invalid {where}.throughput.unit")

    q = st.get("quality")
    if q is not None:
        if not isinstance(q, dict):
            raise _err(idx, f"{where}.quality must be an object")
        _check_keys(q, QUALITY_ALLOWED_KEYS, idx, f"{where}.quality")
        _check_tag(q.get("metric"), idx, f"{where}.quality.metric", allow_none=True, rx=_SAFE_METRIC_RE)
        sc = q.get("score")
        if sc is not None and (not _is_finite_num(sc) or not (0.0 <= sc <= 1.0)):
            raise _err(idx, f"invalid {where}.quality.score")
        ci = q.get("ci95")
        if ci is not None:
            if (
                not isinstance(ci, (list, tuple))
                or len(ci) != 2
                or not all(_is_finite_num(x) and 0.0 <= x <= 1.0 for x in ci)
                or ci[0] > ci[1]
            ):
                raise _err(idx, f"invalid {where}.quality.ci95")
        for k in QUALITY_RATE_KEYS:
            v = q.get(k)
            if v is not None and (not _is_finite_num(v) or not (0.0 <= v <= 1.0)):
                raise _err(idx, f"invalid {where}.quality.{k}")
        wer = q.get("wer")
        if wer is not None and (not _is_finite_num(wer) or wer < 0.0):
            raise _err(idx, f"invalid {where}.quality.wer")
        for k in QUALITY_INT_KEYS:
            v = q.get(k)
            if v is not None and (not _is_int(v) or not (0 <= v <= _MAX_COUNT)):
                raise _err(idx, f"invalid {where}.quality.{k}")
        dim = q.get("dim")
        if dim is not None and (not _is_int(dim) or not (1 <= dim <= _MAX_COUNT)):
            raise _err(idx, f"invalid {where}.quality.dim")
        gap = q.get("same_minus_diff_cosine")
        if gap is not None and (not _is_finite_num(gap) or not (-2.0 <= gap <= 2.0)):
            raise _err(idx, f"invalid {where}.quality.same_minus_diff_cosine")
        note = q.get("note")
        if note is not None and (not isinstance(note, str) or note not in ALLOWED_QUALITY_NOTES):
            raise _err(idx, f"invalid {where}.quality.note")

    extra = st.get("extra")
    if extra is not None:
        if not isinstance(extra, dict):
            raise _err(idx, f"{where}.extra must be an object")
        _check_keys(extra, EXTRA_ALLOWED_KEYS, idx, f"{where}.extra")
        if extra.get("cases") is not None and extra["cases"] not in CHAT_CASE_CHOICES:
            raise _err(idx, f"invalid {where}.extra.cases")
        _check_tag(extra.get("snapshot_version"), idx, f"{where}.extra.snapshot_version")
        if extra.get("decision_mode") is not None and extra["decision_mode"] not in E2E_DECISION_MODES:
            raise _err(idx, f"invalid {where}.extra.decision_mode")
        if extra.get("decision_model") is not None:
            _check_tag(extra.get("decision_model"), idx, f"{where}.extra.decision_model", allow_none=False, rx=_SAFE_MODEL_RE)
        if extra.get("runner_hash") is not None:
            _check_tag(extra.get("runner_hash"), idx, f"{where}.extra.runner_hash", allow_none=False, rx=_SAFE_HASH_RE)
        if extra.get("sources_hash") is not None:
            _check_tag(extra.get("sources_hash"), idx, f"{where}.extra.sources_hash", allow_none=False, rx=_SAFE_HASH_RE)
        if extra.get("timed_out") is not None and not isinstance(extra["timed_out"], bool):
            raise _err(idx, f"invalid {where}.extra.timed_out")
        if extra.get("step_latency_ms") is not None:
            sl = extra["step_latency_ms"]
            if not isinstance(sl, dict):
                raise _err(idx, f"invalid {where}.extra.step_latency_ms")
            for sk, sv in sl.items():
                _check_tag(sk, idx, f"{where}.extra.step_latency_ms.key", allow_none=False)
                if not isinstance(sv, dict):
                    raise _err(idx, f"invalid {where}.extra.step_latency_ms.{sk}")
                _check_keys(sv, frozenset({"p50_ms", "p95_ms", "n"}), idx, f"{where}.extra.step_latency_ms.{sk}")
                for tk in ("p50_ms", "p95_ms"):
                    tv = sv.get(tk)
                    if tv is not None and (not _is_finite_num(tv) or tv < 0):
                        raise _err(idx, f"invalid {where}.extra.step_latency_ms.{sk}.{tk}")
                if sv.get("n") is not None and (not _is_int(sv["n"]) or not (0 <= sv["n"] <= _MAX_COUNT)):
                    raise _err(idx, f"invalid {where}.extra.step_latency_ms.{sk}.n")
        if extra.get("skill_handons") is not None:
            sh = extra["skill_handons"]
            if not isinstance(sh, list):
                raise _err(idx, f"invalid {where}.extra.skill_handons")
            for item in sh:
                if not isinstance(item, dict):
                    raise _err(idx, f"invalid {where}.extra.skill_handons entry")
                _check_keys(item, frozenset({"case_id", "expected_skill", "via", "reason"}), idx, f"{where}.extra.skill_handons")
                _check_tag(item.get("case_id"), idx, f"{where}.extra.skill_handons.case_id", allow_none=False, rx=_SAFE_REASON_RE)
                _check_tag(item.get("expected_skill"), idx, f"{where}.extra.skill_handons.expected_skill", rx=_SAFE_REASON_RE)
                _check_tag(item.get("via"), idx, f"{where}.extra.skill_handons.via", allow_none=False, rx=_SAFE_REASON_RE)
                _check_tag(item.get("reason"), idx, f"{where}.extra.skill_handons.reason", allow_none=False, rx=_SAFE_REASON_RE)
        if extra.get("wrong_picks") is not None:
            wp = extra["wrong_picks"]
            if not isinstance(wp, list):
                raise _err(idx, f"invalid {where}.extra.wrong_picks")
            for item in wp:
                if not isinstance(item, dict):
                    raise _err(idx, f"invalid {where}.extra.wrong_picks entry")
                _check_keys(item, frozenset({"case_id", "expected", "expected_skill", "picked_skill", "via", "reason"}), idx, f"{where}.extra.wrong_picks")
                _check_tag(item.get("case_id"), idx, f"{where}.extra.wrong_picks.case_id", allow_none=False, rx=_SAFE_REASON_RE)
                if item.get("expected") not in E2E_EXPECTED_KINDS:
                    raise _err(idx, f"invalid {where}.extra.wrong_picks.expected")
                _check_tag(item.get("expected_skill"), idx, f"{where}.extra.wrong_picks.expected_skill", rx=_SAFE_REASON_RE)
                _check_tag(item.get("picked_skill"), idx, f"{where}.extra.wrong_picks.picked_skill", rx=_SAFE_REASON_RE)
                _check_tag(item.get("via"), idx, f"{where}.extra.wrong_picks.via", allow_none=False, rx=_SAFE_REASON_RE)
                _check_tag(item.get("reason"), idx, f"{where}.extra.wrong_picks.reason", allow_none=False, rx=_SAFE_REASON_RE)
        if extra.get("e2e_cases") is not None:
            ec = extra["e2e_cases"]
            if not isinstance(ec, list):
                raise _err(idx, f"invalid {where}.extra.e2e_cases")
            allowed_ec = frozenset({
                "id", "expected", "expected_skill", "via", "skill", "tools", "fields",
                "handon_reason", "needed_chat_model", "expected_result_ok", "wrong_pick",
                "skill_handled_ok", "no_chat_model_ok", "decision_calls", "decision_failures",
                "blocked_egress_attempts", "outcome", "reply_non_empty", "reply_chars",
            })
            for item in ec:
                if not isinstance(item, dict):
                    raise _err(idx, f"invalid {where}.extra.e2e_cases entry")
                _check_keys(item, allowed_ec, idx, f"{where}.extra.e2e_cases")
                _check_tag(item.get("id"), idx, f"{where}.extra.e2e_cases.id", allow_none=False, rx=_SAFE_REASON_RE)
                if item.get("expected") not in E2E_EXPECTED_KINDS:
                    raise _err(idx, f"invalid {where}.extra.e2e_cases.expected")
                _check_tag(item.get("expected_skill"), idx, f"{where}.extra.e2e_cases.expected_skill", rx=_SAFE_REASON_RE)
                _check_tag(item.get("via"), idx, f"{where}.extra.e2e_cases.via", allow_none=False, rx=_SAFE_REASON_RE)
                _check_tag(item.get("skill"), idx, f"{where}.extra.e2e_cases.skill", rx=_SAFE_REASON_RE)
                _check_tag(item.get("handon_reason"), idx, f"{where}.extra.e2e_cases.handon_reason", rx=_SAFE_REASON_RE)
                _check_tag(item.get("outcome"), idx, f"{where}.extra.e2e_cases.outcome", allow_none=False, rx=_SAFE_REASON_RE)
                for lk in ("tools", "fields"):
                    lv = item.get(lk)
                    if not isinstance(lv, list):
                        raise _err(idx, f"invalid {where}.extra.e2e_cases.{lk}")
                    for elem in lv:
                        _check_tag(elem, idx, f"{where}.extra.e2e_cases.{lk}", allow_none=False, rx=_SAFE_REASON_RE)
                for bk in ("needed_chat_model", "reply_non_empty"):
                    if not isinstance(item.get(bk), bool):
                        raise _err(idx, f"invalid {where}.extra.e2e_cases.{bk}")
                for opt_bk in ("expected_result_ok", "wrong_pick", "skill_handled_ok", "no_chat_model_ok"):
                    if opt_bk in item and not isinstance(item[opt_bk], bool):
                        raise _err(idx, f"invalid {where}.extra.e2e_cases.{opt_bk}")
                for opt_ik in ("decision_calls", "decision_failures", "blocked_egress_attempts"):
                    if opt_ik in item and (not _is_int(item[opt_ik]) or not (0 <= item[opt_ik] <= _MAX_COUNT)):
                        raise _err(idx, f"invalid {where}.extra.e2e_cases.{opt_ik}")
                if not _is_int(item.get("reply_chars")) or not (0 <= item["reply_chars"] <= _MAX_COUNT):
                    raise _err(idx, f"invalid {where}.extra.e2e_cases.reply_chars")
        if extra.get("reasoning") is not None and extra["reasoning"] not in REASONING_VALUES:
            raise _err(idx, f"invalid {where}.extra.reasoning")
        if extra.get("reasoning_style") is not None and extra["reasoning_style"] not in REASONING_STYLES:
            raise _err(idx, f"invalid {where}.extra.reasoning_style")
        for k in ("cap", "limit", "threads"):
            v = extra.get(k)
            if v is not None and (not _is_int(v) or not (1 <= v <= _MAX_COUNT)):
                raise _err(idx, f"invalid {where}.extra.{k}")
        for k in ("reply_runs", "reply_errors", "dev_n"):
            v = extra.get(k)
            if v is not None and (not _is_int(v) or not (0 <= v <= _MAX_COUNT)):
                raise _err(idx, f"invalid {where}.extra.{k}")
        timing_fields = (
            "reply_total_ms_p50",
            "reply_total_ms_p95",
            "total_wall_s",
            "audio_s",
            "ttfa_ms_p50",
            "ttfa_ms_p95",
            "tokens_p50",
        )
        for k in timing_fields:
            v = extra.get(k)
            if v is not None and (not _is_finite_num(v) or v < 0):
                raise _err(idx, f"invalid {where}.extra.{k}")
        if extra.get("memory_note") is not None and extra["memory_note"] != "caller-typed":
            raise _err(idx, f"invalid {where}.extra.memory_note")
        _check_tag(extra.get("language"), idx, f"{where}.extra.language")
        if extra.get("warmup") is not None and not isinstance(extra["warmup"], bool):
            raise _err(idx, f"invalid {where}.extra.warmup")
        _check_tag(extra.get("probe_failed"), idx, f"{where}.extra.probe_failed", rx=_SAFE_REASON_RE)


def _validate_report(obj: Any, idx: int) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise _err(idx, "expected JSON object")
    _check_keys(obj, TOP_ALLOWED_KEYS, idx, "root")
    if not _is_int(obj.get("schema_version")) or obj["schema_version"] < 1:
        raise _err(idx, "missing positive integer schema_version")
    _check_tag(obj.get("suite_version"), idx, "suite_version", allow_none=False)
    if "privacy_notice" in obj and obj["privacy_notice"] != PRIVACY_NOTICE:
        raise _err(idx, "invalid privacy_notice")
    if "ts" in obj:
        ts = obj["ts"]
        if not isinstance(ts, str) or len(ts) > 64:
            raise _err(idx, "invalid ts")
        try:
            datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except ValueError as exc:
            raise _err(idx, "invalid ts") from exc
    _check_tag(obj.get("label"), idx, "label", allow_none=True)
    if obj.get("commit") is not None:
        _check_tag(obj.get("commit"), idx, "commit", allow_none=False, rx=_SAFE_COMMIT_RE)
    if obj.get("commit_dirty") is not None and not isinstance(obj["commit_dirty"], bool):
        raise _err(idx, "invalid commit_dirty")
    if not _is_int(obj.get("seed")) or obj["seed"] < 0:
        raise _err(idx, "invalid seed")

    hw = obj.get("hardware")
    if not isinstance(hw, dict):
        raise _err(idx, "missing hardware object")
    _check_keys(hw, frozenset(HARDWARE_KEYS), idx, "hardware")
    _check_plain_str(hw.get("chip"), idx, "hardware.chip", max_len=200)
    _check_plain_str(hw.get("arch"), idx, "hardware.arch", max_len=64)
    if not _is_finite_num(hw.get("ram_gb")) or not (0.0 <= hw["ram_gb"] <= _MAX_MEM_GB):
        raise _err(idx, "invalid hardware.ram_gb")
    _check_plain_str(hw.get("os"), idx, "hardware.os", max_len=128)
    _check_plain_str(hw.get("gpu"), idx, "hardware.gpu", max_len=128, allow_none=True)
    _check_plain_str(hw.get("driver"), idx, "hardware.driver", max_len=64, allow_none=True)
    _check_plain_str(hw.get("power_mode"), idx, "hardware.power_mode", max_len=64, allow_none=True)

    stages = obj.get("stages")
    if not isinstance(stages, dict):
        raise _err(idx, "missing stages object")
    if set(stages) != set(STAGES):
        missing = sorted(set(STAGES) - set(stages))
        extra = sorted(set(stages) - set(STAGES))
        raise _err(idx, f"invalid stages keys (missing={missing}, unknown={extra})")
    for stage_name in STAGES:
        _validate_stage(stage_name, stages[stage_name], idx)
    return obj


def _check_equal_stage_inputs(stage: str, active: list[dict[str, Any]]) -> None:
    versions = {s.get("case_set_version") for s in active}
    if len(versions) > 1:
        raise ValueError(f"cannot compare stage {stage!r} with different case_set_version values: {sorted(map(str, versions))}")
    stage_seeds = {s.get("seed") for s in active}
    if len(stage_seeds) > 1:
        raise ValueError(f"cannot compare stage {stage!r} with different seed values: {sorted(map(str, stage_seeds))}")
    hashes = {s.get("case_hash") for s in active}
    if None in hashes or len(hashes) > 1:
        raise ValueError(f"cannot compare stage {stage!r} with different or missing case_hash values")
    if stage == "chat":
        for field in ("reasoning", "cap", "reply_runs"):
            vals = {_as_dict(s.get("extra")).get(field) for s in active}
            if len(vals) > 1:
                raise ValueError(f"cannot compare stage 'chat' with different {field} values: {sorted(map(str, vals))}")
    if stage == "decision":
        limits = {_as_dict(s.get("extra")).get("limit") for s in active}
        if len(limits) > 1:
            raise ValueError(f"cannot compare stage {stage!r} with different limit values: {sorted(map(str, limits))}")


def _report_ts_key(report: dict[str, Any]) -> str:
    ts = report.get("ts")
    return ts if isinstance(ts, str) else ""


def _preferred_fingerprint(items: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> str | None:
    """Latest non-null fingerprint by report timestamp (or None if all runs lack a fingerprint)."""
    with_fp = [(r, s) for r, s in items if isinstance(s.get("fingerprint"), str) and s["fingerprint"]]
    if not with_fp:
        return None
    with_fp.sort(key=lambda pair: _report_ts_key(pair[0]))
    return str(with_fp[-1][1]["fingerprint"])


def compare_reports(reports: Sequence[dict[str, Any]]) -> str:
    """Compare two or more reports side by side.

    Only runs with equal stage fingerprints are compared directly; runs with older or different fingerprints are
    kept in a separate marked section rather than mixed into the comparison. When active runs share the same
    fingerprint (or all predate fingerprints), malformed or mismatched metadata still raises ``ValueError``.
    """
    if len(reports) < 2:
        raise ValueError("need at least two reports to compare")
    validated = [_validate_report(r, i) for i, r in enumerate(reports)]

    # Determine per-stage comparability by fingerprint.
    has_fp_mismatch = False
    stage_ref_fp: dict[str, str | None] = {}
    stage_mixed: dict[str, bool] = {}
    for stage in STAGES:
        active_pairs = [
            (r, s)
            for r in validated
            if (s := _as_dict(_as_dict(r.get("stages")).get(stage))).get("status") in ("ok", "partial", "failed")
        ]
        fps = {s.get("fingerprint") for _, s in active_pairs}
        stage_mixed[stage] = len(fps) > 1
        stage_ref_fp[stage] = _preferred_fingerprint(active_pairs)
        if stage_mixed[stage]:
            has_fp_mismatch = True

    if not has_fp_mismatch:
        schemas = {r["schema_version"] for r in validated}
        if len(schemas) != 1:
            raise ValueError(f"cannot compare different schema_version values: {sorted(map(str, schemas))}")
        suites = {r["suite_version"] for r in validated}
        if len(suites) != 1:
            raise ValueError(f"cannot compare different suite_version values: {sorted(map(str, suites))}")
        seeds = {r.get("seed") for r in validated}
        if len(seeds) != 1:
            raise ValueError(f"cannot compare different seed values: {sorted(map(str, seeds))}")

    for stage in STAGES:
        active_pairs = [
            (r, s)
            for r in validated
            if (s := _as_dict(_as_dict(r.get("stages")).get(stage))).get("status") in ("ok", "partial", "failed")
        ]
        if len(active_pairs) < 2:
            continue
        if stage_mixed[stage]:
            ref_fp = stage_ref_fp[stage]
            matched = [s for _, s in active_pairs if s.get("fingerprint") == ref_fp]
            if len(matched) >= 2:
                _check_equal_stage_inputs(stage, matched)
        else:
            _check_equal_stage_inputs(stage, [s for _, s in active_pairs])

    suites_label = ", ".join(sorted({str(r["suite_version"]) for r in validated}))
    lines = [
        f"# Hardware comparison ({_md_cell(suites_label)})",
        "",
        f"> {_md_cell(PRIVACY_NOTICE)}",
        "",
    ]
    unmatched_rows: list[str] = []
    show_mem = _has_typed_mem(validated)

    # For the main side-by-side table, include only reports matching the reference fingerprint for each stage
    # (or mark differing-fingerprint cells as not compared).
    labels = [_hw_label(r) for r in validated]
    run_cols = " | ".join(labels)
    run_seps = " | ".join("---" for _ in labels)
    lines.extend([
        f"| Stage | Metric | {run_cols} |",
        f"| --- | --- | {run_seps} |",
        f"| _meta_ | Commit | {' | '.join(_commit_cell(r) for r in validated)} |",
    ])
    for stage in STAGES:
        ref_fp = stage_ref_fp[stage]
        mixed = stage_mixed[stage]
        st_list = [_as_dict(_as_dict(r.get("stages")).get(stage)) for r in validated]
        comparable_mask = [
            (not mixed) or (s.get("status") == "skipped") or (s.get("fingerprint") == ref_fp)
            for s in st_list
        ]
        for r, s, ok_cmp in zip(validated, st_list, comparable_mask, strict=True):
            if not ok_cmp:
                fp_val = s.get("fingerprint")
                why = f"older: no fingerprint (ref {ref_fp[:8]})" if not fp_val and ref_fp else f"fp {str(fp_val)[:8]} differs from {str(ref_fp)[:8]}"
                unmatched_rows.append(
                    f"| {_hw_label(r)} | {_commit_cell(r)} | `{stage}` | {_md_cell(s.get('status'))} | "
                    f"{_stage_model_cell(s)} | {_stage_lat_cell(s)} | {_stage_tp_cell(s)} | "
                    f"{_stage_quality_cell(s)} | {_fp_cell(s)} | {_md_cell(why)} |"
                )
        rows: list[tuple[str, list[str]]] = [
            ("Fingerprint", [_fp_cell(s) if ok else f"{_fp_cell(s)} (not compared)" for s, ok in zip(st_list, comparable_mask, strict=True)]),
            ("Status", [_md_cell(s.get("status", "skipped")) if ok else "not compared" for s, ok in zip(st_list, comparable_mask, strict=True)]),
            ("Model", [_stage_model_cell(s) if ok else "—" for s, ok in zip(st_list, comparable_mask, strict=True)]),
        ]
        if stage == "chat":
            rows.extend([
                ("Reasoning", [_md_cell(_as_dict(s.get("extra")).get("reasoning")) if ok else "—" for s, ok in zip(st_list, comparable_mask, strict=True)]),
                ("Output cap", [_fmt_num(_as_dict(s.get("extra")).get("cap")) if ok else "—" for s, ok in zip(st_list, comparable_mask, strict=True)]),
                ("Reply runs", [_fmt_num(_as_dict(s.get("extra")).get("reply_runs")) if ok else "—" for s, ok in zip(st_list, comparable_mask, strict=True)]),
            ])
        rows.extend([
            ("p50 / p95 (ms)", [_stage_lat_cell(s) if ok else "—" for s, ok in zip(st_list, comparable_mask, strict=True)]),
            ("Throughput", [_stage_tp_cell(s) if ok else "—" for s, ok in zip(st_list, comparable_mask, strict=True)]),
        ])
        if show_mem:
            rows.append(("Server mem (GB, typed)", [_fmt_num(s.get("peak_memory_gb")) if ok else "—" for s, ok in zip(st_list, comparable_mask, strict=True)]))
        rows.extend([
            ("Quality", [
                (_stage_quality_cell(s) if s.get("status") != "skipped" else _md_cell(s.get("reason") or "skipped")) if ok else "not compared"
                for s, ok in zip(st_list, comparable_mask, strict=True)
            ]),
            ("Errors", [_stage_errors_cell(s) if ok else "—" for s, ok in zip(st_list, comparable_mask, strict=True)]),
        ])
        for metric_name, vals in rows:
            lines.append(f"| `{stage}` | {metric_name} | {' | '.join(vals)} |")
    if unmatched_rows:
        lines.extend([
            "",
            "## Older / different fingerprint (not compared)",
            "",
            "| Run | Commit | Stage | Status | Model | p50 / p95 (ms) | Throughput | Quality | Fingerprint | Reason |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            *unmatched_rows,
        ])
    lines.append("")
    return "\n".join(lines)


def render_results_table(results_dir: Path = DEFAULT_RESULTS_DIR) -> str:
    """Generate the markdown contents of ``evals/hardware/results/README.md`` from ``*.json`` files."""
    files = sorted(results_dir.glob("*.json")) if results_dir.is_dir() else []
    entries: list[tuple[str, dict[str, Any]]] = []
    for idx, p in enumerate(files):
        if p.is_symlink() or not p.is_file():
            raise _err(idx, "result entry must be a regular file")
        if p.stem in (".", "..") or not _SAFE_TAG_RE.fullmatch(p.stem):
            raise _err(idx, "invalid result filename")
        raw = _load_json_strict(p)
        report = _validate_report(raw, idx)
        assert_privacy_safe(report)
        entries.append((p.stem, report))

    lines = [
        "# Hardware Benchmark Results",
        "",
        "<!-- generated by onmysayso_bench.hardware --write-results-table -->",
        "",
        "Published community results from [`docs/BENCHMARKING.md`](../../../docs/BENCHMARKING.md).",
        "",
        "## Submitting results",
        "",
        "1. **Pull request (preferred):** add your sanitized `<name>.json` under `evals/hardware/results/`,",
        "   regenerate this table, verify privacy checks pass, and open a PR:",
        "",
        "   ```sh",
        "   uv run python -m onmysayso_bench.hardware --write-results-table evals/hardware/results",
        "   .venv/bin/python -m checks.privacy_scan",
        "   ```",
        "",
        "2. **Issue form (fallback):** open an issue using the **Hardware benchmark result** form",
        "   (`.github/ISSUE_TEMPLATE/hardware-benchmark.yml`) with the markdown summary and JSON report.",
        "",
        "To stay private, you may instead email the JSON report and its markdown summary to hello@onmysayso.org.",
        "It is an ordinary email, not an anonymous one: the maintainer sees your address and what you send. Nothing",
        "from it is published or added to this repository without your permission. The email is kept, with no date",
        "set for deleting it.",
        "",
        "Rules:",
        "",
        "- Do not edit the generated table below by hand; run the regenerate command instead.",
        "- Reports must contain no host names, user names, file paths, network addresses, or household names.",
        "- Do not edit or fabricate numbers by hand; re-run the benchmark if settings change.",
        "",
        "## Results",
        "",
    ]
    if not entries:
        lines.append("_No published results yet._")
        lines.append("")
        return "\n".join(lines)

    stage_ref_fp: dict[str, str | None] = {}
    for stage in STAGES:
        active_pairs = [
            (report, s)
            for _, report in entries
            if (s := _as_dict(_as_dict(report.get("stages")).get(stage))).get("status") in ("ok", "partial", "failed")
        ]
        stage_ref_fp[stage] = _preferred_fingerprint(active_pairs)

    show_mem = _has_typed_mem([r for _, r in entries])
    header = "| Run | Commit | Hardware | OS | Stage | Status | Model | p50 / p95 (ms) | Throughput | "
    sep = "| --- | --- | --- | --- | --- | --- | --- | --- | --- | "
    if show_mem:
        header += "Server mem (GB, typed) | "
        sep += "--- | "
    header += "Quality | Errors | Fingerprint |"
    sep += "--- | --- | --- |"
    current_rows: list[str] = []
    older_rows: list[str] = []
    for stem, report in entries:
        hw = _as_dict(report.get("hardware"))
        stages = _as_dict(report.get("stages"))
        run_name = _md_cell(report.get("label") if report.get("label") is not None else stem)
        commit_s = _commit_cell(report)
        hw_desc = f"{_md_cell(hw.get('chip', 'unknown'))} ({_md_cell(hw.get('arch', 'unknown'))}, {_fmt_num(hw.get('ram_gb', 0))} GB)"
        os_desc = _md_cell(hw.get("os", "unknown"))
        for name in STAGES:
            s = _as_dict(stages.get(name))
            ref_fp = stage_ref_fp[name]
            fp_val = s.get("fingerprint")
            is_older = (
                s.get("status") in ("ok", "partial", "failed")
                and ref_fp is not None
                and fp_val != ref_fp
            )
            row = (
                f"| {run_name} | {commit_s} | {hw_desc} | {os_desc} | `{name}` | "
                f"{_md_cell(s.get('status', 'skipped'))} | {_stage_model_cell(s)} | "
                f"{_stage_lat_cell(s)} | {_stage_tp_cell(s)} | "
            )
            if show_mem:
                row += f"{_fmt_num(s.get('peak_memory_gb'))} | "
            row += f"{_stage_quality_cell(s)} | {_stage_errors_cell(s)} | {_fp_cell(s)} |"
            if is_older and ref_fp is not None:
                why = f"older: no fingerprint (current {ref_fp[:8]})" if not fp_val else f"older: {str(fp_val)[:8]} differs from {ref_fp[:8]}"
                older_rows.append(f"{row[:-1]} {_md_cell(why)} |")
            else:
                current_rows.append(row)
    lines.extend([header, sep, *current_rows])
    if older_rows:
        lines.extend([
            "",
            "## Older results (different fingerprint — not comparable)",
            "",
            header + " Note |",
            sep + "--- |",
            *older_rows,
        ])
    lines.append("")
    return "\n".join(lines)


def _validate_cli_args(a: argparse.Namespace) -> None:
    if a.out is not None and a.markdown_out is None and a.out.suffix.lower() == ".md":
        raise ValueError("--out must not end in .md without a separate --markdown-out")
    if a.out is not None and a.markdown_out is not None and a.out.resolve() == a.markdown_out.resolve():
        raise ValueError("--out and --markdown-out must be different files")
    if a.chat_mem_gb is not None and (not math.isfinite(a.chat_mem_gb) or a.chat_mem_gb < 0):
        raise ValueError("invalid chat_mem_gb: must be finite and non-negative")
    if a.decision_limit is not None and a.decision_limit <= 0:
        raise ValueError("invalid decision_limit: must be positive")
    for val, field in (
        (a.label, "label"),
        (a.chat_snapshot, "chat_snapshot"),
        (a.chat_quant, "chat_quant"),
        (a.chat_server, "chat_server"),
        (a.chat_server_version, "chat_server_version"),
        (a.decision_quant, "decision_quant"),
        (a.decision_server, "decision_server"),
        (a.decision_server_version, "decision_server_version"),
        (a.stt_quant, "stt_quant"),
        (a.stt_server, "stt_server"),
        (a.stt_server_version, "stt_server_version"),
        (a.stt_language, "stt_language"),
        (a.tts_voice, "tts_voice"),
        (a.tts_quant, "tts_quant"),
        (a.tts_server, "tts_server"),
        (a.tts_server_version, "tts_server_version"),
        (a.speaker_quant, "speaker_quant"),
        (a.speaker_server, "speaker_server"),
        (a.speaker_server_version, "speaker_server_version"),
    ):
        _validate_caller_tag(val, field)
    for val, field in (
        (a.chat_model, "chat_model"),
        (a.decision_model, "decision_model"),
        (a.stt_model, "stt_model"),
        (a.tts_model, "tts_model"),
        (a.speaker_model, "speaker_model"),
    ):
        _sanitize_model_name(val, field)
    if a.decision_backend and not a.decision_backend.startswith(HOSTED_DECISION_PREFIXES):
        if "=" in a.decision_backend:
            prefix, target = a.decision_backend.split("=", 1)
            _validate_caller_tag(prefix, "decision_backend")
            _sanitize_model_name(target, "decision_backend_model")
        else:
            _validate_caller_tag(a.decision_backend, "decision_backend")


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run or compare privacy-safe hardware benchmarks.")
    ap.add_argument("--compare", nargs="+", metavar="JSON", help="compare saved JSON reports instead of running")
    ap.add_argument(
        "--write-results-table", nargs="?", const=DEFAULT_RESULTS_DIR, type=Path, metavar="DIR",
        help="regenerate DIR/README.md from DIR/*.json (default: evals/hardware/results)",
    )
    ap.add_argument("--out", type=Path, default=None, help="output JSON path (one file per run)")
    ap.add_argument("--markdown-out", type=Path, default=None, help="markdown summary path (default: next to --out)")
    ap.add_argument("--label", default=None, help="short label ([A-Za-z0-9._+-], max 64 chars)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--stages", default=",".join(STAGES), help="comma-separated stages to run")
    ap.add_argument("--record-jsonl", action="store_true", help="also append a privacy-safe summary row via results.record")

    ap.add_argument("--chat-url", default=None)
    ap.add_argument("--chat-model", default=None)
    ap.add_argument("--chat-quant", default=None)
    ap.add_argument("--chat-server", default=None)
    ap.add_argument("--chat-server-version", default=None)
    ap.add_argument("--chat-api-key-env", default=None)
    ap.add_argument("--chat-reasoning", default="off", choices=["off", "low", "high", "xhigh"])
    ap.add_argument("--chat-reasoning-style", default="all", choices=["all", "ds4"])
    ap.add_argument("--chat-cap", type=int, default=1024)
    ap.add_argument("--chat-cases", default="core", choices=CHAT_CASE_CHOICES)
    ap.add_argument("--chat-snapshot", default=chat_snapshot.CURRENT_CHAT_SNAPSHOT,
                    help="versioned core chat snapshot id (when --chat-cases core)")
    ap.add_argument("--chat-reply-runs", type=int, default=1)
    ap.add_argument("--chat-mem-gb", type=float, default=None, help="server memory measured by caller (labelled as typed)")

    ap.add_argument("--decision-backend", default=None)
    ap.add_argument("--decision-url", default=None)
    ap.add_argument("--decision-model", default=None)
    ap.add_argument("--decision-quant", default=None)
    ap.add_argument("--decision-server", default=None)
    ap.add_argument("--decision-server-version", default=None)
    ap.add_argument("--decision-api-key-env", default=None)
    ap.add_argument("--decision-limit", type=int, default=None)

    ap.add_argument("--stt-wyoming", default=None, metavar="HOST:PORT")
    ap.add_argument("--stt-cases-dir", type=Path, default=None)
    ap.add_argument("--stt-model", default=None)
    ap.add_argument("--stt-quant", default=None)
    ap.add_argument("--stt-server", default=None)
    ap.add_argument("--stt-server-version", default=None)
    ap.add_argument("--stt-language", default="en")

    ap.add_argument("--tts-wyoming", default=None, metavar="HOST:PORT")
    ap.add_argument("--tts-voice", default=None)
    ap.add_argument("--tts-model", default=None)
    ap.add_argument("--tts-quant", default=None)
    ap.add_argument("--tts-server", default=None)
    ap.add_argument("--tts-server-version", default=None)

    ap.add_argument("--speaker-model", default=None, choices=sorted(SPEAKER_MODELS))
    ap.add_argument("--speaker-quant", default=None)
    ap.add_argument("--speaker-server", default=None)
    ap.add_argument("--speaker-server-version", default=None)
    ap.add_argument("--speaker-threads", type=int, default=1)
    return ap.parse_args(argv)


def _check_writable(path: Path, label: str) -> None:
    """Verify ``path`` can be created or written without leaving files behind or truncating existing data."""
    if path.exists():
        if path.is_dir():
            raise ValueError(f"{label} is a directory: {path}")
        fd = os.open(path, os.O_WRONLY | os.O_APPEND)
        os.close(fd)
        return
    ancestor = path.parent
    while not ancestor.exists() and ancestor != ancestor.parent:
        ancestor = ancestor.parent
    if not ancestor.is_dir():
        raise ValueError(f"{label} parent is not a directory: {ancestor}")
    with tempfile.NamedTemporaryFile(dir=ancestor, prefix=".hw-bench-check-", delete=True):
        pass


def main(argv: Sequence[str] | None = None) -> int:
    a = _parse_args(argv)
    if a.write_results_table is not None:
        try:
            target_dir: Path = a.write_results_table
            md = render_results_table(target_dir)
            target_dir.mkdir(parents=True, exist_ok=True)
            (target_dir / "README.md").write_text(md, encoding="utf-8")
        except (OSError, ValueError, TypeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return 0

    if a.compare:
        try:
            loaded = [_load_json_strict(Path(p)) for p in a.compare]
            print(compare_reports(loaded))
        except (OSError, ValueError, TypeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return 0

    selected = {s.strip() for s in a.stages.split(",") if s.strip()}
    unknown = selected - set(STAGES)
    if unknown:
        print(f"error: unknown stage(s): {', '.join(sorted(unknown))}", file=sys.stderr)
        return 2

    try:
        _validate_cli_args(a)
        md_path: Path | None = (
            a.markdown_out if a.markdown_out is not None else (a.out.with_suffix(".md") if a.out is not None else None)
        )
        if a.out is not None:
            _check_writable(a.out, "--out")
        if md_path is not None:
            _check_writable(md_path, "--markdown-out")
        if a.record_jsonl:
            _check_writable(results._results_dir() / "hardware.jsonl", "--record-jsonl")
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    extra_banned = [
        x for x in (a.chat_url, a.decision_url, a.stt_wyoming, a.tts_wyoming,
                    str(a.stt_cases_dir) if a.stt_cases_dir else None)
        if x
    ]
    stage_runners: dict[str, Callable[[], dict[str, Any]]] = {
        "chat": lambda: run_chat_stage(
            base_url=a.chat_url, model=a.chat_model, quant=a.chat_quant, server=a.chat_server,
            server_version=a.chat_server_version, api_key_env=a.chat_api_key_env,
            reasoning=a.chat_reasoning, reasoning_style=a.chat_reasoning_style, cap=a.chat_cap,
            cases=a.chat_cases, snapshot_version=a.chat_snapshot, reply_runs=a.chat_reply_runs,
            mem_gb=a.chat_mem_gb, seed=a.seed,
        ),
        "decision": lambda: run_decision_stage(
            backend=a.decision_backend, decision_url=a.decision_url, model=a.decision_model,
            quant=a.decision_quant, server=a.decision_server, server_version=a.decision_server_version,
            api_key_env=a.decision_api_key_env, limit=a.decision_limit, seed=a.seed,
        ),
        "stt": lambda: run_stt_stage(
            wyoming=a.stt_wyoming, cases_dir=a.stt_cases_dir, model=a.stt_model, quant=a.stt_quant,
            server=a.stt_server, server_version=a.stt_server_version, language=a.stt_language, seed=a.seed,
        ),
        "tts": lambda: run_tts_stage(
            wyoming=a.tts_wyoming, voice=a.tts_voice, model=a.tts_model, quant=a.tts_quant,
            server=a.tts_server, server_version=a.tts_server_version, seed=a.seed,
        ),
        "speaker_embedding": lambda: run_speaker_stage(
            model=a.speaker_model, quant=a.speaker_quant, server=a.speaker_server,
            server_version=a.speaker_server_version, threads=a.speaker_threads, seed=a.seed,
        ),
        "end_to_end": lambda: run_end_to_end_stage(
            chat_url=a.chat_url, chat_model=a.chat_model, chat_api_key_env=a.chat_api_key_env,
            decision_backend=a.decision_backend, decision_url=a.decision_url,
            decision_model=a.decision_model, decision_api_key_env=a.decision_api_key_env,
            quant=a.chat_quant, server=a.chat_server, server_version=a.chat_server_version,
            seed=a.seed,
        ),
    }
    stage_results: dict[str, dict[str, Any]] = {}
    for name in STAGES:
        if name not in selected:
            continue
        default_ver = _default_case_set_version(name)
        try:
            stage_results[name] = stage_runners[name]()
        except Exception as exc:  # noqa: BLE001 - never lose other finished stages
            stage_results[name] = _failed(default_ver, a.seed, _exc_reason("stage_crashed", exc))

    report = build_report(stage_results, seed=a.seed, label=a.label, extra_banned=extra_banned)
    md = render_markdown(report)
    write_errors: list[str] = []
    if a.out is not None:
        try:
            results.write_run(a.out, report)
        except (OSError, ValueError) as exc:
            write_errors.append(f"--out: {exc}")
    if md_path is not None:
        try:
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(md, encoding="utf-8")
        except (OSError, ValueError) as exc:
            write_errors.append(f"--markdown-out: {exc}")
    if a.record_jsonl:
        try:
            summary_metrics = {
                "schema_version": report["schema_version"],
                "suite_version": report["suite_version"],
                "seed": report["seed"],
                "stages_ok": [k for k, v in report["stages"].items() if v["status"] == "ok"],
                "stages_partial": [k for k, v in report["stages"].items() if v["status"] == "partial"],
                "stages_failed": [k for k, v in report["stages"].items() if v["status"] == "failed"],
                "stages_skipped": [k for k, v in report["stages"].items() if v["status"] == "skipped"],
            }
            backend_label = report["label"] or "hardware"
            row_check = {"backend": backend_label, "metrics": summary_metrics, "notes": PRIVACY_NOTICE,
                         "machine": report["hardware"]}
            assert_privacy_safe(row_check, extra_banned=extra_banned)
            results.record("hardware", backend_label, summary_metrics,
                           notes=PRIVACY_NOTICE, machine=report["hardware"])
        except (OSError, ValueError) as exc:
            write_errors.append(f"--record-jsonl: {exc}")
    print(md)
    for err in write_errors:
        print(f"error: failed to write {err}", file=sys.stderr)
    return 2 if write_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
