"""One command for comparing hardware across all assistant stages with a standard, privacy-safe report.

Usage:
  python -m onmysayso_bench.hardware --out run.json [--markdown-out run.md] [stage options...]
  python -m onmysayso_bench.hardware --compare run_a.json run_b.json ...

Stages: ``chat``, ``decision``, ``stt``, ``tts``, ``speaker_embedding``. Every stage is optional and is always
present in the report (either ``ok`` or ``skipped`` with a reason, never silently missing).
"""

from __future__ import annotations

import argparse
import getpass
import json
import math
import os
import re
import sys
import time
import wave
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from onmysayso_bench import local_bench, results
from onmysayso_bench.eval_score import median, percentile
from onmysayso_bench.household_cases import CASE_SETS

SCHEMA_VERSION = 1
SUITE_VERSION = "hw-bench-v1"
DEFAULT_SEED = 42
PRIVACY_NOTICE = "This file contains no host names, user names, file paths, or network addresses."

STAGES: tuple[str, ...] = ("chat", "decision", "stt", "tts", "speaker_embedding")
HOSTED_DECISION_PREFIXES: tuple[str, ...] = ("jev", "decisions_", "go=", "struct=", "duplexjev", "openjev")
SPEAKER_MODELS: dict[str, str] = {
    "campplus": "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
    "wespeaker_resnet34": "wespeaker_en_voxceleb_resnet34.onnx",
    "ecapa": "voxceleb_ECAPA512.onnx",
}

TTS_PHRASES: tuple[str, ...] = (
    "Set a timer for ten minutes.",
    "Turn on the living room light.",
    "What is the weather tomorrow?",
    "Add milk and bread to the shopping list.",
    "It will be mostly sunny with a light breeze this afternoon.",
    "Good morning. You have no alarms set for today, and the kitchen temperature is comfortable.",
)

CASE_SET_VERSIONS: dict[str, str] = {
    "chat_base": "chat-base-v1",
    "chat_extended": "chat-extended-v1",
    "decision": "decision-intents-v1",
    "stt_synthetic": "stt-synthetic-v1",
    "stt_dir": "stt-dir-v1",
    "tts": "tts-phrases-v1",
    "speaker_embedding": "speaker-synthetic-v1",
}

FORBIDDEN_KEYS: frozenset[str] = frozenset({
    "host", "hostname", "nodename", "username", "user", "url", "base_url",
    "address", "ip", "path", "file", "filename", "audio_dir", "home", "cwd",
})

_URL_RE = re.compile(r"\b(?:https?|tcp|ws|wss|ssh|file)://[^\s'\"<>]+", re.I)
_IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
_UNIX_PATH_RE = re.compile(r"(?<![A-Za-z0-9_.-])/(?:Users|home|root|opt|var|tmp|etc|private|Volumes)/[^\s'\",:)]+")
_HOME_PATH_RE = re.compile(r"(?<![A-Za-z0-9_.-])~/[^\s'\",:)]+")
_WIN_PATH_RE = re.compile(r"\b[A-Za-z]:\\[^\s'\",]+")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_HOST_SUFFIX_RE = re.compile(r"\b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:local|lan|internal|ts\.net|home\.arpa)\b", re.I)


def _runtime_identity_tokens() -> list[str]:
    tokens: list[str] = []
    try:
        node = os.uname().nodename.strip()
    except OSError:
        node = ""
    if len(node) >= 3:
        tokens.append(node)
        short = node.split(".", 1)[0]
        if len(short) >= 3 and short != node:
            tokens.append(short)
    for cand in (os.environ.get("USER", ""), os.environ.get("LOGNAME", "")):
        c = cand.strip()
        if len(c) >= 3 and c not in tokens:
            tokens.append(c)
    try:
        u = getpass.getuser().strip()
        if len(u) >= 3 and u not in tokens:
            tokens.append(u)
    except (OSError, KeyError):
        return tokens
    return tokens


def _word_re(token: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])", re.I)


def _scrub_text(text: str, extra_banned: Iterable[str] = ()) -> str:
    """Redact URLs, IP addresses, paths, emails, local host suffixes, host/user names, and extra banned values."""
    out = _URL_RE.sub("<url>", text)
    out = _EMAIL_RE.sub("<email>", out)
    out = _IPV4_RE.sub("<ip>", out)
    out = _UNIX_PATH_RE.sub("<path>", out)
    out = _HOME_PATH_RE.sub("<path>", out)
    out = _WIN_PATH_RE.sub("<path>", out)
    out = _HOST_SUFFIX_RE.sub("<host>", out)
    for tok in sorted({t for t in (*_runtime_identity_tokens(), *extra_banned) if t and len(t) >= 3}, key=len, reverse=True):
        out = _word_re(tok).sub("<redacted>", out)
    return out


def find_private_leaks(obj: Any, *, extra_banned: Iterable[str] = ()) -> list[str]:
    """Return dotted field paths that appear to contain host names, user names, file paths, or addresses."""
    leaks: list[str] = []
    banned = sorted({t for t in (*_runtime_identity_tokens(), *extra_banned) if t and len(t) >= 3}, key=len, reverse=True)
    banned_res = [_word_re(t) for t in banned]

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
            if _URL_RE.search(val):
                leaks.append(f"{loc}:url")
            if _EMAIL_RE.search(val):
                leaks.append(f"{loc}:email")
            if _IPV4_RE.search(val):
                leaks.append(f"{loc}:ipv4")
            if _UNIX_PATH_RE.search(val) or _HOME_PATH_RE.search(val) or _WIN_PATH_RE.search(val):
                leaks.append(f"{loc}:path")
            if _HOST_SUFFIX_RE.search(val):
                leaks.append(f"{loc}:hostname")
            if any(rx.search(val) for rx in banned_res):
                leaks.append(f"{loc}:identity")

    scan(obj, "")
    return leaks


def assert_privacy_safe(report: dict[str, Any], *, extra_banned: Iterable[str] = ()) -> None:
    leaks = find_private_leaks(report, extra_banned=extra_banned)
    if leaks:
        raise ValueError("privacy check failed for hardware report: " + ", ".join(leaks))


def _skip(stage: str, case_set_version: str, seed: int, reason: str, *, extra_banned: Iterable[str] = ()) -> dict[str, Any]:
    return {
        "status": "skipped",
        "reason": _scrub_text(reason, extra_banned),
        "case_set_version": case_set_version,
        "seed": seed,
        "n": 0,
        "model": None,
        "latency": None,
        "throughput": None,
        "peak_memory_gb": None,
        "quality": None,
        "extra": {},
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
    extra: dict[str, Any] | None = None,
    extra_banned: Iterable[str] = (),
) -> dict[str, Any]:
    def _clean(s: str | None) -> str | None:
        return _scrub_text(s, extra_banned) if s is not None else None

    return {
        "status": "ok",
        "reason": None,
        "case_set_version": case_set_version,
        "seed": seed,
        "n": n,
        "model": {
            "name": _clean(model_name) or "unknown",
            "file_or_quant": _clean(file_or_quant),
            "server": _clean(server),
            "server_version": _clean(server_version),
        },
        "latency": {
            "p50_ms": round(p50_ms, 2) if p50_ms is not None else None,
            "p95_ms": round(p95_ms, 2) if p95_ms is not None else None,
            "unit": "ms",
        },
        "throughput": {
            "value": round(throughput_value, 2) if throughput_value is not None else None,
            "unit": throughput_unit,
        },
        "peak_memory_gb": round(peak_memory_gb, 4) if peak_memory_gb is not None else None,
        "quality": quality,
        "extra": extra or {},
    }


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
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower()).split()


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Standard Levenshtein word error rate (0.0 = exact match)."""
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


def _pcm_signal_stats(pcm: bytes, sample_rate: int, width: int, channels: int) -> tuple[float, bool, bool, bool]:
    if not pcm or width != 2 or channels < 1 or sample_rate <= 0:
        return 0.0, False, False, False
    n_samples = len(pcm) // (width * channels)
    arr = np.frombuffer(pcm[: n_samples * width * channels], dtype="<i2").astype(np.float64)
    duration_s = n_samples / sample_rate
    if arr.size == 0:
        return 0.0, False, False, False
    rms = float(np.sqrt(np.mean(arr * arr)))
    peak = float(np.max(np.abs(arr)))
    non_empty = duration_s > 0.05
    no_clip = peak < 32760.0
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
    cases: str = "base",
    reply_runs: int = 1,
    mem_gb: float | None = None,
    seed: int = DEFAULT_SEED,
    runner: Callable[..., dict[str, Any]] | None = None,
    probe: Callable[..., dict[str, Any]] | None = None,
    model_info_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    case_ver = CASE_SET_VERSIONS["chat_extended" if cases == "extended" else "chat_base"]
    if not base_url:
        return _skip("chat", case_ver, seed, "no --chat-url provided")
    if not model:
        return _skip("chat", case_ver, seed, "no --chat-model provided")
    if cases not in CASE_SETS:
        return _skip("chat", case_ver, seed, f"unknown chat case set: {cases}")
    hdrs = local_bench.auth_headers(api_key_env)
    info = (model_info_fn or local_bench.fetch_model_info)(base_url, hdrs)
    srv = server or info.get("server_header")
    run_fn = runner or local_bench.run
    probe_fn = probe or local_bench.reply_probe
    banned = [base_url]
    try:
        m = run_fn(base_url, model, reasoning, cap, hdrs, reasoning_style, CASE_SETS[cases])
        rep = probe_fn(base_url, model, reasoning, hdrs, reasoning_style, reply_runs)
    except (OSError, ValueError, RuntimeError) as exc:
        return _skip("chat", case_ver, seed, f"chat benchmark failed: {type(exc).__name__}", extra_banned=banned)
    return _ok(
        case_set_version=case_ver,
        seed=seed,
        n=int(m.get("turns") or 0),
        model_name=model,
        file_or_quant=quant,
        server=srv,
        server_version=server_version,
        p50_ms=m.get("ttft_ms_p50"),
        p95_ms=m.get("ttft_ms_p95"),
        throughput_value=m.get("decode_tps_p50"),
        throughput_unit="tok/s",
        peak_memory_gb=mem_gb,
        quality={
            "metric": "correct_rate",
            "score": m.get("correct_rate"),
            "ci95": m.get("correct_ci95"),
            "arg_acc_mean": m.get("arg_acc_mean"),
            "wrong_calls": m.get("wrong_calls"),
            "missed": m.get("missed"),
            "invalid_json_calls": m.get("invalid_json_calls"),
            "over_cap": m.get("over_cap"),
            "errors": m.get("errors"),
        },
        extra={
            "cases": cases,
            "reasoning": reasoning,
            "reasoning_style": reasoning_style,
            "cap": cap,
            "tokens_p50": m.get("tokens_p50"),
            "reply_total_ms_p50": rep.get("reply_total_ms"),
            "reply_total_ms_p95": rep.get("reply_total_ms_p95"),
            "reply_runs": rep.get("reply_runs"),
            "memory_note": "caller-supplied" if mem_gb is not None else "server memory not readable remotely",
        },
        extra_banned=banned,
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
    banned = [decision_url] if decision_url else []
    if not backend and router_factory is None:
        return _skip("decision", case_ver, seed, "no --decision-backend provided")
    if backend and backend.startswith(HOSTED_DECISION_PREFIXES):
        return _skip("decision", case_ver, seed, "hosted decision backends are excluded from hardware benchmarks",
                     extra_banned=banned)
    from onmysayso_router.intents import load, score

    try:
        router = router_factory() if router_factory is not None else _make_local_decision_router(
            backend or "", decision_url, api_key_env
        )
        all_rows = (rows_loader or load)()
        dev = [r for r in all_rows if r.get("split") == "dev"]
        test = [r for r in all_rows if r.get("split") == "test"]
        if limit is not None and 0 < limit < len(test):
            rng = random.Random(seed)
            test = rng.sample(test, limit)
        fit = getattr(router, "fit", None)
        if callable(fit) and dev:
            fit([r["text"] for r in dev], [r["skill"] for r in dev])
        t0 = time.perf_counter()
        preds = [router.route(r["text"]) for r in test]
        total_s = time.perf_counter() - t0
    except (ImportError, OSError, ValueError, RuntimeError, KeyError) as exc:
        return _skip("decision", case_ver, seed, f"decision benchmark failed: {type(exc).__name__}",
                     extra_banned=banned)
    m = score(test, preds)
    throughput = (len(test) / total_s) if total_s > 0 and test else None
    model_name = model or getattr(router, "name", None) or backend or "local-router"
    return _ok(
        case_set_version=case_ver,
        seed=seed,
        n=len(test),
        model_name=str(model_name),
        file_or_quant=quant,
        server=server,
        server_version=server_version,
        p50_ms=m.get("p50_ms"),
        p95_ms=m.get("p95_ms"),
        throughput_value=throughput,
        throughput_unit="req/s",
        peak_memory_gb=results.read_peak_memory_gb(),
        quality={
            "metric": "skill_acc",
            "score": m.get("skill_acc"),
            "skill_recall": m.get("skill_recall"),
            "wrong_skill_rate": m.get("wrong_skill_rate"),
            "false_fast_path_rate": m.get("false_fast_path_rate"),
            "param_exact": m.get("param_exact"),
            "ambiguity_detection": m.get("ambiguity_detection"),
        },
        extra={"dev_n": len(dev), "total_wall_s": round(total_s, 3)},
        extra_banned=banned,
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
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
                raise ValueError("expected mono 16-bit PCM wav")
            items.append((wf.readframes(wf.getnframes()), wf.getframerate(), text))
    if not items:
        raise ValueError("empty STT manifest")
    return items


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
    banned: list[str] = [wyoming] if wyoming else []
    if cases_dir is not None:
        banned.append(str(cases_dir))
    if not wyoming and transcribe_fn is None:
        return _skip("stt", case_ver, seed, "no --stt-wyoming provided", extra_banned=banned)
    if transcribe_fn is None:
        try:
            host, port = _parse_host_port(wyoming or "")
            banned.append(host)
        except ValueError:
            return _skip("stt", case_ver, seed, "invalid --stt-wyoming value (expected host:port)", extra_banned=banned)

        def _call(pcm: bytes, sr: int) -> tuple[str, float]:
            return local_bench.wyoming_transcribe(host, port, pcm, sample_rate=sr, language=language)

        fn = _call
    else:
        fn = transcribe_fn
    if cases_dir is not None:
        try:
            clips = _load_stt_manifest(cases_dir)
        except (OSError, ValueError, wave.Error) as exc:
            return _skip("stt", case_ver, seed, f"failed to load STT cases: {type(exc).__name__}", extra_banned=banned)
    else:
        clips = [
            (_float_to_pcm16(generate_synthetic_speech(d, seed + i, f0_hz=135.0 + 25.0 * i)), 16000, "")
            for i, d in enumerate((1.0, 2.0, 3.0, 4.0))
        ]
    latencies: list[float] = []
    audio_s = 0.0
    wall_ms = 0.0
    wers: list[float] = []
    exact = 0
    ok_calls = 0
    errors = 0
    for pcm, sr, ref in clips:
        audio_s += (len(pcm) / 2) / sr
        try:
            hyp, elapsed_ms = fn(pcm, sr)
        except (OSError, ValueError, RuntimeError):
            errors += 1
            continue
        ok_calls += 1
        latencies.append(elapsed_ms)
        wall_ms += elapsed_ms
        if has_dir:
            w = word_error_rate(ref, hyp)
            wers.append(w)
            if w == 0.0:
                exact += 1
    if ok_calls == 0:
        return _skip("stt", case_ver, seed, f"all {errors} STT calls failed", extra_banned=banned)
    xrt = (audio_s / (wall_ms / 1000.0)) if wall_ms > 0 else None
    if has_dir:
        mean_wer = round(sum(wers) / len(wers), 4)
        quality: dict[str, Any] = {
            "metric": "1-wer",
            "score": round(max(0.0, 1.0 - mean_wer), 4),
            "wer": mean_wer,
            "exact_match_rate": round(exact / len(wers), 4),
            "errors": errors,
        }
    else:
        quality = {
            "metric": "synthetic_probe_ok",
            "score": round(ok_calls / len(clips), 4),
            "errors": errors,
            "note": "synthetic waveform probe; supply --stt-cases-dir with manifest.jsonl for real WER",
        }
    return _ok(
        case_set_version=case_ver,
        seed=seed,
        n=len(clips),
        model_name=model or "wyoming-stt",
        file_or_quant=quant,
        server=server or ("wyoming" if wyoming else None),
        server_version=server_version,
        p50_ms=median(latencies),
        p95_ms=percentile(latencies, 95),
        throughput_value=xrt,
        throughput_unit="xRT",
        peak_memory_gb=results.read_peak_memory_gb(),
        quality=quality,
        extra={"audio_s": round(audio_s, 2), "language": language},
        extra_banned=banned,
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
    banned: list[str] = [wyoming] if wyoming else []
    if not wyoming and synthesize_fn is None:
        return _skip("tts", case_ver, seed, "no --tts-wyoming provided")
    if synthesize_fn is None:
        try:
            host, port = _parse_host_port(wyoming or "")
            banned.append(host)
        except ValueError:
            return _skip("tts", case_ver, seed, "invalid --tts-wyoming value (expected host:port)", extra_banned=banned)

        def _call(text: str) -> tuple[bytes, int, int, int, float | None, float]:
            return local_bench.wyoming_synthesize(host, port, text, voice=voice)

        fn = _call
    else:
        fn = synthesize_fn
    latencies: list[float] = []
    ttfas: list[float] = []
    total_audio_s = 0.0
    total_wall_ms = 0.0
    non_empty = no_clip = signal_ok = errors = 0
    for phrase in TTS_PHRASES:
        try:
            pcm, rate, width, channels, ttfa_ms, total_ms = fn(phrase)
        except (OSError, ValueError, RuntimeError):
            errors += 1
            continue
        dur_s, ne, nc, ok = _pcm_signal_stats(pcm, rate, width, channels)
        total_audio_s += dur_s
        total_wall_ms += total_ms
        latencies.append(total_ms)
        if ttfa_ms is not None:
            ttfas.append(ttfa_ms)
        non_empty += int(ne)
        no_clip += int(nc)
        signal_ok += int(ok)
    if not latencies:
        return _skip("tts", case_ver, seed, f"all {errors} TTS calls failed", extra_banned=banned)
    n = len(TTS_PHRASES)
    xrt = (total_audio_s / (total_wall_ms / 1000.0)) if total_wall_ms > 0 else None
    return _ok(
        case_set_version=case_ver,
        seed=seed,
        n=n,
        model_name=model or voice or "wyoming-tts",
        file_or_quant=quant,
        server=server or ("wyoming" if wyoming else None),
        server_version=server_version,
        p50_ms=median(latencies),
        p95_ms=percentile(latencies, 95),
        throughput_value=xrt,
        throughput_unit="xRT",
        peak_memory_gb=results.read_peak_memory_gb(),
        quality={
            "metric": "signal_ok_rate",
            "score": round(signal_ok / n, 4),
            "non_empty_rate": round(non_empty / n, 4),
            "no_clip_rate": round(no_clip / n, 4),
            "errors": errors,
        },
        extra={
            "audio_s": round(total_audio_s, 2),
            "ttfa_ms_p50": round(m, 2) if (m := median(ttfas)) is not None else None,
            "ttfa_ms_p95": round(p, 2) if (p := percentile(ttfas, 95)) is not None else None,
        },
        extra_banned=banned,
    )


def _load_speaker_embedder(model: str, num_threads: int) -> tuple[Callable[[np.ndarray], np.ndarray], str]:
    if model not in SPEAKER_MODELS:
        raise ValueError(f"unknown speaker model: {model}")
    vendor = Path(os.environ.get("HA_VENDOR_DIR", Path.home() / "onmysayso-data" / "vendor"))
    if model in ("campplus", "wespeaker_resnet34"):
        try:
            import sherpa_onnx  # pyright: ignore[reportMissingImports]
        except ImportError as exc:
            raise RuntimeError("sherpa-onnx not installed (install onmysayso-bench[speaker])") from exc
        weights = vendor / "sherpa-models" / SPEAKER_MODELS[model]
        if not weights.is_file():
            raise RuntimeError(f"speaker weights missing for {model}")
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(weights), num_threads=num_threads, provider="cpu"
        )
        sx = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)

        def run(x: np.ndarray) -> np.ndarray:
            s = sx.create_stream()
            s.accept_waveform(sample_rate=16000, waveform=np.asarray(x, dtype=np.float32))
            s.input_finished()
            return np.asarray(sx.compute(s), dtype=np.float64)

        return run, "sherpa-onnx"

    try:
        import kaldi_native_fbank as knf  # pyright: ignore[reportMissingImports]
        import onnxruntime as ort  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise RuntimeError("kaldi-native-fbank/onnxruntime not installed (install onmysayso-bench[speaker])") from exc
    weights = vendor / "wespeaker-ecapa" / SPEAKER_MODELS[model]
    if not weights.is_file():
        raise RuntimeError(f"speaker weights missing for {model}")
    so = ort.SessionOptions()
    so.intra_op_num_threads = num_threads
    sess = ort.InferenceSession(str(weights), so, providers=["CPUExecutionProvider"])

    def run_ecapa(x: np.ndarray) -> np.ndarray:
        opts = knf.FbankOptions()
        opts.frame_opts.dither = 0.0
        opts.frame_opts.samp_freq = 16000
        opts.mel_opts.num_bins = 80
        fb = knf.OnlineFbank(opts)
        fb.accept_waveform(16000, (np.asarray(x, dtype=np.float32) * 32768.0).tolist())
        fb.input_finished()
        feats = np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)])
        feats = feats - feats.mean(axis=0, keepdims=True)
        return np.asarray(sess.run(None, {"feats": feats[None].astype(np.float32)})[0], dtype=np.float64)[0]

    return run_ecapa, "onnxruntime"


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
    if not model and embed_fn is None:
        return _skip("speaker_embedding", case_ver, seed, "no --speaker-model provided")
    detected_server = server
    if embed_fn is None:
        try:
            fn, inferred_server = _load_speaker_embedder(model or "", threads)
            detected_server = server or inferred_server
        except (OSError, ValueError, RuntimeError) as exc:
            return _skip("speaker_embedding", case_ver, seed, str(exc))
    else:
        fn = embed_fn
    probes = [
        (v, generate_synthetic_speech(dur, seed + v * 10 + j, f0_hz=f0), dur)
        for v, f0 in enumerate((115.0, 185.0, 260.0))
        for j, dur in enumerate((2.0, 3.0))
    ]
    latencies: list[float] = []
    embeddings: list[tuple[int, np.ndarray]] = []
    audio_s = 0.0
    wall_ms = 0.0
    finite_ok = errors = 0
    dim: int | None = None
    for voice_id, wave_f32, dur in probes:
        audio_s += dur
        t0 = time.perf_counter()
        try:
            emb = np.asarray(fn(wave_f32), dtype=np.float64).ravel()
        except (OSError, ValueError, RuntimeError):
            errors += 1
            continue
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms)
        wall_ms += elapsed_ms
        if emb.size > 0 and bool(np.all(np.isfinite(emb))) and float(np.linalg.norm(emb)) > 0.0:
            finite_ok += 1
            dim = int(emb.size)
            embeddings.append((voice_id, emb))
    if not latencies:
        return _skip("speaker_embedding", case_ver, seed, f"all {errors} speaker embedding calls failed")
    same_sims: list[float] = []
    diff_sims: list[float] = []
    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            vi, ei = embeddings[i]
            vj, ej = embeddings[j]
            sim = _cosine(ei, ej)
            (same_sims if vi == vj else diff_sims).append(sim)
    gap = round(float(np.mean(same_sims) - np.mean(diff_sims)), 4) if same_sims and diff_sims else None
    xrt = (audio_s / (wall_ms / 1000.0)) if wall_ms > 0 else None
    return _ok(
        case_set_version=case_ver,
        seed=seed,
        n=len(probes),
        model_name=model or "custom-embedder",
        file_or_quant=quant or ("fp32" if model == "ecapa" else None),
        server=detected_server,
        server_version=server_version,
        p50_ms=median(latencies),
        p95_ms=percentile(latencies, 95),
        throughput_value=xrt,
        throughput_unit="xRT",
        peak_memory_gb=results.read_peak_memory_gb(),
        quality={
            "metric": "finite_rate",
            "score": round(finite_ok / len(probes), 4),
            "dim": dim,
            "same_minus_diff_cosine": gap,
            "errors": errors,
            "note": "synthetic waveform sanity check; not real speaker EER",
        },
        extra={"audio_s": round(audio_s, 2), "threads": threads},
    )


def build_report(
    stage_results: dict[str, dict[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
    label: str | None = None,
    hardware: dict[str, Any] | None = None,
    extra_banned: Iterable[str] = (),
) -> dict[str, Any]:
    """Assemble and privacy-check one complete hardware benchmark report."""
    hw = hardware if hardware is not None else results.hardware_info()
    stages: dict[str, dict[str, Any]] = {}
    for name in STAGES:
        if name in stage_results:
            stages[name] = stage_results[name]
        else:
            default_ver = CASE_SET_VERSIONS["chat_base"] if name == "chat" else (
                CASE_SET_VERSIONS["stt_synthetic"] if name == "stt" else CASE_SET_VERSIONS[name]
            )
            stages[name] = _skip(name, default_ver, seed, "not selected")
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "suite_version": SUITE_VERSION,
        "privacy_notice": PRIVACY_NOTICE,
        "ts": datetime.now(UTC).isoformat(),
        "label": _scrub_text(label, extra_banned) if label else None,
        "seed": seed,
        "hardware": hw,
        "stages": stages,
    }
    assert_privacy_safe(report, extra_banned=extra_banned)
    return report


def _fmt_num(val: Any) -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:.3g}"
    return str(val)


def _stage_model_cell(stage: dict[str, Any]) -> str:
    m = stage.get("model")
    if not isinstance(m, dict):
        return "—"
    parts = [str(m.get("name") or "unknown")]
    if m.get("file_or_quant"):
        parts.append(str(m["file_or_quant"]))
    srv = " ".join(x for x in (m.get("server"), m.get("server_version")) if x)
    if srv:
        parts.append(f"({srv})")
    return " ".join(parts)


def _stage_quality_cell(stage: dict[str, Any]) -> str:
    q = stage.get("quality")
    if not isinstance(q, dict):
        return "—"
    return f"{q.get('metric', 'score')}={_fmt_num(q.get('score'))}"


def _stage_tp_cell(stage: dict[str, Any]) -> str:
    tp = stage.get("throughput")
    if not isinstance(tp, dict) or tp.get("value") is None:
        return "—"
    return f"{_fmt_num(tp['value'])} {tp.get('unit', '')}".strip()


def _stage_lat_cell(stage: dict[str, Any]) -> str:
    lat = stage.get("latency")
    if not isinstance(lat, dict):
        return "—"
    return f"{_fmt_num(lat.get('p50_ms'))} / {_fmt_num(lat.get('p95_ms'))}"


def _hw_label(report: dict[str, Any]) -> str:
    hw = report.get("hardware") or {}
    name = report.get("label") or hw.get("chip") or "unknown"
    ram = f"{hw['ram_gb']} GB" if hw.get("ram_gb") else ""
    return " · ".join(x for x in (str(name), str(hw.get("os") or ""), ram) if x)


def render_markdown(report: dict[str, Any]) -> str:
    hw = report.get("hardware") or {}
    lines = [
        f"# Hardware benchmark ({report.get('suite_version')})",
        "",
        f"> {report.get('privacy_notice', PRIVACY_NOTICE)}",
        "",
        f"- **Hardware:** {hw.get('chip', 'unknown')} ({hw.get('arch', 'unknown')}, {hw.get('ram_gb', 0)} GB RAM)",
        f"- **OS:** {hw.get('os', 'unknown')}",
        f"- **GPU / Driver / Power:** {hw.get('gpu') or '—'} / {hw.get('driver') or '—'} / {hw.get('power_mode') or '—'}",
        f"- **Seed:** {report.get('seed')}",
        "",
        "| Stage | Status | Model | p50 / p95 (ms) | Throughput | Peak mem (GB) | Quality | Reason / notes |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in STAGES:
        s = (report.get("stages") or {}).get(name) or {}
        status = s.get("status", "skipped")
        note = s.get("reason") or f"cases={s.get('case_set_version', '—')}, n={s.get('n', 0)}"
        lines.append(
            f"| `{name}` | {status} | {_stage_model_cell(s)} | {_stage_lat_cell(s)} | "
            f"{_stage_tp_cell(s)} | {_fmt_num(s.get('peak_memory_gb'))} | {_stage_quality_cell(s)} | {note} |"
        )
    lines.append("")
    return "\n".join(lines)


def compare_reports(reports: Sequence[dict[str, Any]]) -> str:
    """Compare two or more reports; raises ``ValueError`` if suite or stage case-set versions differ."""
    if not reports:
        raise ValueError("need at least one report to compare")
    schemas = {r.get("schema_version") for r in reports}
    if len(schemas) != 1:
        raise ValueError(f"cannot compare different schema_version values: {sorted(map(str, schemas))}")
    suites = {r.get("suite_version") for r in reports}
    if len(suites) != 1:
        raise ValueError(f"cannot compare different suite_version values: {sorted(map(str, suites))}")
    for stage in STAGES:
        versions = {
            (r.get("stages") or {}).get(stage, {}).get("case_set_version")
            for r in reports
            if (r.get("stages") or {}).get(stage, {}).get("status") == "ok"
        }
        if len(versions) > 1:
            raise ValueError(f"cannot compare stage {stage!r} with different case_set_version values: {sorted(map(str, versions))}")

    labels = [_hw_label(r) for r in reports]
    lines = [
        f"# Hardware comparison ({next(iter(suites))})",
        "",
        f"> {PRIVACY_NOTICE}",
        "",
        "| Stage | Run | Status | Model | p50 / p95 (ms) | Throughput | Peak mem (GB) | Quality |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for stage in STAGES:
        for lbl, r in zip(labels, reports, strict=True):
            s = (r.get("stages") or {}).get(stage) or {}
            status = s.get("status", "skipped")
            qual = _stage_quality_cell(s) if status == "ok" else str(s.get("reason") or "skipped")
            lines.append(
                f"| `{stage}` | {lbl} | {status} | {_stage_model_cell(s)} | {_stage_lat_cell(s)} | "
                f"{_stage_tp_cell(s)} | {_fmt_num(s.get('peak_memory_gb'))} | {qual} |"
            )
    lines.append("")
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run or compare privacy-safe hardware benchmarks.")
    ap.add_argument("--compare", nargs="+", metavar="JSON", help="compare saved JSON reports instead of running")
    ap.add_argument("--out", type=Path, default=None, help="output JSON path (one file per run)")
    ap.add_argument("--markdown-out", type=Path, default=None, help="markdown summary path (default: next to --out)")
    ap.add_argument("--label", default=None, help="short label for this run (must contain no host/user/path/ip)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--stages", default=",".join(STAGES), help="comma-separated stages to run")
    ap.add_argument("--record-jsonl", action="store_true", help="also append a summary row via results.record")

    ap.add_argument("--chat-url", default=None)
    ap.add_argument("--chat-model", default=None)
    ap.add_argument("--chat-quant", default=None)
    ap.add_argument("--chat-server", default=None)
    ap.add_argument("--chat-server-version", default=None)
    ap.add_argument("--chat-api-key-env", default=None)
    ap.add_argument("--chat-reasoning", default="off", choices=["off", "low", "high", "xhigh"])
    ap.add_argument("--chat-reasoning-style", default="all", choices=["all", "ds4"])
    ap.add_argument("--chat-cap", type=int, default=1024)
    ap.add_argument("--chat-cases", default="base", choices=sorted(CASE_SETS))
    ap.add_argument("--chat-reply-runs", type=int, default=1)
    ap.add_argument("--chat-mem-gb", type=float, default=None)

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


def main(argv: Sequence[str] | None = None) -> int:
    a = _parse_args(argv)
    if a.compare:
        try:
            loaded = [json.loads(Path(p).read_text()) for p in a.compare]
            print(compare_reports(loaded))
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return 0

    selected = {s.strip() for s in a.stages.split(",") if s.strip()}
    unknown = selected - set(STAGES)
    if unknown:
        print(f"error: unknown stage(s): {', '.join(sorted(unknown))}", file=sys.stderr)
        return 2

    extra_banned = [
        x for x in (a.chat_url, a.decision_url, a.stt_wyoming, a.tts_wyoming,
                    str(a.stt_cases_dir) if a.stt_cases_dir else None)
        if x
    ]
    stage_results: dict[str, dict[str, Any]] = {}
    if "chat" in selected:
        stage_results["chat"] = run_chat_stage(
            base_url=a.chat_url, model=a.chat_model, quant=a.chat_quant, server=a.chat_server,
            server_version=a.chat_server_version, api_key_env=a.chat_api_key_env,
            reasoning=a.chat_reasoning, reasoning_style=a.chat_reasoning_style, cap=a.chat_cap,
            cases=a.chat_cases, reply_runs=a.chat_reply_runs, mem_gb=a.chat_mem_gb, seed=a.seed,
        )
    if "decision" in selected:
        stage_results["decision"] = run_decision_stage(
            backend=a.decision_backend, decision_url=a.decision_url, model=a.decision_model,
            quant=a.decision_quant, server=a.decision_server, server_version=a.decision_server_version,
            api_key_env=a.decision_api_key_env, limit=a.decision_limit, seed=a.seed,
        )
    if "stt" in selected:
        stage_results["stt"] = run_stt_stage(
            wyoming=a.stt_wyoming, cases_dir=a.stt_cases_dir, model=a.stt_model, quant=a.stt_quant,
            server=a.stt_server, server_version=a.stt_server_version, language=a.stt_language, seed=a.seed,
        )
    if "tts" in selected:
        stage_results["tts"] = run_tts_stage(
            wyoming=a.tts_wyoming, voice=a.tts_voice, model=a.tts_model, quant=a.tts_quant,
            server=a.tts_server, server_version=a.tts_server_version, seed=a.seed,
        )
    if "speaker_embedding" in selected:
        stage_results["speaker_embedding"] = run_speaker_stage(
            model=a.speaker_model, quant=a.speaker_quant, server=a.speaker_server,
            server_version=a.speaker_server_version, threads=a.speaker_threads, seed=a.seed,
        )

    report = build_report(stage_results, seed=a.seed, label=a.label, extra_banned=extra_banned)
    md = render_markdown(report)
    if a.out is not None:
        results.write_run(a.out, report)
        md_path = a.markdown_out if a.markdown_out is not None else a.out.with_suffix(".md")
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md)
    elif a.markdown_out is not None:
        a.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        a.markdown_out.write_text(md)
    if a.record_jsonl:
        summary_metrics = {
            "suite_version": report["suite_version"],
            "stages_ok": [k for k, v in report["stages"].items() if v["status"] == "ok"],
            "stages_skipped": [k for k, v in report["stages"].items() if v["status"] == "skipped"],
        }
        results.record("hardware", a.label or report["hardware"]["chip"], summary_metrics,
                       notes=PRIVACY_NOTICE, machine=report["hardware"])
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
