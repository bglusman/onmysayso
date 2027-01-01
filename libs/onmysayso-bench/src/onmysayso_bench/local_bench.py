"""Benchmark a local OpenAI-compatible LLM server (llama-server, mlx_lm.server, oMLX, Splash, ds4-server)
on voice-turn-sized household prompts: TTFT, decode tok/s, reasoning on/off, tool-call validity, and
runaway-reasoning count against a token cap. Pure helpers are tested in libs/onmysayso-bench/tests/test_local_bench.py.

Usage: unset UV_ENV_FILE; uv run python -m onmysayso_bench.local_bench --base http://127.0.0.1:18090/v1 \
    --model qwen4-35b-a3b --backend llamacpp-q4km --machine mac-a --reasoning off
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import time
import urllib.error
import urllib.request
from typing import Any, Iterable

from onmysayso_bench.household_cases import CASE_SETS
from onmysayso_bench.eval_cases import (
    CONVERSATIONS,
    SYSTEM,
    TOOL_DECLS,
    TOOL_RESULTS,
)
from onmysayso_bench.eval_score import (
    grade_turn,
    median,
    percentile,
    summarize_turns,
)

# Examples: describe your own machines here.
MAC_A = {"host": "example-a", "chip": "a Mac with 96 GB", "ram_gb": 96.0, "os": "Darwin"}
MAC_B = {"host": "example-b", "chip": "a Mac with 64 GB", "ram_gb": 64.0, "os": "Darwin"}
GPU = {"host": "example-gpu", "chip": "a graphics card with 16 GB", "ram_gb": 0.0, "os": "Linux"}
MACHINES: dict[str, dict | None] = {"local": None, "mac-a": MAC_A, "mac-b": MAC_B, "gpu": GPU}


def auth_headers(key_env: str | None) -> dict[str, str]:
    """Request headers; the bearer key comes from the named env var so it never appears in argv or logs."""
    h = {"Content-Type": "application/json"}
    if key_env:
        h["Authorization"] = f"Bearer {os.environ[key_env]}"
    return h


def openai_tools(decls: list[dict] = TOOL_DECLS) -> list[dict]:
    """Gemini-style function_declarations -> OpenAI chat `tools`."""
    return [{"type": "function", "function": d} for group in decls for d in group["function_declarations"]]


MIN_DECODE_TOKENS = 8
MIN_DECODE_SPAN_S = 0.05


def stream_metrics(events: Iterable[tuple[float, dict]], t0: float, *, require_complete: bool = False,
                   saw_done: bool = False) -> dict[str, Any]:
    """Fold (timestamp, SSE chunk) pairs into timing, text, reasoning and tool calls.

    TTFT counts the first visible content, reasoning or tool-call delta. Decode tok/s uses the server's
    usage.completion_tokens when present, else the number of deltas, over first-to-last delta time, and is
    omitted (``None``) when too few tokens or too short a span make the estimate unreliable."""
    first = last = None
    n_deltas, text, reasoning, usage = 0, [], [], None
    finish_reason: str | None = None
    has_content_or_tool = False
    calls: dict[int, dict] = {}
    for ts, ch in events:
        if not isinstance(ch, dict):
            raise ValueError("stream_error")
        if ch.get("error"):
            raise ValueError("stream_error")
        raw_usage = ch.get("usage")
        if raw_usage is not None:
            if not isinstance(raw_usage, dict):
                raise ValueError("stream_error")
            usage = raw_usage
        raw_choices = ch.get("choices")
        if raw_choices is None:
            continue
        if not isinstance(raw_choices, list):
            raise ValueError("stream_error")
        for c in raw_choices:
            if not isinstance(c, dict):
                raise ValueError("stream_error")
            fr = c.get("finish_reason")
            if isinstance(fr, str) and fr:
                finish_reason = fr
            d = c.get("delta")
            if d is None:
                continue
            if not isinstance(d, dict):
                raise ValueError("stream_error")
            piece = d.get("content")
            if piece is not None and not isinstance(piece, str):
                raise ValueError("stream_error")
            piece = piece or ""
            think_raw = d.get("reasoning_content")
            if think_raw is None:
                think_raw = d.get("reasoning")
            if think_raw is not None and not isinstance(think_raw, str):
                raise ValueError("stream_error")
            think = think_raw or ""
            tcs = d.get("tool_calls")
            if tcs is None:
                tcs = []
            elif not isinstance(tcs, list):
                raise ValueError("stream_error")
            if not (piece or think or tcs):
                continue
            if piece:
                has_content_or_tool = True
            first = ts if first is None else first
            last = ts
            n_deltas += 1
            text.append(piece)
            reasoning.append(think)
            for tc in tcs:
                if not isinstance(tc, dict):
                    raise ValueError("stream_error")
                idx = tc.get("index", 0)
                if not isinstance(idx, int) or isinstance(idx, bool):
                    raise ValueError("stream_error")
                fn = tc.get("function")
                if fn is None:
                    fn = {}
                elif not isinstance(fn, dict):
                    raise ValueError("stream_error")
                fn_name = fn.get("name")
                fn_args = fn.get("arguments")
                if (fn_name is not None and not isinstance(fn_name, str)) or (
                    fn_args is not None and not isinstance(fn_args, str)
                ):
                    raise ValueError("stream_error")
                fn_name = fn_name or ""
                fn_args = fn_args or ""
                if fn_name or fn_args:
                    has_content_or_tool = True
                slot = calls.setdefault(idx, {"name": "", "arguments": ""})
                slot["name"] += fn_name
                slot["arguments"] += fn_args
    if require_complete:
        if not has_content_or_tool:
            raise ValueError("stream_error:no_content_or_tool")
        if not (finish_reason or saw_done):
            raise ValueError("stream_error:incomplete_stream")
    ct = (usage or {}).get("completion_tokens")
    toks = ct if (isinstance(ct, int) and not isinstance(ct, bool) and ct >= 0) else n_deltas
    span = (last - first) if first is not None and last is not None else 0.0
    credible = toks >= MIN_DECODE_TOKENS and span >= MIN_DECODE_SPAN_S
    return {
        "ttft_ms": None if first is None else round((first - t0) * 1000, 1),
        "completion_tokens": toks,
        "decode_tps": round((toks - 1) / span, 1) if credible else None,
        "text": "".join(text),
        "reasoning_chars": len("".join(reasoning)),
        "tool_calls": [calls[i] for i in sorted(calls)],
        "finish_reason": finish_reason,
        "has_content_or_tool": has_content_or_tool,
    }


def parse_calls(raw: list[dict]) -> tuple[list[dict], int]:
    """Decode tool-call argument JSON. Returns (calls as {name, args}, count of invalid-JSON calls)."""
    out, bad = [], 0
    for c in raw:
        try:
            args = json.loads(c["arguments"] or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments not an object")
        except (ValueError, TypeError):
            bad += 1
            continue
        out.append({"name": c["name"], "args": args})
    return out, bad


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson score interval for k successes out of n (None when n == 0)."""
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(max(0.0, mid - half), 3), round(min(1.0, mid + half), 3)


def over_cap(tokens: list[int], cap: int) -> int:
    """Turns whose completion hit the cap (runaway reasoning / looping)."""
    return sum(1 for t in tokens if t >= cap)


def reasoning_body(effort: str, style: str = "all") -> dict:
    """Request fields that turn Qwen4 reasoning on/off across servers (lenient servers ignore extra keys).

    style="ds4": ds4-server rejects reasoning_effort="off" and chat_template_kwargs ("invalid JSON request"),
    so send only its per-request switch."""
    if style == "ds4":
        return {"think": False, "thinking": {"type": "disabled"}} if effort == "off" else {"reasoning_effort": effort}
    body = {"reasoning_effort": effort, "chat_template_kwargs": {"reasoning_effort": effort,
                                                                  "enable_thinking": effort != "off"}}
    if effort == "off":
        body.update(think=False, thinking={"type": "disabled"})
    return body


def _sse(resp, done_flag: list[bool] | None = None) -> Iterable[tuple[float, dict]]:
    for line in resp:
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            if done_flag is not None:
                done_flag.append(True)
            return
        try:
            chunk = json.loads(data)
        except (ValueError, UnicodeDecodeError) as exc:
            raise ValueError("stream_error:bad_json") from exc
        yield time.perf_counter(), chunk


def chat(base: str, body: dict, headers: dict[str, str], timeout: float = 300) -> dict[str, Any]:
    req = urllib.request.Request(f"{base}/chat/completions", data=json.dumps(body).encode(), headers=headers)
    t0 = time.perf_counter()
    done_flag: list[bool] = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        m = stream_metrics(_sse(resp, done_flag), t0)
    if not m["has_content_or_tool"]:
        raise ValueError("stream_error:no_content_or_tool")
    if not (m["finish_reason"] or done_flag):
        raise ValueError("stream_error:incomplete_stream")
    return m


def fetch_model_info(base: str, headers: dict[str, str], timeout: float = 10.0) -> dict[str, Any]:
    """Query ``GET {base}/models`` for optional model/server metadata; returns ``{}`` on failure."""
    req = urllib.request.Request(f"{base.rstrip('/')}/models", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            server = resp.headers.get("Server")
    except (urllib.error.URLError, OSError, ValueError):
        return {}
    out: dict[str, Any] = {}
    if server:
        out["server_header"] = server
    items = data.get("data") if isinstance(data, dict) else None
    if isinstance(items, list) and items and isinstance(items[0], dict):
        first = items[0]
        if isinstance(first.get("id"), str):
            out["model_id"] = first["id"]
        if isinstance(first.get("owned_by"), str):
            out["owned_by"] = first["owned_by"]
    return out


def reply_body(model: str, effort: str, cap: int, style: str = "all", *, system: str = SYSTEM) -> dict:
    """A tool-free two-sentence voice reply, for the end-to-end reply-time probe."""
    return {"model": model, "stream": True, "max_tokens": cap, "stream_options": {"include_usage": True},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": "In two sentences, what is a good quick dinner tonight?"}],
            **reasoning_body(effort, style)}


def reply_probe(base: str, model: str, effort: str, headers: dict[str, str], style: str = "all",
                runs: int = 1, *, system: str = SYSTEM) -> dict[str, Any]:
    """Wall time for a whole two-sentence reply (request sent -> stream done), repeated ``runs`` times."""
    totals, ttfts, toks, errs = [], [], [], 0
    for _ in range(runs):
        t0 = time.perf_counter()
        try:
            m = chat(base, reply_body(model, effort, 256, style, system=system), headers)
        except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException):
            errs += 1
            continue
        totals.append(round((time.perf_counter() - t0) * 1000, 1))
        ttfts.append(m["ttft_ms"])
        toks.append(m["completion_tokens"])
    return {"reply_total_ms": median(totals), "reply_total_ms_p95": percentile(totals, 95), "reply_runs": runs,
            "reply_ok_runs": len(totals), "reply_errors": errs,
            "reply_ttft_ms": median([t for t in ttfts if t is not None]), "reply_tokens": median([float(t) for t in toks])}


def run(base: str, model: str, effort: str, cap: int, headers: dict[str, str], style: str = "all",
        convos: dict[str, list] = CONVERSATIONS, *, system: str = SYSTEM,
        tools: list[dict] | None = None, tool_results: dict[str, Any] = TOOL_RESULTS) -> dict[str, Any]:
    """Play every conversation turn by turn. A failed request counts in ``errors`` and grades as wrong."""
    active_tools = openai_tools() if tools is None else tools
    grades, ttfts, tps, toks, bad_json, errors = [], [], [], [], 0, []
    for convo in convos.values():
        msgs: list[dict] = [{"role": "system", "content": system}]
        for cid, text, expected in convo:
            msgs.append({"role": "user", "content": text})
            body = {"model": model, "messages": msgs, "tools": active_tools, "stream": True, "max_tokens": cap,
                    "stream_options": {"include_usage": True}, **reasoning_body(effort, style)}
            try:
                m = chat(base, body, headers)
            except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException) as e:
                errors.append(f"{cid}: {type(e).__name__}: {e}")
                grades.append({"correct": False, "wrong_call": False, "missed": False, "arg_acc": None})
                msgs.append({"role": "assistant", "content": ""})
                continue
            calls, bad = parse_calls(m["tool_calls"])
            bad_json += bad
            if bad > 0:
                grades.append({"correct": False, "wrong_call": True, "missed": False, "arg_acc": 0.0})
            else:
                grades.append(grade_turn(calls, expected))
            ttfts.append(m["ttft_ms"]) if m["ttft_ms"] is not None else None
            tps.append(m["decode_tps"]) if m["decode_tps"] is not None else None
            toks.append(m["completion_tokens"])
            msgs.append({"role": "assistant", "content": m["text"]})
            for c in calls:
                msgs.append({"role": "user", "content": f"(tool {c['name']} -> {json.dumps(tool_results.get(c['name'], {}))})"})
    correct = sum(g["correct"] for g in grades)
    return {"turns": len(grades), "ttft_first_ms": ttfts[0] if ttfts else None, "ttft_ms_p50": median(ttfts),
            "ttft_ms_p95": percentile(ttfts, 95), "decode_tps_p50": median(tps),
            "tokens_p50": median([float(t) for t in toks]), "over_cap": over_cap(toks, cap),
            "invalid_json_calls": bad_json, "errors": len(errors), "error_samples": errors[:5],
            "correct_ci95": wilson_ci(correct, len(grades)), **summarize_turns(grades)}


def main() -> None:
    from onmysayso_bench.results import record

    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", required=True)
    ap.add_argument("--reasoning", default="off", choices=["off", "low", "high", "xhigh"])
    ap.add_argument("--cap", type=int, default=1024)
    ap.add_argument("--machine", choices=sorted(MACHINES), default="local")
    ap.add_argument("--reasoning-style", default="all", choices=["all", "ds4"])
    ap.add_argument("--api-key-env", default=None, help="name of the env var holding the bearer key")
    ap.add_argument("--mem-gb", type=float, default=None, help="server memory footprint measured on the host")
    ap.add_argument("--cases", default="base", choices=sorted(CASE_SETS), help="base = original 15 turns")
    ap.add_argument("--reply-runs", type=int, default=1, help="repeat the two-sentence reply probe")
    ap.add_argument("--notes", default="")
    a = ap.parse_args()
    hdrs = auth_headers(a.api_key_env)
    metrics = {"reasoning": a.reasoning, "reasoning_style": a.reasoning_style, "cap": a.cap, "mem_gb": a.mem_gb,
               "cases": a.cases,
               **run(a.base, a.model, a.reasoning, a.cap, hdrs, a.reasoning_style, CASE_SETS[a.cases]),
               **reply_probe(a.base, a.model, a.reasoning, hdrs, a.reasoning_style, a.reply_runs)}
    print(json.dumps(metrics, indent=2))
    record("llm_local", a.backend, metrics, notes=a.notes, license="Apache-2.0",
           machine=MACHINES[a.machine])


if __name__ == "__main__":
    main()
