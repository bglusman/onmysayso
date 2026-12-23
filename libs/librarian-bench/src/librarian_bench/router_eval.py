"""Evaluate fast-path routers on the intents dataset (librarian_router.intents; test split only, dev trains heads).

Usage: uv run python -m librarian_bench.router_eval [--backends embed,small_llm,...] [--no-record]
"""

from __future__ import annotations

import argparse
import json
import os
import socket
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any


from librarian_bench.results import _results_dir, record, record_blocked
from librarian_router.intents import load, params_match, prefix, score, sweep
from librarian_router.route import (
    EmbedRouter,
    JevRouter,
    OpenAISmallLLMRouter,
    Router,
    SmallLLMRouter,
)

if TYPE_CHECKING:
    from librarian_providers.opencode_go import OpenCodeGo


def make(name: str) -> Router:
    if name == "embed":
        return EmbedRouter("nomic-embed-text")
    if name == "embed_qwen3":
        return EmbedRouter("qwen3-embedding:0.6b")
    if name.startswith("embed="):  # embed=<ollama embedding model>
        return EmbedRouter(name.split("=", 1)[1])
    if name.startswith("small_llm_oai="):  # small_llm_oai=<model>, OpenAI-compatible server
        return OpenAISmallLLMRouter(name.split("=", 1)[1])
    if name.startswith("small_llm"):  # small_llm[=<ollama model>[@nothink]]
        model = name.split("=", 1)[1] if "=" in name else "llama3.2:3b"
        if model.endswith("@nothink"):
            return SmallLLMRouter(model.removesuffix("@nothink"), think=False)
        return SmallLLMRouter(model)
    if name == "jev_raw":
        return JevRouter("raw")
    if name == "jev_head":
        return JevRouter("head")
    if name.startswith("anyjev"):
        from librarian_router.anyjev import AnyJevRouter  # vendor venv only

        return AnyJevRouter("raw" if name.endswith("raw") else "head")
    if name.startswith("duplexjev"):
        from librarian_router.duplexjev import DuplexJevRouter  # needs the VM tunnel

        return DuplexJevRouter(name.rsplit("_", 1)[-1] if "_" in name else "head")
    if name.startswith("laya"):
        from librarian_router.laya import LayaRouter  # vendor venv only

        return LayaRouter("raw" if name.endswith("raw") else "head")
    if name.startswith("decisions_"):  # decisions_<openai|gemini>_<raw|head>
        from librarian_router.hosted import DecisionsRouter

        _, provider, mode = name.split("_")
        return DecisionsRouter(provider, mode)
    if name.startswith("go="):  # go=<decisions model>:<raw|head>, over OpenCode Go /systemone
        from librarian_router.hosted import GoDecisionsRouter

        model, mode = name.split("=", 1)[1].rsplit(":", 1)
        return GoDecisionsRouter(model, mode)
    if name.startswith("struct="):  # struct=<openai|anthropic|gemini>:<model>
        from librarian_router.hosted import StructLLMRouter

        provider, model = name.split("=", 1)[1].split(":", 1)
        return StructLLMRouter(provider, model)
    raise ValueError(name)


def _replace(backend: str) -> None:
    """Drop earlier router rows for this backend so each backend has one current row."""
    f = _results_dir() / "router.jsonl"
    if not f.exists():
        return
    keep = [ln for ln in f.read_text().splitlines()
            if ln.strip() and json.loads(ln).get("backend") != backend]
    f.write_text("".join(ln + "\n" for ln in keep))


def _ollaya_reason() -> str:
    pidf = Path.home() / ".ollaya" / "server.11435.pid"
    if not pidf.exists():
        return f"{pidf} not found; no ollaya server to query and none started (unknown daemon)"
    pid_txt = pidf.read_text().strip()
    alive = False
    if pid_txt.isdigit():
        try:
            os.kill(int(pid_txt), 0)
            alive = True
        except ProcessLookupError:
            alive = False
        except PermissionError:
            alive = True
    with socket.socket() as s:
        s.settimeout(0.5)
        listening = s.connect_ex(("127.0.0.1", 11435)) == 0
    state = (f"{pidf} points at pid {pid_txt} ({'running' if alive else 'not running'}); "
             f"port 11435 {'listening' if listening else 'not listening'}")
    return (state + ". Per ruling did not start an unknown daemon; the laya-typed-decisions "
            "checkpoint is evaluated in-process instead (laya:typed-decisions rows).")


# Backends that are not run: (recorded backend, status, reason, license).
DEFERRED = {
    "openjev": ("openjev", "blocked",
                ("not attempted: timebox spent on jev_api, anyjev and laya; no evidence it "
                 "would be quick to stand up"), "permissive"),
}
# Failures that mean "backend unavailable" (missing key, spend cap, Ollama down, vendor-venv
# import) rather than a bug; they become a blocked row instead of a crash with no record.
BACKEND_FAILURES = (ImportError, OSError, RuntimeError, KeyError)


def _record(backend: str, metrics: dict[str, Any], *, status: str = "ok", notes: str = "",
            license: str = "permissive", machine: dict[str, Any] | None = None) -> None:
    _replace(backend)
    if status == "blocked":
        record_blocked("router", backend, notes)
    else:
        record("router", backend, metrics, status=status, notes=notes, license=license,
               machine=machine)


def run(name: str, rows: list[dict[str, Any]], do_record: bool,
        machine: str | None = None) -> dict[str, Any] | None:
    if name in DEFERRED:
        backend, status, reason, lic = DEFERRED[name]
        if do_record:
            _record(backend, {}, status=status, notes=reason, license=lic)
        return None
    if name == "ollaya":
        if do_record:
            _record("laya:ollaya-server", {}, status="blocked", notes=_ollaya_reason())
        return None
    if name.startswith("duplexjev") and do_record:
        _replace("duplexjev")  # the pending placeholder row
    from librarian_providers.opencode_go import BillingSourceError

    try:
        return _evaluate(name, rows, do_record, machine)
    except BillingSourceError:
        raise  # wrong billing (metered spend) is fatal: stop the whole run, record nothing
    except BACKEND_FAILURES as e:
        reason = f"{type(e).__name__}: {e}"
        print(name, "BLOCKED", reason)
        if do_record:
            _record(name + (f"@{machine}" if machine else ""), {}, status="blocked", notes=reason)
        return None


def on_machine(router: Router, machine: str | None) -> Router:
    """Tag a router that runs on another host: its name gets "@<machine>" (so it never replaces
    this machine's row for the same model) and its row records that host."""
    if machine is None:
        return router
    from librarian_bench.local_bench import MACHINES

    router.name = f"{router.name}@{machine}"
    router.machine = MACHINES[machine]  # type: ignore[attr-defined]
    return router


def _evaluate(name: str, rows: list[dict[str, Any]], do_record: bool,
              machine: str | None = None) -> dict[str, Any]:
    router = on_machine(make(name), machine)
    dev = [r for r in rows if r["split"] == "dev"]
    test = [r for r in rows if r["split"] == "test"]
    fit_cost = 0.0
    fit: Callable[[list[str], list[str | None]], None] | None = getattr(router, "fit", None)  # not on every Router
    if fit is not None:
        before = getattr(router, "spent", 0.0)
        fit([r["text"] for r in dev], [r["skill"] for r in dev])
        fit_cost = getattr(router, "spent", 0.0) - before
    full = [router.route(r["text"]) for r in test]
    early = [router.route(prefix(r["text"])) for r in test]
    m = score(test, full)
    e = score(test, early)
    m["early60"] = {k: e[k] for k in ("skill_acc", "skill_recall", "false_fast_path_rate",
                                       "ambiguity_detection", "param_exact", "p50_ms", "p95_ms")}
    m["threshold_sweep"] = sweep(test, full)
    m["fit_cost_usd"] = round(fit_cost, 6)
    m["errors"] = [
        {"text": r["text"], "gold": r["skill"], "pred": o.skill, "amb": o.ambiguous}
        for r, o in zip(test, full, strict=True) if o.skill != r["skill"]
    ]
    m["param_misses"] = [
        {"text": r["text"], "gold": r["params"], "pred": o.params}
        for r, o in zip(test, full, strict=True)
        if r["kind"] == "skill" and o.skill == r["skill"] and not params_match(r["params"], o.params)
    ]
    m["spent_usd_uncached"] = round(getattr(router, "spent", 0.0), 6)
    client: OpenCodeGo | None = getattr(router, "client", None)
    if client is not None:  # OpenCode Go: unmetered, but record list price
        m["list_cost_usd"] = round(client.list_cost_usd, 6)
        m["billing_source"] = "go"
    if do_record:
        hosted = name.startswith(("jev", "decisions_", "struct=", "go="))
        lic = "proprietary-hosted" if hosted else "permissive"
        if name.startswith("anyjev"):
            lic = "Apache-2.0 (AnyJev) + Apache-2.0 (Qwen3)"
        if name.startswith("laya"):
            lic = "Apache-2.0"
        if name.startswith("duplexjev"):
            lic = "nc"
        pnote = ("the LLM extracts its own params" if name.startswith(("small_llm", "struct=")) else
                 "params from shared rule extractor tuned on dev only")
        from librarian_bench.replay import dump_scores

        dump_scores(router.name, test, {"full": full, "early60": early})
        _record(router.name, m, license=lic, machine=getattr(router, "machine", None),
                notes=f"test split n={len(test)}; dev n={len(dev)}; param_exact is held-out "
                      f"(test split, {pnote})")
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", default="embed,small_llm,jev_raw,jev_head")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--machine", default=None, help="host the model runs on (librarian_bench.local_bench.MACHINES)")
    a = ap.parse_args()
    rows = load()
    for b in a.backends.split(","):
        m = run(b, rows, not a.no_record, a.machine)
        if m is not None:
            print(b, json.dumps(m, default=str))


if __name__ == "__main__":
    main()
