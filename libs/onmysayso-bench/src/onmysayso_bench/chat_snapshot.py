"""Loader and compiler for versioned core chat prompt/tool snapshots used by ``onmysayso_bench.hardware``."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

SNAPSHOT_DIR = Path(__file__).resolve().parent / "chat_snapshots"
CURRENT_CHAT_SNAPSHOT = "core-chat-v1"


def snapshot_path(version: str = CURRENT_CHAT_SNAPSHOT) -> Path:
    if not version or "/" in version or "\\" in version or version in (".", ".."):
        raise ValueError(f"invalid chat snapshot version: {version!r}")
    return SNAPSHOT_DIR / f"{version}.json"


def load_snapshot(version: str = CURRENT_CHAT_SNAPSHOT) -> dict[str, Any]:
    path = snapshot_path(version)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"chat snapshot {version!r} must be a JSON object")
    for key in ("version", "case_set_version", "system_prompt", "tools", "tool_results", "conversations"):
        if key not in data:
            raise ValueError(f"chat snapshot {version!r} missing required key {key!r}")
    if data["version"] != version:
        raise ValueError(f"chat snapshot version mismatch: expected {version!r}, got {data['version']!r}")
    return data


def snapshot_digest(data: dict[str, Any]) -> str:
    canonical = json.dumps(
        {
            "version": data["version"],
            "system_prompt": data["system_prompt"],
            "tools": data["tools"],
            "tool_results": data["tool_results"],
            "conversations": data["conversations"],
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def _compile_arg_matcher(spec: Any) -> Any:
    if isinstance(spec, dict):
        if "any_of" in spec:
            opts = spec["any_of"]
            if not isinstance(opts, list):
                raise ValueError("any_of must be a list")
            return tuple(_compile_arg_matcher(x) for x in opts)
        if "contains_all" in spec:
            need = [str(s).lower() for s in spec["contains_all"]]

            def _contains_all(v: Any, _need: list[str] = need) -> bool:
                if v is None:
                    return False
                hay = " ".join(str(x).lower() for x in v) if isinstance(v, list) else str(v).lower()
                return all(n in hay for n in _need)

            return _contains_all
        if spec.get("present") is True:
            def _present(v: Any) -> bool:
                return v is not None and (not isinstance(v, str) or bool(v.strip()))

            return _present
        if "one_of_substr" in spec:
            opts = [str(s).lower() for s in spec["one_of_substr"]]

            def _one_of_substr(v: Any, _opts: list[str] = opts) -> bool:
                if not isinstance(v, str):
                    return False
                low = v.lower()
                return any(o in low for o in _opts)

            return _one_of_substr
        raise ValueError(f"unsupported matcher spec: {spec!r}")
    return spec


def compile_conversations(raw: dict[str, list[dict[str, Any]]]) -> dict[str, list[tuple[str, str, list[Any]]]]:
    out: dict[str, list[tuple[str, str, list[Any]]]] = {}
    for conv_name, turns in raw.items():
        compiled: list[tuple[str, str, list[Any]]] = []
        for turn in turns:
            expected: list[Any] = []
            for outcome in turn["expected"]:
                if outcome is None:
                    expected.append(None)
                else:
                    args = {k: _compile_arg_matcher(v) for k, v in (outcome.get("args") or {}).items()}
                    expected.append({"name": str(outcome["name"]), "args": args})
            compiled.append((str(turn["id"]), str(turn["text"]), expected))
        out[str(conv_name)] = compiled
    return out


def chat_case_set(version: str = CURRENT_CHAT_SNAPSHOT) -> tuple[str, str, list[dict[str, Any]], dict[str, Any], dict[str, list[tuple[str, str, list[Any]]]], str]:
    """Return ``(case_set_version, system_prompt, tools, tool_results, conversations, digest)``."""
    data = load_snapshot(version)
    return (
        str(data["case_set_version"]),
        str(data["system_prompt"]),
        list(data["tools"]),
        dict(data["tool_results"]),
        compile_conversations(data["conversations"]),
        snapshot_digest(data),
    )


def matcher_uses_callable(spec: Any) -> bool:
    return callable(spec) or isinstance(spec, Callable)
