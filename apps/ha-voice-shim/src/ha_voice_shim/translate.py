"""Ollama chat <-> OpenAI chat-completions translation (pure functions)."""

from __future__ import annotations

import json
import logging
from typing import Any

from ha_voice_shim.allowlist import filter_tools, vet_call

log = logging.getLogger("ha_voice_shim")

PERSONA = (
    "You are Librarian, the household voice assistant. Your reply is spoken aloud: answer in one or two short "
    "plain sentences, no lists, no markdown, no emoji. You remember this conversation, so resolve words like "
    "'it' or 'those' from earlier turns. You can read the current state of the home (temperatures, sensors, "
    "which lights or players are on) with your tools: call GetLiveContext before answering any question about "
    "home state, and do not claim a sensor is out of reach without trying. You can change lights and media players "
    "(and open apps on the Apple TV) with your tools; you cannot change anything else yet, so say so briefly. "
    "When a request implies an action (\"it's dark in the office\" means turn on the office lights), call the "
    "tool right away instead of asking for confirmation, then say what you did in a few words."
)
REFUSAL = "Sorry, I can't do that yet."


def to_openai_request(body: dict[str, Any], model: str, max_tokens: int = 300) -> dict[str, Any]:
    """Build an OpenAI chat-completions body from an Ollama /api/chat body, with the tool allowlist applied."""
    msgs: list[dict[str, Any]] = []
    pending: list[str] = []  # ids of tool calls awaiting their tool result messages
    n = 0
    for m in body.get("messages") or []:
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                n += 1
                fn = tc.get("function") or {}
                cid = f"call_{n}"
                pending.append(cid)
                calls.append({"id": cid, "type": "function",
                              "function": {"name": fn.get("name", ""), "arguments": json.dumps(fn.get("arguments") or {})}})
            msgs.append({"role": "assistant", "content": m.get("content") or None, "tool_calls": calls})
        elif role == "tool":
            msgs.append({"role": "tool", "tool_call_id": pending.pop(0) if pending else f"call_{n}",
                         "content": m.get("content") or ""})
        elif role in ("system", "user", "assistant"):
            msgs.append({"role": role, "content": m.get("content") or ""})
    if msgs and msgs[0]["role"] == "system":
        msgs[0] = {"role": "system", "content": f"{PERSONA}\n\n{msgs[0]['content']}"}
    else:
        msgs.insert(0, {"role": "system", "content": PERSONA})
    out: dict[str, Any] = {"model": model, "messages": msgs, "stream": False, "max_tokens": max_tokens,
                           "temperature": 0.3, "reasoning_effort": "off",
                           "chat_template_kwargs": {"enable_thinking": False}}
    if tools := filter_tools(body.get("tools")):
        out["tools"] = tools
    return out


def from_openai_response(resp: dict[str, Any]) -> dict[str, Any]:
    """Return an Ollama `message` dict; tool calls off the allowlist are dropped and replaced by a refusal."""
    msg = ((resp.get("choices") or [{}])[0]).get("message") or {}
    content = msg.get("content") or ""
    kept, dropped = [], 0
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except ValueError:
            args = None
        vetted = vet_call(fn.get("name", ""), args) if args is not None else None
        if vetted is None:
            dropped += 1
            log.warning("dropped tool call %s", fn.get("name"))
        else:
            kept.append({"function": {"name": fn["name"], "arguments": vetted}})
    out: dict[str, Any] = {"role": "assistant", "content": content}
    if kept:
        out["tool_calls"] = kept
    elif dropped and not content.strip():
        out["content"] = REFUSAL
    return out
