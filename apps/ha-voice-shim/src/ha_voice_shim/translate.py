"""Ollama chat <-> OpenAI chat-completions translation (pure functions)."""

from __future__ import annotations

import hashlib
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
SHIM_TOOLS_NOTE = " You can also tell the time and read the weather outside."
SHIM_MEMORY_NOTE = (
    " You can remember and recall things the household tells you: call remember when asked to remember something, "
    "and memory_search for a question about something that may have been remembered (where something is, a code, "
    "a date) before saying you do not know."
)
REFUSAL = "Sorry, I can't do that yet."


def conversation_id(messages: list[dict[str, Any]]) -> str:
    """HA's Ollama integration sends no conversation id; its history always starts with the same first user turn."""
    first = next((str(m.get("content") or "") for m in messages if m.get("role") == "user"), "")
    return "c" + hashlib.sha256(first.encode()).hexdigest()[:11]


def new_user_text(messages: list[dict[str, Any]]) -> str | None:
    """The utterance when the last message is a user message (a new turn), else None (tool-result follow-up)."""
    if not messages or messages[-1].get("role") != "user":
        return None
    return str(messages[-1].get("content") or "").strip() or None


def to_openai_request(body: dict[str, Any], model: str, max_tokens: int = 300,
                      shim_tools: list[dict[str, Any]] | None = None, capabilities: str = "") -> dict[str, Any]:
    """Build an OpenAI chat-completions body from an Ollama /api/chat body, with the tool allowlist applied.
    ``shim_tools`` are extra tool definitions the shim itself runs (never forwarded to HA). ``capabilities`` is the
    generated "what I can do" section (``ShimTools.capabilities``), appended to the persona."""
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
    names = {(t.get("function") or {}).get("name") for t in shim_tools or []}
    persona = PERSONA + (SHIM_TOOLS_NOTE if shim_tools else "") + (SHIM_MEMORY_NOTE if "remember" in names else "")
    if capabilities:
        persona = f"{persona}\n\n{capabilities}"
    if msgs and msgs[0]["role"] == "system":
        msgs[0] = {"role": "system", "content": f"{persona}\n\n{msgs[0]['content']}"}
    else:
        msgs.insert(0, {"role": "system", "content": persona})
    out: dict[str, Any] = {"model": model, "messages": msgs, "stream": False, "max_tokens": max_tokens,
                           "temperature": 0.3, "reasoning_effort": "off",
                           "chat_template_kwargs": {"enable_thinking": False}}
    if tools := filter_tools(body.get("tools")) + list(shim_tools or []):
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
