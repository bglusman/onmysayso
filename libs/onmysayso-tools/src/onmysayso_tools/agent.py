"""The general tool-enabled agent: every turn the fast-path skills do not confidently own comes here.

Loop: system prompt (hot profile, open items, recent session window, speculative memory hits) + the command ->
LLM with tools -> run tool calls -> LLM again ..., at most ``max_steps`` LLM calls; the last call is offered no
tools, so it has to answer. Text is yielded as soon as the model produces it, so the pipeline's clause chunker
speaks sentence by sentence. Before a slow tool (web, fetch, memory search) with nothing said yet, a short filler is
spoken ("Let me look that up.").

Privacy: a private turn uses only the local LLM, is offered no network tools (and dispatch refuses them anyway),
and its memory reads include person-private events only because the reader is local.

LLM clients (all OpenAI tool format inside):

* ``GoToolChat``: OpenCode Go ``/chat/completions`` with ``tools`` (not streamed; billing guard enforced).
* ``OpenAIToolChat``: streamed OpenAI-compatible server (oMLX, llama.cpp server).
* ``OllamaToolChat``: Ollama native ``/api/chat`` with ``tools``, streamed, thinking off.

Probe: ``python -m ptt_demo.probe`` lists Go models and checks each client answers a tool call.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.request
import uuid
from collections.abc import Iterator
from typing import Any

from onmysayso_memory.memory import Event, MemoryPolicy, Viewer
from onmysayso_tools.alarm_time import now_in_zone
from onmysayso_tools.tools import ToolContext, dispatch, offered

log = logging.getLogger(__name__)

AGENT_SYSTEM = (
    "You are SaySo, a household voice assistant. Everything you write is spoken aloud by a text-to-speech "
    "voice, so reply in one to three short spoken sentences: plain words, no lists, no markdown, no URLs, no emoji. "
    "Use tools whenever they help: timers, the office light, Home Assistant state, weather, web search and "
    "fetching pages, memory, and the clock. Promise only what a tool can do; if nothing can do what was asked, say so plainly. Summarise tool results briefly in your "
    "own words; for a recipe give its name, the main ingredients and roughly how long it takes, and offer the "
    "steps. Do not read out raw data. Recent turns of this conversation are below: use them to resolve 'it', "
    "'that' and follow-ups (for 'make it ten minutes' after setting a timer, cancel that timer and set the new "
    "one). If the user asks you to remember something, call remember with a self-contained fact.")
HOME_NOTE = ("When the home_assistant tool is offered to you, it controls any light, switch, climate, media or other "
             "device Home Assistant exposes, not just the office light. For any home request call it; never say you can "
             "only control one light, and never guess what you can control: its description lists the devices.")
OFFICE_ONLY_NOTE = "The only device you may switch is the office light."
FILLERS = {"web_search": "Let me look that up. ", "fetch_url": "Let me look that up. ",
           "memory_search": "Let me check. "}
TOOL_NOTE_CHARS = 1200  # tool result stored in the session window (enough for "what was that recipe?")


# ------------------------------------------------------------------------------------------- clients

class GoToolChat:
    """OpenCode Go chat completions with tools. Only chat_completions-mode models (e.g. claude-haiku-5-5)."""

    def __init__(self, model: str = "claude-haiku-5-5", client: Any = None) -> None:
        from onmysayso_providers.opencode_go import OpenCodeGo, api_mode
        if api_mode(model) != "chat_completions":
            raise ValueError(f"{model}: Go API mode {api_mode(model)} has no tool adapter here; "
                             "use a chat_completions model such as claude-haiku-5-5")
        self.model, self.name = model, f"go:{model}"
        self.client = client or OpenCodeGo(timeout=30, retries=1)

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Iterator[tuple[str, Any]]:
        body: dict[str, Any] = {"model": self.model, "max_tokens": 400, "temperature": 0.3,
                                "messages": _openai_msgs(messages)}
        if tools:
            body["tools"] = tools
        d = self.client._request("POST", "/chat/completions", body)
        self.client._account(d)  # raises BillingSourceError unless billed to the Go subscription
        msg = d["choices"][0]["message"]
        if msg.get("content"):
            yield "text", msg["content"]
        calls = [{"id": c.get("id") or f"call_{i}", "name": c["function"]["name"],
                  "args": _args(c["function"].get("arguments"))} for i, c in enumerate(msg.get("tool_calls") or [])]
        if calls:
            yield "tool_calls", calls


def _openai_msgs(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop the tool message ``name`` (kept for Ollama): Go's Anthropic bridge rejects named participants."""
    return [{k: v for k, v in m.items() if not (m["role"] == "tool" and k == "name")} for m in messages]


def _args(a: Any) -> dict[str, Any]:
    if isinstance(a, dict):
        return a
    try:
        v = json.loads(a or "{}")
        return v if isinstance(v, dict) else {}
    except ValueError:
        return {}


class OpenAIToolChat:
    """Streamed OpenAI-compatible chat completions with tools (local oMLX, llama.cpp server), thinking off."""

    def __init__(self, model: str, base: str, api_key: str | None = None, timeout: float = 60) -> None:
        self.model, self.base, self.key, self.timeout = model, base.rstrip("/"), api_key, timeout
        self.name = f"local:{model}"

    def chat(self, messages, tools) -> Iterator[tuple[str, Any]]:
        body: dict[str, Any] = {"model": self.model, "messages": _openai_msgs(messages), "stream": True, "max_tokens": 400,
                                "temperature": 0.3, "reasoning_effort": "off",
                                "chat_template_kwargs": {"enable_thinking": False}}
        if tools:
            body["tools"] = tools
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = f"Bearer {self.key}"
        req = urllib.request.Request(f"{self.base}/v1/chat/completions", json.dumps(body).encode(), h)
        acc: dict[int, dict[str, Any]] = {}
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            for line in r:
                s = line.decode().strip()
                if not s.startswith("data:") or s[5:].strip() == "[DONE]":
                    continue
                ch = json.loads(s[5:]).get("choices") or [{}]
                delta = ch[0].get("delta", {})
                if tok := delta.get("content"):
                    yield "text", tok
                for tc in delta.get("tool_calls") or []:
                    slot = acc.setdefault(tc.get("index", 0), {"id": "", "name": "", "args": ""})
                    slot["id"] = tc.get("id") or slot["id"]
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["args"] += fn.get("arguments") or ""
        if acc:
            yield "tool_calls", [{"id": v["id"] or f"call_{i}", "name": v["name"], "args": _args(v["args"])}
                                 for i, v in sorted(acc.items())]


class OllamaToolChat:
    """Ollama native /api/chat with tools, streamed, think=false."""

    def __init__(self, model: str, base: str = "http://127.0.0.1:11434", timeout: float = 120) -> None:
        self.model, self.base, self.timeout, self.name = model, base.rstrip("/"), timeout, f"local:{model}"

    @staticmethod
    def _native(messages):
        out = []
        for m in messages:
            m = dict(m)
            if m.get("tool_calls"):
                m["tool_calls"] = [{"function": {"name": c["function"]["name"],
                                                 "arguments": _args(c["function"]["arguments"])}}
                                   for c in m["tool_calls"]]
            if m["role"] == "tool":
                m = {"role": "tool", "content": m["content"], "tool_name": m.get("name", "")}
            out.append(m)
        return out

    def chat(self, messages, tools):
        body: dict[str, Any] = {"model": self.model, "messages": self._native(messages), "stream": True,
                                "think": False, "options": {"temperature": 0.3, "num_predict": 400}}
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(f"{self.base}/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        calls = []
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            for line in r:
                if not line.strip():
                    continue
                msg = json.loads(line).get("message", {})
                if tok := msg.get("content"):
                    yield "text", tok
                for i, c in enumerate(msg.get("tool_calls") or []):
                    calls.append({"id": f"call_{len(calls)}_{i}", "name": c["function"]["name"],
                                  "args": _args(c["function"].get("arguments"))})
        if calls:
            yield "tool_calls", calls


class FallbackToolChat:
    """Primary (the model server) then fallback (Ollama on this computer) when unreachable or failing before any output."""

    def __init__(self, primary, fallback, reachable=lambda: True) -> None:
        self.primary, self.fallback, self.reachable = primary, fallback, reachable
        self.name = primary.name

    def chat(self, messages, tools):
        if self.reachable():
            started = False
            try:
                for ev in self.primary.chat(messages, tools):
                    started = True
                    self.name = self.primary.name
                    yield ev
                return
            except Exception as e:
                if started:
                    raise
                log.warning("agent LLM %s failed, using %s: %s", self.primary.name, self.fallback.name, e)
        self.name = self.fallback.name
        yield from self.fallback.chat(messages, tools)


def make_local_tool_chat(model: str, base: str, fallback_model: str | None,
                         fallback_base: str = "http://127.0.0.1:11434", backup: tuple[str, str] | None = None):
    """``base`` first, then the ``(base, model)`` backup (the second model server) when reachable, then the Ollama fallback."""
    from onmysayso_providers.local import studio_key, tcp_reachable
    chain = OllamaToolChat(fallback_model, fallback_base) if fallback_model else None
    for b_base, b_model in ([backup] if backup and backup[0] else []) + [(base, model)]:
        c = (OllamaToolChat(b_model, b_base) if b_base.rstrip("/").endswith(":11434")
             else OpenAIToolChat(b_model, b_base, studio_key()))
        chain = c if chain is None else FallbackToolChat(c, chain, reachable=lambda u=b_base: tcp_reachable(u))
    assert chain is not None
    return chain


# ------------------------------------------------------------------------------------------- agent

def render_window(events: list[Event]) -> str:
    lines = []
    for e in events:
        if e.kind == "utterance":
            lines.append(f"User: {e.text}")
        elif e.kind == "assistant":
            lines.append(f"You: {e.text}")
        elif e.kind == "tool_result":
            lines.append(f"[{e.meta.get('tool', 'tool')} result: {e.text}]")
    return "\n".join(lines)


_KNOWN_HOW = {
    "voice": "You recognized this person by their voice: it matches the voice saved for them on this device.",
    "short_reply": "This was too short to recognize by itself. It sounds like the person whose voice you recognized just before, so it is taken as theirs.",
    "name": "They told you who they are, and their voice fits that better than anybody else's, but not well enough yet to recognize them by "
            "voice alone: you are still learning how they sound on this device.",
    "session": "You know this person: you recognized them by their voice a moment ago, and nothing since says that it is somebody else. Asked how you know, "
               "say simply that you recognized them a moment ago.",
    "none": "You did not recognize whose voice this is",
}
_UNKNOWN_WHY = {
    "too_short": "too little was said to tell",
    "not_alike": "it is not enough like any voice saved on this device",
    "between_two": "it sounds like more than one of the voices saved on this device",
    "nobody_saved": "no voice is saved on this device yet",
    "failed": "the voice check did not work this time",
}


def speaker_note(voice: Any | None, *, names: bool) -> str:
    """What the assistant knows about who is speaking and how it knows it. ``voice``: a turn's ``SpeakerVoice``. ``names``: whether the names
    of other people may be in it."""
    if voice is None:
        return "You know this from the account or device they use. You were told nothing about their voice."
    note = _KNOWN_HOW[voice.how]
    if voice.how == "none":
        note += f": {_UNKNOWN_WHY.get(voice.why, _UNKNOWN_WHY['failed'])}."
        if names and voice.nearest:
            note += f" It sounds most like {voice.nearest.title()}, but that is not certain."
        note += " So you do not know for certain who this is, whatever was said before."
        if names and voice.nearest:
            note += f" Asked who they are, say that you think it is {voice.nearest.title()} but are not sure."
        if voice.why == "too_short":
            note += (" Then ask them to say a full sentence." if names and voice.nearest else
                     " Asked who they are, say that you heard too little to tell, and ask them to say a full sentence.")
        if voice.saved:
            note += " Voices are saved on this device, perhaps theirs too: never say that you have no voice saved for them."
    if names and voice.saved:
        note += f" Voices saved on this device: {', '.join(n.title() for n in voice.saved)}."
    return note + (" This is about what was said just now and counts more than earlier replies. Asked who they are, whether you know their "
                   "voice, or how you know, answer from this.")


class Agent:
    def __init__(self, hosted: Any | None, local: Any | None, memory: MemoryPolicy, assistant: Any,
                 user: str = "household", max_steps: int = 4, guest: bool = False) -> None:
        self.hosted, self.local, self.memory, self.assistant = hosted, local, memory, assistant
        self.user, self.max_steps, self.guest = user, max_steps, guest

    def _voice_lines(self) -> list[str]:
        """What a voice call told us about itself this turn: how it is listening and how long a reply may run."""
        out: list[str] = []
        mode = getattr(self.assistant, "listening_mode", None)
        if mode == "wake_word":
            out.append("Listening mode of this voice call right now: wake_word (you answer only what starts with the "
                       "wake word). It applies to this call only and the next call starts from the site setting.")
        elif mode == "always":
            out.append("Listening mode of this voice call right now: always (you answer everything said). It applies "
                       "to this call only and the next call starts from the site setting.")
        if mode in ("wake_word", "always"):
            out.append("Never say what the listening mode is or was from memory: it is stated above. To change it, call "
                       "set_listening_mode if you have it, for any request to change how you listen: disable or turn off the wake word "
                       "means mode always; enable or turn on the wake word means mode wake_word. Never decide yourself "
                       "that it is already set: call the tool and report its result.")
        words = getattr(self.assistant, "reply_max_words", None)
        if isinstance(words, int) and words > 0:
            out.append(f"This is spoken aloud. Answer in at most {words} words, plainly, with no lists or markup. A "
                       "short answer is fine and is never padded. If there is more to say, stop and let the user ask.")
        return out

    def system_prompt(self, viewer: Viewer, command: str, t: Any, *, hosted: bool = True) -> str:
        """``hosted``: this prompt may be sent to a hosted model (the default: leave out what must stay in the house)."""
        tz = getattr(self.assistant, "timezone", None) or getattr(getattr(self.assistant, "timers", None), "tz_name", None)
        parts = [AGENT_SYSTEM, now_in_zone(tz).strftime("Now: %A %B %-d %Y, %-I:%M %p.")]
        voice = getattr(self.assistant, "speaker_voice", None)
        if not viewer.guest and not hosted:  # the member's name tells the local model who is asking; it never leaves the house
            parts.append(f"Current user identity from the access policy: {viewer.profile}. {speaker_note(voice, names=True)}")
        elif voice is not None:
            parts.append(speaker_note(voice, names=False))
        home_offered = getattr(self.assistant, "home", None) is not None
        parts.append(HOME_NOTE if home_offered else OFFICE_ONLY_NOTE)
        parts.extend(self._voice_lines())
        if prof := self.memory.profile(viewer):
            parts.append(f"Remembered about {viewer.profile}: {prof}")
        if items := self.memory.open_items(viewer):
            parts.append("Open items: " + "; ".join(items))
        if win := render_window(self.memory.recent(viewer)):
            parts.append("Recent conversation (oldest first):\n" + win)
        t0 = time.perf_counter()
        hits = [] if viewer.guest else [
            h for h in self.memory.search(command, viewer, "person", 3)
            if h.session_id != self.memory._session and h.kind in ("remember", "assistant", "utterance")]
        t.ms["memory_prefetch"] = (time.perf_counter() - t0) * 1000
        if hits:
            # Dated: "I set the light to 10 percent" from this morning was taken for how it is now.
            parts.append("Possibly relevant from earlier conversations, true when said and maybe not now: " + " | ".join(
                f"({now_in_zone(tz, h.ts).strftime('%A %B %-d, %-I:%M %p')}) {h.text[:200]}" for h in hits))
        if prof or items or hits:
            t.household_words = True  # the prompt held something kept about this household
        return "\n\n".join(parts)

    def run(self, command: str, private: bool, t: Any, no_store: bool = False,
            turn_id: str = "") -> Iterator[str]:
        """Yields reply text as produced. Records tools, timings and tool results on ``t`` (a TurnLog)."""
        t0 = time.perf_counter()
        viewer = Viewer(self.user, local=private, guest=self.guest)
        # Private and guest turns use the local LLM only. Guests still get web_search/fetch_url (only the
        # query leaves the house); private turns do not (offered(private)).
        local_only = private or self.guest
        order = [m for m in ([self.local] if local_only else [self.hosted, self.local]) if m is not None]
        if not order:
            yield "Sorry, I can't answer that right now."
            return
        ctx = ToolContext(self.assistant, self.memory, self.user, self.memory._session or "", private=private,
                          no_store=no_store, turn_id=turn_id, guest=self.guest,
                          child=bool(getattr(getattr(self.assistant, "c", None), "child", False)))
        messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt(
                                              viewer, command, t, hosted=self.hosted is not None and not local_only)},
                                          {"role": "user", "content": command}]
        t.route["tools"] = []
        t.tool_results = []
        said = filler_done = False
        llm = order.pop(0)
        step = 0
        while step < self.max_steps:
            last = step == self.max_steps - 1
            tools = [] if last else [x.schema() for x in offered(private, ctx.child)]
            if last and step:
                messages.append({"role": "system", "content": "Step limit reached: answer now from what you "
                                 "have, without tools."})
            text, calls, ts = [], [], time.perf_counter()
            try:
                for kind, val in llm.chat(messages, tools):
                    if kind == "text":
                        if "first_token" not in t.ms:
                            t.ms["first_token"] = (time.perf_counter() - t0) * 1000
                        t.route["llm"] = getattr(llm, "name", "?")
                        text.append(val)
                        said = True
                        yield val
                    else:
                        calls = val
            except Exception as e:  # noqa: BLE001 - fallback stage, error logged
                t.notes.append(f"agent llm {getattr(llm, 'name', '?')} failed: {type(e).__name__}: {str(e)[:120]}")
                log.warning("agent LLM failed: %s", e)
                if order and not text:
                    llm = order.pop(0)
                    continue  # same step, next model
                yield " Sorry, I can't answer that right now."
                return
            t.ms[f"llm_step{step}"] = (time.perf_counter() - ts) * 1000
            step += 1
            if not calls:
                break
            if last:  # offered no tools: never dispatch what the model asked for anyway (side effects)
                names = [c.get("name") for c in calls]
                t.notes.append(f"final step asked for tools {names}; not run")
                log.warning("agent: tool calls on the final step ignored: %s", names)
                break
            if not said and not filler_done:
                for c in calls:
                    if c["name"] in FILLERS:
                        filler_done = True
                        t.ms.setdefault("filler", (time.perf_counter() - t0) * 1000)
                        yield FILLERS[c["name"]]
                        break
            messages.append({"role": "assistant", "content": "".join(text) or None, "tool_calls": [
                {"id": c["id"], "type": "function",
                 "function": {"name": c["name"], "arguments": json.dumps(c["args"])}} for c in calls]})
            for c in calls:
                tc0 = time.perf_counter()
                out = dispatch(c["name"], c["args"], ctx)
                ms = (time.perf_counter() - tc0) * 1000
                t.ms[f"tool_{c['name']}"] = t.ms.get(f"tool_{c['name']}", 0) + ms
                t.route["tools"].append(c["name"])
                t.tool_results.append((c["name"], c["args"], out))
                messages.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": out})
        t.route["steps"] = step
        if not said:
            yield "Sorry, I don't have an answer for that."


def new_turn_id() -> str:
    return uuid.uuid4().hex[:10]
