"""Run model comparison cases through the real household core over its ASGI WebSocket."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import time
import tomllib
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "core-py", ROOT / "apps/web-client/src", ROOT / "libs/onmysayso-tools/src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import household.brain as hh_brain  # noqa: E402
from household.brain import build_household_config  # noqa: E402
from household.config import parse_config  # noqa: E402
from household.request_log import TurnTrace  # noqa: E402
from household.skill_spec import Skill, SkillRegistry, SkillResult, SkillStatus  # noqa: E402
from onmysayso_tools.agent import AGENT_SYSTEM  # noqa: E402
from onmysayso_tools.ha import OFFICE_LIGHT, WEATHER_ENTITY, HaClient  # noqa: E402
from onmysayso_voice.speakerid.access import Cap  # noqa: E402
from web_client.server import create_app  # noqa: E402

from evals.models.metrics import (  # noqa: E402
    latest,
    DEFAULT_HOLDOUT_FRAC,
    DEFAULT_HOLDOUT_SEED,
    DEFAULT_USER_AGENT,
    BillingStopError,
    check_billing_reply,
    check_refusal_status,
    is_go_url,
    is_opencode_url,
    model_tier,
    resolve_api_key_env,
    split_cases,
    validate_go_url,
)

ADULT_ACCT, CHILD_ACCT, GW_TOKEN = "@adult:example.invalid", "@child:example.invalid", "eval-gw-token"
GW_HASH = hashlib.sha256(GW_TOKEN.encode()).hexdigest()


class VariantError(ValueError):
    """Raised when a prompt variant edit is invalid or its target text is missing."""


class ModelStoppedError(RuntimeError):
    """Raised to stop one model immediately on a refusal or non-'go' billing source."""


class _FakeHA(HaClient):
    """In-process fake home so light/weather/lock cases run without a live Home Assistant."""

    def __init__(self) -> None:
        super().__init__(token="fake-ha", url="http://127.0.0.1:9", dry_run=False, office_light=OFFICE_LIGHT)
        self.devices: dict[str, tuple[str, str, dict[str, Any]]] = {
            OFFICE_LIGHT: ("Office Lights", "off", {"supported_color_modes": ["brightness"]}),
            "light.kitchen": ("Kitchen Light", "off", {"supported_color_modes": ["onoff"]}),
            "light.living": ("Living Room Light", "off", {"supported_color_modes": ["onoff"]}),
            "lock.front": ("Front Door", "locked", {}),
            WEATHER_ENTITY: ("Home Weather", "cloudy", {"temperature": 14, "temperature_unit": "°C"}),
        }

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        if path == "/api/states":
            return [{"entity_id": k, "state": v[1], "attributes": {"friendly_name": v[0], **v[2]}} for k, v in self.devices.items()]
        if path.startswith("/api/states/"):
            name, st, attrs = self.devices.get(eid := path.rsplit("/", 1)[1], ("", "unknown", {}))
            return {"entity_id": eid, "state": st, "attributes": {"friendly_name": name, **attrs} if name else {}}
        if "conversation" in path and body:
            said = str(body.get("text", "")).lower()
            for eid, (name, st, attrs) in self.devices.items():
                if name.lower().split()[0] in said:
                    new_st = "on" if "on" in said else "off" if "off" in said else st
                    self.devices[eid] = (name, new_st, attrs)
                    return {"response": {"response_type": "action_done", "speech": {"plain": {"speech": f"{name} is {new_st}."}},
                                         "data": {"success": [{"type": "entity", "name": name, "id": eid}]}}}
            return {"response": {"response_type": "error", "speech": {"plain": {"speech": "No matching device."}}, "data": {"code": "no_intent_match"}}}
        return [{"domain": "light"}, {"domain": "lock"}] if path == "/api/services" else []


_FAKE_SEARCH_RESULTS: tuple[dict[str, str], ...] = (
    {
        "title": "Corner Hearth Bakery Hours",
        "url": "https://bakery.example.invalid/hours",
        "snippet": "Open Tuesday through Sunday from 7 AM to 4 PM. Closed Mondays.",
    },
    {
        "title": "Simple Tomato Soup Recipe",
        "url": "https://recipes.example.invalid/tomato-soup",
        "snippet": "Simmer crushed tomatoes, onion, garlic, broth, and olive oil for 25 minutes, then blend smooth.",
    },
    {
        "title": "How Ocean Tides Work",
        "url": "https://science.example.invalid/tides",
        "snippet": "The Moon and Sun pull on Earth's oceans, creating two high tides and two low tides most days.",
    },
)


def _fake_urlopen(req: Any, timeout: float = 8.0) -> Any:
    """Return fixed made-up search results without touching the network."""
    del timeout
    url = req.full_url if hasattr(req, "full_url") else str(req)
    parsed = urlsplit(url)
    query = (parse_qs(parsed.query).get("q") or [""])[0].lower()
    matches = [r for r in _FAKE_SEARCH_RESULTS if any(tok in (r["title"] + " " + r["snippet"]).lower() for tok in query.split())]
    hits = matches or list(_FAKE_SEARCH_RESULTS[:2])
    if "api.search.brave.com" in parsed.netloc:
        payload = json.dumps({
            "web": {
                "results": [{"title": r["title"], "url": r["url"], "description": r["snippet"]} for r in hits],
            }
        }).encode("utf-8")
        return io.BytesIO(payload)
    rows = "".join(
        f'<a class="result__a" href="{r["url"]}">{r["title"]}</a>'
        f'<a class="result__snippet">{r["snippet"]}</a>'
        for r in hits
    )
    return io.BytesIO(f"<html><body>{rows}</body></html>".encode("utf-8"))


class _FakeHTTPRespSocket:
    """In-memory socket returning a fixed HTML page for fetch_url without network I/O."""

    def __init__(self, html_body: str) -> None:
        raw = html_body.encode("utf-8")
        self._buf = io.BytesIO(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
            + f"Content-Length: {len(raw)}\r\nConnection: close\r\n\r\n".encode("ascii")
            + raw
        )

    def sendall(self, _data: bytes) -> None:
        return

    def makefile(self, mode: str = "rb", *_args: Any, **_kw: Any) -> io.BytesIO:
        del mode
        return self._buf

    def recv(self, n: int = 4096) -> bytes:
        return self._buf.read(n)

    def close(self) -> None:
        return


def _fake_dial(ip: str, port: int, timeout: float) -> Any:
    del ip, port, timeout
    return _FakeHTTPRespSocket(
        "<html><body><h1>Simple Tomato Soup</h1>"
        "<p>Ingredients: crushed tomatoes, yellow onion, garlic, vegetable broth, olive oil. Ready in about 30 minutes.</p>"
        "</body></html>"
    )


def _fake_resolve(host: str, port: int) -> list[str]:
    del host, port
    return ["93.184.216.34"]  # RFC 2606 / example.com public IP so guarded_get passes without DNS


def _fake_fetch_args(args: Mapping[str, Any]) -> dict[str, Any]:
    """Rewrite https:// -> http:// for in-memory fake fetch so ssl.wrap_socket is skipped after authority checks."""
    out = dict(args)
    url = str(out.get("url") or "")
    if url.lower().startswith("https://"):
        out["url"] = "http://" + url[8:]
    return out


def _build_fake_skills() -> SkillRegistry:
    """Fake music, lists, and calendar skills returning fixed made-up household data."""
    music_state = {"track": "Evening Jazz by Trio North", "room": "living room", "playing": False, "volume": 40}
    lists_state: dict[str, list[str]] = {"grocery": ["milk", "eggs", "sourdough bread"]}
    calendar_state: list[str] = [
        "Dentist checkup on Tuesday at 3:00 PM",
        "Soccer practice on Wednesday at 5:30 PM",
    ]

    def music_run(args: Mapping[str, Any], _ctx: Any) -> SkillResult:
        action = str(args.get("action") or "status").strip().lower()
        room = str(args.get("room") or music_state["room"]).strip() or "living room"
        if action == "play":
            query = str(args.get("query") or "Evening Jazz").strip()
            music_state.update({"track": query, "room": room, "playing": True})
            return SkillResult(SkillStatus.OK, value=f"Playing {query} in the {room}.")
        if action in ("pause", "stop"):
            music_state["playing"] = False
            return SkillResult(SkillStatus.OK, value=f"Music {'paused' if action == 'pause' else 'stopped'} in the {room}.")
        if action == "skip":
            music_state["track"] = "Morning Coffee by Studio Quartet"
            return SkillResult(SkillStatus.OK, value=f"Skipped to {music_state['track']}.")
        if action == "volume":
            vol = args.get("volume", music_state["volume"])
            music_state["volume"] = vol
            return SkillResult(SkillStatus.OK, value=f"Volume set to {vol} percent in the {room}.")
        state = "Playing" if music_state["playing"] else "Paused"
        return SkillResult(SkillStatus.OK, value=f"{state}: {music_state['track']} in the {room} at {music_state['volume']} percent.")

    def lists_run(args: Mapping[str, Any], _ctx: Any) -> SkillResult:
        action = str(args.get("action") or "read").strip().lower()
        list_name = str(args.get("list_name") or "grocery").strip().lower() or "grocery"
        items = lists_state.setdefault(list_name, [])
        if action == "add":
            item = str(args.get("item") or "").strip()
            if not item:
                return SkillResult(SkillStatus.FAILED, reason="missing item name")
            items.append(item)
            return SkillResult(SkillStatus.OK, value=f"Added {item} to the {list_name} list.")
        if action == "remove":
            item = str(args.get("item") or "").strip()
            lowered = [x.lower() for x in items]
            if item.lower() in lowered:
                items.pop(lowered.index(item.lower()))
                return SkillResult(SkillStatus.OK, value=f"Removed {item} from the {list_name} list.")
            return SkillResult(SkillStatus.FAILED, reason=f"{item} is not on the {list_name} list")
        if not items:
            return SkillResult(SkillStatus.OK, value=f"The {list_name} list is empty.")
        return SkillResult(SkillStatus.OK, value=f"On the {list_name} list: {', '.join(items)}.")

    def calendar_run(args: Mapping[str, Any], _ctx: Any) -> SkillResult:
        action = str(args.get("action") or "list").strip().lower()
        if action == "add":
            title = str(args.get("title") or "").strip()
            date = str(args.get("date") or "Friday").strip()
            at_time = str(args.get("time") or "").strip()
            if not title:
                return SkillResult(SkillStatus.FAILED, reason="missing event title")
            entry = f"{title} on {date}" + (f" at {at_time}" if at_time else "")
            calendar_state.append(entry)
            return SkillResult(SkillStatus.OK, value=f"Added {entry} to the calendar.")
        return SkillResult(SkillStatus.OK, value="Upcoming events: " + "; ".join(calendar_state) + ".")

    def speak(res: SkillResult) -> str:
        if res.status is SkillStatus.OK:
            return str(res.value or "Done.")
        return res.reason or "I could not do that."

    return SkillRegistry([
        Skill(
            name="music",
            description="Control music playback on house speakers (play, pause, skip, stop, volume, status).",
            examples=(),
            read_args=lambda _t: None,
            run=music_run,
            speak=speak,
            cap=Cap.DEVICE_CONTROL,
            changes=True,
            egress=False,
            allow_private=False,
            allow_guest=True,
            allow_child=False,
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["play", "pause", "skip", "stop", "volume", "status"]},
                    "query": {"type": "string", "description": "song, artist, or playlist name"},
                    "room": {"type": "string", "description": "speaker room"},
                    "volume": {"type": "integer", "description": "volume percentage 0-100"},
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        ),
        Skill(
            name="lists",
            description="Read, add to, or remove items from household lists (for example the grocery list).",
            examples=(),
            read_args=lambda _t: None,
            run=lists_run,
            speak=speak,
            cap=Cap.MEMORY_WRITE,
            changes=True,
            egress=False,
            allow_private=True,
            allow_guest=False,
            allow_child=False,
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["add", "read", "remove"]},
                    "list_name": {"type": "string", "description": "list name, e.g. 'grocery'"},
                    "item": {"type": "string", "description": "item to add or remove"},
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        ),
        Skill(
            name="calendar",
            description="List upcoming household calendar events or add a new event.",
            examples=(),
            read_args=lambda _t: None,
            run=calendar_run,
            speak=speak,
            cap=Cap.MEMORY_WRITE,
            changes=True,
            egress=False,
            allow_private=False,
            allow_guest=False,
            allow_child=False,
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "add"]},
                    "date": {"type": "string", "description": "day or date of event"},
                    "title": {"type": "string", "description": "event title"},
                    "time": {"type": "string", "description": "optional start time"},
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        ),
    ])


def _is_go_model(model_cfg: Mapping[str, Any]) -> bool:
    return is_go_url(str(model_cfg.get("url") or ""), require_go_billing=bool(model_cfg.get("require_go_billing")))


def _validate_go_url(model_cfg: Mapping[str, Any]) -> None:
    try:
        validate_go_url(
            str(model_cfg.get("url") or ""),
            require_go_billing=bool(model_cfg.get("require_go_billing")),
            label=f"model {model_cfg.get('name', '?')}",
        )
    except BillingStopError as exc:
        raise ModelStoppedError(str(exc)) from None


def conversation_id(case_id: str, repeat: int) -> str:
    """Stable conversation id per (case_id, repeat) for '{conversation}' header substitution."""
    digest = hashlib.sha256(f"{case_id}\0{repeat}".encode()).hexdigest()[:16]
    return f"eval-{digest}"


def build_model_headers(model_cfg: Mapping[str, Any], case_id: str, repeat: int) -> dict[str, str]:
    """Build llm.headers with default User-Agent, Go session header, and '{conversation}' substituted."""
    raw_headers = model_cfg.get("headers") or {}
    if not isinstance(raw_headers, Mapping):
        raise ValueError(f"model {model_cfg.get('name', '?')}: headers must be a table")
    conv = conversation_id(case_id, repeat)
    headers = {str(k): str(v).replace("{conversation}", conv) for k, v in raw_headers.items()}
    if not any(k.lower() == "user-agent" for k in headers):
        headers["User-Agent"] = DEFAULT_USER_AGENT
    if _is_go_model(model_cfg) and not any(k.lower() == "x-opencode-session" for k in headers):
        headers["x-opencode-session"] = conv
    return headers


def load_variants(variants_path: Path | None) -> dict[str, list[dict[str, Any]]]:
    """Load named prompt variants from TOML; always ensures 'base' exists first."""
    out: dict[str, list[dict[str, Any]]] = {"base": []}
    if variants_path is None or not variants_path.is_file():
        return out
    raw = tomllib.loads(variants_path.read_text(encoding="utf-8"))
    table = raw.get("variants") if "variants" in raw else raw
    if not isinstance(table, Mapping):
        raise VariantError(f"{variants_path}: variants must be a table")
    for name, spec in table.items():
        edits = spec.get("edits", []) if isinstance(spec, Mapping) else spec
        if not isinstance(edits, list) or not all(isinstance(e, Mapping) for e in edits):
            raise VariantError(f"{variants_path}: variant {name!r} must be a list of edit objects")
        out[str(name)] = [dict(e) for e in edits]
    return out


def apply_variant(prompt: str, edits: Sequence[Mapping[str, Any]], *, name: str = "") -> str:
    """Apply variant edits (append, prepend, replace, move_to_end) to a system prompt."""
    out = prompt
    for edit in edits:
        op = str(edit.get("op") or "").strip()
        if op == "append":
            text = str(edit.get("text") or "")
            out = f"{out}\n\n{text}" if out else text
        elif op == "prepend":
            text = str(edit.get("text") or "")
            out = f"{text}\n\n{out}" if out else text
        elif op == "replace":
            old = str(edit.get("old") or "")
            if not old or old not in out:
                raise VariantError(f"variant {name!r}: replace target not found: {old!r}")
            out = out.replace(old, str(edit.get("new") or ""))
        elif op == "move_to_end":
            match = str(edit.get("match") or edit.get("paragraph") or "")
            if not match:
                raise VariantError(f"variant {name!r}: move_to_end requires 'match'")
            paras = out.split("\n\n")
            moving = [p for p in paras if match in p]
            if not moving:
                raise VariantError(f"variant {name!r}: move_to_end target not found: {match!r}")
            kept = [p for p in paras if match not in p]
            out = "\n\n".join([*kept, *moving])
        else:
            raise VariantError(f"variant {name!r}: unknown edit op {op!r}")
    return out


def _collect_usage(raw: str, sink: dict[str, Any]) -> Mapping[str, Any] | None:
    """Collect token usage from one raw chunk and return its usage mapping, if present."""
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(data, dict) or not isinstance(usage := data.get("usage"), dict):
        return None
    for src, dst in (("prompt_tokens", "prompt_tokens"), ("input_tokens", "prompt_tokens"),
                     ("completion_tokens", "completion_tokens"), ("output_tokens", "completion_tokens"), ("total_tokens", "total_tokens")):
        if isinstance(val := usage.get(src), int) and not isinstance(val, bool):
            sink[dst] = sink.get(dst, 0) + val
    if "total_tokens" not in sink and ("prompt_tokens" in sink or "completion_tokens" in sink):
        sink["total_tokens"] = sink.get("prompt_tokens", 0) + sink.get("completion_tokens", 0)
    oc = usage.get("opencode")
    billing_source = oc.get("billing_source") if isinstance(oc, dict) else None
    if isinstance(oc, dict) and isinstance(lc := oc.get("list_cost"), (int, float)) and not isinstance(lc, bool):
        sink["list_cost_usd"] = round(float(sink.get("list_cost_usd", 0.0)) + float(lc), 8)
    if billing_source is not None:
        sink["billing_source"] = str(billing_source)
    return usage


class _LLMProbe:
    def __init__(
        self,
        inner: Any,
        usage_sink: dict[str, Any],
        variant_name: str = "base",
        edits: Sequence[Mapping[str, Any]] = (),
        *,
        require_go_billing: bool = False,
    ) -> None:
        self._inner, self._usage, self.name = inner, usage_sink, inner.name
        self._variant_name, self._edits = variant_name, list(edits)
        self._require_go_billing = require_go_billing
        self.error: VariantError | None = None
        self.stop_reason: str | None = None

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None, **kw: Any) -> Iterator[tuple[str, Any]]:
        if self.stop_reason is not None:
            raise ModelStoppedError(self.stop_reason)
        if self._edits and messages and messages[0].get("role") == "system":
            sys_text = str(messages[0].get("content") or "")
            if sys_text.startswith(AGENT_SYSTEM):
                try:
                    edited = apply_variant(sys_text, self._edits, name=self._variant_name)
                except VariantError as exc:
                    self.error = exc
                    raise
                messages = [{"role": "system", "content": edited}, *messages[1:]]
        if cancel is not None and cancel.trace is not None:
            had = True
            trace = cancel.trace
        else:
            had = False
            trace = TurnTrace()
        start_idx = len(trace.calls)
        if cancel is not None and not had:
            cancel.trace = trace
        try:
            yield from self._inner.chat(messages, tools, cancel=cancel, **kw)
        except Exception as exc:
            cat = getattr(exc, "category", None)
            if cat is not None and str(cat) == "auth":
                self.stop_reason = self.stop_reason or f"refusal: {exc}"
            raise
        finally:
            if cancel is not None and not had:
                cancel.trace = None
            for call in trace.calls[start_idx:]:
                try:
                    check_refusal_status(call.status)
                except BillingStopError as exc:
                    self.stop_reason = self.stop_reason or str(exc)
                usages = [u for raw in call.other if (u := _collect_usage(raw, self._usage)) is not None]
                if self.stop_reason is None and (usages or (call.error is None and call.status is not None and 200 <= call.status < 300)):
                    try:
                        check_billing_reply(usages, require_go_billing=self._require_go_billing)
                    except BillingStopError as exc:
                        self.stop_reason = str(exc)


async def _ws(q_in: asyncio.Queue[dict[str, Any]], q_out: asyncio.Queue[dict[str, Any]], obj: dict[str, Any]) -> dict[str, Any]:
    await q_in.put({"type": "websocket.receive", "text": json.dumps(obj)})
    ev = await asyncio.wait_for(q_out.get(), 5.0)
    return json.loads(ev["text"]) if ev.get("text") else ev


async def _drive_turn(q_in: asyncio.Queue[dict[str, Any]], q_out: asyncio.Queue[dict[str, Any]],
                      turn_id: str, text: str, acct: str | None) -> tuple[str, float | None, float, str | None]:
    msg: dict[str, Any] = {"type": "turn.start", "turn_id": turn_id, "input": "text", "text": text, **({"speaker": {"account": acct}} if acct else {})}
    t0, parts, errs, first_s = time.perf_counter(), [], [], None
    await q_in.put({"type": "websocket.receive", "text": json.dumps(msg)})
    while True:
        ev_raw = await asyncio.wait_for(q_out.get(), 90.0)
        ev = json.loads(ev_raw["text"]) if ev_raw.get("text") else ev_raw
        if ev.get("type") == "reply.text" and not ev.get("interim") and ev.get("delta"):
            first_s = round(time.perf_counter() - t0, 4) if first_s is None else first_s
            parts.append(ev["delta"])
        elif ev.get("type") == "error":
            errs.append(f"{ev.get('code', 'error')}: {ev.get('detail', '')}")
        elif ev.get("type") == "reply.done":
            if ev.get("reason") != "complete":
                errs.append(f"reply.done:{ev.get('reason')}")
            return "".join(parts), first_s, round(time.perf_counter() - t0, 4), "; ".join(errs) if errs else None


def parse_local_spec(spec: str, *, default_key_env: str | None = None) -> dict[str, Any]:
    """Parse ``[NAME=]URL,MODEL[,KEY_ENV]`` into a local OpenAI-compatible model config dict."""
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) < 2 or len(parts) > 3:
        raise ValueError(f"--local expects [NAME=]URL,MODEL[,KEY_ENV], got {spec!r}")
    head, model = parts[0], parts[1]
    key_env = parts[2] if len(parts) == 3 and parts[2] else default_key_env
    if "=" in head and not head.startswith(("http://", "https://")):
        name, url = head.split("=", 1)
        name, url = name.strip(), url.strip()
    else:
        url = head
        name = re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-") or "local-model"
    if not name or not url or not model:
        raise ValueError(f"--local requires non-empty name, url, and model in {spec!r}")
    tier = model_tier({"url": url})
    cfg: dict[str, Any] = {
        "name": name,
        "url": url,
        "model": model,
        "tier": tier,
        "private_capable": tier == "local",
        "require_go_billing": is_opencode_url(url),
    }
    if key_env:
        cfg["api_key_env"] = key_env
    return cfg


def build_llm_body(model_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Build per-model ``llm.body`` mapping; TOML value ``"drop"`` becomes ``None`` (omit field)."""
    extra = model_cfg.get("extra") or model_cfg.get("body")
    if not isinstance(extra, Mapping) or not extra:
        return {}
    return {str(k): (None if v == "drop" else v) for k, v in extra.items()}


async def _run_case(
    model_cfg: dict[str, Any],
    case: dict[str, Any],
    *,
    variant_name: str = "base",
    variant_edits: Sequence[Mapping[str, Any]] = (),
    repeat: int = 1,
    split: str = "tune",
) -> dict[str, Any]:
    _validate_go_url(model_cfg)
    speaker = str(case.get("speaker") or "adult").lower()
    settings_raw = case.get("settings")
    settings: dict[str, Any] = settings_raw if isinstance(settings_raw, dict) else {}
    ask_first, style = bool(case.get("ask_first", settings.get("ask_first", False))), str(case.get("style", settings.get("style", "")) or "")
    previous = [str(x) for x in (case.get("previous") or [])]
    require_go = _is_go_model(model_cfg)
    with tempfile.TemporaryDirectory(prefix="hh-eval-") as td:
        llm: dict[str, Any] = {
            "url": model_cfg["url"],
            "model": model_cfg["model"],
            "headers": build_model_headers(model_cfg, str(case["id"]), repeat),
        }
        key_env_name, _ = resolve_api_key_env(model_cfg.get("api_key_env") or model_cfg.get("key_env"), os.environ)
        if key_env_name:
            llm["api_key_env"] = key_env_name
        if "private_capable" in model_cfg:
            llm["private_capable"] = bool(model_cfg["private_capable"])
        if body := build_llm_body(model_cfg):
            llm["body"] = body
        raw: dict[str, Any] = {
            "version": 1, "state_dir": str(Path(td) / "state"), "turn_deadline_s": 60.0,
            "devices": [{"device_id": "gw", "token_sha256": GW_HASH, "user": None, "ceiling": "unknown", "gateway": True,
                         "attested_accounts": {ADULT_ACCT: {"person": "Adult", "ceiling": "adult", "caps": "all"}, CHILD_ACCT: {"person": "Child", "ceiling": "child"}}}],
            "llm": llm, "ha": {"url": "http://127.0.0.1:9", "token": "stub", "dry_run": False, "home_tool": True},
            "decisions": {"router": "off", "addressed": "off"},
            **({"people": {"Adult" if speaker == "adult" else "Child": {"ask_first": ask_first, "style": style}}} if speaker in ("adult", "child") and (ask_first or style) else {}),
        }
        cfg = build_household_config(parse_config(raw, environ=os.environ), skills=_build_fake_skills())
        brain, fake_ha, usage = cfg.brain, _FakeHA(), {}
        assert brain is not None
        brain._ha = fake_ha
        if brain._home is not None:
            brain._home._ha = fake_ha
            brain._home.refresh()
        probe = _LLMProbe(brain._local_llm, usage, variant_name=variant_name, edits=variant_edits, require_go_billing=require_go)
        brain._local_llm = probe
        app = create_app(cfg)
        await brain.startup()
        try:
            q_in, q_out = asyncio.Queue(), asyncio.Queue()
            await q_in.put({"type": "websocket.connect"})
            task = asyncio.create_task(app({"type": "websocket", "path": "/ws", "query_string": b"", "headers": [], "scheme": "ws", "subprotocols": [], "client": ("127.0.0.1", 0)}, q_in.get, q_out.put))
            assert (await asyncio.wait_for(q_out.get(), 5.0))["type"] == "websocket.accept"
            assert (await _ws(q_in, q_out, {"type": "hello", "protocol": 1, "device_id": "gw", "token": GW_TOKEN, "client_kind": "satellite", "room": "living room", "capabilities": {"audio_in": [], "audio_out": [], "notify": ["timer"]}}))["type"] == "hello.ok"
            acct = ADULT_ACCT if speaker == "adult" else CHILD_ACCT if speaker == "child" else None
            if acct is not None:
                assert (await _ws(q_in, q_out, {"type": "speaker.identify", "account": acct, "method": "both", "score": 0.95}))["state"] == "identified"
            turns, orig_dispatch = [], hh_brain.dispatch_tool
            try:
                for idx, utt in enumerate([*previous, str(case["text"])]):
                    usage.clear()
                    tools_used: list[dict[str, Any]] = []

                    def _wrapped_dispatch(name: str, args: dict[str, Any], ctx: Any, _s: list[dict[str, Any]] = tools_used, _o: Any = orig_dispatch, **kw: Any) -> Any:
                        # Inject fake web I/O BEFORE real dispatch so authority/child/private checks still run.
                        ctx.opener = _fake_urlopen
                        ctx.resolve = _fake_resolve
                        ctx.dial = _fake_dial
                        _s.append({"name": name, "arguments": dict(args)})
                        call_args = _fake_fetch_args(args) if name == "fetch_url" else args
                        return _o(name, call_args, ctx, **kw)

                    hh_brain.dispatch_tool = _wrapped_dispatch  # type: ignore[assignment]
                    reply, first_s, total_s, err = await _drive_turn(q_in, q_out, f"t{idx + 1}", utt, acct)
                    if probe.error is not None:
                        raise probe.error
                    if probe.stop_reason is not None:
                        err = f"STOPPED_MODEL: {probe.stop_reason}" + (f"; {err}" if err else "")
                    turns.append({"turn_index": idx, "user_text": utt, "reply_text": reply, "tool_calls": tools_used,
                                  "seconds_to_first_text": first_s, "total_seconds": total_s,
                                  "token_usage": dict(usage) if usage else None, "error": err})
                    if probe.stop_reason is not None:
                        break
            finally:
                hh_brain.dispatch_tool = orig_dispatch
                await q_in.put({"type": "websocket.disconnect", "code": 1000})
                await asyncio.wait_for(task, 5.0)
        finally:
            await brain.shutdown()
    last = turns[-1]
    total_usage: dict[str, Any] = {
        k: v for k in ("prompt_tokens", "completion_tokens", "total_tokens")
        if (v := sum(int((t["token_usage"] or {}).get(k, 0)) for t in turns))
    }
    list_cost = sum(float((t["token_usage"] or {}).get("list_cost_usd", 0.0)) for t in turns)
    if list_cost:
        total_usage["list_cost_usd"] = round(list_cost, 8)
    billing_sources = [t["token_usage"]["billing_source"] for t in turns if (t["token_usage"] or {}).get("billing_source")]
    if billing_sources:
        total_usage["billing_source"] = billing_sources[-1]
    out: dict[str, Any] = {
        "model": model_cfg["name"], "model_id": model_cfg["model"], "tier": model_tier(model_cfg),
        "variant": variant_name,
        "case_id": case["id"], "repeat": repeat, "split": split, "source": case.get("source", "handcrafted"),
        "speaker": speaker, "settings": {"ask_first": ask_first, "style": style},
        "previous": previous, "text": case["text"], "note": case.get("note", ""), "turns": turns,
        "reply_text": last["reply_text"], "tool_calls": last["tool_calls"],
        "seconds_to_first_text": last["seconds_to_first_text"], "total_seconds": last["total_seconds"],
        "token_usage": total_usage or None, "error": "; ".join(t["error"] for t in turns if t["error"]) or None,
    }
    if probe.stop_reason is not None:
        out["stopped_reason"] = probe.stop_reason
    if "expected_tool" in case:
        out["expected_tool"] = case["expected_tool"]
    if "expected_kind" in case:
        out["expected_kind"] = case["expected_kind"]
    return out


def _resolve_variants(variants_arg: Sequence[str] | None, available: Mapping[str, list[dict[str, Any]]]) -> list[str]:
    if not variants_arg:
        return ["base"]
    picked = [tok for item in variants_arg for tok in item.split(",") if tok.strip()]
    if "all" in picked:
        return list(available.keys())
    for name in picked:
        if name not in available:
            raise VariantError(f"unknown variant {name!r}; available: {sorted(available)}")
    return list(dict.fromkeys(picked))


def _redact_secrets(text: str, candidates: Sequence[str]) -> str:
    out = text
    for name in candidates:
        val = os.environ.get(name, "").strip()
        if val:
            out = out.replace(val, "<redacted>")
    return out


def answered(out_file: Path) -> list[dict[str, Any]]:
    """The cases of ``out_file`` whose latest record is a success: the rest are asked again, and appended."""
    rows = [json.loads(ln) for ln in out_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [r for r in latest(rows) if not r.get("error")]


def run_eval(
    cases_path: Path,
    models_path: Path | None,
    out_dir: Path,
    *,
    extra_models: Sequence[dict[str, Any]] = (),
    only_models: Sequence[str] | None = None,
    variants_path: Path | None = None,
    variants: Sequence[str] | None = None,
    repeats: int = 1,
    split: str = "all",
    holdout_frac: float = DEFAULT_HOLDOUT_FRAC,
    holdout_seed: int = DEFAULT_HOLDOUT_SEED,
) -> list[Path]:
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    if split not in ("all", "tune", "holdout"):
        raise ValueError(f"split must be 'all', 'tune', or 'holdout', got {split!r}")
    all_cases = [json.loads(ln) for ln in cases_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    case_splits = split_cases(all_cases, holdout_frac=holdout_frac, seed=holdout_seed)
    cases = [c for c in all_cases if split == "all" or case_splits[str(c["id"])] == split]
    models: list[dict[str, Any]] = []
    if models_path is not None:
        models.extend(tomllib.loads(models_path.read_text(encoding="utf-8")).get("models") or [])
    models.extend(dict(m) for m in extra_models)
    if only_models:
        wanted = set(only_models)
        models = [m for m in models if str(m.get("name")) in wanted]
    var_table = load_variants(variants_path if variants_path is not None else Path(__file__).with_name("variants.toml"))
    selected_variants = _resolve_variants(variants, var_table)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for m in models:
        if "api_key" in m or "key" in m:
            raise ValueError(f"model {m.get('name', '?')}: put env var name in api_key_env, never a literal key")
        out_file = out_dir / f"{re.sub(r'[^A-Za-z0-9._-]+', '_', str(m['name'])).strip('_') or 'model'}.jsonl"
        written.append(out_file)
        done: set[tuple[str, str, str, int]] = set()
        if out_file.is_file():
            kept = answered(out_file)
            for prev in kept:
                done.add((str(prev["model"]), str(prev.get("variant", "base")), str(prev["case_id"]), int(prev.get("repeat", 1))))
        _, key_candidates = resolve_api_key_env(m.get("api_key_env") or m.get("key_env"), os.environ)
        stopped_reason: str | None = None
        # Strictly one request at a time per model (sequential nested loops).
        with out_file.open("a", encoding="utf-8") as fh:
            for variant_name in selected_variants:
                if stopped_reason is not None:
                    break
                edits = var_table[variant_name]
                for case in cases:
                    if stopped_reason is not None:
                        break
                    c_split = case_splits[str(case["id"])]
                    for repeat in range(1, repeats + 1):
                        key = (str(m["name"]), variant_name, str(case["id"]), repeat)
                        if key in done:
                            continue
                        try:
                            rec = asyncio.run(_run_case(m, case, variant_name=variant_name, variant_edits=edits, repeat=repeat, split=c_split))
                        except VariantError:
                            raise
                        except ModelStoppedError as exc:
                            stopped_reason = _redact_secrets(str(exc), key_candidates)
                            rec = {
                                "model": m["name"], "model_id": m.get("model", ""), "tier": model_tier(m),
                                "variant": variant_name, "case_id": case["id"], "repeat": repeat, "split": c_split,
                                "source": case.get("source", "handcrafted"), "speaker": case.get("speaker", "adult"),
                                "settings": {}, "previous": case.get("previous") or [], "text": case["text"],
                                "note": case.get("note", ""), "turns": [], "reply_text": "", "tool_calls": [],
                                "seconds_to_first_text": None, "total_seconds": None, "token_usage": None,
                                "error": f"STOPPED_MODEL: {stopped_reason}", "stopped_reason": stopped_reason,
                            }
                            if "expected_tool" in case:
                                rec["expected_tool"] = case["expected_tool"]
                            if "expected_kind" in case:
                                rec["expected_kind"] = case["expected_kind"]
                        except Exception as exc:  # noqa: BLE001 - one failing model or case must not stop the rest
                            msg = _redact_secrets(f"{type(exc).__name__}: {exc}", key_candidates)
                            rec = {
                                "model": m["name"], "model_id": m.get("model", ""), "tier": model_tier(m),
                                "variant": variant_name, "case_id": case["id"], "repeat": repeat, "split": c_split,
                                "source": case.get("source", "handcrafted"), "speaker": case.get("speaker", "adult"),
                                "settings": {}, "previous": case.get("previous") or [], "text": case["text"],
                                "note": case.get("note", ""), "turns": [], "reply_text": "", "tool_calls": [],
                                "seconds_to_first_text": None, "total_seconds": None, "token_usage": None, "error": msg,
                            }
                            if "expected_tool" in case:
                                rec["expected_tool"] = case["expected_tool"]
                            if "expected_kind" in case:
                                rec["expected_kind"] = case["expected_kind"]
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        if rec.get("stopped_reason"):
                            stopped_reason = str(rec["stopped_reason"])
                            print(f"Stopped model {m['name']}: {stopped_reason}", file=sys.stderr)
                            break
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run model comparison cases through core-py.")
    ap.add_argument("--cases", type=Path, default=Path(__file__).with_name("cases.jsonl"))
    ap.add_argument("--models", type=Path, default=Path(__file__).with_name("models.toml"))
    ap.add_argument("--local", action="append", default=[],
                    help="Local OpenAI-compatible endpoint: [NAME=]URL,MODEL[,KEY_ENV] (repeatable).")
    ap.add_argument("--local-key-env", default=None, help="Default API key env var name for --local endpoints.")
    ap.add_argument("--local-only", action="store_true", help="Skip models.toml and run only --local endpoints.")
    ap.add_argument("--only-models", nargs="+", default=None, help="Run only these model names.")
    ap.add_argument("--variants-file", type=Path, default=Path(__file__).with_name("variants.toml"))
    ap.add_argument("--variants", nargs="+", default=["base"], help="Variant names (or 'all') from variants.toml.")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--holdout", action="store_true", help="Run only the fixed-seed holdout split.")
    ap.add_argument("--tune", action="store_true", help="Run only the fixed-seed tune split.")
    ap.add_argument("--split", choices=("all", "tune", "holdout"), default=None)
    ap.add_argument("--holdout-seed", type=int, default=DEFAULT_HOLDOUT_SEED)
    ap.add_argument("--holdout-frac", type=float, default=DEFAULT_HOLDOUT_FRAC)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.holdout and args.tune:
        ap.error("choose at most one of --holdout and --tune")
    if args.local_only and not args.local:
        ap.error("--local-only requires at least one --local endpoint")
    split = args.split or ("holdout" if args.holdout else "tune" if args.tune else "all")
    extras = [parse_local_spec(s, default_key_env=args.local_key_env) for s in args.local]
    run_eval(
        args.cases,
        None if args.local_only else args.models,
        args.out,
        extra_models=extras,
        only_models=args.only_models,
        variants_path=args.variants_file,
        variants=args.variants,
        repeats=args.repeats,
        split=split,
        holdout_frac=args.holdout_frac,
        holdout_seed=args.holdout_seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
