"""Run the lists skill eval suite (fake chat model by default; real one via ``--real-model``).

Usage:
    .venv/bin/python -m evals.lists.run
    .venv/bin/python -m evals.lists.run --wired
    .venv/bin/python -m evals.lists.run --real-model --wired --backend hosted
    .venv/bin/python -m evals.lists.run --real-model --wired --backend local --local-url http://127.0.0.1:8080 --model my-model
    .venv/bin/python -m evals.lists.run --massive /path/to/en-US.jsonl
    .venv/bin/python -m evals.lists.run --massive /path/to/en-US.jsonl --real-model --backend local --local-url http://127.0.0.1:8080 --model my-model
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from onmysayso_tools.form import FormKey, FormStore, HandOn
from onmysayso_tools.ha import HaError
from onmysayso_tools.list_parser import parse_list_turn
from onmysayso_tools.list_skill import (
    LISTS_SKILL,
    ListHistory,
    ListResponse,
    ListSettings,
    ListSkill,
    ListTurnEnv,
    _dispatch_todo_op,
    decide_list_access,
    make_lists_skill,
)
from onmysayso_tools.skill_spec import SkillStatus

from evals.lists.fake_ha import FakeTodoHa

DEFAULT_CASES = Path(__file__).with_name("cases.jsonl")
DEFAULT_HOSTED_URL = "https://opencode.ai/zen/go/v1"
DEFAULT_MODEL = "deepseek-v4.1-flash"

MASSIVE_LIST_INTENTS: Mapping[str, frozenset[str]] = {
    "lists_createoradd": frozenset({"add", "make_list"}),
    "lists_query": frozenset({"read", "check", "names"}),
    "lists_remove": frozenset({"remove", "tick", "clear", "delete_list"}),
}

_FAKE_KEEP_TOGETHER: tuple[str, ...] = (
    "macaroni and cheese", "mac and cheese", "peanut butter and jelly", "salt and pepper",
    "chicken and mushroom soup", "oil and vinegar", "fish and chips", "bacon and eggs",
    "batteries for the remote and clock",
)


def _fake_model_split(raw: str) -> list[str]:
    """Test-only item splitter used by ``FakeListsChatModel`` (stands in for a real model's splitting)."""
    text = " ".join(raw.replace("\u2019", "'").split()).rstrip(".!?").strip()
    if not text:
        return []
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        return [text[1:-1].strip()] if text[1:-1].strip() else []
    holders: dict[str, str] = {}
    prot = text
    for i, phrase in enumerate(sorted(_FAKE_KEEP_TOGETHER, key=len, reverse=True)):
        pat = re.compile(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", re.I)

        def _repl(m: re.Match[str], _i: int = i) -> str:
            tok = f"__fk{len(holders)}__"
            holders[tok] = m.group(0)
            return tok

        prot = pat.sub(_repl, prot)
    segs = [s.strip() for s in re.split(r"\s*[,;]\s*", prot)] if ("," in prot or ";" in prot) else [prot]
    out: list[str] = []
    seen: set[str] = set()
    for seg in segs:
        seg = re.sub(r"^and\s+", "", seg, flags=re.I).strip()
        for piece in re.split(r"\s+\band\b\s+", seg, flags=re.I):
            for tok, orig in holders.items():
                piece = piece.replace(tok, orig)
            val = " ".join(piece.strip(" ,\"'").split())
            if val and val.lower() not in seen:
                seen.add(val.lower())
                out.append(val)
    return out


_SLOT_RE = re.compile(r"\[([a-z_]+)\s*:\s*([^\]]+?)\]")
_GOLD_ITEM_TABLE: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:add|put)\s+(?P<item>.+?)\s+(?:to|on|onto)\s+(?:the|my|our|a)?\s*(?:.*?\blist\b)", re.I), "lists_createoradd"),
    (re.compile(r"\b(?:is|are)\s+(?P<item>.+?)\s+on\s+(?:the|my|our|a)?\s*(?:.*?\blist\b)", re.I), "lists_query"),
    (re.compile(r"\b(?:take|remove|delete|cross(?:\s+out)?)\s+(?P<item>.+?)\s+(?:off(?:\s+of)?|from|out\s+from)\s+(?:the|my|our|a)?\s*(?:.*?\blist\b)", re.I), "lists_remove"),
)


def _norm_gold_list(name: str) -> str:
    t = re.sub(r"[^a-z0-9\s-]", " ", name.lower()).replace("-", " ")
    t = re.sub(r"^(?:the|my|our|a|an)\s+", "", " ".join(t.split()))
    t = re.sub(r"\s+list$", "", t)
    return " ".join(re.sub(r"\bto\s+do\b", "todo", t).split())


def _gold_from_row(row: Mapping[str, Any]) -> tuple[frozenset[str], str | None, str | None]:
    """Independent gold extractor from MASSIVE ``intent``, ``annot_utt`` slots, and a tiny item table."""
    intent = str(row.get("intent", ""))
    actions = MASSIVE_LIST_INTENTS.get(intent, frozenset())
    annot = str(row.get("annot_utt") or "")
    slots: dict[str, str] = {}
    for m in _SLOT_RE.finditer(annot):
        slots.setdefault(m.group(1).strip(), m.group(2).strip())
    gold_list = _norm_gold_list(slots["list_name"]) if "list_name" in slots else None
    gold_items: str | None = None
    utt = str(row.get("utt") or "")
    for pat, pat_intent in _GOLD_ITEM_TABLE:
        if pat_intent == intent and (m := pat.search(utt)):
            cand = " ".join(re.sub(r"[^a-z0-9'\s-]+", " ", m.group("item").lower()).split())
            if cand and cand not in ("all", "everything", "item", "this item", "the item"):
                gold_items = cand
            break
    return actions, gold_list, gold_items


def _norm_items_cmp(items: tuple[str, ...] | list[str]) -> str:
    words = [w for it in items for w in re.findall(r"[a-z0-9']+", it.lower()) if w != "and"]
    return " ".join(words)

_MASSIVE_SYSTEM_PROMPT = (
    "You are a household voice assistant. Call the `lists` tool ONLY when the person is asking to manage, "
    "read, check, or name their shopping or to-do lists. Copy item names as the person said them, and omit "
    "`list` when they did not name a list. For anything unrelated to lists, answer briefly without calling `lists`."
)

_FAKE_TALK_RE = re.compile(
    r"^(?:i|we|he|she|they)\s+(?:like|love|hate|prefer|already|usually|always|forgot|made|wrote)\b"
    r"|^(?:making|writing|having)\s+(?:a\s+)?(?:shopping\s+|to-?do\s+)?lists?\b",
    re.I,
)
_FAKE_COMPOUND_RE = re.compile(
    r"\s+(?:and\s+then|then|and)\s+(?:turn|switch|dim|set|play|stop|pause|lock|unlock|check\s+the\s+weather)\b",
    re.I,
)
_FAKE_NON_LIST_RE = re.compile(
    r"\b(?:weather|temperature|forecast|light|lights|lamp|timer|alarm|calendar|playlist|music|song|podcast|recipe|news|time|joke)\b",
    re.I,
)


def _strip_polite(text: str) -> str:
    s = " ".join(text.replace("\u2019", "'").split()).strip()
    s = re.sub(r"^(?:(?:please|hey|hi|ok|okay|just|can\s+you|could\s+you|would\s+you)[ ,]+)+", "", s, flags=re.I)
    s = re.sub(r"(?:[ ,]+(?:please|thanks|thank\s+you|for\s+me|right\s+now|now))+[.!?]*$", "", s, flags=re.I)
    return s.rstrip(".!?").strip()


def _split_tail_list(body: str, preps: str) -> tuple[str, str | None]:
    matches = list(re.finditer(rf"\s+(?:{preps})\s+(?:the\s+|my\s+|our\s+)?(.+)$", body, re.I))
    if not matches:
        return body.strip(), None
    m = matches[-1]
    left = body[: m.start()].strip()
    right = m.group(1).strip(" .!?")
    return (left, right) if left and right else (body.strip(), None)


class FakeListsChatModel:
    """General offline stand-in for an OpenAI-compatible chat model filling the ``lists`` tool form."""

    name = "fake:lists-chat"

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    def _parse_call(self, text: str) -> dict[str, Any] | None:
        s = _strip_polite(text)
        if not s or _FAKE_TALK_RE.search(s) or _FAKE_COMPOUND_RE.search(s):
            return None
        if re.search(r"\b(?:don't|do\s+not|never\s+mind|nevermind)\b", s, re.I):
            return None
        if re.search(
            r"^(?:(?:what|which)\s+(?:are\s+)?(?:all\s+)?(?:the\s+|my\s+|our\s+)?lists(?:\s+(?:do\s+(?:we|i)\s+have|i\s+have|are\s+there))?|"
            r"(?:show|tell|read|list|name)\s+(?:me\s+)?(?:all\s+)?(?:the\s+|my\s+|our\s+)?lists(?:\s+to\s+me)?|my\s+lists)$",
            s,
            re.I,
        ):
            return {"action": "names"}
        if m := re.fullmatch(
            r"(?:clear|remove|delete|empty|clean\s+up)\s+(?:(?:the|all(?:\s+the)?)\s+)?"
            r"(?:ticked|checked|completed|done|finished)(?:\s+off)?(?:\s+(?:ones|items|things))?"
            r"(?:\s+(?:on|from|off(?:\s+of)?|in)\s+(?:the\s+|my\s+|our\s+)?(?P<list>.+))?",
            s,
            re.I,
        ):
            args: dict[str, Any] = {"action": "clear"}
            if m.group("list"):
                args["list"] = m.group("list").strip()
            return args
        if m := re.fullmatch(
            r"(?:(?:is|are)\s+(?P<i1>.+?)\s+(?:already\s+)?(?:on|in)\s+(?:the\s+|my\s+|our\s+)?(?P<l1>.+)|"
            r"(?:do\s+(?:we|i)\s+have|have\s+(?:we|i)\s+got)\s+(?P<i2>.+?)\s+(?:on|in)\s+(?:the\s+|my\s+|our\s+)?(?P<l2>.+)|"
            r"check\s+(?:if|whether)\s+(?P<i3>.+?)\s+(?:is|are)\s+(?:already\s+)?(?:on|in)\s+(?:the\s+|my\s+|our\s+)?(?P<l3>.+))",
            s,
            re.I,
        ):
            item_raw = (m.group("i1") or m.group("i2") or m.group("i3") or "").strip()
            list_raw = (m.group("l1") or m.group("l2") or m.group("l3") or "").strip()
            if _FAKE_NON_LIST_RE.search(list_raw):
                return None
            return {"action": "check", "items": _fake_model_split(item_raw), "list": list_raw}
        if m := re.fullmatch(
            r"mark\s+(?P<items>.+?)\s+(?:as\s+)?(?:done|completed|complete|ticked(?:\s+off)?|checked(?:\s+off)?)"
            r"(?:\s+(?:on|in|from)\s+(?:the\s+|my\s+|our\s+)?(?P<list>.+))?",
            s,
            re.I,
        ):
            args = {"action": "tick", "items": _fake_model_split(m.group("items"))}
            if m.group("list"):
                args["list"] = m.group("list").strip()
            return args
        if m := re.fullmatch(r"(?:tick|check|cross)\s+off\s+(?P<body>.+)", s, re.I):
            items_txt, list_raw = _split_tail_list(m.group("body"), "on|from|off|in")
            args = {"action": "tick", "items": _fake_model_split(items_txt)}
            if list_raw:
                args["list"] = list_raw
            return args
        if m := re.fullmatch(r"(?:tick|check|cross)\s+(?P<items>.+?)\s+off(?:\s+(?:of\s+)?(?:the\s+|my\s+|our\s+)?(?P<list>.+))?", s, re.I):
            args = {"action": "tick", "items": _fake_model_split(m.group("items"))}
            if m.group("list"):
                args["list"] = m.group("list").strip()
            return args
        if m := re.fullmatch(r"(?:remove|delete|cancel|get\s+rid\s+of|drop)\s+(?P<body>.+)", s, re.I):
            body = m.group("body").strip()
            if _FAKE_NON_LIST_RE.search(body):
                return None
            items_txt, list_raw = _split_tail_list(body, "from|off\\s+of|off|on|in")
            if re.fullmatch(r"(?:an?\s+)?item|something|anything", items_txt, re.I):
                args = {"action": "remove", "items": []}
            else:
                items_clean = re.sub(r"^(?:the|my|our|some)\s+", "", items_txt, flags=re.I)
                args = {"action": "remove", "items": _fake_model_split(items_clean)}
            if list_raw:
                args["list"] = list_raw
            return args
        if m := re.fullmatch(r"(?:reopen|open)\s+(?P<list>.+?)\s+and\s+(?:add|put)\s+(?P<items>.+)", s, re.I):
            return {"action": "add", "items": _fake_model_split(m.group("items")), "list": m.group("list").strip()}
        if m := re.fullmatch(r"(?:we\s+need|i\s+need)\s+(?P<items>.+?)\s+(?:on|onto|in|to)\s+(?:the\s+|my\s+|our\s+)?(?P<list>.+)", s, re.I):
            return {"action": "add", "items": _fake_model_split(m.group("items")), "list": m.group("list").strip()}
        if m := re.fullmatch(r"(?:the\s+|my\s+)?(?P<list>.*?list)\s+should\s+contain\s+(?P<items>.+)", s, re.I):
            args = {"action": "add", "items": _fake_model_split(m.group("items"))}
            if m.group("list").strip().lower() not in ("list", "the list", "my list"):
                args["list"] = m.group("list").strip()
            return args
        if m := re.fullmatch(r"add\s+(?P<body>.+)", s, re.I):
            body = m.group("body").strip()
            if _FAKE_NON_LIST_RE.search(body):
                return None
            items_txt, list_raw = _split_tail_list(body, "to|on|onto|in|into")
            args = {"action": "add", "items": _fake_model_split(items_txt)}
            if list_raw:
                args["list"] = list_raw
            return args
        if m := re.fullmatch(r"(?:read|show|tell\s+me|what(?:'s|\s+is)\s+on)\s+(?:me\s+)?(?:the\s+|my\s+|our\s+)?(?P<list>.*\blist\b.*)", s, re.I):
            return {"action": "read", "list": m.group("list").strip()}
        return None

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        cancel: Any = None,
        must_call_within: float | None = None,
    ) -> Any:
        del cancel, must_call_within
        tool_names = [
            t["function"]["name"]
            for t in tools
            if isinstance(t, dict) and isinstance(t.get("function"), dict)
        ]
        self.requests.append({"messages": messages, "tools": tool_names})
        sys_msg = next((str(m.get("content") or "") for m in messages if m.get("role") == "system"), "")
        if "Classify the last thing a user said" in sys_msg:
            yield ("text", '{"asks": "talk"}')
            return
        if "no_action" in tool_names:
            yield ("tool_calls", [{"id": "na1", "name": "no_action", "args": {}}])
            return
        user_text = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user_text = str(msg.get("content") or "")
                break
        if "lists" in tool_names and (call_args := self._parse_call(user_text)) is not None:
            yield ("tool_calls", [{"id": "c1", "name": "lists", "args": call_args}])
            return
        yield ("text", f"Handled outside lists: {user_text}")


@dataclass(frozen=True)
class EvalSummary:
    total: int
    passed: int
    by_category: dict[str, tuple[int, int]]
    failures: list[dict[str, Any]]


@dataclass(frozen=True)
class MassiveIntentCounts:
    total: int = 0
    right: int = 0
    wrong: int = 0
    asked: int = 0
    handed_on: int = 0
    code_right: int = 0
    model_right: int = 0


@dataclass(frozen=True)
class MassiveSummary:
    list_total: int
    list_right: int
    list_wrong: int
    list_asked: int
    list_handed_on: int
    list_code_right: int
    list_model_right: int
    other_total: int
    other_wrongly_claimed: int
    other_code_claimed: int
    other_model_claimed: int
    by_intent: dict[str, MassiveIntentCounts]
    wrong_rows: tuple[dict[str, Any], ...]
    false_claims: tuple[dict[str, Any], ...]


def _build_ha_and_settings(case: Mapping[str, Any]) -> tuple[FakeTodoHa, ListSettings]:
    raw_lists = case.get("lists")
    ha_lists: dict[str, tuple[str, list[tuple[str, str]]]] | None = None
    if isinstance(raw_lists, dict):
        ha_lists = {
            eid: (name, [(it[0], it[1]) for it in items])
            for eid, (name, items) in raw_lists.items()
        }
    ha = FakeTodoHa(ha_lists)
    if fail_op := case.get("fail_op"):
        ha.fail_ops[str(fail_op)] = HaError("ha failed", "Home Assistant could not be reached")
    if fail_item := case.get("fail_item"):
        ha.fail_items[str(fail_item).lower()] = HaError("ha failed", "Home Assistant could not be reached")
    if delay_s := case.get("delay_s"):
        ha.delay_s = float(delay_s)
    settings = ListSettings(
        default=str(case.get("default") or ""),
        private=frozenset(case.get("private") or ()),
        keep_together=tuple(case.get("keep_together") or ()),
    )
    return ha, settings


def _check_case_result(case: Mapping[str, Any], resp: ListResponse, ha: FakeTodoHa) -> tuple[bool, str]:
    errors: list[str] = []
    if resp.kind != case["expect_kind"]:
        errors.append(f"kind={resp.kind!r} != expected {case['expect_kind']!r} (spoken={resp.spoken!r})")
    for sub in case.get("expect_contains", ()):
        if sub not in resp.spoken:
            errors.append(f"missing {sub!r} in spoken={resp.spoken!r}")
    for sub in case.get("expect_not_contains", ()):
        if sub in resp.spoken:
            errors.append(f"unexpected {sub!r} in spoken={resp.spoken!r}")
    for eid, expected_active in (case.get("expect_active") or {}).items():
        got = ha.active_summaries(eid)
        if got != expected_active:
            errors.append(f"active[{eid}]={got!r} != {expected_active!r}")
    for eid, expected_completed in (case.get("expect_completed") or {}).items():
        got = ha.completed_summaries(eid)
        if got != expected_completed:
            errors.append(f"completed[{eid}]={got!r} != {expected_completed!r}")
    if "expect_writes" in case:
        got_writes = ha.write_ops()
        if got_writes != case["expect_writes"]:
            errors.append(f"writes={got_writes!r} != {case['expect_writes']!r}")
    return not errors, "; ".join(errors)


def _call_chat_for_lists(chat_model: Any, utterance: str) -> dict[str, Any] | None:
    messages = [
        {"role": "system", "content": _MASSIVE_SYSTEM_PROMPT},
        {"role": "user", "content": utterance},
    ]
    calls: list[dict[str, Any]] = []
    for kind, val in chat_model.chat(messages, [LISTS_SKILL.schema()]):
        if kind == "tool_calls":
            calls = list(val)
    list_calls = [c for c in calls if isinstance(c, dict) and c.get("name") == "lists"]
    if len(list_calls) != 1:
        return None
    args = list_calls[0].get("args")
    return dict(args) if isinstance(args, dict) else None


def _run_case(case: dict[str, Any], *, chat_model: Any) -> tuple[bool, str]:
    ha, settings = _build_ha_and_settings(case)
    profile = str(case.get("profile") or "adult")
    shared_room = bool(case.get("shared_room", False))
    perhaps_the_tv = bool(case.get("perhaps_the_tv", False))
    lowered = bool(case.get("lowered", False))
    remaining_s = float(case["remaining_s"]) if "remaining_s" in case else None

    store = FormStore()
    skill = ListSkill(form_store=store, default_settings=settings)
    key = FormKey("dev-eval", "speaker_one")
    assistant = SimpleNamespace(
        c=SimpleNamespace(ha=ha),
        skill_settings={"lists": settings},
        turn_profile=profile,
        turn_lowered=lowered,
        turn_perhaps_the_tv=perhaps_the_tv,
        shared_room=shared_room,
        policy=None,
        form_store=store,
        form_key=key,
        said="",
    )
    ctx = SimpleNamespace(
        assistant=assistant,
        user="speaker_one",
        child=(profile == "child"),
        guest=(profile == "guest"),
        private=False,
    )
    env = ListTurnEnv(
        key=key,
        dispatch=lambda args: _dispatch_todo_op(args, ctx, handler=skill),
        settings=settings,
        profile=profile,
        lowered=lowered,
        guest=(profile == "guest"),
        perhaps_the_tv=perhaps_the_tv,
        shared_room=shared_room,
        policy=decide_list_access,
        remaining_s=remaining_s,
    )

    turns = case.get("turns") or [case["text"]]
    resp: ListResponse | None = None
    for text in turns:
        utterance = str(text)
        assistant.said = utterance
        resp = skill.handle(utterance, env)
        if resp.kind == "handon" and chat_model is not None:
            tool_args = _call_chat_for_lists(chat_model, utterance)
            if tool_args is not None:
                res = _dispatch_todo_op(tool_args, ctx, handler=skill)
                spoken = str(res.value) if res.status is SkillStatus.OK else res.reason
                if res.status is SkillStatus.REFUSED:
                    resp = ListResponse(kind="refused", spoken=spoken)
                elif res.status is SkillStatus.FAILED:
                    kind_s = "partial" if spoken.startswith("Added ") or spoken.startswith("Removed ") else "failed"
                    resp = ListResponse(kind=kind_s, spoken=spoken)
                elif store.peek(key) is not None and spoken.rstrip().endswith("?"):
                    resp = ListResponse(kind="ask", spoken=spoken)
                else:
                    resp = ListResponse(kind="done", spoken=spoken, changed=not isinstance(res.value, str) or True)
    assert resp is not None
    return _check_case_result(case, resp, ha)


def run_eval(cases_path: Path = DEFAULT_CASES, *, chat_model: Any = None) -> EvalSummary:
    model = FakeListsChatModel() if chat_model is None else chat_model
    cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    passed = 0
    cat_pass: Counter[str] = Counter()
    cat_total: Counter[str] = Counter()
    failures: list[dict[str, Any]] = []
    for case in cases:
        cat = str(case["category"])
        cat_total[cat] += 1
        ok, detail = _run_case(case, chat_model=model)
        if ok:
            passed += 1
            cat_pass[cat] += 1
        else:
            failures.append({"id": case["id"], "category": cat, "detail": detail})
    by_cat = {cat: (cat_pass[cat], cat_total[cat]) for cat in sorted(cat_total)}
    return EvalSummary(total=len(cases), passed=passed, by_category=by_cat, failures=failures)


class _StubEvalMemory:
    """Minimal read-only memory stub for wired ``HouseholdAgent`` eval runs."""

    _session = "eval"
    allow_core_private_lookup = False

    def profile(self, _viewer: Any) -> dict[str, Any]:
        return {}

    def open_items(self, _viewer: Any) -> list[Any]:
        return []

    def recent(self, _viewer: Any) -> list[Any]:
        return []

    def search(self, _q: str, _viewer: Any, _scope: str, _limit: int = 3, **_kw: Any) -> list[Any]:
        return []


def run_wired_eval(cases_path: Path = DEFAULT_CASES, *, chat_model: Any = None) -> EvalSummary:
    """Run ``cases`` through the real wired core path (``HouseholdAgent.run_turn`` + ``FormStore`` + ``FakeTodoHa``)."""
    core_dir = str(Path(__file__).resolve().parents[2] / "core-py")
    if core_dir not in sys.path:
        sys.path.insert(0, core_dir)

    from household.brain import HouseholdAgent, _AssistantAdapter, _TurnLog
    from household.llm import CancelHandle
    from household.policy import decide_turn
    from household.policy_engine import PolicyDispatcher
    from household.policy_lua import default_policy_engines
    from household.skill_spec import SkillRegistry

    model = FakeListsChatModel() if chat_model is None else chat_model
    cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    passed = 0
    cat_pass: Counter[str] = Counter()
    cat_total: Counter[str] = Counter()
    failures: list[dict[str, Any]] = []

    for case in cases:
        cat = str(case["category"])
        cat_total[cat] += 1
        ha, settings = _build_ha_and_settings(case)
        profile = str(case.get("profile") or "adult")
        shared_room = bool(case.get("shared_room", False))
        perhaps_the_tv = bool(case.get("perhaps_the_tv", False))
        lowered = bool(case.get("lowered", False))
        remaining_s = float(case["remaining_s"]) if "remaining_s" in case else 15.0

        store = FormStore()
        history = ListHistory()
        handler = ListSkill(form_store=store, history=history, default_settings=settings)
        lists_skill = make_lists_skill(handler, settings=settings)
        registry = SkillRegistry((lists_skill,))
        policy = PolicyDispatcher(engines=default_policy_engines(), policies={})
        key = FormKey("dev-eval", "speaker_one")
        from household.gateway import SlotState, SlotView
        from onmysayso_voice.speakerid.access import PROFILES

        user_name = None if profile == "guest" else "Speaker One"
        speaker_view = (
            SlotView(
                account="@eval:example.org" if user_name else None,
                state=SlotState.IDENTIFIED if user_name else SlotState.NONE,
                person=user_name,
                ceiling=profile,
                caps=PROFILES.get(profile, PROFILES["unknown"]),
            )
            if shared_room
            else None
        )
        decision = decide_turn(
            ceiling=profile,
            user=user_name,
            mode="normal",
            guest_hint=(profile == "guest"),
            speaker=speaker_view,
            playing=perhaps_the_tv,
            turn_source="wake" if perhaps_the_tv else None,
            dispatcher=policy,
        )
        if lowered:
            from dataclasses import replace as _replace
            decision = _replace(decision, lowered=True)

        turns = case.get("turns") or [case["text"]]
        resp: ListResponse | None = None
        for idx, raw_text in enumerate(turns):
            utterance = str(raw_text)
            timers: Any = SimpleNamespace(remaining=lambda: [], alarm_env=lambda: {})
            ha_arg: Any = ha
            assistant = _AssistantAdapter(
                timers=timers,
                ha=ha_arg,
                child=(profile == "child"),
                said=utterance,
                skills=registry,
                skill_settings={"lists": settings},
                policy=policy,
                turn_profile=profile,
                turn_lowered=lowered,
                turn_perhaps_the_tv=perhaps_the_tv,
                shared_room=shared_room,
                form_store=store,
                form_key=key,
                room="kitchen" if shared_room else None,
            )
            agent = HouseholdAgent(
                hosted=None,
                local=model,
                memory=_StubEvalMemory(),
                assistant=assistant,
                user=user_name or "unknown",
                guest=(profile == "guest"),
                local_is_private=True,
            )
            tlog = _TurnLog()
            spoken = "".join(
                agent.run_turn(
                    utterance,
                    decision=decision,
                    turn_id=f"{case['id']}-{idx}",
                    turn_log=tlog,
                    cancel=CancelHandle(),
                    deadline_s=remaining_s,
                )
            ).strip()
            used_lists = (
                tlog.route.get("skill") == "lists"
                or "lists" in (tlog.route.get("tools") or ())
            )
            if not used_lists:
                kind_r = "refused" if "lists" not in tlog.offered_tools else "handon"
                resp = ListResponse(kind=kind_r, spoken=spoken, handon_reason=tlog.handon_reason or "")
            elif store.peek(key) is not None and spoken.rstrip().endswith("?"):
                resp = ListResponse(kind="ask", spoken=spoken)
            elif any(w in spoken.lower() for w in ("not allowed", "private list")):
                resp = ListResponse(kind="refused", spoken=spoken)
            elif "couldn't" in spoken.lower():
                did_some = any(spoken.startswith(p) for p in ("Added ", "Removed ", "Ticked ", "Cleared ", "Undid "))
                resp = ListResponse(kind="partial" if did_some else "failed", spoken=spoken)
            else:
                resp = ListResponse(kind="done", spoken=spoken)
        assert resp is not None
        ok, detail = _check_case_result(case, resp, ha)
        if ok:
            passed += 1
            cat_pass[cat] += 1
        else:
            failures.append({"id": case["id"], "category": cat, "detail": detail})

    by_cat = {cat: (cat_pass[cat], cat_total[cat]) for cat in sorted(cat_total)}
    return EvalSummary(total=len(cases), passed=passed, by_category=by_cat, failures=failures)


def run_massive_eval(
    path: Path,
    *,
    chat_model: Any = None,
    limit: int = 0,
) -> MassiveSummary:
    """Honest scorer for a local MASSIVE JSONL file (never copied into the repo).

    Gold action comes from ``intent``; gold list and items come from ``annot_utt`` slots and
    an independent small table. Reports ``right`` / ``wrong`` / ``asked`` / ``handed_on`` apart
    for list requests and ``false_claims`` over the entire non-list remainder.
    """
    list_total = list_right = list_wrong = list_asked = list_handed_on = list_code_right = list_model_right = 0
    other_total = other_wrongly_claimed = other_code_claimed = other_model_claimed = 0
    per_intent: dict[str, list[int]] = {k: [0, 0, 0, 0, 0, 0, 0] for k in MASSIVE_LIST_INTENTS}
    wrong_rows: list[dict[str, Any]] = []
    false_claims: list[dict[str, Any]] = []

    seen = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if limit > 0 and seen >= limit:
            break
        seen += 1
        row = json.loads(line)
        utt = str(row.get("utt", ""))
        intent = str(row.get("intent", ""))

        parsed = parse_list_turn(utt)
        got_action: str | None = None
        got_list: str | None = None
        got_items: tuple[str, ...] = ()
        via: str | None = None
        is_asked = False
        if not isinstance(parsed, HandOn):
            if parsed.ambiguous and chat_model is None:
                got_action = None
            else:
                got_action = parsed.action
                got_list = _norm_gold_list(parsed.list_name) if parsed.list_name else None
                got_items = parsed.items
                via = "code"
                # Actions that always ask the person before acting count as asked, not silently done.
                if parsed.action == "clear" or (parsed.action == "remove" and (parsed.list_name is None or len(parsed.items) > 1)):
                    is_asked = True
                elif parsed.list_name is None and parsed.action in ("add", "read", "check"):
                    is_asked = True
        elif chat_model is not None:
            tool_args = _call_chat_for_lists(chat_model, utt)
            if tool_args is not None:
                act = str(tool_args.get("action") or "").strip().lower()
                if act in ("add", "read", "check", "tick", "remove", "clear", "names", "make_list", "delete_list"):
                    got_action = act
                    raw_l = tool_args.get("list")
                    got_list = _norm_gold_list(raw_l) if isinstance(raw_l, str) and raw_l.strip() else None
                    raw_i = tool_args.get("items")
                    got_items = tuple(str(x) for x in raw_i) if isinstance(raw_i, list) else ()
                    via = "model"
                    if act == "clear" or (got_list is None and act in ("add", "read", "check", "remove")):
                        is_asked = True

        if intent in MASSIVE_LIST_INTENTS:
            list_total += 1
            c = per_intent[intent]
            c[0] += 1
            gold_actions, gold_list, gold_items = _gold_from_row(row)
            if got_action is None:
                list_handed_on += 1
                c[4] += 1
            elif got_action not in gold_actions:
                list_wrong += 1
                c[2] += 1
                wrong_rows.append({"id": row.get("id"), "intent": intent, "utt": utt, "reason": "action", "got": got_action, "via": via})
            elif gold_list is not None and got_list is not None and got_list != gold_list:
                list_wrong += 1
                c[2] += 1
                wrong_rows.append({"id": row.get("id"), "intent": intent, "utt": utt, "reason": f"list({got_list!r}!={gold_list!r})", "got": got_action, "via": via})
            elif gold_items is not None and got_items and _norm_items_cmp(got_items) != _norm_items_cmp([gold_items]):
                list_wrong += 1
                c[2] += 1
                wrong_rows.append({"id": row.get("id"), "intent": intent, "utt": utt, "reason": f"items({got_items!r}!={gold_items!r})", "got": got_action, "via": via})
            elif is_asked:
                list_asked += 1
                c[3] += 1
            else:
                list_right += 1
                c[1] += 1
                if via == "code":
                    list_code_right += 1
                    c[5] += 1
                else:
                    list_model_right += 1
                    c[6] += 1
        else:
            other_total += 1
            if got_action is not None:
                other_wrongly_claimed += 1
                if via == "code":
                    other_code_claimed += 1
                else:
                    other_model_claimed += 1
                false_claims.append({"id": row.get("id"), "intent": intent, "utt": utt, "got": got_action, "via": via})

    return MassiveSummary(
        list_total=list_total,
        list_right=list_right,
        list_wrong=list_wrong,
        list_asked=list_asked,
        list_handed_on=list_handed_on,
        list_code_right=list_code_right,
        list_model_right=list_model_right,
        other_total=other_total,
        other_wrongly_claimed=other_wrongly_claimed,
        other_code_claimed=other_code_claimed,
        other_model_claimed=other_model_claimed,
        by_intent={k: MassiveIntentCounts(*v) for k, v in sorted(per_intent.items())},
        wrong_rows=tuple(wrong_rows),
        false_claims=tuple(false_claims),
    )


def format_massive_summary(summary: MassiveSummary) -> str:
    denom = summary.list_total or 1
    other_denom = summary.other_total or 1
    lines = [
        f"list_requests ({summary.list_total}):",
        f"  right     = {summary.list_right}/{summary.list_total} ({100.0 * summary.list_right / denom:.1f}%) "
        f"[code={summary.list_code_right} model={summary.list_model_right}]",
        f"  wrong     = {summary.list_wrong}/{summary.list_total} ({100.0 * summary.list_wrong / denom:.2f}%)",
        f"  asked     = {summary.list_asked}/{summary.list_total} ({100.0 * summary.list_asked / denom:.1f}%)",
        f"  handed_on = {summary.list_handed_on}/{summary.list_total} ({100.0 * summary.list_handed_on / denom:.1f}%)",
        f"other_requests: false_claims={summary.other_wrongly_claimed}/{summary.other_total} "
        f"({100.0 * summary.other_wrongly_claimed / other_denom:.3f}%) "
        f"[code={summary.other_code_claimed} model={summary.other_model_claimed}]",
    ]
    for intent, c in summary.by_intent.items():
        d = c.total or 1
        lines.append(
            f"  {intent:18s} total={c.total:3d} right={c.right:3d} ({100.0 * c.right / d:4.1f}%) "
            f"wrong={c.wrong:2d} asked={c.asked:2d} handed_on={c.handed_on:3d}"
        )
    if summary.wrong_rows:
        lines.append("wrong (terminal only):")
        for f in summary.wrong_rows[:30]:
            lines.append(f"  [{f.get('id')}] ({f.get('intent')}) {f['reason']}: {f['utt']!r} got={f.get('got')!r} via={f.get('via')!r}")
    if summary.false_claims:
        lines.append("false_claims (terminal only):")
        for f in summary.false_claims[:30]:
            lines.append(f"  [{f.get('id')}] ({f.get('intent')}): {f['utt']!r} got={f.get('got')!r} via={f.get('via')!r}")
    return "\n".join(lines)


def _make_real_chat_model(args: argparse.Namespace) -> Any:
    core_dir = str(Path(__file__).resolve().parents[2] / "core-py")
    if core_dir not in sys.path:
        sys.path.insert(0, core_dir)
    from household.llm import AbortableOpenAIToolChat

    if args.backend == "local":
        if not args.local_url:
            raise SystemExit("--local-url required for --backend local")
        key_env = args.api_key_env or "LOCAL_LLM_API_KEY"
        api_key = os.environ.get(key_env)
        return AbortableOpenAIToolChat(args.model, args.local_url, api_key=api_key, timeout=30.0, label_prefix="local")
    key_env = args.api_key_env
    api_key = (
        os.environ.get(key_env)
        if key_env
        else (os.environ.get("OPENCODE_GO_API_KEY") or os.environ.get("OPENCODE_API_KEY"))
    )
    if not api_key:
        raise SystemExit("hosted backend requires OPENCODE_GO_API_KEY or OPENCODE_API_KEY (or --api-key-env)")
    return AbortableOpenAIToolChat(
        args.model, args.hosted_url, api_key=api_key, timeout=30.0, label_prefix="hosted",
        headers={"User-Agent": "onmysayso-eval/1.0", "x-opencode-session": "lists-eval"},  # OpenCode Go refuses a request without them
        body={"reasoning_effort": None, "chat_template_kwargs": None, "thinking": {"type": "disabled"}})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the lists skill eval suite.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--real-model", action="store_true")
    parser.add_argument("--backend", choices=("hosted", "local"), default="hosted")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--hosted-url", default=os.environ.get("OPENCODE_GO_URL", DEFAULT_HOSTED_URL))
    parser.add_argument("--local-url", default="")
    parser.add_argument("--api-key-env", default="")
    parser.add_argument("--wired", action="store_true", help="Run through the wired core HouseholdAgent path.")
    parser.add_argument("--massive", type=Path, default=None, help="Score a local MASSIVE JSONL file.")
    parser.add_argument("--limit", type=int, default=0, help="Optional max rows to score for --massive.")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if any case fails.")
    args = parser.parse_args(argv)

    real_model = _make_real_chat_model(args) if args.real_model else None

    if args.massive is not None:
        msum = run_massive_eval(args.massive, chat_model=real_model, limit=args.limit)
        print(format_massive_summary(msum))
        if args.check and (msum.list_wrong > 0 or msum.other_wrongly_claimed > 0):
            return 1
        return 0

    runner = run_wired_eval if args.wired else run_eval
    summary = runner(args.cases, chat_model=real_model)
    mode = "wired" if args.wired else "unwired"
    print(f"lists eval ({mode}): {summary.passed}/{summary.total} passed")
    for cat, (ok_n, tot_n) in summary.by_category.items():
        print(f"  {cat:16s} {ok_n}/{tot_n}")
    for fail in summary.failures:
        print(f"FAIL {fail['id']} ({fail['category']}): {fail['detail']}")
    return 0 if not summary.failures else 1


if __name__ == "__main__":
    sys.exit(main())
