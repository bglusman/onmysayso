"""Shopping and to-do lists skill on ``onmysayso_tools.form`` and Home Assistant ``todo``."""

from __future__ import annotations

import difflib
import re
import threading
import time
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from typing import Any, Literal, cast

from onmysayso_tools.form import (
    OPEN_FORM_TTL_S, Ask, ChoiceQuestion, Executed, Field, FieldType, Form, FormKey,
    FormStore, FormTurnCall, FormTurnOutcome, HandOn, HandOnCounter, MultiChoiceClient, OpenForm,
)
from onmysayso_tools.ha import Device, HaError
from onmysayso_tools.list_parser import (
    ParsedListTurn, is_full_list_request, is_generic_list_ref, is_pronoun_item, norm_list_key, norm_list_text,
    parse_list_choice_answer, parse_list_turn, parse_split_correction, parse_yes_no_answer,
)
from onmysayso_tools.outcome import Looked
from onmysayso_tools.skill_spec import SkillLlm, PolicyLimit, Skill, SkillResult, SkillStatus, speak_tool_result
from onmysayso_tools.spoken_words import WAIT_ONLY_RE
from onmysayso_voice.speakerid.access import Cap

LIST_ACCESS_DECISION = "list_access"
LIST_PAGE_SIZE, MAX_ASK_LISTS, MAX_HISTORY_ENTRIES = 5, 3, 256
PolicyAction = Literal["read", "add", "remove", "clear", "undo"]
_SETTINGS_KEYS = frozenset({"default", "private", "keep_together"})
_TICKED_RE = re.compile(r"\b(?:ticked|checked|completed|done|finished)\b", re.I)
_LIST_GROUPS = (
    frozenset({"shopping", "grocery", "groceries", "food", "market"}),
    frozenset({"todo", "task", "tasks", "errand", "errands", "chore", "chores"}),
)
_CANNOT = {
    "make_list": "I can't make a new list. You can make one in Home Assistant, and then I can use it.",
    "delete_list": "I can't delete a whole list. I can take things off it, or clear what is ticked off.",
}
_LIST_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": ["add", "read", "check", "tick", "remove", "clear", "names", *_CANNOT],
            "description": "List action: add, read, check, tick, remove, clear (ticked or all), names, make_list, or delete_list.",
        },
        "items": {"type": "array", "items": {"type": "string"}, "description": "Items as said. Keep compounds like mac and cheese or salt and pepper together."},
        "list": {"type": "string", "description": "List name if named; omit otherwise."},
    },
    "required": ["action"],
    "additionalProperties": False,
}
_LIST_FIELDS = (
    Field("list", FieldType.CHOICE, "Which list?", required=True),
    Field("continue", FieldType.BOOL, "Go on?", required=False),
    Field("confirm", FieldType.BOOL, "Should I clear the ticked items?", required=False),
)


@dataclass(frozen=True)
class ListAccessFacts:
    profile: str
    lowered: bool
    guest: bool
    perhaps_the_tv: bool
    action: PolicyAction


@dataclass(frozen=True)
class ListAccessOutcome:
    allowed: bool


LIST_ACCESS_FALLBACK = ListAccessOutcome(allowed=False)


def decide_list_access(facts: ListAccessFacts) -> ListAccessOutcome:
    """Built-in default: adults/teens all; children read/add/undo; unknown/guest/lowered/TV refused."""
    if facts.perhaps_the_tv or facts.guest or facts.lowered:
        return LIST_ACCESS_FALLBACK
    if facts.profile in ("adult", "teen"):
        return ListAccessOutcome(allowed=True)
    return ListAccessOutcome(allowed=facts.action in ("read", "add", "undo")) if facts.profile == "child" else LIST_ACCESS_FALLBACK


@dataclass(frozen=True)
class ListSettings:
    default: str = ""
    private: frozenset[str] = frozenset()
    keep_together: tuple[str, ...] = ()

    def is_private(self, entity_id: str, friendly_name: str = "") -> bool:
        eid, nk = entity_id.strip().lower(), norm_list_key(friendly_name) if friendly_name else ""
        return any(p.strip().lower() == eid or (nk and norm_list_key(p) == nk) for p in self.private)

    def matches_private_name(self, spoken_name: str) -> bool:
        key, low = norm_list_key(spoken_name), spoken_name.strip().lower()
        return bool(key and any(norm_list_key(p) == key or p.strip().lower() == low for p in self.private))


def parse_list_settings(raw: Any) -> ListSettings:
    if raw is None:
        return ListSettings()
    if not isinstance(raw, Mapping):
        raise ValueError("skills.lists must be an object")
    if extra := set(raw) - _SETTINGS_KEYS:
        raise ValueError(f"unknown skills.lists key(s): {sorted(extra)}")
    d_raw, p_raw, k_raw = raw.get("default", ""), raw.get("private", ()), raw.get("keep_together", ())
    if d_raw is not None and not isinstance(d_raw, str):
        raise ValueError("skills.lists.default must be a string")
    for name, val in (("private", p_raw), ("keep_together", k_raw)):
        if val is not None and not (isinstance(val, (list, tuple)) and all(isinstance(x, str) and x.strip() for x in val)):
            raise ValueError(f"skills.lists.{name} must be a list of non-empty strings")
    return ListSettings((d_raw or "").strip(), frozenset(x.strip() for x in (p_raw or ())), tuple(dict.fromkeys(x.strip() for x in (k_raw or ()))))


@dataclass(frozen=True)
class ListHistoryEntry:
    action: Literal["add", "tick", "remove", "clear"]
    list_entity_id: str
    list_name: str
    items: tuple[str, ...]
    prior_statuses: tuple[tuple[str, str], ...] = ()
    raw_phrase: str = ""
    expires_at: float = 0.0
    uids: tuple[str, ...] = ()


class ListHistory:
    """Undo store delegating TTL, locking, and bounded LRU eviction to ``FormStore``."""

    def __init__(self, *, ttl_s: float = OPEN_FORM_TTL_S, max_entries: int = MAX_HISTORY_ENTRIES, clock: Callable[[], float] = time.monotonic) -> None:
        self._store = FormStore(ttl_s=ttl_s, max_entries=max_entries, clock=clock)

    def get(self, key: FormKey) -> ListHistoryEntry | None:
        of = self._store.get(key)
        return cast(ListHistoryEntry, of.values["entry"]) if of is not None and "entry" in of.values else None

    def put(self, key: FormKey, entry: ListHistoryEntry) -> ListHistoryEntry:
        stored = self._store.put(key, OpenForm("lists_history", {"entry": entry}))
        return replace(entry, expires_at=stored.expires_at)

    def clear(self, key: FormKey) -> None:
        self._store.clear(key)

    def expire(self, key: FormKey, changes: int) -> None:
        """Forget a change once something else was changed or set after it: "undo that" would mean that."""
        of = self._store.peek(key)
        if of is not None and changes - of.values.get("changes", changes) > 1:
            self._store.clear(key)

    def just_said(self, key: FormKey, turn: int) -> bool:
        """Whether only turns about lists came since the change, so "that" still means it."""
        of = self._store.peek(key)
        return of is not None and turn - of.values.get("turn", turn) <= 1

    def mark(self, key: FormKey, *, turn: int, changes: int | None = None) -> None:
        """Stamp a turn that was about lists, with ``changes`` if it made this change. The time limit is not extended."""
        if (of := self._store.peek(key)) is not None:
            values = cast(dict[str, Any], of.values)
            values["turn"] = turn
            if changes is not None:
                values["changes"] = changes


@dataclass(frozen=True)
class ListTurnEnv:
    key: FormKey
    dispatch: Callable[[Mapping[str, Any]], SkillResult]
    settings: ListSettings = ListSettings()
    profile: str = "adult"
    lowered: bool = False
    guest: bool = False
    perhaps_the_tv: bool = False
    shared_room: bool = False
    policy: Callable[[ListAccessFacts], ListAccessOutcome] = decide_list_access
    remaining_s: float | None = None
    decision_client: MultiChoiceClient | None = None
    unsure_voice: tuple[str, str] | None = None  # the voice may not say yes to a question: what to say the first time, and the second


@dataclass(frozen=True)
class ListResponse:
    kind: Literal["done", "ask", "handon", "partial", "failed", "refused"]
    spoken: str = ""
    handon_reason: str = ""
    changed: bool = False
    private: bool = False


def _fmt(items: Sequence[str]) -> str:
    return " and ".join(items) if len(items) <= 2 else f"{', '.join(items[:-1])}, and {items[-1]}"


def _cap(text: str) -> str:
    return f"{text[0].upper()}{text[1:]}" if text else text


def _uid(item: Mapping[str, Any]) -> str:
    return str(item.get("uid") or "").strip()


def _words(text: str) -> list[str]:
    out: list[str] = []
    buf: list[str] = []
    for ch in norm_list_text(text):
        if ch == "'" or unicodedata.category(ch)[0] in ("L", "M", "N"):
            buf.append(ch)
        elif buf:
            out.append("".join(buf))
            buf.clear()
    if buf:
        out.append("".join(buf))
    return out


def _forms(w: str) -> frozenset[str]:
    w = unicodedata.normalize("NFC", w).casefold().strip("'")
    out = {w} if w else set()
    if len(w) > 3 and w.endswith("ies"):
        out.update((w[:-3] + "y", w[:-1]))
    elif len(w) > 3 and w.endswith(("oes", "ches", "shes", "xes", "zes", "ses")):
        out.add(w[:-2])
    elif len(w) > 3 and w.endswith("ves"):
        out.update((w[:-3] + "f", w[:-3] + "fe"))
    if len(w) > 2 and w.endswith("s") and not w.endswith("ss"):
        out.add(w[:-1])
    return frozenset(out)


def _in_utt(item: str, utt: str) -> bool:
    iw, uw = _words(item), _words(utt)
    return bool(iw and uw) and all(bool(_forms(w) & set().union(*(_forms(x) for x in uw))) for w in iw)


def _list_in_utt(name: str, utt: str) -> bool:
    key = norm_list_key(name)
    c = key.replace(" ", "")
    return bool(key) and (_in_utt(key, utt) or (len(c) >= 4 and c in norm_list_text(utt).replace("-", "").replace(" ", "")))


def _match_summaries(items: Sequence[Mapping[str, Any]]) -> list[str]:
    return [str(h.get("summary", "")).strip() for h in items if str(h.get("summary", "")).strip()]


def _find_exact_or_plural(query: str, pool: Sequence[Mapping[str, Any]]) -> tuple[Mapping[str, Any] | None, list[str], int]:
    qn, qw = norm_list_text(query), _words(query)
    if not qn or not qw:
        return None, [], 0
    exact = [it for it in pool if norm_list_text(str(it.get("summary", ""))) == qn]
    if exact:
        return exact[0], [], len(exact)
    plural = [
        it for it in pool
        if len(bw := _words(str(it.get("summary", "")))) == len(qw)
        and all(bool(_forms(a) & _forms(b)) for a, b in zip(qw, bw, strict=True))
    ]
    if plural:
        if len({norm_list_text(str(it.get("summary", ""))) for it in plural}) == 1:
            return plural[0], [], len(plural)
        return None, _match_summaries(plural), 0
    return None, [], 0


def _find_partial(query: str, pool: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    qw = _words(query)
    if not qw:
        return []
    return [
        it for it in pool
        if (cw := _words(str(it.get("summary", ""))))
        and all(bool(_forms(a) & set().union(*(_forms(w) for w in cw))) for a in qw)
    ]


def _nearest(queries: Sequence[str], existing: Sequence[Mapping[str, Any]], *, active_only: bool, limit: int = 3) -> list[str]:
    pool = [s for it in existing if (not active_only or str(it.get("status", "needs_action")).lower() != "completed") and (s := str(it.get("summary", "")).strip())] or ([s for it in existing if (s := str(it.get("summary", "")).strip())] if active_only else [])
    scored = []
    for s in dict.fromkeys(pool):
        cn, cw = norm_list_text(s), _words(s)
        cf = set().union(*(_forms(w) for w in cw)) if cw else set()
        best = max((
            max((0.75 + 0.25 * (len(qf & cf) / max(len(qf), len(cf))) if (qf := set().union(*(_forms(w) for w in qw)) if qw else set()) & cf else 0.0,
                 difflib.SequenceMatcher(None, qn, cn).ratio(),
                 *(difflib.SequenceMatcher(None, a, b).ratio() for a in qw if len(a) >= 3 for b in cw if len(b) >= 3)))
            for q in queries if (qn := norm_list_text(q)) and (qw := _words(q))
        ), default=0.0)
        if best >= 0.5:
            scored.append((best, s))
    return [s for _, s in sorted(scored, key=lambda p: (-p[0], len(p[1]), p[1].lower()))[:limit]]


def _run_budget(fn: Callable[[], Any], remaining_s: float | None, *, is_write: bool) -> Any:
    if remaining_s is None:
        return fn()
    if remaining_s <= 0.05:
        raise HaError("turn deadline exceeded", "Home Assistant took too long to answer", unsure=is_write)
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lists-ha")
    fut = pool.submit(fn)
    done, _ = wait((fut,), timeout=max(0.05, remaining_s - 0.08))
    if not done:
        fut.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
        raise HaError("timeout", "Home Assistant took too long to answer", unsure=is_write)
    pool.shutdown(wait=False)
    return fut.result()


def _call_policy(policy_obj: Any, facts: ListAccessFacts) -> ListAccessOutcome:
    if policy_obj is None:
        return decide_list_access(facts)
    if callable(policy_obj):
        return res if isinstance(res := policy_obj(facts), ListAccessOutcome) else LIST_ACCESS_FALLBACK
    if callable(decide_fn := getattr(policy_obj, "decide", None)):
        res = decide_fn(LIST_ACCESS_DECISION, facts)
        if getattr(getattr(res, "status", None), "value", getattr(res, "status", None)) == "decided" and isinstance(val := getattr(res, "value", None), ListAccessOutcome):
            return val
    return LIST_ACCESS_FALLBACK


def _refusal(action: PolicyAction, profile: str) -> str:
    return f"I'm not allowed to {'clear' if action == 'clear' else 'remove items from'} lists on a child turn." if profile == "child" and action in ("remove", "clear") else "I'm not allowed to change or read lists on this turn."


def _finish(ok: Sequence[str], bad: Sequence[str], reason: str, ok_text: str, fail_verb: str, *, private: bool = False) -> ListResponse:
    parts = ([ok_text] if ok else []) + ([f"I couldn't {fail_verb} {_fmt(bad)}" + (f" ({reason})." if reason else ".")] if bad else [])
    kind: Literal["done", "partial", "failed"] = "done" if ok and not bad else ("partial" if ok else ("failed" if bad else "done"))
    return ListResponse(kind, " ".join(parts), changed=bool(ok), private=private)


def _dispatch_todo_op(args: Mapping[str, Any], ctx: Any, *, handler: ListSkill | None = None) -> SkillResult:
    """Execute one gated Home Assistant ``todo`` operation or chat-model ``lists`` tool call."""
    assistant = getattr(ctx, "assistant", None)
    ha = getattr(getattr(assistant, "c", None), "ha", None)
    if ha is None:
        return SkillResult(SkillStatus.FAILED, reason="Home Assistant is not connected")
    raw_settings = (getattr(assistant, "skill_settings", None) or {}).get("lists")
    settings = raw_settings if isinstance(raw_settings, ListSettings) else parse_list_settings(raw_settings)
    profile = str(getattr(assistant, "turn_profile", None) or ("child" if getattr(ctx, "child", False) else ("guest" if getattr(ctx, "guest", False) else "adult")))
    lowered, guest = bool(getattr(assistant, "turn_lowered", False)), bool(getattr(ctx, "guest", False))
    tv, shared = bool(getattr(assistant, "turn_perhaps_the_tv", False)), bool(getattr(assistant, "shared_room", False))
    policy_obj = getattr(assistant, "policy", None)

    if isinstance(op := args.get("_op"), str):
        pa = cast(PolicyAction, args.get("_policy_action", "read"))
        if not _call_policy(policy_obj, ListAccessFacts(profile, lowered, guest, tv, pa)).allowed:
            return SkillResult(SkillStatus.REFUSED, reason=_refusal(pa, profile))
        rem = args.get("_remaining_s")
        rem_s = float(rem) if isinstance(rem, (int, float)) and not isinstance(rem, bool) else None
        eid, lname, item = str(args.get("entity_id") or ""), str(args.get("list_name") or ""), str(args.get("uid") or args.get("item") or "")
        if eid and shared and settings.is_private(eid, lname):
            return SkillResult(SkillStatus.REFUSED, reason="I can't use a private list in a shared room.")
        calls: dict[str, tuple[Callable[[], Any], bool]] = {
            "todo_lists": (ha.todo_lists, False),
            "todo_get_items": (lambda: ha.todo_get_items(eid), False),
            "todo_add_item": (lambda: ha.todo_add_item(eid, item), True),
            "todo_update_item": (lambda: ha.todo_update_item(eid, item, status=str(args["status"]) if args.get("status") is not None else None), True),
            "todo_remove_item": (lambda: ha.todo_remove_item(eid, item), True),
        }
        if (spec := calls.get(op)) is None:
            return SkillResult(SkillStatus.FAILED, reason="unknown list operation")
        try:
            out = _run_budget(spec[0], rem_s, is_write=spec[1])
            return SkillResult(SkillStatus.FAILED, reason="Home Assistant is in dry-run mode, so nothing was changed") if spec[1] and isinstance(out, Mapping) and out.get("dry_run") else SkillResult(SkillStatus.OK, value=out)
        except Exception as exc:  # noqa: BLE001 - reported honestly without leaking internals
            return SkillResult(SkillStatus.FAILED, value=exc, reason=exc.reason if isinstance(exc, HaError) else ("Home Assistant took too long to answer" if isinstance(exc, TimeoutError) else "Home Assistant could not do it"))

    action = str(args.get("action") or "").strip().lower()
    if action not in _LIST_PARAMETERS["properties"]["action"]["enum"]:
        return SkillResult(SkillStatus.FAILED, reason="unknown list action")
    raw_items, raw_list = args.get("items"), args.get("list")
    if raw_list is not None and not isinstance(raw_list, str):
        return SkillResult(SkillStatus.FAILED, reason="list must be a string")
    if raw_items is None:
        items_list: list[str] = []
    elif isinstance(raw_items, list) and all(isinstance(x, str) for x in raw_items):
        items_list = list({norm_list_text(c): c for x in raw_items if (c := " ".join(x.strip().split()))}.values())
    elif isinstance(raw_items, str) and raw_items.strip():
        items_list = [" ".join(raw_items.strip().split())]
    else:
        return SkillResult(SkillStatus.FAILED, reason="items must be a list of strings")
    utt, store = str(getattr(assistant, "said", "") or ""), getattr(assistant, "form_store", None)
    key = getattr(assistant, "form_key", None) or FormKey("default", str(getattr(ctx, "user", "") or "unknown"))
    env = ListTurnEnv(key, lambda inner: _dispatch_todo_op(inner, ctx, handler=handler), settings, profile, lowered, guest, tv, shared, lambda f: _call_policy(policy_obj, f))
    parsed = ParsedListTurn(cast(Any, action), tuple(items_list), (raw_list.strip() or None) if isinstance(raw_list, str) else None, utt, True, "ticked" if _TICKED_RE.search(utt) else "all", (), " and ".join(items_list))
    resp = (handler or ListSkill(default_settings=settings)).execute_parsed(parsed, env, store=store if isinstance(store, FormStore) else None)
    return (
        SkillResult(SkillStatus.REFUSED, reason=resp.spoken, private=resp.private)
        if resp.kind == "refused"
        else (
            SkillResult(SkillStatus.FAILED, reason=resp.spoken or resp.handon_reason, private=resp.private)
            if resp.kind in ("failed", "partial", "handon")
            else SkillResult(SkillStatus.OK, value=resp.spoken if resp.changed else Looked(resp.spoken), private=resp.private)
        )
    )


class ListSkill:
    """Stateful handler for shopping and to-do lists using ``FormStore`` and ``ListHistory``."""

    def __init__(self, *, form_store: FormStore | None = None, history: ListHistory | None = None, handons: HandOnCounter | None = None, default_settings: ListSettings | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        del default_settings
        self.form_store, self.history, self.handons = form_store or FormStore(clock=clock), history or ListHistory(clock=clock), handons or HandOnCounter()
        self._known_lock, self._known_names = threading.Lock(), ()

    def _fetch(self, env: ListTurnEnv, op: str, pa: PolicyAction, started: float, desc: str, target: Device | None = None) -> tuple[list[Any] | None, ListResponse | None]:
        rem = None if env.remaining_s is None else max(0.0, env.remaining_s - (time.perf_counter() - started))
        res = env.dispatch({"_op": op, "_policy_action": pa, "_remaining_s": rem, **({"entity_id": target.entity_id, "list_name": target.name} if target else {})})
        if res.status is SkillStatus.REFUSED:
            return None, ListResponse("refused", res.reason or _refusal(pa, env.profile))
        if res.status is not SkillStatus.OK or not isinstance(res.value, list):
            prefix = f"I couldn't {desc}" if desc else (f"I couldn't read {target.name}" if target else "I couldn't check your lists")
            return None, ListResponse("failed", f"{prefix}: {res.reason or 'Home Assistant could not be reached'}.")
        if target is not None:
            return [it for it in res.value if isinstance(it, dict)], None
        found = [d for d in res.value if isinstance(d, Device)]
        with self._known_lock:
            self._known_names = tuple(dict.fromkeys(d.name for d in found if not env.settings.is_private(d.entity_id, d.name)))
        return found, None

    def _apply(self, env: ListTurnEnv, pa: PolicyAction, eid: str, lname: str, ops: Sequence[tuple[str, dict[str, Any]]], started: float) -> tuple[list[str], list[str], str, ListResponse | None]:
        if not env.policy(ListAccessFacts(env.profile, env.lowered, env.guest, env.perhaps_the_tv, pa)).allowed:
            return [], [], "", ListResponse("refused", _refusal(pa, env.profile))
        if env.shared_room and env.settings.is_private(eid, lname):
            return [], [], "", ListResponse("refused", "I can't use a private list in a shared room.")
        ok, bad, reason = [], [], ""
        for label, payload in ops:
            rem = None if env.remaining_s is None else max(0.0, env.remaining_s - (time.perf_counter() - started))
            res = env.dispatch({**payload, "entity_id": eid, "list_name": lname, "_policy_action": pa, "_remaining_s": rem})
            if res.status is SkillStatus.REFUSED:
                return [], [], "", ListResponse("refused", res.reason or _refusal(pa, env.profile))
            if res.status is SkillStatus.OK:
                ok.append(label)
            else:
                bad.append(label)
                reason = reason or res.reason
        return ok, bad, reason, None

    def _resolve_ambiguous(self, parsed: ParsedListTurn, env: ListTurnEnv) -> ParsedListTurn | None:
        if not parsed.ambiguous or parsed.from_model:
            return parsed
        if env.decision_client is None:
            return None
        qs = {f"split_{i}": ChoiceQuestion(f"In this list request, is {seg!r} one single item (like mac and cheese or salt and pepper) or two separate items (like milk and eggs)?", {"one": "One single item", "two": "Two separate items"}) for i, seg in enumerate(parsed.ambiguous)}
        answers = env.decision_client.choose_many(qs, {"utterance": parsed.raw[:500], "form": "lists"})
        if not isinstance(answers, Mapping):
            return None
        resolved, seen, idx = [], set(), {seg: f"split_{i}" for i, seg in enumerate(parsed.ambiguous)}
        for item in parsed.items:
            if (qk := idx.get(item)) is None:
                parts = [item]
            elif (pick := answers.get(qk)) in ("one", "two"):
                parts = [item] if pick == "one" else [p.strip() for p in re.split(r"\s+\band\b\s+", item, flags=re.I) if p.strip()]
            else:
                return None
            for p in parts:
                if (pk := norm_list_text(p)) not in seen:
                    seen.add(pk)
                    resolved.append(p)
        return replace(parsed, items=tuple(resolved), ambiguous=())

    def _ask_list(self, parsed: ParsedListTurn, cands: Sequence[Device], env: ListTurnEnv, store: FormStore) -> ListResponse:
        priv = any(env.settings.is_private(d.entity_id, d.name) for d in cands)
        store.put(env.key, OpenForm("lists", {"action": parsed.action, "items": parsed.items, "raw": parsed.raw, "scope": parsed.scope, "raw_phrase": parsed.raw_phrase}, "list", {"list": {d.entity_id: d.name for d in cands}}, private=priv))
        names = [d.name for d in cands]
        return ListResponse("ask", (f"Which list: {' or '.join(names)}?" if len(names) == 2 else f"Which list: {', '.join(names[:-1])}, or {names[-1]}?") if 2 <= len(names) <= MAX_ASK_LISTS else "Which list?", private=priv)

    def _resolve_list(self, parsed: ParsedListTurn, env: ListTurnEnv, all_lists: Sequence[Device], store: FormStore) -> tuple[Device | None, ListResponse | None]:
        settings, raw_name = env.settings, (parsed.list_name.strip() if parsed.list_name else "")
        raw_name = "" if raw_name and is_generic_list_ref(raw_name) else raw_name
        if env.shared_room and raw_name:
            wp = norm_list_key(raw_name)
            if settings.matches_private_name(raw_name) or any(settings.is_private(d.entity_id, d.name) and (norm_list_key(d.name) == wp or d.entity_id.lower() == raw_name.lower()) for d in all_lists):
                return None, ListResponse("refused", "I can't use a private list in a shared room.")
        if raw_name and parsed.from_model and not _list_in_utt(raw_name, parsed.raw):
            raw_name = ""
        visible = [d for d in all_lists if not (env.shared_room and settings.is_private(d.entity_id, d.name))]
        if raw_name:
            want, ww = norm_list_key(raw_name), set(norm_list_key(raw_name).split())
            for hits in (
                [d for d in visible if norm_list_key(d.name) == want or d.entity_id.lower() == raw_name.lower()],
                [d for d in visible if ww and ww <= set(norm_list_key(d.name).split())],
                *([d for d in visible if set(norm_list_key(d.name).split()) & g] for g in _LIST_GROUPS if ww & g),
            ):
                if hits:
                    return (hits[0], None) if len(hits) == 1 else (None, self._ask_list(parsed, hits, env, store))
            return None, ListResponse("failed", f"I couldn't find a list called {raw_name} — that list doesn't exist, and lists are made in Home Assistant.")
        if not visible:
            return None, ListResponse("failed", "There are no lists available. Lists are made in Home Assistant.")
        if len(visible) == 1:
            return visible[0], None
        if settings.default and (d := next((x for x in visible if x.entity_id.lower() == settings.default.lower() or norm_list_key(x.name) == norm_list_key(settings.default)), None)) is not None:
            return d, None
        return None, self._ask_list(parsed, visible, env, store)

    def _resolve_new_uids(
        self, env: ListTurnEnv, target: Device, pa: PolicyAction, labels: Sequence[str],
        before_uids: set[str], started: float,
    ) -> tuple[tuple[str, ...], bool, bool]:
        after, err = self._fetch(env, "todo_get_items", pa, started, "", target)
        if err is not None or after is None:
            return (), False, False
        saw_uid = any(_uid(it) for it in after)
        claimed = set(before_uids)
        uids: list[str] = []
        for label in labels:
            want = norm_list_text(label)
            uid = ""
            for it in after:
                u = _uid(it)
                if u and u not in claimed and norm_list_text(str(it.get("summary", ""))) == want:
                    uid = u
                    claimed.add(u)
                    break
            uids.append(uid)
        return tuple(uids), True, saw_uid

    def _do_add(self, target: Device, items: tuple[str, ...], raw_phrase: str, env: ListTurnEnv, started: float) -> ListResponse:
        priv = env.settings.is_private(target.entity_id, target.name)
        existing, err = self._fetch(env, "todo_get_items", "add", started, f"add {_fmt(items)} to {target.name}", target)
        if err is not None or existing is None:
            return replace(err, private=priv) if err is not None else ListResponse("failed", f"I couldn't check {target.name}, so nothing was added.", private=priv)
        active = {norm_list_text(str(it.get("summary", ""))) for it in existing if str(it.get("status", "needs_action")).lower() != "completed"}
        already, to_add = [it for it in items if norm_list_text(it) in active], [it for it in items if norm_list_text(it) not in active]
        if not to_add:
            return ListResponse("done", f"{_cap(_fmt(already))} {'is' if len(already) == 1 else 'are'} already on {target.name}.", private=priv)
        has_uids = any(_uid(it) for it in existing)
        before_uids = {_uid(it) for it in existing if _uid(it)}
        ok, bad, rsn, ref = self._apply(env, "add", target.entity_id, target.name, [(it, {"_op": "todo_add_item", "item": it}) for it in to_add], started)
        if ref is not None:
            return ref
        if ok:
            uids, reread_ok, saw_uid = self._resolve_new_uids(env, target, "add", ok, before_uids, started) if (has_uids or not existing) else ((), True, False)
            kept = [(it, u) for it, u in zip(ok, uids, strict=True) if u] if uids else []
            if kept:
                self.history.put(env.key, ListHistoryEntry("add", target.entity_id, target.name, tuple(it for it, _ in kept), raw_phrase=raw_phrase, uids=tuple(u for _, u in kept)))
            elif reread_ok and not has_uids and not saw_uid:
                self.history.put(env.key, ListHistoryEntry("add", target.entity_id, target.name, tuple(ok), raw_phrase=raw_phrase))
            else:
                self.history.clear(env.key)
        tag = " as one item" if len(ok) == 1 and re.search(r"\band\b", ok[0], re.I) else (" as two items" if len(ok) == 2 and re.search(r"\band\b", raw_phrase, re.I) and "," not in raw_phrase else "")
        msg = (f"Added {_fmt(ok)}{tag} to {target.name}." if ok else "") + (f" {_cap(_fmt(already))} {'was' if len(already) == 1 else 'were'} already on it." if already else "")
        return _finish(ok, bad, rsn, msg.strip(), "add", private=priv)

    def _do_read(self, target: Device, env: ListTurnEnv, store: FormStore, started: float) -> ListResponse:
        priv = env.settings.is_private(target.entity_id, target.name)
        items, err = self._fetch(env, "todo_get_items", "read", started, "", target)
        if err is not None or items is None:
            return replace(err, private=priv) if err is not None else ListResponse("failed", f"I couldn't read {target.name}.", private=priv)
        active = [s for it in items if str(it.get("status", "needs_action")).lower() != "completed" and (s := str(it.get("summary", "")).strip())]
        if not active:
            return ListResponse("done", f"{target.name} is empty.", private=priv)
        batch, rest = active[:LIST_PAGE_SIZE], tuple(active[LIST_PAGE_SIZE:])
        if not rest:
            return ListResponse("done", f"On {target.name}: {_fmt(batch)}.", private=priv)
        store.put(env.key, OpenForm("lists", {"action": "read_more", "list_entity_id": target.entity_id, "list_name": target.name, "items": rest}, "continue", private=priv))
        return ListResponse("ask", f"On {target.name}: {_fmt(batch)}, and {len(rest)} more, go on?", private=priv)

    def _do_check(self, target: Device, items: tuple[str, ...], env: ListTurnEnv, started: float) -> ListResponse:
        priv = env.settings.is_private(target.entity_id, target.name)
        existing, err = self._fetch(env, "todo_get_items", "read", started, "", target)
        if err is not None or existing is None:
            return replace(err, private=priv) if err is not None else ListResponse("failed", f"I couldn't check {target.name}.", private=priv)
        active_pool = [it for it in existing if str(it.get("status", "needs_action")).lower() != "completed"]
        out = []
        for q in items:
            hit, amb, dups = _find_exact_or_plural(q, active_pool)
            if hit is not None:
                s = str(hit.get("summary", q)).strip()
                out.append(f"Yes, {s} is on {target.name}" + (f" ({dups} open copies)." if dups > 1 else "."))
            elif amb:
                out.append(f"Yes, {_fmt(amb)} are on {target.name}.")
            else:
                ah, aa, _adups = _find_exact_or_plural(q, existing)
                if ah is not None:
                    out.append(f"{_cap(str(ah.get('summary', q)).strip())} is on {target.name}, ticked off.")
                elif aa:
                    out.append(f"{_fmt(aa)} are on {target.name}, ticked off.")
                elif p_active := _find_partial(q, active_pool):
                    out.append(f"Yes, {str(p_active[0].get('summary', q)).strip()} is on {target.name}." if len(p_active) == 1 else f"Yes, {_fmt(_match_summaries(p_active))} are on {target.name}.")
                elif p_all := _find_partial(q, existing):
                    out.append(f"{_cap(str(p_all[0].get('summary', q)).strip())} is on {target.name}, ticked off." if len(p_all) == 1 else f"{_fmt(_match_summaries(p_all))} are on {target.name}, ticked off.")
                else:
                    out.append(f"No, {q} is not on {target.name}.")
        return ListResponse("done", " ".join(out), private=priv)

    def _do_tick_or_remove(self, action: Literal["tick", "remove"], target: Device, items: tuple[str, ...], env: ListTurnEnv, store: FormStore, started: float) -> ListResponse:
        priv = env.settings.is_private(target.entity_id, target.name)
        existing, err = self._fetch(env, "todo_get_items", "remove", started, f"{'tick off' if action == 'tick' else 'remove'} {_fmt(items)}", target)
        if err is not None or existing is None:
            return replace(err, private=priv) if err is not None else ListResponse("failed", f"I couldn't check {target.name}.", private=priv)
        active_pool = [it for it in existing if str(it.get("status", "needs_action")).lower() != "completed"]
        matched: list[tuple[str, str, str]] = []
        already_ticked, missing, amb_names, dup_notes, seen = [], [], [], [], set()
        for wanted in items:
            hit, amb, dups = _find_exact_or_plural(wanted, active_pool)
            dup_label = "open copies"
            if hit is None and not amb:
                dh, da, ddups = _find_exact_or_plural(wanted, existing)
                if dh is not None:
                    if action == "remove":
                        hit, dups, dup_label = dh, ddups, "copies"
                    else:
                        already_ticked.append(str(dh.get("summary", wanted)).strip())
                        continue
                elif da:
                    amb = da
            if hit is None:
                if not amb:
                    p_hits = _find_partial(wanted, active_pool) or (_find_partial(wanted, existing) if action == "remove" else [])
                    amb = _match_summaries(p_hits)
                missing.append(wanted)
                amb_names.extend(amb)
            else:
                summary = str(hit.get("summary", wanted)).strip()
                uid = _uid(hit)
                dedup = uid or norm_list_text(summary)
                if dedup not in seen:
                    seen.add(dedup)
                    matched.append((uid, summary, str(hit.get("status", "needs_action"))))
                    if dups > 1:
                        dup_notes.append(f"There were {dups} {dup_label} of {summary}, so I took the first.")
        if missing:
            near = list(dict.fromkeys(amb_names))[:3] or _nearest(missing, existing, active_only=(action == "tick"))
            tail = f" The nearest on {target.name} {'is' if len(near) == 1 else 'are'} {_fmt(near)}." if near else (f" {target.name} is empty." if not existing else "")
            return ListResponse("done", f"{_cap(_fmt(missing))} {'isn\'t' if len(missing) == 1 else 'aren\'t'} on {target.name}.{tail}", private=priv)
        if not matched:
            return ListResponse("done", f"{_cap(_fmt(already_ticked))} {'is' if len(already_ticked) == 1 else 'are'} already ticked off on {target.name}.", private=priv)
        if action == "remove" and len(matched) > 1:
            names = tuple(s for _, s, _ in matched)
            uids = tuple(u for u, _, _ in matched)
            pairs = tuple((s, st) for _, s, st in matched)
            store.put(env.key, OpenForm("lists", {"action": "confirm_remove", "list_entity_id": target.entity_id, "list_name": target.name, "items": names, "uids": uids, "prior_statuses": pairs}, "confirm", private=priv))
            prefix = f"{' '.join(dup_notes)} " if dup_notes else ""
            return ListResponse("ask", f"{prefix}Remove {_fmt(names)} from {target.name}?", private=priv)
        resp = self._exec_change(action, "remove", target.entity_id, target.name, tuple((s, st) for _, s, st in matched), "ticked", already_ticked, env, started, uids=tuple(u for u, _, _ in matched), private=priv)
        if dup_notes and resp.changed and resp.kind in ("done", "partial"):
            return replace(resp, spoken=f"{resp.spoken} {' '.join(dup_notes)}")
        return resp

    def _exec_change(
        self, action: Literal["tick", "remove", "clear"], pa: PolicyAction, eid: str, lname: str,
        pairs: Sequence[tuple[str, str]], scope: Literal["ticked", "all"], already: Sequence[str],
        env: ListTurnEnv, started: float, *, uids: Sequence[str] = (), private: bool = False,
    ) -> ListResponse:
        priv = private or env.settings.is_private(eid, lname)
        eff_uids = tuple(uids) if len(uids) == len(pairs) else ("",) * len(pairs)
        ops = [
            (s, {"_op": "todo_update_item", "item": s, **({"uid": u} if u else {}), "status": "completed"} if action == "tick" else {"_op": "todo_remove_item", "item": s, **({"uid": u} if u else {})})
            for (s, _), u in zip(pairs, eff_uids, strict=True)
        ]
        ok, bad, rsn, ref = self._apply(env, pa, eid, lname, ops, started)
        if ref is not None:
            return ref
        if ok:
            ok_set = list(ok)
            kept_pairs: list[tuple[str, str]] = []
            kept_uids: list[str] = []
            for (s, st), u in zip(pairs, eff_uids, strict=True):
                if s in ok_set:
                    ok_set.remove(s)
                    kept_pairs.append((s, st))
                    kept_uids.append(u)
            self.history.put(env.key, ListHistoryEntry(action, eid, lname, tuple(ok), tuple(kept_pairs), uids=tuple(kept_uids)))
        verb = f"Cleared {len(ok)} {'ticked ' if scope == 'ticked' else ''}{'item' if len(ok) == 1 else 'items'} from" if action == "clear" else ("Ticked off" if action == "tick" else "Removed")
        msg = (f"{verb} {lname}." if action == "clear" else f"{verb} {_fmt(ok)} {'on' if action == 'tick' else 'from'} {lname}.") if ok else ""
        if already:
            msg = f"{msg} {_cap(_fmt(already))} {'is' if len(already) == 1 else 'are'} already ticked off on {lname}.".strip()
        return _finish(ok, bad, rsn, msg, "tick off" if action == "tick" else action, private=priv)

    def _ask_clear(self, target: Device, scope: Literal["ticked", "all"], env: ListTurnEnv, store: FormStore, started: float) -> ListResponse:
        priv = env.settings.is_private(target.entity_id, target.name)
        existing, err = self._fetch(env, "todo_get_items", "clear", started, "", target)
        if err is not None or existing is None:
            return replace(err, private=priv) if err is not None else ListResponse("failed", f"I couldn't check {target.name}.", private=priv)
        triples = tuple((_uid(it), s, str(it.get("status", "needs_action"))) for it in existing if (s := str(it.get("summary", "")).strip()) and (scope == "all" or str(it.get("status", "")).lower() == "completed"))
        if not triples:
            return ListResponse("done", f"{target.name} is empty." if scope == "all" else f"There are no ticked items on {target.name}.", private=priv)
        uids = tuple(u for u, _, _ in triples)
        items = tuple(s for _, s, _ in triples)
        pairs = tuple((s, st) for _, s, st in triples)
        store.put(env.key, OpenForm("lists", {"action": "confirm_clear", "scope": scope, "list_entity_id": target.entity_id, "list_name": target.name, "items": items, "uids": uids, "prior_statuses": pairs}, "confirm", private=priv))
        n = len(triples)
        return ListResponse("ask", f"Clear {f'all {n} items' if scope == 'all' and n > 1 else (f'{n} ticked ' + ('item' if n == 1 else 'items') if scope == 'ticked' else '1 item')} from {target.name}?", private=priv)

    def _do_undo(self, env: ListTurnEnv, entry: ListHistoryEntry, started: float) -> ListResponse:
        priv = env.settings.is_private(entry.list_entity_id, entry.list_name)
        eff_uids = entry.uids if len(entry.uids) == len(entry.items) else ("",) * len(entry.items)
        if entry.action in ("add", "tick"):
            pl = {"_op": "todo_remove_item"} if entry.action == "add" else {"_op": "todo_update_item", "status": "needs_action"}
            ops = [(it, {**pl, "item": it, **({"uid": u} if u else {})}) for it, u in zip(entry.items, eff_uids, strict=True)]
            ok, bad, rsn, ref = self._apply(env, "undo", entry.list_entity_id, entry.list_name, ops, started)
            ok_msg = f"Undid that: {'removed' if entry.action == 'add' else 'unticked'} {_fmt(ok)} {'from' if entry.action == 'add' else 'on'} {entry.list_name}." if ok else ""
        else:
            ok, bad, rsn, ref = [], [], "", None
            target = Device(entry.list_name, "todo", entry.list_entity_id)
            for it, prev in entry.prior_statuses or tuple((x, "needs_action") for x in entry.items):
                need_tick = prev.lower() == "completed"
                before_uids: set[str] = set()
                if need_tick:
                    cur, _err = self._fetch(env, "todo_get_items", "undo", started, "", target)
                    before_uids = {_uid(x) for x in (cur or ()) if _uid(x)}
                s_ok, s_bad, s_rsn, ref = self._apply(env, "undo", entry.list_entity_id, entry.list_name, [(it, {"_op": "todo_add_item", "item": it})], started)
                if ref is not None:
                    return ref
                if not s_ok:
                    bad.extend(s_bad)
                    rsn = rsn or s_rsn
                    continue
                if need_tick:
                    new_uids, _reread_ok, _saw_uid = self._resolve_new_uids(env, target, "undo", [it], before_uids, started)
                    uid_opt = {"uid": new_uids[0]} if new_uids and new_uids[0] else {}
                    t_ok, t_bad, t_rsn, ref = self._apply(env, "undo", entry.list_entity_id, entry.list_name, [(it, {"_op": "todo_update_item", "item": it, **uid_opt, "status": "completed"})], started)
                    if ref is not None:
                        return ref
                    if not t_ok:
                        bad.extend(t_bad)
                        rsn = rsn or t_rsn
                        continue
                ok.append(it)
            ok_msg = f"Undid that: put {_fmt(ok)} back on {entry.list_name}." if ok else ""
        if ref is not None:
            return ref
        self.history.clear(env.key)
        return _finish(ok, bad, rsn, ok_msg, "undo", private=priv)

    def _do_correct_split(self, mode: Literal["one", "two"], entry: ListHistoryEntry, env: ListTurnEnv, started: float) -> ListResponse | None:
        if entry.action != "add":
            return None
        priv = env.settings.is_private(entry.list_entity_id, entry.list_name)
        if mode == "one" and len(entry.items) >= 2:
            new_items = (entry.raw_phrase if entry.raw_phrase and re.search(r"\band\b", entry.raw_phrase, re.I) else " and ".join(entry.items),)
        elif mode == "two" and len(entry.items) == 1 and len(parts := tuple(p.strip() for p in re.split(r"\s+\band\b\s+", entry.items[0], flags=re.I) if p.strip())) >= 2:
            new_items = parts
        else:
            return None
        eff_uids = entry.uids if len(entry.uids) == len(entry.items) else ("",) * len(entry.items)
        target = Device(entry.list_name, "todo", entry.list_entity_id)
        cur, _err = self._fetch(env, "todo_get_items", "undo", started, "", target)
        before_uids = {_uid(x) for x in (cur or ()) if _uid(x)}
        has_uids = bool(before_uids) or any(eff_uids)
        rm_ok, rm_bad, rsn, ref = self._apply(env, "undo", entry.list_entity_id, entry.list_name, [(it, {"_op": "todo_remove_item", "item": it, **({"uid": u} if u else {})}) for it, u in zip(entry.items, eff_uids, strict=True)], started)
        if ref is not None:
            return ref
        if rm_bad:
            return ListResponse("failed", f"I couldn't fix that: couldn't remove {_fmt(rm_bad)}" + (f" ({rsn})." if rsn else "."), changed=bool(rm_ok), private=priv)
        before_uids -= set(eff_uids)
        ad_ok, ad_bad, rsn2, ref2 = self._apply(env, "add", entry.list_entity_id, entry.list_name, [(it, {"_op": "todo_add_item", "item": it}) for it in new_items], started)
        if ref2 is not None:
            return ref2
        if ad_ok:
            new_uids, reread_ok, saw_uid = self._resolve_new_uids(env, target, "add", ad_ok, before_uids, started) if has_uids else ((), True, False)
            if reread_ok and ((not has_uids and not saw_uid) or (new_uids and all(new_uids))):
                self.history.put(env.key, ListHistoryEntry("add", entry.list_entity_id, entry.list_name, tuple(ad_ok), raw_phrase=entry.raw_phrase or " and ".join(ad_ok), uids=new_uids))
            else:
                self.history.clear(env.key)
        return _finish(ad_ok, ad_bad, rsn2, f"Fixed: put {'one item, ' + ad_ok[0] if mode == 'one' else 'two items, ' + _fmt(ad_ok)} on {entry.list_name}." if ad_ok else "", "add", private=priv)

    def execute_parsed(self, parsed: ParsedListTurn, env: ListTurnEnv, *, store: FormStore | None = None, handons: HandOnCounter | None = None) -> ListResponse:
        """Single validation and execution gate shared by both the plain parser and the chat-model tool."""
        s = store or self.form_store
        before = self._recall(env.key, s)
        resp = self._execute(parsed, env, s, handons or self.handons)
        if resp.kind != "handon":
            self._stamp(env.key, s, before)
        return resp

    def _recall(self, key: FormKey, store: FormStore) -> ListHistoryEntry | None:
        self.history.expire(key, store.changes(key))
        return self.history.get(key)

    def _stamp(self, key: FormKey, store: FormStore, before: ListHistoryEntry | None) -> None:
        made = self.history.get(key) is not before
        self.history.mark(key, turn=store.turns(key), changes=store.changes(key) if made else None)

    def _execute(self, parsed: ParsedListTurn, env: ListTurnEnv, s: FormStore, h: HandOnCounter) -> ListResponse:
        started = time.perf_counter()
        if parsed.action == "undo":
            if (entry := self.history.get(env.key)) is not None:
                return self._do_undo(env, entry, started)
            h.record("lists", "no_recent_list_turn")
            return ListResponse("handon", handon_reason="no_recent_list_turn")
        if parsed.action in _CANNOT:
            return ListResponse("done", _CANNOT[parsed.action])
        pa: PolicyAction = "read" if parsed.action in ("read", "check", "names") else ("remove" if parsed.action in ("tick", "remove") else cast(PolicyAction, parsed.action))
        if not env.policy(ListAccessFacts(env.profile, env.lowered, env.guest, env.perhaps_the_tv, pa)).allowed:
            return ListResponse("refused", _refusal(pa, env.profile))
        if env.shared_room and parsed.list_name and env.settings.matches_private_name(parsed.list_name):
            return ListResponse("refused", "I can't use a private list in a shared room.")
        if (resolved := self._resolve_ambiguous(parsed, env)) is None:
            h.record("lists", "ambiguous_items")
            return ListResponse("handon", handon_reason="ambiguous_items")
        parsed = resolved
        if parsed.action in ("add", "check", "tick", "remove"):
            if parsed.from_model and any(is_pronoun_item(it) for it in parsed.items):
                parsed = replace(parsed, items=())
            if not parsed.items:
                return ListResponse("ask", {"add": "What would you like to add?", "check": "Which item would you like me to check?", "tick": "Which item would you like to tick off?", "remove": "Which item would you like to remove?"}[parsed.action])
            if parsed.from_model and (bad := [it for it in parsed.items if not _in_utt(it, parsed.raw)]):
                return ListResponse("ask", f"I didn't hear {_fmt(bad)} in what you said — what item did you mean?")
        desc = f"{'add' if parsed.action == 'add' else ('tick off' if parsed.action == 'tick' else 'remove')} {_fmt(parsed.items)}" if parsed.action in ("add", "tick", "remove") and parsed.items else ""
        all_lists, err = self._fetch(env, "todo_lists", pa, started, desc)
        if err is not None or all_lists is None:
            return err or ListResponse("failed", "I couldn't check your lists.")
        if parsed.action == "names":
            vis_devs = [d for d in all_lists if not (env.shared_room and env.settings.is_private(d.entity_id, d.name))]
            vis = [d.name for d in vis_devs]
            priv = any(env.settings.is_private(d.entity_id, d.name) for d in vis_devs)
            return ListResponse("done", "There are no lists available. Lists are made in Home Assistant." if not vis else (f"Your only list is {vis[0]}." if len(vis) == 1 else f"Your lists are {_fmt(vis)}."), private=priv)
        target, resp = self._resolve_list(parsed, env, all_lists, s)
        if resp is not None or target is None:
            return resp or ListResponse("failed", "I couldn't tell which list you meant.")
        if parsed.action == "add":
            return self._do_add(target, parsed.items, parsed.raw_phrase, env, started)
        if parsed.action == "read":
            return self._do_read(target, env, s, started)
        if parsed.action == "check":
            return self._do_check(target, parsed.items, env, started)
        if parsed.action in ("tick", "remove"):
            return self._do_tick_or_remove(parsed.action, target, parsed.items, env, s, started)
        if parsed.action == "clear":
            return self._ask_clear(target, parsed.scope, env, s, started)
        h.record("lists", "unknown_action")
        return ListResponse("handon", handon_reason="unknown_action")

    def handle_open(self, text: str, env: ListTurnEnv, *, store: FormStore | None = None, handons: HandOnCounter | None = None) -> ListResponse | None:
        s = store or self.form_store
        before = self._recall(env.key, s)
        resp = self._answer_open(text, env, s, handons or self.handons)
        if resp is not None and resp.kind != "handon":
            self._stamp(env.key, s, before)
        return resp

    def _answer_open(self, text: str, env: ListTurnEnv, s: FormStore, h: HandOnCounter) -> ListResponse | None:
        if (ex := s.get(env.key)) is None or ex.form_name != "lists":
            return None
        started, eid, name = time.perf_counter(), str(ex.values.get("list_entity_id") or ""), str(ex.values.get("list_name") or "the list")
        priv = bool(ex.private or env.settings.is_private(eid, name))
        if WAIT_ONLY_RE.match(text):  # no answer and no refusal: the question stays, its time starts again
            s.put(env.key, ex)
            return ListResponse("ask", "Okay.", private=priv)
        if ex.asked_field == "continue":
            if (ans := parse_yes_no_answer(text, mode="continue")) is None:
                s.clear(env.key)
                return None
            if ans == "no":
                s.clear(env.key)
                return ListResponse("done", "Okay.", private=priv)
            allowed = env.policy(ListAccessFacts(env.profile, env.lowered, env.guest, env.perhaps_the_tv, "read")).allowed
            if not allowed or (env.shared_room and priv):
                s.clear(env.key)
                return ListResponse("refused", _refusal("read", env.profile) if not allowed else "I can't use a private list in a shared room.")
            rem = tuple(str(x) for x in (ex.values.get("items") or ()))
            batch, rest = rem[:LIST_PAGE_SIZE], rem[LIST_PAGE_SIZE:]
            if not batch or not rest:
                s.clear(env.key)
                return ListResponse("done", f"That's everything on {name}." if not batch else f"Next on {name}: {_fmt(batch)}.", private=priv)
            s.put(env.key, ex.with_changes({"items": rest}, asked_field="continue", private=priv))
            return ListResponse("ask", f"Next on {name}: {_fmt(batch)}, and {len(rest)} more, go on?", private=priv)
        if ex.asked_field == "confirm":
            ans = parse_yes_no_answer(text, mode="confirm")
            s.clear(env.key)
            if ans is None:
                return None
            if env.shared_room and priv:
                return ListResponse("refused", "I can't use a private list in a shared room.")
            items = tuple(str(x) for x in (ex.values.get("items") or ()))
            if ans == "yes" and env.unsure_voice is not None:
                ask_again, give_up = env.unsure_voice
                if ex.values.get("asked_voice"):
                    return ListResponse("refused", give_up, private=priv)
                s.put(env.key, ex.with_changes({"asked_voice": True}))  # the same question stays open once more
                return ListResponse("ask", ask_again, private=priv)
            uids = tuple(str(x) for x in (ex.values.get("uids") or ()))
            pairs = tuple((str(a), str(b)) for a, b in (ex.values.get("prior_statuses") or ())) or tuple((it, "needs_action") for it in items)
            is_rm = ex.values.get("action") == "confirm_remove"
            scope: Literal["ticked", "all"] = "all" if ex.values.get("scope") == "all" else "ticked"
            if ans == "no":
                return ListResponse("done", f"Okay, I left {_fmt(items)} on {name}." if is_rm else f"Okay, I left {'everything' if scope == 'all' else 'the ticked items'} on {name}.", private=priv)
            pa: PolicyAction = "remove" if is_rm else "clear"
            current, err = self._fetch(env, "todo_get_items", pa, started, "", Device(name, "todo", eid))
            if err is not None or current is None:
                return replace(err, private=priv) if err is not None else ListResponse("failed", f"I couldn't check {name}.", private=priv)
            if not self._snapshot_matches(pairs, uids, current, ticked_only=(not is_rm and scope == "ticked")):
                return ListResponse("done", f"{name} changed since I asked, so I didn't {'remove' if is_rm else 'clear'} anything.", private=priv)
            return self._exec_change("remove" if is_rm else "clear", pa, eid, name, pairs, scope, (), env, started, uids=uids, private=priv)
        if ex.asked_field == "list" and not is_full_list_request(text):
            opts = ex.options.get("list", {})
            if (picked := parse_list_choice_answer(text, tuple(opts.items()))) is None:
                s.clear(env.key)
                return None
            s.clear(env.key)
            if picked == "cancel":
                return ListResponse("done", "Okay.")
            action, lname = str(ex.values.get("action") or ""), opts.get(picked, "")
            if not action or not lname:
                h.record("lists", "stale_form")
                return ListResponse("handon", handon_reason="stale_form")
            if env.shared_room and (ex.private or env.settings.is_private(picked, lname)):
                return ListResponse("refused", "I can't use a private list in a shared room.")
            return self.execute_parsed(ParsedListTurn(cast(Any, action), tuple(str(x) for x in (ex.values.get("items") or ())), lname, str(ex.values.get("raw") or text), False, "all" if ex.values.get("scope") == "all" else "ticked", (), str(ex.values.get("raw_phrase") or "")), env, store=s, handons=h)
        s.clear(env.key)
        return None

    @staticmethod
    def _snapshot_matches(
        pairs: Sequence[tuple[str, str]], uids: Sequence[str], current: Sequence[Mapping[str, Any]], *, ticked_only: bool,
    ) -> bool:
        eff_uids = tuple(uids) if len(uids) == len(pairs) else ("",) * len(pairs)
        by_uid = {_uid(it): it for it in current if _uid(it)}
        unmatched = list(current)
        for (summary, status), uid in zip(pairs, eff_uids, strict=True):
            want_name, want_status = norm_list_text(summary), status.lower()
            if uid:
                live = by_uid.get(uid)
            else:
                live = next((it for it in unmatched if norm_list_text(str(it.get("summary", ""))) == want_name and str(it.get("status", "needs_action")).lower() == want_status), None)
                if live is not None:
                    unmatched.remove(live)
            if live is None:
                return False
            live_status = str(live.get("status", "needs_action")).lower()
            if norm_list_text(str(live.get("summary", ""))) != want_name or live_status != want_status:
                return False
            if ticked_only and live_status != "completed":
                return False
        return True

    def handle(self, text: str, env: ListTurnEnv, *, store: FormStore | None = None, handons: HandOnCounter | None = None) -> ListResponse:
        s, h = store or self.form_store, handons or self.handons
        if (reply := self.handle_open(text, env, store=s, handons=h)) is not None:
            return reply
        entry = self._recall(env.key, s)
        if (corr := parse_split_correction(text)) is not None and entry is not None and self.history.just_said(env.key, s.turns(env.key)) and (fixed := self._do_correct_split(corr, entry, env, time.perf_counter())) is not None:
            self._stamp(env.key, s, entry)
            return fixed
        with self._known_lock:
            known = list(self._known_names)
        if env.settings.default and not (env.shared_room and env.settings.matches_private_name(env.settings.default)):
            known.append(env.settings.default)
        parsed = parse_list_turn(text, known_list_names=known, private_list_names=tuple(env.settings.private), keep_together=env.settings.keep_together)
        if isinstance(parsed, HandOn):
            h.record("lists", parsed.reason)
            return ListResponse("handon", handon_reason=parsed.reason)
        return self.execute_parsed(parsed, env, store=s, handons=h)


def _env_from_call(call: FormTurnCall, ds: ListSettings) -> ListTurnEnv:
    ex, raw = call.ctx.extra, call.ctx.extra.get("skill_settings")
    settings = raw if isinstance(raw, ListSettings) else (parse_list_settings(raw) if isinstance(raw, Mapping) and raw else ds)
    rem = ex.get("remaining_s")
    return ListTurnEnv(
        call.ctx.key, lambda a: r if isinstance(r := call.dispatch(a), SkillResult) else SkillResult(SkillStatus.OK, value=r),
        settings, str(ex.get("profile") or "adult"), bool(ex.get("lowered", False)), bool(ex.get("guest", False)),
        bool(ex.get("perhaps_the_tv", False)), bool(ex.get("shared_room", False)),
        lambda f: _call_policy(ex.get("policy"), f), float(rem) if isinstance(rem, (int, float)) and not isinstance(rem, bool) else None, call.decision_client, ex.get("unsure_voice"),
    )


def make_list_form(handler: ListSkill | None = None, *, settings: ListSettings | None = None) -> Form:
    ds, active = settings or ListSettings(), handler or ListSkill(default_settings=settings or ListSettings())

    def _run_turn(call: FormTurnCall) -> FormTurnOutcome | None:
        env = _env_from_call(call, ds)
        resp = active.handle_open(call.text, env, store=call.store, handons=call.handons) if call.open_only else active.handle(call.text, env, store=call.store, handons=call.handons)
        if resp is None:
            return None
        if resp.kind == "handon":
            return HandOn(resp.handon_reason or "unfilled")
        if resp.kind == "ask":
            return Ask(question=resp.spoken, form=call.store.get(call.ctx.key) or OpenForm(form_name="lists", values={}))
        fail = resp.kind in ("failed", "partial", "refused")
        return Executed(spoken=resp.spoken, changed=resp.changed, failed=fail, must_hear=fail, private=resp.private)

    return Form("lists", _LIST_FIELDS, False, run_turn=_run_turn, is_full_request=is_full_list_request, stop_closes=True, clear_on_other_turn=True)


def speak_lists_skill_result(result: SkillResult) -> str:
    return result.value.strip() if result.status is SkillStatus.OK and isinstance(result.value, str) and result.value.strip() else speak_tool_result(result)


def make_lists_skill(handler: ListSkill | None = None, *, form: Form | None = None, settings: ListSettings | None = None) -> Skill:
    ds = settings or ListSettings()
    active = handler or ListSkill(default_settings=ds)
    return Skill(
        name="lists", title="Lists",
        description="Manage household shopping and to-do lists: add, read, check, tick off, remove, clear ticked or all items, or name lists. Copy each item as said and omit list when unnamed.",
        examples=("add {item} to the shopping list", "what is on the shopping list", "is {item} on the shopping list", "take {item} off the shopping list", "tick off {item} on the shopping list", "clear the shopping list", "what lists do we have"),
        read_args=lambda _t: None, run=lambda args, ctx: _dispatch_todo_op(args, ctx, handler=active), speak=speak_lists_skill_result, cap=Cap.LOCAL_ANSWER,
        parameters=_LIST_PARAMETERS, changes=True, egress=False, allow_private=True, allow_guest=False, allow_child=True,
        form=form or make_list_form(active, settings=ds), retry_on_miss=False, kinds=("shopping list", "to-do list", "list"), may_be_private=True, direct_reply=True, llm=SkillLlm.SOMETIMES, decision_model=True,
        limits=(
            PolicyLimit(lambda who: decide_list_access(ListAccessFacts(who.profile, False, who.guest, False, "read")).allowed),
            PolicyLimit(lambda who: decide_list_access(ListAccessFacts(who.profile, False, who.guest, False, "remove")).allowed, "only to read, add, and undo"),
        ),
    )


_DEFAULT_LIST_HANDLER = ListSkill()
LIST_FORM = make_list_form(_DEFAULT_LIST_HANDLER)
LISTS_SKILL = make_lists_skill(_DEFAULT_LIST_HANDLER, form=LIST_FORM)
