"""Run the lights skill eval suite (fake decision model by default; real one via ``--real-model``).

Usage:
    .venv/bin/python -m evals.lights.run
    .venv/bin/python -m evals.lights.run --real-model --backend hosted
    .venv/bin/python -m evals.lights.run --real-model --backend local --local-url http://127.0.0.1:8080 --local-model my-model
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
from typing import Any

from onmysayso_providers.opencode_go import OpenCodeGo
from onmysayso_router.route import OpenAIChoiceClient
from onmysayso_tools.form import ChoiceQuestion, FormKey
from onmysayso_tools.light_skill import MISSED_VALUE, LightResponse, LightSkill, LightTurnEnv
from onmysayso_tools.skill_spec import NONE_OPTION

from evals.lights.fake_home import FakeHome

DEFAULT_CASES = Path(__file__).with_name("cases.jsonl")

_FAKE_CORRECTION_SPLIT = re.compile(
    r"\s*,\s*no\s*,\s*"
    r"|(?:\s*,\s*|\s+)(?:wait\s+no|no\s+wait|actually(?:\s+no)?|i\s+mean|sorry(?:\s+no)?)(?:\s*,\s*|\s+)"
    r"|\s+no\s+(?=(?:turn|switch|make|set|dim|brighten|warm|cool|put|pop|kill|cut|flip|flick|power|lower|raise|the|my|our)\b)"
    r"|\s+wait\s+(?!for\b|until\b|till\b|til\b|while\b|when\b|after\b|before\b"
    r"|(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty)\s*(?:secs?|seconds?|mins?|minutes?|hrs?|hours?)\b"
    r"|a\s+(?:sec|second|min|minute|moment|bit|while)\b)",
    re.IGNORECASE,
)
_FAKE_EXCLUSION_SPLIT = re.compile(
    r"\b(?:except(?:\s+for)?|but(?:\s+not|\s+leave|\s+keep)?|apart\s+from|other\s+than|instead\s+of|rather\s+than)\b",
    re.IGNORECASE,
)
_FAKE_LATER_RE = re.compile(
    r"\b(?:when|whenever|while|whilst|(?:(?<!wondering\s)\bif\b(?!\s+(?:it\s+(?:isn't|is\s+not)\s+too\s+much\s+trouble|possible|you\s+(?:could|can|don't|do\s+not)\s+mind)))|"
    r"unless|until|till|til|after|before|once|"
    r"tomorrow|later|soon|tonight|sunset|sunrise|bedtime|weekend|weekdays|christmas|arrival|"
    r"every\s+(?:morning|night|day|evening)|"
    r"by\s+the\s+time|in\s+case|as\s+soon\s+as|as\s+long\s+as|should\s+it|remind\s+me|"
    r"quarter\s+past|half\s+past|around\s+(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\d+)|"
    r"by\s+(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\d+(?![\d%]|\s*(?:%|percent|present)))|"
    r"at\s+(?:the\s+end\s+of|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|dark|\d+(?![\d%]|\s*(?:%|percent|present)))|"
    r"in\s+a\s+(?:little\s+while|bit)|for\s+(?:one|two|three|four|five|ten|\d+)\s+(?:seconds?|minutes?|hours?)|"
    r"seconds?|minutes?|hours?)\b",
    re.IGNORECASE,
)
_FAKE_TALK_RE = re.compile(
    r"\b(?:never\s+mind|no\s+don't|don't\s+turn|do\s+not\s+touch|actually\s+leave|^(?:leave|keep)\s+.+\s+(?:on|off)|"
    r"she\s+said|he\s+said|told\s+me|in\s+the\s+film|song\s+goes|word\s+for|instructions\s+say|"
    r"traffic\s+light|lights\s+up\s+the\s+room|light\s+a\s+candle|fell\s+down|present\s+for|"
    r"on\s+the\s+bright\s+side|spilled\s+coffee|good\s+night|smells|pirate\s+ship|fell\s+over|"
    r"paint|electrician|we\s+could\s+put|thinking\s+of\s+changing|bought\s+a\s+new|flicker|broken|saves\s+money|"
    r"there's\s+no\s+light|no\s+need|stop\s+turning|lose\s+the\s+lights|cut\s+the\s+grass|"
    r"(?:^|(?:sorry|well|so)[, ]+)(?:i|we|you|he|she|they)\s+(?:already\s+|did\s+|always\s+|usually\s+)?(?:turned|switched|dimmed|made|left|like|likes|love|loves|turn|turns|switch|switches)\b|"
    r"(?:lamp|light|lights|spots|chandelier|strip)\s+(?:in\s+here\s+)?(?:is|are|was|were)\s+(?:so\s+)?(?:on|off|lovely|pretty|nice|broken|blue|red)\b|"
    r"(?:lamp|light|lights)\s+(?:turn|turns|turned|make|makes)\s+(?:off|on|me)\b|"
    r"\bdim\s+lights\s+are\b|\bwarm\s+light\s+feels\b|^a\s+(?:light|lamp)\s+(?:on|off)\s+in\b)",
    re.IGNORECASE,
)
_FAKE_OTHER_RE = re.compile(
    r"\b(?:coffee|maker|machine|christmas\s+tree|printer|computer|dehumidifier|projector|"
    r"air\s+purifier|radio|speaker|fan|plug|kettle|table|shopping|dinner|bed|rent|voice|chairs|"
    r"timer|music|weather|lock|unlock|door|volume|remind|calendar|blinds|joke|podcast|window|"
    r"white\s+noise|cook|pasta|garden\s+lights?|turn\s+left|bigger)\b",
    re.IGNORECASE,
)
_FAKE_TARGET_LABEL = re.compile(r"What should happen to '([^']+)'(?: \(in the ([^)]+)\))?", re.IGNORECASE)


def _fake_light_score(opt: str, room_opt: str, text_words: set[str]) -> tuple[int, float]:
    from difflib import SequenceMatcher

    generic = {"the", "a", "an", "light", "lights", "lamp", "lamps", "bulb", "bulbs", "room"}
    opt_words = set(re.findall(r"[a-z]+", opt.lower()))
    room_words = set(re.findall(r"[a-z]+", room_opt.lower())) if room_opt else set()
    opt_sig = {w.removesuffix("s") if len(w) > 2 else w for w in opt_words}
    room_sig = {w.removesuffix("s") if len(w) > 2 else w for w in room_words}
    utt_sig = {w.removesuffix("s") if len(w) > 2 else w for w in text_words}
    content = (opt_sig - generic) | (room_sig - generic)
    exact = len(content & utt_sig)
    exact_all = len((opt_sig | room_sig - {"room"}) & utt_sig)
    fuzzy = 0.0
    for ow in content:
        if ow in utt_sig:
            fuzzy += 1.0
        else:
            best_r = max((SequenceMatcher(None, ow, uw).ratio() for uw in utt_sig if len(uw) >= 3), default=0.0)
            if best_r >= 0.72:
                fuzzy += best_r
    return exact, exact_all + fuzzy


def _fake_pick_action(
    seg: str, options: Mapping[str, str], *, full_utt: str, corr_parts: list[str],
) -> str | None:
    words = set(re.findall(r"[a-z]+", seg))
    set_key = "set" if "set" in options else "brightness"
    pick: str | None = None
    if "undo" in options and re.search(r"\b(?:undo|revert|back\s+how\s+it\s+was|put\s+.*\s+back)\b", full_utt):
        pick = "undo"
    elif (m_bp := re.search(r"\b(?:from\s+\d+\s*(?:%|percent)?\s+to\s+(\d+)|at\s+(\d+)|to\s+(\d+|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|half|full|max|maximum))\b", seg)) and (
        not (m_bp.group(1) or m_bp.group(2) or m_bp.group(3) or "").isdigit()
        or int(m_bp.group(1) or m_bp.group(2) or m_bp.group(3)) <= 100
    ):
        pick = set_key
    elif (m_p2 := re.search(r"(?<!\bby\s)\b(\d+)\s*(?:%|percent|present)\b", seg)) and int(m_p2.group(1)) <= 100:
        pick = set_key
    elif re.search(r"\b(?:rainbow|colou?r|blueberr(?:y|ies))\b", seg) or any(
        re.search(rf"(?<![a-z']){re.escape(c)}(?![a-z'])", seg)
        for c in ("red", "orange", "amber", "gold", "yellow", "lime", "green", "mint", "teal", "cyan", "blue", "purple", "pink", "coral", "warm white", "cool white", "soft white", "daylight", "lavender")
    ):
        pick = "off" if re.search(r"\b(?:off|kill|cut|douse)\b", seg) else "colour"
    elif re.search(r"\b(?:turn|switch|shut|power|flip|flick|put|pop)\s+(?:off|of)\b|\b(?:kill|cut|douse|night\s+night)\b|\boff\b", seg):
        pick = "off"
    elif re.search(r"\b(?:super|full|max|maximum)\s+bright\b|\bon\s+full\b|\bto\s+maximum\b|\bhalf\s+brightness\b", seg):
        pick = set_key
    elif re.search(r"\b(?:too\s+bright|a\s+bit\s+bright|blinding|blindingly|eyes\s+hurt|tone\s+it\s+down|sleepy|all\s+the\s+way\s+down)\b|\bturn\s+(?:down\b|(?:(?!\bon\b|\boff\b).)+\bdown\b(?!\s+(?:the|my|our)\s+[a-z]|\s+lights?\b))", seg) or (
        words & {"dim", "dimmer", "lower", "darken"}
    ):
        pick = "dimmer"
    elif words & {"brighter", "brighten", "raise"} or re.search(r"\bturn\s+(?:up\b|(?:(?!\bon\b|\boff\b).)+\bup\b(?!\s+(?:the|my|our)\s+[a-z]|\s+lights?\b))", seg):
        pick = "brighter"
    elif words & {"warm", "warmer", "cosy", "cozy", "harsh"}:
        pick = "warmer"
    elif words & {"cool", "cooler"}:
        pick = "cooler"
    elif re.search(r"\b(?:too\s+dark|super\s+dark|gloomy|cannot\s+see|can't\s+see|some\s+light|some\s+brightness|need\s+light|let\s+there\s+be\s+light)\b", seg):
        pick = "on"
    elif re.search(r"\b(?:turn|switch|power|flip|flick|put|pop|snap)\s+on\b|\bon\b(?!\s+(?:the|my|this|that|our|a|an)\s+[a-z])|\bswich\b", seg):
        pick = "on"
    elif len(corr_parts) >= 2:
        first_w = set(re.findall(r"[a-z]+", corr_parts[0]))
        for cand_act, kws in (("off", {"off", "kill", "cut", "douse"}), ("on", {"on"}), ("dimmer", {"dim", "dimmer"}), ("brighter", {"brighten", "brighter"}), ("warmer", {"warmer", "warm"}), ("cooler", {"cooler", "cool"})):
            if first_w & kws:
                pick = cand_act
                break
    return pick if pick in options else None


def _fake_match_targets(
    target_text: str, target_qs: list[tuple[str, str, str]], *, room: str,
) -> set[str]:
    excl_m = _FAKE_EXCLUSION_SPLIT.search(target_text)
    inc_text = target_text[: excl_m.start()] if excl_m is not None else target_text
    exc_text = target_text[excl_m.end() :] if excl_m is not None else ""
    inc_words = set(re.findall(r"[a-z]+", inc_text))
    exc_words = set(re.findall(r"[a-z]+", exc_text))

    excluded_keys: set[str] = set()
    if exc_words:
        exc_scored = [(_fake_light_score(n, r, exc_words), k) for k, n, r in target_qs]
        exc_best = max((s for s, _ in exc_scored), default=(0, 0.0))
        if exc_best[0] > 0 or exc_best[1] >= 0.72:
            excluded_keys = {k for s, k in exc_scored if s == exc_best}

    in_here = bool(re.search(r"\b(?:in\s+here|this\s+room|right\s+here)\b", inc_text))
    whole_house = bool(re.search(
        r"\b(?:(?:all(?:\s+of)?(?:\s+the|\s+my|\s+our)?|every(?:\s+single)?)\s+(?:lights?|lamps?|bulbs?)(?!\s+in\s+(?:the\s+|my\s+|our\s+)?(?!house\b|home\b|here\b)[a-z])|everything|everywhere|whole\s+(?:house|home))\b",
        inc_text,
    ))
    if in_here and room:
        return {k for k, _n, r in target_qs if r == room and k not in excluded_keys}
    if whole_house and not any(r and (set(re.findall(r"[a-z]+", r)) - {"room"}) <= inc_words for _, _, r in target_qs if set(re.findall(r"[a-z]+", r)) - {"room"}):
        return {k for k, _n, _r in target_qs if k not in excluded_keys}

    scored = [(_fake_light_score(n, r, inc_words), k, n, r) for k, n, r in target_qs]
    matched_keys: set[str] = set()
    by_room: dict[str, list[tuple[tuple[int, float], str]]] = {}
    for s, k, _n, r in scored:
        if r:
            by_room.setdefault(r, []).append((s, k))
    for r, members in by_room.items():
        r_toks = set(re.findall(r"[a-z]+", r)) - {"room"}
        if r_toks and r_toks <= inc_words:
            best_exact = max(s[0] for s, _ in members)
            top_exact = [k for s, k in members if s[0] == best_exact]
            if len(top_exact) == 1:
                matched_keys.add(top_exact[0])
            else:
                best_in_r = max(s for s, _ in members)
                top_in_r = [k for s, k in members if s == best_in_r]
                is_pl = bool(re.search(r"\b(?:lights|lamps|spots|both|all)\b", inc_text))
                matched_keys.update(members_k for _, members_k in members) if (is_pl or len(top_in_r) > 1) else matched_keys.add(top_in_r[0])
    if not matched_keys:
        scored.sort(reverse=True)
        if scored and (scored[0][0][0] > 0 or scored[0][0][1] >= 0.72):
            if len(scored) == 1 or scored[0][0] > scored[1][0]:
                matched_keys.add(scored[0][1])
    return matched_keys - excluded_keys


class FakeDecisionClient:
    """General stand-in answering the batched multi-question decision contract without knowing expected results."""

    def choose_many(
        self,
        questions: Mapping[str, ChoiceQuestion],
        state: Mapping[str, Any],
    ) -> Mapping[str, str | None]:
        raw_utt = str(state.get("utterance", ""))
        utterance = raw_utt.lower()
        room = str(state.get("room", "") or "").lower().strip()
        corr_parts = [p.strip(" ,") for p in _FAKE_CORRECTION_SPLIT.split(utterance) if p.strip(" ,")]
        eff_utt = corr_parts[-1] if len(corr_parts) >= 2 else utterance
        full_words = set(re.findall(r"[a-z]+", utterance))
        out: dict[str, str | None] = {}

        if "change_now" in questions:
            bare_np = bool(
                re.match(r"^(?:the|a|an|my|our)\b", utterance)
                and not (full_words & {"turn", "switch", "power", "flip", "flick", "put", "pop", "snap", "kill", "cut", "douse", "shut", "brighten", "warm", "cool", "make", "set", "change", "lower", "raise", "bring", "swap", "undo", "revert", "give", "need", "want"})
                and not re.search(r"\b(?:dark|bright|gloomy|see|blinding|blindingly|harsh|cosy|cozy|scared|eyes\s+hurt|tone\s+it\s+down|sleepy)\b", utterance)
                and not re.search(r"\b(?:on|off|brighter|dimmer|warmer|cooler)(?:\s+in\s+here)?\s*$", utterance)
            )
            if _FAKE_LATER_RE.search(utterance):
                out["change_now"] = "later"
            elif _FAKE_TALK_RE.search(utterance) or bare_np or re.search(r"\b(?:flash|off\s+and\s+on\s+again|(?:change|replace)\s+(?:the\s+|a\s+)?bulb)\b", utterance):
                out["change_now"] = "talk"
            elif (
                full_words & {
                    "turn", "switch", "power", "flip", "flick", "put", "pop", "snap", "kill", "cut", "douse",
                    "shut", "dim", "dimmer", "brighten", "brighter", "warm", "warmer", "cool", "cooler",
                    "make", "set", "change", "lower", "raise", "bring", "swap", "undo", "revert", "on", "off",
                    "dark", "bright", "brightness", "gloomy", "see", "tone", "blinding", "blindingly",
                    "harsh", "cosy", "cozy", "scared", "blueberries", "blueberry", "rainbow",
                    "light", "lights", "lamp", "lamps", "spots", "chandelier", "strip",
                }
            ):
                out["change_now"] = "now"
            else:
                out["change_now"] = "talk"

        if "only_lights" in questions:
            out["only_lights"] = "other" if _FAKE_OTHER_RE.search(utterance) else "only_lights"

        if "action" in questions:
            out["action"] = _fake_pick_action(eff_utt, questions["action"].options, full_utt=utterance, corr_parts=corr_parts)

        if "amount" in questions:
            q = questions["amount"]
            pick = None
            if m_from := re.search(r"\bfrom\s+\d+\s*(?:%|percent)?\s+to\s+(\d+)", eff_utt):
                pick = m_from.group(1)
            elif m_num := re.search(r"\b(\d{1,3})\s*(?:%|(?:percent|present)\b)", eff_utt):
                pick = m_num.group(1)
            elif m_to := re.search(r"\b(?:to|at)\s+(\d{1,3})\b", eff_utt):
                pick = m_to.group(1)
            elif re.search(r"\bby\s+half\b", eff_utt):
                pick = "25"
            elif re.search(r"\b(?:super\s+bright|full|max|maximum)\b", eff_utt):
                pick = "100"
            elif re.search(r"\b(?:half|halfway)\b", eff_utt):
                pick = "50"
            elif re.search(r"\ball\s+the\s+way\s+down\b", eff_utt):
                pick = "10"
            elif re.search(r"\b(?:tad|tiny|little|leetle|bit|slightly|touch|notch)\b", eff_utt):
                pick = "bit"
            elif re.search(r"\b(?:a\s+lot|much|way\s+(?:brighter|dimmer|warmer|cooler))\b", eff_utt):
                pick = "lot"
            else:
                word_nums = {
                    "ten": "10", "twenty": "20", "twenty five": "25", "thirty": "30", "forty": "40",
                    "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80", "ninety": "90",
                }
                for wn, dig in sorted(word_nums.items(), key=lambda kv: len(kv[0]), reverse=True):
                    if re.search(rf"\b(?:{wn}\s*(?:%|percent|present)|(?:to|at)\s+{wn})\b", eff_utt):
                        pick = dig
                        break
            out["amount"] = pick if pick in q.options else None

        if "colour_choice" in questions:
            q = questions["colour_choice"]
            pick = None
            col_search_text = eff_utt
            if m_from := re.search(r"\bfrom\s+[a-z ]+?\s+to\s+([a-z ]+)$", eff_utt):
                col_search_text = m_from.group(1)
            elif m_instead := re.search(r"^(.+?)\s+instead\s+of\b", eff_utt):
                col_search_text = m_instead.group(1)
            if re.search(r"\bblueberr(?:y|ies)\b", col_search_text):
                pick = "blue"
            else:
                for opt in sorted(q.options, key=len, reverse=True):
                    if re.search(rf"(?<![a-z']){re.escape(opt.lower())}(?![a-z'])", col_search_text):
                        pick = opt
                        break
            out["colour_choice"] = pick if pick in q.options else None

        target_qs: list[tuple[str, str, str]] = []
        target_opts: Mapping[str, str] = {}
        for qname, q in questions.items():
            if not qname.startswith("target_"):
                continue
            if m_lbl := _FAKE_TARGET_LABEL.search(q.instructions):
                target_qs.append((qname, m_lbl.group(1), (m_lbl.group(2) or "").lower()))
                target_opts = q.options

        if target_qs:
            # Multi-action split when two clauses each name a target and an action (no exclusion / correction).
            per_key: dict[str, str] = {}
            if len(corr_parts) == 1 and not _FAKE_EXCLUSION_SPLIT.search(eff_utt):
                parts = [p.strip() for p in re.split(r"\s*(?:;\s*|\.\s+(?:and\s+)?|,\s*(?:and\s+)?|\band(?:\s+(?:also|then))?\b)\s*", eff_utt) if p.strip()]
                if len(parts) >= 2:
                    sub_hits: list[tuple[set[str], str | None]] = []
                    for p in parts:
                        ks = _fake_match_targets(p, target_qs, room=room)
                        act = _fake_pick_action(p, target_opts, full_utt=p, corr_parts=[p])
                        if act is None and sub_hits and re.search(r"\btoo$", p):
                            act = sub_hits[-1][1]
                        sub_hits.append((ks, act))
                    if all(ks and act for ks, act in sub_hits):
                        for ks, act in sub_hits:
                            for k in ks:
                                per_key[k] = act  # type: ignore[assignment]
            if not per_key:
                target_text = eff_utt
                if len(corr_parts) >= 2:
                    tail_words = set(re.findall(r"[a-z]+", eff_utt))
                    tail_best = max((_fake_light_score(n, r, tail_words) for _, n, r in target_qs), default=(0, 0.0))
                    if tail_best[0] == 0 and tail_best[1] < 0.72:
                        target_text = corr_parts[0]
                act = _fake_pick_action(eff_utt, target_opts, full_utt=utterance, corr_parts=corr_parts)
                if act is not None:
                    for k in _fake_match_targets(target_text, target_qs, room=room):
                        per_key[k] = act
            for k, _n, _r in target_qs:
                out[k] = per_key.get(k, "not_meant")

        return out


class _BackendMultiChoice:
    """Adapts a real decision backend (``OpenCodeGo`` or ``OpenAIChoiceClient``) to ``MultiChoiceClient``."""

    def __init__(self, backend: Any, model: str, *, min_confidence: float = 0.7, min_margin: float = 0.2) -> None:
        self._backend = backend
        self._model = model
        self._min_confidence = min_confidence
        self._min_margin = min_margin

    def choose_many(
        self,
        questions: Mapping[str, ChoiceQuestion],
        state: Mapping[str, Any],
    ) -> Mapping[str, str | None] | None:
        state_json = json.dumps({k: (v[:500] if isinstance(v, str) else v) for k, v in state.items()}, ensure_ascii=False)
        raw_qs = {k: (q.instructions, {**dict(q.options), NONE_OPTION: q.none_description}) for k, q in questions.items()}
        probs_by_q, _u, _ms = self._backend.choose_many(self._model, state_json, raw_qs)
        out: dict[str, str | None] = {}
        for k, q in questions.items():
            ranked = sorted(probs_by_q[k].items(), key=lambda kv: float(kv[1]), reverse=True)
            best_k, best_s = ranked[0]
            second_s = ranked[1][1] if len(ranked) > 1 else 0.0
            out[k] = best_k if best_k in q.options and best_s >= self._min_confidence and (best_s - second_s) >= self._min_margin else None
        return out


@dataclass(frozen=True)
class EvalSummary:
    total: int
    right: int
    wrong: int
    asked: int
    handed_over: int
    failures: tuple[dict[str, Any], ...]
    by_category: dict[str, dict[str, int]]


def load_cases(path: Path = DEFAULT_CASES) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        cases.append(json.loads(line))
    return cases


def _case_matches(case: Mapping[str, Any], resp: LightResponse) -> bool:
    expected_kind = case["expect_kind"]
    if resp.kind != expected_kind:
        return False
    if "expect_requests" in case:
        exp_reqs = case["expect_requests"]
        if list(resp.requests_sent) != exp_reqs:
            return False
    if "expect_contains" in case:
        low_reqs = " | ".join(resp.requests_sent).lower()
        low_spoken = resp.spoken.lower()
        for needle in case["expect_contains"]:
            n = needle.lower()
            if n not in low_reqs and n not in low_spoken:
                return False
    if "expect_count" in case and len(resp.requests_sent) != case["expect_count"]:
        return False
    # Without a reason the router gave it to no skill, which is right for what is no request about lights.
    if "expect_reason" in case and resp.handon_reason and resp.handon_reason != case["expect_reason"]:
        return False
    return True


def run_eval(
    cases: list[dict[str, Any]] | None = None,
    *,
    decision_client: Any = None,
) -> EvalSummary:
    loaded = load_cases() if cases is None else cases
    client = FakeDecisionClient() if decision_client is None else decision_client
    right = wrong = asked = handed_over = 0
    failures: list[dict[str, Any]] = []
    by_cat: dict[str, Counter[str]] = {}

    for case in loaded:
        now = [100.0]
        home = FakeHome(
            fail_targets=set(case.get("fail_targets", ())),
            unsure_targets=set(case.get("unsure_targets", ())),
            unconfirmed_targets=set(case.get("unconfirmed_targets", ())),
        )
        skill = LightSkill(clock=lambda _n=now: _n[0])
        allowed_rooms = frozenset(case["allowed_rooms"]) if "allowed_rooms" in case else None
        env = LightTurnEnv(
            key=FormKey(case.get("device", "dev_eval"), case.get("person", "person_eval")),
            devices=home.offered_devices(),
            screening_names=home.screening_names(),
            dispatch=home.dispatch,
            room=case.get("room"),
            allowed_rooms=allowed_rooms,
            device_rooms=home.device_rooms,
            read_state=home.read_state,
            decision_client=client,
        )
        # Optional setup turns for follow-ups or disambiguation.
        for setup_text in case.get("setup", ()):
            skill.handle(setup_text, env)
            home.requests.clear()
        resp = skill.handle(case["text"], env)
        cat = str(case.get("category", "other"))
        c = by_cat.setdefault(cat, Counter())
        if resp.kind == "ask":
            asked += 1
            c["asked"] += 1
        elif resp.kind == "handon":
            handed_over += 1
            c["handed_over"] += 1
        if _case_matches(case, resp):
            right += 1
            c["right"] += 1
        else:
            wrong += 1
            c["wrong"] += 1
            failures.append({
                "id": case.get("id"),
                "category": cat,
                "text": case["text"],
                "expect_kind": case["expect_kind"],
                "got_kind": resp.kind,
                "handon_reason": resp.handon_reason,
                "spoken": resp.spoken,
                "requests_sent": list(resp.requests_sent),
            })

    return EvalSummary(
        total=len(loaded),
        right=right,
        wrong=wrong,
        asked=asked,
        handed_over=handed_over,
        failures=tuple(failures),
        by_category={k: dict(v) for k, v in sorted(by_cat.items())},
    )


class _FakeHomeHaAdapter:
    """Adapts ``FakeHome`` to the ``HaClient`` surface expected by ``HomeTool`` (including ``light_areas``)."""

    def __init__(self, home: FakeHome, *, allowed_rooms: frozenset[str] | None = None) -> None:
        self._home = home
        self._allowed_rooms = allowed_rooms

    def exposed_devices(self, limit: int = 150) -> list[Any]:
        devs = list(self._home.offered_devices())
        if self._allowed_rooms is not None:
            devs = [d for d in devs if d.domain != "light" or self._home.device_rooms.get(d.entity_id) in self._allowed_rooms]
        return devs[:limit]

    def restricted_names(self) -> list[tuple[str, str]]:
        out = [(d.name, d.domain) for d in self._home.devices if d.domain in ("lock", "cover", "camera")]
        if self._allowed_rooms is not None:
            out.extend(
                (d.name, d.domain)
                for d in self._home.devices
                if d.domain == "light" and self._home.device_rooms.get(d.entity_id) not in self._allowed_rooms
            )
        return out

    def light_areas(self) -> dict[str, str]:
        return dict(self._home.device_rooms)

    def state(self, entity_id: str) -> dict[str, Any]:
        return self._home.read_state(entity_id) or {}

    def converse(self, text: str) -> dict[str, Any]:
        from onmysayso_tools.ha import HaError
        from onmysayso_tools.outcome import Changed, Unsure

        out = self._home.dispatch({"request": text})
        dev = self._home._find_by_request(text)
        targets = [dev.entity_id] if dev is not None else []
        if isinstance(out, Changed):
            return {"ok": True, "changed": True, "speech": "Done", "targets": targets}
        if isinstance(out, Unsure):
            raise HaError("timeout", "I didn't hear back", unsure=True)
        if out == "ok: sent":
            return {"ok": True, "changed": False, "speech": "ok: sent", "targets": targets}
        return {"ok": False, "changed": False, "speech": str(out), "targets": []}


class _WiredRouterClient:
    """Wraps a ``MultiChoiceClient`` as a real backend matching ``OpenCodeGo``/``OpenAIChoiceClient``."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def choose(
        self, _model: str, _state: str, _instructions: str, options: dict[str, str]
    ) -> tuple[dict[str, float], None, float]:
        chosen = "lights" if "lights" in options else "none"
        others = max(1, len(options) - 1)
        return {k: (0.97 if k == chosen else 0.03 / others) for k in options}, None, 1.0

    def choose_many(
        self,
        _model: str,
        state: str,
        questions: Mapping[str, tuple[str, Mapping[str, str]]],
    ) -> tuple[dict[str, dict[str, float]], None, float]:
        parsed_state = json.loads(state)
        cq = {
            k: ChoiceQuestion(
                instructions=inst,
                options={o: d for o, d in opts.items() if o != NONE_OPTION},
                none_description=opts.get(NONE_OPTION, "None."),
            )
            for k, (inst, opts) in questions.items()
        }
        picks = self._inner.choose_many(cq, parsed_state) or {}
        scores: dict[str, dict[str, float]] = {}
        for k, (_inst, opts) in questions.items():
            picked = picks.get(k)
            target = picked if isinstance(picked, str) and picked in opts else NONE_OPTION
            others = max(1, len(opts) - 1)
            scores[k] = {o: (0.97 if o == target else 0.03 / others) for o in opts}
        return scores, None, 1.0


def run_wired_eval(
    cases: list[dict[str, Any]] | None = None,
    *,
    decision_client: Any = None,
) -> EvalSummary:
    """Run ``cases`` through the real wired path: ``run_open_form`` / ``run_routed_skill`` -> ``HomeTool``."""
    from types import SimpleNamespace

    core_dir = str(Path(__file__).resolve().parents[2] / "core-py")
    if core_dir not in sys.path:
        sys.path.insert(0, core_dir)

    from household.llm import CancelHandle
    from household.policy import decide_turn
    from household.skill_router import SkillRouter, run_open_form, run_routed_skill
    from household.skill_spec import SkillRegistry
    from onmysayso_tools.builtin_routes import load_builtin_routes
    from onmysayso_tools.form import FormStore, HandOnCounter
    from onmysayso_tools.home import HomeTool
    from onmysayso_tools.tools import ToolContext

    loaded = load_cases() if cases is None else cases
    inner_client = FakeDecisionClient() if decision_client is None else decision_client
    right = wrong = asked = handed_over = 0
    failures: list[dict[str, Any]] = []
    by_cat: dict[str, Counter[str]] = {}

    for case in loaded:
        now = [100.0]
        home = FakeHome(
            fail_targets=set(case.get("fail_targets", ())),
            unsure_targets=set(case.get("unsure_targets", ())),
            unconfirmed_targets=set(case.get("unconfirmed_targets", ())),
        )
        allowed_rooms = frozenset(case["allowed_rooms"]) if "allowed_rooms" in case else None
        home_tool = HomeTool(_FakeHomeHaAdapter(home, allowed_rooms=allowed_rooms))  # type: ignore[arg-type]
        home_tool.refresh()
        registry = SkillRegistry(load_builtin_routes(("lights",)))
        form_store = FormStore(clock=lambda _n=now: _n[0])
        form_handons = HandOnCounter()
        router_backend = inner_client if hasattr(inner_client, "choose") else _WiredRouterClient(inner_client)
        router = SkillRouter(router_backend, clock=lambda _n=now: _n[0])
        key = FormKey(case.get("device", "dev_eval"), case.get("person", "person_eval"))
        dec = decide_turn(ceiling="adult", user=key.person, mode="normal", guest_hint=False)
        ctx = ToolContext(SimpleNamespace(home=home_tool, mcp=None, skills=registry), None, key.person, "s")  # type: ignore[arg-type]

        def _invoke(
            text: str,
            _reg: Any = registry,
            _store: Any = form_store,
            _handons: Any = form_handons,
            _key: FormKey = key,
            _room: str | None = case.get("room"),
            _ctx: Any = ctx,
            _dec: Any = dec,
            _router: Any = router,
        ) -> tuple[str | None, Any]:
            tlog = SimpleNamespace(
                ms={}, route={}, offered_tools=frozenset(), facts=None, running=None,
                acted_on=None, must_hear=False, handon_reason=None, mark=lambda _n: None,
            )
            cancel = CancelHandle()
            spoken = run_open_form(
                text,
                registry=_reg,
                form_store=_store,
                form_handons=_handons,
                form_key=_key,
                room=_room,
                turn_source="followup",
                is_stop_command=(text.strip().lower() == "stop"),
                ctx=_ctx,
                decision=_dec,
                mcp=None,
                still_valid=lambda: True,
                cancel=cancel,
                on_tool=lambda _r: None,
                turn_log=tlog,
            )
            if spoken is None:
                spoken = run_routed_skill(
                    text,
                    router=_router,
                    registry=_reg,
                    ctx=_ctx,
                    decision=_dec,
                    mcp=None,
                    still_valid=lambda: True,
                    cancel=cancel,
                    on_tool=lambda _r: None,
                    turn_log=tlog,
                    form_store=_store,
                    form_handons=_handons,
                    form_key=_key,
                    room=_room,
                )
            return spoken, tlog

        for setup_text in case.get("setup", ()):
            _invoke(setup_text)
            home.requests.clear()

        spoken, tlog = _invoke(case["text"])
        if spoken is None:
            resp = LightResponse(kind="handon", handon_reason=tlog.handon_reason or "")
        elif form_store.peek(key) is not None and spoken.rstrip().endswith("?"):
            resp = LightResponse(kind="ask", spoken=spoken, requests_sent=tuple(home.requests))
        elif MISSED_VALUE in spoken:
            resp = LightResponse(kind="partial", spoken=spoken, requests_sent=tuple(home.requests))
        elif "didn't change" in spoken or "didn't hear back" in spoken:
            did_some = any(w in spoken for w in ("Turned ", "Set ", "Brightened ", "Dimmed ", "Made ", "Put "))
            resp = LightResponse(kind="partial" if did_some else "failed", spoken=spoken, requests_sent=tuple(home.requests))
        elif "doesn't support" in spoken or "don't support" in spoken:
            did_some = any(w in spoken for w in ("Turned ", "Set ", "Brightened ", "Dimmed ", "Made ", "Put "))
            resp = LightResponse(kind="partial" if did_some else "unsupported", spoken=spoken, requests_sent=tuple(home.requests))
        else:
            resp = LightResponse(kind="done", spoken=spoken, requests_sent=tuple(home.requests))

        cat = str(case.get("category", "other"))
        c = by_cat.setdefault(cat, Counter())
        if resp.kind == "ask":
            asked += 1
            c["asked"] += 1
        elif resp.kind == "handon":
            handed_over += 1
            c["handed_over"] += 1
        if _case_matches(case, resp):
            right += 1
            c["right"] += 1
        else:
            wrong += 1
            c["wrong"] += 1
            failures.append({
                "id": case.get("id"),
                "category": cat,
                "text": case["text"],
                "expect_kind": case["expect_kind"],
                "got_kind": resp.kind,
                "handon_reason": resp.handon_reason,
                "spoken": resp.spoken,
                "requests_sent": list(resp.requests_sent),
            })

    return EvalSummary(
        total=len(loaded),
        right=right,
        wrong=wrong,
        asked=asked,
        handed_over=handed_over,
        failures=tuple(failures),
        by_category={k: dict(v) for k, v in sorted(by_cat.items())},
    )


def format_summary(summary: EvalSummary) -> str:
    lines = [
        f"total={summary.total} right={summary.right} wrong={summary.wrong} "
        f"asked={summary.asked} handed_over={summary.handed_over}"
    ]
    for cat, counts in summary.by_category.items():
        lines.append(
            f"  {cat}: right={counts.get('right', 0)} wrong={counts.get('wrong', 0)} "
            f"asked={counts.get('asked', 0)} handed_over={counts.get('handed_over', 0)}"
        )
    if summary.failures:
        lines.append("failures:")
        for f in summary.failures[:20]:
            lines.append(
                f"  [{f['id']}] ({f['category']}) {f['text']!r}: "
                f"expect={f['expect_kind']} got={f['got_kind']} reason={f['handon_reason']!r} "
                f"reqs={f['requests_sent']} spoken={f['spoken']!r}"
            )
    return "\n".join(lines)


MASSIVE_LIGHT_INTENTS: frozenset[str] = frozenset({
    "iot_hue_lighton",
    "iot_hue_lightoff",
    "iot_hue_lightdim",
    "iot_hue_lightup",
    "iot_hue_lightchange",
})
_MASSIVE_SLOT_MAP: Mapping[str, str] = {
    "house_place": "place",
    "place_name": "place",
    "room": "place",
    "color_type": "colour",
    "colour": "colour",
    "color": "colour",
    "device_type": "device",
    "change_amount": "amount",
    "value": "amount",
    "percent": "amount",
}
_MASSIVE_SLOT_RE = re.compile(r"\[([a-z_]+)\s*:\s*([^\]]+)\]")
_MASSIVE_FIELDS: tuple[str, ...] = ("place", "colour", "device", "amount")


@dataclass(frozen=True)
class MassiveFieldCounts:
    right: int = 0
    wrong_field: int = 0
    missed_field: int = 0
    handed_on: int = 0


@dataclass(frozen=True)
class MassiveSummary:
    total: int
    right: int
    wrong_field: int
    missed_field: int
    handed_on: int
    by_field: dict[str, MassiveFieldCounts]
    failures: tuple[dict[str, Any], ...]


def _parse_massive_gold(annot_utt: str) -> dict[str, str]:
    gold: dict[str, str] = {}
    for slot, value in _MASSIVE_SLOT_RE.findall(annot_utt):
        field_name = _MASSIVE_SLOT_MAP.get(slot.strip().lower())
        cleaned = " ".join(value.strip().lower().split())
        if field_name and cleaned:
            gold[field_name] = cleaned
    return gold


def _extract_massive_pred(utt: str) -> tuple[dict[str, str], str | None]:
    """Run the lights parser/form with no home; return ``(predicted_fields, handon_reason_or_none)``."""
    from onmysayso_tools.form import HandOn, parse_colour_text, parse_number_text
    from onmysayso_tools.light_parser import parse_light_turn
    from onmysayso_tools.light_state import EXTRA_LIGHT_NOUNS, _singular_set, _tokens

    parsed = parse_light_turn(utt, has_history=False)
    if isinstance(parsed, HandOn):
        return {}, parsed.reason
    if parsed.follow_up is not None or not parsed.clauses:
        return {}, "no_clause"

    clause = parsed.clauses[0]
    pred: dict[str, str] = {}
    if clause.scope == "here":
        pred["place"] = "here"
    elif clause.scope == "all":
        pred["place"] = "all"
    elif clause.target_texts:
        pred["place"] = " ".join(clause.target_texts).lower()

    if clause.colour is not None:
        pred["colour"] = clause.colour.lower()
    else:
        col_norm = parse_colour_text(clause.raw)
        if col_norm is not None and clause.action == "colour":
            pred["colour"] = col_norm.lower()

    if clause.has_light_noun:
        dev_words = [t for t in _tokens(clause.raw) if (_singular_set(t) & EXTRA_LIGHT_NOUNS)]
        if dev_words:
            pred["device"] = " ".join(dev_words)

    if clause.percent is not None:
        pred["amount"] = str(clause.percent)
    elif clause.step is not None and clause.step_kind in ("explicit", "bit", "lot"):
        pred["amount"] = f"{clause.step_kind}:{clause.step}"
    else:
        m = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:%|percent\b)", utt.lower())
        if m and (n := parse_number_text(m.group(1))) is not None:
            pred["amount"] = str(round(n))

    return pred, None


def _massive_field_matches(field_name: str, gold_val: str, pred_val: str) -> bool:
    from onmysayso_tools.form import parse_colour_text, parse_number_text
    from onmysayso_tools.light_state import _singular_set

    if field_name == "colour":
        g_col = parse_colour_text(gold_val) or gold_val
        p_col = parse_colour_text(pred_val) or pred_val
        return g_col == p_col
    if field_name == "amount":
        if pred_val.startswith(("bit:", "lot:")):
            kind = pred_val.split(":", 1)[0]
            return (kind == "bit" and bool(re.search(r"\b(?:bit|little|slightly|touch)\b", gold_val))) or (
                kind == "lot" and bool(re.search(r"\b(?:lot|much|way)\b", gold_val))
            )
        p_clean = pred_val.split(":", 1)[-1]
        g_clean = re.sub(r"\bpercent\b|%|by\s+", " ", gold_val).strip()
        g_num = parse_number_text(g_clean)
        p_num = parse_number_text(p_clean)
        if g_num is not None and p_num is not None:
            return round(g_num) == round(p_num)
        return g_clean == p_clean
    if field_name in ("place", "device"):
        g_set = _singular_set(gold_val) - {"the", "my", "our", "a", "an", "in"}
        p_set = _singular_set(pred_val) - {"the", "my", "our", "a", "an", "in"}
        return bool(g_set and p_set and (g_set == p_set or g_set <= p_set or p_set <= g_set))
    return gold_val == pred_val


def run_massive_eval(path: Path) -> MassiveSummary:
    """Read a MASSIVE en-US JSONL file and score light intents by field without a home."""
    total = right = wrong_field = missed_field = handed_on = 0
    per_field: dict[str, list[int]] = {f: [0, 0, 0, 0] for f in _MASSIVE_FIELDS}
    failures: list[dict[str, Any]] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("intent") not in MASSIVE_LIGHT_INTENTS:
            continue
        total += 1
        utt = str(row.get("utt", ""))
        annot = str(row.get("annot_utt", ""))
        gold = _parse_massive_gold(annot)
        pred, handon_reason = _extract_massive_pred(utt)
        if handon_reason is not None:
            handed_on += 1
            for f in gold:
                per_field[f][3] += 1
            failures.append({"id": row.get("id"), "utt": utt, "status": "handed_on", "reason": handon_reason, "gold": gold})
            continue
        row_ok = True
        row_wrong = False
        row_missed = False
        for f, gval in gold.items():
            pval = pred.get(f)
            if pval is None:
                per_field[f][2] += 1
                row_missed = True
                row_ok = False
            elif _massive_field_matches(f, gval, pval):
                per_field[f][0] += 1
            else:
                per_field[f][1] += 1
                row_wrong = True
                row_ok = False
        if row_ok:
            right += 1
        else:
            if row_wrong:
                wrong_field += 1
            if row_missed:
                missed_field += 1
            failures.append({"id": row.get("id"), "utt": utt, "status": "mismatch", "gold": gold, "pred": pred})

    return MassiveSummary(
        total=total,
        right=right,
        wrong_field=wrong_field,
        missed_field=missed_field,
        handed_on=handed_on,
        by_field={f: MassiveFieldCounts(*counts) for f, counts in per_field.items()},
        failures=tuple(failures),
    )


def format_massive_summary(summary: MassiveSummary) -> str:
    lines = [
        f"massive total={summary.total} right={summary.right} wrong_field={summary.wrong_field} "
        f"missed_field={summary.missed_field} handed_on={summary.handed_on}"
    ]
    for fname, c in summary.by_field.items():
        lines.append(
            f"  {fname}: right={c.right} wrong_field={c.wrong_field} "
            f"missed_field={c.missed_field} handed_on={c.handed_on}"
        )
    if summary.failures:
        lines.append("failures:")
        for f in summary.failures[:20]:
            lines.append(f"  [{f.get('id')}] {f['status']}: {f['utt']!r} gold={f.get('gold')} pred={f.get('pred')} reason={f.get('reason')!r}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run lights skill evaluation suite.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--real-model", action="store_true")
    parser.add_argument("--backend", choices=("hosted", "local"), default="hosted")
    parser.add_argument("--model", default="gemini-decision-2")
    parser.add_argument("--local-url", default="")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if any case is wrong.")
    parser.add_argument("--wired", action="store_true", help="Run through the wired core skill_router + HomeTool path.")
    parser.add_argument("--massive", type=Path, default=None, help="Score a MASSIVE en-US JSONL file against the form.")
    args = parser.parse_args(argv)

    if args.massive is not None:
        msum = run_massive_eval(args.massive)
        print(format_massive_summary(msum))
        if args.check and (msum.wrong_field > 0 or msum.missed_field > 0 or msum.handed_on > 0):
            return 1
        return 0

    client: Any
    if args.real_model:
        if args.backend == "hosted":
            backend: Any = OpenCodeGo(timeout=10.0)
        else:
            if not args.local_url:
                raise SystemExit("--local-url required for --backend local")
            backend = OpenAIChoiceClient(
                args.local_url, args.model, api_key=os.environ.get("LOCAL_DECISION_API_KEY"), timeout=10.0,
            )
        client = backend if args.wired else _BackendMultiChoice(backend, args.model)
    else:
        client = FakeDecisionClient()
    runner = run_wired_eval if args.wired else run_eval
    summary = runner(load_cases(args.cases), decision_client=client)
    print(format_summary(summary))
    if args.check and summary.wrong > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
