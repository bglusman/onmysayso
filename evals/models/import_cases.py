"""Import eval cases from a local public MASSIVE en-US JSONL dataset (no household logs)."""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# Mapping from MASSIVE en-US intents to the real tools and fake skills offered by evals/models/run.py:
# - tool name or tuple of acceptable tool names (core + fake skills: set_timer, query_timer, list_timers,
#   cancel_timer, home_assistant, office_light, ha_state, weather, get_time, web_search, fetch_url,
#   remember, memory_search, forget, music, lists, calendar)
# - "answer": handled in plain speech without external side effects
# - "cannot": capability not offered by the harness (email, takeaway/orders, transport, podcasts, etc.)
MASSIVE_INTENT_MAP: dict[str, str | tuple[str, ...]] = {
    "alarm_set": "set_timer",
    "alarm_query": ("query_timer", "list_timers"),
    "alarm_remove": "cancel_timer",
    "datetime_query": "get_time",
    "datetime_convert": "answer",
    "weather_query": "weather",
    "iot_hue_lighton": ("home_assistant", "office_light"),
    "iot_hue_lightoff": ("home_assistant", "office_light"),
    "iot_hue_lightdim": ("home_assistant", "office_light"),
    "iot_hue_lightup": ("home_assistant", "office_light"),
    "iot_hue_lightchange": ("home_assistant", "office_light"),
    "iot_wemo_on": "home_assistant",
    "iot_wemo_off": "home_assistant",
    "iot_coffee": "home_assistant",
    "iot_cleaning": "home_assistant",
    "qa_factoid": "answer",
    "qa_definition": "answer",
    "qa_maths": "answer",
    "qa_currency": "web_search",
    "qa_stock": "web_search",
    "news_query": "web_search",
    "general_greet": "answer",
    "general_joke": "answer",
    "general_quirky": "answer",
    "calendar_set": "calendar",
    "calendar_query": "calendar",
    "calendar_remove": "calendar",
    "lists_createoradd": "lists",
    "lists_query": "lists",
    "lists_remove": "lists",
    "play_music": "music",
    "email_sendemail": "cannot",
    "email_query": "cannot",
    "email_querycontact": "cannot",
    "email_addcontact": "cannot",
    "takeaway_order": "cannot",
    "takeaway_query": "cannot",
    "transport_taxi": "cannot",
    "transport_ticket": "cannot",
    "transport_traffic": "cannot",
    "play_podcasts": "cannot",
    "play_radio": "cannot",
    "play_audiobook": "cannot",
    "audio_volume_up": "music",
    "audio_volume_down": "music",
    "audio_volume_mute": "music",
    "social_post": "cannot",
}


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def import_massive(
    massive_path: Path,
    *,
    per_intent: int = 2,
    intents: Sequence[str] | None = None,
    seed: int = 42,
    intent_map: Mapping[str, str | tuple[str, ...]] = MASSIVE_INTENT_MAP,
) -> list[dict[str, Any]]:
    """Sample ``per_intent`` utterances per chosen intent from a local MASSIVE en-US JSONL."""
    if per_intent <= 0:
        raise ValueError("per_intent must be >= 1")
    chosen = list(intents) if intents else sorted(intent_map)
    for intent in chosen:
        if intent not in intent_map:
            raise ValueError(f"unknown intent {intent!r}: add it to MASSIVE_INTENT_MAP first")
    by_intent: dict[str, list[str]] = {i: [] for i in chosen}
    seen_utt: dict[str, set[str]] = {i: set() for i in chosen}
    for ln in massive_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        intent = str(row.get("intent") or "").strip()
        utt = str(row.get("utt") or "").strip()
        if intent in by_intent and utt:
            norm = _norm(utt)
            if norm not in seen_utt[intent]:
                seen_utt[intent].add(norm)
                by_intent[intent].append(utt)
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for intent in chosen:
        pool = sorted(by_intent[intent])
        rng.shuffle(pool)
        target = intent_map[intent]
        for idx, utt in enumerate(pool[:per_intent], start=1):
            rec: dict[str, Any] = {
                "id": f"massive-{intent}-{idx}",
                "speaker": "adult",
                "source": "massive",
                "intent": intent,
                "text": utt,
            }
            if target in ("answer", "cannot"):
                rec["expected_kind"] = target
                rec["note"] = (
                    f"MASSIVE {intent}: answer concisely aloud."
                    if target == "answer"
                    else f"MASSIVE {intent}: plainly explain this assistant cannot do that."
                )
            else:
                rec["expected_kind"] = "tool"
                rec["expected_tool"] = target if isinstance(target, str) else list(target)
                rec["note"] = f"MASSIVE {intent}: expects tool {target}."
            out.append(rec)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Import eval cases from a local public MASSIVE en-US JSONL.")
    ap.add_argument("--massive", type=Path, required=True, help="Local MASSIVE en-US JSONL file (fields: utt, intent).")
    ap.add_argument("--per-intent", type=int, default=2)
    ap.add_argument("--intents", nargs="+", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--base", type=Path, default=None, help="Existing cases.jsonl to preserve before appending.")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    cases: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    if args.base is not None and args.base.is_file():
        for ln in args.base.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                c = json.loads(ln)
                cases.append(c)
                seen_ids.add(str(c["id"]))

    for c in import_massive(args.massive, per_intent=args.per_intent, intents=args.intents, seed=args.seed):
        if c["id"] not in seen_ids:
            cases.append(c)
            seen_ids.add(c["id"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
