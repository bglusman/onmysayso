"""Seeded variation generator (names, times, rooms, and public/MASSIVE phrasings)."""

from __future__ import annotations

import dataclasses
import random
import re
from pathlib import Path

from evals.massive_forms.schema import load_massive
from evals.simhouse.schema import ExpectSpec, LineSpec, PersonSpec, Scene

# Made-up names only (no real household names).
ALT_NAMES: tuple[str, ...] = ("Nora", "Soren", "Dario", "Lina", "Orin", "Juno", "Taro", "Milo", "Veda", "Bram")
ALT_TIMES: tuple[str, ...] = ("5 minutes", "3 minutes", "10 minutes", "2 minutes", "7 minutes")

# Built-in fallback phrasing bank (used ONLY when no local --massive file is supplied).
# Note: these are synthetic templates; supply --massive <en-US.jsonl> to test unseen sentences.
PUBLIC_PHRASINGS: dict[str, tuple[str, ...]] = {
    "lights_on": (
        "turn on the {target} light",
        "switch on the {target} lights",
        "could you turn on the {target} light please",
        "put the {target} light on",
    ),
    "lights_off": (
        "turn off the {target} light",
        "switch off the {target} lights",
        "could you turn off the {target} light please",
    ),
    "timer": (
        "set a {time} {label} timer",
        "start a {label} timer for {time}",
        "put a {time} {label} timer on",
        "please set a timer for {time} for {label}",
    ),
    "weather": (
        "what is the weather today",
        "how is the weather outside",
        "give me today's forecast",
        "is it going to rain today",
        "what's the forecast looking like",
    ),
    "music": (
        "play some {query} in the {room}",
        "put on {query} in the {room}",
        "play {query} on the {room} speaker",
    ),
    "time": (
        "what time is it",
        "could you tell me the time",
        "do you have the time",
    ),
}

_WAKE_PREFIX_RE = re.compile(r"^((?:(?:hey|okay|ok)\s+)?(?:librarian|say\s*so|sayso)[,:\s]+)", re.I)


def load_massive_phrasings(massive_path: Path | None, *, split: str = "dev") -> dict[str, list[str]]:
    """Extract utterance phrasings grouped by simhouse skill from a local MASSIVE JSONL file."""
    if massive_path is None or not massive_path.is_file():
        return {}
    rows = load_massive(massive_path, split=split)  # type: ignore[arg-type]
    out: dict[str, list[str]] = {}
    for row in rows:
        intent = str(row.get("intent", ""))
        utt = str(row.get("utt", "")).strip()
        if not utt:
            continue
        if intent.startswith("iot_hue_light"):
            out.setdefault("lights", []).append(utt)
        elif intent.startswith("weather_"):
            out.setdefault("weather", []).append(utt)
        elif intent.startswith("play_music") or intent.startswith("play_audiobook"):
            out.setdefault("media", []).append(utt)
        elif intent.startswith("alarm_") or intent.startswith("datetime_"):
            out.setdefault("timers", []).append(utt)
    return out


def _swap_names(text: str, mapping: dict[str, str]) -> str:
    out = text
    for old, new in mapping.items():
        out = re.sub(rf"\b{re.escape(old)}\b", new, out, flags=re.I)
    return out


def _preserve_wake(original: str, replacement: str) -> str:
    """Keep any leading wake phrase from ``original`` when substituting a phrasing."""
    m = _WAKE_PREFIX_RE.match(original)
    if not m:
        return replacement
    if _WAKE_PREFIX_RE.match(replacement):
        return replacement
    return f"{m.group(1)}{replacement}"


def vary_scene(
    scene: Scene,
    seed: int,
    *,
    variant_index: int = 1,
    massive_phrasings: dict[str, list[str]] | None = None,
) -> Scene:
    """Return a deterministic varied copy of ``scene`` with altered names, times, and phrasings."""
    rng = random.Random(f"{seed}:{scene.name}:{variant_index}")
    pool = list(ALT_NAMES)
    rng.shuffle(pool)

    # Rename non-protected characters consistently across people, settings, lines, and expectations.
    name_map: dict[str, str] = {}
    acct_map: dict[str, str] = {}
    new_people: list[PersonSpec] = []
    for p in scene.people:
        if p.slug in ("tv", "stranger", "unknown"):
            new_people.append(p)
            continue
        new_name = pool.pop(0) if pool else p.name
        new_acct = f"@{new_name.lower()}:example.org"
        name_map[p.name] = new_name
        acct_map[p.acct.lower()] = new_acct
        new_people.append(
            dataclasses.replace(
                p,
                name=new_name,
                voice=new_name.lower(),
                account=new_acct,
            )
        )
    low_map = {k.lower(): v.lower() for k, v in name_map.items()}
    fixed_people = [
        dataclasses.replace(p, voice_similarity={low_map.get(k, k): v for k, v in orig.voice_similarity.items()})
        for p, orig in zip(new_people, scene.people, strict=True)
    ]

    alt_time = rng.choice(ALT_TIMES)
    massive = massive_phrasings or {}
    new_lines: list[LineSpec] = []
    for ln in scene.lines:
        if ln.event:
            new_val = ln.event_value
            if isinstance(new_val, dict):
                new_val = {
                    k: (_swap_names(v, name_map) if isinstance(v, str) else v)
                    for k, v in new_val.items()
                }
            new_lines.append(dataclasses.replace(ln, event_value=new_val))
            continue
        who_key = next((k for k in name_map if k.lower() == ln.who.lower()), None)
        new_who = name_map[who_key] if who_key else ln.who
        new_say = _swap_names(ln.say, name_map)
        new_stt = _swap_names(ln.stt_as, name_map) if ln.stt_as is not None else None
        new_split = tuple(_swap_names(s, name_map) for s in ln.split_say)

        # Vary phrasing while preserving any leading wake phrase so variations never raise false wake alarms.
        if not ln.stt_as and not ln.split_say and ln.who.strip().lower() != "tv":
            low_say = new_say.lower()
            if "weather" in low_say:
                choices = massive.get("weather") or list(PUBLIC_PHRASINGS["weather"])
                new_say = _preserve_wake(new_say, rng.choice(choices))
            elif re.search(r"\b\d+\s+(?:second|minute)s?\b", low_say) and "timer" in low_say:
                if "eggs" in low_say:
                    new_say = _preserve_wake(new_say, rng.choice(PUBLIC_PHRASINGS["timer"]).format(time=alt_time, label="eggs"))
                elif "tea" in low_say:
                    new_say = _preserve_wake(new_say, rng.choice(PUBLIC_PHRASINGS["timer"]).format(time=alt_time, label="tea"))
                else:
                    new_say = re.sub(r"\b\d+\s+(?:second|minute)s?\b", alt_time, new_say, count=1, flags=re.I)
            elif "what time is it" in low_say:
                new_say = _preserve_wake(new_say, rng.choice(PUBLIC_PHRASINGS["time"]))
            elif (m_l := re.search(r"\b(?:turn|switch)\s+on\s+(?:the\s+)?(office|kitchen|living room|bedroom)\s+light", low_say)):
                choices = massive.get("lights") or [t.format(target=m_l.group(1)) for t in PUBLIC_PHRASINGS["lights_on"]]
                new_say = _preserve_wake(new_say, rng.choice(choices))

        new_lines.append(dataclasses.replace(ln, who=new_who, say=new_say, stt_as=new_stt, split_say=new_split))

    new_expect: list[ExpectSpec] = []
    for ex in scene.expect:
        new_params = {
            k: (_swap_names(v, name_map) if isinstance(v, str) and k in ("person", "name", "value", "text") else v)
            for k, v in ex.params.items()
        }
        new_expect.append(ExpectSpec(kind=ex.kind, params=new_params))

    new_settings = {**scene.settings, "variation_seed": seed, "variation_index": variant_index}
    if isinstance(new_settings.get("recording"), dict):
        rec = dict(new_settings["recording"])
        old_acct = str(rec.get("account", "")).strip().lower()
        if old_acct in acct_map:
            rec["account"] = acct_map[old_acct]
        new_settings["recording"] = rec

    return dataclasses.replace(
        scene,
        name=f"{scene.name}__var{variant_index}",
        people=tuple(fixed_people),
        lines=tuple(new_lines),
        expect=tuple(new_expect),
        settings=new_settings,
    )
