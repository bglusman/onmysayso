"""--teach: build a user's emphasis baseline per skill keyword. Stores cue numbers only, never audio.

For each keyword the user says three prompts: the command with the keyword STRESSED, the same command FLAT, and
a sentence that only MENTIONS the word. Each recording is turned into per-word, speaker-normalised cue z-scores
(librarian_voice.emphasis.EmphasisScorer.features) and the keyword's row is stored in ~/onmysayso-data/emphasis/<user>.json.
The audio is dropped as soon as the features exist.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

from librarian_voice.emphasis import CUES, UserCalibration, canonical

SR = 16000


@dataclass(frozen=True)
class Prompt:
    keyword: str
    kind: str  # "stressed" | "flat" | "mention"
    text: str

    @property
    def stressed(self) -> bool:
        return self.kind == "stressed"


SCRIPT: dict[str, tuple[str, str]] = {  # keyword -> (command, mention-only sentence)
    "timer": ("start the timer for five minutes", "my old kitchen timer was shaped like an egg"),
    "recipe": ("find me a recipe for soup", "grandma never wrote that recipe down"),
    "light": ("turn on the office light", "the light was lovely this morning"),
    "weather": ("what's the weather tomorrow", "we talked about the weather all day"),
}


def prompts(keywords: list[str]) -> list[Prompt]:
    out = []
    for kw in keywords:
        cmd, mention = SCRIPT[kw]
        stressed = cmd.replace(kw, kw.upper())
        out += [Prompt(kw, "stressed", stressed), Prompt(kw, "flat", cmd), Prompt(kw, "mention", mention)]
    return out


def store_example(cal: UserCalibration, p: Prompt, words: list[str], z: list[dict[str, float]]) -> bool:
    """Add the keyword's cue row for one teach recording. False if the keyword was not heard."""
    kw = canonical(p.keyword)
    idx = next((i for i, w in enumerate(words) if canonical(w) == kw), None)
    if idx is None:
        return False
    cal.add(kw, {c: z[idx].get(c, 0.0) for c in CUES}, stressed=p.stressed, source=f"teach-{p.kind}")
    return True


def record_until_enter() -> np.ndarray:
    """Mic opens on the first Enter and closes on the second (live only; run by a person)."""
    import sounddevice as sd
    frames: list[np.ndarray] = []
    input("    press Enter, then speak ...")
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                        callback=lambda d, *_: frames.append(d[:, 0].copy())):
        input("    [recording] press Enter when done")
    return np.concatenate(frames) if frames else np.zeros(0, np.float32)


def run(a: Any, recorder=record_until_enter, scorer=None) -> UserCalibration:
    from librarian_voice.emphasis import EmphasisScorer
    if not a.user:
        sys.exit("--teach needs --user NAME (guests always stay untrained)")
    scorer = scorer or EmphasisScorer()
    cal = UserCalibration.load(a.user)
    kws = [canonical(k) for k in (a.teach_keywords or list(SCRIPT))]
    bad = [k for k in kws if k not in SCRIPT]
    if bad:
        sys.exit(f"no teach script for {bad}; known: {sorted(SCRIPT)}")
    print(f"Teaching emphasis for {a.user}: {', '.join(kws)}. CAPS = stress that word. Only numbers are kept.")
    for p in prompts(kws):
        how = {"stressed": "STRESS the capital word", "flat": "say it flat, no stress",
               "mention": "say it naturally"}[p.kind]
        for attempt in range(2):
            print(f"\n  [{p.keyword} / {p.kind}] {how}:\n    \"{p.text}\"")
            x = recorder()
            words, z = scorer.features(x)
            del x  # audio is not kept
            if store_example(cal, p, words, z):
                cal.save()
                print(f"    ok ({' '.join(words)}) -> {p.keyword}: {cal.state(p.keyword)}")
                break
            print(f"    didn't hear '{p.keyword}' (heard: {' '.join(words) or '-'}); "
                  + ("try once more" if attempt == 0 else "skipping"))
    print("\nCalibration:", {k: cal.state(k) for k in kws}, "->", cal.path)
    return cal
