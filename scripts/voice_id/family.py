"""Synthetic household for voice-id experiments: speaker specs, utterance templates, paths.

Everything generated lives under ~/onmysayso-data/runs/voice-id (outside the repo). The speakers are invented
TTS voices; no real person's voice is used here.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

RUN = Path(os.environ.get("HA_VOICEID_DIR", Path.home() / "onmysayso-data" / "runs" / "voice-id"))
SR = 16000

# name -> (role, VoiceDesign description)
SPEAKERS: dict[str, tuple[str, str]] = {
    "adult1": ("adult", "A warm adult woman in her late thirties, medium pitch, calm and clear, American accent."),
    "adult2": ("adult", "An adult man in his forties, low deep pitch, relaxed and slow, American accent."),
    "child1": ("child", "A younger child, very high pitched, light, slightly breathy childlike voice."),
    "child2": ("child", "An older child, high pitched, bright and energetic, a clearly childlike voice."),
    "teen": ("teen", "A teenage boy, voice just broken, medium-low pitch, casual and a bit mumbly."),
    "guest": ("guest", "An adult woman in her sixties, slightly raspy, medium-low pitch, British accent, friendly."),
    "tv_f": ("tv", "A news presenter, adult woman, crisp broadcast delivery."),
    "tv_m": ("tv", "A television narrator, adult man, deep dramatic documentary delivery."),
}
REF_TEXT = (
    "The quick brown fox jumps over the lazy dog, and then we all went outside to see the stars "
    "come out over the hills behind our house."
)

ROOMS = ["living room", "kitchen", "bedroom", "bathroom", "office", "porch"]
THINGS = ["lights", "lamp", "fan", "music", "tv", "heater"]
SHORT = ["Librarian", "Hey Librarian", "Librarian, stop", "Librarian, pause", "Librarian, yes", "Librarian, louder",
         "Librarian, mute", "Librarian, next", "Librarian, help", "Librarian, cancel"]
MID = [
    "Librarian, what time is it", "Librarian, turn on the {r} {t}", "Librarian, turn off the {t}",
    "Librarian, set a timer for {n} minutes", "Librarian, play some music", "Librarian, what is the weather",
    "Librarian, dim the {r} lights", "Hey Librarian, tell me a joke", "Librarian, read me a story",
    "Librarian, how do you spell {w}",
]
LONG = [
    "Librarian, please turn on the {r} {t} and set a timer for {n} minutes",
    "Librarian, can you tell me what is the weather going to be like tomorrow afternoon",
    "Librarian, I would like to hear a story about {w} and the very big dragon",
    "Hey Librarian, remind me to call grandma when we finish dinner tonight",
    "Librarian, add {w} and some bread to the shopping list for the weekend",
    "Librarian, what is the biggest animal in the whole world and how much does it weigh",
]
WORDS = ["apple", "rabbit", "castle", "river", "banana", "planet", "ocean", "pirate", "garden", "robot"]


def utterances(n: int, seed: int) -> list[str]:
    """n distinct-ish wake word + command phrases: ~25% short, ~40% medium, ~35% long."""
    rng = random.Random(seed)
    out: list[str] = []
    while len(out) < n:
        pool = rng.choices([SHORT, MID, LONG], weights=[25, 40, 35])[0]
        t = rng.choice(pool).format(r=rng.choice(ROOMS), t=rng.choice(THINGS), n=rng.choice([2, 5, 10, 15]),
                                    w=rng.choice(WORDS))
        if t not in out or rng.random() < 0.15:
            out.append(t + rng.choice([".", ".", "?"]) if not t.endswith("?") else t)
    return out
