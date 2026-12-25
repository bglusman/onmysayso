"""Gemini Decision 2 as a router: one multiple-choice question over the skills plus "none".

Called through OpenCode Go ``/systemone`` (unmetered on the Go subscription, billing guarded by the client).
The model's per-option probabilities are the skill scores, so ``decide()`` applies the same threshold and
ambiguity gap as every other backend. The API extracts no parameters, so ``extract_params`` is used.
"""

from __future__ import annotations

from typing import Any

from onmysayso_router.route import SKILLS, RouteResult, decide, extract_params

NONE = "none"
SPLIT = 0.3
STATE = 'Utterance spoken to a household voice assistant: "{text}"'

# v0: the first, minimal descriptions (the 2026-12-16 baseline).
V0_INSTRUCTIONS = ("Which one skill of a household voice assistant does the utterance ask for? "
                   "Choose none if it is open-ended, needs conversation, is unclear, or fits no skill.")
V0_OPTIONS = {
    "ha_device": "control or check a smart-home device (lights, thermostat, locks, fans, blinds, doors)",
    "timer": "set, check, stop or cancel a timer or alarm",
    "recipe": "navigate the recipe currently being cooked (next or previous step, repeat, ingredients)",
    "fact_lookup": "a simple factual question with one short answer (weather, time, date, conversion, "
    "spelling, definition)",
    "calendar": "check, add or remove an event on the family calendar",
    "send_message": "send a message or announcement to a specific person",
    NONE: "none of these: open-ended, advice, creative, unclear, or missing information",
}

# v1: each skill described by its contract: what it does, what it needs, what it does not cover.
V1_OPTIONS = {
    "ha_device": "do one immediate action on, or read the state of, one smart-home device (lights, thermostat, "
    "lock, fan, blinds, garage door) in one place. Not for scheduled or conditional actions, several devices "
    "or actions in one request, or other appliances and media (tv, dishwasher, music)",
    "timer": "start, check, stop or cancel one countdown timer or one alarm clock now, with the duration or "
    "time stated. Not for recurring or conditional timers, reminders about tasks, or a timer combined with "
    "another action",
    "recipe": "move around the recipe being cooked right now: next, previous or repeated step, a step number, "
    "or the amount or list of ingredients in it. Not for finding or choosing recipes, cooking advice, "
    "substitutions, or anything about music or shopping lists",
    "fact_lookup": "one short factual answer: weather now or on a given day, the time or date, a unit "
    "conversion, a spelling, a definition, or a single fact. Not for explanations, comparisons, advice or "
    "opinions, nor a question plus another request",
    "calendar": "look up, add or delete one event on the family calendar on a stated day. Not for finding "
    "free time, bulk or recurring changes, conditional changes, bookings, or a calendar request combined "
    "with another action",
    "send_message": "send one message now to one named person, with the content stated. Not for scheduled or "
    "conditional messages, several recipients, calls or emails, reading messages, or advice about what to "
    "write",
    NONE: "anything else, to be handled by a general assistant: conversation, advice, explanations, creative "
    "requests, anything conditional (if, when, whenever), deferred or scheduled, repeated, made of several "
    "steps or requests, negated, about a device or service no skill covers, or unclear",
}
V1_INSTRUCTIONS = ("A household voice assistant has a few narrow skills. Pick the one skill whose description "
                   "the utterance fully fits, or none.")
V2_INSTRUCTIONS = (V1_INSTRUCTIONS + " When in doubt, choose none: a wrong skill is much worse than "
                   "passing the request to the general assistant.")
# v3: v2 plus short general examples per skill (positives, then boundary negatives), written from the skill
# definitions, not taken from any dataset split.
EXAMPLES = {
    "ha_device": ' Fits: "turn on the hall light", "lock the back door". Does not fit: "turn off the lights at '
    'midnight", "turn off the lamp and the fan".',
    "timer": ' Fits: "timer for twenty minutes", "cancel the alarm". Does not fit: "set a timer whenever the '
    'oven is on", "remind me to water the plants".',
    "recipe": ' Fits: "what is the next step", "how much sugar". Does not fit: "find a pancake recipe", "what '
    'can I use instead of milk".',
    "fact_lookup": ' Fits: "what is the weather today", "how many cups in a quart". Does not fit: "why is the '
    'sea salty", "what is the weather and what should I wear".',
    "calendar": ' Fits: "what is on the calendar friday", "add a recital on monday". Does not fit: "move '
    'everything to next week", "add it to the calendar and tell mom".',
    "send_message": ' Fits: "text mom I am home", "tell dad dinner is ready". Does not fit: "text dad when I '
    'get there", "email my teacher".',
}
V3_OPTIONS = {k: v + EXAMPLES[k] if k in EXAMPLES else v for k, v in V1_OPTIONS.items()}

# v4..v6: round-2 contracts. v1-v3 were over-cautious on dev (cancel/stop a timer, bare "next", "tell X to ...",
# "remind me in N minutes to ...", a period such as "this weekend" all fell through), so the contracts now state
# what each skill accepts as well as what it refuses.
V4_OPTIONS = dict(V1_OPTIONS)
V4_OPTIONS.update({
    "ha_device": "do one immediate action on, or read the state of, one smart-home device (lights, thermostat, "
    "lock, fan, blinds, garage door), in one place or the whole house. Not for scheduled or conditional "
    "actions, several devices or actions in one request, or other appliances and media (tv, dishwasher, music)",
    "timer": "start a countdown timer or alarm clock with a duration or time (including 'remind me in N "
    "minutes to ...'), or check, stop or cancel the running timer or alarm. Not for recurring or conditional "
    "timers, reminders without a duration, or a timer combined with another action",
    "recipe": "move around the recipe being cooked right now: next, previous or repeated step (a bare 'next' "
    "or 'repeat' counts), a step number, or the amount or list of ingredients in it. Not for finding or "
    "choosing recipes, cooking advice, substitutions, or anything about music or shopping lists",
    "calendar": "look up what is on the family calendar for a day or period, or add or delete one event. Not "
    "for finding free time, bulk or recurring changes, conditional changes, bookings, or a calendar request "
    "combined with another action",
    "send_message": "send one message now to one named person, including 'tell X to ...' or 'let X know ...'. "
    "Not for scheduled or conditional messages, several recipients, a message about a plan that involves "
    "another skill, calls or emails, reading messages, or advice about what to write",
})
V6_OPTIONS = {k: v + EXAMPLES[k] if k in EXAMPLES else v for k, v in V4_OPTIONS.items()}

VARIANTS: dict[str, tuple[str, dict[str, str]]] = {
    "v0": (V0_INSTRUCTIONS, V0_OPTIONS),
    "v1": (V1_INSTRUCTIONS, V1_OPTIONS),
    "v2": (V2_INSTRUCTIONS, V1_OPTIONS),
    "v3": (V2_INSTRUCTIONS, V3_OPTIONS),
    "v4": (V1_INSTRUCTIONS, V4_OPTIONS),
    "v5": (V2_INSTRUCTIONS, V4_OPTIONS),
    "v6": (V2_INSTRUCTIONS, V6_OPTIONS),
}


class GeminiDecisionRouter:
    def __init__(self, model: str = "gemini-decision-2", client: Any = None, variant: str = "v4",
                 tau: float = 0.7, nu: float = 0.1) -> None:
        if client is None:
            from onmysayso_providers.opencode_go import OpenCodeGo

            client = OpenCodeGo()
        self.model, self.client, self.variant, self.tau, self.nu = model, client, variant, tau, nu
        self.instructions, self.options = VARIANTS[variant]
        self.name = f"decision_choice:opencodego:{model}:{variant}:t{tau}:n{nu}"
        self.machine = {"host": "opencode.ai Go hosted API", "chip": model, "ram_gb": 0.0, "os": "hosted"}
        self.spent = 0.0

    def route(self, text: str) -> RouteResult:
        probs, usage, ms = self.client.choose(self.model, STATE.format(text=text), self.instructions,
                                              self.options)
        scores = {s: probs[s] for s in SKILLS}
        skill, amb = decide(scores, threshold=self.tau)
        if skill is not None and probs[NONE] > self.nu:
            skill = None  # fast path only when "none" is not a live alternative
        # Choice probabilities sum to 1, so decide()'s gap rule (top >= 0.7 and runner-up within 0.15) can never
        # fire. A split between two skills (each >= SPLIT) is the ambiguity signal; a confident "none" is not.
        if skill is None and not amb:
            top2 = sorted(scores.values(), reverse=True)[:2]
            amb = top2[1] >= SPLIT
        return RouteResult(skill, scores, extract_params(skill, text), amb, ms, usage.cost_usd,
                           extra={"p_none": probs[NONE]})
