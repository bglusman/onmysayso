"""Timer route declarations backed by the existing built-in timer tools.

Each route is a ``Skill`` with ``tool`` pointing at an existing built-in tool (``set_timer``, ``query_timer``,
``list_timers``, ``cancel_timer``). Routes are offered to the decision router and never offered to the LLM as
duplicate tools. Every argument reader parses the whole utterance deterministically without a model and returns
``None`` if anything is left over, compound, ambiguous, or negated.
"""

from __future__ import annotations

import re

from onmysayso_router.route import _FRACTIONS, _UNIT, _count, timer_intent
from onmysayso_tools.form import (
    MAX_SPOKEN_SECONDS,
    Ask,
    Candidate,
    Field,
    FieldLimits,
    FieldType,
    Form,
    FormContext,
    FormTurnCall,
    FormTurnOutcome,
    HandOn,
    Ready,
    duration_candidates,
    fill_form,
    parse_number_text,
    unaccounted,
)
from onmysayso_tools.logic import describe_duration
from onmysayso_tools.skill_spec import Skill, SkillLlm, speak_tool_result
from onmysayso_tools.spoken_words import WAIT_ONLY_RE
from onmysayso_voice.speakerid.access import Cap

_LEAD = r"(?:(?:please|hey|hi|ok|okay|can\s+you|could\s+you|would\s+you|will\s+you|just)[ ,]+)*"
_TAIL = r"(?:[ ,]+(?:please|for\s+me|now|right\s+now|thanks|thank\s+you))*[.!?]?\s*$"

_NEGATION = re.compile(r"\b(?:don't|do\s+not|didn't|never|not|no)\b", re.IGNORECASE)
_DURATION_CHUNK = re.compile(
    r"(?:(?P<tens>twenty|thirty|forty|fifty|sixty)[- ])?(?P<num>\d+(?:\.\d+)?|[a-z]+(?:-[a-z]+)?)[\s-]+"
    r"(?P<unit>second|sec|minute|min|hour|hr)s?(?![A-Za-z])",
    re.IGNORECASE,
)
_UNIT_CANON = {"second": "second", "sec": "second", "minute": "minute", "min": "minute", "hour": "hour", "hr": "hour"}
_BAD_LABEL_WORDS = frozenset({
    "and", "then", "also", "plus", "or", "but", "yet", "so", "because",
    "turn", "switch", "toggle", "dim", "brighten", "lock", "unlock", "open", "close",
    "play", "pause", "stop", "skip", "set", "start", "cancel", "delete", "clear", "remove",
    "check", "list", "query", "tell", "say", "ask", "send", "text", "call", "remind",
    "remember", "forget", "search", "fetch", "find", "show", "run", "make", "change",
    "when", "if", "unless", "until", "before", "after", "every", "daily", "weekly", "monthly",
    "instead", "again", "at", "tomorrow", "today", "tonight", "later", "now", "still", "soon",
    "already", "just", "moment", "while", "bit", "good", "here", "there", "ever",
    # Prepositions (F2, F4)
    "in", "on", "onto", "into", "to", "toward", "towards", "from", "with", "without", "by",
    "for", "of", "off", "near", "over", "under", "above", "below", "behind", "beside",
    "around", "about", "across", "through", "throughout", "between", "among", "during",
    "within", "via", "against", "along", "inside", "outside",
    # Repetition, quantity, alert and visibility modifiers (F1)
    "repeat", "repeating", "repeated", "repeats", "recurring", "recur", "interval",
    "loop", "looping", "cycle", "cycling", "periodic", "hourly", "nightly", "weekday",
    "weekend", "always", "forever", "continuous", "endless",
    "more", "extra", "additional", "spare", "backup",
    "quiet", "quietly", "silent", "silently", "mute", "muted", "loud", "louder", "soft",
    "gentle", "hidden", "invisible", "persistent", "snooze", "snoozing", "snoozed",
    "paused", "quick", "short", "long", "fast", "slow", "big", "small", "tiny", "huge",
    "little", "urgent", "normal", "regular", "standard", "default", "custom",
    "temp", "temporary", "permanent", "sticky", "unnamed", "unlabeled", "unlabelled",
    # Correction and hesitation words (F4)
    "actually", "sorry", "wait", "oops", "whoops", "nope", "nah", "nevermind", "mind",
    "correction", "mean", "meant", "scratch", "hold", "rather", "maybe", "perhaps",
    "probably", "really", "um", "uh", "er", "hmm",
    # Pronouns, determiners and quantifiers (F3)
    "it", "that", "this", "them", "these", "those", "one", "me", "us", "you",
    "my", "our", "your", "their", "theirs", "his", "her", "hers", "its",
    "mine", "yours", "ours", "whose", "which", "what", "who", "whom", "where",
    "all", "both", "each", "another", "any", "some", "many", "few", "several",
    "multiple", "either", "neither", "none", "no", "such",
    # Places and devices (F4)
    "phone", "tablet", "speaker", "watch", "tv", "screen", "display", "device",
    "ipad", "iphone", "laptop", "computer", "kitchen", "bedroom", "bathroom", "office",
    "hallway", "basement", "garage", "porch", "living", "dining", "room",
    "upstairs", "downstairs",
    "light", "lights", "lamp", "weather", "music", "alarm", "timer", "timers", "countdown",
    "minute", "minutes", "second", "seconds", "hour", "hours", "min", "mins", "sec", "secs", "hr", "hrs",
    # Ordinals, superlatives, comparatives and state words (F3)
    "running", "active", "current", "only", "last", "first", "other", "previous", "next",
    "new", "old", "same",
    "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
    "eleventh", "twelfth",
    "newest", "oldest", "latest", "earliest", "shortest", "longest", "fastest", "slowest",
    "biggest", "smallest", "largest", "nearest", "closest", "furthest", "farthest",
    "newer", "older", "earlier", "shorter", "longer", "faster", "slower", "bigger",
    "smaller", "larger", "recent", "final", "remaining", "most", "least", "best", "worst",
    "beeping", "beep", "ringing", "ring", "buzzing", "buzz", "chiming", "chime",
    "sounding", "sound", "flashing", "blinking", "vibrating", "vibrate", "going",
    "expired", "finished", "done", "overdue", "pending", "stopped", "silenced",
    # Courtesy and filler words after a name
    "too", "as", "well", "please", "thanks", "thank", "cheers",
    "mate", "yeah", "yes", "yep", "ok", "okay", "asap",
    "a", "an", "the",
})
_ORDINAL_TOKEN = re.compile(r"^\d+(?:st|nd|rd|th)$")
_LABEL_PUNCT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9' -]*$")

_SET_VERB = r"(?:set|start|run|put\s+on|create|make|give\s+(?:me|us))"

_SET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "set a timer called/named/labeled pasta for 10 minutes"
    re.compile(
        _LEAD
        + _SET_VERB + r"\s+(?:(?:a|an|one)\s+)?(?:countdown\s+)?timer\s+"
        + r"(?:called|named|labeled|labelled)\s+(?P<label>.+?)\s+for\s+(?P<dur>.+?)"
        + _TAIL,
        re.IGNORECASE,
    ),
    # "set a timer for 5 minutes called/named/labeled/for pasta"
    re.compile(
        _LEAD
        + _SET_VERB + r"\s+(?:(?:a|an|one)\s+)?(?:countdown\s+)?timer\s+"
        + r"(?:for\s+)?(?P<dur>.+?)\s+(?:called|named|labeled|labelled|for)\s+(?P<label>.+?)"
        + _TAIL,
        re.IGNORECASE,
    ),
    # "set a 5 minute timer called/named/labeled/for pasta"
    re.compile(
        _LEAD
        + _SET_VERB + r"\s+(?:(?:a|an|one)\s+)?(?P<dur>.+?)\s+"
        + r"(?:countdown\s+)?timer\s+(?:called|named|labeled|labelled|for)\s+(?P<label>.+?)"
        + _TAIL,
        re.IGNORECASE,
    ),
    # "set a timer for 5 minutes" / "timer for 5 minutes"
    re.compile(
        _LEAD
        + r"(?:" + _SET_VERB + r"\s+)?(?:(?:a|an|one)\s+)?(?:countdown\s+)?timer\s+"
        + r"for\s+(?P<dur>.+?)"
        + _TAIL,
        re.IGNORECASE,
    ),
    # "set a pasta timer for 5 minutes"
    re.compile(
        _LEAD
        + _SET_VERB + r"\s+(?:(?:a|an|one)\s+)?(?P<label>.+?)\s+"
        + r"(?:countdown\s+)?timer\s+for\s+(?P<dur>.+?)"
        + _TAIL,
        re.IGNORECASE,
    ),
    # "set a 5 minute timer"
    re.compile(
        _LEAD
        + _SET_VERB + r"\s+(?:(?:a|an|one)\s+)?(?P<dur>.+?)\s+"
        + r"(?:countdown\s+)?timer"
        + _TAIL,
        re.IGNORECASE,
    ),
    # "set a 5 minute pasta timer"
    re.compile(
        _LEAD
        + _SET_VERB + r"\s+(?:(?:a|an|one)\s+)?"
        + r"(?P<dur>.+?\b(?:second|sec|minute|min|hour|hr)s?)\s+"
        + r"(?P<label>[A-Za-z][A-Za-z' -]*?)\s+timer"
        + _TAIL,
        re.IGNORECASE,
    ),
    # "give me 5 minutes on the clock" / "put 10 minutes on the timer for tea". A verb is required: sports talk says
    # "two minutes on the clock".
    re.compile(
        _LEAD
        + r"(?:give\s+(?:me|us)|put|set|start)\s+(?P<dur>.+?)\s+on\s+the\s+(?:clock|timer)"
        + r"(?:\s+(?:called|named|labeled|labelled|for)\s+(?P<label>.+?))?"
        + _TAIL,
        re.IGNORECASE,
    ),
    # "count down 10 minutes" / "start a countdown for 5 minutes" / "countdown for 5 minutes"
    re.compile(
        _LEAD
        + r"(?:(?:start|set|run)\s+(?:(?:a|an|one)\s+)?)?count\s*down(?:\s+for)?\s+(?P<dur>.+?)"
        + r"(?:\s+(?:called|named|labeled|labelled|for)\s+(?P<label>.+?))?"
        + _TAIL,
        re.IGNORECASE,
    ),
    # "start a 5 minute countdown"
    re.compile(
        _LEAD
        + _SET_VERB + r"\s+(?:(?:a|an|one)\s+)?(?P<dur>.+?)\s+countdown"
        + r"(?:\s+(?:called|named|labeled|labelled|for)\s+(?P<label>.+?))?"
        + _TAIL,
        re.IGNORECASE,
    ),
)

_QUERY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(_LEAD + r"how\s+much\s+time\s+(?:is\s+)?(?:left|remaining)" + _TAIL, re.IGNORECASE),
    re.compile(
        _LEAD
        + r"how\s+(?:long|much\s+time)(?:\s+is)?(?:\s+(?:left|remaining))?\s+on\s+(?:the|my|our)\s+"
        + r"(?:(?P<label>.+?)\s+)?timers?"
        + _TAIL,
        re.IGNORECASE,
    ),
    re.compile(
        _LEAD
        + r"(?:what(?:'s|\s+is)\s+)?(?:the\s+)?(?:time\s+)?(?:left|remaining)\s+on\s+(?:the|my|our)\s+"
        + r"(?:(?P<label>.+?)\s+)?timers?"
        + _TAIL,
        re.IGNORECASE,
    ),
    re.compile(
        _LEAD + r"check\s+(?:the|my|our)\s+(?:(?P<label>.+?)\s+)?timers?" + _TAIL,
        re.IGNORECASE,
    ),
    re.compile(
        _LEAD
        + r"when\s+(?:does|will|is)\s+(?:the|my|our)\s+(?:(?P<label>.+?)\s+)?timer\s+"
        + r"(?:go(?:ing)?\s+off|done|finish|end|up|ring)"
        + _TAIL,
        re.IGNORECASE,
    ),
    re.compile(
        _LEAD
        + r"(?:is|are)\s+(?:the|my|our)\s+(?:(?P<label>.+?)\s+)?timers?\s+(?:still\s+)?(?:running|going|on|set)"
        + _TAIL,
        re.IGNORECASE,
    ),
)

_LIST_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        _LEAD
        + r"(?:list|show|tell\s+me)\s+(?:all\s+(?:of\s+)?)?(?:the\s+|my\s+|our\s+)?"
        + r"(?:running\s+|active\s+|current\s+)?timers"
        + _TAIL,
        re.IGNORECASE,
    ),
    re.compile(
        _LEAD
        + r"(?:what|which)\s+(?:running\s+|active\s+)?timers"
        + r"(?:\s+(?:do\s+(?:i|we)\s+have|are\s+(?:running|set|going|active|on)))?"
        + _TAIL,
        re.IGNORECASE,
    ),
    re.compile(
        _LEAD
        + r"(?:do\s+(?:i|we)\s+have|are\s+there)\s+any\s+(?:running\s+|active\s+)?timers"
        + r"(?:\s+(?:running|set|going|on))?"
        + _TAIL,
        re.IGNORECASE,
    ),
    re.compile(
        _LEAD
        + r"how\s+many\s+timers(?:\s+(?:do\s+(?:i|we)\s+have|are\s+(?:running|set|going|active|on)))?"
        + _TAIL,
        re.IGNORECASE,
    ),
)

_CANCEL_ALL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        _LEAD
        + r"(?:cancel|stop|clear|delete|remove|end|kill|turn\s+off)\s+"
        + r"(?:all\s+(?:of\s+)?(?:the\s+|my\s+|our\s+)?|the\s+|my\s+|our\s+)?timers"
        + _TAIL,
        re.IGNORECASE,
    ),
)
# "cancel the timer" is deliberately not here: with no name the tool cancels every timer, and there may be several.

_CANCEL_LABELED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        _LEAD
        + r"(?:cancel|stop|clear|delete|remove|end|kill|turn\s+off)\s+"
        + r"(?:the|my|our)\s+timer\s+(?:called|named|labeled|labelled|for)\s+(?P<label>.+?)"
        + _TAIL,
        re.IGNORECASE,
    ),
    re.compile(
        _LEAD
        + r"(?:cancel|stop|clear|delete|remove|end|kill|turn\s+off)\s+"
        + r"(?:the|my|our)\s+(?P<label>.+?)\s+timer"
        + _TAIL,
        re.IGNORECASE,
    ),
    re.compile(
        _LEAD
        + r"(?:cancel|stop|clear|delete|remove|end|kill|turn\s+off)\s+"
        + r"(?:a\s+)?(?P<label>.+?)\s+timer"
        + _TAIL,
        re.IGNORECASE,
    ),
)


def _parse_strict_duration(raw: str) -> int | None:
    """Parse a full duration phrase into positive whole seconds, or return ``None``."""
    text = raw.strip().lower()
    if not text:
        return None
    # "half an hour and 5 minutes": as minutes, the half hour would read as the same unit said twice.
    text = re.sub(r"\b(?:half an|a half|half a|half) hour(?=\s*(?:,|and\b))", "0.5 hours", text)
    for pat, rep in _FRACTIONS:
        text = re.sub(pat, rep, text)
    text = re.sub(r"\b(?:a\s+)?couple(?:\s+of)?\b", "couple", text)
    segments = re.split(r"\s*(?:,\s*and\s+|,\s*|\s+and\s+)\s*", text)
    total = 0.0
    seen_units: set[str] = set()
    for seg in segments:
        if not seg:
            return None
        pos = 0
        while pos < len(seg):
            while pos < len(seg) and seg[pos].isspace():
                pos += 1
            if pos >= len(seg):
                break
            match = _DURATION_CHUNK.match(seg, pos)
            if match is None:
                return None
            unit_key = match.group("unit").lower()
            canon = _UNIT_CANON[unit_key]
            if canon in seen_units:
                return None
            seen_units.add(canon)
            tens = match.group("tens")
            num_tok = match.group("num").lower()
            tokens = [tens.lower(), num_tok] if tens else [num_tok]
            value = _count(tokens)
            if value is None:
                return None
            if tens and value == _count([num_tok]):
                return None
            total += value * _UNIT[unit_key]
            pos = match.end()
    if not seen_units or not 0 < total <= MAX_SPOKEN_SECONDS:
        return None
    seconds = round(total)
    return seconds if seconds > 0 else None


def _clean_label(raw: str) -> str | None:
    """Validate and normalize a short timer label; return ``None`` if unsafe or multi-word junk."""
    label = " ".join(raw.strip().split())
    if not label or len(label) > 40 or not _LABEL_PUNCT.fullmatch(label):
        return None
    words = [w.lower() for w in re.findall(r"[A-Za-z0-9'-]+", label)]
    if not words or len(words) > 4:
        return None
    # A hyphenated word is read part by part too: "5-minute pasta" is a duration, not a name.
    parts = [part for w in words for part in (w, *w.split("-"))]
    if any(part in _BAD_LABEL_WORDS or _ORDINAL_TOKEN.match(part) for part in parts):
        return None
    return label


def _clean_optional_query_label(raw: str | None) -> bool:
    """Accept an optional timer label in query phrases (allowing durations like '5 minute' too)."""
    if raw is None:
        return True
    cleaned = raw.strip()
    if not cleaned:
        return True
    return _parse_strict_duration(cleaned) is not None or _clean_label(cleaned) is not None


def _clean_cancel_label(raw: str) -> str | None:
    """Normalize a cancel target: either a duration ('5 minutes') or a validated timer label ('pasta')."""
    dur = _parse_strict_duration(raw)
    if dur is not None:
        return describe_duration(dur)
    return _clean_label(raw)


def _one_spaced(text: str) -> str:
    """The patterns above take seconds on a long run of spaces."""
    return " ".join(text.split())


_SPORT_OR_ASIDE = re.compile(r"on\s+the\s+(?:clock|timer)|count\s*down", re.I)
_ASKING_FOR_IT = re.compile(r"^\W*(?:(?:hey|ok|okay)\W+)?(?:can|could|will|would)\s+you\b", re.I)
# "give me a second on the clock" means "hang on".
_HANG_ON = re.compile(r"\bgive\s+(?:me|us)\s+(?:just\s+)?(?:a|one)\s+(?:sec|second|minute|min|moment)\s+on\s+the\b", re.I)


def parse_set_timer_args(text: str) -> dict[str, int | str] | None:
    """Parse a single whole-utterance timer-setting request without a model."""
    stripped = _one_spaced(text)
    if not stripped or _NEGATION.search(stripped) or timer_intent(stripped.replace("-", " ")) != "set":
        return None
    if _SPORT_OR_ASIDE.search(stripped) and (
        _HANG_ON.search(stripped) or (stripped.endswith("?") and not _ASKING_FOR_IT.search(stripped))
    ):
        return None
    for pattern in _SET_PATTERNS:
        match = pattern.fullmatch(stripped)
        if match is None:
            continue
        seconds = _parse_strict_duration(match.group("dur"))
        if seconds is None:
            continue
        raw_label = match.groupdict().get("label")
        if raw_label is None:
            return {"seconds": seconds}
        label = _clean_label(raw_label)
        if label is None:
            continue
        return {"seconds": seconds, "label": label}
    return None


def parse_query_timer_args(text: str) -> dict[str, object] | None:
    """Parse a single whole-utterance timer-status query without a model."""
    stripped = _one_spaced(text)
    if not stripped or _NEGATION.search(stripped):
        return None
    for pattern in _QUERY_PATTERNS:
        match = pattern.fullmatch(stripped)
        if match is not None and _clean_optional_query_label(match.groupdict().get("label")):
            return {}
    return None


def parse_list_timers_args(text: str) -> dict[str, object] | None:
    """Parse a single whole-utterance list-timers request without a model."""
    stripped = _one_spaced(text)
    if not stripped or _NEGATION.search(stripped):
        return None
    for pattern in _LIST_PATTERNS:
        if pattern.fullmatch(stripped) is not None:
            return {}
    return None


def parse_cancel_timer_args(text: str) -> dict[str, str] | None:
    """Parse a single whole-utterance cancel-timer request without a model."""
    stripped = _one_spaced(text)
    if not stripped or _NEGATION.search(stripped):
        return None
    for pattern in _CANCEL_ALL_PATTERNS:
        if pattern.fullmatch(stripped) is not None:
            return {}
    for pattern in _CANCEL_LABELED_PATTERNS:
        match = pattern.fullmatch(stripped)
        if match is None:
            continue
        label = _clean_cancel_label(match.group("label"))
        if label is not None:
            return {"label": label}
    return None


# What code does not read whole goes to a form: code finds the candidate lengths and names, the decision model picks.
# It acts only when every word is a picked value or one of these, so nothing said is dropped.
_COURTESY = "please hey hi ok okay just can could would will you thanks thank now right the a an my our"
_SET_WORDS = frozenset(
    f"{_COURTESY} i i'd me us let let's set start run put give make create get need want like have to begin kick off up going "
    "on for of from timer countdown count down clock time called named labeled labelled".split()
)
_CANCEL_WORDS = frozenset(
    f"{_COURTESY} cancel stop clear delete remove end kill turn off get rid of scrap that for called named labeled "
    "labelled timer countdown".split()
)
_ONE_TIMER = re.compile(r"\b(?:one|another|new)\s+(?=(?:countdown\s+)?(?:timer|countdown)\b)", re.IGNORECASE)
_SET_CUE = re.compile(r"\b(?:timer|countdown|count\s+down|clock)\b|^\W*(?:(?:please|hey|ok|okay|can\s+you|could\s+you)\W+)*time\b", re.I)
# A statement or a question about a timer has these words too: only a sentence that opens as a request is one.
_OPENING = r"^\W*(?:(?:please|hey|hi|ok|okay|just|thanks|um|uh|now|right)\W+)*"
_YOU = r"(?:(?:can|could|will|would)\s+you\W+(?:(?:please|just)\W+)*)?"
_SET_REQUEST = re.compile(
    _OPENING + r"(?:for\s+(?:the\s+|my\s+|our\s+)?[\w'-]+\s+)?(?:"
    + _YOU + r"(?:set|start|run|put|give|make|create|get(?!\s+going)|kick\s+off|count)\b"
    r"|(?:can|could)\s+(?:i|we)\s+(?:please\s+)?(?:have|get)\b"
    r"|(?:i|we)\s+(?:need|want)\b|(?:i'd|we'd|i\s+would|we\s+would)\s+like\b"
    r"|let\s+me\s+(?:have|set|get)\b|let'?s\s+(?:have|set|get|start)\b"
    r"|time\s+(?=(?:me|for|a|an|\d+|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty|half|ninety)\b)"
    r")",
    re.I,
)
# Or the timer itself first ("five minute timer please"), read with its length and name taken out.
_TIMER_FIRST = re.compile(_OPENING + r"(?:(?:a|an|another|one|new)\s+)*(?:countdown\s+)?(?:timer|countdown)\b", re.I)
_CANCEL_REQUEST = re.compile(
    _OPENING + _YOU + r"(?:(?:please|just)\W+)?"
    # "off for five minutes" is a pause, which is not cancelling.
    r"(?:cancel|stop|clear|delete|remove|end|kill|scrap|get\s+rid\s+of|turn\b(?=.*\boff\b(?!\s+for\b)))\b",
    re.I,
)
_HOLD_ON = re.compile(r"\b(?:a|one)\s+(?:sec|second|moment|minute|min)\s+on\s+the\b", re.I)
_NOUN = re.compile(r"\b(?:timer|countdown)\b", re.I)
_NAME_AFTER = re.compile(r"\b(?:for|called|named|labeled|labelled)\s+(?:(?:the|my|our|a|an)\s+)?", re.I)
_QUANTITY = re.compile(r"\d|\b(?:half|quarter|couple|few|seconds?|secs?|minutes?|mins?|hours?|hrs?)\b", re.I)


def _label_words(words: list[str]) -> list[str]:
    """The leading words that could be a timer's name."""
    out: list[str] = []
    for word in words[:4]:
        low = word.lower()
        if low in _SET_WORDS or low in _CANCEL_WORDS or _clean_label(word) is None or _QUANTITY.search(word) or parse_number_text(low) is not None:
            break
        out.append(word)
    return out


def _timer_names(text: str) -> list[Candidate]:
    """Names the sentence may give a timer: after "for" or "called", or just before "timer"."""
    spans = [_label_words(re.findall(r"[A-Za-z0-9'-]+", text[m.end():])) for m in _NAME_AFTER.finditer(text)]
    for m in _NOUN.finditer(text):
        spans.append(_label_words(re.findall(r"[A-Za-z0-9'-]+", text[: m.start()])[::-1])[::-1])
    said = dict.fromkeys(" ".join(words) for words in spans if words)
    return [Candidate(name, name, name) for name in said if _clean_label(name) is not None]


def _cancel_targets(text: str, _ctx: FormContext) -> list[Candidate]:
    return [
        *(Candidate(describe_duration(c.value), c.said, describe_duration(c.value)) for c in duration_candidates(text)),
        *_timer_names(text),
    ]


_SET_FORM = Form(
    name="timer_set",
    fields=(
        Field(
            "seconds", FieldType.DURATION, "How long should I set the timer for?",
            limits=FieldLimits(min_value=1, max_value=MAX_SPOKEN_SECONDS),
            description="Which length should a new timer run for? None if no new timer is being asked for.",
            candidates=duration_candidates,
        ),
        Field(
            "label", FieldType.NAME, "What should I call the timer?", required=False,
            limits=FieldLimits(max_length=40, max_words=4),
            description="Which words name the new timer? None if it has no name.",
            candidates=lambda text, _c: _timer_names(text),
        ),
    ),
)

_CANCEL_FORM = Form(
    name="timer_cancel",
    fields=(
        Field(
            "label", FieldType.NAME, "Which timer should I cancel?",
            limits=FieldLimits(max_length=40, max_words=8),
            description="Which one timer is to be cancelled? None if no timer is to be cancelled, or it is not clear which.",
            candidates=_cancel_targets,
        ),
    ),
)


# "just a minute" asks us to wait. A bare "one minute" is an answer; a second or a moment never is.
_WAIT_ANSWER = re.compile(
    r"^(?:(?:(?:um+|uh+|er|hmm|ok|okay|yeah|just|wait|hang\s+on|hold\s+on|give\s+(?:me|us))\b[\s,]*)+(?:a|one)\s+(?:minute|min)"
    r"|(?:(?:um+|uh+|er|hmm|ok|okay|yeah|just|wait|hang\s+on|hold\s+on|give\s+(?:me|us))\b[\s,]*)*(?:a|one)\s+(?:sec|second|moment))"
    r"(?:[\s,]+please)?[\s.!?]*$",
    re.I,
)
# A timer that is going off or is up is news about one, not a request for one.
_RINGING = re.compile(r"\bgoing\s+off\b|\b(?:timer|countdown)\s+(?:off\b|up\b(?!\s+for\b))", re.I)
_ANSWER_LEAD = re.compile(r"^(?:(?:for|make\s+it|um+|uh+|er|hmm|ok|okay|just)\b[\s,]*)+", re.I)
_ANSWER_TAIL = re.compile(r"(?:[\s,]+(?:please|thanks|thank\s+you|for\s+me))*[\s.!?]*$", re.I)
_ANSWER_NAME = re.compile(r"^(?P<length>.+?)[\s,]+for\s+(?:(?:the|my|our|a|an)\s+)?(?P<name>[A-Za-z][A-Za-z' -]*)$", re.I)
_UNIT_ONLY = re.compile(r"^(?:seconds?|secs?|minutes?|mins?|hours?|hrs?)$", re.I)


def _answer(text: str) -> dict[str, int | str] | None:
    """The answer to "how long?": ``seconds`` (and perhaps ``label``), a ``number`` with no unit, a ``unit`` alone, or ``wait``."""
    if _WAIT_ANSWER.match(_one_spaced(text)) or WAIT_ONLY_RE.match(text):
        return {"wait": 1}
    bare = _ANSWER_TAIL.sub("", _ANSWER_LEAD.sub("", _one_spaced(text)))
    if _UNIT_ONLY.match(bare):
        return {"unit": bare.lower()}
    if bare.lower() not in ("a", "an") and parse_number_text(bare) is not None:
        return {"number": bare.lower()}
    if (seconds := _parse_strict_duration(bare)) is not None:
        return {"seconds": seconds}
    if (m := _ANSWER_NAME.match(bare)) is None or (seconds := _parse_strict_duration(m.group("length"))) is None:
        return None
    name = _clean_label(m.group("name"))
    return None if name is None else {"seconds": seconds, "label": name}


def _answered(call: FormTurnCall) -> FormTurnOutcome | None:
    open_form = call.store.peek(call.ctx.key)
    answer = _answer(call.text)
    if open_form is None or open_form.form_name != _SET_FORM.name or answer is None:
        return None
    if "wait" in answer:  # the question stays open, and its time starts again
        return Ask(question="Okay.", form=call.store.put(call.ctx.key, open_form.with_changes({})))
    values = dict(open_form.values)
    number = values.pop("number", None)
    if "number" in answer:  # "five": five of what is not said, so it is asked and never assumed
        said = answer["number"]
        stored = call.store.put(call.ctx.key, open_form.with_changes({"number": said}))
        return Ask(question=f"Is that {said} seconds, minutes or hours?", form=stored)
    if "unit" in answer:
        seconds = None if number is None else _parse_strict_duration(f"{number} {answer['unit']}")
        if seconds is None:
            return None
        answer = {"seconds": seconds}
    if values.get("label") and answer.get("label", values["label"]) != values["label"]:
        return None  # another timer's name: not the answer to this one
    call.store.clear(call.ctx.key)
    return Ready({**values, **answer})


def _is_request(text: str, said: list[str]) -> bool:
    bare = text
    for words in sorted(said, key=len, reverse=True):
        bare = re.sub(rf"(?<!\w){re.escape(words)}(?!\w)[\s-]*", "", bare, count=1)
    return bool(_SET_REQUEST.search(text) or _TIMER_FIRST.search(bare))


def _set_turn(call: FormTurnCall) -> FormTurnOutcome | None:
    if call.open_only:
        return _answered(call)
    if (args := parse_set_timer_args(call.text)) is not None:
        call.store.clear(call.ctx.key)
        return Ready(args)
    text = _one_spaced(call.text).replace("\u2019", "'")
    plain = _ONE_TIMER.sub("", text)
    durations = duration_candidates(text)
    said = [c.said for c in (*durations, *_timer_names(text))]
    if (
        not _SET_CUE.search(text)
        or not _is_request(text, said)
        or _HOLD_ON.search(text)
        or _RINGING.search(text)
        or len(durations) > 1
        # Every other word must be a name or known: checked before the model is asked anything.
        or unaccounted(plain, said, _SET_WORDS)
    ):
        return HandOn("not_a_plain_timer", mine=False)
    call.store.clear(call.ctx.key)
    outcome = fill_form(
        _SET_FORM, text, ctx=call.ctx, store=call.store, decision_client=call.decision_client,
        handons=call.handons, allow_ask=not durations,
    )
    if isinstance(outcome, HandOn):
        return HandOn(outcome.reason, mine=False)
    values = outcome.args if isinstance(outcome, Ready) else outcome.form.values
    used = [c.said for c in durations] + ([str(values["label"])] if "label" in values else [])
    if unaccounted(plain, used, _SET_WORDS):  # a name was said and not picked
        call.store.clear(call.ctx.key)
        return HandOn("unplaced_words", mine=False)
    return outcome


def _cancel_turn(call: FormTurnCall) -> FormTurnOutcome | None:
    if call.open_only:
        return None
    if (args := parse_cancel_timer_args(call.text)) is not None:
        call.store.clear(call.ctx.key)
        return Ready(args)
    text = _one_spaced(call.text).replace("\u2019", "'")
    # Without one named timer the tool cancels every timer, so this path always has a name or does nothing.
    targets = _cancel_targets(text, call.ctx)
    if not (_NOUN.search(text) and _CANCEL_REQUEST.search(text)) or unaccounted(text, [c.said for c in targets], _CANCEL_WORDS):
        return HandOn("not_a_plain_cancel", mine=False)
    outcome = fill_form(
        _CANCEL_FORM, text, ctx=call.ctx, store=call.store, decision_client=call.decision_client,
        handons=call.handons, allow_ask=False,
    )
    if not isinstance(outcome, Ready):
        return HandOn("which_timer", mine=False)
    said = [c.said for c in targets if c.value == outcome.args["label"]]
    return HandOn("unplaced_words", mine=False) if unaccounted(text, said, _CANCEL_WORDS) else outcome


SET_TIMER_FORM = Form(
    name=_SET_FORM.name, fields=_SET_FORM.fields, run_turn=_set_turn, picked_only=True,
    stop_closes=True, clear_on_other_turn=True, is_full_request=lambda text: _answer(text) is None,
)
CANCEL_TIMER_FORM = Form(name=_CANCEL_FORM.name, fields=_CANCEL_FORM.fields, run_turn=_cancel_turn, picked_only=True)


SET_TIMER_ROUTE = Skill(
    name="timer_set",
    tool="set_timer",
    description="Set a single countdown timer for a duration, optionally with a short name.",
    examples=("set a timer for 5 minutes", "set a 10 minute pasta timer", "start a timer for half an hour"),
    read_args=parse_set_timer_args,
    form=SET_TIMER_FORM,
    run=None,
    speak=speak_tool_result,
    cap=Cap.TIMERS,
    changes=True,
    egress=False,
    allow_private=False,
    allow_guest=True,
    allow_child=True,
    llm=SkillLlm.SOMETIMES,
    decision_model=True,
)

QUERY_TIMER_ROUTE = Skill(
    name="timer_query",
    tool="query_timer",
    description="Check how much time is left on the running timers.",
    examples=("how long is left on the timer?", "check my timer", "is my pasta timer still running?"),
    read_args=parse_query_timer_args,
    run=None,
    speak=speak_tool_result,
    cap=Cap.TIMERS,
    changes=False,
    egress=False,
    allow_private=False,
    allow_guest=True,
    allow_child=True,
    llm=SkillLlm.SOMETIMES,
    decision_model=True,
)

LIST_TIMERS_ROUTE = Skill(
    name="timer_list",
    tool="list_timers",
    description="List all currently running timers.",
    examples=("list my timers", "what timers are running?", "are there any timers set?"),
    read_args=parse_list_timers_args,
    run=None,
    speak=speak_tool_result,
    cap=Cap.TIMERS,
    changes=False,
    egress=False,
    allow_private=False,
    allow_guest=True,
    allow_child=True,
    llm=SkillLlm.SOMETIMES,
    decision_model=True,
)

CANCEL_TIMER_ROUTE = Skill(
    name="timer_cancel",
    tool="cancel_timer",
    description="Cancel all running timers or a single timer by name or length.",
    examples=("cancel the pasta timer", "cancel all timers", "stop the 5 minute timer"),
    read_args=parse_cancel_timer_args,
    form=CANCEL_TIMER_FORM,
    run=None,
    speak=speak_tool_result,
    cap=Cap.TIMERS,
    changes=True,
    egress=False,
    allow_private=False,
    allow_guest=True,
    allow_child=True,
    llm=SkillLlm.SOMETIMES,
    decision_model=True,
)

TIMER_ROUTES: tuple[Skill, ...] = (
    SET_TIMER_ROUTE,
    QUERY_TIMER_ROUTE,
    LIST_TIMERS_ROUTE,
    CANCEL_TIMER_ROUTE,
)
