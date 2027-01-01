"""Unit conversions and simple arithmetic, worked out by code.

The whole sentence has to be one of a few plain shapes; anything else returns ``None`` so that the turn goes on. A question of
a plain shape that has no single answer (cups into grams, a division by zero, adding mixed with multiplying) is refused in
words instead of guessed. Numbers are exact fractions, and "about" is said whenever the spoken number is rounded.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from onmysayso_tools.skill_spec import Skill, SkillLlm, SkillResult, SkillStatus
from onmysayso_voice.speakerid.access import Cap

MAX_QUESTION = 200
_LIMIT = 10**15


@dataclass(frozen=True)
class Answer:
    text: str
    ok: bool = True


@dataclass(frozen=True)
class _Unit:
    kind: str  # length, weight, volume, time or temperature
    one: str
    many: str
    size: Fraction = Fraction(1)  # in metres, grams, litres or seconds
    us: bool = False  # a US kitchen or liquid measure: an imperial one of the same name differs


def _F(text: str) -> Fraction:
    return Fraction(text)


_GALLON = _F("3.785411784")
_POUND = _F("453.59237")

# key -> (unit, the ways it is said)
_TABLE: tuple[tuple[str, _Unit, str], ...] = (
    ("mm", _Unit("length", "millimeter", "millimeters", _F("0.001")), "millimeter millimetre mm"),
    ("cm", _Unit("length", "centimeter", "centimeters", _F("0.01")), "centimeter centimetre cm"),
    ("m", _Unit("length", "meter", "meters"), "meter metre"),
    ("km", _Unit("length", "kilometer", "kilometers", _F("1000")), "kilometer kilometre km"),
    ("in", _Unit("length", "inch", "inches", _F("0.0254")), "inch inches"),
    ("ft", _Unit("length", "foot", "feet", _F("0.3048")), "foot feet"),
    ("yd", _Unit("length", "yard", "yards", _F("0.9144")), "yard"),
    ("mi", _Unit("length", "mile", "miles", _F("1609.344")), "mile"),
    ("mg", _Unit("weight", "milligram", "milligrams", _F("0.001")), "milligram mg"),
    ("g", _Unit("weight", "gram", "grams"), "gram"),
    ("kg", _Unit("weight", "kilogram", "kilograms", _F("1000")), "kilogram kilo kg"),
    ("oz", _Unit("weight", "ounce", "ounces", _POUND / 16), "ounce oz"),
    ("lb", _Unit("weight", "pound", "pounds", _POUND), "pound lb lbs"),
    ("st", _Unit("weight", "stone", "stone", _POUND * 14), "stone"),
    ("ton", _Unit("weight", "US ton", "US tons", _POUND * 2000), "ton"),
    ("t", _Unit("weight", "metric ton", "metric tons", _F("1000000")), "tonne"),
    ("ml", _Unit("volume", "milliliter", "milliliters", _F("0.001")), "milliliter millilitre ml"),
    ("l", _Unit("volume", "liter", "liters"), "liter litre"),
    ("tsp", _Unit("volume", "teaspoon", "teaspoons", _GALLON / 768, us=True), "teaspoon tsp"),
    ("tbsp", _Unit("volume", "tablespoon", "tablespoons", _GALLON / 256, us=True), "tablespoon tbsp"),
    ("floz", _Unit("volume", "fluid ounce", "fluid ounces", _GALLON / 128, us=True), "fluid_ounce fl_oz"),
    ("cup", _Unit("volume", "cup", "cups", _GALLON / 16, us=True), "cup"),
    ("pt", _Unit("volume", "pint", "pints", _GALLON / 8, us=True), "pint"),
    ("qt", _Unit("volume", "quart", "quarts", _GALLON / 4, us=True), "quart"),
    ("gal", _Unit("volume", "gallon", "gallons", _GALLON, us=True), "gallon"),
    ("s", _Unit("time", "second", "seconds"), "second"),
    ("min", _Unit("time", "minute", "minutes", _F("60")), "minute"),
    ("h", _Unit("time", "hour", "hours", _F("3600")), "hour"),
    ("d", _Unit("time", "day", "days", _F("86400")), "day"),
    ("wk", _Unit("time", "week", "weeks", _F("604800")), "week"),
    ("f", _Unit("temperature", "degree Fahrenheit", "degrees Fahrenheit"), "fahrenheit degrees_fahrenheit degree_fahrenheit degrees_f"),
    ("c", _Unit("temperature", "degree Celsius", "degrees Celsius"),
     "celsius centigrade degrees_celsius degree_celsius degrees_centigrade degrees_c"),
    ("k", _Unit("temperature", "kelvin", "kelvin"), "kelvin degrees_kelvin"),
    ("deg", _Unit("temperature", "degree", "degrees"), "degree"),
)
UNITS: Mapping[str, _Unit] = {key: unit for key, unit, _ in _TABLE}
_SPOKEN: dict[str, str] = {}
for _key, _unit, _words in _TABLE:
    for _word in _words.split():
        _word = _word.replace("_", " ")
        _SPOKEN[_word] = _key
        if _word.isalpha() and len(_word) >= 3 and _word not in ("inches", "feet", "celsius", "kelvin", "lbs"):
            _SPOKEN[_word + "s"] = _key
_SPOKEN["fluid ounces"] = "floz"
_UNIT = "(?:" + "|".join(sorted((re.escape(w) for w in _SPOKEN), key=len, reverse=True)) + ")"

_SMALL = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2)}
_SCALES = {"thousand": 1000, "million": 10**6, "billion": 10**9}
_PARTS = {"half": Fraction(1, 2), "a half": Fraction(1, 2), "one half": Fraction(1, 2), "a third": Fraction(1, 3),
          "one third": Fraction(1, 3), "two thirds": Fraction(2, 3), "a quarter": Fraction(1, 4), "one quarter": Fraction(1, 4),
          "three quarters": Fraction(3, 4)}
_PART = "(?:" + "|".join(sorted(_PARTS, key=len, reverse=True)) + ")"


def _cardinal(words: list[str]) -> int | None:
    """A whole number in words, or ``None`` when the words are not one well-formed number ("five five", "twenty twelve")."""
    total = group = 0
    last = ""  # what kind of word came before: small, teen, tens, hundred, scale, and
    used_scale = 10**12
    for i, word in enumerate(words):
        if word in ("a", "an") and i == 0 and len(words) > 1 and (words[1] == "hundred" or words[1] in _SCALES):
            group, last = 1, "small"
        elif word in _SMALL:
            value = _SMALL[word]
            if last in ("small", "teen") or (last == "tens" and not 0 < value < 10) or (value == 0 and len(words) > 1):
                return None
            group, last = group + value, "teen" if value >= 10 else "small"
        elif word in _TENS:
            if last in ("small", "teen", "tens"):
                return None
            group, last = group + _TENS[word], "tens"
        elif word == "dozen" and i == 1 and words[0] in ("a", "one") and len(words) == 2:
            return 12
        elif word == "a" and words[i + 1 :] == ["dozen"] and i == 0:
            group, last = 0, "and"
        elif word == "hundred":
            if not 0 < group < 100:
                return None
            group, last = group * 100, "hundred"
        elif word in _SCALES:
            if not group or _SCALES[word] >= used_scale:
                return None
            used_scale = _SCALES[word]
            total, group, last = total + group * used_scale, 0, "scale"
        elif word == "and" and last in ("hundred", "scale") and i + 1 < len(words):
            last = "and"
        else:
            return None
    return total + group if words else None


def _number(text: str) -> Fraction | None:
    """The whole of ``text`` as one number: digits, words, "three point five", "two and a half", "minus four"."""
    text = text.strip()
    for sign in ("minus ", "negative ", "- ", "-"):
        if text.startswith(sign):
            value = _number(text[len(sign) :]) if not text[len(sign) :].startswith(("minus ", "negative ", "-")) else None
            return None if value is None else -value
    if text in _PARTS:
        return _PARTS[text]
    if m := re.fullmatch(r"(.+?) and (a half|a quarter|a third|three quarters)", text):
        if m[1].split()[-1] in ("hundred", *_SCALES):  # "a million and a half" is a million and a half million
            return None
        whole = _number(m[1])
        return None if whole is None or whole.denominator != 1 or whole < 0 else whole + _PARTS[m[2]]
    if m := re.fullmatch(r"(?:(\d{1,9}) )?(\d{1,4})/(\d{1,4})", text):
        return None if not int(m[3]) else int(m[1] or 0) + Fraction(int(m[2]), int(m[3]))
    if m := re.fullmatch(r"(\d{1,12}(?:\.\d{1,9})?|\.\d{1,9})(?: (thousand|million|billion))?", text):
        return Fraction(m[1]) * _SCALES.get(m[2] or "", 1)
    words = text.split()
    if "point" in words:
        at = words.index("point")
        whole = _number(" ".join(words[:at])) if at else Fraction(0)
        digits = [_SMALL.get(w, 10) for w in words[at + 1 :]]
        if whole is None or whole.denominator != 1 or not 0 < len(digits) <= 9 or max(digits) > 9:
            return None
        return whole + Fraction(int("".join(map(str, digits))), 10 ** len(digits))
    value = _cardinal(words)
    return None if value is None else Fraction(value)


def _quantity(text: str) -> tuple[Fraction, str] | None:
    """"2 pounds", "half a cup", "a cup and a half": an amount and a unit key."""
    m = re.fullmatch(rf"(?P<num>.+?) (?P<unit>{_UNIT})(?P<more> and a (?:half|quarter))?", text)
    if m is None:
        return None
    num = m["num"]
    if num in ("a", "an", "one"):
        value = Fraction(1)
    else:
        part = re.fullmatch(rf"(?P<part>{_PART})(?: of)?(?: an?)?", num)
        value = _PARTS[part["part"]] if part else _number(re.sub(r" of an?$", "", num))
    if value is None:
        return None
    if m["more"]:
        if value.denominator != 1:
            return None
        value += _PARTS[m["more"].removeprefix(" and ")]
    return value, _SPOKEN[m["unit"]]


def _say_number(value: Fraction) -> tuple[str, bool]:
    """The number as spoken, and whether it was rounded."""
    size = abs(value)
    if size >= 1:
        places = 4 if (value * 10**4).denominator == 1 else 2
    else:
        places = 4 if (value * 10**4).denominator == 1 else 2 - math.floor(math.log10(float(size)))
    rounded = round(value, places)
    text = f"{float(rounded):,.{places}f}" if rounded.denominator != 1 else f"{rounded.numerator:,}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text, rounded != value


def _say_amount(value: Fraction, unit: _Unit) -> tuple[str, bool]:
    text, rounded = _say_number(value)
    return f"{text} {unit.one if text in ('1', '-1') else unit.many}", rounded


def _too_large(*values: Fraction) -> bool:
    return any(abs(v) >= _LIMIT or (v and abs(v) < Fraction(1, 10**9)) for v in values)


_RANGE = Answer("That number is too big or too small for me to say reliably.", ok=False)


def _convert(value: Fraction, source_key: str, target_key: str) -> Answer | None:
    source, target = UNITS[source_key], UNITS[target_key]
    assumed = ""
    # "ounces" beside a volume are fluid ounces
    if source_key == "oz" and target.kind == "volume":
        source_key, source = "floz", UNITS["floz"]
    if target_key == "oz" and source.kind == "volume":
        target_key, target = "floz", UNITS["floz"]
    if source_key == "deg":
        if target_key == "f":
            source_key, source = "c", UNITS["c"]
        elif target_key == "c":
            source_key, source = "f", UNITS["f"]
        elif target_key == "k":
            return Answer("Degrees of which scale, Fahrenheit or Celsius?", ok=False)
        else:
            return None
    if "deg" in (source_key, target_key):
        return None
    if source.kind != target.kind:
        return Answer(f"I can't turn {source.many} into {target.many}: one measures {source.kind} and the other {target.kind}.",
                      ok=False)
    if _too_large(value):
        return _RANGE
    if source.kind == "temperature":
        zero = _F("273.15")
        kelvin = (value - 32) * Fraction(5, 9) + zero if source_key == "f" else value + zero if source_key == "c" else value
        if kelvin < 0:
            return Answer("That is below absolute zero, so there is no such temperature.", ok=False)
        result = (kelvin - zero) * Fraction(9, 5) + 32 if target_key == "f" else kelvin - zero if target_key == "c" else kelvin
    else:
        if value < 0:
            return Answer("I can't convert a negative amount of that.", ok=False)
        result = value * source.size / target.size
        liquid = {"pt", "qt", "gal", "cup"}
        if source.us != target.us or (source.kind == "volume" and "floz" in (source_key, target_key)
                                      and {source_key, target_key} & liquid):
            assumed = "In US measures, "
    if _too_large(result):
        return _RANGE
    before, _ = _say_amount(value, source)
    after, rounded = _say_amount(result, target)
    verb = "is" if abs(value) <= 1 or source.kind == "temperature" else "are"
    return Answer(f"{assumed}{before} {verb} {'about ' if rounded else ''}{after}.")


def _normalize(text: str) -> str:
    s = text.lower().replace("\u2019", "'").strip().rstrip(".?! ")
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = s.replace(",", " ").replace("%", " percent ").replace("\u00b0", " degrees ")
    s = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", s)
    s = re.sub(r"([+*\u00d7\u00f7])", r" \1 ", s)
    s = " ".join(s.split())
    s = re.sub(r"^(?:(?:hey|okay|ok|so|please|can you|could you|would you|tell me) )+", "", s)
    return re.sub(r"(?: (?:please|thanks|thank you))+$", "", s)


_ASK = r"(?:(?:what is|what's|whats|how much is|how far is|how long is|how heavy is|how hot is|calculate|work out) )?"
_CONVERSIONS: tuple[re.Pattern[str], ...] = (
    re.compile(rf"how (?:many|much) (?P<to>{_UNIT}) (?:(?:are|is) )?(?:there )?(?:in|to) (?P<what>.+)"),
    re.compile(rf"how (?:many|much) (?P<to>{_UNIT}) (?:is|are|does) (?P<what>.+?)(?: make| equal)?"),
    re.compile(rf"(?:convert |{_ASK})(?P<what>.+?) (?:to|into|in|as) (?P<to>{_UNIT})"),
)
_OPERATOR = re.compile(r" (plus|\+|minus|-|times|multiplied by|x|\*|\u00d7|divided by|\u00f7|/) ")
_ADD = {"plus": 1, "+": 1, "minus": -1, "-": -1}
_DIVIDE = ("divided by", "\u00f7", "/")


def _arithmetic(s: str) -> Answer | None:
    s = re.sub(rf"^{_ASK}", "", s)
    if m := re.fullmatch(r"(?P<a>.+?) percent of (?P<b>.+)", s):
        percent, whole = _number(m["a"]), _number(m["b"])
        if percent is None or whole is None:
            return None
        return _result(f"{_say_number(percent)[0]} percent of {_say_number(whole)[0]}", percent * whole / 100, percent, whole)
    if m := re.fullmatch(rf"(?P<part>{_PART}) of (?P<b>.+)", s):
        whole = _number(m["b"])
        if whole is None:
            return None
        said = f"{m['part']} of {_say_number(whole)[0]}"
        return _result(said[0].upper() + said[1:], _PARTS[m["part"]] * whole, whole)
    pieces = _OPERATOR.split(s)
    if len(pieces) < 3:
        return None
    numbers = [_number(p) for p in pieces[::2]]
    values = [n for n in numbers if n is not None]
    if len(values) != len(numbers):
        return None
    operators = pieces[1::2]
    if len({op in _ADD for op in operators}) > 1:
        return Answer("That mixes adding with multiplying, so I won't guess which to do first. Ask me one step at a time.", ok=False)
    if _too_large(*values):
        return _RANGE
    total, said = values[0], _say_number(values[0])[0]
    for op, value in zip(operators, values[1:], strict=True):
        if op in _DIVIDE and not value:
            return Answer("I can't divide by zero.", ok=False)
        total = total + _ADD[op] * value if op in _ADD else total / value if op in _DIVIDE else total * value
        word = {1: "plus", -1: "minus"}[_ADD[op]] if op in _ADD else "divided by" if op in _DIVIDE else "times"
        said += f" {word} {_say_number(value)[0]}"
        if _too_large(total):
            return _RANGE
    return _result(said, total)


def _result(said: str, value: Fraction, *inputs: Fraction) -> Answer:
    if _too_large(value, *inputs):
        return _RANGE
    text, rounded = _say_number(value)
    return Answer(f"{said} is {'about ' if rounded else ''}{text}.")


def solve(question: str) -> Answer | None:
    """The answer or the refusal, and ``None`` when the words are not wholly one conversion or sum."""
    if len(question) > MAX_QUESTION:
        return None
    s = _normalize(question)
    for pattern in _CONVERSIONS:
        if m := pattern.fullmatch(s):
            if quantity := _quantity(m["what"]):
                return _convert(*quantity, _SPOKEN[m["to"]])
    return _arithmetic(s)


def _read_args(text: str) -> Mapping[str, Any] | None:
    return None if solve(text) is None else {"question": text}


def _run(args: Mapping[str, Any], _ctx: Any) -> SkillResult:
    question = args.get("question")
    answer = solve(question) if isinstance(question, str) else None
    if answer is None:
        return SkillResult(SkillStatus.REFUSED, reason="I can only do plain unit conversions and simple sums.")
    if not answer.ok:
        return SkillResult(SkillStatus.REFUSED, reason=answer.text)
    return SkillResult(SkillStatus.OK, value=answer.text)


def _speak(result: SkillResult) -> str:
    if result.status is SkillStatus.OK:
        return str(result.value)
    if result.status is SkillStatus.REFUSED and result.reason and not result.reason.startswith("refused:"):
        return result.reason
    return "I couldn't work that out."


CALCULATOR_SKILL = Skill(
    name="calculator",
    title="Conversions and Sums",
    description="Convert between units of measure (length, weight, volume, temperature, time) or work out a simple sum or "
    "percentage. Not money, dates or word problems. Pass the question in the speaker's own words.",
    examples=("how many tablespoons in a cup", "what is 18 percent of 64", "350 fahrenheit in celsius"),
    read_args=_read_args,
    run=_run,
    speak=_speak,
    cap=Cap.LOCAL_ANSWER,
    parameters={"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"],
                "additionalProperties": False},
    egress=False,
    allow_private=True,
    allow_guest=True,
    allow_child=True,
    llm=SkillLlm.NEVER,
    decision_model=True,
    gives_away=True,
)
