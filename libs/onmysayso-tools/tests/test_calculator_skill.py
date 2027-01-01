import pytest
from onmysayso_tools.calculator_skill import CALCULATOR_SKILL, solve
from onmysayso_tools.skill_spec import SkillResult, SkillStatus


@pytest.mark.parametrize(("words", "said"), [
    ("how many tablespoons in a cup", "1 cup is 16 tablespoons."),
    ("What's 18% of 64?", "18 percent of 64 is 11.52."),
    ("how many ounces are in 2 pounds", "2 pounds are 32 ounces."),
    ("how many ounces in a cup", "In US measures, 1 cup is 8 fluid ounces."),
    ("how many cups in 16 ounces", "In US measures, 16 fluid ounces are 2 cups."),
    ("how many fluid ounces in a pint", "In US measures, 1 pint is 16 fluid ounces."),
    ("how many cups in two and a half quarts", "2.5 quarts are 10 cups."),
    ("what is a cup and a half in milliliters", "In US measures, 1.5 cups are about 354.88 milliliters."),
    ("how many grams is half a pound", "0.5 pounds is about 226.8 grams."),
    ("convert 10 miles to kilometers", "10 miles are about 16.09 kilometers."),
    ("what is 350 degrees in celsius", "350 degrees Fahrenheit is about 176.67 degrees Celsius."),
    ("minus 40 celsius in fahrenheit", "-40 degrees Celsius is -40 degrees Fahrenheit."),
    ("how many seconds are there in an hour", "1 hour is 3,600 seconds."),
    ("how many stones in 140 pounds", "140 pounds are 10 stone."),
    ("what is 1 millimeter in miles", "1 millimeter is about 0.000000621 miles."),
    ("what is 5+7", "5 plus 7 is 12."),
    ("what is one hundred and twenty plus a hundred", "120 plus 100 is 220."),
    ("what is twenty five times four", "25 times 4 is 100."),
    ("what is 10 minus 3 minus 2", "10 minus 3 minus 2 is 5."),
    ("what is 100 divided by 3", "100 divided by 3 is about 33.33."),
    ("what is 1,200 minus 250.5", "1,200 minus 250.5 is 949.5."),
    ("what is three point five times two", "3.5 times 2 is 7."),
    ("three quarters of 64", "Three quarters of 64 is 48."),
    ("how many miles is 1610 meters", "1,610 meters are about 1 mile."),
    ("how many feet is 0.3049 meters", "0.3049 meters is about 1 foot."),
])
def test_answers(words: str, said: str) -> None:
    answer = solve(words)
    assert answer is not None and answer.ok
    assert answer.text == said


@pytest.mark.parametrize(("words", "why"), [
    ("how many grams in a cup", "one measures volume and the other weight"),
    ("what is 5 divided by 0", "divide by zero"),
    ("what is 2 plus 3 times 4", "won't guess which to do first"),
    ("what is 3 million times 3 billion", "too big"),
    ("what is minus 500 celsius in fahrenheit", "absolute zero"),
    ("what is minus 2 miles in feet", "negative amount"),
    ("what is 300 degrees in kelvin", "which scale"),
])
def test_refuses_in_words_instead_of_guessing(words: str, why: str) -> None:
    answer = solve(words)
    assert answer is not None and not answer.ok
    assert why in answer.text
    args = CALCULATOR_SKILL.read_args(words)
    assert args is not None and CALCULATOR_SKILL.run is not None
    result = CALCULATOR_SKILL.run(args, None)  # type: ignore[arg-type]
    assert result.status is SkillStatus.REFUSED
    assert CALCULATOR_SKILL.speak(result) == answer.text


@pytest.mark.parametrize("words", [
    "what is a million and a half plus 1",
    "what is two hundred and a half plus 1",
    "what is 3 thousand and a quarter times 2",
    "how many meters is a hundred and a half feet",
    "how many tablespoons in a cup of flour",
    "how many dollars in a pound",
    "how many days in a month",
    "how many grams in some butter",
    "what is 24/7",
    "what is five five plus one",
    "what is 2 and 2",
    "what is a plus a",
    "set a timer for 5 minutes",
    "what is the time in london",
    "turn the lights to 50 percent",
    "what is 18 percent of the bill",
    "how many ounces in a cup and what time is it",
    "what is 1 " + "plus 1 " * 40,
])
def test_leaves_alone_what_it_does_not_wholly_understand(words: str) -> None:
    assert solve(words) is None
    assert CALCULATOR_SKILL.read_args(words) is None


def test_a_call_without_a_usable_question_is_refused() -> None:
    assert CALCULATOR_SKILL.run is not None
    for args in ({}, {"question": 5}, {"question": "what is love"}):
        result = CALCULATOR_SKILL.run(args, None)  # type: ignore[arg-type]
        assert result.status is SkillStatus.REFUSED
        assert "plain unit conversions" in CALCULATOR_SKILL.speak(result)
    assert CALCULATOR_SKILL.speak(SkillResult(SkillStatus.REFUSED, reason="refused: no")) == "I couldn't work that out."
