"""Emphasis shadow scoring: calibration states, feature-only storage, organic labels, shadow never routes."""

import json

import numpy as np

from librarian_voice.emphasis import (
    EmphResult,
    KeywordStats,
    UserCalibration,
    default_score,
    organic_label,
    score_words,
)
from test_pipeline import AUDIO, make

STRESS = {"rms": 1.5, "rf": 1.2, "dur": 0.3, "f0": 0.1}
FLAT = {"rms": -0.2, "rf": -0.1, "dur": 0.0, "f0": 0.0}


def test_states_move_untrained_warming_trained():
    k = KeywordStats()
    assert k.state == "untrained" and k.weight == 0
    k.stressed.append(STRESS)
    assert k.state == "untrained"  # needs both classes
    k.unstressed.append(FLAT)
    assert k.state == "warming" and 0 < k.weight < 1
    k.stressed += [STRESS, STRESS]
    k.unstressed += [FLAT, FLAT]
    assert k.state == "trained" and k.weight == 1


def test_default_score_rises_with_loudness_and_rise_fall():
    assert default_score(STRESS) > 0.7 > default_score(FLAT)


def test_trained_model_separates_its_own_examples():
    k = KeywordStats([STRESS] * 3, [FLAT] * 3)
    assert k.trained_score(STRESS) > 0.9
    assert k.trained_score(FLAT) < 0.1


def test_store_holds_numbers_only_and_round_trips(tmp_path):
    cal = UserCalibration("robin", path=tmp_path / "robin.json")
    cal.add("timer", {**STRESS, "extra": "x"}, stressed=True, source="teach")
    cal.add("Lights", FLAT, stressed=False, source="teach")
    p = cal.save()
    d = json.loads(p.read_text())
    for kw in d["keywords"].values():
        for row in kw["stressed"] + kw["unstressed"]:
            assert set(row) == {"rms", "rf", "dur", "f0"}
            assert all(isinstance(v, float) for v in row.values())
    assert "light" in d["keywords"]  # plural folded to the skill keyword
    back = UserCalibration.load("robin", tmp_path)
    assert back.keywords["timer"].stressed[0]["rms"] == 1.5
    assert back.state("timer") == "untrained" and back.keywords["timer"].sources == {"teach": 1}


def test_unknown_user_loads_untrained(tmp_path):
    assert UserCalibration.load("guest", tmp_path).state("timer") == "untrained"


def test_score_words_reports_keyword_state_and_uses_baseline():
    words = ["start", "the", "timer"]
    z = [FLAT, FLAT, STRESS]
    r = score_words(words, z, None)
    assert r.keyword == "timer" and r.state == "untrained" and r.top_word == "timer"
    assert r.brief().startswith("emph: timer 0.") and r.brief().endswith("(untrained)")
    cal = UserCalibration("u")
    for _ in range(3):
        cal.add("timer", STRESS, True, "teach")
        cal.add("timer", FLAT, False, "teach")
    r2 = score_words(words, z, cal)
    assert r2.state == "trained" and r2.conf > r.conf
    assert score_words(["hello", "there"], [FLAT, STRESS], cal).keyword is None


def test_organic_labels():
    assert organic_label("no, a timer", "timer", "timer") == (True, "repair")
    assert organic_label("the timer on the oven is broken, why", "timer", None) == (False, "mention")
    assert organic_label("set a timer for five minutes", "timer", "timer") is None
    assert organic_label("find a recipe for soup", "recipe", None) is None  # recipe has no skill route yet


class Loud:
    """A scorer that always claims the keyword is stressed with full confidence."""

    def __init__(self, keyword="timer", fail=False):
        self.keyword, self.fail, self.calls = keyword, fail, 0

    def score(self, audio, cal):
        self.calls += 1
        if self.fail:
            raise RuntimeError("scorer down")
        return EmphResult(self.keyword, self.keyword, 1.0, "trained", cues=dict(STRESS))


def _turn(text, scorer):
    a, hosted, _, llm, *_ = make(text)
    a.c.emphasis = scorer
    t = a.turn(AUDIO, "e")
    return t, hosted, llm


def test_shadow_never_changes_routing_or_action():
    for text in ("the timer on the oven is broken, why", "turn on the office light", "what's the weather"):
        base, h0, l0 = _turn(text, None)
        for sc in (Loud("timer"), Loud("light"), Loud("timer", fail=True)):
            t, h1, l1 = _turn(text, sc)
            assert sc.calls == 1
            assert (t.action, t.reply, t.route) == (base.action, base.reply, base.route)
            assert h1.calls == h0.calls and l1.calls == l0.calls


def test_shadow_runs_after_the_reply_and_is_shown_and_logged(tmp_path):
    a, *_ = make("set a timer for one minute")
    order = []
    a.c.emphasis = Loud()
    orig = a.speak
    a.speak = lambda *k, **kw: (order.append("speak"), orig(*k, **kw))[1]
    sc = a.c.emphasis.score
    a.c.emphasis.score = lambda x, c: (order.append("emph"), sc(x, c))[1]
    a.c.emph_log = tmp_path / "emph.jsonl"
    t = a.turn(AUDIO, "t")
    assert order == ["speak", "emph"]
    assert "emph: timer 1.00 (trained)" in t.line()
    row = json.loads(a.c.emph_log.read_text())
    assert row["keyword"] == "timer" and "audio" not in row


def test_shadow_failure_is_noted_not_raised():
    t, *_ = _turn("set a timer for one minute", Loud(fail=True))
    assert t.reply == "Timer set for 1 minute."
    assert any("emphasis shadow failed" in n for n in t.notes)


def test_organic_learning_only_with_known_user(tmp_path):
    a, *_ = make("why is the sky blue")  # stand-in router: no skill for this one
    a.c.emphasis, a.c.emph_learn = Loud("timer"), True
    a.turn(AUDIO, "guest")  # no calibration -> guest -> nothing learned
    a.c.calibration = UserCalibration("robin", path=tmp_path / "robin.json")
    t = a.turn(AUDIO, "robin")
    assert t.emph["learned"] == "mention"
    assert a.c.calibration.keywords["timer"].unstressed and (tmp_path / "robin.json").exists()


def test_emph_store_never_receives_audio(tmp_path):
    cal = UserCalibration("u", path=tmp_path / "u.json")
    cal.add("timer", {"rms": np.float64(1.0)}, True, "teach")
    text = cal.save().read_text()
    assert "audio" not in text and len(text) < 2000


# ------------------------------------------------------------------ nothing stored for guests / off the record


def test_guest_and_off_the_record_turns_are_not_logged_or_learned(tmp_path):
    for text, guest in (("why is the sky blue", True), ("off the record, why is the sky blue", False)):
        a, *_ = make(text)
        a.c.guest = guest
        a.c.emphasis, a.c.emph_learn = Loud("timer"), True
        a.c.calibration = UserCalibration("robin", path=tmp_path / "robin.json")
        a.c.emph_log = tmp_path / "emph.jsonl"
        t = a.turn(AUDIO, "x")
        assert t.emph.get("brief") and "learned" not in t.emph  # still scored for the console
        assert not a.c.emph_log.exists() and not (tmp_path / "robin.json").exists()


def test_add_emphasis_uses_the_resolved_user_not_the_raw_flag(monkeypatch, tmp_path):
    import argparse

    from ptt_demo import __main__ as cli
    from librarian_voice import emphasis
    monkeypatch.setattr(emphasis, "STORE_DIR", tmp_path / "cal")
    monkeypatch.setattr(emphasis, "EmphasisScorer", lambda mode: Loud())
    a, *_ = make("hi")
    a.c.guest, a.c.user = True, "guest"
    cli.add_emphasis(a, argparse.Namespace(emphasis="heuristic", engine="cascade", user="stranger", emph_learn=True))
    assert a.c.calibration is None and a.c.emph_learn is False and a.c.emph_log is None
