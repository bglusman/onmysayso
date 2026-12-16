from librarian_bench.choice_tuning import fast_path, rates, wilson
from librarian_router.gemini_decision import NONE
from librarian_router.route import SKILLS


def probs(**kw):
    p = {s: 0.0 for s in [*SKILLS, NONE]}
    p.update(kw)
    return p


def test_fast_path_needs_tau_and_low_none():
    assert fast_path(probs(timer=0.8, none=0.15), 0.7, 0.2) == "timer"
    assert fast_path(probs(timer=0.8, none=0.15), 0.7, 0.1) is None
    assert fast_path(probs(timer=0.6, none=0.3), 0.7, 1.0) is None


def test_fast_path_matches_router_gap_rule_at_low_tau():
    # two close skills with tau below the gap rule's reach are ambiguous, as in GeminiDecisionRouter
    assert fast_path(probs(timer=0.45, calendar=0.42, none=0.1), 0.4, 1.0) is None


def test_rates_count_false_skills_and_recall():
    rows = [{"kind": "skill", "skill": "timer"}, {"kind": "skill", "skill": "recipe"},
            {"kind": "ambiguous", "skill": None}]
    m = rates(rows, ["timer", None, "timer"])
    assert m["false_skill"] == 1 and m["recall"] == 0.5 and m["acc"] == 0.333


def test_wilson_bounds():
    lo, hi = wilson(0, 117)
    assert lo == 0.0 and 0.03 < hi < 0.035
    assert wilson(0, 0) == (0.0, 1.0)


def test_fast_path_agrees_with_router_over_a_grid():
    from types import SimpleNamespace

    from librarian_router.gemini_decision import GeminiDecisionRouter

    class Fake:
        def __init__(self, p):
            self.p = p

        def choose(self, *a):
            return self.p, SimpleNamespace(cost_usd=0.0), 1.0

    cases = [probs(timer=0.8, none=0.1, calendar=0.1), probs(timer=0.45, calendar=0.42, none=0.13),
             probs(timer=0.6, none=0.4), probs(timer=0.7, none=0.1, recipe=0.2),
             probs(timer=0.55, calendar=0.2, none=0.25)]
    for p in cases:
        for tau in (0.4, 0.5, 0.7, 0.9):
            for nu in (0.05, 0.1, 0.3, 1.0):
                r = GeminiDecisionRouter(client=Fake(p), tau=tau, nu=nu).route("x")
                assert fast_path(p, tau, nu) == r.skill, (p, tau, nu)


def test_rates_fall_through_and_interval():
    rows = [{"kind": "ambiguous", "skill": None}, {"kind": "skill", "skill": "timer"}]
    m = rates(rows, [None, "timer"])
    assert m["acc"] == 1.0 and m["false_skill"] == 0 and m["recall"] == 1.0
    assert m["acc_ci"][1] == 1.0 and m["fs_ci"][0] == 0.0
