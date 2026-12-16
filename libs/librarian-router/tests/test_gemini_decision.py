from types import SimpleNamespace

import pytest

from librarian_router.gemini_decision import NONE, VARIANTS, GeminiDecisionRouter
from librarian_router.route import SKILLS


class FakeClient:
    def __init__(self, probs):
        self.probs, self.calls = probs, []

    def choose(self, model, state, instructions, options):
        self.calls.append((model, state, options))
        return self.probs, SimpleNamespace(cost_usd=0.0), 12.5


def probs(**kw):
    p = {s: 0.0 for s in [*SKILLS, NONE]}
    p.update(kw)
    return p


def route(p, text="set a timer for ten minutes"):
    return GeminiDecisionRouter(client=FakeClient(p)).route(text)


def test_options_cover_every_skill_plus_none():
    assert set(VARIANTS['v0'][1]) == {*SKILLS, NONE}


def test_confident_skill_routes_with_shared_param_extraction():
    r = route(probs(timer=0.97, none=0.02))
    assert r.skill == "timer" and not r.ambiguous
    assert r.params["duration_s"] == 600 and r.latency_ms == 12.5


def test_confident_none_falls_through_without_ambiguity():
    r = route(probs(none=0.95, timer=0.03))
    assert r.skill is None and not r.ambiguous and r.extra["p_none"] == 0.95


def test_low_confidence_skill_falls_through():
    assert route(probs(timer=0.6, none=0.4)).skill is None


def test_two_close_skills_are_ambiguous():
    r = route(probs(timer=0.4, calendar=0.4, none=0.2))
    assert r.skill is None and r.ambiguous


def test_state_carries_utterance_and_model():
    c = FakeClient(probs(timer=0.9))
    GeminiDecisionRouter(client=c).route("hello")
    assert c.calls[0][0] == "gemini-decision-2" and '"hello"' in c.calls[0][1]


def test_weak_runner_up_is_not_ambiguous():
    assert not route(probs(timer=0.6, calendar=0.1, none=0.3)).ambiguous


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_every_variant_has_all_options(variant):
    assert set(VARIANTS[variant][1]) == {*SKILLS, NONE}


def test_nu_blocks_fast_path_when_none_is_live():
    c = FakeClient(probs(timer=0.75, none=0.25))
    assert GeminiDecisionRouter(client=c, nu=0.2).route("x").skill is None
    assert GeminiDecisionRouter(client=c, nu=0.3).route("x").skill == "timer"


def test_tau_raises_the_bar():
    c = FakeClient(probs(timer=0.8, none=0.2))
    assert GeminiDecisionRouter(client=c, tau=0.9).route("x").skill is None


def test_variant_selects_instructions_and_options():
    c = FakeClient(probs(timer=0.9))
    r = GeminiDecisionRouter(client=c, variant="v2")
    r.route("x")
    assert "When in doubt" in r.instructions and r.options == VARIANTS["v2"][1]


def test_defaults_are_the_frozen_config():
    r = GeminiDecisionRouter(client=FakeClient(probs(timer=0.9)))
    assert (r.variant, r.tau, r.nu) == ("v4", 0.7, 0.1)


def test_ambiguity_split_boundary():
    assert route(probs(timer=0.4, calendar=0.3, none=0.3)).ambiguous
    assert not route(probs(timer=0.4, calendar=0.29, none=0.31)).ambiguous


def test_frozen_variant_v4_text_is_pinned():
    instr, opts = VARIANTS["v4"]
    assert instr == VARIANTS["v1"][0] and "When in doubt" not in instr
    assert VARIANTS["v5"][0] == VARIANTS["v2"][0] and VARIANTS["v5"][1] == opts
    assert opts["timer"] != VARIANTS["v1"][1]["timer"] and "cancel the running timer" in opts["timer"]
    assert "'tell X to ...'" in opts["send_message"] and "a bare 'next'" in opts["recipe"]
    assert opts["fact_lookup"] == VARIANTS["v1"][1]["fact_lookup"] and "Examples" not in opts["timer"]
    assert 'Fits: "' in VARIANTS["v6"][1]["timer"] and 'Fits: "' not in opts["timer"]


def test_tau_and_nu_are_inclusive_bounds():
    assert route(probs(timer=0.7, none=0.1)).skill == "timer"
    assert route(probs(timer=0.69, none=0.1)).skill is None
    assert route(probs(timer=0.8, none=0.1001)).skill is None
