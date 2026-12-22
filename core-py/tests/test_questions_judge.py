from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.questions_judge import DecisionQuestionsJudge
from librarian_providers.opencode_go import BillingSourceError


class FakeDecision:
    def __init__(self, scores=None, error=None):
        self.scores = scores or {"valid": .9, "statement": .1}
        self.error = error
        self.calls = []

    def choose(self, model, state, instructions, options):
        self.calls.append((model, state, instructions, options))
        if self.error:
            raise self.error
        return self.scores, None, 200


def test_decision_judge_receives_round_context_and_allows_question():
    fake = FakeDecision()
    judge = DecisionQuestionsJudge(fake)
    facts = {"rally_questions": ["why do you ask"], "recent_moves": [{"fault": "statement"}],
             "hesitation_evidence": None}
    assert judge.judge("Why do you ask?", "What makes you curious?", facts) == "ok"
    assert fake.calls[0][0] == "gemini-decision-2"
    assert "recent_moves" in fake.calls[0][1]
    assert "repetition" in fake.calls[0][3]


def test_decision_option_maps_to_engine_fault_name():
    fake = FakeDecision({"non_sequitur": .9, "valid": .1})
    assert DecisionQuestionsJudge(fake).judge("Where?", "What color is the moon?", {}) == "non sequitur"


def test_clear_opening_question_does_not_need_semantic_ruling():
    fake = FakeDecision({"statement": .95, "valid": .05})
    assert DecisionQuestionsJudge(fake).judge("", "What are we doing?", {}) == "ok"
    assert fake.calls == []


def test_ambiguous_rhetoric_needs_strong_evidence():
    weak = FakeDecision({"rhetoric": .79, "valid": .2})
    strong = FakeDecision({"rhetoric": .9, "valid": .1})
    assert DecisionQuestionsJudge(weak).judge("Why would you say that?", "How could you ask me that?", {}) == "ok"
    assert DecisionQuestionsJudge(strong).judge("Why would you say that?", "How could you ask me that?", {}) == "rhetoric"


def test_decision_judge_requires_evidence_for_hesitation_and_latches_billing_failure():
    fake = FakeDecision({"hesitation": .95, "valid": .05})
    judge = DecisionQuestionsJudge(fake)
    assert judge.judge("Why?", "What?", {"hesitation_evidence": None}) == "ok"
    assert judge.judge("Why?", "Um, what?", {"hesitation_evidence": "spoken filler"}) == "hesitation"
    bad = FakeDecision(error=BillingSourceError("wrong billing"))
    stopped = DecisionQuestionsJudge(bad)
    assert stopped.judge("Why?", "What?", {}) is None
    assert stopped.judge("Why?", "What?", {}) is None
    assert len(bad.calls) == 1
