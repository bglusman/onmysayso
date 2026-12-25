import pytest

from onmysayso_router.route import extract_params


@pytest.mark.parametrize("text,action", [
    ("how long is left on the timer?", "query"),
    ("how much time is left on my timer", "query"),
    ("is my timer still running?", "query"),
    ("what timers do I have", "list"),
    ("list my timers", "list"),
    ("cancel the timer", "cancel"),
    ("stop the pasta timer", "cancel"),
])
def test_timer_question_and_cancel_actions(text, action):
    p = extract_params("timer", text)
    assert p.get("action") == action
    assert "duration_s" not in p


def test_timer_set_still_extracts_duration():
    assert extract_params("timer", "set a timer for 10 minutes") == {"duration_s": 600}
