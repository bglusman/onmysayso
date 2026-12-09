import pytest


from ptt_demo.keys import HoldDetector, macos_repeat_windows


# ------------------------------------------------------------------ key hold
def test_hold_detector_press_repeat_release():
    d = HoldDetector(initial_s=0.5, repeat_s=0.1)
    assert d.key(0.0) == "press"
    assert d.tick(0.4) is None  # still in the initial repeat delay
    d.key(0.45)
    d.key(0.5)
    assert d.tick(0.58) is None
    assert d.tick(0.65) == "release"
    assert not d.held


def test_hold_detector_tap_releases_after_initial_window():
    d = HoldDetector(initial_s=0.5, repeat_s=0.1)
    d.key(1.0)
    assert d.tick(1.3) is None
    assert d.tick(1.6) == "release"


def test_repeat_windows_defaults():
    i, r = macos_repeat_windows(None, None)
    assert i == pytest.approx(0.525) and r == pytest.approx(0.18)
