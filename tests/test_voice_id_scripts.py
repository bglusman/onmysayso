"""The voice-id experiment scripts must keep working with calibrate()'s strict defaults.

Their trials give every non-household speaker Trial(None, None), so they have no unenrolled-child trials: each call has
to opt out of that cap explicitly (and the scripts record the caveat), never silently rely on the default.
"""

import ast
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts" / "voice_id"


def _calibrate_calls():
    for path in sorted(SCRIPTS.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "calibrate":
                yield path.name, node


def test_every_script_calibrate_call_opts_out_of_the_unenrolled_child_cap_explicitly():
    calls = list(_calibrate_calls())
    assert calls, "no calibrate() calls found: the scan is looking in the wrong place"
    for name, call in calls:
        kw = {k.arg: k.value for k in call.keywords}
        assert "max_unenrolled_child_as_adult" in kw and "allow_unmet_caps" in kw, \
            f"{name}:{call.lineno} calibrate() needs max_unenrolled_child_as_adult=None and allow_unmet_caps=True (with the caveat)"


def test_the_caveat_is_recorded_in_the_experiment_output():
    src = (SCRIPTS / "experiments.py").read_text()
    assert "UNENROLLED_CHILD_CAVEAT" in src and src.count("UNENROLLED_CHILD_CAVEAT") >= 3
