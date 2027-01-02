"""What only the bindings do: turning Python's values into the model's, and refusing those it has no value for. The rules
themselves are held to ``spec/vectors`` (``tests/vectors.rs``, and core-py's own vector tests)."""

import shutil
from pathlib import Path

import pytest
from onmysayso_policy import Slot, _built, device_access, gateway_access, reauth_accepted, tool_caps


def test_a_name_the_model_does_not_know_is_refused() -> None:
    with pytest.raises(ValueError):
        gateway_access("identified", "adult", ["FLY"], False, None)
    with pytest.raises(ValueError):
        gateway_access("someone", "adult", [], False, None)
    with pytest.raises(ValueError):
        gateway_access("identified", "adult", [], False, "adult")


def test_a_ceiling_with_a_line_end_is_still_that_ceiling_and_a_typo_is_not() -> None:
    assert device_access("Adult\r\n", True, False)[0] == "adult"
    assert device_access("adult\u00a0", True, False)[0] == "unknown"


@pytest.mark.parametrize("settings", [(1.5, 2, None, 0.0), (float("nan"), 2, None, 0.0), (0.2, 0, None, 0.0), (0.2, 33, None, 0.0),
                                      (0.2, 2, 0.2, 0.0)])
def test_a_demotion_config_that_would_not_protect_is_refused(settings: tuple[float, int, float | None, float]) -> None:
    with pytest.raises(ValueError):
        Slot(*settings)


def test_scores_next_to_a_threshold_stay_on_their_side() -> None:
    below, above = 0.15 - 1e-12, 0.15
    for score, state in ((below, "demoted"), (above, "identified")):
        slot = Slot(0.15, 1, None, 0.0)
        assert slot.identify(None) and slot.turn(score, False) == state


def test_evidence_that_is_not_a_score_brings_nobody_back() -> None:
    assert reauth_accepted(1, "voice", 0.6, 0.0, 0.15)
    assert not reauth_accepted(1, "voice", 1.5, 0.0, 0.15)
    assert not reauth_accepted(1, "voice", float("nan"), 0.0, 0.15)
    assert not reauth_accepted(1, "password", 0.9, 0.0, 0.15)


def test_the_tool_table_is_the_models() -> None:
    assert dict(tool_caps())["set_timer"] == "TIMERS"


def test_a_module_built_from_other_sources_is_refused(tmp_path: Path) -> None:
    _built.check()  # this build is of these sources
    for part in ("rust", "generated"):
        shutil.copytree(_built.LIBRARY / part, tmp_path / part)
    _built.check(tmp_path)  # a copy of them is the same rules
    generated = tmp_path / "generated" / "policy" / "src" / "lib.rs"
    text = generated.read_text()
    generated.write_text(text + "// another commit's rules\n")
    with pytest.raises(ImportError):
        _built.check(tmp_path)
    generated.write_text(text)
    (tmp_path / "rust" / "lib.rs").write_text("// another front\n")
    with pytest.raises(ImportError):
        _built.check(tmp_path)
