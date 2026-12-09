import math

from librarian_voice import emphasis_cues as ec
from librarian_voice.voices import DEFAULT_PACKS, VoiceProfile, load_book, load_pack


def test_zscores_ignore_non_finite_and_flat_input():
    assert ec.zscores([1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0]
    z = ec.zscores([1.0, 3.0, math.nan])
    assert z[2] == 0.0 and math.isclose(z[0], -1.0) and math.isclose(z[1], 1.0)


def test_cue_z_caps_function_word_duration_and_pause():
    feats = [{c: v for c in ec.CUES} for v in (0.0, 0.0, 9.0)]
    z = ec.cue_z(feats, ["set", "a", "the"], fw=True)
    assert z["dur"][2] == 0.0 and z["f0"][2] > 0


def test_norm_keeps_inner_apostrophes_only():
    assert ec.norm("'Timer!'") == "timer" and ec.norm("Let's") == "let's"


def test_missing_book_gives_household_default_and_packs_ship_with_the_lib():
    assert load_book(None).default == VoiceProfile()
    packs = sorted(d.name for d in DEFAULT_PACKS.iterdir() if d.is_dir())
    assert packs and all(isinstance(load_pack(p), VoiceProfile) for p in packs)
