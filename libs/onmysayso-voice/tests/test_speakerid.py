"""Speaker-ID policy, ledger, STT step, LiveKit mapping and evaluation. Mocks only; no audio, no models."""

import numpy as np
import pytest

from onmysayso_voice.speakerid import Decision, IdentityLedger, Policy, ProfileStore, Role, Tier, decide
from onmysayso_voice.speakerid.access import IdentityMode
from onmysayso_voice.speakerid.evaluation import Trial, calibrate, metrics
from onmysayso_voice.speakerid.livekit import ParticipantDirectory, from_participant
from onmysayso_voice.speakerid.stt_step import SpeakerIdStep

ROLES = {"mum": Role.ADULT, "kid": Role.CHILD, "teen": Role.TEEN}
POL = Policy(threshold=0.5, margin=0.05)


def test_clear_adult_is_adult():
    d = decide({"mum": 0.8, "kid": 0.2, "teen": 0.1}, ROLES, 3.0, POL)
    assert (d.label, d.tier, d.reason) == ("mum", Tier.ADULT, "ok")


def test_below_threshold_is_restricted_unknown():
    d = decide({"mum": 0.4, "kid": 0.3}, ROLES, 3.0, POL)
    assert (d.label, d.tier, d.reason) == (None, Tier.RESTRICTED, "below_threshold")


def test_adult_close_to_child_resolves_to_child_tier():
    d = decide({"mum": 0.71, "kid": 0.68}, ROLES, 3.0, POL)
    assert d.tier == Tier.RESTRICTED and d.label is None and d.reason == "ambiguous_lower_tier"


def test_child_best_with_adult_close_stays_restricted():
    assert decide({"kid": 0.7, "mum": 0.69}, ROLES, 3.0, POL).tier == Tier.RESTRICTED


def test_too_short_never_resolves_above_restricted():
    d = decide({"mum": 0.9, "kid": 0.1}, ROLES, 0.6, Policy(0.5, 0.05, min_seconds=1.0))
    assert d.tier == Tier.RESTRICTED and d.reason == "too_short"


def test_short_bonus_raises_threshold_below_short_seconds():
    p = Policy(0.5, 0.05, short_seconds=2.0, short_bonus=0.2)
    assert decide({"mum": 0.6}, {"mum": Role.ADULT}, 1.5, p).tier == Tier.RESTRICTED
    assert decide({"mum": 0.6}, {"mum": Role.ADULT}, 2.5, p).tier == Tier.ADULT


@pytest.mark.parametrize("scores,secs", [({}, 3.0), ({"mum": 0.9}, 0.0)])
def test_no_profiles_or_no_audio_fail_closed(scores, secs):
    assert decide(scores, ROLES, secs, POL).restricted


def test_store_enroll_and_score_ranks_enrolled_speaker_first():
    st = ProfileStore()
    st.enroll("mum", Role.ADULT, [np.array([1.0, 0.1]), np.array([1.0, -0.1])])
    st.enroll("kid", Role.CHILD, [np.array([0.0, 1.0])])
    s = st.scores(np.array([0.9, 0.05]))
    assert s["mum"] > s["kid"]
    with pytest.raises(ValueError):
        st.enroll("x", Role.ADULT, [])


def test_store_save_refuses_inside_git_checkout(tmp_path):
    (tmp_path / ".git").mkdir()
    st = ProfileStore()
    st.enroll("mum", Role.ADULT, [np.ones(4)])
    with pytest.raises(ValueError, match="git checkout"):
        st.save(tmp_path / "sub" / "p.npz")


def test_store_roundtrip_outside_git(tmp_path):
    st = ProfileStore()
    st.enroll("mum", Role.ADULT, [np.ones(4)])
    st.save(tmp_path / "p.npz")
    assert ProfileStore.load(tmp_path / "p.npz").roles == {"mum": Role.ADULT}


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def mk(label, tier=Tier.ADULT):
    return Decision(label, tier, 0.9, 0.5, "ok")


def test_ledger_matches_by_text_ignoring_case_and_punctuation():
    c = Clock()
    lg = IdentityLedger(clock=c)
    lg.record("Librarian, turn on the kitchen lights.", mk("mum"))
    c.t += 1.2
    m = lg.claim("librarian turn on the kitchen lights")
    assert m.reason == "matched" and m.decision.label == "mum" and m.age_s == 1.2


def test_ledger_no_evidence_is_restricted():
    m = IdentityLedger(clock=Clock()).claim("what time is it")
    assert m.reason == "no_evidence" and m.decision.restricted


def test_ledger_entry_claimed_once_then_restricted():
    lg = IdentityLedger(clock=Clock())
    lg.record("stop", mk("mum"))
    assert lg.claim("stop").decision.label == "mum"
    assert lg.claim("stop").decision.restricted


def test_ledger_expired_entry_is_ignored():
    c = Clock()
    lg = IdentityLedger(clock=c, ttl_s=10)
    lg.record("stop", mk("mum"))
    c.t += 11
    assert lg.claim("stop").reason == "no_evidence"


def test_ledger_concurrent_same_words_different_people_fails_closed_and_claims_both():
    c = Clock()
    lg = IdentityLedger(clock=c)
    lg.record("librarian stop", mk("mum"))
    lg.record("librarian stop", mk("kid", Tier.RESTRICTED))
    m = lg.claim("librarian stop")
    assert m.reason == "concurrent_ambiguous" and m.decision.tier == Tier.RESTRICTED and m.decision.label is None
    assert lg.claim("librarian stop").reason == "no_evidence"


def test_ledger_concurrent_different_words_each_get_own_identity():
    lg = IdentityLedger(clock=Clock())
    lg.record("turn on the kitchen lights", mk("mum"))
    lg.record("tell me a story about dragons", mk("kid", Tier.RESTRICTED))
    assert lg.claim("tell me a story about dragons").decision.label == "kid"
    assert lg.claim("turn on the kitchen lights").decision.label == "mum"


def test_ledger_future_dated_beyond_skew_is_not_used_but_within_skew_is():
    c = Clock()
    lg = IdentityLedger(clock=c, skew_s=2.0)
    lg.record("stop", mk("mum"), t=c.t + 1.5)
    assert lg.claim("stop").reason == "matched"
    lg.record("pause", mk("mum"), t=c.t + 30)
    assert lg.claim("pause").reason == "no_evidence"


def test_ledger_offset_corrects_a_known_clock_difference():
    c = Clock()
    lg = IdentityLedger(clock=c, offset_s=-50.0)  # STT host runs 50 s behind
    lg.record("stop", mk("mum"), t=c.t - 50.0)
    assert lg.claim("stop").reason == "matched"


def test_ledger_misheard_word_below_ratio_does_not_match():
    lg = IdentityLedger(clock=Clock())
    lg.record("unlock the front door", mk("mum"))
    assert lg.claim("turn on the front lights").reason == "no_evidence"


def test_step_records_identity_and_embed_error_fails_closed(caplog):
    st = ProfileStore()
    st.enroll("mum", Role.ADULT, [np.array([1.0, 0.0])])
    lg = IdentityLedger(clock=Clock())
    ok = SpeakerIdStep(lambda x: np.array([1.0, 0.0]), st, Policy(0.5, 0.05), lg, mode=IdentityMode.ENFORCE)
    assert ok.on_transcript(np.full(16000 * 2, 0.1, np.float32), "stop").label == "mum"
    assert lg.claim("stop").decision.label == "mum"

    def boom(_):
        raise RuntimeError("model gone")

    bad = SpeakerIdStep(boom, st, Policy(0.5, 0.05), lg, mode=IdentityMode.ENFORCE)
    d = bad.on_transcript(np.full(16000 * 2, 0.1, np.float32), "pause")
    assert d.restricted and d.reason == "embed_error" and "embedding failed" in caplog.text
    assert lg.claim("pause").decision.reason == "embed_error"


def test_step_rejects_wrong_sample_rate():
    step = SpeakerIdStep(lambda x: x, ProfileStore(), POL, IdentityLedger(clock=Clock()), mode=IdentityMode.ENFORCE)
    with pytest.raises(ValueError, match="16000"):
        step.identify(np.zeros(100, np.float32), 48000)


DIR = ParticipantDirectory({"p-mum": ("mum", Role.ADULT), "p-kid": ("kid", Role.CHILD), "kiosk": ("kitchen", Role.ADULT)},
                           shared=frozenset({"kiosk"}))


def test_livekit_personal_track_names_the_speaker():
    d = from_participant("p-mum", DIR)
    assert (d.label, d.tier, d.reason) == ("mum", Tier.ADULT, "livekit_token")


def test_livekit_unknown_or_shared_participant_is_restricted_without_voice():
    assert from_participant("stranger", DIR).restricted
    assert from_participant("kiosk", DIR).restricted


def test_livekit_unknown_participant_never_gains_a_tier_from_voice():
    assert from_participant("stranger", DIR, voice=mk("mum")).restricted


def test_livekit_shared_track_uses_voice_decision():
    assert from_participant("kiosk", DIR, voice=mk("mum")).label == "mum"


def test_livekit_voice_can_lower_but_never_raise_a_personal_track():
    assert from_participant("p-mum", DIR, voice=mk(None, Tier.RESTRICTED)).tier == Tier.RESTRICTED
    assert from_participant("p-kid", DIR, voice=mk("mum")).tier == Tier.RESTRICTED


def test_decide_fails_closed_on_nan_and_missing_role():
    assert decide({"mum": float("nan"), "kid": 0.2}, ROLES, 3.0, POL).reason == "bad_scores"
    assert decide({"stranger": 0.9}, ROLES, 3.0, POL).reason == "unknown_profile_role"


def test_two_same_tier_adults_within_margin_do_not_give_an_unlabelled_adult_tier():
    """A guest or visiting child scoring near two adults used to get ADULT with no name."""
    roles = {"mum": Role.ADULT, "dad": Role.ADULT}
    d = decide({"mum": 0.71, "dad": 0.70}, roles, 3.0, POL)
    assert d.label is None and d.tier == Tier.RESTRICTED and d.reason == "ambiguous_adult_unlabelled"


def test_unlabelled_adult_tier_only_when_explicitly_configured():
    roles = {"mum": Role.ADULT, "dad": Role.ADULT}
    d = decide({"mum": 0.71, "dad": 0.70}, roles, 3.0, Policy(0.5, 0.05, allow_unlabelled_adult=True))
    assert d.label is None and d.tier == Tier.ADULT and d.reason == "ambiguous_same_tier"


def test_two_same_tier_children_within_margin_stay_restricted_with_the_old_reason():
    roles = {"a": Role.CHILD, "b": Role.CHILD}
    assert decide({"a": 0.71, "b": 0.70}, roles, 3.0, POL).reason == "ambiguous_same_tier"


def test_ledger_two_unknowns_with_different_tiers_take_the_lowest():
    lg = IdentityLedger(clock=Clock())
    lg.record("stop", Decision(None, Tier.RESTRICTED, 0.3, 0.1, "below_threshold"), t=98.0)
    lg.record("stop", Decision(None, Tier.TEEN, 0.6, 0.0, "ambiguous_lower_tier"), t=99.8)
    m = lg.claim("stop")
    assert m.reason == "concurrent_ambiguous" and m.decision.tier == Tier.RESTRICTED


def test_ledger_stale_same_words_entry_is_dropped_after_the_short_ttl():
    c = Clock()
    lg = IdentityLedger(clock=c)
    lg.record("librarian stop", mk("mum"))
    c.t += 10  # HA turns take seconds; ten seconds later a child's identical command must not inherit it
    assert lg.claim("librarian stop").decision.restricted


def test_ledger_empty_or_symbol_only_text_never_matches():
    lg = IdentityLedger(clock=Clock())
    lg.record("...", mk("mum"))
    assert lg.claim("???").reason == "no_evidence"


def test_ledger_non_ascii_text_matches_itself_only():
    lg = IdentityLedger(clock=Clock())
    lg.record("allume la lumi\u00e8re", mk("mum"))
    assert lg.claim("eteins la musique tout de suite").reason == "no_evidence"
    assert lg.claim("Allume la lumi\u00e8re").reason == "matched"


def test_step_decide_error_fails_closed_and_still_records(caplog):
    class BadStore(ProfileStore):
        def scores(self, emb):
            return {"x": float("nan")}

    lg = IdentityLedger(clock=Clock())
    st = BadStore()
    st.roles = {"x": Role.ADULT}
    d = SpeakerIdStep(lambda x: x, st, POL, lg, mode=IdentityMode.ENFORCE).on_transcript(np.zeros(32000, np.float32), "stop")
    assert d.restricted and lg.claim("stop").decision.restricted


def test_store_save_adds_npz_suffix_so_load_roundtrips(tmp_path):
    st = ProfileStore()
    st.enroll("mum", Role.ADULT, [np.ones(4)])
    st.save(tmp_path / "profiles")
    assert ProfileStore.load(tmp_path / "profiles.npz").roles == {"mum": Role.ADULT}


def _trial(spk, role, scores, secs=3.0):
    return Trial(spk, role, scores, secs)


def test_metrics_counts_child_as_adult_and_guest():
    trials = [
        _trial("kid", Role.CHILD, {"mum": 0.8, "kid": 0.3}),   # critical error under argmax and policy
        _trial("kid", Role.CHILD, {"mum": 0.6, "kid": 0.58}),  # saved by margin
        _trial("mum", Role.ADULT, {"mum": 0.9, "kid": 0.1}),
        _trial(None, None, {"mum": 0.7, "kid": 0.1}),          # guest accepted as mum
    ]
    m = metrics(trials, ROLES, Policy(0.5, 0.05))
    assert m["child_as_adult"] == 0.5 and m["raw_child_as_adult"] == 1.0
    assert m["adult_correct"] == 1.0 and m["guest_as_member"] == 1.0 and m["n_guest"] == 1


def test_calibrate_meets_caps_when_separable_and_fails_closed_otherwise():
    rng = np.random.default_rng(0)
    trials = []
    for _ in range(60):
        trials.append(_trial("mum", Role.ADULT, {"mum": 0.8 + rng.normal(0, .03), "kid": 0.2}))
        trials.append(_trial("kid", Role.CHILD, {"mum": 0.2, "kid": 0.8 + rng.normal(0, .03)}))
        trials.append(_trial(None, None, {"mum": 0.3 + rng.normal(0, .05), "kid": 0.3}))
        trials.append(_trial("teen", Role.TEEN, {"mum": 0.2, "kid": 0.2, "teen": 0.8}))
        trials.append(_trial(None, Role.CHILD, {"mum": 0.3 + rng.normal(0, .05), "kid": 0.3}))  # visiting child
    p = calibrate(trials, ROLES)
    m = metrics(trials, ROLES, p)
    assert m["child_as_adult"] == 0 and m["guest_as_member"] == 0 and m["adult_correct"] == 1.0
    with pytest.raises(ValueError, match="child"):  # no child trials: a cap on nothing must not pass for free
        calibrate([t for t in trials if t.role != Role.CHILD], ROLES)
    with pytest.raises(ValueError, match="unenrolled child"):  # nor may the unenrolled-child cap
        calibrate([t for t in trials if not (t.speaker is None and t.role == Role.CHILD)], ROLES)
    # Unseparable: a child that always scores as mum. Calibration must drive child_as_adult to 0 (restrict everyone).
    bad = [_trial("kid", Role.CHILD, {"mum": 0.8, "kid": 0.7}) for _ in range(20)]
    bad += [_trial("mum", Role.ADULT, {"mum": 0.8, "kid": 0.7}) for _ in range(20)]
    bad += [_trial(None, None, {"mum": 0.4, "kid": 0.4}), _trial("teen", Role.TEEN, {"mum": 0.1, "teen": 0.9}),
            _trial(None, Role.CHILD, {"mum": 0.4, "kid": 0.4})]
    assert metrics(bad, ROLES, calibrate(bad, ROLES))["child_as_adult"] == 0


def test_calibrate_default_needs_unenrolled_child_trials_but_an_explicit_opt_out_works_without_them():
    rng = np.random.default_rng(1)
    trials = []
    for _ in range(40):  # the shape scripts/voice_id builds: every non-household speaker is Trial(None, None)
        trials.append(_trial("mum", Role.ADULT, {"mum": 0.8 + rng.normal(0, .03), "kid": 0.2}))
        trials.append(_trial("kid", Role.CHILD, {"mum": 0.2, "kid": 0.8 + rng.normal(0, .03)}))
        trials.append(_trial(None, None, {"mum": 0.3 + rng.normal(0, .05), "kid": 0.3}))
        trials.append(_trial("teen", Role.TEEN, {"mum": 0.2, "kid": 0.2, "teen": 0.8}))
    with pytest.raises(ValueError, match="unenrolled child"):  # the strict default is not weakened
        calibrate(trials, ROLES)
    p = calibrate(trials, ROLES, max_unenrolled_child_as_adult=None)
    assert metrics(trials, ROLES, p)["child_as_adult"] == 0


def test_the_step_defaults_to_off_the_shipped_default_and_processes_no_voice():
    calls = []
    step = SpeakerIdStep(lambda x: calls.append(1) or x, ProfileStore(), POL, IdentityLedger(clock=Clock()))
    released = []
    d = step.process(np.zeros(32000, np.float32), "stop", released.append)
    assert step.mode == IdentityMode.OFF and calls == [] and released == ["stop"] and d.restricted


def test_calibrate_with_no_scores_raises_instead_of_returning_a_default_policy():
    trials = [_trial("kid", Role.CHILD, {}), _trial(None, None, {}), _trial("teen", Role.TEEN, {}),
              _trial(None, Role.CHILD, {}), _trial("mum", Role.ADULT, {})]
    with pytest.raises(ValueError, match="no scores"):
        calibrate(trials, ROLES)
    with pytest.raises(ValueError, match="no scores"):
        calibrate(trials, ROLES, allow_unmet_caps=True)  # the opt-out is for unmet caps, never for no evidence


def test_policy_from_env_is_the_single_source_and_rejects_non_finite_values():
    from onmysayso_voice.speakerid.policy import Policy
    p = Policy.from_env({"SHIM_IDENTITY_THRESHOLD": "0.61", "SHIM_IDENTITY_SHORT_BONUS": "0.05", "SHIM_IDENTITY_MIN_SECONDS": "1.5"})
    assert (p.threshold, p.short_bonus, p.min_seconds) == (0.61, 0.05, 1.5) and Policy.from_env({}) == Policy()
    for bad in ("nan", "inf", "-1", "abc"):
        with pytest.raises(ValueError, match="SHIM_IDENTITY_THRESHOLD"):
            Policy.from_env({"SHIM_IDENTITY_THRESHOLD": bad})


def test_calibrate_raises_when_no_grid_point_meets_the_caps_unless_the_caller_opts_out():
    # Every score in the corpus is the same 0.95 (a child scores exactly like mum): the grid's top point still lets the child in.
    t = [_trial("kid", Role.CHILD, {"mum": 0.95, "kid": 0.1}) for _ in range(20)]
    t += [_trial("mum", Role.ADULT, {"mum": 0.95, "kid": 0.1}) for _ in range(20)]
    t += [_trial(None, None, {"mum": 0.2, "kid": 0.2}), _trial("teen", Role.TEEN, {"mum": 0.1, "teen": 0.95}),
          _trial(None, Role.CHILD, {"mum": 0.2, "kid": 0.2})]
    with pytest.raises(ValueError, match="no policy meets the caps"):
        calibrate(t, ROLES)
    assert isinstance(calibrate(t, ROLES, allow_unmet_caps=True).threshold, float)
