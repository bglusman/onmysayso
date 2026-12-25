"""Identity-tier policy: windowed purity, access resolution, the gate, context cuts, the ledger, learn hooks.

Synthetic vectors and audio only. ``MixEmbedder`` models the property that matters: the embedding of a window is the
sample-share-weighted blend of the voices in it (so a half-adult, half-child window sits between the two).
"""

import json

import numpy as np
import pytest

from onmysayso_voice.speakerid import Decision, IdentityLedger, Policy, ProfileStore, Role, Tier, decide
from onmysayso_voice.speakerid.access import (
    ALL, HIGH_HARM, PROFILES, Cap, DecisionLog, DeviceProfile, IdentityConfig, IdentityMode, UnknownVoice,
    decision_record, device_access, resolve_access, restore_via_factor,
)
from onmysayso_voice.speakerid.context import ContextGuard, session_key
from onmysayso_voice.speakerid.gate import (
    Action, FakeSecondFactor, NoSecondFactor, authorize, classify_directives, privacy_from_text,
)
from onmysayso_voice.speakerid.learn import ConsentSet, LearnRecorder
from onmysayso_voice.speakerid.stt_step import SpeakerIdStep
from onmysayso_voice.speakerid.windows import WindowPolicy, assess

RATE = 16000
VEC = {  # code value in the audio -> voice vector
    0.1: np.array([1.0, 0.0, 0.0, 0.0]),  # mum (adult)
    0.2: np.array([0.0, 1.0, 0.0, 0.0]),  # kid (child)
    0.3: np.array([0.0, 0.0, 1.0, 0.0]),  # a stranger nobody enrolled
    0.4: np.array([0.9, 0.0, 0.0, 0.436]),  # dad (adult), close to mum
    0.5: np.array([0.0, 0.0, 0.0, 1.0]),  # gran (adult), far from mum
}
MUM, KID, STRANGER, DAD, GRAN = 0.1, 0.2, 0.3, 0.4, 0.5
ROLES = {"mum": Role.ADULT, "kid": Role.CHILD, "dad": Role.ADULT, "gran": Role.ADULT}
POL = Policy(threshold=0.9, margin=0.02)


def clip(*segs):
    """segs: (code, seconds); code 0.0 is silence."""
    return np.concatenate([np.full(int(s * RATE), c, np.float32) for c, s in segs])


def embed(x):
    v = np.zeros(4)
    for code, vec in VEC.items():
        v += vec * float(np.mean(np.abs(x - code) < 1e-6))
    return v


def store(*names):
    st = ProfileStore()
    for n in names:
        st.enroll(n, ROLES[n], [VEC[{"mum": MUM, "kid": KID, "dad": DAD, "gran": GRAN}[n]]])
    return st


def whole_clip_decision(x, st):
    """The pre-windowing behaviour: one embedding for the whole clip."""
    return decide(st.scores(embed(x)), st.roles, len(x) / RATE, POL)


# ------------------------------------------------------------------------------------------- A: windowed purity

def test_pure_adult_clip_is_adult_and_pure():
    st = store("mum", "kid")
    r = assess(clip((0, .2), (MUM, 3.0), (0, .2)), embed, st, POL)
    assert r.decision.tier == Tier.ADULT and r.decision.label == "mum" and r.decision.evidence.adult_pure


def test_adult_then_child_is_restricted_though_whole_clip_says_adult():
    st = store("mum", "kid")
    x = clip((MUM, 4.0), (KID, 1.2))
    assert assess(x, embed, st, POL).decision.tier == Tier.RESTRICTED


def test_old_whole_clip_path_would_have_passed_adult_with_a_short_child_tail():
    """Teeth: with a lenient threshold the whole-clip embedding calls adult+child 'adult'; windows must not."""
    st = store("mum", "kid")
    x = clip((MUM, 6.0), (KID, 0.6))
    lenient = Policy(threshold=0.5, margin=0.02)
    old = decide(st.scores(embed(x)), st.roles, len(x) / RATE, lenient)
    assert old.tier == Tier.ADULT
    new = assess(x, embed, st, lenient).decision
    assert new.tier == Tier.RESTRICTED


def test_child_inside_the_endpoint_window_is_restricted():
    st = store("mum", "kid")
    x = clip((MUM, 3.0), (KID, 0.6))  # the child fills more than half of the final window
    d = assess(x, embed, st, POL).decision
    assert d.tier == Tier.RESTRICTED and d.reason in ("impure_windows", "below_threshold", "ambiguous_lower_tier")


def test_child_mixed_in_the_middle_is_restricted():
    st = store("mum", "kid")
    x = clip((MUM, 2.0), (KID, 0.5), (MUM, 2.0))
    assert assess(x, embed, st, POL).decision.tier == Tier.RESTRICTED


def test_child_then_adult_is_restricted():
    st = store("mum", "kid")
    assert assess(clip((KID, 1.0), (MUM, 3.0)), embed, st, POL).decision.tier == Tier.RESTRICTED


def test_two_different_adults_in_one_clip_are_not_one_adult():
    st = store("mum", "dad")
    x = clip((MUM, 2.5), (DAD, 2.5))
    d = assess(x, embed, st, Policy(threshold=0.8, margin=0.02)).decision
    assert d.tier == Tier.RESTRICTED and d.label is None


def test_adult_needs_a_margin_over_the_best_other_speaker_in_every_window():
    st = store("mum", "dad")
    # dad is 0.9 cosine from mum: a pure mum window beats dad by 0.1 only; demand more and it is not pure
    ok = assess(clip((MUM, 3.0)), embed, st, Policy(0.5, 0.02), WindowPolicy(purity_margin=0.05)).decision
    strict = assess(clip((MUM, 3.0)), embed, st, Policy(0.5, 0.02), WindowPolicy(purity_margin=0.2)).decision
    assert ok.tier == Tier.ADULT and strict.tier == Tier.RESTRICTED and strict.reason == "impure_windows"


def test_windows_cover_the_end_of_the_clip():
    from onmysayso_voice.speakerid.windows import window_slices
    spans = window_slices(int(2.7 * RATE), RATE, WindowPolicy())
    assert spans[-1][1] == int(2.7 * RATE) and spans[0][0] == 0 and len(spans) >= 4


def test_silence_is_not_speech_and_never_adult():
    st = store("mum", "kid")
    d = assess(clip((0, 3.0)), embed, st, POL).decision
    assert d.tier == Tier.RESTRICTED


def test_a_clip_shorter_than_a_window_is_one_window():
    st = store("mum", "kid")
    assert assess(clip((MUM, 0.8)), embed, st, Policy(threshold=0.9, margin=0.02, min_seconds=0.5)).decision.tier == Tier.ADULT


# ------------------------------------------------------------------------------- D: the unknown speaker's profile

def test_unknown_profile_is_the_intersection_of_guest_and_child():
    assert PROFILES["unknown"] == PROFILES["guest"] & PROFILES["child"]
    assert Cap.WEB_EGRESS in PROFILES["guest"] and Cap.WEB_EGRESS not in PROFILES["unknown"]
    assert Cap.DEVICE_CONTROL in PROFILES["guest"] and Cap.DEVICE_CONTROL not in PROFILES["unknown"]
    assert PROFILES["unknown"] != PROFILES["guest"] and PROFILES["unknown"] & ~PROFILES["child"] == Cap.NONE
    assert PROFILES["unknown"] & Cap.WEB_EGRESS == Cap.NONE


def test_no_profile_below_adult_holds_a_high_harm_capability():
    for name, caps in PROFILES.items():
        assert name == "adult" or not (caps & HIGH_HARM)


# ----------------------------------------------------------------------------------------- mode and switches

def cfg(**kw):
    return IdentityConfig(**kw)


def resolve(c, x, st, owner_roles=None):
    d = assess(x, embed, st, POL).decision
    return resolve_access(c, d, st.roles, POL), d


ADULT_CLIP = clip((0, .2), (MUM, 3.0), (0, .2))
CHILD_CLIP = clip((0, .2), (KID, 3.0), (0, .2))
STRANGER_CLIP = clip((0, .2), (STRANGER, 3.0), (0, .2))
NOISE_CLIP = clip((0.05, 3.0))


def test_shipped_defaults_are_off_with_both_switches_false_and_change_nothing():
    c = IdentityConfig()
    assert c.mode == IdentityMode.OFF and not c.degrade_on_non_adult and not c.raise_on_adult_match
    assert not c.degrade_on_non_owner and c.device_profile == DeviceProfile.PERSONAL
    st = store("mum", "kid")
    res, _ = resolve(c, CHILD_CLIP, st)
    assert res.applied.profile == "adult" and res.would_be is None and res.applied.caps == ALL


@pytest.mark.parametrize("dp,profile", [("personal", "adult"), ("shared", "household"), ("child", "child")])
def test_off_mode_the_device_profile_alone_decides_even_with_switches_set(dp, profile):
    c = cfg(device_profile=DeviceProfile(dp), degrade_on_non_adult=True, raise_on_adult_match=True)
    res, _ = resolve(c, ADULT_CLIP, store("mum", "kid"))
    assert res.applied.profile == profile and res.would_be is None


def test_off_mode_runs_no_voice_processing_and_stores_nothing(tmp_path):
    calls = []
    lg = IdentityLedger()
    step = SpeakerIdStep(lambda x: calls.append(1) or np.ones(4), store("mum"), POL, lg, mode=IdentityMode.OFF)
    released = []
    step.process(ADULT_CLIP, "hello", released.append)
    assert calls == [] and released == ["hello"] and lg.claim("hello").reason == "no_evidence"
    log = DecisionLog(tmp_path / "d.jsonl", IdentityMode.OFF)
    log.write({"x": 1})
    assert not (tmp_path / "d.jsonl").exists()


def test_learn_mode_applies_no_voice_restriction_and_logs_what_enforce_would_do():
    c = cfg(mode=IdentityMode.LEARN, degrade_on_non_adult=True)
    res, _ = resolve(c, CHILD_CLIP, store("mum", "kid"))
    assert res.applied.profile == "adult" and res.would_be.profile == "child"


def test_enforce_personal_child_match_lowers_the_turn():
    c = cfg(mode=IdentityMode.ENFORCE, degrade_on_non_adult=True)
    res, _ = resolve(c, CHILD_CLIP, store("mum", "kid"))
    assert res.applied.profile == "child" and res.applied.basis == "voice_lower" and not res.applied.caps & HIGH_HARM


def test_enforce_personal_adult_match_stays_full_and_switch_off_stays_full():
    st = store("mum", "kid")
    assert resolve(cfg(mode=IdentityMode.ENFORCE, degrade_on_non_adult=True), ADULT_CLIP, st)[0].applied.profile == "adult"
    assert resolve(cfg(mode=IdentityMode.ENFORCE), CHILD_CLIP, st)[0].applied.profile == "adult"


def test_enforce_personal_voice_can_never_raise():
    c = cfg(mode=IdentityMode.ENFORCE, degrade_on_non_adult=True, raise_on_adult_match=True,
            device_profile=DeviceProfile.CHILD)
    assert resolve(c, ADULT_CLIP, store("mum", "kid"))[0].applied.profile == "child"


def test_unknown_voice_restrict_vs_device_default_on_a_personal_device():
    st = store("mum", "kid")
    restrict = cfg(mode=IdentityMode.ENFORCE, degrade_on_non_adult=True, unknown_voice=UnknownVoice.RESTRICT)
    keep = cfg(mode=IdentityMode.ENFORCE, degrade_on_non_adult=True, unknown_voice=UnknownVoice.DEVICE_DEFAULT)
    assert resolve(restrict, STRANGER_CLIP, st)[0].applied.profile == "unknown"
    assert resolve(keep, STRANGER_CLIP, st)[0].applied.profile == "adult"


def test_enforce_shared_pure_adult_match_raises_to_that_adults_standing():
    c = cfg(mode=IdentityMode.ENFORCE, device_profile=DeviceProfile.SHARED, raise_on_adult_match=True)
    res, _ = resolve(c, ADULT_CLIP, store("mum", "kid"))
    assert res.applied.profile == "adult" and res.applied.basis == "voice_raise" and res.applied.person == "mum"


def test_a_raise_never_reaches_high_harm_on_a_shared_device():
    c = cfg(mode=IdentityMode.ENFORCE, device_profile=DeviceProfile.SHARED, raise_on_adult_match=True)
    res, _ = resolve(c, ADULT_CLIP, store("mum", "kid"))
    assert res.applied.caps & HIGH_HARM == Cap.NONE and Cap.PRIVACY_OVERRIDE in res.applied.caps


def test_a_raise_uses_the_adults_standing_not_always_full_adult():
    c = IdentityConfig(mode=IdentityMode.ENFORCE, device_profile=DeviceProfile.SHARED, raise_on_adult_match=True,
                       standing={"mum": "teen"})
    res, _ = resolve(c, ADULT_CLIP, store("mum", "kid"))
    assert res.applied.profile == "teen" and Cap.PRIVACY_OVERRIDE not in res.applied.caps


def test_shared_device_without_the_raise_switch_stays_household():
    c = cfg(mode=IdentityMode.ENFORCE, device_profile=DeviceProfile.SHARED)
    assert resolve(c, ADULT_CLIP, store("mum", "kid"))[0].applied.profile == "household"


def test_shared_impure_adult_does_not_raise():
    c = cfg(mode=IdentityMode.ENFORCE, device_profile=DeviceProfile.SHARED, raise_on_adult_match=True)
    st = store("mum", "kid")
    for x in (clip((MUM, 4.0), (KID, 1.2)), clip((MUM, 3.0), (KID, 0.6)), CHILD_CLIP, STRANGER_CLIP, NOISE_CLIP):
        assert resolve(c, x, st)[0].applied.profile == "household"


def test_shared_raise_needs_an_adult_not_a_teen_or_child():
    c = cfg(mode=IdentityMode.ENFORCE, device_profile=DeviceProfile.SHARED, raise_on_adult_match=True)
    assert resolve(c, CHILD_CLIP, store("mum", "kid"))[0].applied.profile == "household"


def test_no_evidence_is_an_unknown_voice_not_an_adult():
    c = cfg(mode=IdentityMode.ENFORCE, degrade_on_non_adult=True)
    assert resolve_access(c, None, {}, POL).applied.profile == "unknown"


# -------------------------------------------------------------------------------------- degrade_on_non_owner

OWNER_CFG = dict(mode=IdentityMode.ENFORCE, degrade_on_non_owner=True, owner="mum", unknown_voice=UnknownVoice.DEVICE_DEFAULT)


def test_non_owner_owner_matches_keeps_full_access():
    assert resolve(cfg(**OWNER_CFG), ADULT_CLIP, store("mum", "kid"))[0].applied.profile == "adult"


def test_non_owner_stranger_is_degraded():
    res, _ = resolve(cfg(**OWNER_CFG), STRANGER_CLIP, store("mum", "kid"))
    assert res.applied.profile == "unknown" and res.applied.reason == "clear_non_owner"


def test_non_owner_another_enrolled_adult_is_degraded_to_household_not_unknown():
    res, _ = resolve(cfg(**OWNER_CFG), clip((0, .2), (GRAN, 3.0), (0, .2)), store("mum", "gran"))
    assert res.applied.profile == "household"


def test_non_owner_without_an_enrolled_owner_voice_changes_nothing():
    res, _ = resolve(cfg(**OWNER_CFG), STRANGER_CLIP, store("kid"))  # the owner has no enrolment
    assert res.applied.profile == "adult"
    res2, _ = resolve(cfg(**{**OWNER_CFG, "owner": None}), STRANGER_CLIP, store("mum", "kid"))
    assert res2.applied.profile == "adult"


def test_non_owner_mixed_owner_and_stranger_windows_are_degraded():
    x = clip((0, .4), (MUM, 2.0), (STRANGER, 2.0), (0, .4))
    res, _ = resolve(cfg(**OWNER_CFG), x, store("mum", "kid"))
    assert res.applied.profile == "unknown"


def test_non_owner_switch_off_changes_nothing():
    res, _ = resolve(cfg(**{**OWNER_CFG, "degrade_on_non_owner": False}), STRANGER_CLIP, store("mum", "kid"))
    assert res.applied.profile == "adult"


def test_non_owner_noisy_low_confidence_audio_does_not_degrade_on_this_switch_alone():
    # no pause in the clip, so no noise floor to read: the owner score is low but not a confident mismatch
    res, d = resolve(cfg(**OWNER_CFG), clip((STRANGER, 3.0)), store("mum", "kid"))
    assert d.evidence.windows and all(w.snr_db < 10 for w in d.evidence.windows)
    assert res.applied.profile == "adult"  # unknown_voice=device_default and the non-adult switch is off
    # and the unknown_voice setting is what governs it
    res2, _ = resolve(cfg(**{**OWNER_CFG, "unknown_voice": UnknownVoice.RESTRICT}), clip((STRANGER, 3.0)), store("mum", "kid"))
    assert res2.applied.profile == "unknown"


def test_non_owner_recovery_without_voice_restores_the_device_tier():
    c = cfg(**OWNER_CFG)
    res, _ = resolve(c, STRANGER_CLIP, store("mum", "kid"))
    yes, no = FakeSecondFactor(True), FakeSecondFactor(False)
    assert restore_via_factor(res.applied, c, no).profile == "unknown"
    restored = restore_via_factor(res.applied, c, yes, device="d1")
    assert restored.profile == "adult" and restored.basis == "restored" and yes.calls == [("restore_device_tier", "d1", "mum")]
    assert restore_via_factor(res.applied, c, FakeSecondFactor(raises=RuntimeError("x"))).profile == "unknown"
    assert restore_via_factor(device_access(c), c, yes).basis == "device"  # nothing to restore


# ----------------------------------------------------------------------------------- config parsing

def test_config_from_dict_and_env_validate_values():
    c = IdentityConfig.from_dict({"mode": "enforce", "device_profile": "shared", "raise_on_adult_match": True})
    assert c.mode == IdentityMode.ENFORCE and c.device_profile == DeviceProfile.SHARED and c.raise_on_adult_match
    with pytest.raises(ValueError, match="identity.mode"):
        IdentityConfig.from_dict({"mode": "enforcing"})
    with pytest.raises(ValueError, match="unknown identity setting"):
        IdentityConfig.from_dict({"degrade_on_nonadult": True})
    with pytest.raises(ValueError, match="true or false"):
        IdentityConfig.from_dict({"degrade_on_non_adult": "yes"})
    assert IdentityConfig.from_env({}).mode == IdentityMode.OFF
    e = IdentityConfig.from_env({"SHIM_IDENTITY_MODE": "learn", "SHIM_DEGRADE_ON_NON_ADULT": "1"})
    assert e.mode == IdentityMode.LEARN and e.degrade_on_non_adult
    with pytest.raises(ValueError, match="SHIM_RAISE_ON_ADULT_MATCH"):
        IdentityConfig.from_env({"SHIM_RAISE_ON_ADULT_MATCH": "maybe"})


# ------------------------------------------------------------------------------------------ decision record

def test_decision_record_has_no_text_audio_or_embedding_and_survives_json(tmp_path):
    c = cfg(mode=IdentityMode.LEARN, degrade_on_non_adult=True)
    res, d = resolve(c, CHILD_CLIP, store("mum", "kid"))
    rec = decision_record(c, "dev1", d, res)
    log = DecisionLog(tmp_path / "x" / "d.jsonl", IdentityMode.LEARN)
    log.write(rec)
    row = json.loads((tmp_path / "x" / "d.jsonl").read_text())
    assert row["schema"] == "identity-decision/1" and row["would_be_profile"] == "child" and row["applied_profile"] == "adult"
    assert set(row) == {"schema", "ts", "device", "mode", "device_profile", "switches", "voice", "applied_profile",
                        "applied_basis", "would_be_profile"}
    assert not any(k in json.dumps(row) for k in ("embedding", "samples", "text", "transcript"))
    assert oct((tmp_path / "x" / "d.jsonl").stat().st_mode & 0o777) == "0o600"


def test_decision_log_refuses_a_git_checkout(tmp_path):
    (tmp_path / ".git").mkdir()
    with pytest.raises(ValueError, match="git checkout"):
        DecisionLog(tmp_path / "d.jsonl", IdentityMode.LEARN)


# ----------------------------------------------------------------------------------- learn hooks and consent

class Sink:
    def __init__(self):
        self.got = []

    def store(self, person, embedding):
        self.got.append((person, embedding))


def test_learn_stores_an_embedding_only_for_a_consenting_person_in_learn_mode():
    sink = Sink()
    rec = LearnRecorder(ConsentSet({"mum"}), sink)
    v = np.ones(192, np.float32)
    assert rec.observe(IdentityMode.LEARN, "mum", v) and sink.got[0][0] == "mum"
    assert not rec.observe(IdentityMode.LEARN, "kid", v)  # no consent
    assert not rec.observe(IdentityMode.ENFORCE, "mum", v) and not rec.observe(IdentityMode.OFF, "mum", v)
    assert not rec.observe(IdentityMode.LEARN, None, v)  # nobody named
    assert len(sink.got) == 1


def test_learn_refuses_raw_audio_sized_input():
    sink = Sink()
    rec = LearnRecorder(ConsentSet({"mum"}), sink)
    assert not rec.observe(IdentityMode.LEARN, "mum", np.zeros(16000, np.float32)) and sink.got == []
    assert not rec.observe(IdentityMode.LEARN, "mum", np.full(8, np.nan)) and sink.got == []


def test_step_in_learn_mode_hands_the_embedding_to_the_sink_after_recording():
    sink = Sink()
    lg = IdentityLedger()
    step = SpeakerIdStep(embed, store("mum", "kid"), POL, lg, mode=IdentityMode.LEARN, device="d",
                         learn=LearnRecorder(ConsentSet({"mum"}), sink))
    step.process(ADULT_CLIP, "hello there", lambda t: None)
    assert [p for p, _ in sink.got] == ["mum"] and sink.got[0][1].shape == (4,)


# ------------------------------------------------------------------------------- H: ledger and step ordering

def mk(label, tier=Tier.ADULT):
    return Decision(label, tier, 0.9, 0.5, "ok")


def test_ledger_exact_match_does_not_confuse_lock_with_unlock():
    lg = IdentityLedger()
    lg.record("unlock the front door", mk("mum"))
    m = lg.claim("lock the front door")
    assert m.reason == "no_evidence" and m.decision.restricted
    assert lg.claim("unlock the front door").decision.label == "mum"


def test_ledger_entries_do_not_cross_devices():
    lg = IdentityLedger()
    lg.record("stop", mk("mum"), device="kitchen")
    assert lg.claim("stop", device="office").reason == "no_evidence"
    assert lg.claim("stop", device="kitchen").decision.label == "mum"


def test_ledger_an_unclaimed_entry_is_not_inherited_by_a_later_turn():
    t = [100.0]
    lg = IdentityLedger(clock=lambda: t[0])
    lg.record("what time is it", mk("mum"))  # HA answered this one itself: never claimed
    t[0] += 3.5  # the child asks the same words later; the child's own entry is missing
    assert lg.claim("what time is it").reason == "no_evidence"


def test_ledger_claiming_a_later_entry_drops_older_unclaimed_ones():
    t = [100.0]
    lg = IdentityLedger(clock=lambda: t[0])
    lg.record("turn on the light", mk("mum"))
    t[0] += 1.0
    lg.record("stop the music", mk("kid", Tier.RESTRICTED))
    assert lg.claim("stop the music").decision.label == "kid"
    t[0] += 0.5
    assert lg.claim("turn on the light").reason == "no_evidence"  # belonged to an earlier, unclaimed turn


def test_ledger_discard_unclaimed_hook():
    lg = IdentityLedger()
    lg.record("stop", mk("mum"), device="d")
    assert lg.discard_unclaimed("d") == 1 and lg.claim("stop", device="d").reason == "no_evidence"


def test_step_records_before_the_transcript_is_released():
    lg = IdentityLedger()
    step = SpeakerIdStep(embed, store("mum", "kid"), POL, lg, device="d", mode=IdentityMode.ENFORCE)
    seen = []

    def release(text):  # a downstream consumer that asks the ledger the moment it has the text
        seen.append(lg.claim(text, device="d"))

    step.process(ADULT_CLIP, "turn on the lights", release)
    assert seen[0].reason == "matched" and seen[0].decision.label == "mum"


def test_step_still_releases_when_the_ledger_is_broken_and_the_turn_is_restricted():
    class Broken(IdentityLedger):
        def record(self, *a, **k):
            raise RuntimeError("disk")
    got = []
    step = SpeakerIdStep(embed, store("mum"), POL, Broken(), mode=IdentityMode.ENFORCE)
    step.process(ADULT_CLIP, "hello", got.append)
    assert got == ["hello"]


def test_ledger_serialises_per_device_under_threads():
    import threading
    lg = IdentityLedger()
    out = []

    def work(dev):
        for i in range(50):
            lg.record(f"say {i}", mk(dev), device=dev)
            out.append((dev, lg.claim(f"say {i}", device=dev).decision.label))
    ts = [threading.Thread(target=work, args=(d,)) for d in ("a", "b", "c")]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert all(dev == label for dev, label in out) and len(out) == 150


# ------------------------------------------------------------------------------------------ E: context follows tier

def convo(*texts):
    out = [{"role": "system", "content": "sys"}]
    for i, t in enumerate(texts):
        out += [{"role": "user", "content": t}, {"role": "assistant", "content": f"a{i}"}]
    return out[:-1]  # the last user turn has no reply yet


def access(profile, device=DeviceProfile.PERSONAL):
    return device_access(IdentityConfig()).lower_to(profile, "voice_lower") if profile != "adult" else device_access(IdentityConfig())


def test_a_childs_follow_up_never_carries_the_adults_earlier_turns():
    g = ContextGuard()
    adult_msgs = convo("what is on my private calendar", "and tomorrow")
    kept, cut = g.apply("d", access("adult"), adult_msgs)
    assert cut == 0 and kept == adult_msgs
    child_msgs = convo("what is on my private calendar", "and tomorrow", "tell me a story")
    kept, cut = g.apply("d", access("child"), child_msgs)
    text = " ".join(m["content"] for m in kept)
    assert cut == 2 and "calendar" not in text and "tomorrow" not in text and "a0" not in text and "tell me a story" in text
    assert kept[0]["role"] == "system"


def test_context_cut_takes_tool_results_with_the_turn():
    g = ContextGuard()
    m = [{"role": "user", "content": "read my notes"}, {"role": "assistant", "content": "", "tool_calls": [{}]},
         {"role": "tool", "content": "SECRET NOTE"}, {"role": "assistant", "content": "ok"},
         {"role": "user", "content": "hi"}]
    g.apply("d", access("adult"), m[:1])
    g.apply("d", access("adult"), m[:4] + [{"role": "user", "content": "x"}])
    kept, cut = g.apply("d", access("child"), m)
    assert cut == 1 and "SECRET NOTE" not in str(kept) and kept[-1]["content"] == "hi"


def test_context_unrecorded_earlier_turns_are_treated_as_the_highest_tier():
    kept, cut = ContextGuard().apply("d", access("child"), convo("one", "two"))
    assert cut == 1 and [m["content"] for m in kept if m["role"] == "user"] == ["two"]


def test_context_adult_keeps_a_childs_earlier_turns_and_devices_do_not_mix():
    g = ContextGuard()
    g.apply("d", access("child"), convo("tell a story"))
    kept, cut = g.apply("d", access("adult"), convo("tell a story", "and another"))
    assert cut == 0
    _, cut2 = g.apply("other", access("child"), convo("tell a story", "and another"))
    assert cut2 == 1  # the other device has no record of the first turn: assumed highest


def test_a_lower_tier_saying_the_same_words_does_not_lower_the_adults_record():
    g = ContextGuard()
    g.apply("d", access("adult"), convo("what is on my calendar"))  # the adult's turn is recorded at the adult tier
    g.apply("d", access("child"), convo("what is on my calendar"))  # a child says the same words on the same device
    adult_conversation = convo("what is on my calendar", "and tomorrow", "thanks")
    kept, cut = g.apply("d", access("child"), adult_conversation)
    assert cut == 2 and "a0" not in " ".join(m["content"] for m in kept)  # the adult's reply still does not reach the child
    assert g.apply("d", access("adult"), adult_conversation)[1] == 0  # and an adult is not cut for it


def test_session_key_depends_on_device_and_tier():
    m = convo("hello")
    assert len({session_key("a", "adult", m), session_key("b", "adult", m), session_key("a", "child", m)}) == 3


# --------------------------------------------------------------------- F and gate: second factor, directives

@pytest.mark.parametrize("action", [Action.LOCK, Action.PURCHASE, Action.READ_PRIVATE_MEMORY, Action.ENABLE_HOSTED_AUDIO])
def test_high_harm_needs_a_second_factor_whatever_the_tier(action):
    adult = device_access(IdentityConfig())
    assert not authorize(adult, action).allowed  # no factor wired: no
    assert not authorize(adult, action, NoSecondFactor()).allowed
    assert not authorize(adult, action, FakeSecondFactor(False)).allowed
    f = FakeSecondFactor(True)
    r = authorize(adult, action, f, device="d")
    assert r.allowed and r.second_factor_used and f.calls == [(action.value, "d", None)]
    assert not authorize(adult, action, FakeSecondFactor(raises=RuntimeError("x"))).allowed


def test_a_factor_cannot_add_a_capability_the_tier_lacks():
    child = access("child")
    f = FakeSecondFactor(True)
    r = authorize(child, Action.LOCK, f)
    assert not r.allowed and r.reason == "missing_capability" and f.calls == []


def test_ordinary_actions_need_only_the_capability():
    assert authorize(access("child"), Action.SET_TIMER).allowed
    assert not authorize(access("unknown"), Action.WEB_SEARCH).allowed
    assert not authorize(access("child"), Action.WEB_SEARCH).allowed
    assert authorize(access("guest"), Action.WEB_SEARCH).allowed


def test_spoken_switches_need_a_certain_adult_from_the_device_or_a_factor():
    assert classify_directives("Librarian, use Gemini") == {Action.USE_HOSTED_SWITCH}
    assert classify_directives("tell everyone dinner is at six") == {Action.WIDEN_VISIBILITY}
    assert classify_directives("what time is it") == frozenset()
    personal = device_access(IdentityConfig())
    assert authorize(personal, Action.USE_HOSTED_SWITCH).allowed and authorize(personal, Action.WIDEN_VISIBILITY).allowed
    child = access("child")
    assert not authorize(child, Action.USE_HOSTED_SWITCH, FakeSecondFactor(True)).allowed  # lacks the capability
    # a shared device raised by a voice match is a probability, not a certainty: it needs the factor
    shared_cfg = IdentityConfig(mode=IdentityMode.ENFORCE, device_profile=DeviceProfile.SHARED, raise_on_adult_match=True)
    raised, _ = resolve(shared_cfg, ADULT_CLIP, store("mum", "kid"))
    r = authorize(raised.applied, Action.USE_HOSTED_SWITCH)
    assert not r.allowed and r.reason == "needs_certain_adult"
    assert authorize(raised.applied, Action.USE_HOSTED_SWITCH, FakeSecondFactor(True)).allowed


def test_text_derived_privacy_may_only_tighten():
    assert privacy_from_text("private", "normal") == "private"
    assert privacy_from_text("normal", "private") == "private"
    assert privacy_from_text("off_the_record", "private") == "off_the_record"
    with pytest.raises(ValueError):
        privacy_from_text("normal", "public")


def test_access_privacy_floor_follows_hosted_capability():
    assert device_access(IdentityConfig()).privacy_floor == "normal"
    assert access("child").privacy_floor == "private" and access("unknown").privacy_floor == "private"
    assert device_access(IdentityConfig(device_profile=DeviceProfile.SHARED)).privacy_floor == "private"


def test_text_can_only_lower_access():
    adult, child = device_access(IdentityConfig()), access("child")
    assert adult.only_lower(child).caps == child.caps and child.only_lower(adult).caps == child.caps
    assert not adult.lower_to("child", "x").caps & ~child.caps


def test_only_a_full_adult_turn_keeps_utterance_text():
    assert device_access(IdentityConfig()).logs_text
    assert not access("child").logs_text and not device_access(IdentityConfig(device_profile=DeviceProfile.SHARED)).logs_text


# ------------------------------------------------------------------------ Review: windows, roles, owner, only_lower

def test_a_window_matching_an_enrolled_child_is_not_masked_by_a_below_threshold_whole_clip():
    st = store("mum", "kid")
    d = assess(clip((0, .2), (KID, 1.6), (STRANGER, 1.6), (0, .2)), embed, st, POL).decision
    assert d.tier == Tier.RESTRICTED and "kid" in d.plausible  # the evidence that names the child is the one reported


def test_unknown_profile_roles_default_to_child_never_adult():
    st_roles = {"mum": Role.ADULT}
    d = Decision(None, Tier.RESTRICTED, 0.9, 0.0, "ambiguous_lower_tier", ("mum", "ghost"))
    c = cfg(mode=IdentityMode.ENFORCE, degrade_on_non_adult=True)
    assert resolve_access(c, d, st_roles, POL).applied.profile == "child"


def test_the_decisions_own_tier_lowers_the_profile():
    d = Decision(None, Tier.TEEN, 0.9, 0.0, "too_short", ("tn",))
    c = cfg(mode=IdentityMode.ENFORCE, degrade_on_non_adult=True)
    assert resolve_access(c, d, {"tn": Role.TEEN}, POL).applied.profile == "teen"
    d2 = Decision(None, Tier.RESTRICTED, 0.9, 0.0, "too_short", ("tn",))
    assert resolve_access(c, d2, {"tn": Role.TEEN}, POL).applied.profile == "child"


def test_another_enrolled_adult_on_a_noisy_clip_does_not_keep_owner_standing():
    x = clip((GRAN, 3.0))  # no pause: no noise floor, every window reads as noisy, the owner check sees nothing
    res, d = resolve(cfg(**OWNER_CFG), x, store("mum", "gran"))
    assert d.evidence.adult_pure and d.label == "gran"
    assert res.applied.profile == "household" and res.applied.person == "gran"


def test_the_owner_on_a_noisy_clip_keeps_owner_standing():
    res, _ = resolve(cfg(**OWNER_CFG), clip((MUM, 3.0)), store("mum", "gran"))
    assert res.applied.profile == "adult"


def test_a_short_clip_is_never_adult_pure_by_default():
    st = store("mum", "kid")
    assert Policy().min_seconds == 1.0
    d = assess(clip((MUM, 0.6)), embed, st, Policy(threshold=0.9, margin=0.02)).decision
    assert d.tier == Tier.RESTRICTED and not d.evidence.adult_pure


def test_only_lower_drops_the_held_person_when_the_other_side_is_lower():
    from onmysayso_voice.speakerid.access import TurnAccess
    mum = TurnAccess("adult", ALL, DeviceProfile.SHARED, "voice_raise", "mum", "adult_match_pure")
    kid = device_access(IdentityConfig(device_profile=DeviceProfile.SHARED)).lower_to("child", "voice_lower", "kid")
    low = mum.only_lower(kid)
    assert low.caps == kid.caps and low.person != "mum" and low.basis == "voice_lower"
    assert kid.only_lower(mum).person != "mum"  # whichever side held the higher record, it is not inherited
    assert mum.only_lower(mum).person == "mum"  # nothing differs: unchanged
    other = TurnAccess("adult", ALL, DeviceProfile.SHARED, "voice_raise", "dad", "adult_match_pure")
    assert mum.only_lower(other).person is None  # same caps, different person: nobody in particular
