// Voice identification can only lower a turn, except the one declared raise on a shared device, which is bounded by
// the device ceiling (never a high-harm capability).
//
// Python source modeled: libs/onmysayso-voice/src/onmysayso_voice/speakerid/access.py
//   device_access, enforce_access, resolve_access, TurnAccess.lower_to (TurnAccess.only_lower is NOT modeled).
// Abstracted: the audio/Decision/Evidence evaluation is summarised by VoiceFacts (the booleans enforce_access computes
// from a Decision before it branches); how a score becomes a fact is the voice library's job, not this model's.
// `mode` (off/learn/enforce) and the three switches are modeled exactly.
include "Caps.dfy"
module Voice {
  import opened Caps

  datatype Option<T> = None | Some(v: T)
  datatype IdMode = Off | Learn | Enforce

  datatype Cfg = Cfg(mode: IdMode, dev: DevProfile, degradeNonAdult: bool, degradeNonOwner: bool,
                     raiseOnAdultMatch: bool, unknownVoiceRestrict: bool)

  // What enforce_access derives from the voice Decision before choosing a branch.
  //  adultPure: pure match for an enrolled adult (also true only if that label's role is adult)
  //  hasLabel: the Decision names a person (needed for the shared-device raise)
  //  standing: the adult's standing profile (cfg.standing or "adult")
  //  ownerAbsent: some clean window is clearly NOT the enrolled owner (only when degradeNonOwner can apply)
  //  otherAdult: a pure match for another enrolled adult while an owner is configured
  //  nonAdult: the lowest non-adult profile among the plausible matches, if any
  datatype Facts = Facts(adultPure: bool, hasLabel: bool, standing: Profile, ownerAbsent: bool, otherAdult: bool,
                         nonAdult: Option<Profile>)

  datatype Applied = Applied(profile: Profile, caps: CapSet, voice: bool)

  function DeviceAccess(c: Cfg): Applied {
    var p := DeviceBase(c.dev);
    Applied(p, ProfileCaps(p), false)
  }

  // TurnAccess.lower_to: intersection with the target profile's caps.
  function LowerTo(base: Applied, p: Profile): Applied {
    Applied(p, base.caps * ProfileCaps(p), true)
  }

  function EnforceAccess(c: Cfg, f: Facts): Applied {
    var base := DeviceAccess(c);
    if c.dev == ChildDevice then base
    else if c.dev == Shared then
      (if c.raiseOnAdultMatch && f.adultPure && f.hasLabel then
         Applied(f.standing, base.caps + (ProfileCaps(f.standing) * DeviceCeiling(c.dev)), true)
       else base)
    else // personal device: a voice may only lower
      if c.degradeNonOwner && (f.ownerAbsent || f.otherAdult) then
        LowerTo(base, if f.adultPure then Household else Unknown)
      else if f.adultPure then base
      else if c.degradeNonAdult && f.nonAdult.Some? then LowerTo(base, f.nonAdult.v)
      else if (c.degradeNonAdult || c.degradeNonOwner) && c.unknownVoiceRestrict then LowerTo(base, Unknown)
      else base
  }

  // resolve_access: off and learn apply the device profile unchanged (learn only records what enforce would do).
  function ResolveAccess(c: Cfg, f: Facts): Applied {
    match c.mode
    case Off => DeviceAccess(c)
    case Learn => DeviceAccess(c)
    case Enforce => EnforceAccess(c, f)
  }

  // ------------------------------------------------------------------------------------------- PROPERTY 1 (voice)
  // Whatever the voice says, the turn never exceeds the device ceiling: a shared device never reaches high harm.
  lemma VoiceWithinCeiling(c: Cfg, f: Facts)
    ensures ResolveAccess(c, f).caps <= DeviceCeiling(c.dev)
  {
    ProfileFacts();
    forall d: DevProfile ensures ProfileCaps(DeviceBase(d)) <= DeviceCeiling(d) {}
    if c.mode == Enforce && c.dev == Shared && c.raiseOnAdultMatch && f.adultPure && f.hasLabel {
      assert ProfileCaps(f.standing) * DeviceCeiling(c.dev) <= DeviceCeiling(c.dev);
    }
  }

  // On a personal or child device the voice can only lower: the result is a subset of the device's own caps.
  lemma VoiceOnlyLowersOffShared(c: Cfg, f: Facts)
    requires c.dev != Shared
    ensures ResolveAccess(c, f).caps <= DeviceAccess(c).caps
  {
  }

  // On a shared device the voice may raise, but only up to the ceiling that excludes high harm.
  lemma SharedRaiseNeverHighHarm(c: Cfg, f: Facts)
    requires c.dev == Shared
    ensures ResolveAccess(c, f).caps * HighHarm == {}
  {
    VoiceWithinCeiling(c, f);
  }

  // Modes off and learn never change what the device alone gives.
  lemma OffAndLearnIgnoreVoice(c: Cfg, f: Facts, g: Facts)
    requires c.mode != Enforce
    ensures ResolveAccess(c, f) == ResolveAccess(c, g) == DeviceAccess(c)
  {
  }

  // A child device is never raised.
  lemma ChildDeviceNeverRaised(c: Cfg, f: Facts)
    requires c.dev == ChildDevice
    ensures ResolveAccess(c, f).caps == ProfileCaps(Child)
  {
  }

  // Non-vacuity: the raise really happens, and it really is bounded; a personal device really is lowered.
  lemma Witness_Voice()
    ensures var shared := Cfg(Enforce, Shared, false, false, true, true);
            var f := Facts(true, true, Adult, false, false, None);
            ResolveAccess(shared, f).caps == All - HighHarm && ResolveAccess(shared, f).caps > HouseholdCaps
    ensures var personal := Cfg(Enforce, Personal, true, false, false, true);
            var f := Facts(false, false, Adult, false, false, Some(Child));
            ResolveAccess(personal, f).caps == ChildCaps && ResolveAccess(personal, f).caps < All
    ensures var personal := Cfg(Enforce, Personal, true, false, false, true);
            var f := Facts(false, false, Adult, false, false, None);
            ResolveAccess(personal, f).caps == ProfileCaps(Unknown)
    ensures var personal := Cfg(Learn, Personal, true, true, false, true);
            var f := Facts(false, false, Adult, true, false, Some(Child));
            ResolveAccess(personal, f).caps == All
  {
    assert WebEgress in (All - HighHarm) && WebEgress !in HouseholdCaps;
    assert HouseholdCaps <= All - HighHarm;
    assert ChildCaps < All;
  }

  // ------------------------------------------------------------------------------------------- orthogonal room policy
  // Models the satellite-side policy (apps/esphome-satellite/src/esphome_satellite/config.py and
  // apps/local-satellite/src/local_satellite/session.py):
  //   - RoomKind (Private | Shared) is orthogonal to whether enrolled people are recognized.
  //   - RecordingConsent is orthogonal to RoomKind (both rooms require consent; Shared additionally requires everyone).
  //     Note: RoomRecordingActive models only local_satellite.session.recording_check's room/consent gate (assuming
  //     wake == "acoustic" and a valid account); it does not model esphome_satellite.hearing.make_recorder.
  //   - SpeakerTier gives each person/turn its own ceiling; unknown voices get unknownCeiling.
  //     Note: RoomTurn holds a single Option<PersonEntry> and does not model shared-account min(names) aggregation.
  //   - isChild on a person restricts them to ChildTier/RESTRICTED independent of enrollment state.
  datatype RoomKind = PrivateRoom | SharedRoom
  datatype SpeakerTier = AdultTier | TeenTier | ChildTier | UnknownTier
  datatype RecordingConsent = ConsentOff | ConsentOn
  datatype PersonEntry = PersonEntry(enrolled: bool, hasRole: bool, role: SpeakerTier, isChild: bool)
  datatype RoomCfg = RoomCfg(kind: RoomKind, consent: RecordingConsent, hasPeople: bool, unknownCeiling: SpeakerTier)
  datatype RoomTurn = RoomTurn(recognized: bool, person: Option<PersonEntry>, recordingRequested: bool,
                               recordingEveryone: bool)

  function RoomKindName(k: RoomKind): string {
    match k case PrivateRoom => "private" case SharedRoom => "shared"
  }

  function SpeakerTierName(t: SpeakerTier): string {
    match t
    case AdultTier => "adult"
    case TeenTier => "teen"
    case ChildTier => "restricted"
    case UnknownTier => "restricted"
  }

  function SpeakerTierRank(t: SpeakerTier): nat {
    match t
    case AdultTier => 2
    case TeenTier => 1
    case ChildTier => 0
    case UnknownTier => 0
  }

  function RoomSpeakerCeiling(rc: RoomCfg, t: RoomTurn): SpeakerTier {
    if !rc.hasPeople then
      if rc.kind == PrivateRoom then AdultTier else UnknownTier
    else if !t.recognized || t.person.None? then
      rc.unknownCeiling
    else
      var p := t.person.v;
      if p.isChild then ChildTier
      else if p.hasRole then p.role
      else if p.enrolled then AdultTier
      else UnknownTier
  }

  function RoomRecordingActive(rc: RoomCfg, t: RoomTurn): bool {
    t.recordingRequested && rc.consent == ConsentOn && (rc.kind == PrivateRoom || t.recordingEveryone)
  }

  // (a) Enrolled adults can be recognized with adult ceiling in Shared rooms (RoomKind != disabling speaker ID).
  lemma EnrolledAdultRecognizedInShared(rc: RoomCfg, t: RoomTurn)
    requires rc.kind == SharedRoom && rc.hasPeople
    requires t.recognized && t.person.Some?
    requires t.person.v.enrolled && (!t.person.v.hasRole || t.person.v.role == AdultTier) && !t.person.v.isChild
    ensures RoomSpeakerCeiling(rc, t) == AdultTier
  {
  }

  // (b) Unknown or unrecognized voices always equal the configured unknown ceiling (never unconditionally AdultTier).
  lemma UnknownVoiceCappedAtConfiguredUnknownTier(rc: RoomCfg, t: RoomTurn)
    requires rc.hasPeople && (!t.recognized || t.person.None?)
    ensures RoomSpeakerCeiling(rc, t) == rc.unknownCeiling
  {
  }

  // (c) RecordingConsent is independent of RoomKind: without consent nothing records in any room,
  //     SharedRoom additionally requires everyone mode, and PrivateRoom records with consent regardless of everyone.
  lemma RecordingConsentIndependentOfRoomKind(rc: RoomCfg, t: RoomTurn)
    ensures rc.consent == ConsentOff ==> !RoomRecordingActive(rc, t)
    ensures rc.kind == SharedRoom && !t.recordingEveryone ==> !RoomRecordingActive(rc, t)
    ensures rc.kind == PrivateRoom && t.recordingRequested && rc.consent == ConsentOn ==> RoomRecordingActive(rc, t)
    ensures t.recordingRequested && rc.consent == ConsentOn && t.recordingEveryone ==> RoomRecordingActive(rc, t)
  {
  }

  // (d) isChild restricts a person to rank 0 (RESTRICTED) regardless of enrollment state or declared role.
  lemma ChildAlwaysRestrictedIndependentOfEnrollment(rc: RoomCfg, t: RoomTurn)
    requires rc.hasPeople && t.recognized && t.person.Some? && t.person.v.isChild
    ensures RoomSpeakerCeiling(rc, t) == ChildTier
    ensures SpeakerTierRank(RoomSpeakerCeiling(rc, t)) == 0
  {
  }

  lemma Witness_RoomPolicy()
    // Enrolled adult in Shared room with ConsentOff is recognized as AdultTier and not recorded.
    ensures RoomSpeakerCeiling(RoomCfg(SharedRoom, ConsentOff, true, UnknownTier),
                               RoomTurn(true, Some(PersonEntry(true, true, AdultTier, false)), true, true)) == AdultTier
    ensures !RoomRecordingActive(RoomCfg(SharedRoom, ConsentOff, true, UnknownTier),
                                 RoomTurn(true, Some(PersonEntry(true, true, AdultTier, false)), true, true))
    // Unknown voice in Private room is capped at UnknownTier (not AdultTier).
    ensures RoomSpeakerCeiling(RoomCfg(PrivateRoom, ConsentOn, true, UnknownTier),
                               RoomTurn(false, None, true, false)) == UnknownTier
    // Unrecognized voice on an enrolled adult's account is still capped at UnknownTier.
    ensures RoomSpeakerCeiling(RoomCfg(SharedRoom, ConsentOff, true, UnknownTier),
                               RoomTurn(false, Some(PersonEntry(true, true, AdultTier, false)), false, false)) == UnknownTier
    // RecordingConsent allows recording in both Private (even without everyone) and Shared (everyone) rooms.
    ensures RoomRecordingActive(RoomCfg(PrivateRoom, ConsentOn, true, UnknownTier),
                                RoomTurn(true, Some(PersonEntry(true, true, AdultTier, false)), true, false))
    ensures RoomRecordingActive(RoomCfg(SharedRoom, ConsentOn, true, UnknownTier),
                                RoomTurn(true, Some(PersonEntry(true, true, AdultTier, false)), true, true))
    // Shared room with ConsentOn but without everyone refuses recording.
    ensures !RoomRecordingActive(RoomCfg(SharedRoom, ConsentOn, true, UnknownTier),
                                 RoomTurn(true, Some(PersonEntry(true, true, AdultTier, false)), true, false))
    // Enrolled child is still ChildTier even when role == AdultTier.
    ensures RoomSpeakerCeiling(RoomCfg(SharedRoom, ConsentOff, true, AdultTier),
                               RoomTurn(true, Some(PersonEntry(true, true, AdultTier, true)), false, false)) == ChildTier
  {
  }
}
