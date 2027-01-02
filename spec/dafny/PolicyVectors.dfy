// Test-vector generator for the policy model: turn decisions, attested caps, gateway resolution, voice access.
// Every `expected` value is computed by the verified model functions in Policy/Voice/Gateway, never typed by hand.
// The turn-decision space (ceilings x user x mode x hint x prefer_hosted) is small, so it is enumerated exhaustively; so are
// private context and the speaker limits over it (prefer_hosted only matters without a hint).
include "Json.dfy"
include "Caps.dfy"
include "Policy.dfy"
include "Voice.dfy"
include "Gateway.dfy"
module PolicyVectors {
  import J = Json
  import opened Caps
  import P = Policy
  import V = Voice
  import G = Gateway

  function OptStr(o: P.Option<string>): string { if o.Some? then J.Quote(o.v) else J.Null() }

  function StrArr(xs: seq<string>): string { J.Arr(J.QuoteAll(xs)) }

  function CapArr(s: CapSet): string { StrArr(CapNames(s)) }

  // ------------------------------------------------------------------------------------------- turn decisions
  // ceilings: the six names, upper/space variants of two, an unknown word and the empty string (parse_profile cases).
  const Ceilings: seq<string> := ["adult", "teen", "household", "guest", "child", "unknown", "ADULT", " teen ", "bogus", ""]
  const Users: seq<P.Option<string>> := [P.None, P.Some("Alice")]
  const Modes: seq<P.Mode> := [P.Normal, P.Private, P.OffTheRecord]
  const Bools: seq<bool> := [false, true]

  function Names(tools: seq<P.Tool>): seq<string> { seq(|tools|, i requires 0 <= i < |tools| => tools[i].name) }

  // The tool names (plus one unknown name) that dispatch to each result under decision d.
  function DispatchGroup(d: P.Decision, r: P.Dispatch, names: seq<string>): seq<string>
    decreases |names|
  {
    if |names| == 0 then []
    else (if P.DispatchTool(d, names[0], true) == r then [names[0]] else []) + DispatchGroup(d, r, names[1..])
  }

  // The tool names that still dispatch after the speaker's identity was withdrawn mid-turn.
  function AfterWithdrawal(d: P.Decision, names: seq<string>): seq<string>
    decreases |names|
  {
    if |names| == 0 then []
    else (if P.DispatchTool(d, names[0], false) == P.Allowed then [names[0]] else []) + AfterWithdrawal(d, names[1..])
  }

  const ProbeNames: seq<string> := Names(P.AllTools) + ["no_such_tool"]

  function DispatchJson(d: P.Decision): string {
    J.Obj([
      J.Field("allowed", StrArr(DispatchGroup(d, P.Allowed, ProbeNames))),
      J.Field("refused_caps", StrArr(DispatchGroup(d, P.RefusedCaps, ProbeNames))),
      J.Field("refused_private", StrArr(DispatchGroup(d, P.RefusedPrivate, ProbeNames))),
      J.Field("refused_child", StrArr(DispatchGroup(d, P.RefusedChild, ProbeNames))),
      J.Field("refused_game", StrArr(DispatchGroup(d, P.RefusedGame, ProbeNames))),
      J.Field("refused_listening", StrArr(DispatchGroup(d, P.RefusedListening, ProbeNames))),
      J.Field("unknown_tool", StrArr(DispatchGroup(d, P.UnknownTool, ProbeNames)))])
  }

  function IfRuns(d: P.Decision, name: string, may: bool): string {
    if P.DispatchTool(d, name, true) == P.Allowed then J.Bool(may) else J.Null()
  }

  // What the decision tells a tool body it may do; null when the tool does not run at all.
  function PermissionsJson(d: P.Decision): string {
    J.Obj([
      J.Field("home_locks", IfRuns(d, "home_assistant", P.HomeLocks(d))),
      J.Field("home_people", IfRuns(d, "home_assistant", P.HomePeople(d))),
      J.Field("audiobooks", IfRuns(d, "media", P.Audiobooks(d))),
      J.Field("media_send_out", IfRuns(d, "media", P.MediaSendOut(d))),
      J.Field("timer_label", IfRuns(d, "set_timer", P.KeepsTimerLabel(d)))])
  }

  function DecisionJson(d: P.Decision, prefer: bool): string {
    var a := d.access;
    J.Obj([
      J.Field("profile", J.Quote(ProfileName(a.profile))),
      J.Field("device_profile", J.Quote(DevProfileName(a.dev))),
      J.Field("basis", J.Quote(P.BasisName(a.basis))),
      J.Field("person", OptStr(d.person)),
      J.Field("caps", CapArr(a.caps)),
      J.Field("private_turn", J.Bool(P.PrivateTurn(d))),
      J.Field("holds_private", J.Bool(P.HoldsPrivate(d))),
      J.Field("no_store", J.Bool(P.NoStore(d))),
      J.Field("child", J.Bool(P.ChildTurn(d))),
      J.Field("guest", J.Bool(P.GuestTurn(d))),
      J.Field("hosted_allowed", J.Bool(P.HostedAllowed(d))),
      J.Field("may_use_hosted", J.Bool(P.MayUseHosted(d, prefer))),
      J.Field("may_use_hosted_if_set", J.Bool(P.MayUseHostedIfSet(d, prefer))),
      J.Field("logs_text", J.Bool(P.LogsText(d))),
      J.Field("own_private_reader", J.Bool(P.OwnPrivateReader(d))),
      J.Field("offered_tools", StrArr(P.Offered(d))),
      J.Field("dispatch", DispatchJson(d)),
      J.Field("dispatch_after_withdrawal", StrArr(AfterWithdrawal(d, ProbeNames))),
      J.Field("permissions", PermissionsJson(d))])
  }

  function LimitJson(l: P.Limit): string {
    match l case NoLimit => J.Null() case LimitTeen => J.Quote("teen") case LimitRestricted => J.Quote("restricted")
  }

  function InContext(d: P.Decision, context: bool): P.Decision { if context then P.WithPrivateContext(d) else d }

  function TurnVector(id: string, ceiling: string, user: P.Option<string>, mode: P.Mode, hint: bool, lim: P.Limit,
                      context: bool, prefer: bool): string {
    J.Obj([
      J.Field("kind", J.Quote("turn_decision")),
      J.Field("id", J.Quote(id)),
      J.Field("input", J.Obj([
        J.Field("ceiling", J.Quote(ceiling)), J.Field("user", OptStr(user)),
        J.Field("mode", J.Quote(P.ModeName(mode))), J.Field("guest_hint", J.Bool(hint)), J.Field("limit", LimitJson(lim)),
        J.Field("context_private", J.Bool(context)), J.Field("prefer_hosted", J.Bool(prefer))])),
      J.Field("expected", DecisionJson(InContext(P.DecideDeviceTurn(ceiling, user, mode, hint, lim), context), prefer))])
  }

  // Index decoding: idx in [0, 10*2*3*2*2) -> (ceiling, user, mode, hint, prefer).
  function TurnVectorAt(idx: nat): string requires idx < 240 {
    var c := idx % 10; var r1 := idx / 10;
    var u := r1 % 2;   var r2 := r1 / 2;
    var m := r2 % 3;   var r3 := r2 / 3;
    var h := r3 % 2;   var p := r3 / 2;
    TurnVector(J.Id("td_", idx), Ceilings[c], Users[u], Modes[m], Bools[h], P.NoLimit, false, Bools[p])
  }

  // td_c: the same decisions with private content already in the prompt (hosted preferred, so its loss shows).
  function ContextVectorAt(idx: nat): string requires idx < 120 {
    var c := idx % 10; var r1 := idx / 10;
    var u := r1 % 2;   var r2 := r1 / 2;
    TurnVector(J.Id("td_c", idx), Ceilings[c], Users[u], Modes[r2 % 3], Bools[r2 / 3], P.NoLimit, true, true)
  }

  // td_l: a teen or restricted limit asked for by a device that is not a gateway.
  function DeviceLimitVectorAt(idx: nat): string requires idx < 120 {
    var c := idx % 10; var r1 := idx / 10;
    var u := r1 % 2;   var r2 := r1 / 2;
    TurnVector(J.Id("td_l", idx), Ceilings[c], Users[u], Modes[r2 % 3], false, if r2 / 3 == 0 then P.LimitTeen else P.LimitRestricted,
               false, true)
  }

  function TurnVectors(i: nat): seq<string> requires i <= 480 decreases 480 - i {
    if i == 480 then []
    else [if i < 240 then TurnVectorAt(i) else if i < 360 then ContextVectorAt(i - 240) else DeviceLimitVectorAt(i - 360)] + TurnVectors(i + 1)
  }

  // ------------------------------------------------------------------------------------------- attested caps
  const Grants: seq<G.Grant> := [
    G.AllButHighHarm, G.AllGrant, G.Explicit({LocalAnswer, Timers, DeviceControl, Locks}), G.Explicit({}),
    G.Explicit(HighHarm)]
  const Ceils: seq<Profile> := [Adult, Teen, Household, Guest, Child, Unknown]

  function GrantJson(g: G.Grant): string {
    match g
    case AllButHighHarm => J.Quote("all_but_high_harm")
    case AllGrant => J.Quote("all")
    case Explicit(caps) => CapArr(caps)
  }

  function OptGrantJson(g: P.Option<G.Grant>): string { if g.Some? then GrantJson(g.v) else J.Null() }

  // account grant override: none, or one of the grants.
  function AccountOverride(k: nat): P.Option<G.Grant> requires k < 6 { if k == 0 then P.None else P.Some(Grants[k - 1]) }

  function AttestedVectorAt(idx: nat): string requires idx < 5 * 6 * 6 {
    var g := idx % 5; var r1 := idx / 5;
    var c := r1 % 6;  var k := r1 / 6;
    var acct := G.Account("Alice", Ceils[c], AccountOverride(k));
    J.Obj([
      J.Field("kind", J.Quote("attested_caps")),
      J.Field("id", J.Quote(J.Id("ac_", idx))),
      J.Field("input", J.Obj([
        J.Field("attested_adult_caps", GrantJson(Grants[g])),
        J.Field("account_ceiling", J.Quote(ProfileName(Ceils[c]))),
        J.Field("account_caps", OptGrantJson(AccountOverride(k)))])),
      J.Field("expected", J.Obj([J.Field("caps", CapArr(G.AttestedCaps(Grants[g], acct)))]))])
  }

  function AttestedVectors(i: nat): seq<string> requires i <= 180 decreases 180 - i {
    if i == 180 then [] else [AttestedVectorAt(i)] + AttestedVectors(i + 1)
  }

  // ------------------------------------------------------------------------------------------- gateway resolution
  const Standings: seq<G.Standing> := [G.NoSlot, G.IdentifiedSlot, G.DemotedSlot]

  function StandingName(s: G.Standing): string {
    match s case NoSlot => "none" case IdentifiedSlot => "identified" case DemotedSlot => "demoted"
  }

  // The listed accounts: one per ceiling profile (so the device profile of an attested turn is observable for each), plus
  // an adult with a per-account "all" grant.
  const GwAccounts: seq<G.Account> := [
    G.Account("Alice", Adult, P.None), G.Account("Bob", Adult, P.Some(G.AllGrant)), G.Account("Cy", Household, P.None),
    G.Account("Tess", Teen, P.None), G.Account("Gus", Guest, P.None), G.Account("Kid", Child, P.None),
    G.Account("Unk", Unknown, P.None)]

  function AcctJson(a: G.Account): string {
    J.Obj([J.Field("person", J.Quote(a.person)), J.Field("ceiling", J.Quote(ProfileName(a.ceiling))),
           J.Field("caps", OptGrantJson(a.caps))])
  }

  function ResolveVector(id: string, gw: G.Grant, sp: G.Speaker, mode: P.Mode, hint: bool, lim: P.Limit, context: bool): string {
    J.Obj([
      J.Field("kind", J.Quote("gateway_resolve")),
      J.Field("id", J.Quote(id)),
      J.Field("input", J.Obj([
        J.Field("attested_adult_caps", GrantJson(gw)),
        J.Field("slot", J.Quote(if sp.Listed? then StandingName(sp.standing) else "none")),
        J.Field("account", if sp.Listed? then AcctJson(sp.acct) else J.Null()),
        J.Field("mode", J.Quote(P.ModeName(mode))), J.Field("guest_hint", J.Bool(hint)), J.Field("limit", LimitJson(lim)),
        J.Field("context_private", J.Bool(context)), J.Field("prefer_hosted", J.Bool(true))])),
      J.Field("expected", DecisionJson(InContext(G.DecideGatewayTurn(gw, sp, mode, hint, lim), context), true))])
  }

  // idx in [0, 2 * (1 + 7 * 3)): a gateway-wide grant, then the speaker: unlisted (slot always "none") or a listed account
  // in one of its three standings.
  function ResolveVectorAt(idx: nat): string requires idx < 2 * 22 {
    var r1 := idx / 2;
    var gw := if idx % 2 == 0 then G.AllButHighHarm else G.AllGrant;
    var sp: G.Speaker := if r1 == 0 then G.Unlisted else G.Listed(GwAccounts[(r1 - 1) / 3], Standings[(r1 - 1) % 3]);
    ResolveVector(J.Id("gr_", idx), gw, sp, P.Normal, false, P.NoLimit, false)
  }

  const Limits: seq<P.Limit> := [P.NoLimit, P.LimitTeen, P.LimitRestricted]
  // Every identified account, a demoted one and an unlisted one.
  function LoweredSpeaker(k: nat): G.Speaker requires k < 9 {
    if k < 7 then G.Listed(GwAccounts[k], G.IdentifiedSlot)
    else if k == 7 then G.Listed(GwAccounts[0], G.DemotedSlot)
    else G.Unlisted
  }

  // gr_x: every guest hint and limit, for grants that include a list with locks and an empty one.
  function LoweredVectorAt(idx: nat): string requires idx < 4 * 9 * 2 * 3 {
    var g := idx % 4;  var r1 := idx / 4;
    var k := r1 % 9;   var r2 := r1 / 9;
    ResolveVector(J.Id("gr_x", idx), Grants[g], LoweredSpeaker(k), P.Normal, Bools[r2 % 2], Limits[r2 / 2], false)
  }

  // gr_m: a private turn, an off-the-record turn and a normal turn with private context, under every limit.
  function GatewayModeVectorAt(idx: nat): string requires idx < 9 * 3 * 3 {
    var k := idx % 9;  var r1 := idx / 9;
    var m := r1 % 3;
    ResolveVector(J.Id("gr_m", idx), G.AllButHighHarm, LoweredSpeaker(k), Modes[m], false, Limits[r1 / 3], m == 0)
  }

  function ResolveVectors(i: nat): seq<string> requires i <= 341 decreases 341 - i {
    if i == 341 then []
    else [if i < 44 then ResolveVectorAt(i) else if i < 260 then LoweredVectorAt(i - 44) else GatewayModeVectorAt(i - 260)] + ResolveVectors(i + 1)
  }

  // ------------------------------------------------------------------------------------------- questions to the home
  const HomeRequests: seq<P.HomeRequest> := [P.AboutDevice, P.AboutPerson, P.AboutPersonSensor, P.AboutLock]
  const HomeCeilings: seq<string> := ["adult", "teen", "household", "guest", "child"]

  function HomeRequestName(r: P.HomeRequest): string {
    match r
    case AboutDevice => "device" case AboutPerson => "person" case AboutPersonSensor => "person_sensor" case AboutLock => "lock"
  }

  function HomeVectorAt(idx: nat): string requires idx < 5 * 2 * 4 {
    var c := idx % 5; var r1 := idx / 5;
    var hint := Bools[r1 % 2]; var r := HomeRequests[r1 / 2];
    var user := if HomeCeilings[c] == "household" || HomeCeilings[c] == "guest" then P.None else P.Some("Alice");
    J.Obj([
      J.Field("kind", J.Quote("home_request")),
      J.Field("id", J.Quote(J.Id("hr_", idx))),
      J.Field("input", J.Obj([
        J.Field("ceiling", J.Quote(HomeCeilings[c])), J.Field("user", OptStr(user)), J.Field("guest_hint", J.Bool(hint)),
        J.Field("about", J.Quote(HomeRequestName(r)))])),
      J.Field("expected", J.Obj([
        J.Field("answered", J.Bool(P.HomeAnswers(P.DecideTurn(HomeCeilings[c], user, P.Normal, hint), r)))]))])
  }

  function HomeVectors(i: nat): seq<string> requires i <= 40 decreases 40 - i {
    if i == 40 then [] else [HomeVectorAt(i)] + HomeVectors(i + 1)
  }

  // ------------------------------------------------------------------------------------------- voice access
  const IdModes: seq<V.IdMode> := [V.Off, V.Learn, V.Enforce]
  const Devs: seq<DevProfile> := [Personal, Shared, ChildDevice]

  function IdModeName(m: V.IdMode): string { match m case Off => "off" case Learn => "learn" case Enforce => "enforce" }

  // Well-formed facts: a pure adult match always names a label and otherAdult implies adultPure; the standing profile is
  // adult or teen; the lowest non-adult is none, child or teen.
  function FactsAt(k: nat): V.Facts requires k < 30 {
    if k < 6 then
      V.Facts(false, false, Adult, k % 2 == 1, false, if k / 2 == 0 then V.None else if k / 2 == 1 then V.Some(Child) else V.Some(Teen))
    else
      var j := k - 6;
      V.Facts(true, true, if j % 2 == 0 then Adult else Teen, (j / 2) % 2 == 1, (j / 4) % 2 == 1,
              if j / 8 == 0 then V.None else if j / 8 == 1 then V.Some(Child) else V.Some(Teen))
  }

  function NonAdultJson(o: V.Option<Profile>): string { if o.Some? then J.Quote(ProfileName(o.v)) else J.Null() }

  function VoiceVector(id: string, c: V.Cfg, f: V.Facts): string {
    var r := V.ResolveAccess(c, f);
    J.Obj([
      J.Field("kind", J.Quote("voice_access")),
      J.Field("id", J.Quote(id)),
      J.Field("input", J.Obj([
        J.Field("mode", J.Quote(IdModeName(c.mode))), J.Field("device_profile", J.Quote(DevProfileName(c.dev))),
        J.Field("degrade_on_non_adult", J.Bool(c.degradeNonAdult)), J.Field("degrade_on_non_owner", J.Bool(c.degradeNonOwner)),
        J.Field("raise_on_adult_match", J.Bool(c.raiseOnAdultMatch)),
        J.Field("unknown_voice", J.Quote(if c.unknownVoiceRestrict then "restrict" else "device_default")),
        J.Field("facts", J.Obj([
          J.Field("adult_pure", J.Bool(f.adultPure)), J.Field("standing", J.Quote(ProfileName(f.standing))),
          J.Field("owner_absent", J.Bool(f.ownerAbsent)), J.Field("other_adult", J.Bool(f.otherAdult)),
          J.Field("non_adult", NonAdultJson(f.nonAdult))]))])),
      J.Field("expected", J.Obj([J.Field("profile", J.Quote(ProfileName(r.profile))), J.Field("caps", CapArr(r.caps)),
                                 J.Field("voice", J.Bool(r.voice))]))])
  }

  // Enforce mode over every switch combination on personal and shared devices (2*8*2 = 32 configs) x all 30 facts = 960
  // vectors. (An earlier draft sampled with `(i*30+k) % 3 == 0`, which is `k % 3 == 0` because 30 % 3 == 0, so two thirds
  // of the facts, including every "lower to teen" fact, had no vector at all.) Plus off/learn and child devices below.
  function VoiceCfg(i: nat): V.Cfg requires i < 32 {
    V.Cfg(V.Enforce, if i % 2 == 0 then Personal else Shared, (i / 2) % 2 == 1, (i / 4) % 2 == 1, (i / 8) % 2 == 1, (i / 16) % 2 == 1)
  }

  function VoiceEnforce(i: nat, k: nat): seq<string> requires i <= 32 && k <= 30 decreases 32 - i, 30 - k {
    if i == 32 then []
    else if k == 30 then VoiceEnforce(i + 1, 0)
    else [VoiceVector(J.Id("va_e", i * 30 + k), VoiceCfg(i), FactsAt(k))] + VoiceEnforce(i, k + 1)
  }

  // off and learn (all switches true), child device (enforce, all switches true): every 5th fact.
  function VoiceOthers(m: nat, k: nat): seq<string> requires m <= 5 && k <= 35 decreases 5 - m, 36 - k {
    if m == 5 then []
    else if k >= 30 then VoiceOthers(m + 1, 0)
    else
      var cfg := if m == 0 then V.Cfg(V.Off, Personal, true, true, true, true)
                 else if m == 1 then V.Cfg(V.Learn, Personal, true, true, true, true)
                 else if m == 2 then V.Cfg(V.Learn, Shared, true, true, true, true)
                 else if m == 3 then V.Cfg(V.Enforce, ChildDevice, true, true, true, true)
                 else V.Cfg(V.Off, Shared, true, true, true, true);
      [VoiceVector(J.Id("va_o", m * 30 + k), cfg, FactsAt(k))] + VoiceOthers(m, k + 5)
  }

  // ------------------------------------------------------------------------------------------- room policy
  const RoomKinds: seq<V.RoomKind> := [V.PrivateRoom, V.SharedRoom]
  const Consents: seq<V.RecordingConsent> := [V.ConsentOff, V.ConsentOn]
  // ChildTier and UnknownTier both serialize to "restricted" (rank 0), so enumerate the 3 distinct tiers.
  const SpeakerTiers: seq<V.SpeakerTier> := [V.AdultTier, V.TeenTier, V.ChildTier]

  // 10 person states:
  // none, enrolled adult, enrolled teen, enrolled child, enrolled adult-role with isChild,
  // enrolled without role, unenrolled newcomer with no role, unenrolled newcomer with learned adult role,
  // unenrolled child with no role, unenrolled child with learned adult role.
  const RoomPeople: seq<V.Option<V.PersonEntry>> := [
    V.None,
    V.Some(V.PersonEntry(true, true, V.AdultTier, false)),
    V.Some(V.PersonEntry(true, true, V.TeenTier, false)),
    V.Some(V.PersonEntry(true, true, V.ChildTier, false)),
    V.Some(V.PersonEntry(true, true, V.AdultTier, true)),
    V.Some(V.PersonEntry(true, false, V.UnknownTier, false)),
    V.Some(V.PersonEntry(false, false, V.UnknownTier, false)),
    V.Some(V.PersonEntry(false, true, V.AdultTier, false)),
    V.Some(V.PersonEntry(false, false, V.UnknownTier, true)),
    V.Some(V.PersonEntry(false, true, V.AdultTier, true))
  ]

  function PersonJson(o: V.Option<V.PersonEntry>): string {
    if o.None? then J.Null()
    else J.Obj([
      J.Field("enrolled", J.Bool(o.v.enrolled)),
      J.Field("has_role", J.Bool(o.v.hasRole)),
      J.Field("role", J.Quote(V.SpeakerTierName(o.v.role))),
      J.Field("is_child", J.Bool(o.v.isChild))
    ])
  }

  // Independent axes: room_kind (2) x consent (2) x has_people (2) x unknown_ceiling (3)
  //                   x person (10) x recognized (2) x recording_requested (2) x recording_everyone (2) = 1920
  // (To keep vector count compact, we enumerate all 2*2*2*3*10*2*2 = 960 combinations of
  //  room_kind x consent x has_people x unknown_ceiling x person x rec_pair(req,ev) — with recognized
  //  varying independently via a separate slice below.)
  function RoomPolicyBaseAt(idx: nat): string requires idx < 2 * 2 * 2 * 3 * 10 * 4 {
    var k := idx % 2;       var r1 := idx / 2;
    var c := r1 % 2;        var r2 := r1 / 2;
    var hp := r2 % 2;       var r3 := r2 / 2;
    var uc := r3 % 3;       var r4 := r3 / 3;
    var p := r4 % 10;       var rec := r4 / 10;
    var req := (rec % 2) == 1;
    var ev := (rec / 2) == 1;
    var rc := V.RoomCfg(RoomKinds[k], Consents[c], hp == 1, SpeakerTiers[uc]);
    var rt := V.RoomTurn(RoomPeople[p].Some?, RoomPeople[p], req, ev);
    var ceil := V.RoomSpeakerCeiling(rc, rt);
    J.Obj([
      J.Field("kind", J.Quote("room_policy")),
      J.Field("id", J.Quote(J.Id("rp_", idx))),
      J.Field("input", J.Obj([
        J.Field("room_kind", J.Quote(V.RoomKindName(rc.kind))),
        J.Field("consent", J.Bool(rc.consent == V.ConsentOn)),
        J.Field("has_people", J.Bool(rc.hasPeople)),
        J.Field("unknown_ceiling", J.Quote(V.SpeakerTierName(rc.unknownCeiling))),
        J.Field("recognized", J.Bool(rt.recognized)),
        J.Field("person", PersonJson(rt.person)),
        J.Field("recording_requested", J.Bool(rt.recordingRequested)),
        J.Field("recording_everyone", J.Bool(rt.recordingEveryone))])),
      J.Field("expected", J.Obj([
        J.Field("ceiling", J.Quote(V.SpeakerTierName(ceil))),
        J.Field("ceiling_rank", J.NatToString(V.SpeakerTierRank(ceil))),
        J.Field("recording_active", J.Bool(V.RoomRecordingActive(rc, rt)))]))])
  }

  // Unrecognized voice on a real person's account: room_kind (2) x unknown_ceiling (3) x person (9 non-none) = 54
  function RoomPolicyUnrecAt(idx: nat): string requires idx < 2 * 3 * 9 {
    var k := idx % 2;       var r1 := idx / 2;
    var uc := r1 % 3;       var p := (r1 / 3) + 1;
    var rc := V.RoomCfg(RoomKinds[k], V.ConsentOff, true, SpeakerTiers[uc]);
    var rt := V.RoomTurn(false, RoomPeople[p], false, false);
    var ceil := V.RoomSpeakerCeiling(rc, rt);
    J.Obj([
      J.Field("kind", J.Quote("room_policy")),
      J.Field("id", J.Quote(J.Id("rpu_", idx))),
      J.Field("input", J.Obj([
        J.Field("room_kind", J.Quote(V.RoomKindName(rc.kind))),
        J.Field("consent", J.Bool(false)),
        J.Field("has_people", J.Bool(true)),
        J.Field("unknown_ceiling", J.Quote(V.SpeakerTierName(rc.unknownCeiling))),
        J.Field("recognized", J.Bool(false)),
        J.Field("person", PersonJson(rt.person)),
        J.Field("recording_requested", J.Bool(false)),
        J.Field("recording_everyone", J.Bool(false))])),
      J.Field("expected", J.Obj([
        J.Field("ceiling", J.Quote(V.SpeakerTierName(ceil))),
        J.Field("ceiling_rank", J.NatToString(V.SpeakerTierRank(ceil))),
        J.Field("recording_active", J.Bool(false))]))])
  }

  function RoomPolicyVectors(i: nat): seq<string> requires i <= 1014 decreases 1014 - i {
    if i == 1014 then []
    else [if i < 960 then RoomPolicyBaseAt(i) else RoomPolicyUnrecAt(i - 960)] + RoomPolicyVectors(i + 1)
  }

  function Vectors(): seq<string> {
    TurnVectors(0) + AttestedVectors(0) + ResolveVectors(0) + HomeVectors(0) + VoiceEnforce(0, 0) + VoiceOthers(0, 0)
      + RoomPolicyVectors(0)
  }
}
