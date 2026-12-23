// Gateway speaker attestation: what an attested adult may do, what a gateway's own limit or a guest hint takes away, and
// what a demoted or unknown speaker gets.
//
// Python source modeled: core-py/household/gateway.py (validate_caps_grant, caps_for, SlotView) and
// core-py/household/policy.py (_gateway_access, the gateway half of decide_turn).
// Modeled: attested_adult_caps grants ("all_but_high_harm" default, "all", explicit list), per-account `caps`
// override, the account ceiling, and the resolution of a slot state, a guest hint and a speaker limit to the
// caps/profile/person/basis of a turn.
// Left out: the slot's score history (Demotion.dfy), config parsing and validation, the startup WARNING.
include "Caps.dfy"
include "Policy.dfy"
module Gateway {
  import opened Caps
  import P = Policy

  datatype Grant = AllButHighHarm | AllGrant | Explicit(caps: CapSet)

  // caps_for(grant, ceiling): the grant can never exceed the account's configured ceiling profile (it intersects).
  function GrantCaps(g: Grant, ceiling: Profile): CapSet {
    match g
    case AllButHighHarm => ProfileCaps(ceiling) - HighHarm
    case AllGrant => ProfileCaps(ceiling)
    case Explicit(caps) => ProfileCaps(ceiling) * caps
  }

  datatype Account = Account(person: string, ceiling: Profile, caps: P.Option<Grant>)

  // Per-account `caps` overrides the gateway-wide attested_adult_caps.
  function EffectiveGrant(gateway: Grant, a: Account): Grant {
    if a.caps.Some? then a.caps.v else gateway
  }

  function AttestedCaps(gateway: Grant, a: Account): CapSet {
    GrantCaps(EffectiveGrant(gateway, a), a.ceiling)
  }

  datatype Standing = NoSlot | IdentifiedSlot | DemotedSlot

  // Who the turn names. A slot exists only for an account listed on the gateway device, so "not listed" is its own case
  // (always unattested) and a standing belongs to a listed account: "demoted or identified with no account" cannot be
  // written. (Earlier drafts took a standing and an optional account separately and generated four unreachable
  // combinations.)
  datatype Speaker = Unlisted | Listed(acct: Account, standing: Standing)

  // A limit changes who the turn is treated as: an adult lowered to teen is a teen; a restricted member of the household is
  // a child. A guest stays a guest (lowering never gives a guest a name back) and unknown stays unknown.
  function LimitedProfile(ceiling: Profile, lim: P.Limit): Profile {
    match lim
    case NoLimit => ceiling
    case LimitTeen => if ceiling == Adult then Teen else ceiling
    case LimitRestricted => if ceiling == Guest || ceiling == Unknown then ceiling else Child
  }

  function LimitCaps(lim: P.Limit): CapSet {
    match lim
    case NoLimit => All
    case LimitTeen => ProfileCaps(Teen)
    case LimitRestricted => ProfileCaps(Unknown)
  }

  // The device profile of an attested turn: a child, an unknown ceiling or a restricted speaker has a child's protections,
  // every other turn is a shared device, so an attested adult keeps the web tools. The gateway device record's own
  // ceiling is "unknown", but an attested turn does not inherit that.
  function AttestedDevice(ceiling: Profile, lim: P.Limit): DevProfile {
    var prof := LimitedProfile(ceiling, lim);
    if prof == Child || prof == Unknown || lim == P.LimitRestricted then ChildDevice else Shared
  }

  // Teen turns stay local even when a gateway grants web access.
  function LimitedTurnCaps(gateway: Grant, a: Account, lim: P.Limit): CapSet {
    var caps := AttestedCaps(gateway, a) * LimitCaps(lim);
    if LimitedProfile(a.ceiling, lim) == Teen then caps - {WebEgress} else caps
  }

  function TurnCaps(gateway: Grant, a: Account): CapSet { LimitedTurnCaps(gateway, a, P.NoLimit) }

  // _gateway_access: hint is the client's guest hint, lim its teen or restricted hint.
  function ResolveTurn(gateway: Grant, sp: Speaker, hint: bool, lim: P.Limit): P.Access {
    if sp.Listed? && sp.standing == IdentifiedSlot then
      var prof := LimitedProfile(sp.acct.ceiling, lim);
      var caps := LimitedTurnCaps(gateway, sp.acct, lim);
      var dev := AttestedDevice(sp.acct.ceiling, lim);
      if hint && prof == Unknown then
        P.Access(Unknown, caps * ProfileCaps(Unknown), ChildDevice, P.GatewayUnattested, P.None, false)
      else if hint then
        P.Access(Guest, caps * ProfileCaps(Guest), dev, P.GuestHintBasis, P.None, false)
      else
        P.Access(prof, caps, dev, P.GatewayAttestation, P.Some(sp.acct.person), lim == P.LimitTeen && sp.acct.ceiling == Adult)
    else
      P.Access(Unknown, ProfileCaps(Unknown), ChildDevice,
               if sp.Listed? && sp.standing == DemotedSlot then P.GatewayDemoted else P.GatewayUnattested, P.None, false)
  }

  function Resolve(gateway: Grant, sp: Speaker): P.Access { ResolveTurn(gateway, sp, false, P.NoLimit) }

  function DecideGatewayTurn(gateway: Grant, sp: Speaker, mode: P.Mode, hint: bool, lim: P.Limit): P.Decision {
    var a := ResolveTurn(gateway, sp, hint, lim);
    P.Decision(a, mode, a.person, false)
  }

  // The decision of a plain normal-mode turn for this speaker.
  function ResolveDecision(gateway: Grant, sp: Speaker): P.Decision {
    DecideGatewayTurn(gateway, sp, P.Normal, false, P.NoLimit)
  }

  // ------------------------------------------------------------------------------------------- PROPERTY 2
  lemma AttestedWithinCeilingAndGrant(gateway: Grant, a: Account)
    ensures AttestedCaps(gateway, a) <= ProfileCaps(a.ceiling)
    ensures AttestedCaps(gateway, a) <= (match EffectiveGrant(gateway, a)
                                         case AllButHighHarm => All - HighHarm
                                         case AllGrant => All
                                         case Explicit(caps) => caps)
  {
  }

  // The shipped default never holds a high-harm capability, for any ceiling and any account without an override.
  lemma DefaultExcludesHighHarm(a: Account)
    requires a.caps.None?
    ensures AttestedCaps(AllButHighHarm, a) * HighHarm == {}
  {
  }

  // Only an explicit site opt-in (all, or a list naming a high-harm cap) can ever grant one, and only up to the ceiling.
  lemma HighHarmNeedsOptIn(gateway: Grant, a: Account)
    requires AttestedCaps(gateway, a) * HighHarm != {}
    ensures EffectiveGrant(gateway, a).AllGrant? || (EffectiveGrant(gateway, a).Explicit? && EffectiveGrant(gateway, a).caps * HighHarm != {})
    ensures ProfileCaps(a.ceiling) * HighHarm != {}
  {
    ProfileFacts();
  }

  // Non-vacuity: "all" with an adult ceiling really grants locks; the default really withholds exactly the high-harm
  // caps; a list is honoured; a non-adult ceiling caps even "all".
  lemma Witness_AttestedCaps()
    ensures GrantCaps(AllGrant, Adult) == All
    ensures GrantCaps(AllButHighHarm, Adult) == All - HighHarm && GrantCaps(AllButHighHarm, Adult) != All
    ensures GrantCaps(Explicit({LocalAnswer, Timers, DeviceControl, Locks}), Adult) == {LocalAnswer, Timers, DeviceControl, Locks}
    ensures GrantCaps(AllGrant, Household) == HouseholdCaps
    ensures GrantCaps(Explicit({Locks}), Household) == {}
    ensures AttestedCaps(AllButHighHarm, Account("Bob", Adult, P.Some(AllGrant))) == All
  {
    assert Locks in All && Locks in HighHarm;
    assert All - HighHarm != All;
  }

  // ------------------------------------------------------------------------------------------- PROPERTY 2 (hint and limit)
  // A guest hint and a speaker limit only ever take capabilities away, alone or together.
  lemma HintAndLimitOnlyLower(gateway: Grant, sp: Speaker, hint: bool, lim: P.Limit)
    ensures ResolveTurn(gateway, sp, hint, lim).caps <= Resolve(gateway, sp).caps
    ensures ResolveTurn(gateway, sp, true, lim).caps <= ResolveTurn(gateway, sp, false, lim).caps
    ensures ResolveTurn(gateway, sp, hint, lim).caps <= ResolveTurn(gateway, sp, hint, P.NoLimit).caps
  {
  }

  // Neither gives a guest or a child turn its restrictions back.
  lemma HintAndLimitKeepRestrictions(gateway: Grant, sp: Speaker, mode: P.Mode, hint: bool, lim: P.Limit)
    ensures var before := DecideGatewayTurn(gateway, sp, mode, false, P.NoLimit); var after := DecideGatewayTurn(gateway, sp, mode, hint, lim);
            && (P.GuestTurn(before) ==> P.GuestTurn(after)) && (P.ChildTurn(before) ==> P.ChildTurn(after))
            && (hint ==> P.GuestTurn(after))
  {
  }

  // A restricted speaker, whatever the account's ceiling or grant, has at most what a voice nobody can place has, with a
  // child's protections; the turn still belongs to the account's person (a timer it was promised still rings).
  lemma RestrictedIsAtMostUnknownAndChild(gateway: Grant, sp: Speaker, mode: P.Mode, hint: bool)
    ensures var d := DecideGatewayTurn(gateway, sp, mode, hint, P.LimitRestricted);
            && d.access.caps <= ProfileCaps(Unknown) && P.ChildTurn(d)
            && (sp.Listed? && sp.standing == IdentifiedSlot && !hint ==> d.person == P.Some(sp.acct.person))
  {
  }

  // A speaker limited to teen never reaches the web or high harm, and an adult lowered to teen does not gain the right a
  // real teen has to read that account's private memory.
  lemma TeenLimitBounds(gateway: Grant, sp: Speaker, mode: P.Mode, hint: bool)
    ensures var d := DecideGatewayTurn(gateway, sp, mode, hint, P.LimitTeen);
            && d.access.caps * HighHarm == {}
            && (sp.Listed? && sp.acct.ceiling == Adult ==> !P.OwnPrivateReader(d) && WebEgress !in d.access.caps)
  {
    ProfileFacts();
  }

  // A guest hint on a gateway turn: a guest's caps at most.
  lemma GatewayGuestHasGuestCaps(gateway: Grant, sp: Speaker, mode: P.Mode, hint: bool, lim: P.Limit)
    ensures var d := DecideGatewayTurn(gateway, sp, mode, hint, lim); P.GuestTurn(d) ==> d.access.caps <= GuestCaps
  {
    ProfileFacts();
  }

  // Non-vacuity: a limit and a hint really lower an attested adult, a restricted household account really is a child turn,
  // a real teen does read their own private memory, and a hint cannot raise an account whose grant is empty.
  lemma Witness_HintAndLimit()
    ensures var alice := Listed(Account("Alice", Adult, P.None), IdentifiedSlot);
            && ResolveTurn(AllGrant, alice, false, P.NoLimit).caps == All
            && ResolveTurn(AllGrant, alice, false, P.LimitTeen).caps == TeenCaps - {WebEgress}
            && ResolveTurn(AllGrant, alice, false, P.LimitRestricted).caps == {LocalAnswer, Timers}
            && ResolveTurn(AllGrant, alice, true, P.NoLimit).caps == GuestCaps
    ensures var cy := Listed(Account("Cy", Household, P.None), IdentifiedSlot);
            && !P.ChildTurn(DecideGatewayTurn(AllGrant, cy, P.Normal, false, P.NoLimit))
            && P.ChildTurn(DecideGatewayTurn(AllGrant, cy, P.Normal, false, P.LimitRestricted))
            && ResolveTurn(AllGrant, cy, false, P.LimitRestricted).profile == Child
    ensures var tess := Listed(Account("Tess", Teen, P.None), IdentifiedSlot);
            && P.OwnPrivateReader(DecideGatewayTurn(AllGrant, tess, P.Normal, false, P.LimitTeen))
    ensures var unk := Listed(Account("Unk", Unknown, P.Some(Explicit({}))), IdentifiedSlot);
            && ResolveTurn(AllGrant, unk, true, P.NoLimit).caps == {}
  {
    ProfileFacts();
    assert GuestCaps < All;
  }

  // ------------------------------------------------------------------------------------------- PROPERTY 3 (caps side)
  // A demoted, never-identified or unlisted speaker holds exactly the unknown baseline: never more, and never a
  // person or a guest profile, whatever hint or limit comes with the turn.
  lemma NotIdentifiedIsUnknownBaseline(gateway: Grant, sp: Speaker, hint: bool, lim: P.Limit)
    requires !(sp.Listed? && sp.standing == IdentifiedSlot)
    ensures ResolveTurn(gateway, sp, hint, lim).caps == ProfileCaps(Unknown)
    ensures ResolveTurn(gateway, sp, hint, lim).profile == Unknown && ResolveTurn(gateway, sp, hint, lim).person.None?
    ensures ResolveTurn(gateway, sp, hint, lim).dev == ChildDevice
    ensures ResolveTurn(gateway, sp, hint, lim) == Resolve(gateway, sp)
  {
  }

  lemma ResolveNeverExceeds(gateway: Grant, sp: Speaker)
    ensures Resolve(gateway, sp).caps <= (if sp.Listed? && sp.standing == IdentifiedSlot then ProfileCaps(sp.acct.ceiling) else ProfileCaps(Unknown))
    ensures sp.Listed? && sp.standing == DemotedSlot ==> Resolve(gateway, sp).basis == P.GatewayDemoted
    ensures sp.Unlisted? ==> Resolve(gateway, sp).basis == P.GatewayUnattested
  {
  }

  // An attested decision never logs text (gateway turns do not keep utterance text) and is a guest turn only when the
  // account's own ceiling is the guest profile (it always carries a person).
  lemma AttestedDecisionFlags(gateway: Grant, a: Account)
    ensures var d := ResolveDecision(gateway, Listed(a, IdentifiedSlot));
            !P.LogsText(d) && (P.GuestTurn(d) == (a.ceiling == Guest))
  {
  }

  // An attested turn is a child turn only for a child or unknown account ceiling: an attested adult is not.
  lemma AttestedChildOnlyForChildCeilings(gateway: Grant, a: Account)
    ensures P.ChildTurn(ResolveDecision(gateway, Listed(a, IdentifiedSlot))) == (a.ceiling == Child || a.ceiling == Unknown)
  {
  }

  lemma Witness_Resolve()
    ensures var a := Account("Alice", Adult, P.None);
            Resolve(AllButHighHarm, Listed(a, IdentifiedSlot)).caps == All - HighHarm
    ensures var a := Account("Alice", Adult, P.None);
            Resolve(AllButHighHarm, Listed(a, DemotedSlot)).caps == {LocalAnswer, Timers}
    ensures var a := Account("Alice", Adult, P.None);
            Resolve(AllButHighHarm, Listed(a, NoSlot)).basis == P.GatewayUnattested
    ensures Resolve(AllGrant, Unlisted).caps == {LocalAnswer, Timers} && Resolve(AllGrant, Unlisted).basis == P.GatewayUnattested
  {
  }

  // Non-vacuity for the device profile (F2): an attested adult with web egress is a shared-device turn, so the web tools
  // are offered and dispatch; an attested child is a child turn and refuses them. Under the earlier assumption (every
  // attested turn a child device) the first of these would be false.
  lemma Witness_AttestedAdultKeepsWebTools()
    ensures var alice := Account("Alice", Adult, P.None);
            var d := ResolveDecision(AllButHighHarm, Listed(alice, IdentifiedSlot));
            Resolve(AllButHighHarm, Listed(alice, IdentifiedSlot)).dev == Shared && !P.ChildTurn(d) &&
            P.DispatchTool(d, "web_search", true) == P.Allowed && "web_search" in P.Offered(d)
    ensures var kid := Account("Kid", Child, P.None);
            Resolve(AllGrant, Listed(kid, IdentifiedSlot)).dev == ChildDevice
  {
    var alice := Account("Alice", Adult, P.None);
    var d := ResolveDecision(AllButHighHarm, Listed(alice, IdentifiedSlot));
    P.WebSearchEntry();
    assert WebEgress in d.access.caps;
    assert !P.PrivateTurn(d) && !P.ChildTurn(d);
    assert P.DispatchTool(d, "web_search", true) == P.Allowed;
    P.OfferedIsAllowedDispatch(d, "web_search");
  }
}
