// Entry points with no preconditions, for a core in any compiled language. `dafny translate` drops `requires` clauses and
// ghost predicates, because they are obligations on a verified caller; a caller outside Dafny has discharged none of them.
// Each entry here checks with a compiled predicate and refuses, so the checks are written once and translated with the rest.
// What stays with each language: keeping a state private so that it only comes from its initial value, and converting
// its own values (a duplicated map key cannot be told apart once the map is built).
include "Policy.dfy"
include "Gateway.dfy"
include "Voice.dfy"
include "Demotion.dfy"
include "Reauth.dfy"
include "SandboxBudget.dfy"
include "ZoneIsolation.dfy"

module Boundary {
  import P = Policy
  import G = Gateway
  import V = Voice
  import D = Demotion
  import R = Reauth
  import SB = SandboxBudget
  import Z = ZoneIsolation
  import C = Caps

  datatype Checked<T> = Refused(why: string) | Ok(value: T)

  // A name of nothing but spaces would count as somebody.
  predicate NamesSomebody(name: string) { exists i :: 0 <= i < |name| && name[i] != ' ' }

  function DeviceTurn(ceiling: string, user: P.Option<string>, mode: P.Mode, guestHint: bool, lim: P.Limit): Checked<P.Decision> {
    if user.Some? && !NamesSomebody(user.v) then Refused("empty person name")
    else Ok(P.DecideDeviceTurn(ceiling, user, mode, guestHint, lim))
  }

  function GatewayTurn(gateway: G.Grant, sp: G.Speaker, mode: P.Mode, hint: bool, lim: P.Limit): Checked<P.Decision> {
    if sp.Listed? && !NamesSomebody(sp.acct.person) then Refused("empty person name")
    else Ok(G.DecideGatewayTurn(gateway, sp, mode, hint, lim))
  }

  // The implications the facts' source guarantees.
  predicate WellFormedFacts(f: V.Facts) {
    && (f.adultPure ==> f.hasLabel)
    && (f.otherAdult ==> f.adultPure)
    && (f.nonAdult.Some? ==> f.nonAdult.v == C.Child || f.nonAdult.v == C.Teen)
  }

  function VoiceAccess(c: V.Cfg, f: V.Facts): Checked<V.Applied> {
    if !WellFormedFacts(f) then Refused("facts that no voice result gives") else Ok(V.ResolveAccess(c, f))
  }

  // A streak longer than the history could never be seen, so such a config would never demote.
  predicate UsableDemotion(c: D.Config) { D.ValidConfig(c) && c.after <= D.WindowSize }

  function DemotionStep(c: D.Config, s: D.Slot, e: D.Ev): Checked<D.Slot> {
    if !UsableDemotion(c) then Refused("invalid demotion config") else Ok(D.Apply(c, s, e))
  }

  function ReauthIdentify(prior: R.Slot, current: nat, how: R.Method, score: D.OptNat, minimum: nat,
                          demoteBelow: nat): Checked<R.Slot> {
    if prior.generation > current then Refused("generation went backwards")
    else Ok(R.Identify(prior, current, how, score, minimum, demoteBelow))
  }

  function NewBudget(lim: SB.Limits): Checked<SB.State> {
    if !SB.ValidLimits(lim) then Refused("invalid sandbox limits") else Ok(SB.Init)
  }

  function ZoneSelect(cfg: Z.ZonesConfig, st: map<nat, Z.Override>, ctx: Z.Ctx): Checked<(Z.ZoneId, map<nat, Z.Override>)> {
    if !Z.ValidConfig(cfg) then Refused("invalid zones config")
    else if !Z.ValidState(cfg, st) then Refused("an override names a zone that is not configured")
    else Ok(Z.Select(cfg, st, ctx))
  }

  function ZoneRead(cfg: Z.ZonesConfig, roster: set<nat>, events: Z.Events, routed: Z.ZoneId,
                    person: Z.Option<nat>): Checked<set<nat>> {
    if !Z.ValidConfig(cfg) then Refused("invalid zones config")
    else if routed !in cfg.zones then Refused("routed zone is not configured")
    else if !Z.DisjointEvents(events) then Refused("an event is stored in two zones")
    else Ok(Z.ReadFor(cfg, roster, events, routed, person))
  }

  // Non-vacuity: each kind of refusal is reachable, and so is an answer.
  lemma Witness_Boundary()
    ensures DemotionStep(D.Config(150, 33, D.NoNat, 0), D.EmptySlot(), D.Identify(D.NoNat)).Refused?
    ensures DemotionStep(D.Config(150, 2, D.NoNat, 0), D.EmptySlot(), D.Identify(D.NoNat)).Ok?
    ensures ReauthIdentify(R.Slot(true, 2), 1, R.Voice, D.NoNat, 0, 0).Refused?
    ensures NewBudget(SB.Limits(0, 0, 1)).Refused? && NewBudget(SB.Limits(0, 1, 1)).Ok?
    ensures VoiceAccess(V.Cfg(V.Off, C.Personal, false, false, false, false), V.Facts(true, false, C.Adult, false, false, V.None)).Refused?
  {
  }
}
