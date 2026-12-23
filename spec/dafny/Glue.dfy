// Glue between the demotion state machine (Demotion.dfy) and the caps a turn gets (Gateway.dfy).
// Property 3 end to end: whatever sequence of identify / turn / check events happened, a slot that is not currently
// IDENTIFIED resolves to exactly the unknown baseline, and a mixed or null score never moved an identified slot away
// from its attested caps.
include "Caps.dfy"
include "Policy.dfy"
include "Gateway.dfy"
include "Demotion.dfy"
module Glue {
  import opened Caps
  import P = Policy
  import G = Gateway
  import D = Demotion

  function StandingOf(s: D.St): G.Standing {
    match s
    case None => G.NoSlot
    case Identified => G.IdentifiedSlot
    case Demoted => G.DemotedSlot
  }

  // Safety (P3 caps side): after ANY events, a not-identified slot holds only the unknown baseline caps.
  lemma NotIdentifiedNeverMoreThanUnknown(c: D.Config, es: seq<D.Ev>, gateway: G.Grant, a: G.Account)
    requires D.ValidConfig(c)
    ensures var s := D.Run(c, D.EmptySlot(), es);
            s.state != D.Identified ==> G.Resolve(gateway, G.Listed(a, StandingOf(s.state))).caps <= ProfileCaps(Unknown)
  {
  }

  // After ANY events, the resolved caps are within the account's ceiling when identified and within unknown otherwise.
  lemma ResolvedWithinCeilingOrUnknown(c: D.Config, es: seq<D.Ev>, gateway: G.Grant, a: G.Account)
    requires D.ValidConfig(c)
    ensures var s := D.Run(c, D.EmptySlot(), es);
            G.Resolve(gateway, G.Listed(a, StandingOf(s.state))).caps <=
              (if s.state == D.Identified then ProfileCaps(a.ceiling) else ProfileCaps(Unknown))
  {
    G.ResolveNeverExceeds(gateway, G.Listed(a, StandingOf(D.Run(c, D.EmptySlot(), es).state)));
  }

  // A null or mixed turn right after an identification leaves the attested caps in place (the slot stays identified).
  lemma MixedOrNullKeepsAttestedCaps(c: D.Config, es: seq<D.Ev>, e: D.Ev, gateway: G.Grant, a: G.Account)
    requires D.ValidConfig(c)
    requires D.Run(c, D.EmptySlot(), es).state == D.Identified
    requires (e.Turn? || e.Check?) && (e.score.NoNat? || e.mixed)
    ensures G.Resolve(gateway, G.Listed(a, StandingOf(D.Apply(c, D.Run(c, D.EmptySlot(), es), e).state))).caps ==
            G.TurnCaps(gateway, a)
  {
    D.P3a_ReachableNullOrMixedNeverDemotes(c, es, e);
  }

  // Non-vacuity: two bad turns really do take an attested adult down to the unknown baseline.
  lemma Witness_DemotionDropsCaps()
    ensures var c := D.Config(150, 2, D.NoNat, 0);
            var a := G.Account("Alice", Adult, P.None);
            var s := D.Run(c, D.EmptySlot(), [D.Identify(D.NoNat), D.Turn(D.SomeNat(100), false), D.Turn(D.SomeNat(100), false)]);
            D.ValidConfig(c) && s.state == D.Demoted &&
            G.Resolve(G.AllButHighHarm, G.Listed(a, StandingOf(s.state))).caps == {LocalAnswer, Timers} &&
            G.Resolve(G.AllButHighHarm, G.Listed(a, G.IdentifiedSlot)).caps == All - HighHarm
  {
    D.Witness_P3b_ConsecutiveDemotes();
  }
}
