// Formal reference model of the On My Say-So core speaker-attestation demotion state machine
// ("sticky-but-revocable identity").
//
// Abstracts: the per-account attestation slot state machine in On My Say-So core (Identify,
// Turn, late Check within the 32-turn sliding window, consecutive-bad and hard-threshold
// demotion, and resolved capability profile).
//
// Deliberately leaves out:
// - Floating-point scores (approximated as per-mille integers in 0..1000, e.g. 0.150 -> 150).
// - Protocol error responses when Check targets a non-Identified slot or an out-of-window turn
//   (modeled here as a no-op on the slot state).
// - Speaker identities, capability payloads, audit/logging payloads, persistence, and concurrency.

include "Json.dfy"

module Demotion {
  import J = Json

  const WindowSize: nat := 32

  datatype OptNat = NoNat | SomeNat(v: nat)

  datatype Config = Config(
    demoteBelow: nat,
    after: nat,
    hardBelow: OptNat,
    identifyMinScore: nat
  )

  // Validated by the real code on configuration load.
  predicate ValidConfig(c: Config) {
    c.demoteBelow <= 1000 && // 0 is allowed when no hard threshold is set: no score is below 0, so nothing is Bad
    c.after >= 1 &&
    (c.hardBelow.SomeNat? ==> c.hardBelow.v < c.demoteBelow) &&
    c.identifyMinScore <= 1000
  }

  datatype St = None | Identified | Demoted

  datatype Outcome = Good | Bad | Neutral

  datatype Rec = Rec(turn: nat, out: Outcome)

  datatype Slot = Slot(state: St, hist: seq<Rec>, nextTurn: nat)

  datatype Profile = Attested | UnknownBaseline

  datatype Ev =
    | Identify(score: OptNat)
    | Turn(score: OptNat, mixed: bool)
    | Check(turn: nat, score: OptNat, mixed: bool)
    | Regrant // the account's grant changed: what was heard under the old one counts no longer, the state stays

  function EmptySlot(): Slot {
    Slot(None, [], 1)
  }

  function ResolvedProfile(st: St): Profile {
    match st
    case Identified => Attested
    case None => UnknownBaseline
    case Demoted => UnknownBaseline
  }

  predicate IdentifyAccepted(c: Config, score: OptNat) {
    score.NoNat? || c.identifyMinScore == 0 || score.v >= c.identifyMinScore
  }

  function OutcomeOf(c: Config, score: OptNat, mixed: bool): Outcome {
    if mixed || score.NoNat? then Neutral
    else if score.v < c.demoteBelow then Bad
    else Good
  }

  predicate HardTrip(c: Config, score: OptNat, mixed: bool) {
    c.hardBelow.SomeNat? && !mixed && score.SomeNat? && score.v < c.hardBelow.v
  }

  function TrimHist(hist: seq<Rec>): seq<Rec> {
    if |hist| > WindowSize then hist[|hist| - WindowSize..] else hist
  }

  predicate HasTurn(hist: seq<Rec>, turn: nat)
    decreases |hist|
  {
    if |hist| == 0 then false
    else hist[|hist| - 1].turn == turn || HasTurn(hist[..|hist| - 1], turn)
  }

  predicate HasBadTurn(hist: seq<Rec>, turn: nat)
    decreases |hist|
  {
    if |hist| == 0 then false
    else
      var last := hist[|hist| - 1];
      if last.turn == turn then last.out == Bad
      else HasBadTurn(hist[..|hist| - 1], turn)
  }

  function ReplaceTurn(hist: seq<Rec>, turn: nat, out: Outcome): seq<Rec>
    decreases |hist|
  {
    if |hist| == 0 then []
    else
      var last := hist[|hist| - 1];
      ReplaceTurn(hist[..|hist| - 1], turn, out) +
        [if last.turn == turn then Rec(turn, out) else last]
  }

  // True iff the last `after` ordinals (nextTurn-1 .. nextTurn-after) are all in hist and Bad.
  predicate ConsecutiveBad(hist: seq<Rec>, nextTurn: nat, after: nat)
    decreases after
  {
    if after == 0 then true
    else if nextTurn == 0 then false
    else HasBadTurn(hist, nextTurn - 1) && ConsecutiveBad(hist, nextTurn - 1, after - 1)
  }

  function Evaluate(c: Config, hist: seq<Rec>, nextTurn: nat, hard: bool): Slot
    requires ValidConfig(c) // validated on config load
  {
    if hard || ConsecutiveBad(hist, nextTurn, c.after) then
      Slot(Demoted, hist, nextTurn)
    else
      Slot(Identified, hist, nextTurn)
  }

  function Apply(c: Config, s: Slot, e: Ev): Slot
    requires ValidConfig(c) // validated on config load
  {
    match e
    case Identify(score) =>
      if IdentifyAccepted(c, score) then
        Slot(Identified, [], s.nextTurn)
      else
        s
    case Turn(score, mixed) =>
      // Every turn takes the next ordinal, identified or not (core-py numbers each turn id); a turn that arrives while the
      // slot is not identified leaves no record (identify starts a fresh epoch), so it can only break a streak.
      if s.state != Identified then Slot(s.state, s.hist, s.nextTurn + 1)
      else
        var t := s.nextTurn;
        var newHist := TrimHist(s.hist + [Rec(t, OutcomeOf(c, score, mixed))]);
        Evaluate(c, newHist, t + 1, HardTrip(c, score, mixed))
    case Check(turn, score, mixed) =>
      if s.state != Identified || !HasTurn(s.hist, turn) then s
      else
        var newHist := ReplaceTurn(s.hist, turn, OutcomeOf(c, score, mixed));
        Evaluate(c, newHist, s.nextTurn, HardTrip(c, score, mixed))
    case Regrant => Slot(s.state, [], s.nextTurn)
  }

  function Run(c: Config, s: Slot, es: seq<Ev>): Slot
    requires ValidConfig(c) // validated on config load
    decreases |es|
  {
    if |es| == 0 then s
    else Run(c, Apply(c, s, es[0]), es[1..])
  }

  function States(c: Config, s: Slot, es: seq<Ev>): seq<St>
    requires ValidConfig(c) // validated on config load
    decreases |es|
    ensures |States(c, s, es)| == |es|
  {
    if |es| == 0 then []
    else
      var s1 := Apply(c, s, es[0]);
      [s1.state] + States(c, s1, es[1..])
  }

  // Multi-account slot map for P3e.
  function SlotOf(slots: map<nat, Slot>, acct: nat): Slot {
    if acct in slots then slots[acct] else EmptySlot()
  }

  function ApplyTo(c: Config, slots: map<nat, Slot>, acct: nat, e: Ev): map<nat, Slot>
    requires ValidConfig(c) // validated on config load
  {
    slots[acct := Apply(c, SlotOf(slots, acct), e)]
  }

  // =========================================================================
  // Invariants and helper lemmas
  // =========================================================================

  // Reachable-slot invariant: an Identified slot never already satisfies ConsecutiveBad.
  predicate SlotInv(c: Config, s: Slot) {
    s.state == Identified ==> !ConsecutiveBad(s.hist, s.nextTurn, c.after)
  }

  lemma EmptySlotSatisfiesInv(c: Config)
    requires ValidConfig(c)
    ensures SlotInv(c, EmptySlot())
  {
  }

  lemma EmptyHistNotConsecutiveBad(nextTurn: nat, after: nat)
    requires after >= 1
    ensures !ConsecutiveBad([], nextTurn, after)
  {
  }

  lemma SlotInv_Preserved(c: Config, s: Slot, e: Ev)
    requires ValidConfig(c)
    requires SlotInv(c, s)
    ensures SlotInv(c, Apply(c, s, e))
  {
    match e
    case Identify(score) =>
      if IdentifyAccepted(c, score) {
        EmptyHistNotConsecutiveBad(s.nextTurn, c.after);
      }
    case Turn(_, _) =>
    case Check(_, _, _) =>
    case Regrant => EmptyHistNotConsecutiveBad(s.nextTurn, c.after);
  }

  lemma SlotInv_Run(c: Config, s: Slot, es: seq<Ev>)
    requires ValidConfig(c)
    requires SlotInv(c, s)
    ensures SlotInv(c, Run(c, s, es))
    decreases |es|
  {
    if |es| == 0 {
    } else {
      SlotInv_Preserved(c, s, es[0]);
      SlotInv_Run(c, Apply(c, s, es[0]), es[1..]);
    }
  }

  lemma TrimSmall(hist: seq<Rec>)
    requires |hist| <= WindowSize
    ensures TrimHist(hist) == hist
  {
  }

  lemma TrimHistLast(hist: seq<Rec>)
    requires |hist| > 0
    ensures |TrimHist(hist)| > 0
    ensures TrimHist(hist)[|TrimHist(hist)| - 1] == hist[|hist| - 1]
  {
  }

  lemma ReplaceTurnNonBadPreservesNoBad(hist: seq<Rec>, turn: nat, out: Outcome, t: nat)
    requires out != Bad
    ensures HasBadTurn(ReplaceTurn(hist, turn, out), t) ==> HasBadTurn(hist, t)
    decreases |hist|
  {
    if |hist| == 0 {
    } else {
      var prefix := hist[..|hist| - 1];
      var last := hist[|hist| - 1];
      var repPrefix := ReplaceTurn(prefix, turn, out);
      var repLast := if last.turn == turn then Rec(turn, out) else last;
      var rep := ReplaceTurn(hist, turn, out);
      assert rep == repPrefix + [repLast];
      assert rep[|rep| - 1] == repLast;
      assert rep[..|rep| - 1] == repPrefix;
      ReplaceTurnNonBadPreservesNoBad(prefix, turn, out, t);
    }
  }

  lemma ReplaceTurnNonBadPreservesNoConsecutiveBad(
    hist: seq<Rec>, turn: nat, out: Outcome, nextTurn: nat, after: nat
  )
    requires out != Bad
    ensures ConsecutiveBad(ReplaceTurn(hist, turn, out), nextTurn, after) ==> ConsecutiveBad(hist, nextTurn, after)
    decreases after
  {
    if after == 0 {
    } else if nextTurn == 0 {
    } else {
      ReplaceTurnNonBadPreservesNoBad(hist, turn, out, nextTurn - 1);
      ReplaceTurnNonBadPreservesNoConsecutiveBad(hist, turn, out, nextTurn - 1, after - 1);
    }
  }

  // Counting Bad records to prove ConsecutiveBad implies >= after Bad turns.
  function CountBad(hist: seq<Rec>): nat
    decreases |hist|
  {
    if |hist| == 0 then 0
    else CountBad(hist[..|hist| - 1]) + (if hist[|hist| - 1].out == Bad then 1 else 0)
  }

  function FilterOutTurn(hist: seq<Rec>, turn: nat): seq<Rec>
    decreases |hist|
  {
    if |hist| == 0 then []
    else
      var prefix := FilterOutTurn(hist[..|hist| - 1], turn);
      var last := hist[|hist| - 1];
      if last.turn == turn then prefix else prefix + [last]
  }

  lemma FilterOutTurn_HasBadTurn(hist: seq<Rec>, turn: nat, t: nat)
    requires t != turn
    ensures HasBadTurn(FilterOutTurn(hist, turn), t) == HasBadTurn(hist, t)
    decreases |hist|
  {
    if |hist| == 0 {
    } else {
      var prefix := hist[..|hist| - 1];
      var last := hist[|hist| - 1];
      var fPrefix := FilterOutTurn(prefix, turn);
      var f := FilterOutTurn(hist, turn);
      FilterOutTurn_HasBadTurn(prefix, turn, t);
      if last.turn == turn {
        assert f == fPrefix;
      } else {
        assert f == fPrefix + [last];
        assert f[|f| - 1] == last;
        assert f[..|f| - 1] == fPrefix;
      }
    }
  }

  lemma FilterOutTurn_ConsecutiveBad(hist: seq<Rec>, turn: nat, nextTurn: nat, after: nat)
    requires nextTurn <= turn
    ensures ConsecutiveBad(FilterOutTurn(hist, turn), nextTurn, after) == ConsecutiveBad(hist, nextTurn, after)
    decreases after
  {
    if after == 0 {
    } else if nextTurn == 0 {
    } else {
      FilterOutTurn_HasBadTurn(hist, turn, nextTurn - 1);
      FilterOutTurn_ConsecutiveBad(hist, turn, nextTurn - 1, after - 1);
    }
  }

  lemma FilterOutTurn_CountBad(hist: seq<Rec>, turn: nat)
    ensures CountBad(FilterOutTurn(hist, turn)) <= CountBad(hist)
    ensures HasBadTurn(hist, turn) ==> CountBad(FilterOutTurn(hist, turn)) < CountBad(hist)
    decreases |hist|
  {
    if |hist| == 0 {
    } else {
      var prefix := hist[..|hist| - 1];
      var last := hist[|hist| - 1];
      var fPrefix := FilterOutTurn(prefix, turn);
      var f := FilterOutTurn(hist, turn);
      FilterOutTurn_CountBad(prefix, turn);
      if last.turn == turn {
        assert f == fPrefix;
      } else {
        assert f == fPrefix + [last];
        assert f[|f| - 1] == last;
        assert f[..|f| - 1] == fPrefix;
      }
    }
  }

  lemma ConsecutiveBad_CountBad(hist: seq<Rec>, nextTurn: nat, after: nat)
    requires ConsecutiveBad(hist, nextTurn, after)
    ensures CountBad(hist) >= after
    decreases after
  {
    if after == 0 {
    } else {
      var t := nextTurn - 1;
      var filtered := FilterOutTurn(hist, t);
      FilterOutTurn_CountBad(hist, t);
      FilterOutTurn_ConsecutiveBad(hist, t, t, after - 1);
      ConsecutiveBad_CountBad(filtered, t, after - 1);
    }
  }

  lemma CountBadAtMostLength(hist: seq<Rec>)
    ensures CountBad(hist) <= |hist|
    decreases |hist|
  {
    if |hist| > 0 {
      CountBadAtMostLength(hist[..|hist| - 1]);
    }
  }

  // Open question made precise: the history keeps 32 turns, so `demote_after_consecutive` above 32 can never be met by
  // consecutive bad turns (only demote_hard_below could still demote). The design only requires after >= 1.
  lemma AfterAboveWindowNeverDemotesByStreak(hist: seq<Rec>, nextTurn: nat, after: nat)
    requires |hist| <= WindowSize
    requires after > WindowSize
    ensures !ConsecutiveBad(hist, nextTurn, after)
  {
    if ConsecutiveBad(hist, nextTurn, after) {
      ConsecutiveBad_CountBad(hist, nextTurn, after);
      CountBadAtMostLength(hist);
    }
  }

  // =========================================================================
  // Main properties: P3a, P3b, P3c, P3d, P3e, and NoDemotionWithoutBad
  // =========================================================================

  // P3a (Turn): a Turn with NoNat score or mixed==true never demotes an Identified slot.
  lemma P3a_TurnNullOrMixed(c: Config, s: Slot, score: OptNat, mixed: bool)
    requires ValidConfig(c)
    requires s.state == Identified
    requires score.NoNat? || mixed
    ensures Apply(c, s, Turn(score, mixed)).state == Identified
  {
    var appended := s.hist + [Rec(s.nextTurn, OutcomeOf(c, score, mixed))];
    TrimHistLast(appended);
    var newHist := TrimHist(appended);
    assert newHist[|newHist| - 1] == Rec(s.nextTurn, Neutral);
    assert !HasBadTurn(newHist, s.nextTurn);
    assert !ConsecutiveBad(newHist, s.nextTurn + 1, c.after);
  }

  // P3a (Turn or Check): a null score or mixed check never demotes any valid Identified slot.
  lemma P3a_NullOrMixedNeverDemotes(c: Config, s: Slot, e: Ev)
    requires ValidConfig(c)
    requires SlotInv(c, s)
    requires s.state == Identified
    requires (e.Turn? || e.Check?) && (e.score.NoNat? || e.mixed)
    ensures Apply(c, s, e).state == Identified
  {
    match e
    case Turn(score, mixed) =>
      P3a_TurnNullOrMixed(c, s, score, mixed);
    case Check(turn, score, mixed) =>
      if HasTurn(s.hist, turn) {
        ReplaceTurnNonBadPreservesNoConsecutiveBad(s.hist, turn, Neutral, s.nextTurn, c.after);
      }
  }

  // P3a (end-to-end from EmptySlot): no SlotInv precondition needed on reachable slots.
  lemma P3a_ReachableNullOrMixedNeverDemotes(c: Config, es: seq<Ev>, e: Ev)
    requires ValidConfig(c)
    requires Run(c, EmptySlot(), es).state == Identified
    requires (e.Turn? || e.Check?) && (e.score.NoNat? || e.mixed)
    ensures Apply(c, Run(c, EmptySlot(), es), e).state == Identified
  {
    SlotInv_Run(c, EmptySlot(), es);
    P3a_NullOrMixedNeverDemotes(c, Run(c, EmptySlot(), es), e);
  }

  // P3b: demotion from Identified happens only via HardTrip or ConsecutiveBad (>= after bad turns).
  lemma P3b_DemotionCause(c: Config, s: Slot, e: Ev)
    requires ValidConfig(c)
    requires s.state == Identified
    requires Apply(c, s, e).state == Demoted
    ensures e.Turn? || e.Check?
    ensures var s' := Apply(c, s, e);
            HardTrip(c, e.score, e.mixed) ||
            (ConsecutiveBad(s'.hist, s'.nextTurn, c.after) && CountBad(s'.hist) >= c.after)
  {
    var s' := Apply(c, s, e);
    match e
    case Identify(_) =>
    case Regrant =>
    case Turn(score, mixed) =>
      if !HardTrip(c, score, mixed) {
        ConsecutiveBad_CountBad(s'.hist, s'.nextTurn, c.after);
      }
    case Check(turn, score, mixed) =>
      if !HardTrip(c, score, mixed) {
        ConsecutiveBad_CountBad(s'.hist, s'.nextTurn, c.after);
      }
  }

  // P3c: NONE or DEMOTED always resolves to UnknownBaseline and never to Attested.
  lemma P3c_NoneOrDemotedResolvesToUnknown(st: St)
    requires st == None || st == Demoted
    ensures ResolvedProfile(st) == UnknownBaseline
    ensures ResolvedProfile(st) != Attested
  {
  }

  lemma P3c_AttestedIffIdentified(st: St)
    ensures ResolvedProfile(st) == Attested <==> st == Identified
  {
  }

  // P3d: accepted Identify resets history and transitions to Identified while keeping nextTurn.
  lemma P3d_IdentifyResetsHistory(c: Config, s: Slot, score: OptNat)
    requires ValidConfig(c)
    requires IdentifyAccepted(c, score)
    ensures var s' := Apply(c, s, Identify(score));
            s'.state == Identified && s'.hist == [] && s'.nextTurn == s.nextTurn
  {
  }

  // P3e: slots are independent; an event on acctA never changes acctB.
  lemma P3e_SlotIndependence(c: Config, slots: map<nat, Slot>, acctA: nat, acctB: nat, e: Ev)
    requires ValidConfig(c)
    requires acctA != acctB
    ensures var slots' := ApplyTo(c, slots, acctA, e);
            (acctB in slots' <==> acctB in slots) &&
            (acctB in slots ==> slots'[acctB] == slots[acctB]) &&
            SlotOf(slots', acctB) == SlotOf(slots, acctB)
  {
  }

  // Safe events: no Bad outcome and no HardTrip (under ValidConfig, hardBelow < demoteBelow).
  predicate SafeEvent(c: Config, e: Ev) {
    match e
    case Identify(_) => true
    case Turn(score, mixed) => mixed || score.NoNat? || score.v >= c.demoteBelow
    case Check(_, score, mixed) => mixed || score.NoNat? || score.v >= c.demoteBelow
    case Regrant => true
  }

  lemma SafeStepPreservesIdentified(c: Config, s: Slot, e: Ev)
    requires ValidConfig(c)
    requires SlotInv(c, s)
    requires s.state == Identified
    requires SafeEvent(c, e)
    ensures Apply(c, s, e).state == Identified
    ensures SlotInv(c, Apply(c, s, e))
  {
    SlotInv_Preserved(c, s, e);
    match e
    case Identify(_) =>
    case Regrant =>
    case Turn(score, mixed) =>
      var out := OutcomeOf(c, score, mixed);
      assert out != Bad;
      assert !HardTrip(c, score, mixed);
      var appended := s.hist + [Rec(s.nextTurn, out)];
      TrimHistLast(appended);
      var newHist := TrimHist(appended);
      assert !HasBadTurn(newHist, s.nextTurn);
      assert !ConsecutiveBad(newHist, s.nextTurn + 1, c.after);
    case Check(turn, score, mixed) =>
      var out := OutcomeOf(c, score, mixed);
      assert out != Bad;
      assert !HardTrip(c, score, mixed);
      if HasTurn(s.hist, turn) {
        ReplaceTurnNonBadPreservesNoConsecutiveBad(s.hist, turn, out, s.nextTurn, c.after);
      }
  }

  // Run of events with no Bad outcome and no HardTrip never leaves Identified once identified.
  lemma NoDemotionWithoutBad(c: Config, s: Slot, es: seq<Ev>)
    requires ValidConfig(c)
    requires SlotInv(c, s)
    requires s.state == Identified
    requires forall i :: 0 <= i < |es| ==> SafeEvent(c, es[i])
    ensures Run(c, s, es).state == Identified
    decreases |es|
  {
    if |es| == 0 {
    } else {
      SafeStepPreservesIdentified(c, s, es[0]);
      NoDemotionWithoutBad(c, Apply(c, s, es[0]), es[1..]);
    }
  }

  // Specialized version for sequences of safe Turns (scores >= demoteBelow, NoNat, or mixed),
  // requiring no SlotInv precondition.
  lemma NoDemotionWithoutBad_Turns(c: Config, s: Slot, es: seq<Ev>)
    requires ValidConfig(c)
    requires s.state == Identified
    requires forall i :: 0 <= i < |es| ==>
               es[i].Turn? && (es[i].mixed || es[i].score.NoNat? || es[i].score.v >= c.demoteBelow)
    ensures Run(c, s, es).state == Identified
    decreases |es|
  {
    if |es| == 0 {
    } else {
      var e := es[0];
      var out := OutcomeOf(c, e.score, e.mixed);
      assert out != Bad;
      assert !HardTrip(c, e.score, e.mixed);
      var appended := s.hist + [Rec(s.nextTurn, out)];
      TrimHistLast(appended);
      var newHist := TrimHist(appended);
      assert !HasBadTurn(newHist, s.nextTurn);
      assert !ConsecutiveBad(newHist, s.nextTurn + 1, c.after);
      NoDemotionWithoutBad_Turns(c, Apply(c, s, e), es[1..]);
    }
  }

  // =========================================================================
  // Non-vacuity witnesses
  // =========================================================================

  // -------------------------------------------------------------------------------------------------------------
  // Small concrete-evaluation lemmas. The witnesses below used to unfold Run/Apply/ConsecutiveBad over sequence
  // literals in one big context, which is fragile across Z3 versions (five of them timed out on Z3 5.5.0). Each step
  // is now its own tiny lemma, so every verification condition is small and independent.
  // -------------------------------------------------------------------------------------------------------------

  lemma RunUnfold(c: Config, s: Slot, es: seq<Ev>)
    requires ValidConfig(c)
    requires |es| > 0
    ensures Run(c, s, es) == Run(c, Apply(c, s, es[0]), es[1..])
  {
  }

  lemma Run3(c: Config, s: Slot, e0: Ev, e1: Ev, e2: Ev)
    requires ValidConfig(c)
    ensures Run(c, s, [e0, e1, e2]) == Apply(c, Apply(c, Apply(c, s, e0), e1), e2)
  {
    RunUnfold(c, s, [e0, e1, e2]);
    assert [e0, e1, e2][1..] == [e1, e2];
    RunUnfold(c, Apply(c, s, e0), [e1, e2]);
    assert [e1, e2][1..] == [e2];
    RunUnfold(c, Apply(c, Apply(c, s, e0), e1), [e2]);
    assert [e2][1..] == [];
  }

  lemma Run4(c: Config, s: Slot, e0: Ev, e1: Ev, e2: Ev, e3: Ev)
    requires ValidConfig(c)
    ensures Run(c, s, [e0, e1, e2, e3]) == Apply(c, Apply(c, Apply(c, Apply(c, s, e0), e1), e2), e3)
  {
    RunUnfold(c, s, [e0, e1, e2, e3]);
    assert [e0, e1, e2, e3][1..] == [e1, e2, e3];
    Run3(c, Apply(c, s, e0), e1, e2, e3);
  }

  lemma HasBadAppend(h: seq<Rec>, r: Rec, t: nat)
    ensures HasBadTurn(h + [r], t) == (if r.turn == t then r.out == Bad else HasBadTurn(h, t))
  {
    assert (h + [r])[..|h|] == h;
    assert (h + [r])[|h|] == r;
  }

  // ConsecutiveBad for after == 2, written out.
  lemma ConsecutiveBad2(h: seq<Rec>, n: nat)
    ensures ConsecutiveBad(h, n, 2) == (n >= 2 && HasBadTurn(h, n - 1) && HasBadTurn(h, n - 2))
  {
  }

  // A turn on an identified slot below the window just appends its record and re-evaluates.
  lemma TurnAppends(c: Config, h: seq<Rec>, n: nat, sc: OptNat, m: bool)
    requires ValidConfig(c)
    requires |h| < WindowSize
    ensures Apply(c, Slot(Identified, h, n), Turn(sc, m)) ==
            Evaluate(c, h + [Rec(n, OutcomeOf(c, sc, m))], n + 1, HardTrip(c, sc, m))
  {
    TrimSmall(h + [Rec(n, OutcomeOf(c, sc, m))]);
  }

  // With after == 2 and no hard threshold, evaluating a history is Demoted iff the last two ordinals are both Bad.
  lemma Evaluate2(c: Config, h: seq<Rec>, n: nat)
    requires ValidConfig(c) && c.after == 2 && c.hardBelow.NoNat?
    ensures Evaluate(c, h, n, false) ==
            (if n >= 2 && HasBadTurn(h, n - 1) && HasBadTurn(h, n - 2) then Slot(Demoted, h, n) else Slot(Identified, h, n))
  {
    ConsecutiveBad2(h, n);
  }

  function W(): Config { Config(150, 2, NoNat, 0) }

  lemma WValid() ensures ValidConfig(W()) {}

  lemma StepIdentify()
    ensures Apply(W(), EmptySlot(), Identify(NoNat)) == Slot(Identified, [], 1)
  {
  }

  // A 100-score turn is Bad, a 900-score turn Good, a mixed-low turn Neutral, a null turn Neutral.
  lemma OutcomesW()
    ensures OutcomeOf(W(), SomeNat(100), false) == Bad && !HardTrip(W(), SomeNat(100), false)
    ensures OutcomeOf(W(), SomeNat(900), false) == Good && !HardTrip(W(), SomeNat(900), false)
    ensures OutcomeOf(W(), SomeNat(100), true) == Neutral && !HardTrip(W(), SomeNat(100), true)
    ensures OutcomeOf(W(), NoNat, false) == Neutral && !HardTrip(W(), NoNat, false)
  {
  }

  // After [Identify, Turn 100]: Identified, one Bad record.
  lemma AfterBad1()
    ensures Apply(W(), Slot(Identified, [], 1), Turn(SomeNat(100), false)) == Slot(Identified, [Rec(1, Bad)], 2)
  {
    OutcomesW();
    TurnAppends(W(), [], 1, SomeNat(100), false);
    assert [] + [Rec(1, Bad)] == [Rec(1, Bad)];
    Evaluate2(W(), [Rec(1, Bad)], 2);
    HasBadAppend([], Rec(1, Bad), 1);
    HasBadAppend([], Rec(1, Bad), 0);
  }

  // [Identify, Turn 100, Turn 100] with demoteBelow 150, after 2 ends Demoted.
  lemma Witness_P3b_ConsecutiveDemotes()
    ensures var c := Config(150, 2, NoNat, 0);
            ValidConfig(c) &&
            Run(c, EmptySlot(), [Identify(NoNat), Turn(SomeNat(100), false), Turn(SomeNat(100), false)]).state == Demoted
  {
    WValid();
    var c := W();
    Run3(c, EmptySlot(), Identify(NoNat), Turn(SomeNat(100), false), Turn(SomeNat(100), false));
    StepIdentify();
    AfterBad1();
    OutcomesW();
    var h1 := [Rec(1, Bad)];
    TurnAppends(c, h1, 2, SomeNat(100), false);
    var h2 := h1 + [Rec(2, Bad)];
    Evaluate2(c, h2, 3);
    HasBadAppend(h1, Rec(2, Bad), 2);
    HasBadAppend(h1, Rec(2, Bad), 1);
    HasBadAppend([], Rec(1, Bad), 1);
  }

  // After [Identify, Turn 100, Turn 900]: Identified with [Bad, Good].
  lemma AfterBadGood()
    ensures Apply(W(), Slot(Identified, [Rec(1, Bad)], 2), Turn(SomeNat(900), false)) == Slot(Identified, [Rec(1, Bad), Rec(2, Good)], 3)
  {
    OutcomesW();
    var h1 := [Rec(1, Bad)];
    TurnAppends(W(), h1, 2, SomeNat(900), false);
    var h2 := h1 + [Rec(2, Good)];
    Evaluate2(W(), h2, 3);
    HasBadAppend(h1, Rec(2, Good), 2);
    HasBadAppend(h1, Rec(2, Good), 1);
    HasBadAppend([], Rec(1, Bad), 1);
  }

  // [Identify, Turn 100, Turn 900, Turn 100] stays Identified (good turn resets).
  lemma Witness_GoodResetsConsecutive()
    ensures var c := Config(150, 2, NoNat, 0);
            ValidConfig(c) &&
            Run(c, EmptySlot(), [Identify(NoNat), Turn(SomeNat(100), false), Turn(SomeNat(900), false), Turn(SomeNat(100), false)]).state == Identified
  {
    WValid();
    var c := W();
    Run4(c, EmptySlot(), Identify(NoNat), Turn(SomeNat(100), false), Turn(SomeNat(900), false), Turn(SomeNat(100), false));
    StepIdentify();
    AfterBad1();
    AfterBadGood();
    OutcomesW();
    var h2 := [Rec(1, Bad), Rec(2, Good)];
    TurnAppends(c, h2, 3, SomeNat(100), false);
    var h3 := h2 + [Rec(3, Bad)];
    Evaluate2(c, h3, 4);
    HasBadAppend(h2, Rec(3, Bad), 3);
    HasBadAppend(h2, Rec(3, Bad), 2);
    HasBadAppend([Rec(1, Bad)], Rec(2, Good), 2);
  }

  // [Identify, Turn 100, Turn mixed-low, Turn 100] stays Identified (mixed resets).
  lemma Witness_P3a_MixedResets()
    ensures var c := Config(150, 2, NoNat, 0);
            ValidConfig(c) &&
            Run(c, EmptySlot(), [Identify(NoNat), Turn(SomeNat(100), false), Turn(SomeNat(100), true), Turn(SomeNat(100), false)]).state == Identified
  {
    WValid();
    var c := W();
    Run4(c, EmptySlot(), Identify(NoNat), Turn(SomeNat(100), false), Turn(SomeNat(100), true), Turn(SomeNat(100), false));
    StepIdentify();
    AfterBad1();
    OutcomesW();
    var h1 := [Rec(1, Bad)];
    TurnAppends(c, h1, 2, SomeNat(100), true);
    var h2 := h1 + [Rec(2, Neutral)];
    Evaluate2(c, h2, 3);
    HasBadAppend(h1, Rec(2, Neutral), 2);
    HasBadAppend(h1, Rec(2, Neutral), 1);
    HasBadAppend([], Rec(1, Bad), 1);
    TurnAppends(c, h2, 3, SomeNat(100), false);
    var h3 := h2 + [Rec(3, Bad)];
    Evaluate2(c, h3, 4);
    HasBadAppend(h2, Rec(3, Bad), 3);
    HasBadAppend(h2, Rec(3, Bad), 2);
  }

  // [Identify, Turn 100, Turn 900, Check(turn 2, 100)] ends Demoted:
  // Check replaces turn 2's Good with Bad, making turns 1 and 2 consecutively Bad.
  lemma CheckStep(c: Config, h3: seq<Rec>)
    requires c == Config(150, 2, NoNat, 0)
    requires h3 == [Rec(1, Bad), Rec(2, Good)]
    ensures Apply(c, Slot(Identified, h3, 3), Check(2, SomeNat(100), false)) == Slot(Demoted, [Rec(1, Bad), Rec(2, Bad)], 3)
  {
    var h := [Rec(1, Bad), Rec(2, Bad)];
    assert HasTurn(h3, 2);
    ReplaceTwoLemma(h3);
    assert ReplaceTurn(h3, 2, Bad) == h;
    OutcomesW();
    Evaluate2(c, h, 3);
    HasBadAppend([Rec(1, Bad)], Rec(2, Bad), 2);
    HasBadAppend([Rec(1, Bad)], Rec(2, Bad), 1);
    HasBadAppend([], Rec(1, Bad), 1);
  }

  lemma Witness_CheckCausesDemotion()
    ensures var c := Config(150, 2, NoNat, 0);
            ValidConfig(c) &&
            Run(c, EmptySlot(), [Identify(NoNat), Turn(SomeNat(100), false), Turn(SomeNat(900), false), Check(2, SomeNat(100), false)]).state == Demoted
  {
    WValid();
    var c := W();
    Run4(c, EmptySlot(), Identify(NoNat), Turn(SomeNat(100), false), Turn(SomeNat(900), false), Check(2, SomeNat(100), false));
    StepIdentify();
    AfterBad1();
    AfterBadGood();
    CheckStep(c, [Rec(1, Bad), Rec(2, Good)]);
  }

  lemma ReplaceTwoLemma(h3: seq<Rec>)
    requires h3 == [Rec(1, Bad), Rec(2, Good)]
    ensures ReplaceTurn(h3, 2, Bad) == [Rec(1, Bad), Rec(2, Bad)]
  {
    assert h3[..1] == [Rec(1, Bad)];
    assert ReplaceTurn([], 2, Bad) == [];
    assert ReplaceTurn([Rec(1, Bad)], 2, Bad) == [Rec(1, Bad)];
  }

  // hard 50: [Identify, Turn 40] demotes immediately.
  lemma Witness_P3b_HardTrip()
    ensures var c := Config(150, 2, SomeNat(50), 0);
            ValidConfig(c) &&
            Run(c, EmptySlot(), [Identify(NoNat), Turn(SomeNat(40), false)]).state == Demoted
  {
    var c := Config(150, 2, SomeNat(50), 0);
    var e0 := Identify(NoNat);
    var e1 := Turn(SomeNat(40), false);
    var es := [e0, e1];
    assert es[1..] == [e1];
    assert [e1][1..] == [];
    var s1 := Apply(c, EmptySlot(), e0);
    assert s1 == Slot(Identified, [], 1);
    var s2 := Apply(c, s1, e1);
    assert HardTrip(c, SomeNat(40), false);
    assert s2.state == Demoted;
  }

  // [Demoted, Identify ok] returns to Identified with empty hist.
  lemma Witness_P3d_IdentifyRecoversAndResets()
    ensures var c := Config(150, 2, SomeNat(50), 0);
            ValidConfig(c) &&
            var dem := Run(c, EmptySlot(), [Identify(NoNat), Turn(SomeNat(40), false)]);
            var rec := Apply(c, dem, Identify(NoNat));
            dem.state == Demoted && rec.state == Identified && rec.hist == []
  {
    Witness_P3b_HardTrip();
  }

  // P3c witness: None, Identified, and Demoted resolve to expected profiles.
  lemma Witness_P3c_ResolvedProfile()
    ensures ResolvedProfile(None) == UnknownBaseline
    ensures ResolvedProfile(Identified) == Attested
    ensures ResolvedProfile(Demoted) == UnknownBaseline
  {
  }

  // P3e witness: demoting account 1 leaves account 2 Identified.
  lemma Witness_P3e_SlotIndependence()
    ensures var c := Config(150, 2, SomeNat(50), 0);
            ValidConfig(c) &&
            var m0: map<nat, Slot> := map[];
            var m1 := ApplyTo(c, m0, 1, Identify(NoNat));
            var m2 := ApplyTo(c, m1, 2, Identify(NoNat));
            var m3 := ApplyTo(c, m2, 1, Turn(SomeNat(40), false));
            SlotOf(m3, 1).state == Demoted && SlotOf(m3, 2).state == Identified
  {
  }

  lemma ReplaceOne(out: Outcome)
    ensures ReplaceTurn([Rec(1, Bad)], 1, out) == [Rec(1, out)]
  {
    assert [Rec(1, Bad)][..0] == [];
    assert ReplaceTurn([], 1, out) == [];
  }

  // A null-score check on turn 1 turns the lone Bad record Neutral and keeps the slot Identified.
  lemma CheckNeutralStep()
    ensures Apply(W(), Slot(Identified, [Rec(1, Bad)], 2), Check(1, NoNat, false)) == Slot(Identified, [Rec(1, Neutral)], 2)
  {
    OutcomesW();
    var h1 := [Rec(1, Bad)];
    assert HasTurn(h1, 1);
    ReplaceOne(Neutral);
    HasBadAppend([], Rec(1, Neutral), 1);
    HasBadAppend([], Rec(1, Neutral), 0);
    Evaluate2(W(), [Rec(1, Neutral)], 2);
  }

  // P3a Check witness: neutralizing turn 1 via Check prevents turn 2 from causing demotion.
  lemma Witness_P3a_CheckNeutralizesBad()
    ensures var c := Config(150, 2, NoNat, 0);
            ValidConfig(c) &&
            Run(c, EmptySlot(), [Identify(NoNat), Turn(SomeNat(100), false), Check(1, NoNat, false), Turn(SomeNat(100), false)]).state == Identified
  {
    WValid();
    var c := W();
    Run4(c, EmptySlot(), Identify(NoNat), Turn(SomeNat(100), false), Check(1, NoNat, false), Turn(SomeNat(100), false));
    StepIdentify();
    AfterBad1();
    CheckNeutralStep();
    OutcomesW();
    var hn := [Rec(1, Neutral)];
    TurnAppends(c, hn, 2, SomeNat(100), false);
    var h2 := hn + [Rec(2, Bad)];
    Evaluate2(c, h2, 3);
    HasBadAppend(hn, Rec(2, Bad), 2);
    HasBadAppend(hn, Rec(2, Bad), 1);
    HasBadAppend([], Rec(1, Neutral), 1);
  }

  // F11 witnesses: demote_below = 0 is a valid config where no score is ever Bad; and identify_min_score > 0 really refuses
  // an identification just below it (and accepts the boundary).
  lemma Witness_DemoteBelowZeroNeverBad()
    ensures var c := Config(0, 1, NoNat, 0);
            ValidConfig(c) && OutcomeOf(c, SomeNat(0), false) == Good && OutcomeOf(c, SomeNat(1000), false) == Good
  {
  }

  lemma Witness_IdentifyMinScoreRefuses()
    ensures var c := Config(150, 2, NoNat, 300);
            ValidConfig(c) &&
            Apply(c, EmptySlot(), Identify(SomeNat(299))) == EmptySlot() &&
            Apply(c, EmptySlot(), Identify(SomeNat(300))).state == Identified &&
            Apply(c, EmptySlot(), Identify(NoNat)).state == Identified
  {
  }

  // A turn that arrives before the slot is identified takes an ordinal but leaves no record.
  lemma Witness_OrdinalsCountEveryTurn()
    ensures var c := Config(150, 2, NoNat, 0);
            ValidConfig(c) &&
            Apply(c, EmptySlot(), Turn(SomeNat(100), false)) == Slot(None, [], 2) &&
            Apply(c, Slot(None, [], 2), Identify(NoNat)) == Slot(Identified, [], 2)
  {
  }

  // =========================================================================
  // JSON serialization and test vector generation
  // =========================================================================

  function MakeId1(prefix: string, n: nat): string { J.Id(prefix, n) }

  function MakeId2(prefix: string, n1: nat, mid: string, n2: nat): string {
    prefix + J.NatToString(n1) + mid + J.NatToString(n2)
  }

  function OptNatToJson(o: OptNat): string {
    match o
    case NoNat => J.Null()
    case SomeNat(v) => J.NatToString(v)
  }

  function StToJson(st: St): string {
    match st
    case None => J.Quote("none")
    case Identified => J.Quote("identified")
    case Demoted => J.Quote("demoted")
  }

  function ConfigToJson(c: Config): string {
    J.Obj([
      J.Field("demote_below", J.NatToString(c.demoteBelow)),
      J.Field("demote_after_consecutive", J.NatToString(c.after)),
      J.Field("demote_hard_below", OptNatToJson(c.hardBelow)),
      J.Field("identify_min_score", J.NatToString(c.identifyMinScore))
    ])
  }

  function EvToJson(e: Ev): string {
    match e
    case Regrant => J.Obj([J.Field("ev", J.Quote("regrant"))])
    case Identify(score) =>
      J.Obj([
        J.Field("ev", J.Quote("identify")),
        J.Field("score", OptNatToJson(score))
      ])
    case Turn(score, mixed) =>
      J.Obj([
        J.Field("ev", J.Quote("turn")),
        J.Field("score", OptNatToJson(score)),
        J.Field("mixed", J.Bool(mixed))
      ])
    case Check(turn, score, mixed) =>
      J.Obj([
        J.Field("ev", J.Quote("check")),
        J.Field("turn", J.NatToString(turn)),
        J.Field("score", OptNatToJson(score)),
        J.Field("mixed", J.Bool(mixed))
      ])
  }

  function VectorToJson(id: string, c: Config, es: seq<Ev>): string
    requires ValidConfig(c)
  {
    var evsJson := seq(|es|, i requires 0 <= i < |es| => EvToJson(es[i]));
    var sts := States(c, EmptySlot(), es);
    var stsJson := seq(|sts|, i requires 0 <= i < |sts| => StToJson(sts[i]));
    J.Obj([
      J.Field("kind", J.Quote("demotion")),
      J.Field("id", J.Quote(id)),
      J.Field("input", J.Obj([
        J.Field("config", ConfigToJson(c)),
        J.Field("events", J.Arr(evsJson))
      ])),
      J.Field("expected", J.Obj([
        J.Field("states", J.Arr(stsJson))
      ]))
    ])
  }

  function AllConfigs(): (cs: seq<Config>)
    ensures |cs| == 5
    ensures forall i :: 0 <= i < |cs| ==> ValidConfig(cs[i])
  {
    [
      Config(150, 2, NoNat, 0),
      Config(150, 1, NoNat, 0),
      Config(150, 3, NoNat, 0),
      Config(150, 2, SomeNat(50), 0),
      Config(150, 2, NoNat, 300)
    ]
  }

  function PrependAll(alpha: seq<Ev>, tailSeqs: seq<seq<Ev>>): seq<seq<Ev>>
    decreases |alpha|
  {
    if |alpha| == 0 then []
    else
      seq(|tailSeqs|, i requires 0 <= i < |tailSeqs| => [alpha[0]] + tailSeqs[i]) +
      PrependAll(alpha[1..], tailSeqs)
  }

  function SeqsOfLen(alpha: seq<Ev>, len: nat): seq<seq<Ev>>
    decreases len
  {
    if len == 0 then [[]]
    else PrependAll(alpha, SeqsOfLen(alpha, len - 1))
  }

  function PrependEvent(first: Ev, seqs: seq<seq<Ev>>): seq<seq<Ev>> {
    seq(|seqs|, i requires 0 <= i < |seqs| => [first] + seqs[i])
  }

  function VectorsForConfig(prefix: string, ci: nat, c: Config, ess: seq<seq<Ev>>): seq<string>
    requires ValidConfig(c)
  {
    seq(|ess|, si requires 0 <= si < |ess| =>
      VectorToJson(MakeId2(prefix, ci, "-s", si), c, ess[si]))
  }

  function VectorsOverConfigs(prefix: string, cs: seq<Config>, idx: nat, ess: seq<seq<Ev>>): seq<string>
    requires forall i :: 0 <= i < |cs| ==> ValidConfig(cs[i])
    decreases |cs|
  {
    if |cs| == 0 then []
    else
      VectorsForConfig(prefix, idx, cs[0], ess) +
      VectorsOverConfigs(prefix, cs[1..], idx + 1, ess)
  }

  function LcgNext(seed: nat): nat {
    (1103515245 * seed + 12345) % 2147483648
  }

  // Boundary-heavy scores: around demote_below (1, 100, 150, 300), demote_hard_below (0, 50, 100, 999) and
  // identify_min_score (1, 150, 300, 1000), plus the ends of the range.
  const ScoreList: seq<nat> := [0, 1, 49, 50, 51, 99, 100, 101, 149, 150, 151, 299, 300, 301, 999, 1000]

  function ScoreAt(seed: nat): OptNat { SomeNat(ScoreList[(seed / 1024) % 16]) }

  function RandEvent(seed: nat, turnCount: nat): Ev {
    var pick := (seed / 65536) % 10;
    var t := if turnCount == 0 then 1 else ((seed / 256) % turnCount) + 1;
    if pick == 0 then Identify(NoNat)
    else if pick == 1 then Identify(ScoreAt(seed))
    else if pick == 2 || pick == 3 || pick == 4 then Turn(ScoreAt(seed), false)
    else if pick == 5 then Turn(NoNat, false)
    else if pick == 6 then Turn(ScoreAt(seed), true)
    else if pick == 7 then Check(t, NoNat, false)
    else if pick == 8 then Check(t, ScoreAt(seed), false)
    else Check(t, ScoreAt(seed), seed % 2 == 0)
  }

  function RandSeq(seed: nat, len: nat, turnCount: nat): seq<Ev>
    decreases len
  {
    if len == 0 then []
    else
      var s1 := LcgNext(seed);
      var ev := RandEvent(s1, turnCount);
      var nextTurns := if ev.Turn? then turnCount + 1 else turnCount;
      [ev] + RandSeq(s1, len - 1, nextTurns)
  }

  // Varied thresholds for the random batch: different demote_below, streak lengths, hard thresholds and identify minimums.
  function RandConfigs(): (cs: seq<Config>)
    ensures |cs| == 8
    ensures forall i :: 0 <= i < |cs| ==> ValidConfig(cs[i])
  {
    [
      Config(150, 2, NoNat, 0),
      Config(150, 1, NoNat, 0),
      Config(150, 3, SomeNat(50), 0),
      Config(300, 2, SomeNat(100), 300),
      Config(100, 2, NoNat, 150),
      Config(1, 2, NoNat, 0),
      Config(1000, 2, SomeNat(999), 1),
      Config(0, 2, NoNat, 0)
    ]
  }

  function RandVectors(cs: seq<Config>, count: nat, idx: nat, seed: nat): seq<string>
    requires |cs| > 0
    requires forall i :: 0 <= i < |cs| ==> ValidConfig(cs[i])
    decreases count
  {
    if count == 0 then []
    else
      var s1 := LcgNext(seed);
      var ci := idx % |cs|;
      var seqLen := 10 + (idx % 5);
      var firstEv := if idx % 3 == 0 then Identify(SomeNat(350)) else Identify(NoNat);
      var evs := [firstEv] + RandSeq(s1, seqLen - 1, 0);
      [VectorToJson(MakeId1("rand-", idx), cs[ci], evs)] +
        RandVectors(cs, count - 1, idx + 1, LcgNext(s1))
  }

  // ------------------------------------------------------------------------------------------- threshold boundaries
  // A `<` flipped to `<=` (or an off-by-one) on demote_below, demote_hard_below or identify_min_score changes the state of
  // exactly one of these vectors: each threshold is probed at t-1, t and t+1 (clipped to 0..1000), as a turn score, as a
  // late check score and as an identify score; mixed turns and checks with a low score probe the neutral rule.
  function BndScores(center: nat): seq<nat> requires center <= 1000 {
    (if center >= 1 then [center - 1] else []) + [center] + (if center < 1000 then [center + 1] else [])
  }

  // kind 0: a turn scoring sc; 1: a neutral turn then a late check scoring sc; 2: an identify scoring sc then a good turn;
  // 3: a neutral turn then a mixed late check scoring sc; 4: a mixed turn scoring sc.
  function BndEvents(kind: nat, sc: nat): seq<Ev> {
    if kind == 0 then [Identify(NoNat), Turn(SomeNat(sc), false)]
    else if kind == 1 then [Identify(NoNat), Turn(NoNat, false), Check(1, SomeNat(sc), false)]
    else if kind == 2 then [Identify(SomeNat(sc)), Turn(SomeNat(1000), false)]
    else if kind == 3 then [Identify(NoNat), Turn(NoNat, false), Check(1, SomeNat(sc), true)]
    else [Identify(NoNat), Turn(SomeNat(sc), true)]
  }

  function BndFor(tag: string, c: Config, kind: nat, center: nat): seq<string>
    requires ValidConfig(c) && center <= 1000
  {
    var scs := BndScores(center);
    seq(|scs|, i requires 0 <= i < |scs| => VectorToJson(tag + "_k" + J.NatToString(kind) + "_s" + J.NatToString(scs[i]), c, BndEvents(kind, scs[i])))
  }

  function BndDemote(i: nat): seq<string> requires i <= 4 decreases 4 - i {
    var cs := [Config(150, 1, NoNat, 0), Config(1, 1, NoNat, 0), Config(0, 1, NoNat, 0), Config(1000, 1, NoNat, 0)];
    if i == 4 then []
    else BndFor(J.Id("bnd-dem", i), cs[i], 0, cs[i].demoteBelow) + BndFor(J.Id("bnd-dem", i), cs[i], 1, cs[i].demoteBelow)
         + BndFor(J.Id("bnd-dem", i), cs[i], 3, cs[i].demoteBelow) + BndFor(J.Id("bnd-dem", i), cs[i], 4, cs[i].demoteBelow)
         + BndDemote(i + 1)
  }

  function BndHard(i: nat): seq<string> requires i <= 4 decreases 4 - i {
    var cs := [Config(150, 2, SomeNat(50), 0), Config(200, 3, SomeNat(100), 0), Config(1000, 2, SomeNat(999), 0), Config(1, 2, SomeNat(0), 0)];
    if i == 4 then []
    else BndFor(J.Id("bnd-hard", i), cs[i], 0, cs[i].hardBelow.v) + BndFor(J.Id("bnd-hard", i), cs[i], 1, cs[i].hardBelow.v)
         + BndFor(J.Id("bnd-hard", i), cs[i], 3, cs[i].hardBelow.v) + BndFor(J.Id("bnd-hard", i), cs[i], 4, cs[i].hardBelow.v)
         + BndHard(i + 1)
  }

  function BndIdentify(i: nat): seq<string> requires i <= 3 decreases 3 - i {
    var cs := [Config(150, 2, NoNat, 300), Config(150, 2, NoNat, 1000), Config(150, 2, NoNat, 1)];
    if i == 3 then []
    else BndFor(J.Id("bnd-id", i), cs[i], 2, cs[i].identifyMinScore) + BndIdentify(i + 1)
  }

  // Turn ordinals: every turn takes the next ordinal, identified or not, so a late check names a turn by its position among
  // all the connection's turns. These put turns before the identification.
  function OrdinalSeqs(): seq<seq<Ev>> {
    [
      [Turn(SomeNat(100), false), Identify(NoNat), Turn(SomeNat(100), false), Check(2, SomeNat(900), false), Turn(SomeNat(100), false)],
      [Turn(SomeNat(100), false), Identify(NoNat), Check(1, SomeNat(100), false), Turn(SomeNat(100), false)],
      [Turn(SomeNat(100), false), Turn(SomeNat(100), false), Identify(NoNat), Turn(SomeNat(100), false), Check(3, SomeNat(100), false)],
      [Identify(NoNat), Turn(SomeNat(100), false), Turn(SomeNat(100), false), Turn(SomeNat(900), false), Check(2, SomeNat(900), false), Check(3, SomeNat(100), false)]
    ]
  }

  // Generates the test vectors (counts in spec/README.md):
  // - 150 exhaustive: all 5 configs x Identify(null) + 1..2 events from 5-event turn alphabet
  // - 81 exhaustive: 3 configs (after=2, after=3, hard=50) x Identify(null) + 3 events from 3-event alphabet
  // - 24 exhaustive: 2 configs (min=0, min=300) x Identify(200) + 1..2 events from 3-event alphabet
  // - 25 exhaustive: all 5 configs x 5 sequences starting on a NONE slot
  // - 30 targeted edge cases: all 5 configs x 6 sequences (length 4..5: Check turn 2, recovery, mixed/null resets)
  // - 200 pseudo-random LCG sequences of length 10..14 across 8 configs, scores drawn from the boundary list
  // - boundary sweeps of every threshold (BndDemote, BndHard, BndIdentify) and turn-ordinal sequences
  function Vectors(): seq<string> {
    var cs := AllConfigs();

    var alpha5: seq<Ev> := [
      Turn(SomeNat(100), false),
      Turn(SomeNat(900), false),
      Turn(NoNat, false),
      Turn(SomeNat(100), true),
      Turn(SomeNat(40), false)
    ];
    var exh2 := PrependEvent(Identify(NoNat), SeqsOfLen(alpha5, 1) + SeqsOfLen(alpha5, 2));
    var vExh2 := VectorsOverConfigs("exh2-c", cs, 0, exh2);

    var alpha3: seq<Ev> := [
      Turn(SomeNat(100), false),
      Turn(SomeNat(900), false),
      Check(1, SomeNat(100), false)
    ];
    var exh3 := PrependEvent(Identify(NoNat), SeqsOfLen(alpha3, 3));
    var vExh3 :=
      VectorsForConfig("exh3-c", 0, cs[0], exh3) +
      VectorsForConfig("exh3-c", 2, cs[2], exh3) +
      VectorsForConfig("exh3-c", 3, cs[3], exh3);

    var alphaId200: seq<Ev> := [
      Turn(SomeNat(100), false),
      Turn(SomeNat(900), false),
      Check(1, SomeNat(900), false)
    ];
    var exhId200 := PrependEvent(Identify(SomeNat(200)), SeqsOfLen(alphaId200, 1) + SeqsOfLen(alphaId200, 2));
    var vId200 :=
      VectorsForConfig("id200-c", 0, cs[0], exhId200) +
      VectorsForConfig("id200-c", 4, cs[4], exhId200);

    var noneStart: seq<seq<Ev>> := [
      [Turn(SomeNat(100), false)],
      [Turn(SomeNat(40), false)],
      [Check(1, SomeNat(100), false)],
      [Turn(SomeNat(100), false), Identify(NoNat), Turn(SomeNat(100), false)],
      [Turn(SomeNat(40), false), Identify(SomeNat(200)), Turn(SomeNat(100), false)]
    ];
    var vNone := VectorsOverConfigs("none-c", cs, 0, noneStart);

    var edgeSeqs: seq<seq<Ev>> := [
      [Identify(NoNat), Turn(SomeNat(100), false), Turn(SomeNat(900), false), Check(2, SomeNat(100), false)],
      [Identify(NoNat), Turn(SomeNat(100), false), Turn(SomeNat(100), false), Identify(NoNat), Turn(SomeNat(100), false)],
      [Identify(NoNat), Turn(SomeNat(100), false), Check(1, SomeNat(900), false), Turn(SomeNat(100), false)],
      [Identify(NoNat), Turn(SomeNat(100), false), Turn(SomeNat(100), true), Turn(SomeNat(100), false)],
      [Identify(NoNat), Turn(SomeNat(100), false), Turn(NoNat, false), Turn(SomeNat(100), false)],
      [Identify(NoNat), Turn(SomeNat(100), false), Check(1, NoNat, false), Turn(SomeNat(100), false)]
    ];
    var vEdge := VectorsOverConfigs("edge-c", cs, 0, edgeSeqs);

    var vOrd := VectorsOverConfigs("ord-c", cs, 0, OrdinalSeqs());
    var vBnd := BndDemote(0) + BndHard(0) + BndIdentify(0);
    var vRand := RandVectors(RandConfigs(), 200, 0, 424242);

    // A changed grant: a streak does not carry over it, an older turn can no longer demote, and the state stays.
    var regrantSeqs: seq<seq<Ev>> := [
      [Identify(NoNat), Turn(SomeNat(100), false), Regrant, Turn(SomeNat(100), false)],
      [Identify(NoNat), Turn(SomeNat(100), false), Regrant, Turn(SomeNat(100), false), Turn(SomeNat(100), false)],
      [Identify(NoNat), Turn(SomeNat(900), false), Regrant, Check(1, SomeNat(40), false)],
      [Identify(NoNat), Turn(SomeNat(40), false), Regrant, Turn(SomeNat(900), false)],
      [Regrant, Turn(SomeNat(100), false), Identify(NoNat), Turn(SomeNat(100), false)]
    ];
    var vRegrant := VectorsOverConfigs("regrant-c", cs, 0, regrantSeqs);

    vExh2 + vExh3 + vId200 + vNone + vEdge + vOrd + vBnd + vRand + vRegrant
  }
}
