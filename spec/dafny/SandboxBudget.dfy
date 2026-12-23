// Formal reference model for the call budget and wait (sleep) budget of the
// sandboxed tool-chaining program runner:
//   Python source: libs/librarian-programs/src/librarian_programs/runner.py
//
// Deliberately abstracted away:
//   - Python AST / bytecode execution, sandbox isolation, and restricted builtins
//   - Tool dispatch, tool names, arguments, return values, and exception messages
//   - Floating-point seconds (modeled as integer milliseconds)
//   - Wall-clock monotonicity and concurrency
//
// Key modeling assumptions:
//   1. The injected `wait_fn` really advances the injected `clock` by the full
//      slept duration `ms`. A test double whose `wait_fn` does not advance
//      `clock` by `ms` would break `sleepMs <= elapsedMs` (the runner takes
//      `clock` and `wait_fn` as injectable dependencies).
//   2. `Tick(ms)` represents elapsed wall-clock time between program operations
//      (no runner call occurs); it advances `elapsedMs` without running
//      `CheckAbort` and records `true` in `Outcomes` even if already aborted.
//      P5c ("fails with the same first error code and changes nothing") applies
//      to program operations (`Call`, `Sleep`), while `abort`, `calls`, and
//      `sleepMs` are preserved across all `Op` including `Tick`.

include "Json.dfy"

module SandboxBudget {
  import J = Json

  datatype Limits = Limits(maxCalls: nat, maxSleepMs: nat, maxRuntimeMs: nat)

  // Validated by the real runner constructor: maxSleepMs > 0 and maxRuntimeMs > 0.
  predicate ValidLimits(lim: Limits) {
    lim.maxSleepMs > 0 && lim.maxRuntimeMs > 0
  }

  datatype Code = ToolCallLimit | SleepLimit | RuntimeLimit

  datatype Abort = NoAbort | Aborted(code: Code)

  datatype State = State(
    calls: nat,
    sleepMs: nat,
    elapsedMs: nat,
    abort: Abort
  )

  datatype Op =
    | Call(durMs: nat)
    | Sleep(ms: nat)
    | Tick(ms: nat)

  const Init: State := State(0, 0, 0, NoAbort)

  function CheckAbort(lim: Limits, s: State): (State, bool) {
    match s.abort
    case Aborted(_) => (s, false)
    case NoAbort =>
      if s.elapsedMs > lim.maxRuntimeMs then
        (s.(abort := Aborted(RuntimeLimit)), false)
      else
        (s, true)
  }

  function Step(lim: Limits, s: State, op: Op): (State, bool) {
    match op
    case Tick(ms) =>
      (s.(elapsedMs := s.elapsedMs + ms), true)
    case Call(durMs) =>
      var (s1, ok1) := CheckAbort(lim, s);
      if !ok1 then
        (s1, false)
      else if s1.calls >= lim.maxCalls then
        (s1.(abort := Aborted(ToolCallLimit)), false)
      else
        var s2 := s1.(calls := s1.calls + 1, elapsedMs := s1.elapsedMs + durMs);
        CheckAbort(lim, s2)
    case Sleep(ms) =>
      var (s1, ok1) := CheckAbort(lim, s);
      if !ok1 then
        (s1, false)
      else if ms > lim.maxSleepMs then
        (s1.(abort := Aborted(SleepLimit)), false)
      else if s1.elapsedMs + ms > lim.maxRuntimeMs then
        (s1.(abort := Aborted(RuntimeLimit)), false)
      else
        var s2 := s1.(elapsedMs := s1.elapsedMs + ms, sleepMs := s1.sleepMs + ms);
        CheckAbort(lim, s2)
  }

  function Run(lim: Limits, s: State, ops: seq<Op>): State
    decreases |ops|
  {
    if |ops| == 0 then
      s
    else
      var (s1, _) := Step(lim, s, ops[0]);
      Run(lim, s1, ops[1..])
  }

  function Outcomes(lim: Limits, s: State, ops: seq<Op>): seq<bool>
    decreases |ops|
    ensures |Outcomes(lim, s, ops)| == |ops|
  {
    if |ops| == 0 then
      []
    else
      var (s1, ok) := Step(lim, s, ops[0]);
      [ok] + Outcomes(lim, s1, ops[1..])
  }

  // -------------------------------------------------------------------------
  // Invariant and proofs
  // -------------------------------------------------------------------------

  predicate Inv(lim: Limits, s: State) {
    s.calls <= lim.maxCalls &&
    s.sleepMs <= s.elapsedMs &&
    s.sleepMs <= lim.maxRuntimeMs
  }

  lemma InitSatisfiesInv(lim: Limits)
    requires ValidLimits(lim)
    ensures Inv(lim, Init)
  {
  }

  lemma StepPreservesInv(lim: Limits, s: State, op: Op)
    requires ValidLimits(lim)
    requires Inv(lim, s)
    ensures Inv(lim, Step(lim, s, op).0)
  {
  }

  lemma RunPreservesInv(lim: Limits, s: State, ops: seq<Op>)
    requires ValidLimits(lim)
    requires Inv(lim, s)
    ensures Inv(lim, Run(lim, s, ops))
    decreases |ops|
  {
    if |ops| > 0 {
      var (s1, _) := Step(lim, s, ops[0]);
      StepPreservesInv(lim, s, ops[0]);
      RunPreservesInv(lim, s1, ops[1..]);
    }
  }

  // (P5a) The number of tool calls that start never exceeds maxCalls.
  lemma P5a_CallsBounded(lim: Limits, ops: seq<Op>)
    requires ValidLimits(lim)
    ensures Run(lim, Init, ops).calls <= lim.maxCalls
  {
    InitSatisfiesInv(lim);
    RunPreservesInv(lim, Init, ops);
  }

  // (P5b) Total slept time never exceeds maxRuntimeMs.
  lemma P5b_TotalSleepBounded(lim: Limits, ops: seq<Op>)
    requires ValidLimits(lim)
    ensures Run(lim, Init, ops).sleepMs <= lim.maxRuntimeMs
  {
    InitSatisfiesInv(lim);
    RunPreservesInv(lim, Init, ops);
  }

  // (P5b) Each succeeded Sleep never exceeds maxSleepMs.
  lemma P5b_SingleSleepBounded(lim: Limits, s: State, ms: nat)
    requires ValidLimits(lim)
    requires Step(lim, s, Sleep(ms)).1
    ensures ms <= lim.maxSleepMs
  {
  }

  // (P5b) Sequence form: every succeeded Sleep in a trace had ms <= maxSleepMs.
  lemma P5b_AllSucceededSleepsBounded(lim: Limits, s: State, ops: seq<Op>)
    requires ValidLimits(lim)
    ensures forall i :: 0 <= i < |ops| && ops[i].Sleep? && Outcomes(lim, s, ops)[i] ==> ops[i].ms <= lim.maxSleepMs
    decreases |ops|
  {
    if |ops| > 0 {
      var (s1, ok) := Step(lim, s, ops[0]);
      if ops[0].Sleep? && ok {
        P5b_SingleSleepBounded(lim, s, ops[0].ms);
      }
      P5b_AllSucceededSleepsBounded(lim, s1, ops[1..]);
      assert forall i :: 1 <= i < |ops| ==>
        ops[i] == ops[1..][i - 1] &&
        Outcomes(lim, s, ops)[i] == Outcomes(lim, s1, ops[1..])[i - 1];
    }
  }

  // (P5c) Once aborted, any program operation (Call or Sleep) fails with the
  // same first error code and leaves the state completely unchanged.
  lemma P5c_StepAbortedProgramOp(lim: Limits, s: State, op: Op)
    requires s.abort.Aborted?
    requires !op.Tick?
    ensures Step(lim, s, op) == (s, false)
  {
  }

  // (P5c) Once aborted, even across Tick, the latched error code and counters
  // (calls, sleepMs) never change.
  lemma P5c_StepAbortedPreservesCode(lim: Limits, s: State, op: Op)
    requires s.abort.Aborted?
    ensures Step(lim, s, op).0.abort == s.abort
    ensures Step(lim, s, op).0.calls == s.calls
    ensures Step(lim, s, op).0.sleepMs == s.sleepMs
  {
  }

  // (P5c) Over any subsequent op sequence after abort, the latched code, calls,
  // and sleepMs remain unchanged and every Call/Sleep fails.
  lemma P5c_RunAbortedSticky(lim: Limits, s: State, ops: seq<Op>)
    requires s.abort.Aborted?
    ensures Run(lim, s, ops).abort == s.abort
    ensures Run(lim, s, ops).calls == s.calls
    ensures Run(lim, s, ops).sleepMs == s.sleepMs
    ensures forall i :: 0 <= i < |ops| && !ops[i].Tick? ==> !Outcomes(lim, s, ops)[i]
    decreases |ops|
  {
    if |ops| > 0 {
      var (s1, _) := Step(lim, s, ops[0]);
      P5c_StepAbortedPreservesCode(lim, s, ops[0]);
      if !ops[0].Tick? {
        P5c_StepAbortedProgramOp(lim, s, ops[0]);
      }
      P5c_RunAbortedSticky(lim, s1, ops[1..]);
      assert forall i :: 1 <= i < |ops| ==>
        ops[i] == ops[1..][i - 1] &&
        Outcomes(lim, s, ops)[i] == Outcomes(lim, s1, ops[1..])[i - 1];
    }
  }

  // -------------------------------------------------------------------------
  // Non-vacuity witnesses
  // -------------------------------------------------------------------------

  // Hits ToolCallLimit exactly at the (maxCalls + 1)-th call with maxCalls = 3.
  lemma Witness_P5a_ToolCallLimit()
  {
    var lim := Limits(3, 500, 2000);
    assert ValidLimits(lim);
    var ops := [Call(100), Call(100), Call(100), Call(100)];
    var s1 := State(1, 0, 100, NoAbort);
    var s2 := State(2, 0, 200, NoAbort);
    var s3 := State(3, 0, 300, NoAbort);
    var s4 := State(3, 0, 300, Aborted(ToolCallLimit));
    assert Step(lim, Init, Call(100)) == (s1, true);
    assert Step(lim, s1, Call(100)) == (s2, true);
    assert Step(lim, s2, Call(100)) == (s3, true);
    assert Step(lim, s3, Call(100)) == (s4, false);
    assert ops[1..] == [Call(100), Call(100), Call(100)];
    assert ops[1..][1..] == [Call(100), Call(100)];
    assert ops[1..][1..][1..] == [Call(100)];
    assert ops[1..][1..][1..][1..] == [];
    assert Run(lim, s3, [Call(100)]) == s4;
    assert Run(lim, s2, [Call(100), Call(100)]) == s4;
    assert Run(lim, s1, [Call(100), Call(100), Call(100)]) == s4;
    assert Run(lim, Init, ops) == s4;
    assert Outcomes(lim, s3, [Call(100)]) == [false];
    assert Outcomes(lim, s2, [Call(100), Call(100)]) == [true, false];
    assert Outcomes(lim, s1, [Call(100), Call(100), Call(100)]) == [true, true, false];
    assert Outcomes(lim, Init, ops) == [true, true, true, false];
  }

  // Hits SleepLimit on a single sleep exceeding maxSleepMs.
  lemma Witness_P5b_SleepLimit()
  {
    var lim := Limits(3, 500, 2000);
    assert ValidLimits(lim);
    var ops := [Sleep(300), Sleep(600)];
    var s1 := State(0, 300, 300, NoAbort);
    var s2 := State(0, 300, 300, Aborted(SleepLimit));
    assert Step(lim, Init, Sleep(300)) == (s1, true);
    assert Step(lim, s1, Sleep(600)) == (s2, false);
    assert ops[1..] == [Sleep(600)];
    assert ops[1..][1..] == [];
    assert Run(lim, s1, [Sleep(600)]) == s2;
    assert Run(lim, Init, ops) == s2;
    assert Outcomes(lim, s1, [Sleep(600)]) == [false];
    assert Outcomes(lim, Init, ops) == [true, false];
  }

  // Reaches RuntimeLimit through Sleep (each sleep <= maxSleepMs, total > maxRuntimeMs).
  lemma Witness_P5b_RuntimeLimitViaSleep()
  {
    var lim := Limits(3, 500, 1000);
    assert ValidLimits(lim);
    var ops := [Sleep(400), Sleep(400), Sleep(300)];
    var s1 := State(0, 400, 400, NoAbort);
    var s2 := State(0, 800, 800, NoAbort);
    var s3 := State(0, 800, 800, Aborted(RuntimeLimit));
    assert Step(lim, Init, Sleep(400)) == (s1, true);
    assert Step(lim, s1, Sleep(400)) == (s2, true);
    assert Step(lim, s2, Sleep(300)) == (s3, false);
    assert ops[1..] == [Sleep(400), Sleep(300)];
    assert ops[1..][1..] == [Sleep(300)];
    assert ops[1..][1..][1..] == [];
    assert Run(lim, s2, [Sleep(300)]) == s3;
    assert Run(lim, s1, [Sleep(400), Sleep(300)]) == s3;
    assert Run(lim, Init, ops) == s3;
    assert Outcomes(lim, s2, [Sleep(300)]) == [false];
    assert Outcomes(lim, s1, [Sleep(400), Sleep(300)]) == [true, false];
    assert Outcomes(lim, Init, ops) == [true, true, false];
  }

  // All ops succeed with sleepMs == maxRuntimeMs (tight bound).
  lemma Witness_P5b_TightSleepBound()
  {
    var lim := Limits(3, 500, 1000);
    assert ValidLimits(lim);
    var ops := [Sleep(500), Sleep(500)];
    var s1 := State(0, 500, 500, NoAbort);
    var s2 := State(0, 1000, 1000, NoAbort);
    assert Step(lim, Init, Sleep(500)) == (s1, true);
    assert Step(lim, s1, Sleep(500)) == (s2, true);
    assert ops[1..] == [Sleep(500)];
    assert ops[1..][1..] == [];
    assert Run(lim, s1, [Sleep(500)]) == s2;
    assert Run(lim, Init, ops) == s2;
    assert Run(lim, Init, ops).sleepMs == lim.maxRuntimeMs;
    assert Outcomes(lim, s1, [Sleep(500)]) == [true];
    assert Outcomes(lim, Init, ops) == [true, true];
  }

  // Once ToolCallLimit latches, subsequent Sleep/Call ops fail with the same
  // ToolCallLimit code and change nothing.
  lemma Witness_P5c_StickyAbort()
  {
    var lim := Limits(1, 500, 1000);
    assert ValidLimits(lim);
    var ops := [Call(100), Call(100), Sleep(999), Call(0)];
    var s1 := State(1, 0, 100, NoAbort);
    var s2 := State(1, 0, 100, Aborted(ToolCallLimit));
    assert Step(lim, Init, Call(100)) == (s1, true);
    assert Step(lim, s1, Call(100)) == (s2, false);
    assert Step(lim, s2, Sleep(999)) == (s2, false);
    assert Step(lim, s2, Call(0)) == (s2, false);
    assert ops[1..] == [Call(100), Sleep(999), Call(0)];
    assert ops[1..][1..] == [Sleep(999), Call(0)];
    assert ops[1..][1..][1..] == [Call(0)];
    assert ops[1..][1..][1..][1..] == [];
    assert Run(lim, s2, [Call(0)]) == s2;
    assert Run(lim, s2, [Sleep(999), Call(0)]) == s2;
    assert Run(lim, s1, [Call(100), Sleep(999), Call(0)]) == s2;
    assert Run(lim, Init, ops) == s2;
    assert Outcomes(lim, s2, [Call(0)]) == [false];
    assert Outcomes(lim, s2, [Sleep(999), Call(0)]) == [false, false];
    assert Outcomes(lim, s1, [Call(100), Sleep(999), Call(0)]) == [false, false, false];
    assert Outcomes(lim, Init, ops) == [true, false, false, false];
  }

  // -------------------------------------------------------------------------
  // JSON test vector generation
  // -------------------------------------------------------------------------

  function LimitsToJson(lim: Limits): string {
    J.Obj([
      J.Field("max_calls", J.NatToString(lim.maxCalls)),
      J.Field("max_sleep_ms", J.NatToString(lim.maxSleepMs)),
      J.Field("max_runtime_ms", J.NatToString(lim.maxRuntimeMs))
    ])
  }

  function OpToJson(op: Op): string {
    match op
    case Call(durMs) =>
      J.Obj([
        J.Field("op", J.Quote("call")),
        J.Field("dur_ms", J.NatToString(durMs))
      ])
    case Sleep(ms) =>
      J.Obj([
        J.Field("op", J.Quote("sleep")),
        J.Field("ms", J.NatToString(ms))
      ])
    case Tick(ms) =>
      J.Obj([
        J.Field("op", J.Quote("tick")),
        J.Field("ms", J.NatToString(ms))
      ])
  }

  function OpsToJson(ops: seq<Op>): string {
    J.Arr(seq(|ops|, i requires 0 <= i < |ops| => OpToJson(ops[i])))
  }

  function BoolsToJson(bs: seq<bool>): string {
    J.Arr(seq(|bs|, i requires 0 <= i < |bs| => J.Bool(bs[i])))
  }

  function AbortToJson(a: Abort): string {
    match a
    case NoAbort => J.Null()
    case Aborted(ToolCallLimit) => J.Quote("tool_call_limit")
    case Aborted(SleepLimit) => J.Quote("sleep_limit")
    case Aborted(RuntimeLimit) => J.Quote("runtime_limit")
  }

  function MakeVector(id: string, lim: Limits, ops: seq<Op>): string
  {
    var finalState := Run(lim, Init, ops);
    var outs := Outcomes(lim, Init, ops);
    var inp := J.Obj([
      J.Field("limits", LimitsToJson(lim)),
      J.Field("ops", OpsToJson(ops))
    ]);
    var exp := J.Obj([
      J.Field("outcomes", BoolsToJson(outs)),
      J.Field("abort", AbortToJson(finalState.abort)),
      J.Field("calls", J.NatToString(finalState.calls)),
      J.Field("sleep_ms", J.NatToString(finalState.sleepMs))
    ]);
    J.Obj([
      J.Field("kind", J.Quote("sandbox_budget")),
      J.Field("id", J.Quote(id)),
      J.Field("input", inp),
      J.Field("expected", exp)
    ])
  }

  // Exhaustive op alphabet (size 6).
  function Alphabet(): seq<Op> {
    [Call(0), Call(400), Sleep(0), Sleep(300), Sleep(700), Tick(500)]
  }

  function DecodeOps(len: nat, code: nat): seq<Op>
    decreases len
  {
    if len == 0 then
      []
    else
      [Alphabet()[code % 6]] + DecodeOps(len - 1, code / 6)
  }

  function ExId(tag: string, len: nat, idx: nat): string {
    tag + "_L" + J.NatToString(len) + "_" + J.NatToString(idx)
  }

  function ExhaustiveForLen(lim: Limits, tag: string, len: nat, count: nat): seq<string>
  {
    seq(count, i requires 0 <= i < count =>
      MakeVector(ExId(tag, len, i), lim, DecodeOps(len, i)))
  }

  // All op sequences of length <= 3 over Alphabet() (1 + 6 + 36 + 216 = 259).
  function ExhaustiveForLimits(lim: Limits, tag: string): seq<string>
  {
    ExhaustiveForLen(lim, tag, 0, 1) +
    ExhaustiveForLen(lim, tag, 1, 6) +
    ExhaustiveForLen(lim, tag, 2, 36) +
    ExhaustiveForLen(lim, tag, 3, 216)
  }

  // Deterministic 16-bit LCG for pseudo-random longer sequences (length 8..12).
  function LcgNext(seed: nat): nat {
    (25173 * seed + 13849) % 65536
  }

  function RandOp(seed: nat): (Op, nat) {
    var r1 := LcgNext(seed);
    var r2 := LcgNext(r1);
    var kind := r1 % 3;
    if kind == 0 then
      (Call((r2 % 11) * 100), r2)
    else if kind == 1 then
      (Sleep((r2 % 8) * 100), r2)
    else
      (Tick((r2 % 6) * 100), r2)
  }

  function RandOps(len: nat, seed: nat): (seq<Op>, nat)
    decreases len
  {
    if len == 0 then
      ([], seed)
    else
      var (op, s1) := RandOp(seed);
      var (rest, s2) := RandOps(len - 1, s1);
      ([op] + rest, s2)
  }

  function RandVectorsAux(count: nat, idx: nat, seed: nat, lim: Limits): seq<string>
    decreases count
  {
    if count == 0 then
      []
    else
      var s0 := LcgNext(seed);
      var len := 8 + (s0 % 5);
      var (ops, s1) := RandOps(len, s0);
      var id := J.Id("rand_", idx);
      [MakeVector(id, lim, ops)] + RandVectorsAux(count - 1, idx + 1, s1, lim)
  }

  function Vectors(): seq<string> {
    ExhaustiveForLimits(Limits(2, 500, 1000), "ex0") +
    ExhaustiveForLimits(Limits(0, 1000, 1000), "ex1") +
    RandVectorsAux(60, 0, 12345, Limits(3, 500, 2000))
  }
}
