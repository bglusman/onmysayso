// Formal single-step guard model for PolicyDispatcher delegation bounds, cycle
// prevention, and fail-closed fallback invariants:
//   Python source: core-py/household/policy_engine.py
//
// Deliberately abstracted away / assumptions:
//   1. Single-step guard semantics: EvalDelegateTarget takes childResult rather
//      than recursively evaluating a policy graph.
//   2. Sticky guard enforcement: Python records a guard_tripped flag inside
//      PolicyDispatcher._make_delegate for every guard or delegate error
//      (including invalid overrides and builtin errors), so even if a script
//      catches and suppresses an exception (e.g. Lua pcall), _decide_checked
//      still fails closed to FallbackOf(current).
//   3. Direct vs. nested builtin errors: PolicyDispatcher._make_delegate wraps
//      un-overridden builtin calls with _run_builtin_propagating, and only
//      unwraps (ValueError, TypeError) when override is not None; a nested
//      _BuiltinError from model_route -> builtin -> hosted_allowed with a
//      non-(ValueError, TypeError) cause propagates out of decide().
//   4. Restrictiveness tag: P5 checks the abstract isMostRestrictive marker on
//      FallbackOf(d); concrete fallback field equality is pinned by Python
//      tests in tests/spec_vectors/test_policy_delegation.py.

include "Json.dfy"

module PolicyDelegation {
  import J = Json

  datatype Decision =
    | TurnAccess
    | HostedAllowed
    | ModelRoute
    | MemoryReads
    | MemoryVisibility
    | MemoryStart
    | MemoryKeep
    | AskFirst
    | OpenQuestion
    | UnsureWake
    | SkillChoice

  function DecisionName(d: Decision): string {
    match d
    case TurnAccess => "turn_access"
    case HostedAllowed => "hosted_allowed"
    case ModelRoute => "model_route"
    case MemoryReads => "memory_reads"
    case MemoryVisibility => "memory_visibility"
    case MemoryStart => "memory_start"
    case MemoryKeep => "memory_keep"
    case AskFirst => "ask_first"
    case OpenQuestion => "open_question"
    case UnsureWake => "unsure_wake"
    case SkillChoice => "skill_choice"
  }

  datatype Outcome =
    | Decided(valueTag: string, isMostRestrictive: bool)
    | NeedsConfirmation
    | PropagatedBuiltinError

  // Canonical fail-closed fallback per core decision (mirrors _SCHEMAS in
  // core-py/household/policy_engine.py).
  function FallbackOf(d: Decision): Outcome {
    match d
    case TurnAccess => Decided("unknown:none:child", true)
    case HostedAllowed => Decided("allowed:false", true)
    case ModelRoute => Decided("local_only:not_kept", true)
    case MemoryReads => Decided("no_private_lookup:disallow_private", true)
    case MemoryVisibility => Decided("visibility:person", true)
    case MemoryStart => Decided("storable:false:keeps_all:false", true)
    case MemoryKeep => Decided("may_log:false:zone_refuses:true", true)
    case AskFirst => Decided("mode:none", true)
    case OpenQuestion => Decided("allow:false", true)
    case UnsureWake => Decided("mode:silent", true)
    case SkillChoice => Decided("choice:ask", true)
  }

  datatype ScriptAction =
    | ReturnValid(valueTag: string, restrictive: bool)
    | ReturnNeedsConfirmation
    | ScriptTimeout
    | ScriptError
    | InvalidShape
    | CaughtGuardViolation(valueTag: string)
    | DelegateBuiltin(
        builtinAllowed: bool,
        hasOverride: bool,
        overrideInvalid: bool,
        builtinFailed: bool,
        nestedPropagated: bool,
        causeIsValueOrTypeError: bool,
        valueTag: string,
        restrictive: bool
      )
    | DelegateTarget(target: Decision, childResult: Outcome)

  function EvalDelegateTarget(
    current: Decision,
    target: Decision,
    allowed: set<Decision>,
    depth: nat,
    maxDepth: nat,
    active: set<Decision>,
    childResult: Outcome
  ): Outcome {
    if depth >= maxDepth then
      FallbackOf(current)
    else if target !in allowed then
      FallbackOf(current)
    else if target in active then
      FallbackOf(current)
    else
      childResult
  }

  function EvalScript(
    current: Decision,
    allowed: set<Decision>,
    depth: nat,
    maxDepth: nat,
    active: set<Decision>,
    action: ScriptAction
  ): Outcome {
    match action
    case ReturnValid(tag, restrictive) => Decided(tag, restrictive)
    case ReturnNeedsConfirmation => NeedsConfirmation
    case ScriptTimeout => FallbackOf(current)
    case ScriptError => FallbackOf(current)
    case InvalidShape => FallbackOf(current)
    case CaughtGuardViolation(_) => FallbackOf(current)
    case DelegateBuiltin(builtinAllowed, hasOverride, overrideInvalid, builtinFailed, nestedPropagated, causeIsValueOrTypeError, tag, restrictive) =>
      if depth >= maxDepth then
        FallbackOf(current)
      else if !builtinAllowed then
        FallbackOf(current)
      else if overrideInvalid then
        FallbackOf(current)
      else if builtinFailed then
        if !hasOverride || (nestedPropagated && !causeIsValueOrTypeError) then
          PropagatedBuiltinError
        else
          FallbackOf(current)
      else
        Decided(tag, restrictive)
    case DelegateTarget(target, childResult) =>
      EvalDelegateTarget(current, target, allowed, depth, maxDepth, active, childResult)
  }

  // P1: Delegation at or beyond maxDepth fails closed to FallbackOf(current).
  lemma P1_DepthBounded(
    current: Decision,
    target: Decision,
    allowed: set<Decision>,
    depth: nat,
    maxDepth: nat,
    active: set<Decision>,
    childResult: Outcome
  )
    requires depth >= maxDepth
    ensures EvalDelegateTarget(current, target, allowed, depth, maxDepth, active, childResult) == FallbackOf(current)
  {}

  // P2: Delegating to an undeclared target fails closed to FallbackOf(current).
  lemma P2_NoUndeclaredDelegate(
    current: Decision,
    target: Decision,
    allowed: set<Decision>,
    depth: nat,
    maxDepth: nat,
    active: set<Decision>,
    childResult: Outcome
  )
    requires target !in allowed
    ensures EvalDelegateTarget(current, target, allowed, depth, maxDepth, active, childResult) == FallbackOf(current)
  {}

  // P3: Delegating to an active target (runtime cycle) fails closed to FallbackOf(current).
  lemma P3_NoRuntimeCycle(
    current: Decision,
    target: Decision,
    allowed: set<Decision>,
    depth: nat,
    maxDepth: nat,
    active: set<Decision>,
    childResult: Outcome
  )
    requires target in active
    ensures EvalDelegateTarget(current, target, allowed, depth, maxDepth, active, childResult) == FallbackOf(current)
  {}

  // P4: Timeout, script error, invalid shape, or caught guard violation yields the exact fallback.
  lemma P4_ScriptErrorOrTimeoutFailsClosed(
    current: Decision,
    allowed: set<Decision>,
    depth: nat,
    maxDepth: nat,
    active: set<Decision>,
    action: ScriptAction
  )
    requires action.ScriptTimeout? || action.ScriptError? || action.InvalidShape? || action.CaughtGuardViolation?
    ensures EvalScript(current, allowed, depth, maxDepth, active, action) == FallbackOf(current)
  {}

  // P5: Every core decision's fallback carries the most-restrictive marker bit.
  lemma P5_FallbackIsMostRestrictive(d: Decision)
    ensures FallbackOf(d).Decided? && FallbackOf(d).isMostRestrictive
  {}

  // P6: Depth guard runs first; undeclared builtin, invalid overrides, direct
  // overridden builtin errors, and nested ValueError/TypeError with override
  // fail closed; un-overridden errors and nested non-(ValueError, TypeError)
  // _BuiltinError propagate.
  lemma P6_BuiltinErrorPropagation(
    current: Decision,
    allowed: set<Decision>,
    depth: nat,
    maxDepth: nat,
    active: set<Decision>,
    tag: string,
    restrictive: bool
  )
    requires depth < maxDepth
    ensures EvalScript(current, allowed, maxDepth, maxDepth, active, DelegateBuiltin(true, false, false, true, false, false, tag, restrictive)) == FallbackOf(current)
    ensures EvalScript(current, allowed, depth, maxDepth, active, DelegateBuiltin(false, false, false, true, false, false, tag, restrictive)) == FallbackOf(current)
    ensures EvalScript(current, allowed, depth, maxDepth, active, DelegateBuiltin(true, false, false, true, false, false, tag, restrictive)) == PropagatedBuiltinError
    ensures EvalScript(current, allowed, depth, maxDepth, active, DelegateBuiltin(true, true, false, true, false, false, tag, restrictive)) == FallbackOf(current)
    ensures EvalScript(current, allowed, depth, maxDepth, active, DelegateBuiltin(true, true, false, true, true, false, tag, restrictive)) == PropagatedBuiltinError
    ensures EvalScript(current, allowed, depth, maxDepth, active, DelegateBuiltin(true, true, false, true, true, true, tag, restrictive)) == FallbackOf(current)
    ensures EvalScript(current, allowed, depth, maxDepth, active, DelegateBuiltin(true, true, true, false, false, false, tag, restrictive)) == FallbackOf(current)
  {}

  // Non-vacuity witnesses (matches spec/README.md convention).
  lemma Witness_PolicyDelegation()
    ensures EvalDelegateTarget(HostedAllowed, OpenQuestion, {OpenQuestion}, 0, 0, {HostedAllowed}, Decided("ok", false)) == FallbackOf(HostedAllowed)
    ensures EvalDelegateTarget(HostedAllowed, TurnAccess, {}, 0, 1, {HostedAllowed}, Decided("ok", false)) == FallbackOf(HostedAllowed)
    ensures EvalDelegateTarget(HostedAllowed, HostedAllowed, {HostedAllowed}, 0, 1, {HostedAllowed}, Decided("ok", false)) == FallbackOf(HostedAllowed)
    ensures FallbackOf(HostedAllowed).Decided? && FallbackOf(HostedAllowed).isMostRestrictive
    ensures EvalScript(HostedAllowed, {}, 0, 0, {HostedAllowed}, DelegateBuiltin(true, false, false, true, false, false, "allowed:true", false)) == FallbackOf(HostedAllowed)
    ensures EvalScript(ModelRoute, {}, 0, 1, {ModelRoute}, DelegateBuiltin(true, true, false, true, true, false, "local_only:not_kept", true)) == PropagatedBuiltinError
    ensures EvalScript(ModelRoute, {}, 0, 1, {ModelRoute}, DelegateBuiltin(true, true, false, true, true, true, "local_only:not_kept", true)) == FallbackOf(ModelRoute)
    ensures EvalScript(HostedAllowed, {}, 0, 1, {HostedAllowed}, CaughtGuardViolation("allowed:true")) == FallbackOf(HostedAllowed)
  {}

  function OutcomeTag(o: Outcome): string {
    match o
    case Decided(tag, _) => tag
    case NeedsConfirmation => "needs_confirmation"
    case PropagatedBuiltinError => "builtin_error"
  }

  function Vec(
    id: string,
    d: Decision,
    caseName: string,
    allowed: set<Decision>,
    depth: nat,
    maxDepth: nat,
    active: set<Decision>,
    action: ScriptAction
  ): string {
    J.Obj([
      J.Field("kind", J.Quote("policy_delegation")),
      J.Field("id", J.Quote(id)),
      J.Field("input", J.Obj([
        J.Field("decision", J.Quote(DecisionName(d))),
        J.Field("case", J.Quote(caseName))
      ])),
      J.Field("expected", J.Obj([
        J.Field("outcome", J.Quote(OutcomeTag(EvalScript(d, allowed, depth, maxDepth, active, action))))
      ]))
    ])
  }

  function Vectors(): seq<string> {
    var ok := Decided("allowed:true", false);
    [
      Vec("pd-01-turn-access-timeout", TurnAccess, "timeout", {}, 0, 1, {TurnAccess}, ScriptTimeout),
      Vec("pd-02-hosted-timeout", HostedAllowed, "timeout", {}, 0, 1, {HostedAllowed}, ScriptTimeout),
      Vec("pd-03-model-route-error", ModelRoute, "error", {}, 0, 1, {ModelRoute}, ScriptError),
      Vec("pd-04-memory-reads-invalid", MemoryReads, "invalid_shape", {}, 0, 1, {MemoryReads}, InvalidShape),
      Vec("pd-05-memory-vis-timeout", MemoryVisibility, "timeout", {}, 0, 1, {MemoryVisibility}, ScriptTimeout),
      Vec("pd-06-memory-start-error", MemoryStart, "error", {}, 0, 1, {MemoryStart}, ScriptError),
      Vec("pd-07-memory-keep-invalid", MemoryKeep, "invalid_shape", {}, 0, 1, {MemoryKeep}, InvalidShape),
      Vec("pd-08-ask-first-timeout", AskFirst, "timeout", {}, 0, 1, {AskFirst}, ScriptTimeout),
      Vec("pd-09-open-q-error", OpenQuestion, "error", {}, 0, 1, {OpenQuestion}, ScriptError),
      Vec("pd-10-unsure-wake-invalid", UnsureWake, "invalid_shape", {}, 0, 1, {UnsureWake}, InvalidShape),
      Vec("pd-11-skill-choice-timeout", SkillChoice, "timeout", {}, 0, 1, {SkillChoice}, ScriptTimeout),
      Vec("pd-12-undeclared-delegate", HostedAllowed, "undeclared_delegate", {}, 0, 1, {HostedAllowed}, DelegateTarget(TurnAccess, ok)),
      Vec("pd-13-depth-exceeded", HostedAllowed, "depth_exceeded", {OpenQuestion}, 0, 0, {HostedAllowed}, DelegateTarget(OpenQuestion, ok)),
      Vec("pd-14-runtime-cycle", HostedAllowed, "runtime_cycle", {HostedAllowed}, 0, 1, {HostedAllowed}, DelegateTarget(HostedAllowed, ok)),
      Vec("pd-15-builtin-error-propagates", HostedAllowed, "builtin_error_no_override", {}, 0, 1, {HostedAllowed}, DelegateBuiltin(true, false, false, true, false, false, "allowed:true", false)),
      Vec("pd-16-builtin-bad-override", HostedAllowed, "builtin_bad_override", {}, 0, 1, {HostedAllowed}, DelegateBuiltin(true, true, true, false, false, false, "allowed:true", false)),
      Vec("pd-17-builtin-error-with-override", HostedAllowed, "builtin_error_with_override", {}, 0, 1, {HostedAllowed}, DelegateBuiltin(true, true, false, true, false, false, "allowed:true", false)),
      Vec("pd-18-undeclared-builtin", HostedAllowed, "undeclared_builtin", {}, 0, 1, {HostedAllowed}, DelegateBuiltin(false, false, false, true, false, false, "allowed:true", false)),
      Vec("pd-19-model-route-nested-builtin-error", ModelRoute, "model_route_nested_builtin_error", {}, 0, 1, {ModelRoute}, DelegateBuiltin(true, true, false, true, true, false, "local_only:not_kept", true)),
      Vec("pd-20-model-route-nested-value-error", ModelRoute, "model_route_nested_value_error", {}, 0, 1, {ModelRoute}, DelegateBuiltin(true, true, false, true, true, true, "local_only:not_kept", true)),
      Vec("pd-21-builtin-depth-exceeded", HostedAllowed, "builtin_depth_exceeded", {}, 0, 0, {HostedAllowed}, DelegateBuiltin(true, false, false, true, false, false, "allowed:true", false)),
      Vec("pd-22-caught-guard-violation", HostedAllowed, "caught_guard_violation", {}, 0, 1, {HostedAllowed}, CaughtGuardViolation("allowed:true"))
    ]
  }
}
