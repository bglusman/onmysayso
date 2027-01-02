"""Differential test: the checked Rust crate against the real Python permission code, on generated inputs.

    spike/dafny-rust/narrow/build.sh <dir>
    uv run --with hypothesis python spike/dafny-rust/narrow/difftest.py <dir>/sayso-policy/target/release/examples/jsonl

Rust computes ``expected`` for a random input and the vector tests' own adapters run the Python side against it. A
disagreement with a known cause (``KNOWN``) is counted and shrunk to a minimal example; any other one fails the kind.
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
for p in (ROOT / "core-py", ROOT / "core-py" / "tests", ROOT / "tests" / "spec_vectors"):
    sys.path.insert(0, str(p))

import pytest  # noqa: E402
import spec_adapter as sa  # noqa: E402
import test_gateway_spec_vectors as tg  # noqa: E402
import test_policy_delegation as td  # noqa: E402
import test_reauth_vectors as tr  # noqa: E402
import test_room_policy_vectors as trp  # noqa: E402
import test_sandbox_budget as tsb  # noqa: E402
import test_spec_vectors as tv  # noqa: E402
import test_zone_read as tzr  # noqa: E402
import test_zone_route as tzo  # noqa: E402
from household.config import AttestedAccount, GatewayConfig  # noqa: E402
from household.gateway import GatewayRegistry  # noqa: E402
from household.policy_engine import PolicyDispatcher, PolicyLimits, PolicySpec, PolicyTimeoutError  # noqa: E402
from household import policy_engine  # noqa: E402
from hypothesis import HealthCheck, Phase, find, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402
from onmysayso_memory import zones  # noqa: E402
from onmysayso_programs import runner, types  # noqa: E402
from onmysayso_voice.speakerid.access import IdentityConfig, IdentityMode, DeviceProfile, UnknownVoice, resolve_access  # noqa: E402
from onmysayso_voice.speakerid.policy import Decision, Evidence, Policy, Role, Tier, WindowEvidence  # noqa: E402

EXAMPLES = int(__import__("os").environ.get("DIFF_EXAMPLES", "3000"))


class Rust:
    def __init__(self, binary: str) -> None:
        self.p = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def __call__(self, kind: str, input: dict[str, Any]) -> dict[str, Any]:
        assert self.p.stdin and self.p.stdout
        self.p.stdin.write(json.dumps({"kind": kind, "input": input}) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())


# --------------------------------------------------------------------------------------------- strategies
flag = st.booleans()
PROFILE = st.sampled_from(["adult", "teen", "household", "guest", "child", "unknown"])
CAP = st.sampled_from([c.name for c in sa.Cap if c.name not in (None, "NONE")])
GRANT = st.one_of(st.just("all_but_high_harm"), st.just("all"), st.lists(CAP, max_size=8))
MODE = st.sampled_from(["normal", "private", "off_the_record"])
LIMIT = st.sampled_from([None, "teen", "restricted"])
NAME = st.text(st.characters(codec="utf-8", exclude_categories=("Cc", "Cs")), min_size=1, max_size=8).filter(lambda s: s.strip())
SPELLING = st.builds(
    lambda a, w, b, case: a + case(w) + b,
    st.text(" \t\n\r\xa0\u2003", max_size=2), st.sampled_from(["adult", "teen", "household", "guest", "child", "unknown", "adlt", ""]),
    st.text(" \t\n\r\xa0\u2003", max_size=2), st.sampled_from([str, str.upper, str.title]),
)
CEILING = st.one_of(PROFILE, SPELLING, st.text(max_size=10).filter(lambda s: "\x00" not in s))
MILLI = st.integers(0, 1000)
SCORE = st.none() | MILLI

turn = st.fixed_dictionaries({"ceiling": CEILING, "user": st.none() | NAME, "mode": MODE, "guest_hint": flag,
                              "limit": LIMIT, "context_private": flag, "prefer_hosted": flag})
account = st.fixed_dictionaries({"person": NAME, "ceiling": PROFILE, "caps": st.none() | GRANT})
gateway = st.one_of(
    st.fixed_dictionaries({"attested_adult_caps": GRANT, "slot": st.just("none"), "account": st.none(), "mode": MODE,
                           "guest_hint": flag, "limit": LIMIT, "context_private": flag, "prefer_hosted": flag}),
    st.fixed_dictionaries({"attested_adult_caps": GRANT, "slot": st.sampled_from(["none", "identified", "demoted"]),
                           "account": account, "mode": MODE, "guest_hint": flag, "limit": LIMIT,
                           "context_private": flag, "prefer_hosted": flag}),
)
attested = st.fixed_dictionaries({"attested_adult_caps": GRANT, "account_ceiling": PROFILE, "account_caps": st.none() | GRANT})
home = st.fixed_dictionaries({"ceiling": CEILING, "user": st.none() | NAME, "guest_hint": flag,
                              "about": st.sampled_from(["device", "person", "person_sensor", "lock"])})
reauth = st.fixed_dictionaries({"method": st.sampled_from(["account", "voice", "both"]), "score_milli": SCORE,
                                "minimum_milli": MILLI, "demote_milli": MILLI})
reauth_generation = st.fixed_dictionaries({"generation": st.sampled_from([0, 1, 2, 7]), "method": st.sampled_from(["account", "voice", "both"]),
                                           "score_milli": SCORE, "minimum_milli": MILLI, "demote_milli": MILLI})


@st.composite
def demotion(draw: Any) -> dict[str, Any]:
    below = draw(st.sampled_from([0, 1, 150, 500, 1000]) | MILLI)
    after = draw(st.integers(1, 4) | st.sampled_from([31, 32, 33, 40]))
    hard = draw(st.none() | MILLI)
    minimum = draw(st.sampled_from([0, 150, 600]) | MILLI)
    near = st.sampled_from([s for t in (below, minimum, hard or 0) for s in (t - 1, t, t + 1) if 0 <= s <= 1000])
    score = st.none() | near | MILLI
    turn_ev = st.fixed_dictionaries({"ev": st.just("turn"), "score": score, "mixed": flag})
    ev = st.one_of(
        st.fixed_dictionaries({"ev": st.just("identify"), "score": score}),
        turn_ev,
        st.fixed_dictionaries({"ev": st.just("check"), "turn": st.integers(0, 45), "score": score, "mixed": flag}),
    )
    events = draw(st.lists(ev, max_size=12))
    if draw(flag):  # a long run, so the 32-turn window is reached
        filler = draw(turn_ev)
        events = events[:6] + [filler] * draw(st.integers(28, 40)) + events[6:]
    return {"config": {"demote_below": below, "demote_after_consecutive": after, "demote_hard_below": hard,
                       "identify_min_score": minimum}, "events": events}


facts = st.fixed_dictionaries({"adult_pure": flag, "standing": PROFILE, "owner_absent": flag, "other_adult": flag,
                               "non_adult": st.sampled_from([None, "child", "teen"])}).filter(
    lambda f: f["adult_pure"] or not f["other_adult"])
voice = st.fixed_dictionaries({
    "mode": st.sampled_from(["off", "learn", "enforce"]), "device_profile": st.sampled_from(["personal", "shared", "child"]),
    "degrade_on_non_adult": flag, "degrade_on_non_owner": flag, "raise_on_adult_match": flag,
    "unknown_voice": st.sampled_from(["restrict", "device_default"]), "facts": facts})


@st.composite
def zone_route(draw: Any) -> dict[str, Any]:
    zs = [{"id": i, "wildcard": draw(flag), "reader_count": draw(st.integers(0, 3))} for i in range(draw(st.integers(1, 4)))]
    zid = st.integers(0, len(zs) - 1)
    rules = []
    for _ in range(draw(st.integers(0, 5))):
        # A time window alone is its own kind of rule in the model; on other rules the window is part of the hit flag.
        pure = draw(st.integers(0, 4)) == 0
        has = {k: False if pure else draw(flag) for k in ("phrase", "exit", "account", "device", "room")}
        rules.append({"zone": draw(zid), "ttl_min": draw(st.integers(1, 10)), **has, "window_only": pure or not any(has.values())})
    hit = st.fixed_dictionaries({k: flag for k in ("phrase", "exit", "account", "device", "room", "window_only")})
    t = st.fixed_dictionaries({"session": st.integers(0, 2), "now_min": st.integers(0, 40), "has_utterance": flag,
                               "hits": st.lists(hit, min_size=len(rules), max_size=len(rules))})
    return {"config": {"default_zone": draw(zid), "zones": zs, "rules": rules}, "turns": draw(st.lists(t, min_size=1, max_size=7))}


@st.composite
def zone_read(draw: Any) -> dict[str, Any]:
    ids = [0, *draw(st.lists(st.integers(1, 5), unique=True, max_size=3))]
    people = st.lists(st.integers(0, 5), max_size=4)
    zs = [{"id": i, "wildcard": draw(flag), "readers": draw(people)} for i in ids]
    events, n = [], 0
    for i in draw(st.lists(st.sampled_from(ids), unique=True)):
        count = draw(st.integers(0, 3))
        events.append({"zone": i, "ids": list(range(n, n + count))})
        n += count
    return {"zones": zs, "roster": draw(people), "events": events, "routed": draw(st.sampled_from(ids)),
            "person": draw(st.none() | st.integers(0, 6))}


MS = st.integers(0, 12).map(lambda n: n * 100) | st.integers(0, 1200)
sandbox = st.fixed_dictionaries({
    "limits": st.fixed_dictionaries({"max_calls": st.integers(0, 4), "max_sleep_ms": MS.filter(bool), "max_runtime_ms": MS.filter(bool)}),
    "ops": st.lists(st.one_of(st.fixed_dictionaries({"op": st.just("call"), "dur_ms": MS}),
                              st.fixed_dictionaries({"op": st.just("sleep"), "ms": MS}),
                              st.fixed_dictionaries({"op": st.just("tick"), "ms": MS})), max_size=8)})

DECISIONS = list(td.SAMPLE_FACTS)


@st.composite
def delegation(draw: Any) -> dict[str, Any]:
    chain = draw(st.lists(st.sampled_from(DECISIONS), min_size=1, max_size=3, unique=True))
    current, depth = chain[-1], len(chain) - 1
    do = draw(st.sampled_from(["return", "needs_confirmation", "timeout", "error", "invalid_shape", "caught_guard", "builtin", "target"]))
    action: dict[str, Any] = {"do": do}
    if do == "builtin":
        a = {k: draw(flag) for k in ("has_override", "override_invalid", "builtin_failed", "nested", "value_error")}
        a["override_invalid"] &= a["has_override"]
        a["nested"] &= current == "model_route" and a["builtin_failed"] and "hosted_allowed" not in chain
        action |= a | {"builtin_allowed": draw(flag)}
    if do == "target":
        action["target"] = draw(st.sampled_from(DECISIONS))
    return {"current": current, "allowed": draw(st.lists(st.sampled_from(DECISIONS), unique=True, max_size=4)), "depth": depth,
            "max_depth": draw(st.integers(depth, 3)), "active": chain, "action": action}


# --------------------------------------------------------------------------------------------- the Python side
def _vec(input: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    return {"id": "diff", "input": input, "expected": expected}


def py_vector_test(fn: Any, patch: bool = False, tmp: bool = False) -> Any:
    def run(input: dict[str, Any], expected: dict[str, Any]) -> None:
        with pytest.MonkeyPatch.context() as mp, tempfile.TemporaryDirectory() as d:
            args: list[Any] = [_vec(input, expected)]
            if patch:
                args.append(mp)
            if tmp:
                args.append(Path(d))
            fn(*args)
    return run


def py_voice(input: dict[str, Any], expected: dict[str, Any], variant: dict[str, Any]) -> None:
    """The same facts, realised as many different voice results."""
    f = input["facts"]
    roles = {"Olive": Role.ADULT, "Adam": Role.ADULT, "Kid": Role.CHILD, "Teen1": Role.TEEN, "Kid2": Role.CHILD}
    label = ("Adam" if f["other_adult"] else "Olive") if f["adult_pure"] else None
    plausible = [label] if label else []
    plausible += variant["extra_adults"]
    tier = Tier.ADULT if f["adult_pure"] else Tier.RESTRICTED
    if f["non_adult"] == "child":
        plausible += ["Kid"] + (["Teen1"] if variant["both"] else []) + (["Kid2"] if variant["two"] else [])
    elif f["non_adult"] == "teen":
        plausible.append("Teen1")
        tier = tier if f["adult_pure"] else Tier.TEEN
    if not f["adult_pure"] and variant["impure_label"] and plausible:
        label = plausible[0]
    plausible = variant["shuffle"](plausible)
    windows = [WindowEvidence(scores=(("Olive", 0.0),), rms=0.1, seconds=2.0, snr_db=0.0)] * variant["noisy"]
    if f["owner_absent"]:
        windows.append(WindowEvidence(scores=(("Olive", 0.0),), rms=0.1, seconds=2.0, snr_db=30.0))
    d: Decision | None = Decision(label, tier, 0.9, 0.5, "ok", tuple(plausible), Evidence(tuple(windows), f["adult_pure"]))
    if variant["no_evidence"] and not (f["adult_pure"] or f["owner_absent"] or f["non_adult"]):
        d = None
    owner = "Olive" if variant["owner"] or f["owner_absent"] or f["other_adult"] else None
    cfg = IdentityConfig(mode=IdentityMode(input["mode"]), device_profile=DeviceProfile(input["device_profile"]),
                         degrade_on_non_adult=input["degrade_on_non_adult"], degrade_on_non_owner=input["degrade_on_non_owner"],
                         raise_on_adult_match=input["raise_on_adult_match"], unknown_voice=UnknownVoice(input["unknown_voice"]),
                         owner=owner, standing={"Adam": f["standing"], "Olive": f["standing"]})
    a = resolve_access(cfg, d, roles, Policy()).applied
    got = {"profile": a.profile, "caps": sa.cap_names(a.caps), "voice": a.basis in ("voice_lower", "voice_raise")}
    assert got == expected, (got, expected)


VARIANT = st.fixed_dictionaries({
    "extra_adults": st.lists(st.sampled_from(["Olive", "Adam"]), max_size=1), "both": flag, "two": flag, "impure_label": flag,
    "noisy": st.integers(0, 2), "no_evidence": flag, "owner": flag,
    "shuffle": st.sampled_from([list, lambda x: list(reversed(x))])})


def py_zone_route(input: dict[str, Any], expected: dict[str, Any]) -> None:
    """Unlike the vector test, each rule has its own account, device and room, so any subset can hit."""
    cfgj, specs = input["config"], input["config"]["rules"]
    zmap = {tzo._name(z["id"]): zones.ZoneConfig(
        name=tzo._name(z["id"]), readers=("*",) if z["wildcard"] else tuple(f"p{k}" for k in range(z["reader_count"])))
        for z in cfgj["zones"]}
    base = zones.ZonesConfig(default_zone=tzo._name(cfgj["default_zone"]), zones=zmap, rules=())
    router = zones.ZoneRouter(base, clock=lambda: tzo.BASE)
    got = []
    for turn in input["turns"]:
        rules = []
        for r, (spec, hit) in enumerate(zip(specs, turn["hits"], strict=True)):
            pure = spec["window_only"] and not any(spec[k] for k in ("phrase", "exit", "account", "device", "room"))
            window = (tzo.ALWAYS if hit["window_only"] else tzo.NEVER) if pure else None
            rules.append(zones.RoutingRule(
                zone=tzo._name(spec["zone"]), ttl_minutes=float(spec["ttl_min"]), time_window=window,
                phrase=(f"phrase{r}",) if spec["phrase"] else (), exit_phrase=(f"leave{r}",) if spec["exit"] else (),
                # one value for the turn, which the rule lists only if it is to hit
                matrix_accounts=("@hit:example.org" if hit["account"] else "@miss:example.org",) if spec["account"] else (),
                devices=("dev" if hit["device"] else "other",) if spec["device"] else (),
                rooms=("room" if hit["room"] else "other",) if spec["room"] else ()))
        router.config = dataclasses.replace(base, rules=tuple(rules))
        words = [w for r, h in enumerate(turn["hits"]) for w, on in ((f"phrase{r}", h["phrase"]), (f"leave{r}", h["exit"])) if on]
        utterance = ("please " + " and ".join(words or ["hello"])) if turn["has_utterance"] else ""
        got.append(int(router.select(zones.TurnContext(
            device="dev", room="room", matrix_account="@hit:example.org", utterance=utterance,
            now=tzo.BASE + tzo.datetime.timedelta(minutes=turn["now_min"]),
            session_id=str(turn["session"]) if turn["session"] else ""))[1:]))
    assert got == expected["zones"], (got, expected["zones"])


def py_sandbox(input: dict[str, Any], expected: dict[str, Any]) -> None:
    """Like the vector test, but a tick moves the fake clock from a print, so it is not a sleep the runner can refuse."""
    lim, ops = input["limits"], input["ops"]
    clock = tsb._Clock()
    parts = []
    for n, op in enumerate(ops, start=1):
        if op["op"] == "call":
            parts.append(f'call("t", {{d={op["dur_ms"]}}}) print({n})')
        elif op["op"] == "sleep":
            parts.append(f"sleep({op['ms'] / 1000!r}) print({n})")
        else:
            parts.append(f'print("T{op["ms"]}") print({n})')
    original = runner._RunState.append_output

    def append(state: Any, text: str) -> None:
        if text.startswith("T"):
            clock.ms += int(text[1:])
        else:
            original(state, text)

    def wait(_event: Any, secs: float) -> bool:
        clock.ms += round(secs * 1000)
        return False

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(runner._RunState, "append_output", append)
        res = runner.run_program("\n".join(parts), tsb._Host(clock), types.ProgramLimits(
            max_sleep_s=lim["max_sleep_ms"] / 1000, max_runtime_s=lim["max_runtime_ms"] / 1000,
            max_tool_calls=lim["max_calls"]), clock=clock, wait_fn=wait)
    done = {int(x) for x in res.output.split()}
    first = next((n for n in range(1, len(ops) + 1) if n not in done), len(ops) + 1)
    got = {"outcomes": [True if op["op"] == "tick" else n < first for n, op in enumerate(ops, start=1)],
           "abort": None if res.ok else res.error_code, "calls": res.tool_calls, "sleep_ms": round(res.sleep_total_s * 1000)}
    # The runner may latch the overrun at a trailing tick's print; the model only at the next operation.
    if ops and ops[-1]["op"] == "tick" and expected["abort"] is None and got["abort"] == "runtime_limit" and clock.ms > lim["max_runtime_ms"]:
        got["abort"] = None
    assert got == expected, (got, expected)


def py_reauth_generation(input: dict[str, Any], expected: dict[str, Any]) -> None:
    """brain.py's speaker.identify: a never-demoted account goes to the slot, a demoted one through reauth_qualifies first."""
    score = None if input["score_milli"] is None else input["score_milli"] / 1000
    if input["generation"]:
        got = tr.reauth_qualifies(input["method"], score, input["minimum_milli"] / 1000, input["demote_milli"] / 1000)
    else:
        reg = GatewayRegistry({sa.ACCT: AttestedAccount(person="Alice", ceiling="adult")},
                              GatewayConfig(identify_min_score=input["minimum_milli"] / 1000))
        reg.identify(sa.ACCT, score=score, method=input["method"])
        got = reg.view_for(sa.ACCT).state.value == "identified"
    assert got == expected["accepted"], (got, expected)


def _other(value: Any) -> Any:
    """A valid outcome of the same decision that is not its fail-closed fallback."""
    if isinstance(value, str):
        return {"none": "ask", "silent": "ask"}[value]
    for f in dataclasses.fields(value):
        v = getattr(value, f.name)
        if isinstance(v, bool):
            return dataclasses.replace(value, **{f.name: not v})
        if f.name in ("visibility", "choice", "profile"):
            return dataclasses.replace(value, **{f.name: {"person": "household", "ask": "reading", "unknown": "adult"}[v]})
    raise AssertionError(value)


def py_delegation(input: dict[str, Any], expected: dict[str, Any]) -> None:
    chain, action, current = input["active"], input["action"], input["current"]
    facts_ = td.SAMPLE_FACTS
    schemas = policy_engine._ALL_SCHEMAS
    fallback = schemas[current].fallback(facts_[current])
    value = _other(fallback)

    def plain(name: str) -> dict[str, Any]:
        return policy_engine._encode(facts_[name], schemas[name].in_fields)

    def valid(name: str, v: Any) -> Any:
        return policy_engine._encode_outcome(schemas[name], v)

    def last(f: Any, d: Any) -> Any:
        do = action["do"]
        if do == "timeout":
            raise PolicyTimeoutError("cpu", limit="cpu")
        if do == "error":
            raise RuntimeError("script")
        if do == "invalid_shape":
            return {"nope": 1}
        if do == "needs_confirmation":
            return {"status": "needs_confirmation"}
        if do == "caught_guard":
            try:
                d(123, None)
            except TypeError:  # caught, as a script may; the guard must still hold
                return valid(current, value)
        if do == "target":
            d(action["target"], plain(action["target"]))
        if do == "builtin":
            override = None
            if action["has_override"]:
                override = plain(current)
                if action["override_invalid"]:
                    override = {**override, "no_such_fact": 1}
            d("builtin", override)
            return valid(current, value)
        return valid(current, value)

    def parent(nxt: str) -> Any:
        def run(f: Any, d: Any) -> Any:
            d(nxt, plain(nxt))
            return valid(chain[chain.index(nxt) - 1], _other(schemas[chain[chain.index(nxt) - 1]].fallback(facts_[chain[chain.index(nxt) - 1]])))
        return run

    class Engine:
        name = "fake"

        def compile(self, source: str, *, name: str, limits: Any) -> Any:
            if name == current:
                return last
            if name in chain:
                return parent(chain[chain.index(name) + 1])
            return lambda f, d: valid(name, _other(schemas[name].fallback(facts_[name])))

    def boom(*_a: Any, **_k: Any) -> Any:
        raise (ValueError if action.get("value_error") else RuntimeError)("builtin")

    builtin_value = _other(fallback)
    with pytest.MonkeyPatch.context() as mp:
        real_decide, real_route = policy_engine.decide, policy_engine.decide_model_route

        def decide(name: str, f: Any) -> Any:
            if action["do"] == "builtin" and name == current and not action["nested"]:
                if action["builtin_failed"]:
                    boom()
                return policy_engine.DecisionResult(policy_engine.DecisionStatus.DECIDED, builtin_value)
            if action["do"] == "builtin" and action["nested"] and name == "hosted_allowed":
                boom()
            return real_decide(name, f)

        def route(f: Any, **kw: Any) -> Any:
            if action["do"] == "builtin" and current == "model_route" and not action["nested"]:
                if action["builtin_failed"]:
                    boom()
                return policy_engine.DecisionResult(policy_engine.DecisionStatus.DECIDED, builtin_value)
            return real_route(f, **kw)

        mp.setattr(policy_engine, "decide", decide)
        mp.setattr(policy_engine, "decide_model_route", route)
        targets = {action["target"]} if action["do"] == "target" else set()
        dispatcher = PolicyDispatcher(
            engines={"fake": Engine()},
            policies={n: PolicySpec(engine="fake", source="s") for n in {*chain, *targets}
                      if not (action.get("nested") and n == "hosted_allowed")},
            limits=PolicyLimits(max_delegate_depth=input["max_depth"]))
        for i, name in enumerate(chain[:-1]):
            dispatcher._policies[name] = PolicySpec(engine="fake", source="s", delegates=(chain[i + 1],))
        delegates = tuple(input["allowed"])
        if action["do"] == "builtin" and action["builtin_allowed"]:
            delegates += ("builtin",)
        dispatcher._policies[current] = PolicySpec(engine="fake", source="s", delegates=delegates)

        seen: list[Any] = []
        real = dispatcher._decide_checked

        def record(name: str, f: Any, **kw: Any) -> Any:
            if name != current or kw["depth"] != input["depth"]:
                return real(name, f, **kw)
            try:
                res = real(name, f, **kw)
            except policy_engine._BuiltinError:
                seen.append("builtin_error")
                raise
            if res.status is policy_engine.DecisionStatus.NEEDS_CONFIRMATION:
                seen.append("needs_confirmation")
            elif res.value == fallback:
                seen.append("fallback")
            else:
                assert res.value == value, res.value
                seen.append("value")
            return res

        mp.setattr(dispatcher, "_decide_checked", record)
        try:
            dispatcher.decide(chain[0], facts_[chain[0]])
        except RuntimeError:
            pass
        except ValueError:
            pass
    want = expected["outcome"]
    canonical = FALLBACK_TAGS[current]
    want = "fallback" if want == canonical else {"script": "value", "builtin_value": "value", "child_value": "value"}.get(want, want)
    assert seen == [want], (seen, want)


FALLBACK_TAGS = {  # PolicyDelegation.FallbackOf
    "turn_access": "unknown:none:child", "hosted_allowed": "allowed:false", "model_route": "local_only:not_kept",
    "memory_reads": "no_private_lookup:disallow_private", "memory_visibility": "visibility:person",
    "memory_start": "storable:false:keeps_all:false", "memory_keep": "may_log:false:zone_refuses:true",
    "ask_first": "mode:none", "open_question": "allow:false", "unsure_wake": "mode:silent", "skill_choice": "choice:ask"}


# --------------------------------------------------------------------------------------------- known disagreements
def _odd_space(i: dict[str, Any]) -> bool:
    c = i["ceiling"]
    return c.strip(" ").lower() != c.strip().lower() and c.strip().lower() in ("adult", "teen", "household", "guest", "child")


def _float_sleep(i: dict[str, Any]) -> bool:
    """Some sleep lands exactly on the runtime budget in milliseconds, and the same sum in float seconds overshoots it."""
    ms, limit = 0, i["limits"]["max_runtime_ms"]
    for op in i["ops"]:
        add = op.get("dur_ms", op.get("ms", 0))
        if op["op"] == "sleep" and ms + add == limit and ms / 1000 + add / 1000 > limit / 1000:
            return True
        ms += add
    return False


def _reason_only(input: dict[str, Any], want: dict[str, Any]) -> bool:
    """Both refuse the same calls and differ only in whether a skill is refused as private or for missing caps. spec/README.md:
    which refusal is reported when several apply is not a contract."""
    with pytest.MonkeyPatch.context() as mp:
        got = sa.observe(sa.gateway_decision(input), prefer_hosted=input["prefer_hosted"], monkeypatch=mp)

    def merged(o: dict[str, Any]) -> dict[str, Any]:
        d = dict(o["dispatch"])
        d["refused"] = sorted(d.pop("refused_caps") + d.pop("refused_private"))
        return {**o, "dispatch": d}
    return input["mode"] != "normal" and merged(got) == merged(want)


# causes told from the two answers, not from the input alone
BY_ANSWER: dict[str, dict[str, Any]] = {"gateway_resolve": {"which refusal is reported": _reason_only}}

KNOWN: dict[str, dict[str, Any]] = {
    "turn_decision": {"ceiling padded with non-space whitespace": _odd_space},
    "home_request": {"ceiling padded with non-space whitespace": _odd_space},
    "demotion": {"demote_after_consecutive above 32": lambda i: i["config"]["demote_after_consecutive"] > 32},
    "sandbox_budget": {"float rounding of seconds at the runtime budget": _float_sleep},
}

# kind -> (rust kind, strategy, python side)
KINDS: dict[str, tuple[str, Any, Any]] = {
    "turn_decision": ("turn_decision", turn, py_vector_test(tv.test_turn_decision, patch=True)),
    "gateway_resolve": ("gateway_resolve", gateway, py_vector_test(tv.test_gateway_resolve, patch=True)),
    "attested_caps": ("attested_caps", attested, py_vector_test(tg.test_attested_caps)),
    "home_request": ("home_request", home, py_vector_test(tv.test_home_request)),
    "voice_access": ("voice_access", st.tuples(voice, VARIANT), py_voice),
    "demotion": ("demotion", demotion(), py_vector_test(tg.test_demotion)),
    "reauth": ("reauth", reauth, py_vector_test(tr.test_reauthentication)),
    "reauth_generation": ("reauth_generation", reauth_generation, py_reauth_generation),
    "zone_route": ("zone_route", zone_route(), py_zone_route),
    "zone_read": ("zone_read", zone_read(), py_vector_test(tzr.test_zone_read, tmp=True)),
    "sandbox_budget": ("sandbox_budget", sandbox, py_sandbox),
    "policy_delegation": ("delegation_guard", delegation(), py_delegation),
}

ROOM = [
    {"room_kind": k, "consent": c, "has_people": h, "unknown_ceiling": u, "recognized": r, "person": p,
     "recording_requested": q, "recording_everyone": e}
    for k in ("private", "shared") for c in (False, True) for h in (False, True) for u in ("adult", "teen", "restricted")
    for r in (False, True)
    for p in [None, *({"enrolled": a, "has_role": b, "role": x, "is_child": y} for a in (False, True) for b in (False, True)
                      for x in ("adult", "teen", "restricted") for y in (False, True))]
    for q in (False, True) for e in (False, True)
]


def compare(rust: Rust, kind: str, example: Any) -> str | None:
    """None when both agree; otherwise what differs."""
    rust_kind, _, python = KINDS[kind]
    input, variant = example if kind == "voice_access" else (example, None)
    answer = rust(rust_kind, input)
    if "refused" in answer:
        # Refusing a configuration is agreement when Python refuses it too.
        if kind == "demotion":
            try:
                python(input, {"states": []})
            except ValueError:
                return None
            except AssertionError:
                pass
        return f"rust refused: {answer['refused']}"
    try:
        python(input, answer["ok"], variant) if variant is not None else python(input, answer["ok"])
    except (AssertionError, ValueError, pytest.fail.Exception) as exc:
        return f"rust={json.dumps(answer['ok'])[:600]}\n    python: {str(exc)[:900]}"
    return None


CFG: dict[str, Any] = dict(database=None, deadline=None, suppress_health_check=list(HealthCheck))


def run_kind(rust: Rust, kind: str, strategy: Any) -> bool:
    """Generate inputs for one kind, then shrink an example of every known cause."""
    known, by_answer = KNOWN.get(kind, {}), BY_ANSWER.get(kind, {})
    hits: dict[str, int] = {}
    count = 0

    def answer(x: Any) -> dict[str, Any]:
        return rust(KINDS[kind][0], x)["ok"]

    @settings(max_examples=EXAMPLES, phases=(Phase.generate, Phase.shrink), **CFG)
    @given(strategy)
    def agree(example: Any) -> None:
        nonlocal count
        count += 1
        difference = compare(rust, kind, example)
        if difference is None:
            return
        input = example[0] if kind == "voice_access" else example
        for why, applies in known.items():
            if applies(input):
                hits[why] = hits.get(why, 0) + 1
                return
        for why, applies_to in by_answer.items():
            if applies_to(input, answer(input)):
                hits[why] = hits.get(why, 0) + 1
                return
        raise AssertionError(f"{json.dumps(input)}\n    {difference}")

    ok = True
    try:
        agree()
        print(f"{kind}: {count} inputs, no unexplained disagreement; known: {hits or 'none'}", flush=True)
    except AssertionError as exc:
        ok = False
        print(f"{kind}: DISAGREE {exc}", flush=True)
    causes = [(why, lambda x, f=f: f(x)) for why, f in known.items()]
    causes += [(why, lambda x, f=f: compare(rust, kind, x) is not None and f(x, answer(x))) for why, f in by_answer.items()]
    for why, applies in causes:
        example = find(strategy, lambda x, applies=applies: applies(x) and compare(rust, kind, x) is not None,
                       settings=settings(max_examples=20000, **CFG))
        print(f"  known '{why}': {json.dumps(example)}\n    {compare(rust, kind, example)}", flush=True)
    return ok


def main() -> int:
    rust = Rust(sys.argv[1])
    only = sys.argv[2:]
    failed = 0
    for kind, (_, strategy, _) in KINDS.items():
        if not only or kind in only:
            failed += not run_kind(rust, kind, strategy)
    if not only or "room_policy" in only:
        run = py_vector_test(trp.test_room_policy_vector, tmp=True)
        bad = []
        for i in ROOM:
            try:
                run(i, rust("room_policy", i)["ok"])
            except AssertionError as exc:
                bad.append((i, str(exc)[:300]))
        failed += bool(bad)
        print(f"room_policy: all {len(ROOM)} inputs, {len(bad)} disagreements {bad[:2]}")
    return 1 if failed else 0


if __name__ == "__main__":
    import logging

    logging.disable(logging.CRITICAL)
    sys.exit(main())
