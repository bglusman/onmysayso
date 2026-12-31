"""Behaviour: the named decisions of the core, ready-made rules to pick from, and scripts of one's own."""

from __future__ import annotations

import hashlib
from typing import Any

from household_admin.core import PolicySpec, check_script, decision_shapes, try_policy
from household_admin.engine import Context
from household_admin.operations import registry
from household_admin.operations.common import STR, section
from household_admin.rules import BY_NAME, RULES
from household_admin.shapes import choice, flag, listing, table, text, thing
from household_admin.store import Draft, Refused

DECISION = choice(*(r.name for r in RULES), what="a decision, as behaviour.list names it")
SCRIPT = text("a Lua script that defines decide(facts)", longest=16_000)
FACTS = thing({}, more=True, what="your own situation, in the words of the decision")
_TRY = thing({"situation": STR, "facts": thing({}, more=True), "builtin": thing({}, more=True), "yours": thing({}, more=True), "error": STR, "same": flag()})
_CHOICE = thing({"id": STR, "title": STR, "what": STR, "script": STR})
_RULE = thing({"name": STR, "title": STR, "question": STR, "builtin": STR, "everyday": flag(), "now": STR, "script": STR, "choices": listing(_CHOICE), "knows": table({}), "answers": table({}),
               "situations": listing(STR)})


@registry.read("behaviour.list", "Lists the named decisions of the assistant, what the built-in rule does, and the script that is used instead, if any.",
               gives=thing({"rules": listing(_RULE)}))
def behaviour_list(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    cfg = ctx.ws.config()
    shapes = {s.name: s for s in decision_shapes()}
    out = []
    for r in RULES:
        spec = cfg.policy.decisions.get(r.name)
        script = spec.source if spec is not None and spec.engine != "builtin" else ""
        picked = next((c.id for c in r.choices if c.script == script), "own") if script else "builtin"
        plain = {k: list(v) if isinstance(v, tuple) else v for k, v in shapes[r.name].facts.items()}
        answers = {k: list(v) if isinstance(v, tuple) else v for k, v in shapes[r.name].answer.items()}
        out.append({"name": r.name, "title": r.title, "question": r.question, "builtin": r.builtin, "everyday": r.everyday, "now": picked, "script": script,
                    "choices": [{"id": c.id, "title": c.title, "what": c.what, "script": c.script} for c in r.choices], "knows": plain, "answers": answers,
                    "situations": [s for s, _ in r.situations]})
    return {"rules": out}


def _plain(value: Any) -> Any:
    return {k: list(v) if isinstance(v, tuple) else v for k, v in value.items()}


@registry.read("behaviour.try", "Checks a script and tries it on example situations beside the built-in rule, without using it.",
               takes={"decision": DECISION, "script": SCRIPT, "facts": FACTS}, needs=("decision", "script"),
               gives=thing({"problem": STR, "tries": listing(_TRY)}))
def try_out(ctx: Context, args: dict[str, Any]) -> dict[str, Any]:
    rule = BY_NAME[args["decision"]]
    if problem := check_script(rule.name, args["script"], rule.delegates):
        return {"problem": problem, "tries": []}
    others = ctx.ws.config().policy.decisions
    spec = PolicySpec("lua", args["script"], rule.delegates)
    tries = []
    for title, facts in [("Your own situation", args["facts"])] if "facts" in args else rule.situations:
        try:
            before = try_policy(rule.name, facts)
            after = try_policy(rule.name, facts, spec, others)
        except (ValueError, TypeError) as exc:
            raise Refused(f"These facts do not fit this decision: {exc}.", code="bad_input", status=400) from None
        tries.append({"situation": title, "facts": facts, "builtin": _plain(before.answer), "yours": _plain(after.answer), "error": after.error, "same": before.answer == after.answer})
    return {"problem": "", "tries": tries}


@registry.edit("behaviour.set_script", "Uses a script for one decision in place of the built-in rule.", takes={"decision": DECISION, "script": SCRIPT}, needs=("decision", "script"),
               confirm="Saved as a draft, not in use yet. After you apply it under Settings and restart the assistant, it is used for every request. If it fails, the most cautious answer counts.")
def set_script(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    rule, script = BY_NAME[args["decision"]], args["script"].replace("\r\n", "\n")
    if problem := check_script(rule.name, script, rule.delegates):
        raise Refused(f"This script does not work: {problem}", code="bad_script")
    broken = [t for t, facts in rule.situations if try_policy(rule.name, facts, PolicySpec("lua", script, rule.delegates)).error]
    if broken:
        raise Refused(f"This script fails for “{broken[0]}”.", code="bad_script", hint="Try it out to see why.")
    policy = section(draft.household, "policy")
    policy.setdefault("dir", "policies")
    # A new file for each version: the household switches to it in one step, and undoing switches back.
    name = f"{rule.name}-{hashlib.sha256(script.encode()).hexdigest()[:8]}.lua"
    draft.new_policies[name] = script
    section(policy, "decisions")[rule.name] = {"engine": "lua", "file": name, "delegates": list(rule.delegates)}
    picked = next((c.title for c in rule.choices if c.script == script), "a script of your own")
    return f"{rule.title}: {picked[0].lower() + picked[1:]}"


@registry.edit("behaviour.use_builtin", "Goes back to the built-in rule for one decision.", takes={"decision": DECISION}, needs=("decision",))
def use_builtin(ctx: Context, draft: Draft, args: dict[str, Any]) -> str:
    section(draft.household, "policy", "decisions").pop(args["decision"], None)
    return f"{BY_NAME[args['decision']].title}: the built-in rule"
