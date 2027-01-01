-- Example household policy for the "hosted_allowed" decision.
--
-- Rule: keep every guest, child-device, unidentified-speaker, and private turn
-- local-only; allow the hosted model only when "hosted_models" is present in
-- facts.caps and the built-in Python rule also allows it.
--
-- What this changes compared to the built-in rule:
--   Nothing is loosened. This is a safe starting template that explicitly
--   refuses hosted models when facts.guest or facts.holds_private is true,
--   requires "hosted_models" in facts.caps, and delegates the remaining cases
--   to the built-in rule so you can add stricter checks here.
--
-- Why this example does NOT allow facts.guest on hosted models:
--   TurnDecision.guest (core-py/household/policy.py; is_guest in
--   core-py/household/decisions.py) is true whenever profile is "guest" or
--   person is nil: real guests, child devices with no named user, and
--   unattested, demoted, or guest-hinted unknown turns. It is FALSE for a
--   gateway-attested unknown account with a non-empty person (such as
--   "kitchen-unknown" with person "Unknown" in household.example.json); those
--   turns are refused here by the `has_cap(facts.caps, "hosted_models")` check
--   below, not by facts.guest. Keep BOTH checks. Because hosted_allowed
--   receives only {caps, guest, holds_private}, returning { allowed = true }
--   when facts.guest is true would also send child-device and unattested
--   unknown turns to a hosted model.
--
-- Configure this in household.json (with a "hosted" endpoint configured):
--   "policy": {
--     "dir": "./policies",
--     "decisions": {
--       "hosted_allowed": {
--         "engine": "lua",
--         "file": "hosted_allowed.lua",
--         "delegates": ["builtin"]
--       }
--     }
--   }
--
-- Input facts (plain Lua table):
--   facts.caps          list of lowercase capability names (e.g. {"hosted_models", "local_answer"})
--   facts.guest         boolean: true when profile is "guest" or person is nil (guest, child device with no user, or unattested/demoted/guest-hinted unknown; false for gateway-attested unknown with a named person, refused by missing "hosted_models" cap)
--   facts.holds_private boolean: true if this turn or its context carries private content
--
-- Reading any other name from facts, such as a misspelled one, is an error:
-- the decision then gets its cautious answer, { allowed = false }.
--
-- Output: table { allowed = true } or { allowed = false }.
--
-- "None" values (for decisions with optional fields). It is written two ways:
--   * In the facts passed to decide(facts), a missing value is nil: test it
--     with, for "turn_access", `facts.turn_source == nil`. (hosted_allowed has
--     no such fact, and reading one that it does not have is an error.)
--   * In a result, from delegate(...) or from your script, it is the value
--     `null`: test a "turn_access" result with `r.person == null`. `null` is truthy,
--     so `if r.person then` is not a presence test.
--   A script's result must state every outcome field (use `null` for none); a
--   field left out, or set to nil, triggers the fail-closed fallback.
--   Facts you pass back into delegate(...) may leave an optional field out,
--   which keeps its current value; pass `null` to clear it.

local function has_cap(caps, wanted)
    for _, name in ipairs(caps) do
        if name == wanted then
            return true
        end
    end
    return false
end

function decide(facts)
    if facts.guest or facts.holds_private then
        return { allowed = false }
    end
    if not has_cap(facts.caps, "hosted_models") then
        return { allowed = false }
    end
    return delegate("builtin", facts)
end
