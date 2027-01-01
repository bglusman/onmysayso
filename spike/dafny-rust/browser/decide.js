// Unverified glue, appended to the code `dafny translate js` generates (which declares _dafny, Caps and Policy).
// One JSON turn in, one JSON decision out; api.rs is the same function over the Rust translation.
const KEYS = ["ceiling", "context_private", "guest_hint", "limit", "mode", "prefer_hosted", "user"];

function decide(text) {
  const input = JSON.parse(text);
  if (Object.keys(input).sort().join() !== KEYS.join()) throw new Error("unexpected keys");
  const str = (v) => { if (typeof v !== "string") throw new Error("not a string"); return _dafny.Seq.UnicodeFromString(v); };
  const flag = (v) => { if (typeof v !== "boolean") throw new Error("not a bool"); return v; };
  const pick = (table, v) => { if (!table.has(v)) throw new Error("unknown value " + v); return table.get(v)(); };
  const mode = pick(new Map([["normal", () => Policy.Mode.create_Normal()], ["private", () => Policy.Mode.create_Private()],
    ["off_the_record", () => Policy.Mode.create_OffTheRecord()]]), input.mode);
  const limit = pick(new Map([[null, () => Policy.Limit.create_NoLimit()], ["teen", () => Policy.Limit.create_LimitTeen()],
    ["restricted", () => Policy.Limit.create_LimitRestricted()]]), input.limit);
  const user = input.user === null ? Policy.Option.create_None() : Policy.Option.create_Some(str(input.user));
  const P = Policy.__default, C = Caps.__default;
  let d = P.DecideDeviceTurn(str(input.ceiling), user, mode, flag(input.guest_hint), limit);
  if (flag(input.context_private)) d = P.WithPrivateContext(d);
  const out = (s) => s.toVerbatimString(false);
  const a = d.dtor_access;
  return JSON.stringify({
    profile: out(C.ProfileName(a.dtor_profile)), device_profile: out(C.DevProfileName(a.dtor_dev)),
    basis: out(P.BasisName(a.dtor_basis)), person: d.dtor_person.is_None ? null : out(d.dtor_person.dtor_v),
    caps: Array.from(C.CapNames(a.dtor_caps), out), private_turn: P.PrivateTurn(d), holds_private: P.HoldsPrivate(d),
    no_store: P.NoStore(d), child: P.ChildTurn(d), guest: P.GuestTurn(d), hosted_allowed: P.HostedAllowed(d),
    may_use_hosted: P.MayUseHosted(d, flag(input.prefer_hosted)), logs_text: P.LogsText(d),
    own_private_reader: P.OwnPrivateReader(d), offered_tools: Array.from(P.Offered(d), out),
  });
}
module.exports = { decide };
