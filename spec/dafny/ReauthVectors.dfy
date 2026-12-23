include "Reauth.dfy"
include "Json.dfy"
module ReauthVectors {
  import R = Reauth
  import D = Demotion
  import J = Json
  const Methods: seq<R.Method> := [R.Account, R.Voice, R.Both]
  const Scores: seq<D.OptNat> := [D.NoNat, D.SomeNat(0), D.SomeNat(149), D.SomeNat(150),
                                  D.SomeNat(599), D.SomeNat(600), D.SomeNat(800), D.SomeNat(1000), D.SomeNat(1001)]
  const Minimums: seq<nat> := [0, 600, 800]
  const Demotes: seq<nat> := [0, 150, 700]
  function MethodName(m: R.Method): string {
    match m case Account => "account" case Voice => "voice" case Both => "both"
  }
  function Count(): nat { |Methods| * |Scores| * |Minimums| * |Demotes| }
  function At(idx: nat): string requires idx < Count() {
    var m := Methods[idx % |Methods|]; var r := idx / |Methods|;
    var score := Scores[r % |Scores|]; var r1 := r / |Scores|;
    var minimum := Minimums[r1 % |Minimums|]; var demote := Demotes[r1 / |Minimums|];
    J.Obj([
      J.Field("kind", J.Quote("reauth")), J.Field("id", J.Quote(J.Id("ra_", idx))),
      J.Field("input", J.Obj([
        J.Field("method", J.Quote(MethodName(m))),
        J.Field("score_milli", if score.SomeNat? then J.NatToString(score.v) else J.Null()),
        J.Field("minimum_milli", J.NatToString(minimum)), J.Field("demote_milli", J.NatToString(demote))])),
      J.Field("expected", J.Obj([J.Field("accepted", J.Bool(R.Accepted(1, m, score, minimum, demote)))]))])
  }
  function Vectors(i: nat): seq<string> requires i <= Count() decreases Count() - i {
    if i == Count() then [] else [At(i)] + Vectors(i + 1)
  }
}
