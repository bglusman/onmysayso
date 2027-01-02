// Prints every test vector, one JSON object per line, in a fixed order. `dafny run Main.dfy` (see spec/dafny/generate.sh).
include "PolicyVectors.dfy"
include "SandboxBudget.dfy"
include "Demotion.dfy"
include "ZoneIsolation.dfy"
include "Glue.dfy"
include "Reauth.dfy"
include "ReauthVectors.dfy"
include "PolicyDelegation.dfy"
include "Boundary.dfy"
module VectorMain {
  import RV = ReauthVectors
  import PV = PolicyVectors
  import DM = Demotion
  import ZI = ZoneIsolation
  import SB = SandboxBudget
  import PD = PolicyDelegation

  method Main() {
    var all := PV.Vectors() + DM.Vectors() + ZI.Vectors() + SB.Vectors() + RV.Vectors(0) + PD.Vectors();
    for i := 0 to |all| {
      print all[i], "\n";
    }
  }
}
