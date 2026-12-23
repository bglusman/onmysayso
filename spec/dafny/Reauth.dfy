// Gateway demotion generations survive connection changes and process restarts.
// Scores use the same per-mille abstraction as Demotion.dfy.
include "Demotion.dfy"
module Reauth {
  import D = Demotion
  datatype Method = Account | Voice | Both
  datatype Slot = Slot(identified: bool, generation: nat)

  predicate Effective(slot: Slot, current: nat) {
    slot.identified && slot.generation == current
  }

  const RecoveryFloor: nat := 600
  predicate Accepted(current: nat, how: Method, score: D.OptNat, minimum: nat, demoteBelow: nat) {
    if current == 0 then score.NoNat? || (score.v <= 1000 && score.v >= minimum)
    else (how == Voice || how == Both) && score.SomeNat? && score.v <= 1000
         && score.v >= RecoveryFloor && score.v >= minimum && score.v >= demoteBelow
  }

  function Identify(prior: Slot, current: nat, how: Method, score: D.OptNat, minimum: nat, demoteBelow: nat): Slot {
    if Accepted(current, how, score, minimum, demoteBelow) then Slot(true, current) else prior
  }

  lemma DemotionInvalidatesEveryOldSlot(slot: Slot, current: nat)
    requires slot.generation <= current
    ensures !Effective(slot, current + 1)
  {
  }

  lemma ReconnectCannotEraseDemotion(slot: Slot, current: nat, minimum: nat, demoteBelow: nat)
    requires current > 0 && slot.generation < current
    ensures !Effective(Identify(slot, current, Account, D.NoNat, minimum, demoteBelow), current)
    ensures !Accepted(current, Voice, D.NoNat, minimum, demoteBelow)
  {
  }

  lemma OnlyFreshQualifyingVoiceCanRestore(slot: Slot, current: nat, how: Method, score: D.OptNat,
                                           minimum: nat, demoteBelow: nat)
    requires current > 0 && slot.generation < current
    ensures Effective(Identify(slot, current, how, score, minimum, demoteBelow), current)
            ==> (how == Voice || how == Both) && score.SomeNat? && score.v <= 1000
                && score.v >= RecoveryFloor && score.v >= minimum && score.v >= demoteBelow
  {
  }

  lemma Witness_Reauthentication()
    ensures !Effective(Identify(Slot(true, 0), 1, Account, D.NoNat, 600, 150), 1)
    ensures Effective(Identify(Slot(false, 0), 1, Voice, D.SomeNat(850), 600, 150), 1)
    ensures !Accepted(1, Voice, D.SomeNat(100), 0, 150)
    ensures !Accepted(1, Voice, D.SomeNat(0), 0, 0)
    ensures Accepted(1, Both, D.SomeNat(600), 0, 150)
  {
  }

  lemma RestoringOneConnectionDoesNotRestoreAnother(prior: Slot, current: nat, score: nat, minimum: nat, demoteBelow: nat)
    requires prior.generation < current && current > 0
    requires score <= 1000 && score >= RecoveryFloor && score >= minimum && score >= demoteBelow
    ensures Effective(Identify(Slot(false, current - 1), current, Voice, D.SomeNat(score), minimum, demoteBelow), current)
    ensures !Effective(prior, current)
  {
  }
}
