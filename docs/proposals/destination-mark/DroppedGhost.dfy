// SKETCH for docs/proposals/destination-mark.md. This file must NOT pass (see DroppedMark.dfy). On its own because Dafny
// reports this kind of error only once names resolve.
include "Mark.dfy"

module DroppedGhost {
  import opened Mark

  // `Words` exists for proofs. Code that runs cannot call it.
  function ReadForAProof(m: Marked<string>): string {
    Words(m) // refused
  }
}
