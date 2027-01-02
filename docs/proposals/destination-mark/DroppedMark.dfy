// SKETCH for docs/proposals/destination-mark.md. This file must NOT pass: each line marked "refused" is a way to drop the
// mark, and spec/check fails when Dafny accepts one of them.
include "Mark.dfy"

module DroppedMark {
  import opened Mark

  // The greeting of the identity question, as it was written: take the words out and put a sentence around them.
  function GreetingAroundTheWords(asked: Marked<string>): string {
    "Got it. " + asked.words // refused
  }

  // A background program that stamps what it tells with the mark it had when it started.
  function StampedWithTheOldMark(atStart: Mark, later: Marked<string>): Marked<string> {
    M(later.words, atStart) // refused
  }

  // A path that opens a parcel itself, and could then send the words somewhere else.
  function OpenedByAPath(p: Parcel<string>): string {
    OpenParcel(p) // refused
  }

  // A parcel made by hand, without asking.
  function NeverAsked(words: string): Parcel<string> {
    P(words, Open, Exit(true, false, Only({})), NoWaiver) // refused
  }
}
