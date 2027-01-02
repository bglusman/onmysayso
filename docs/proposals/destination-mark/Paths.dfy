// SKETCH for docs/proposals/destination-mark.md. The paths that once lost a mark, written against the export set that a
// path may use. Each lemma is about ANY words, people and marks. DroppedMark.dfy holds the same paths with the old mistakes.
include "Mark.dfy"

module Paths {
  import opened Mark

  const HostedModel: Exit := Exit(true, false, Only({}))
  const ModelAtHome: Exit := Exit(false, false, Only({}))
  const MemoryAtHome: Exit := Exit(false, true, Only({}))

  // 1. "Is this Junior or Mom?" The request waits, still marked. The answer resumes it, and a greeting goes in front.
  function AfterWhoIsThis(asked: Marked<string>, answer: Marked<string>): Marked<string> {
    Derive2((words: string, name: string) => "Got it, " + name + ". " + words, asked, answer)
  }

  lemma AConfirmationKeepsTheMark(asked: Marked<string>, answer: Marked<string>, v: Voices, room: Hearers)
    ensures Stricter(MarkOf(AfterWhoIsThis(asked, answer)), MarkOf(asked))
    ensures !MarkOf(asked).leave ==> Send(AfterWhoIsThis(asked, answer), HostedModel).Withheld?
    ensures var s := Speak(v, AfterWhoIsThis(asked, answer), room);
            s.Go? && v != HostedOnly && !MarkOf(asked).leave ==> !Address(s.parcel).away
  {
    MeetIsStricter(MarkOf(asked), MarkOf(answer));
  }

  // 2. A program that goes on after its turn. Its state is marked, so what it reads later is in what it tells later.
  function Run(state: Marked<seq<string>>, found: seq<Marked<string>>): Marked<seq<string>>
    decreases |found|
  {
    if |found| == 0 then state
    else Run(Derive2((s: seq<string>, r: string) => s + [r], state, found[0]), found[1..])
  }

  lemma ALateReadIsNeverForgotten(state: Marked<seq<string>>, found: seq<Marked<string>>)
    ensures Stricter(MarkOf(Run(state, found)), MarkOf(state))
    ensures forall i :: 0 <= i < |found| ==> Stricter(MarkOf(Run(state, found)), MarkOf(found[i]))
    decreases |found|
  {
    if |found| > 0 {
      var next := Derive2((s: seq<string>, r: string) => s + [r], state, found[0]);
      MeetIsStricter(MarkOf(state), MarkOf(found[0]));
      ALateReadIsNeverForgotten(next, found[1..]);
      forall i | 0 <= i < |found| ensures Stricter(MarkOf(Run(state, found)), MarkOf(found[i])) {
        if i > 0 { assert found[i] == found[1..][i - 1]; }
      }
    }
  }

  lemma WhatAProgramTellsLater(state: Marked<seq<string>>, found: seq<Marked<string>>, i: nat, tell: seq<string> -> string, room: Hearers)
    requires i < |found| && !MarkOf(found[i]).leave
    ensures Send(Derive(tell, Run(state, found)), HostedModel).Withheld?
    ensures var s := Speak(BothVoices(true), Derive(tell, Run(state, found)), room); s.Go? ==> !Address(s.parcel).away
  {
    ALateReadIsNeverForgotten(state, found);
  }

  // 3. Two tools in one step, a shelf of books and then a private record. What goes back to the model is made from both, and
  // it does not matter which came first.
  function NextPrompt(prompt: Marked<seq<string>>, first: Marked<string>, second: Marked<string>): Marked<seq<string>> {
    Run(prompt, [first, second])
  }

  lemma APrivateReadInTheSameStep(prompt: Marked<seq<string>>, books: Marked<string>, record: Marked<string>)
    requires !MarkOf(record).leave
    ensures Send(NextPrompt(prompt, books, record), HostedModel).Withheld?
    ensures Send(NextPrompt(prompt, record, books), HostedModel).Withheld?
    ensures MarkOf(NextPrompt(prompt, books, record)) == MarkOf(NextPrompt(prompt, record, books))
  {
    var p, b, r := MarkOf(prompt), MarkOf(books), MarkOf(record);
    forall x: Marked<string>, y: Marked<string>
      ensures MarkOf(NextPrompt(prompt, x, y)) == MeetMark(MeetMark(p, MarkOf(x)), MarkOf(y))
    {
      assert [x, y][1..] == [y];
      assert [y][1..] == [];
      var s1 := Derive2((s: seq<string>, x: string) => s + [x], prompt, x);
      var s2 := Derive2((s: seq<string>, x: string) => s + [x], s1, y);
      assert Run(s2, []) == s2;
      assert Run(s1, [y]) == s2;
    }
    MeetLaws(p, b, r);
    MeetLaws(p, r, b);
    MeetLaws(b, r, p);
  }

  // 4. Only a hosted voice. Everything is said by it, and what was to stay home says so. Not a leak: the household chose it.
  lemma OnlyAHostedVoice(m: Marked<string>, room: Hearers)
    requires Within(room, MarkOf(m).hear)
    ensures var s := Speak(HostedOnly, m, room); s.Go? && Address(s.parcel).away && (NeedsNotice(s.parcel) <==> !MarkOf(m).leave)
    // The exception is for the voice alone: a hosted model still gets nothing.
    ensures !MarkOf(m).leave ==> Send(m, HostedModel).Withheld?
  {
  }

  // A timer or reminder worded from marked words, written to disk and said when it is due, by a core that lost any part of
  // what was written.
  lemma ATimerKeepsItsMark(words: Marked<string>, w: Wire)
    requires w.leave.None? || w.leave == Encode(MarkOf(words)).leave
    ensures !MarkOf(words).leave ==> !Decode(w).leave
  {
  }

  // ------------------------------------------------------------------------------------------- what the type does not stop
  // Words that come in without a mark are believed: whoever calls a microphone's sentence a fixed line has let it out. The
  // model cannot know, so the few callers of Take have to be checked by other means.
  lemma AWrongSourceIsBelieved(heard: string)
    ensures Send(Take(UsualRules, FixedLine, heard), HostedModel).Go?
    ensures Send(Take(UsualRules, Spoken("ann", {KeepAtHome}), heard), HostedModel).Withheld?
  {
  }

  // ------------------------------------------------------------------------------------------- the three are independent
  // Every one of the eight combinations can be said, and each decides its own exits and no other.
  lemma TheThreeAreIndependent(p: Person, said: set<Saying>)
    ensures var m := MarkOfSource(UsualRules, Spoken(p, said));
            && (m.hear == Only({p}) <==> JustForMe in said) && (m.hear == Everyone <==> JustForMe !in said)
            && (m.save <==> OffTheRecord !in said)
            && (m.leave <==> KeepAtHome !in said)
  {
  }

  // Whatever a household configures, a phrase does at least what it says.
  lemma APhraseKeepsItsPromise(r: Rules, p: Person, said: set<Saying>)
    requires ValidRules(r)
    ensures var m := MarkOfSource(r, Spoken(p, said));
            && (JustForMe in said ==> Within(m.hear, Only({p})))
            && (OffTheRecord in said ==> !m.save)
            && (KeepAtHome in said ==> !m.leave)
  {
  }

  // Not vacuous: the interesting cases happen, and ordinary words still go everywhere.
  lemma Witness_Marks()
    ensures ValidRules(UsualRules)
    ensures var m := Take(UsualRules, Spoken("ann", {}), "hello");
            Send(m, HostedModel).Go? && Send(m, MemoryAtHome).Go? && Speak(BothVoices(true), m, Everyone).Go?
    ensures var m := Take(UsualRules, Spoken("ann", {JustForMe}), "hello");
            Send(m, HostedModel).Go? && Speak(HomeOnly, m, Only({"ann"})).Go? && Speak(HomeOnly, m, Only({"ann", "ben"})).Withheld?
    ensures var m := Take(UsualRules, Spoken("ann", {OffTheRecord}), "hello");
            Send(m, HostedModel).Go? && Send(m, MemoryAtHome).Withheld?
    ensures var m := Take(UsualRules, Spoken("ann", {KeepAtHome}), "hello");
            Send(m, HostedModel).Withheld? && Send(m, ModelAtHome).Go? && Send(m, MemoryAtHome).Go? && Speak(HostedOnly, m, Everyone).Go?
  {
    assert "ben" in {"ann", "ben"} && "ben" !in {"ann"} by { assert "ben"[0] != "ann"[0]; }
  }
}
