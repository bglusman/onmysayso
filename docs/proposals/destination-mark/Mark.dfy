// SKETCH for docs/proposals/destination-mark.md. Nothing in the product uses this file.
//
// Words travel with a mark that says where they may go: who at home may hear them, whether they may be saved, whether
// they may leave the house. Three independent answers. The mark can only get stricter.
//
// A path imports `Mark` (the export set below). It can make marked words, combine them and ask for them to be sent. It
// cannot take the words out: `Words` is ghost, and `Marked` and `Parcel` have no visible constructor or field. Only a
// driver (the code that really opens a connection, a file or a loudspeaker) imports `Mark`Driver` and may open a parcel.

module Mark {
  export
    reveals Person, Hearers, Mark, Exit, Voices, Waiver, Saying, Restriction, Rules, Source, Wire, Option, Sent
    reveals Within, Both, MeetMark, Stricter, Open, Sealed, May, Keeps, ValidRules, MarkFor, MarkOfSource, UsualRules, Encode, Decode
    provides Marked, Parcel, MarkOf, Words, Take, Derive2, Derive, Send, Speak, Address, WaiverOf, ParcelMark, ParcelWords, NeedsNotice
    provides EveryParcelIsAllowed, MeetLaws, MeetIsStricter, StricterMayLess, WireRoundTrip, WireNeverLoosens

  export Driver extends Mark
    provides OpenParcel

  type Person = string
  datatype Option<T> = None | Some(v: T)

  // ------------------------------------------------------------------------------------------- the mark
  // Everyone: anybody who may be around. Only({}): nobody, which is also who hears a file being written.
  datatype Hearers = Everyone | Only(who: set<Person>)

  datatype Mark = Mark(hear: Hearers, save: bool, leave: bool)

  const Open: Mark := Mark(Everyone, true, true)
  const Sealed: Mark := Mark(Only({}), false, false)

  predicate Within(a: Hearers, b: Hearers) { b == Everyone || (a.Only? && a.who <= b.who) }

  function Both(a: Hearers, b: Hearers): Hearers {
    if a == Everyone then b else if b == Everyone then a else Only(a.who * b.who)
  }

  function MeetMark(a: Mark, b: Mark): Mark { Mark(Both(a.hear, b.hear), a.save && b.save, a.leave && b.leave) }

  // a allows no more than b.
  predicate Stricter(a: Mark, b: Mark) { Within(a.hear, b.hear) && (a.save ==> b.save) && (a.leave ==> b.leave) }

  lemma MeetLaws(a: Mark, b: Mark, c: Mark)
    ensures MeetMark(a, b) == MeetMark(b, a)
    ensures MeetMark(a, MeetMark(b, c)) == MeetMark(MeetMark(a, b), c)
    ensures MeetMark(a, a) == a && MeetMark(a, Open) == a && MeetMark(a, Sealed) == Sealed
  {
    if a.hear.Only? && b.hear.Only? {
      assert a.hear.who * b.hear.who == b.hear.who * a.hear.who;
      if c.hear.Only? {
        assert a.hear.who * (b.hear.who * c.hear.who) == (a.hear.who * b.hear.who) * c.hear.who;
      }
    }
    if a.hear.Only? {
      assert a.hear.who * a.hear.who == a.hear.who;
      assert a.hear.who * {} == {};
    }
  }

  lemma MeetIsStricter(a: Mark, b: Mark)
    ensures Stricter(MeetMark(a, b), a) && Stricter(MeetMark(a, b), b)
  {
  }

  // ------------------------------------------------------------------------------------------- the ways out
  // An exit is described by what it does, in the same three terms: does it leave the house, does the household keep it, who
  // hears it. A hosted model: (true, false, Only({})). Memory held by a company: (true, true, Only({})). An announcement to
  // the whole house: (false, false, Everyone).
  datatype Exit = Exit(away: bool, keeps: bool, heardBy: Hearers)

  predicate Keeps(m: Mark, e: Exit) { Within(e.heardBy, m.hear) && (e.keeps ==> m.save) }
  predicate May(m: Mark, e: Exit) { Keeps(m, e) && (e.away ==> m.leave) }

  lemma StricterMayLess(a: Mark, b: Mark, e: Exit)
    requires Stricter(a, b) && May(a, e)
    ensures May(b, e)
  {
  }

  // ------------------------------------------------------------------------------------------- where a mark comes from
  // The three things a person can say, each about one of the three answers.
  datatype Saying = JustForMe | OffTheRecord | KeepAtHome

  datatype Restriction = Restriction(onlySpeaker: bool, notSaved: bool, staysHome: bool)

  // The household's own choices. Each phrase may be made to mean more than it says, never less (ValidRules).
  datatype Rules = Rules(justForMe: Restriction, offTheRecord: Restriction, keepAtHome: Restriction, privateRecord: Restriction,
                         otherwise: Restriction)

  predicate ValidRules(r: Rules) { r.justForMe.onlySpeaker && r.offTheRecord.notSaved && r.keepAtHome.staysHome }

  // The decisions of #112: the phrases are independent, and what was saved as private still stays home.
  const UsualRules: Rules := Rules(
    justForMe := Restriction(true, false, false),
    offTheRecord := Restriction(false, true, false),
    keepAtHome := Restriction(false, false, true),
    privateRecord := Restriction(true, false, true),
    otherwise := Restriction(false, false, false))

  function MarkFor(r: Restriction, p: Person): Mark {
    Mark(if r.onlySpeaker then Only({p}) else Everyone, !r.notSaved, !r.staysHome)
  }

  datatype Source =
    | Spoken(speaker: Person, sayings: set<Saying>)
    | PrivateRecord(owner: Person)
    | FixedLine                      // the program's own sentence, with nobody's words in it

  function MarkOfSource(r: Rules, s: Source): Mark {
    match s
    case FixedLine => Open
    case PrivateRecord(p) => MarkFor(r.privateRecord, p)
    case Spoken(p, said) =>
      var m0 := MarkFor(r.otherwise, p);
      var m1 := if JustForMe in said then MeetMark(m0, MarkFor(r.justForMe, p)) else m0;
      var m2 := if OffTheRecord in said then MeetMark(m1, MarkFor(r.offTheRecord, p)) else m1;
      if KeepAtHome in said then MeetMark(m2, MarkFor(r.keepAtHome, p)) else m2
  }

  // ------------------------------------------------------------------------------------------- marked words
  // Opaque to a path. T is whatever travels: a sentence, a prompt, the state of a running program.
  datatype Marked<T> = M(words: T, mark: Mark)

  function MarkOf<T>(m: Marked<T>): Mark { m.mark }
  ghost function Words<T>(m: Marked<T>): T { m.words }

  function Take<T>(r: Rules, s: Source, words: T): (m: Marked<T>)
    ensures MarkOf(m) == MarkOfSource(r, s) && Words(m) == words
  { M(words, MarkOfSource(r, s)) }

  // The only ways to work with words: a new value made from old ones gets the strictest answer of all of them.
  function Derive<T, U>(f: T -> U, a: Marked<T>): (m: Marked<U>)
    ensures MarkOf(m) == MarkOf(a) && Words(m) == f(Words(a))
  { M(f(a.words), a.mark) }

  function Derive2<S, T, U>(f: (S, T) -> U, a: Marked<S>, b: Marked<T>): (m: Marked<U>)
    ensures MarkOf(m) == MeetMark(MarkOf(a), MarkOf(b)) && Words(m) == f(Words(a), Words(b))
  { M(f(a.words, b.words), MeetMark(a.mark, b.mark)) }

  // ------------------------------------------------------------------------------------------- sending
  // Which voices a household has. With both, `hostedFirst` is its choice for words that may leave.
  datatype Voices = HomeOnly | HostedOnly | BothVoices(hostedFirst: bool)

  // The one agreed exception: a household with only a hosted voice hears everything in it, and is told.
  datatype Waiver = NoWaiver | NoVoiceAtHome(voices: Voices)

  // Words addressed to one exit. Its type says that the exit was allowed, so there is no parcel that was not checked.
  datatype Parcel0<T> = P(words: T, mark: Mark, exit: Exit, waiver: Waiver)
  ghost predicate Allowed<T(!new)>(p: Parcel0<T>) {
    match p.waiver
    case NoWaiver => May(p.mark, p.exit)
    case NoVoiceAtHome(v) => v == HostedOnly && Keeps(p.mark, p.exit) && p.exit.away && !p.mark.leave && !p.exit.keeps
  }
  type Parcel<T(!new)> = p: Parcel0<T> | Allowed(p) witness *

  datatype Sent<T(!new)> = Withheld(mark: Mark) | Go(parcel: Parcel<T>)

  function Address<T(!new)>(p: Parcel<T>): Exit { p.exit }
  function WaiverOf<T(!new)>(p: Parcel<T>): Waiver { p.waiver }
  function ParcelMark<T(!new)>(p: Parcel<T>): Mark { p.mark }
  ghost function ParcelWords<T(!new)>(p: Parcel<T>): T { p.words }
  predicate NeedsNotice<T(!new)>(p: Parcel<T>)
    ensures NeedsNotice(p) <==> WaiverOf(p) != NoWaiver
  { p.waiver != NoWaiver }

  function Send<T(!new)>(m: Marked<T>, e: Exit): (s: Sent<T>)
    ensures s.Go? <==> May(MarkOf(m), e)
    ensures s.Withheld? ==> s.mark == MarkOf(m)
    ensures s.Go? ==> Address(s.parcel) == e && WaiverOf(s.parcel) == NoWaiver
                      && ParcelMark(s.parcel) == MarkOf(m) && ParcelWords(s.parcel) == Words(m)
  { if May(m.mark, e) then Go(P(m.words, m.mark, e, NoWaiver)) else Withheld(m.mark) }

  // Who is listening is asked first: no voice says what somebody present may not hear.
  function Speak<T(!new)>(v: Voices, m: Marked<T>, listeners: Hearers): (s: Sent<T>)
    ensures s.Go? <==> Within(listeners, MarkOf(m).hear)
    ensures s.Withheld? ==> s.mark == MarkOf(m)
    ensures s.Go? ==> ParcelMark(s.parcel) == MarkOf(m) && ParcelWords(s.parcel) == Words(m) && Address(s.parcel).heardBy == listeners
    ensures s.Go? ==> (Address(s.parcel).away <==> v == HostedOnly || (v == BothVoices(true) && MarkOf(m).leave))
    ensures s.Go? ==> (NeedsNotice(s.parcel) <==> v == HostedOnly && !MarkOf(m).leave)
  {
    if !Within(listeners, m.mark.hear) then Withheld(m.mark)
    else
      var away := v == HostedOnly || (v == BothVoices(true) && m.mark.leave);
      Go(P(m.words, m.mark, Exit(away, false, listeners), if away && !m.mark.leave then NoVoiceAtHome(v) else NoWaiver))
  }

  // THE INVARIANT. Whatever made it, a parcel that leaves the house holds words that may leave, or the household has no
  // other voice. Whatever made it, nobody hears or saves what the mark forbids: that has no exception.
  lemma EveryParcelIsAllowed<T(!new)>(p: Parcel<T>)
    ensures Keeps(ParcelMark(p), Address(p))
    ensures Address(p).away ==> ParcelMark(p).leave || WaiverOf(p) == NoVoiceAtHome(HostedOnly)
    ensures WaiverOf(p) != NoWaiver ==> NeedsNotice(p) && !Address(p).keeps
  {
  }

  // Only for a driver.
  function OpenParcel<T(!new)>(p: Parcel<T>): (words: T)
    ensures words == ParcelWords(p)
  { p.words }

  // ------------------------------------------------------------------------------------------- over a wire or a disk
  // A mark that was written down: a timer in the database, a line to a satellite. Each answer may be missing, when the
  // other side is older or the row is damaged. What is missing is read as no.
  datatype Wire = Wire(hear: Option<Hearers>, save: Option<bool>, leave: Option<bool>)

  function Encode(m: Mark): Wire { Wire(Some(m.hear), Some(m.save), Some(m.leave)) }

  function Decode(w: Wire): Mark {
    Mark(if w.hear.Some? then w.hear.v else Only({}), w.save.Some? && w.save.v, w.leave.Some? && w.leave.v)
  }

  lemma WireRoundTrip(m: Mark)
    ensures Decode(Encode(m)) == m
  {
  }

  // Losing any part of a written mark never allows more than the mark did.
  lemma WireNeverLoosens(m: Mark, w: Wire)
    requires w.hear.None? || w.hear == Encode(m).hear
    requires w.save.None? || w.save == Encode(m).save
    requires w.leave.None? || w.leave == Encode(m).leave
    ensures Stricter(Decode(w), m)
  {
  }
}
