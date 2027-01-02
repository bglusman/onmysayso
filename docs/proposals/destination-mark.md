# Proposal: words carry a mark that says where they may go

Status: proposal of 2027-01-02, for [#112](https://github.com/bglusman/onmysayso/issues/112). **Nothing here is built.** What exists is a
model in Dafny that verifies, in [`destination-mark/`](destination-mark/); no product code uses it.

## The problem

Whether words stay home is a flag beside the words, and every path has to remember to pass it on. Today, with
[#168](https://github.com/bglusman/onmysayso/pull/168), it travels as fields of the turn's decision, a flag on the conversation, `TurnKept`, a column in the timers table,
`stays_home` on the wire, and two subclasses of `str` (`KeptHomeText`, `KeptHomeLine`). A subclass of `str` loses what it is as soon as it
is used: `"Got it. " + line`, `f"{line}"` and `line.strip()` all give an ordinary `str`. Each leak so far was one more path that forgot, found by a reader
or a reviewer and repaired there.

## The idea

Put the words inside the mark. The mark has three answers, and none of them decides another:

| Answer | Said with | Exits it closes |
|---|---|---|
| Who at home may hear it | "just for me" | a voice or a screen that somebody else hears or sees |
| Whether it is saved | "off the record" | memory, logs, recordings |
| Whether it may leave the house | "keep this at home" | hosted models, hosted voices, network tools, memory held by a company |

- **Words made from other words get the strictest answer of all of them**: a prompt, a summary, a greeting in front of a reply.
- **An exit is described in the same three terms** (does it leave the house, does it keep, who hears it), so one rule serves every exit.
- **A path cannot take the words out.** It asks for them to be sent. If that is allowed it gets a *parcel* addressed to that one exit, which only
  the code that opens the connection, the file or the loudspeaker can open.
- **Households configure** what each phrase and a private record mean. A phrase may be made to mean more than it says, never less.
- **A household with only a hosted voice hears everything in it**, and is told when something should have stayed home. That is the only
  exception, and it is for the voice: a hosted *model* still gets nothing that was to stay home.

The mark never grants anything. Who may do what stays with the rules in `Policy.dfy`; words go out only if both agree.

## What is proved

`spec/check` verifies the model and runs in CI. All of it is for any words, people and marks.

| Claim | Lemma |
|---|---|
| A parcel that leaves the house holds words that may leave, or there is no voice at home and a notice is due. Nobody hears or saves what the mark forbids, with no exception | `EveryParcelIsAllowed` |
| Combining is never looser than any part, and the order does not matter | `MeetIsStricter`, `MeetLaws` |
| The four paths below keep the mark | `AConfirmationKeepsTheMark`, `WhatAProgramTellsLater`, `APrivateReadInTheSameStep`, `OnlyAHostedVoice` |
| A mark that is written down and partly lost (an older program, a damaged row) is read as stricter, never looser | `WireNeverLoosens` |
| With the usual settings the three answers are independent; with any valid settings a phrase does at least what it says | `TheThreeAreIndependent`, `APhraseKeepsItsPromise` |

`DroppedMark.dfy` and `DroppedGhost.dfy` hold five ways to drop a mark. Dafny has to refuse each, or `spec/check` fails. By hand, once: seven mistakes put into
the model each broke a proof, and the sketch was translated to Rust, built and run, with the expected answers.

## Would it have caught the past leaks?

| Leak | Caught? | Why |
|---|---|---|
| **Kept at home was lost when somebody answered "which of you is this?"** (`introduce.py`, repaired in `da0c7d3`, #168) | **Yes** | The greeting was joined to the reply as text. With a marked reply that line does not run, and the only way to add the greeting keeps the mark |
| **A hosted voice spoke what a background program had read from a private record** (`da0c7d3`, `34d849b`, #168) | **Yes, if the bridge to programs is right** | The flag was copied when the program went on, before it read. A mark on the program's whole state includes later reads. But a program is Lua and its values are plain, so one hand-written place has to add each read to that state |
| **A private read beside another tool, such as books, in one step** (closest match in the history: `c54546a`, #183, and the repeated-call repair in #187) | **Yes, if the tool says that it is private** | The next prompt is made from both results, so it gets the stricter mark in either order. A skill that forgets to say "private" is believed |
| **A hosted voice spoke kept words because there was no other** | **No, on purpose** | The owner decided that this is right. The model makes it one named exception with a notice, so it cannot spread to another exit |

Two more from the same reviews that it would **not** have caught:

- **Kept at home was forgotten at another access level** (`c54546a`). "What is said next also stays home" is a rule about a conversation, not about
  words made from the kept ones. It stays a rule of its own, with its own test.
- **"Keep-this-at-home" with hyphens was not understood.** The mark starts after the phrase was recognised.

## How Python would be made to carry it

Dafny hides the words from a path. **That hiding does not survive translation**: in the Rust it generates, `words()` is public. The
translation carries the rules; hiding the words has to be written again by hand:

1. **`Marked` is a small class in the Rust binding**, not a `str` and not a subclass of one. Joining it with text, putting it in an f-string
   or a log line, `json` and `pickle` raise an error. `repr` shows the mark and never the words.
2. **Only a few functions make one**: what was heard, what was read from a store, the program's own fixed sentences. Anything that arrives without a mark is sealed.
3. **`derive(function, *marked)` is the only way to work on words.** The function sees the words; what it returns is marked with the strictest answer.
4. **The model client, the voices, the stores and the network tools accept a parcel, not text.**
5. **Three checks beside the type**: `pyright` refuses `str` where `Marked` is wanted; an architecture test lists by exact path which files may open
   a parcel or make a `Marked`, like the list of modules that may open connections today; the canary test follows a made-up word to every exit.

| | In Dafny | In Python |
|---|---|---|
| Joining marked words with text | does not compile | error when it runs, and from `pyright` |
| The strictest answer wins; the exit's rule | proved | the same compiled code |
| A path opens a parcel itself | does not compile | found by the architecture test |
| A function given to `derive` keeps a copy of the words | not possible | **possible**; found only by review or the canary |

## What the type cannot enforce

- **A wrong source.** Somebody who calls a microphone's sentence a fixed line has let it out (`AWrongSourceIsBelieved` says so in the model).
- **A wrong description of an exit.** If the settings call a company's server "at home", the rule agrees to it.
- **Who is really in the room.** The mark says who may hear; that only Ann is there comes from voice recognition and can be wrong.
- **What happens after a parcel is opened**: a driver's error text, or what a company does with what it was sent.
- **What was sent before there was a mark.** A satellite with hosted speech recognition has sent the sound before the phrase is known.
- **What can be guessed from behaviour**: that a reminder rang, that an answer was refused, which voice was used.
- **A half-finished change.** A path still on plain text has none of this, so a converted path has to lose its old one.

There is also a cost: **marks only get stricter**. If private records go into every prompt, a hosted model can never be used. So the exit has to be chosen first and only records
that may go there put in the prompt, as the memory view does today.

## Stages

Each stage ends with the old carrier removed, its behaviour listed in `tests/promises.toml` and shown on the new one, and the canary test extended.
Nothing changes for the household before stage 5, apart from leaks that turn up.

1. **The rules.** Move the model to `spec/dafny`, add entry points to `Boundary.dfy`, test vectors, and the `Marked` class. No caller yet.
2. **Spoken replies**, after #168 is merged: every leak above is on this path. Replaces `KeptHomeText`, `KeptHomeLine` and `TurnKept`.
   **Stop and look here:** if `derive` makes the code harder to read than the flags did, keep the rules and the class for voices only.
3. **Models**: the hosted chat and decision clients accept only parcels. Includes background programs.
4. **What is written down**: timers and reminders, memory, the request log, recordings. A row without a mark is read as sealed.
5. **Network tools and the household's settings**: what each phrase means, on the Privacy page.

Satellites with their own hosted speech recognition, and the programs outside `core-py`, are not in these stages. They stay open in #112.

## Decisions for the owner

1. **Should "keep this at home" stop meaning "just for me" too?** Today it means both: what is kept at home is also stored for the speaker alone. Independent answers
   would let others in the house hear it. That is looser, so stages 1 to 4 keep today's meaning. Suggestion: make them independent in stage 5,
   and let a household choose both.
2. **Should everything after a "keep this at home" stay home until the conversation ends?** It does today. The mark would allow less: only what is made
   from the kept words. Suggestion: keep today's rule, because "what about tomorrow?" can give away what was kept.
3. **Start stage 1 now, or only after #168 is merged?** Suggestion: stage 1 now, since it touches no path; stage 2 after.
