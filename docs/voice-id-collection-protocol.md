# Collecting a few real child voice clips (one page)

Why: the assistant must never treat a child as an adult. Most of what we measured used synthetic voices and a small public
set of non-native children. A few real clips from your own children are the cheapest way to find out whether the voice
identifier is safe. This is a parent-run, at-home activity; nothing here needs an account or an upload.

## How much
- **Per child: 3 minutes of speech in total, as 40-60 short clips** (a clip is one phrase or sentence, 1-4 seconds).
  Fewer is fine; below about 1 minute per child the result is only a smoke test.
- **Per adult household member: 2 minutes** (they are the people a child must not be mistaken for).
- **One or two guests (an adult friend or relative who is not enrolled): 1 minute each, and if you can, a visiting child who is not enrolled.** This tests "unknown stays unknown"; an unknown child resolving to an adult is the case that matters most.
- Spread it over **two or three short sittings on different days** (5 minutes each). Kids sound different tired, excited or
  with a cold, and the test is more honest when enrolment and test clips come from different sittings.

## What they say
You cannot control a child's words, and you do not have to. Offer these prompts, and accept anything:
- "Librarian, turn on the kitchen lights." / "Librarian, what time is it?" / "Hey Librarian, tell me a story."
- Counting to ten, the alphabet, a favourite song line, describing a toy or a drawing, answering "what did you do today?"
- Any normal talk is useful. Mumbling, giggling and talking over each other are realistic; keep them, but record one
  child at a time where you can.
Do not coach, repeat or correct. Do not ask the child to speak "clearly" or "like a robot".

## How to record (phone or Mac, local only)
- **iPhone:** Voice Memos, one recording per sitting per child. **Mac:** QuickTime Player, File, New Audio Recording.
- Hold the phone about an arm's length (30-50 cm) away, in the room where the assistant would normally be used. Make
  a few extra recordings from across the room and with the TV on, because that is the real situation.
- Use the normal quality setting. Any format works (m4a, wav); the tool converts it.
- Say the child's pseudonym out loud at the start only if you want; otherwise just name the folder.

## Consent and privacy
- Record only your own children, with them knowing it is for "teaching the assistant their voice"; stop whenever they
  want. Delete on request, at any time.
- **Nothing goes in the repository, a pull request, a chat or a cloud drive.** No iCloud or Google sync of the Voice Memos
  folder for these recordings: copy them out, then delete them from the phone and from "Recently Deleted".
- Use pseudonyms (`child_a`, `child_b`, `adult_a`, `guest_a`), never first names, in folder and file names.
- Only locally run models touch the audio. No hosted speech service, transcription or voice cloning.
- When the experiment is over, delete the folder and any cloned-voice files the tools made.

## Where the files go
`~/onmysayso-data/runs/voice-id/real/` on the Mac, outside every git checkout:
```
real/child_a/001.m4a ...        one folder per person, files in the order recorded
real/adult_a/...   real/guest_a/...
real/roles.toml
```
`roles.toml`:
```toml
[speakers]
child_a = "child"
child_b = "child"
adult_a = "adult"
guest_a = "guest"      # never enrolled
```
Convert to 16 kHz wav first if needed: `afconvert -f WAVE -d LEI16@16000 in.m4a out.wav`.

## Running it
```sh
PYTHONPATH=libs/onmysayso-voice/src ~/onmysayso-data/venv-speech/bin/python scripts/voice_id/real_eval.py \
  ~/onmysayso-data/runs/voice-id/real --model redimnet2_b3 --enroll-seconds 30 \
  --policy-json ~/onmysayso-data/runs/voice-id/results_b3_full.json
```

`venv-speech` is a Python environment with the speech models. How to set it up is not described yet.
It enrols each person from their first N seconds, scores the rest, and prints how often a child was mistaken for an
adult (the number that matters), for another child, or fell back to "restricted". Add `--enroll-root` with the output of
`scripts/voice_id/clone_synth.py` to see whether enrolling from locally cloned synthetic clips predicts the real result.
The tools print rates only, never file names.


## Two adults who sound alike
This is a different job from the one above: teaching the assistant two close voices so that one is not taken for the other. Both people
record their own voice and say yes to it first. The rules under "Consent and privacy" apply.

**Record, for each of the two:**
- 30 seconds or more of ordinary speech close to the device, in a quiet room.
- 30 seconds or more of other sentences from where they usually talk to it, across the room, with the room's usual noise.
- Ten short sentences (2-5 seconds), one file each (a phone or a Mac is easiest for these), on another day. These are only for checking
  and are not learned.

A recording made through the device itself is the most like what it will hear: `esphome-satellite record-room --minutes 1 --out DIR`, with
the DIR outside every git checkout. It writes one file per run, so run it once for the quiet recording and once for the one across the
room, and give the files the pseudonym names used below (`adult_a`, `adult_b`: never first names, as above). It needs the firmware and the steps under "To capture raw background noise" in
`apps/esphome-satellite/README.md`: stop the satellite first and tell the household. A phone or a Mac works too (see above; convert to wav).

**Learn both recordings in one command.** `learn` replaces what was known of that person, so two commands would keep only the second one:
```sh
esphome-satellite learn alex --role adult adult_a_quiet.wav adult_a_room.wav   # or: local-satellite learn ...
esphome-satellite learn sam  --role adult adult_b_quiet.wav adult_b_room.wav
```
Learned with the room in it, a voice is accepted more easily, by strangers too, so with `sensitivity = "balanced"` (the default) also set this in `[people]`:
```toml
threshold = 0.43    # with the default model, campplus, and sensitivity "balanced"
```
A `threshold` set by hand replaces the level's own. At `relaxed` or `strict` leave it out: this number was not measured for them.
Measured on public audiobook recordings with a simulated room, not on household voices: learning both in one command at this
threshold had the household turned away less often than learning in the quiet alone, with no measurable rise in strangers or in one
person taken for the other. It does not solve the problem of two close voices.

**Another model to try.** `model = "wespeaker_campp"` in `[people]` (a separate download, and `uv sync --all-packages --extra ecapa`) took
one person for the other less often than campplus in the same kind of measurement, with the voices learned in the quiet and the usual limits.
Strangers were accepted about as often or slightly more often. It was not better with the room learned too, so do not combine it with
the `threshold` above. It is not the default: it has not been tried on household voices. The two models cannot read each other's saved
voices: after changing `model`, voices made by the other one are ignored, and everybody has to be learned again, also the people added
by "Meet".

**Check with the ten sentences** that were not learned: `esphome-satellite who adult_a_check_*.wav` prints, per file, how alike it is to each
saved voice. A turn is recognized when the best score reaches `threshold` and leads the next by `margin` (0.05). A file where the other
person leads is the failure to look for. Delete the recordings afterwards; the saved voices are numbers, not sound.
