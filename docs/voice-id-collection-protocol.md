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

