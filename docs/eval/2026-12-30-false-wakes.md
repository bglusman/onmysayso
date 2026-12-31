# False wakes over 103 hours, and hearing the end of a request over a television

2026-12-30. Files only: nothing was played or recorded. Public recordings (MUSAN, CC BY 4.0,
https://www.openslr.org/17/): 54.2 h of speech (books read aloud, hearings), 42.6 h of music, 6.2 h of noise.

## How often would a Voice PE wake?

Counted by the device's own rule: the wake word at its cutoff, while a second model hears a voice, and then a pause (firmware 25.6.0).
The three models are our own and not in this repository (see `deploy/voice-pe-firmware/README.md`).
Per hour of sound without a break, with the 95 % interval:

| Wake phrase (cutoff) | Speech | Music | Noise |
| --- | --- | --- | --- |
| On My Say So (0.90) | 0.63 (0.43 to 0.88) | 0.35 (0.20 to 0.58) | none, at most 0.59 |
| Okay Say So (0.85) | 0.72 (0.51 to 0.98) | 0.28 (0.15 to 0.49) | none, at most 0.59 |
| Hey Say So (0.77) | 0.98 (0.73 to 1.28) | 0.54 (0.34 to 0.81) | 0.16 (0.00 to 0.89) |
| All three together | 2.3 | 1.2 | 0.2 |

Without the voice check (a satellite that has none) music gives 3.4 and noise 2.2 per hour; speech stays the same.

## Would it have answered?

The six seconds after 173 of these 177 wakes (four have no counterpart in the list that is written out) went through speech recognition
and the question "was this meant for the assistant?" (`gemini-decision-2`). **None reached the cutoff of 0.75; the highest was 0.72.**
So at most about one answer in 27 hours of such sound (95 %). In an earlier run over the 267 wakes of the wake word alone, one reached
0.75 exactly; most likely one that the device's own rule does not count. (160 wakes scored twice got the same score.) What stays is the light, and a dip in our own music.

This needs `decisions.addressed = "on"` with that cutoff. **The built-in default is `log`, which ignores nothing:** 158 of the 173 were
followed by words, and a new install would have tried to answer them.

## What a stricter cutoff costs

Eight voices of a Mac, three speeds, 24 clips per cell: how many real wakes are still heard.

| Phrase, cutoff | Quiet | Music 5 dB below | Music as loud | Speech 5 dB below | Speech as loud |
| --- | --- | --- | --- | --- | --- |
| On My Say So, 0.90 (now) | 100 % | 100 % | 96 % | 100 % | 79 % |
| On My Say So, 0.98 | 100 % | 100 % | 96 % | 100 % | 71 % |
| Okay Say So, 0.85 (now) | 92 % | 88 % | 62 % | 46 % | 21 % |
| Hey Say So, 0.77 (now) | 79 % | 54 % | 29 % | 17 % | 21 % |

- **"On My Say So" at 0.98** would wake 0.24 times an hour in speech and 0.07 in music, and loses little here.
- **"Hey Say So" is the weakest** on both counts: most false wakes, fewest real ones heard. Retrain it, or leave it out.

## "Stop" without a wake word

A stock model for the single word "stop", by the same rule. At a cutoff of 0.95 it never fired in 42.6 h of music (at most 0.09
an hour), and 0.46 times an hour in speech. But it also misses people: at 0.95 it heard 75 % of 24 made-up "stop" with music 5 dB below,
and 29 % with music as loud. Useful only if our own music goes down, or the microphone takes it out.

## Does it hear that the request is over?

48 made-up requests ("Okay say so, ...") over 25 clips each of music and speech; the background goes on for 10 s after the request. The
desk program's wake detector, all three phrases on. "On time" is within 0.3 s.

| Background | Turn end by | Wake heard | On time | Late (median) | Not within 10 s |
| --- | --- | --- | --- | --- | --- |
| none | silence | 39 of 48 | 39 | 0 | 0 |
| music, 10 dB below | silence | 44 | 33 | 11 (0.5 s) | 0 |
| speech, 10 dB below | silence | 35 | 6 | 22 (2.3 s) | 7 |
| speech, 10 dB below | VoxTurn | 35 | 8 | 17 (1.7 s) | 10 |
| speech over music, 10 dB below | silence | 38 | 14 | 20 (1.8 s) | 4 |
| speech over music, 10 dB below | VoxTurn | 38 | 17 | 11 (1.3 s) | 10 |

The delay counts from the usual end of the wait, so people wait a little longer than the table says. With somebody talking in the
background the end is mostly heard late, and one request in ten to one in three not within 10 seconds.
VoxTurn is faster when it works and fails more often.

**Counted otherwise since:** this table leaves out each detector's own waiting, which hides that VoxTurn waits less. By the time a person waits, with
more methods and settings: `2026-12-30-turn-end-in-noise.md`.

## Limits

- Models run on a Mac, not a device with its microphone. An earlier clip scored lower here than on the device: real numbers may be higher.
- Sound without a break: a home is quieter. Files were brought to the same loudness (-26 dBFS), except 257 (228 of them noise), which
  stay quieter because of their peaks.
- Books and hearings are not a television: a film has people calling out to each other, and commands.
- Eight synthetic voices are not many people. No child, no strong accent.
- The words after each wake went to the hosted decision model; they are from public recordings.

Again: `python -m evals.wake.run --help` and `python -m evals.audio.harness --help`; see `evals/wake/README.md`.
