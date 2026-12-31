# Who hears best that a request is over? Silence, VoxTurn and Smart Turn, behind the wake word

2026-12-30. Files only: nothing was played or recorded. The same 48 made-up requests
("Okay say so, ...", synthetic voices) and the same pieces of MUSAN (CC BY 4.0, https://www.openslr.org/17/) as in `2026-12-30-false-wakes.md`; the background goes on for 10 s
after the request. The desk program's wake detector, all three phrases on. Only woken clips count, and all three saw exactly the same.

**Smart Turn v3.2 is ahead with speech in the background:** on time in 25 of 66, VoxTurn in 14, waiting for silence in 7. With speech over
music it is on time as often as VoxTurn. VoxTurn leaves the most requests hanging (21 and 22); Smart Turn and silence about equally few (8, and 8 and 7).
With music alone the two are the same, and better than silence.

10 and 5 dB below the request taken together. What counts is what a person waits after the last word: 0.6 s is usual without any noise,
"on time" is up to 0.9 s, and "late" gives the median wait:

| Background | Turn end by | Requests | On time | Late (median wait at 10 dB, 5 dB) | Not within 10 s |
| --- | --- | --- | --- | --- | --- |
| speech | silence | 66 | 7 | 51 (2.1 s, 3.2 s) | 8 |
| speech | VoxTurn | 66 | 14 | 31 (2.3 s, 3.4 s) | 21 |
| speech | **Smart Turn** | 66 | **25** | 33 (1.5 s, 1.6 s) | 8 |
| speech over music | silence | 72 | 22 | 43 (2.1 s, 2.7 s) | 7 |
| speech over music | VoxTurn | 72 | 35 | 15 (1.8 s, 1.9 s) | 22 |
| speech over music | **Smart Turn** | 72 | 36 | 28 (1.8 s, 2.9 s) | 8 |
| music | silence | 85 | 62 | 22 (1.1 s, 1.4 s) | 1 |
| music | VoxTurn | 85 | 77 | 8 (1.2 s, 2.2 s) | 0 |
| music | **Smart Turn** | 85 | 77 | 8 (1.2 s, 2.2 s) | 0 |

Without background noise silence and VoxTurn are on time in 39 of 39, Smart Turn in 38 (once it waited 1.3 s).

**It does not solve the problem.** With speech in the background more than half still wait longer. Knowing whose voice it is is still needed.

## The settings

- Smart Turn is asked after 0.2 s of silence and again every 0.25 s. Longer waits (0.4 and 0.6 s) were worse against every background.
- **The same loudness floor for all** (0.01 of full scale: quieter sound does not count as speech). Without it the order is the same: with speech
  7, 14 and 23 on time; 15, 22 and 7 not within 10 s (silence, VoxTurn, Smart Turn).
- Chosen on one half of the clips: a wait of 0.2 s everywhere; floor 0.01 with speech, 0.03 with music and with speech over music, where the table
  is therefore a little unkind to Smart Turn. On the other half, on time: 10 of 29 with speech, 21 of 35 with speech over music, 39 of 43 with music.

## What this does not say

- **Nobody pauses to think in these 48 requests,** so nobody was cut off (0 early for all three), and the test cannot show who would be. Smart Turn asks
  after 0.2 s and is the one most likely to. In the run without a wake word (`2026-12-30-smart-turn-mixes-and-ha-intents.md`) it did cut 8 to 12 of 48 with
  television or music. **Before it becomes a default: requests with pauses in the middle.**
- Computing time is not in the waits: about 50 ms for each question to Smart Turn.
- Some of "not within 10 s" is the microphone closing while the detector still waits, not the detector itself. Without those Smart Turn is still ahead of VoxTurn (5 and 14 with speech).
- 48 requests: differences of two or three are chance.
- Synthetic voices, no children, a Mac and not a device with its microphone. Books and hearings are not a television.

## Licences

Smart Turn v3: BSD-2-Clause, runs on a processor. VoxTurn: CC BY-NC 4.0, so not for everybody. Smart Turn comes with `pipecat-ai`, which is only needed
for this measurement; nothing at home uses it yet.

Again: `python -m evals.audio.harness --turn-detector smart_turn --stop-secs 0.2 --min-volume 0.01 ...`, and `--sweep` to choose the settings.
