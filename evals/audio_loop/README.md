# Audio-loop jitter, streaming and VAD-hang experiments (latency phase 1)

Synthetic only: no live call, no live service restarted. What it showed on two Macs in December 2026: the 99th percentile of
frame lateness was 1 to 2 ms idle and about 4 ms under load, far below what one can hear, and 130 to 200 ms only with a thread that never
lets go of the interpreter. So the Python loop stayed. Speaking the first sentence while the rest is still written, and waiting less for
silence, save more.

- `run.py`: jitter and load benchmark of the Python real-time loop. A fake transport feeds 10 ms frames (what
  `LiveKitTransport` delivers) at real-time cadence into a real `VoiceCore` (production policy, VAD, hang, wake gate, word
  budget). A script talks, then talks over the reply, over and over. Levels: `idle` (sleep-only stubs), `load` (real `CoreBrain`
  and Wyoming clients against out-of-process fakes plus concurrent STT, LLM stream, TTS, JSON churn and a speaker-check thread in
  the SAME process), `stress` (several of each plus a GIL-holding pure-Python thread: an upper bound), `real` (`load` against a
  site's real Wyoming STT and TTS). `--switch-interval-ms 0.5` tries the cheap GIL mitigation. `--stream-first-sentence` turns
  the new flag on.
  `uv run python -m evals.audio_loop.run --levels idle load stress --runs 5 --duration 60 --output report.json`
- `fakes.py`: the out-of-process core gateway, Wyoming STT and TTS the `load` levels talk to (with timings measured in real use).
- `stream_latency.py`: end of speech to first audio with `stream_first_sentence` off and on, alternating, through the real core
  and a real loopback model with real Wyoming STT and TTS. Needs a site TOML and the model credential in the named env var.
- `vad_hang.py`: 600 ms against 400 ms silence hang on consented recordings; prints counts only. Run it where the recordings are.

What it cannot show: LiveKit's native audio thread, a real network, real speakers or echo, the speaker-ID embedder (the `check
thread` is a stand-in), or anyone's judgement of how the audio sounds. The frame lateness is measured at the core's read of
each frame, so it includes the event loop and the core's own work, which is the thing under test.

How to read the numbers (limits found in review):
- `lateness_ms` is the metric for event-loop and GIL stalls. `backlog_ms` only sees delay after the frame was queued, so it is
  blind to a stall of the loop itself. `held_ms` is the turnaround between the core receiving a frame and asking for the next, so
  it includes awaits: an upper bound on the core's own work.
- A stall of one event-loop turn makes every overdue frame late at once (catch-up), so a percentile of per-frame lateness is a
  share of frames, not of stalls: `frames_over_20ms_late` is reported next to it. The 5 ms heartbeat takes one sample per wake-up,
  so it under-samples long stalls; use it as a cross-check only.
- The stub TTS (and the fake Wyoming TTS) streams five times faster than real time, so the player holds seconds of audio ahead and
  `underruns` only count stalls longer than that cushion. With a TTS near real time, choppy playback would be more sensitive to
  jitter than this shows: NOT TESTED.
- The speaker-check thread in `load` is 20 ms of GIL-holding Python plus 80 ms of numpy (which releases the GIL): a stand-in,
  not the embedder. `stress` holds the GIL continuously.
- Barge-in reaction has a floor of the 600 ms policy minus the 10 ms frame, plus up to 30 ms of VAD framing phase; compare
  configurations on the same machine, not against 600.

