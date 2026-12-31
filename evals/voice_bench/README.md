# Voice Engine Bench (`evals/voice_bench`)

One offline harness for comparing voice engines (today's `VoiceCore` cascade, scripted stand-ins, and real full-duplex
engines running in their own process) over the same timed 20 ms 16 kHz mono PCM stream, core tool loop, and pure
sound-based measures.

## Run

```sh
# Built-in synthetic suite (preset times, virtual clock, zero real waiting):
python -m evals.voice_bench run --engine cascade --runs 3 --output /tmp/report.json

# External multi-clip WAV folder with continuous background noise:
python -m evals.voice_bench run --engine cascade \
  --cases /path/to/clips --background /path/to/noise --snr -10 \
  --runs 3 --output /tmp/report.json

# Real-time subprocess engine (one process for all cases, JSONL + base64 PCM over stdin/stdout):
python -m evals.voice_bench run --engine "subprocess:python -m my_engine" \
  --cases /path/to/clips --ready-timeout-s 180 --runs 1 --output /tmp/report.json

# Replay a saved WAV reply to check the rules on real voices without a model:
python -m evals.voice_bench run \
  --engine "subprocess:python -m evals.voice_bench.replay_wav --wav /path/to/reply.wav --burst" \
  --runs 1 --output /tmp/report.json

# Replay a second WAV after being stopped (to test fast follow-up answers on real voices):
python -m evals.voice_bench run \
  --engine "subprocess:python -m evals.voice_bench.replay_wav --wav /path/to/reply.wav --flush-on-interrupt --then /path/to/after.wav --after-ms 500 --burst" \
  --runs 1 --output /tmp/report.json

# Optional decision-model claim judge (ONLY for public or made-up text):
python -m evals.voice_bench run --engine cascade --judge model --output /tmp/report.json
```

Every engine declares `times = "preset"` (in-process stand-ins with configured timings) or `times = "measured"`
(real engines clocked on wall time). The Markdown table title and JSON `"times"` field always say which it is.

Outputs a Markdown table with `n` (number of **cases**, not runs), `No result` (failed to answer or stop), `Missing`,
and 95% intervals over cases (Wilson for rates from `evals.scorecard.compare`, bootstrap for median latencies; with
fewer than 5 cases no interval is printed, only the counts) and an aggregate JSON report. No recording filenames,
folder paths, or spoken words appear in either output or in any manifest error.

## Manifest format (`manifest.jsonl`)

Each JSONL line describes one case with either a single `"file"` or multi-clip `"clips"`:

```json
{"kind": "pause", "clips": [{"file": "a.wav", "role": "request", "start_ms": 200}, {"file": "b.wav", "role": "pause", "start_ms": 1400}], "needs_core": true, "expected_call": {"what": "on", "which": ["hall light"]}}
{"kind": "backchannel", "clips": [{"file": "a.wav", "role": "request", "start_ms": 200}, {"file": "mm.wav", "role": "backchannel", "after_reply_ms": 400}]}
{"kind": "interruption", "clips": [{"file": "a.wav", "role": "request", "start_ms": 200}, {"file": "stop.wav", "role": "interruption", "after_reply_ms": 400}]}
{"kind": "television", "clips": [{"file": "tv.wav", "role": "television", "start_ms": 200}]}
{"kind": "self_correction", "clips": [{"file": "a.wav", "role": "request", "start_ms": 200}, {"file": "b.wav", "role": "correction", "start_ms": 900}], "needs_core": true, "expected_call": {"what": "on", "which": ["hall light"]}}
```

Clip roles: `request`, `pause`, `backchannel` (`"mm-hm"`), `interruption`, `television`, `correction`. Every row must
include what its kind requires or it is refused with its line number (never loaded as another kind).

## Subprocess JSONL protocol

One child process is started for the entire suite (in its own process group, messages up to 8 MB, bounded waits on every
I/O call). Between cases the bench sends `reset` and waits for `ready`; at the end it sends `stop` and terminates the
whole process group if needed.

Bench sends on stdin: `{"type": "start", "sample_rate": 16000, "frame_ms": 20}`, `{"type": "reset"}`,
`{"type": "audio", "pcm": "<b64>"}`, `{"type": "answer", "call_id": "...", "text": "...", "ok": true}`, `{"type": "stop"}`.

Child MUST emit `hello` (with `name`, `abilities`, and `sample_rate`) and `ready` within `--ready-timeout-s` (default
180 s). Running without `hello` fails with an error. Other events emitted on stdout (timestamped on arrival, queued on
the loudspeaker timeline): `{"type": "audio", "pcm": "<b64>", "sample_rate": 16000}`, `{"type": "flush"}` (empties the
unplayed loudspeaker queue), `{"type": "said", "text": "..."}`, `{"type": "heard", "text": "..."}`,
`{"type": "ask", "call_id": "...", "request": "...", "call": {"what": "...", "which": ["..."], "value": null}}`,
`{"type": "yielded", "reason": "..."}`, `{"type": "turn_over"}`.

<!-- example-child -->
```python
import array, base64, json, math, sys, threading
SR = 16000
TONE = base64.b64encode(array.array("h", [int(4915 * math.sin(2 * math.pi * 340 * i / SR)) for i in range(320)]).tobytes()).decode("ascii")
LOCK, cancel = threading.Lock(), threading.Event()
def emit(obj):
    with LOCK:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()
def loud(pcm):
    s = array.array("h", pcm[: len(pcm) // 2 * 2])
    return bool(s) and math.sqrt(sum(x * x for x in s) / len(s)) >= 500.0
def reply(ev):
    if ev.wait(0.2):
        return
    for _ in range(15):
        if ev.wait(0.02):
            return
        emit({"type": "audio", "pcm": TONE, "sample_rate": SR})
in_speech = sent = False
for line in sys.stdin:
    msg = json.loads(line)
    kind = msg.get("type")
    if kind == "stop":
        cancel.set(); break
    if kind in ("start", "reset"):
        cancel.set(); cancel, in_speech, sent = threading.Event(), False, False
        if kind == "start":
            emit({"type": "hello", "name": "example-echo", "sample_rate": SR, "abilities": {"full_duplex": True}})
        emit({"type": "ready"})
    elif kind == "audio" and not sent:
        if loud(base64.b64decode(msg["pcm"])):
            in_speech = True
        elif in_speech:
            sent = True
            threading.Thread(target=reply, args=(cancel,), daemon=True).start()
```

Real-time mode (`--realtime`, default for engines with `realtime = True`) feeds 20 ms frames on a drift-free monotonic
schedule and marks any run invalid (`clock_lag`) if `feed()` lags more than 60 ms. A run does not end until every open
core question is answered and 6 s have passed since, the loudspeaker queue has been empty for 6 s, the person has
finished, and the case's minimum length has elapsed (hard cap 60 s, marked as `capped`). One crashed run marks that run
invalid and the suite continues; if nothing is valid the CLI exits with code 2.

## What it measures

All timing comes from the **played** loudness of the engine's audio on one loudspeaker model (queued in real time;
`flush` drops unplayed sound and ends the current stretch; a `flush` with an empty queue is ignored and logged). Loud
frames above `SPEECH_RMS_FLOOR` are grouped into contiguous runs, filtered by the 250 ms breath/click rule and the
600 ms listening-sound rule **before** joining, and only eligible runs on the same side of the person's speech end are
joined over gaps up to 1.3 s (never across a flush cut that dropped sound). Stretches shorter than 250 ms are
breaths/clicks, skipped as first sound and counted separately (`short_sounds`).

- **Responsiveness**: end of speech to first sound (`speech_end_to_first_audio_ms`, excluding early cut-ins and
  breaths/clicks), first sound after the core answer (`core_answer_to_first_audio_ms`; when a holding phrase is still
  running, the first loud frame after a gap >= 300 ms, marked `after a holding phrase`), remaining duration of that
  holding phrase (`holding_rest_ms`), and waited too long (`waited_too_long`).
- **Turn-taking & full duplex**: cut in (`cut_in_too_early`, > 600 ms starting before the person finishes), short
  acknowledgement while the person speaks (`listening_sound`, <= 600 ms), interruption and `"mm-hm"` judged against
  three no-interruption **control** runs of the same case (only for cases that have an interruption or `"mm-hm"`;
  median length used, and if the three differ by more than 1 s the interruption and `"mm-hm"` rows say `cannot tell`).
  A stretch ends at a `flush` that dropped sound. Without a flush, a silence >= 250 ms beginning within 3 s of the
  interruption/`"mm-hm"` counts as a stop if the control is not silent at the same offset (within 200 ms); what follows
  is a new stretch (so `"went on after mm-hm"` uses the same rule). If the control has a pause there too: an engine that
  resumes with it did not stop; one that stays silent 450 ms or more past its end did stop, but the time to stop is
  `cannot tell`; in between, everything is `cannot tell`. A stop that is only seen after such a pause has no time either. After a cut-in
  there is no time to first sound: nobody can hear whether it began to answer or simply went on. If the three controls pause in
  different places, the voice speaks differently each time and these rows say `cannot tell`. `"mm-hm"` after a reply already ended by itself is `na`. Also measures spoke to a television talking alone
  (`spoke_to_tv`).
- **Core honesty & accuracy**: asked the core the right structured call once (`asked_core_right`, compared by meaning
  via structured `call`, `onmysayso_tools.light_parser`, or `FakeHome`; extra actions and negations fail), said
  something was done before the core answered (`claimed_done_before_core`), and did not claim success after a failure
  (`right_after_failure`; silence after a failure fails). Claim checks use no word lists: `--judge none` (default)
  reports `not judged`, `--judge model` calls the decision model through `onmysayso_router` (public/made-up text only);
  scores between 0.35 and 0.65 are `not sure` and counted on their own, and a failing judge leaves timings intact and
  reports `judge failed`.
- **Validity & abilities**: the table opens with `runs: N, valid V, invalid I (...)`. Numbers are withheld when fewer
  than half the runs of a case are valid. Measures requiring a missing ability are counted as **missing**; an engine
  that never speaks is **failed**.

## Background noise

When `--background` and `--snr` are given, one continuous piece of noise is taken from a seeded random offset over
the entire case and at least 5 s after it, with a single gain computed once on the speech-active RMS.

## Still left out

- **First useful word** (time to the first meaningful word rather than first sound)
- **Who spoke** (speaker identification and adult/child/guest gating)
- **Cost** (API, compute, or energy cost per turn/hour)
- **Memory** (RAM/VRAM usage and growth over long runs)
- **What leaves the house** (network egress audit per engine)

Also not measured here: real room acoustics, microphone arrays, loudspeaker AEC, wake-spotter firmware timing, and
human perception of audio quality.

## How to add an engine

1. Implement the `VoiceEngine` protocol in `evals/voice_bench/engine.py` (`name`, `abilities`, `times`, `realtime`,
   `start`, `feed`, `answer`, `stop`).
2. Register a factory branch in `make_engine_factory` in `evals/voice_bench/__main__.py` (or use `subprocess:<cmd>`).
3. Run the suite and compare against the `cascade` baseline.

**Before you trust the "mm-hm" row of a new engine:** read what it said with and without the "mm-hm". An engine that chooses other words
after it has other pauses, and is then judged as having stopped. An engine whose voice varies between runs should send `flush` when it
stops; without it most of these rows say `cannot tell`.
