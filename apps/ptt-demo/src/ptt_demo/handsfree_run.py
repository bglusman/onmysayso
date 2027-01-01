"""--hands-free runners: live mic (run by a person) and a files-only stream simulation (tests, latency).

Privacy: before a trigger, audio only reaches the KWS detector, the Silero VAD and a 2 s in-memory ring buffer
(``HandsFree.ring``); none of it is written or sent. Echo: while the assistant (or a timer) is speaking the mic
frames are dropped, then ignored for ``--echo-tail-ms`` more. There is no barge-in in this mode.
"""

from __future__ import annotations

import queue
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from onmysayso_voice.handsfree import EndOfTurn, HandsFree, looks_unfinished

SR = 16000
FRAME = 512  # 32 ms, one Silero window


def make_unfinished(a: Any, asst: Any) -> Callable[[np.ndarray], bool] | None:
    """The optional "wait longer if mid-sentence" check, asked once at the first candidate end of turn."""
    if a.turn == "duplexjev":
        from onmysayso_providers.duplexjev import TURN_Q, decide

        def jev(x: np.ndarray) -> bool:
            try:
                ans, _, _ = decide(x, [TURN_Q])
                return not ans["turn"]["answer"].startswith("finished")
            except (OSError, KeyError, ValueError) as e:
                print(f"  (duplexjev turn check failed, using VAD only: {type(e).__name__}: {e})", flush=True)
                return False
        return jev
    if a.wait_mid_sentence:
        def heur(x: np.ndarray) -> bool:
            try:
                text = asst.c.stt(x)[0]
            except Exception as e:  # noqa: BLE001 - heuristic only, error printed
                print(f"  (mid-sentence check failed: {type(e).__name__}: {e})", flush=True)
                return False
            return looks_unfinished(text)
        return heur
    return None


def new_machine(a: Any) -> HandsFree:
    return HandsFree(ring_s=a.ring_s, tail_ms=a.echo_tail_ms,
                     eot=EndOfTurn(silence_ms=a.trailing_silence_ms, extra_ms=a.mid_sentence_extra_ms))


class Stage:
    """Wake detector + VAD + state machine, fed one frame at a time."""

    def __init__(self, a: Any, asst: Any) -> None:
        from onmysayso_voice.wakeword import KwsWake, StreamVad
        self.kws = KwsWake(score=a.wake_score, threshold=a.wake_threshold)
        self.vad = StreamVad()
        self.h = new_machine(a)
        self.unfinished = make_unfinished(a, asst)

    def feed(self, x: np.ndarray) -> str | None:
        speech = self.vad.feed(x)
        woke = self.kws.feed(x) if self.h.listening_for_wake else False
        return self.h.frame(x, speech, woke, self.unfinished)

    def after_turn(self) -> None:
        self.h.done_speaking()
        self.kws.reset()
        self.vad.reset()


def run_turn_hf(asst: Any, a: Any, audio: np.ndarray, tag: str, t_end: float) -> Any:
    t = asst.turn(audio, tag, t_end, require_wake=True)
    if a.json_out:
        import json
        with a.json_out.open("a") as f:
            f.write(json.dumps({"engine": "hands-free", **t.as_dict()}, default=str) + "\n")
    return t


def run_files(asst: Any, a: Any, paths: list[Path]) -> list[dict[str, Any]]:
    """Stream each file through the hands-free stage as if live (but faster than real time)."""
    import soundfile as sf
    import soxr
    st = Stage(a, asst)
    out = []
    for p in paths:
        x, sr = sf.read(p, dtype="float32")
        x = x.mean(1) if x.ndim > 1 else x
        x = soxr.resample(x, sr, SR) if sr != SR else x
        x = np.concatenate([np.zeros(SR // 2, np.float32), x, np.zeros(2 * SR, np.float32)])
        t_wake = None
        row: dict[str, Any] = {"clip": p.stem, "woke": False}
        for i in range(0, len(x) - FRAME + 1, FRAME):
            ev = st.feed(x[i:i + FRAME])
            stream_t = (i + FRAME) / SR
            if ev == "wake":
                t_wake = stream_t
                row["woke"] = True
            elif ev == "dropped":
                row["dropped"] = True
                st.after_turn()
            elif ev == "turn":
                audio = st.h.audio
                if audio is None:
                    continue
                t0 = time.perf_counter()
                t = run_turn_hf(asst, a, audio, p.stem, t0)
                proc = t.ms.get("total_first_audio")
                row.update(action=t.action, eot_to_first_audio_ms=proc,
                           wake_to_eot_ms=round((stream_t - t_wake) * 1000) if t_wake is not None else None)
                if proc is not None and t_wake is not None:
                    row["wake_to_first_audio_ms"] = round((stream_t - t_wake) * 1000 + proc)
                st.after_turn()
                break
        out.append(row)
        print("  hands-free", {k: v for k, v in row.items() if k != "clip"}, flush=True)
    return out


def run_mic(asst: Any, a: Any) -> None:
    """Live: always-on wake detector. Run by a person; the tests never open the mic."""
    import sounddevice as sd
    q: queue.Queue[np.ndarray] = queue.Queue(maxsize=400)

    def cb(indata, _frames, _t, _status):
        try:
            q.put_nowait(indata[:, 0].copy())
        except queue.Full:
            pass  # a long turn: these frames would be ignored anyway (busy)

    st = Stage(a, asst)
    print(f"Hands-free: say \"Librarian, ...\". End of turn after {a.trailing_silence_ms:.0f} ms of silence"
          f"{' (+ mid-sentence wait)' if st.unfinished else ''}. Ctrl-C to quit. No barge-in in this mode.",
          flush=True)
    n = 0
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=FRAME, callback=cb):
        try:
            while True:
                x = q.get()
                if asst.speaking:  # timer announcement or a reply on another thread: drop, restart echo tail
                    st.h.mute()
                    continue
                ev = st.feed(x)
                if ev == "wake":
                    print("  [wake]", end="", flush=True)
                elif ev == "dropped":
                    print(" [no speech, back to listening]", flush=True)
                    st.after_turn()
                elif ev == "turn":
                    audio = st.h.audio
                    if audio is None:
                        continue
                    print(" [end of turn]", flush=True)
                    n += 1
                    run_turn_hf(asst, a, audio, f"hf{n:02d}", time.perf_counter())
                    while not q.empty():  # audio captured while thinking/speaking is echo: discard
                        q.get_nowait()
                    st.after_turn()
        except KeyboardInterrupt:
            pass
        finally:
            asst.timers.cancel_all()
