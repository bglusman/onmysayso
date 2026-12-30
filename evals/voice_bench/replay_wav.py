"""Subprocess engine that replays a saved WAV reply so voice-bench rules can be checked on real voices."""

from __future__ import annotations

import argparse
import base64
import json
import sys
import threading
import time
from pathlib import Path

from evals.audio.mix import float_to_pcm16, read_wav_16k
from evals.voice_bench.measure import SPEECH_RMS_FLOOR, _pcm16_rms
from onmysayso_voice.transport.types import SAMPLE_RATE

MAX_BURST_RAW_BYTES = 4 * 1024 * 1024  # stays well under the 8 MB JSON line limit after base64


def _emit(lock: threading.Lock, obj: dict[str, object]) -> None:
    with lock:
        sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
        sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evals.voice_bench.replay_wav")
    ap.add_argument("--wav", type=Path, required=True, help="Saved reply WAV file.")
    ap.add_argument("--name", default="replay-wav")
    ap.add_argument("--delay-ms", type=float, default=400.0)
    ap.add_argument("--chunk-ms", type=int, default=200)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--burst", action="store_true", help="Send the reply as fast as possible.")
    ap.add_argument("--stop-on-interrupt", action="store_true")
    ap.add_argument("--flush-on-interrupt", action="store_true")
    ap.add_argument("--then", dest="then_wav", type=Path, help="Second reply WAV to play after being stopped.")
    ap.add_argument("--after-ms", type=float, default=0.0, help="Delay in ms after stop before playing --then.")
    ap.add_argument("--no-full-duplex", action="store_true")
    args = ap.parse_args(argv)
    if args.after_ms < 0:
        ap.error("--after-ms must be >= 0")

    reply_pcm = float_to_pcm16(read_wav_16k(args.wav.expanduser()))
    then_pcm = float_to_pcm16(read_wav_16k(args.then_wav.expanduser())) if args.then_wav is not None else None
    lock = threading.Lock()
    cancel = threading.Event()
    state = {"in_speech": False, "silent": 0, "replying": False, "replied": False, "then_sent": False, "loud_int": 0, "reply_at": 0.0}

    def send_pcm(ev: threading.Event, pcm: bytes, delay_ms: float) -> None:
        if delay_ms > 0 and ev.wait(delay_ms / 1000.0):
            return
        state["reply_at"] = time.monotonic()
        chunk_bytes = MAX_BURST_RAW_BYTES if args.burst else max(320, (SAMPLE_RATE * args.chunk_ms // 1000) * 2)
        off = 0
        while off < len(pcm) and not ev.is_set():
            part = pcm[off : off + chunk_bytes]
            _emit(lock, {"type": "audio", "pcm": base64.b64encode(part).decode("ascii"), "sample_rate": SAMPLE_RATE})
            off += len(part)
            if not args.burst and args.speed > 0 and off < len(pcm):
                wait_s = (len(part) / (2 * SAMPLE_RATE)) / args.speed
                if ev.wait(wait_s):
                    return
        if args.burst and ev.wait(len(pcm) / (2 * SAMPLE_RATE)):  # all sent, but the loudspeaker is still busy with it
            return
        if not ev.is_set():
            state["replying"] = False

    def reset() -> None:
        nonlocal cancel
        cancel.set()
        cancel = threading.Event()
        state.update(in_speech=False, silent=0, replying=False, replied=False, then_sent=False, loud_int=0, reply_at=0.0)
        _emit(lock, {"type": "ready"})

    def hello() -> None:
        _emit(lock, {
            "type": "hello",
            "name": args.name,
            "sample_rate": SAMPLE_RATE,
            "abilities": {"transcript_in": False, "transcript_out": False, "asks_core": False, "full_duplex": not args.no_full_duplex},
        })

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "stop":
            cancel.set()
            break
        if kind == "start":
            hello()
            reset()
        elif kind == "reset":
            reset()
        elif kind == "audio":
            pcm = base64.b64decode(msg["pcm"])
            loud = _pcm16_rms(pcm) >= SPEECH_RMS_FLOOR
            if state["replying"] and (args.stop_on_interrupt or args.flush_on_interrupt) and time.monotonic() - state["reply_at"] >= 0.2:
                state["loud_int"] = state["loud_int"] + 1 if loud else 0
                if state["loud_int"] >= 8:  # >= 160 ms loud speech during reply
                    cancel.set()
                    state["replying"] = False
                    if args.flush_on_interrupt:
                        _emit(lock, {"type": "flush"})
                    if then_pcm is not None and not state["then_sent"]:
                        state["then_sent"] = True
                        state["loud_int"] = 0
                        cancel = threading.Event()
                        threading.Thread(target=send_pcm, args=(cancel, then_pcm, args.after_ms), daemon=True).start()
                continue
            if loud:
                state["in_speech"], state["silent"] = True, 0
            elif state["in_speech"] and not state["replied"]:
                state["silent"] += 1
                if state["silent"] >= 10:  # >= 200 ms silence after speech
                    state["replied"], state["replying"] = True, True
                    threading.Thread(target=send_pcm, args=(cancel, reply_pcm, args.delay_ms), daemon=True).start()
    return 0


if __name__ == "__main__":
    sys.exit(main())
