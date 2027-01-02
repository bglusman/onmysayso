"""The satellite process of the measurement: the real ``local_satellite`` session, its real Wyoming and core clients,
a fake sound device and wake detector. Says the wake phrase and a request ``turns`` times, one after the other.

Started by ``evals.perf.run``; the speech-to-text fake there decides what each request says."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps" / "local-satellite" / "tests"))

from satfakes import SPEECH_LEVEL, WAKE_LEVEL, FakeRoom, _Stream, config, noise, parts, until  # type: ignore[import-not-found]

from local_satellite import audio_io
from local_satellite.session import Session


class _Room(FakeRoom):
    """The test room keeps every sample it ever played, copying them all each 10 ms: its memory grows by tens of MB a
    request and would be counted as the satellite's. This one keeps only what is needed to hear whether it is playing."""

    def open_output(self, dev, fill):
        n = dev.rate * audio_io.BLOCK_MS // 1000

        def tick() -> None:
            loud = bool(np.abs(np.frombuffer(fill(n), "<i2").astype(np.int32)).max(initial=0) > 327)
            self.play_log.append((time.monotonic(), loud))
            del self.play_log[:-20]
        return _Stream(self, dev.name, tick)


class _Turns(logging.Handler):
    count = 0

    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage().startswith("voice_turn "):
            self.count += 1


async def run(a: argparse.Namespace) -> None:
    audio_io.STALL_S = 15.0  # as its own tests do: a loaded machine holding the fake device back is not an unplugged cable
    done = _Turns()
    logging.getLogger("onmysayso_voice").addHandler(done)
    room = _Room()
    cfg = config(core={"url": a.core}, stt={"port": a.stt}, tts={"port": a.tts})
    session = Session(cfg, room, **parts(environ={"SAT_TOKEN": a.token}))
    task = asyncio.create_task(session.run())
    try:
        await until(lambda: session._core_problem is None, 60)
        request = np.concatenate([noise(0.3, WAKE_LEVEL), noise(0.5, SPEECH_LEVEL), np.zeros(16000, "<i2")])
        for turn in range(1, a.turns + 1):
            room.speak(request)
            await until(lambda n=turn: done.count >= n and not session._playing and not room.sounding(0.3), 60)
            await asyncio.sleep(0.6)  # the satellite does not listen for guard_ms after its own reply
    finally:
        session.quit()
        await asyncio.wait_for(task, 30)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("--core", "--token"):
        p.add_argument(name, required=True)
    for name in ("--stt", "--tts", "--turns"):
        p.add_argument(name, type=int, required=True)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    asyncio.run(run(a))


if __name__ == "__main__":
    main()
