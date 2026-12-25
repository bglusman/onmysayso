"""The real wake word and voice activity models on synthetic speech from the repo. Skipped where the model files are absent (CI)."""

import asyncio
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import soxr
from satfakes import Brain, FakeRoom, Stt, Tts, config, until

from onmysayso_voice.wakeword import KWS_DIR, SILERO_VAD, VENDOR
from local_satellite.session import Session

CLIPS = Path(__file__).parents[2] / "ptt-demo" / "src" / "ptt_demo" / "clips"
pytestmark = pytest.mark.skipif(not (KWS_DIR / "tokens.txt").exists() or not SILERO_VAD.exists(), reason="models not on this machine")


def clip(name):
    x, rate = sf.read(CLIPS / f"{name}.wav", dtype="float32")
    return (soxr.resample(x, rate, 16000) * 32767).astype("<i2")


@pytest.mark.parametrize(("mic", "speaker"), [(48000, 48000), (44100, 16000), (16000, 24000)])
async def test_the_wake_phrase_is_heard_through_any_rate_and_other_talk_stays_in_memory(mic, speaker):
    room, stt, brain = FakeRoom(mic_rate=mic, speaker_rate=speaker), Stt("Librarian, set a timer for one minute."), Brain()
    s = Session(config(listening={"models_dir": str(VENDOR)}), room, stt=stt, tts=Tts(), brain=brain, environ={}, retry_s=0.05)
    task = asyncio.create_task(s.run())
    try:
        await until(lambda: s.transport.audio.up)
        pause = np.zeros(16000, "<i2")
        room.speak(np.concatenate([pause, clip("weather"), pause]))
        await until(lambda: room.said_all, 12)
        await asyncio.sleep(0.2)
        assert s.gate.wakes == 0 and stt.heard == []
        said = clip("timer_1min")
        room.speak(np.concatenate([said, pause, pause]))
        await until(lambda: brain.asked, 12)
        assert brain.asked == ["set a timer for one minute."]
        assert len(stt.heard[0]) / 2 == pytest.approx(len(said), rel=0.35)  # the whole sentence, phrase included, and little else
    finally:
        s.quit()
        await asyncio.wait_for(task, 10)
