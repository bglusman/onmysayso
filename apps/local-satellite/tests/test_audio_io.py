"""Devices by name, any sample rate, and a cable that is pulled and put back."""

import asyncio
import threading
import time

import numpy as np
import pytest
from satfakes import FakeRoom, noise, until

from local_satellite.audio_io import AudioLost, DeviceInfo, DeviceNotFound, DuplexAudio, Resampler, find_device

SIMULATED_TIME = True  # the room and the satellite share a made-up clock: see satfakes


def dev(i, name, inputs=1, outputs=0, **kw):
    return DeviceInfo(i, name, inputs, outputs, 48000, **kw)


async def test_on_the_made_up_clock_work_takes_no_time_and_waiting_none_of_the_machines():
    began = time.monotonic()
    time.sleep(0.05)  # noqa: ASYNC251 - stands in for a slow machine
    assert time.monotonic() == began
    assert await asyncio.to_thread(threading.current_thread) is threading.current_thread()
    await asyncio.sleep(3600)
    assert time.monotonic() - began == pytest.approx(3600)


def test_a_device_is_found_by_name_and_never_guessed():
    ds = [dev(0, "Built-in Microphone", default_input=True), dev(1, "ACME Phone"), dev(2, "ACME Phone Pro"),
          dev(3, "ACME Phone", 0, 2)]
    assert find_device(ds, "acme phone", output=False).index == 1
    assert find_device(ds, "ACME Phone", output=True).index == 3
    assert find_device(ds, "default", output=False).index == 0
    with pytest.raises(DeviceNotFound):  # unplugged: the one with a longer name is not it
        find_device([d for d in ds if d.index != 1], "ACME Phone", output=False)
    with pytest.raises(DeviceNotFound, match="2 input devices are called"):
        find_device([*ds, dev(4, "ACME Phone")], "ACME Phone", output=False)
    with pytest.raises(DeviceNotFound, match="Connected: 'Built-in Microphone'"):
        find_device(ds, "Other", output=False)


@pytest.mark.parametrize("src", [16000, 24000, 44100, 48000])
@pytest.mark.parametrize("dst", [16000, 24000, 44100, 48000])
def test_resampling_in_small_blocks_keeps_pitch_length_and_level(src, dst):
    tone = (np.sin(2 * np.pi * 440 * np.arange(src) / src) * 16000).astype("<i2").tobytes()
    r = Resampler(src, dst)
    step = src // 100 * 2 + 1  # odd sized blocks: a split sample must not turn into noise
    out = b"".join(r.push(tone[i:i + step]) for i in range(0, len(tone), step)) + r.flush()
    y = np.frombuffer(out, "<i2").astype(float)
    assert abs(len(y) - dst) <= 2
    spectrum = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    assert abs(np.argmax(spectrum) * dst / len(y) - 440) < 2
    mid = y[dst // 4:-dst // 4]
    assert np.sqrt((mid ** 2).mean()) == pytest.approx(16000 / np.sqrt(2), rel=0.02)
    peak = int(np.argmax(spectrum))
    rest = np.delete(spectrum, range(peak - 5, peak + 6))
    assert rest.max() < spectrum[peak] / 1000  # no clicks at block borders


def audio(room, **kw):
    got, states = [], []
    a = DuplexAudio(room, "Desk Mic", "Desk Speaker", on_mic=got.append, on_state=states.append, retry_s=0.05, **kw)
    return a, got, states


@pytest.mark.parametrize(("mic", "speaker"), [(16000, 48000), (48000, 16000), (44100, 24000)])
async def test_a_microphone_and_a_speaker_with_different_rates_work_together(mic, speaker):
    room = FakeRoom(mic_rate=mic, speaker_rate=speaker)
    a, got, _ = audio(room)
    await a.start()
    try:
        said = noise(0.5, 0.3)
        room.speak(said)
        a.play(noise(0.5, 0.3, 24000).tobytes(), 24000)
        await asyncio.wait_for(a.drain(), 3)
        heard = np.abs(room.played) > 0.001
        assert heard.sum() / speaker == pytest.approx(0.5, abs=0.03)
        await until(lambda: room.said_all)
        await asyncio.sleep(0.05)
        x = np.frombuffer(b"".join(got), "<i2").astype(float)
        assert np.sqrt((x ** 2).sum()) == pytest.approx(np.sqrt((said.astype(float) ** 2).sum()), rel=0.15)
    finally:
        await a.close()


async def test_stop_silences_at_once_and_drain_returns():
    room = FakeRoom()
    a, _, _ = audio(room)
    await a.start()
    try:
        a.play(noise(5, 0.3, 24000).tobytes(), 24000)
        await until(room.sounding)
        a.stop()
        await asyncio.wait_for(a.drain(), 0.5)
        await asyncio.sleep(0.06)
        assert not room.sounding()
    finally:
        await a.close()


async def test_a_held_sound_goes_on_where_it_was():
    room = FakeRoom()
    a, _, _ = audio(room)
    await a.start()
    try:
        a.play(noise(0.5, 0.3, 24000).tobytes(), 24000)
        await until(room.sounding)
        a.hold(True)
        await asyncio.sleep(0.06)
        assert not room.sounding()
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(a.drain(), 0.6)  # it is not over
        a.hold(False)
        await until(room.sounding)
        await asyncio.wait_for(a.drain(), 2)
    finally:
        await a.close()


async def test_a_microphone_replugged_while_muted_works_after_the_unmute():
    room = FakeRoom()
    a, got, _ = audio(room)
    await a.start()
    try:
        await a.set_mic(False)
        room.plugged.discard("Desk Mic")
        await asyncio.sleep(0.1)
        await a.set_mic(True)
        await until(lambda: not a.up)
        room.plugged.add("Desk Mic")
        got.clear()
        await until(lambda: a.up and got)
    finally:
        await a.close()


@pytest.mark.parametrize("pulled", ["Desk Mic", "Desk Speaker"])
async def test_an_unplugged_device_is_waited_for_and_found_again_under_a_new_number(pulled):
    room = FakeRoom()
    a, got, states = audio(room)
    await a.start()
    try:
        assert states == [None]
        a.play(noise(5, 0.3, 24000).tobytes(), 24000)
        room.plugged.discard(pulled)
        with pytest.raises(AudioLost):  # a reply cut off by the cable does not count as heard, and does not hang
            await asyncio.wait_for(a.drain(), 3)
        await until(lambda: states[-1] is not None and "no " in states[-1])
        with pytest.raises(AudioLost):
            a.play(b"\0\0", 24000)
        room.order = ["Something Else", "Desk Speaker", "Desk Mic"]
        room.rates["Something Else"] = 48000
        room.plugged.add(pulled)
        await until(lambda: a.up)
        assert states[-1] is None
        got.clear()
        room.speak(noise(0.3, 0.3))
        await until(lambda: any(np.abs(np.frombuffer(b, "<i2")).max(initial=0) > 1000 for b in got))
    finally:
        await a.close()


async def test_a_device_whose_callbacks_stop_without_an_error_is_noticed():
    class Stuck(FakeRoom):
        def open_input(self, dev_, on_audio):
            return super().open_input(dev_, on_audio if self.mic_opens else lambda _b: None)
    room = Stuck()
    a, got, states = audio(room, stall_s=0.2)
    await a.start()
    try:
        await until(lambda: "input device disconnected" in states)
        await until(lambda: a.up and got)
    finally:
        await a.close()


async def test_mute_closes_the_microphone_itself_also_across_a_replug():
    room = FakeRoom()
    a, got, _ = audio(room)
    await a.start()
    try:
        await until(lambda: got)
        await a.set_mic(False)
        got.clear()
        opened = room.mic_opens
        room.plugged.discard("Desk Speaker")
        await until(lambda: not a.up)
        room.plugged.add("Desk Speaker")
        await until(lambda: a.up)
        await asyncio.sleep(0.05)
        assert not got and room.mic_opens == opened
        await a.set_mic(True)
        await until(lambda: got)
    finally:
        await a.close()


async def test_a_microphone_that_will_not_open_after_a_mute_is_waited_for():
    class Busy(FakeRoom):
        busy = False

        def open_input(self, dev_, on_audio):
            if self.busy:
                raise OSError("device busy")
            return super().open_input(dev_, on_audio)
    room = Busy()
    a, got, states = audio(room)
    await a.start()
    try:
        await a.set_mic(False)
        room.busy = True
        await a.set_mic(True)
        await until(lambda: "audio device will not open" in states)
        got.clear()
        room.busy = False
        await until(lambda: a.up and got)
    finally:
        await a.close()


async def test_closing_while_a_device_is_being_opened_leaves_no_stream_behind():
    import time as clock
    opened = []

    class Slow(FakeRoom):
        def open_input(self, dev_, on_audio):
            clock.sleep(0.2 * bool(opened))
            opened.append(super().open_input(dev_, on_audio))
            return opened[-1]
    room = Slow()
    a, _, _ = audio(room)
    await a.start()
    room.plugged.discard("Desk Speaker")
    await until(lambda: not a.up)
    room.plugged.add("Desk Speaker")
    await asyncio.sleep(0.12)
    await a.close()
    assert not any(s.active for s in opened)


async def test_a_name_that_is_not_there_at_the_start_is_an_error_not_a_wait():
    room = FakeRoom()
    a = DuplexAudio(room, "Typo", "Desk Speaker", on_mic=lambda _b: None)
    with pytest.raises(DeviceNotFound, match="Typo"):
        await a.start()
    await a.close()
