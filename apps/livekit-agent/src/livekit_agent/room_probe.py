"""Spoken end-to-end probe: join a room as a synthetic participant, say one TTS-generated question, and time the reply.

    livekit-agent-probe --config site.toml [--room house] [--identity probe] [--text "..."]

Reports the latency from the end of the question to the first reply audio, the reply's length, a transcript of the
reply (through the configured STT, to prove it is intelligible) and this process's CPU time. It joins as a normal
participant, so it exercises the same E2EE path as a browser. It never calls any device tool: the room agent has none.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from livekit import rtc
from livekit.agents import APIConnectOptions

from onmysayso_client.settings import ConfigError
from livekit_agent.config import Config, load_config
from livekit_agent.encryption import encryption_for
from livekit_agent.token import mint
from livekit_agent.wyoming_stt import WyomingSTT
from livekit_agent.wyoming_tts import WyomingTTS

DEFAULT_TEXT = "Please tell me one short fun fact about libraries."
SILENCE_RMS = 200.0          # 16-bit units; below this a frame counts as silence
END_SILENCE_S = 1.5          # silence after reply audio that ends the reply
LEAD_S, TAIL_S = 1.0, 2.0    # silence before and after the question (the tail lets the agent's VAD close the turn)


@dataclass
class Result:
    first_audio_s: float | None   # question end -> first reply audio
    reply_s: float                # reply audio length
    transcript: str
    cpu_s: float                  # this process's CPU time for the whole run


def stage(msg: str) -> None:
    print(f"[probe {time.monotonic() % 1000:8.2f}] {msg}", file=sys.stderr, flush=True)


def rms(frame: rtc.AudioFrame) -> float:
    pcm = np.frombuffer(frame.data, dtype="<i2").astype(np.float64)
    return float(np.sqrt(np.mean(pcm ** 2))) if pcm.size else 0.0


async def synth(cfg: Config, text: str) -> list[rtc.AudioFrame]:
    if cfg.tts is None:
        raise SystemExit("the room probe needs [tts]: it does not use a hosted voice")
    tts = WyomingTTS(cfg.tts.host, cfg.tts.port, voice=cfg.tts_voice, sample_rate=cfg.tts_sample_rate)
    return [ev.frame async for ev in tts.synthesize(text)]


async def speak(source: rtc.AudioSource, frames: list[rtc.AudioFrame], rate: int) -> float:
    """Publish lead silence, the question, tail silence, paced in real time; return the monotonic time speech ended."""
    def silence(seconds: float) -> rtc.AudioFrame:
        n = int(rate * seconds)
        return rtc.AudioFrame(bytes(n * 2), rate, 1, n)
    await source.capture_frame(silence(LEAD_S))
    for f in frames:
        await source.capture_frame(f)
    await source.wait_for_playout()
    ended = time.monotonic()
    await source.capture_frame(silence(TAIL_S))
    return ended


async def listen(stream: rtc.AudioStream, after: asyncio.Future[float]) -> tuple[float | None, list[rtc.AudioFrame]]:
    """Collect agent audio. Returns (monotonic time of the first audible frame after the question, all audible frames)."""
    first: float | None = None
    got: list[rtc.AudioFrame] = []
    last_loud = time.monotonic()
    async for ev in stream:
        now = time.monotonic()
        if rms(ev.frame) >= SILENCE_RMS:
            last_loud = now
            if after.done() and first is None:
                first = now
            if first is not None:
                got.append(ev.frame)
        elif first is not None and now - last_loud > END_SILENCE_S:
            break
    return first, got


async def run(cfg: Config, identity: str, room_name: str, text: str, environ: dict[str, str] | None = None,
              report: Callable[[Result], None] | None = None) -> Result:
    cpu0 = time.process_time()
    token = mint(cfg, identity, room_name, environ)
    enc = encryption_for(cfg, room_name, environ)
    question = await synth(cfg, text)
    room = rtc.Room()
    agent_audio: asyncio.Future[rtc.RemoteAudioTrack] = asyncio.get_running_loop().create_future()

    @room.on("track_subscribed")
    def _sub(track: rtc.Track, pub: rtc.RemoteTrackPublication, p: rtc.RemoteParticipant) -> None:
        if track.kind == rtc.TrackKind.KIND_AUDIO and not agent_audio.done():
            agent_audio.set_result(track)  # type: ignore[arg-type]

    await room.connect(cfg.livekit_url, token, rtc.RoomOptions(encryption=enc))
    stage("connected")
    try:
        source = rtc.AudioSource(cfg.tts_sample_rate, 1)
        await room.local_participant.publish_track(rtc.LocalAudioTrack.create_audio_track("probe-mic", source),
                                                   rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE))
        track = await asyncio.wait_for(agent_audio, timeout=60)  # the agent publishes once its session has started
        stage("agent audio track subscribed")
        await asyncio.sleep(1.0)
        ended: asyncio.Future[float] = asyncio.get_running_loop().create_future()
        listener = asyncio.create_task(listen(rtc.AudioStream(track, sample_rate=cfg.tts_sample_rate), ended))
        ended.set_result(await speak(source, question, cfg.tts_sample_rate))
        stage("question sent")
        first, frames = await asyncio.wait_for(listener, timeout=60)
        stage("reply received")
        reply = b"".join(bytes(f.data) for f in frames)
        transcript = ""
        if reply:
            stt = WyomingSTT(cfg.stt.host, cfg.stt.port, language=cfg.stt_language)
            event = await stt._recognize_impl([rtc.AudioFrame(reply, cfg.tts_sample_rate, 1, len(reply) // 2)],
                                              conn_options=APIConnectOptions())
            transcript = event.alternatives[0].text
        result = Result(None if first is None else first - ended.result(), len(reply) / 2 / cfg.tts_sample_rate,
                        transcript, time.process_time() - cpu0)
        if report is not None:
            report(result)  # before disconnect: the native SDK has aborted the process there
        return result
    finally:
        await room.disconnect()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    p.add_argument("--config", default=None)
    p.add_argument("--room", default=None)
    p.add_argument("--identity", default="probe")
    p.add_argument("--text", default=DEFAULT_TEXT)
    a = p.parse_args(argv)
    try:
        cfg = load_config(a.config)
        room = a.room or cfg.rooms[0]
        def show(r: Result) -> None:
            print(f"room={room} e2ee={cfg.e2ee_for(room)} first_audio_s={r.first_audio_s} reply_s={r.reply_s:.2f} "
                  f"client_cpu_s={r.cpu_s:.2f}", flush=True)
            print(f"reply transcript: {r.transcript!r}", flush=True)
        asyncio.run(run(cfg, a.identity, room, a.text, report=show))
    except ConfigError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
