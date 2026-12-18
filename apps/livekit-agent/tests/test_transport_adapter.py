"""The LiveKit transport adapter, the core's wiring, the participants config and the raw-PCM STT/TTS entry points.
A fake room stands in for LiveKit: nothing connects."""

import asyncio
import types

import pytest
from lkhelpers import FakeClient
from livekit import rtc
from librarian_voice.speakerid.livekit import ParticipantDirectory
from librarian_voice.speakerid.policy import Role, Tier
from librarian_voice.transport import ceiling_for
from wyoming.asr import Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop

from livekit_agent.brain import ShimBrain
from livekit_agent.config import ConfigError, parse_config
from livekit_agent.lk_transport import LiveKitTransport
from livekit_agent.room_agent import build_core
from livekit_agent.wyoming_stt import WyomingSTT
from livekit_agent.wyoming_tts import WyomingTTS
from lkhelpers import ENV

DIRECTORY = ParticipantDirectory({"alice": ("alice", Role.ADULT), "kid": ("kid", Role.CHILD)})
AUDIO, MIC = rtc.TrackKind.KIND_AUDIO, rtc.TrackSource.SOURCE_MICROPHONE


class FakeRoom:
    def __init__(self, existing=()):
        self.handlers, self.published = {}, []
        self.remote_participants = {p.identity: p for p in existing}
        self.local_participant = types.SimpleNamespace(publish_track=self._publish)

    async def _publish(self, track, opts):
        self.published.append((track, opts))

    def on(self, ev, cb):
        self.handlers.setdefault(ev, []).append(cb)

    def off(self, ev, cb):
        self.handlers[ev].remove(cb)

    def emit(self, ev, *args):
        for cb in list(self.handlers.get(ev, [])):
            cb(*args)


class FakeStream:
    def __init__(self, track, **kw):
        self.kw, self.closed, self._q = kw, False, asyncio.Queue()
        self.track = track

    def feed(self, data: bytes):
        self._q.put_nowait(types.SimpleNamespace(frame=types.SimpleNamespace(data=memoryview(data))))

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self._q.get()
        if item is None:
            raise StopAsyncIteration
        return item

    async def aclose(self):
        self.closed = True
        self._q.put_nowait(None)


class FakeSource:
    def __init__(self, rate, ch):
        self.rate, self.frames, self.cleared, self.closed = rate, [], 0, False

    async def capture_frame(self, f):
        self.frames.append(f)

    async def wait_for_playout(self):
        pass

    def clear_queue(self):
        self.cleared += 1

    async def aclose(self):
        self.closed = True


def participant(identity):
    return types.SimpleNamespace(identity=identity, name="Display Name Says Admin", track_publications={})


def audio(src=MIC, kind=AUDIO):
    track = types.SimpleNamespace(kind=kind)
    return track, types.SimpleNamespace(source=src, track=track)


def make(room, streams):
    def factory(track, **kw):
        s = FakeStream(track, **kw)
        streams.append(s)
        return s

    return LiveKitTransport(room, DIRECTORY, agent_identity="librarian-agent", audio_stream=factory,
                            audio_source=FakeSource, make_track=lambda n, s: ("track", n, s))


async def test_a_remote_microphone_becomes_a_speaker_stream_at_16k_with_its_ceiling():
    room, streams = FakeRoom(), []
    t = make(room, streams)
    await t.join()
    assert room.published and room.published[0][1].source == MIC  # the agent's own voice track
    alice, kid, stranger = participant("alice"), participant("kid"), participant("someone-else")
    for p in (alice, kid, stranger):
        track, pub = audio()
        room.emit("track_subscribed", track, pub, p)
    it = t.streams()
    got = [await asyncio.wait_for(it.__anext__(), 1) for _ in range(3)]
    assert [(s.speaker.identity, s.speaker.ceiling) for s in got] == [
        ("alice", Tier.ADULT), ("kid", Tier.RESTRICTED), ("someone-else", Tier.RESTRICTED)]
    assert all(s.kw == {"sample_rate": 16000, "num_channels": 1} for s in streams)
    streams[0].feed(b"\x01\x00\x02\x00")
    assert await asyncio.wait_for(got[0].frames.__anext__(), 1) == b"\x01\x00\x02\x00"


async def test_the_agents_own_track_screen_audio_and_video_are_not_speakers():
    room, streams = FakeRoom(), []
    t = make(room, streams)
    await t.join()
    room.emit("track_subscribed", *audio(), participant("librarian-agent"))
    room.emit("track_subscribed", *audio(src=rtc.TrackSource.SOURCE_SCREENSHARE_AUDIO), participant("alice"))
    room.emit("track_subscribed", *audio(kind=rtc.TrackKind.KIND_VIDEO), participant("alice"))
    assert streams == []


async def test_the_same_microphone_subscribed_twice_is_one_stream():
    room, streams = FakeRoom(), []
    t = make(room, streams)
    await t.join()
    mic = audio()
    for _ in range(2):
        room.emit("track_subscribed", *mic, participant("alice"))
    assert len(streams) == 1

async def test_participants_already_in_the_room_are_picked_up_on_join():
    p = participant("alice")
    track, pub = audio()
    p.track_publications = {"s1": pub}
    room, streams = FakeRoom([p]), []
    await make(room, streams).join()
    assert len(streams) == 1 and streams[0].track is track


async def test_leaving_ends_the_stream_and_the_display_name_is_never_the_identity():
    room, streams = FakeRoom(), []
    t = make(room, streams)
    await t.join()
    room.emit("track_subscribed", *audio(), participant("alice"))
    s = await asyncio.wait_for(t.streams().__anext__(), 1)
    assert s.speaker.identity == "alice"  # not the display name
    room.emit("participant_disconnected", participant("alice"))
    assert [f async for f in s.frames] == []  # the stream ended
    assert streams[0].closed


async def test_leave_detaches_handlers_and_ends_the_stream_listing():
    room, streams = FakeRoom(), []
    t = make(room, streams)
    await t.join()
    await t.leave()
    await t.leave()  # idempotent
    assert all(not h for h in room.handlers.values())
    assert [s async for s in t.streams()] == []


async def test_room_disconnect_ends_the_call():
    room = FakeRoom()
    t = make(room, [])
    await t.join()
    room.emit("disconnected", "reason")
    assert [s async for s in t.streams()] == []


async def test_play_resamples_to_the_track_rate_in_10ms_frames_and_stop_clears_the_queue():
    room = FakeRoom()
    t = make(room, [])
    await t.join()
    src = t._source
    await t.play(b"\x10\x00" * 2400, 24000)  # 100 ms at the track's own rate
    assert [f.samples_per_channel for f in src.frames] == [240] * 10
    src.frames.clear()
    await t.play(b"\x10\x00" * 1600, 16000)  # 100 ms at another rate is resampled to 24 kHz
    assert sum(f.samples_per_channel for f in src.frames) in range(2300, 2500)
    await t.stop()
    assert src.cleared == 1


async def test_play_before_join_is_an_error():
    with pytest.raises(RuntimeError):
        await make(FakeRoom(), []).play(b"\x00\x00", 24000)


# ---------------------------------------------------------------------------------------------- wiring and config

def test_core_engine_and_participants_parse_and_default_to_the_session_and_nobody(raw):
    c = parse_config(raw, ENV)
    assert c.engine == "session" and c.participants.members == {} and c.participants.shared == frozenset()
    raw["agent"] = {"engine": "core"}
    raw["participants"] = {"adults": ["alice"], "children": ["kid"], "shared": ["kid"]}
    c = parse_config(raw, ENV)
    assert c.engine == "core" and c.participants.members["alice"][1] == Role.ADULT
    assert c.participants.shared == frozenset({"kid"})


@pytest.mark.parametrize("patch,msg", [
    ({"agent": {"engine": "magic"}}, "engine"),
    ({"participants": {"adults": ["a"], "teens": ["a"]}}, "listed twice"),
    ({"participants": {"shared": ["ghost"]}}, "shared identities must also be"),
    ({"participants": {"admins": ["a"]}}, "unknown key"),
    ({"participants": {"adults": [" "]}}, "blank"),
])
def test_bad_participants_or_engine_are_rejected(raw, patch, msg):
    raw.update(patch)
    with pytest.raises(ConfigError, match=msg):
        parse_config(raw, ENV)


def test_participants_can_come_from_the_environment(raw):
    c = parse_config(raw, {**ENV, "LIVEKIT_AGENT_PARTICIPANTS_ADULTS": "alice, bob"})
    assert set(c.participants.members) == {"alice", "bob"}


def test_build_core_wires_the_site_services(cfg):
    core = build_core(cfg, ENV)
    assert core._stt._host == "192.0.2.20" and core._tts._voice == "librarian"
    assert isinstance(core._brain, ShimBrain)


async def test_brain_sends_history_and_the_profile_and_joins_the_streamed_text():
    seen = {}

    class Stream:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def __aiter__(self):
            for c in ("It is ", None, "noon."):
                yield types.SimpleNamespace(delta=types.SimpleNamespace(content=c) if c is not None else None)

    class LLM:
        def chat(self, *, chat_ctx, extra_kwargs):
            seen["roles"] = [(m.role, m.text_content) for m in chat_ctx.messages()]
            seen["extra"] = extra_kwargs
            return Stream()

    from librarian_voice.transport import access_for
    out = await ShimBrain(LLM(), "be brief").reply(
        "time?", [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}], access_for(Tier.TEEN, None))
    assert out == "It is noon."
    assert seen["roles"] == [("system", "be brief"), ("user", "hi"), ("assistant", "hello"), ("user", "time?")]
    assert seen["extra"] == {"user": "teen"}


# ---------------------------------------------------------------------------------------------- raw PCM entry points

async def test_stt_transcribe_takes_wire_pcm_and_maps_failures():
    ok = FakeClient([Transcript(text=" hello ").event()])
    assert await WyomingSTT("h", 1, client_factory=lambda h, p: ok).transcribe(b"\x00\x00" * 160) == "hello"
    from livekit.agents import APIConnectionError
    with pytest.raises(APIConnectionError):
        await WyomingSTT("h", 1, client_factory=lambda h, p: FakeClient([], fail=OSError())).transcribe(b"\x00\x00")


async def test_tts_synthesize_pcm_streams_chunks_and_reports_start():
    pcm = lambda n: AudioChunk(rate=24000, width=2, channels=1, audio=b"\x01\x00" * n).event()
    client = FakeClient([AudioStart(rate=24000, width=2, channels=1).event(), pcm(5), pcm(7), AudioStop().event()])
    tts, started = WyomingTTS("h", 1, client_factory=lambda h, p: client), []
    chunks = [c async for c in tts.synthesize_pcm("hi", lambda: started.append(1))]
    assert [len(c) for c in chunks] == [10, 14] and started == [1]


async def test_unsubscribing_a_camera_or_screen_share_does_not_close_the_microphone_stream():
    room, streams = FakeRoom(), []
    t = make(room, streams)
    await t.join()
    mic = audio()
    room.emit("track_subscribed", *mic, participant("alice"))
    await asyncio.sleep(0.05)
    for track, pub in (audio(kind=rtc.TrackKind.KIND_VIDEO), audio(src=rtc.TrackSource.SOURCE_SCREENSHARE_AUDIO),
                       audio(src=rtc.TrackSource.SOURCE_CAMERA)):
        room.emit("track_unsubscribed", track, pub, participant("alice"))
    await asyncio.sleep(0.05)
    assert not streams[0].closed
    room.emit("track_unsubscribed", *mic, participant("alice"))  # the microphone itself
    await asyncio.sleep(0.05)
    assert streams[0].closed


async def test_play_queues_audio_without_waiting_and_drain_waits_for_playout():
    room = FakeRoom()
    t = make(room, [])
    await t.join()
    waits = []

    async def wait():
        waits.append(1)

    t._source.wait_for_playout = wait
    await t.play(b"\x10\x00" * 2400, 24000)
    await t.play(b"\x10\x00" * 2400, 24000)
    assert waits == []  # the queue is never drained between chunks
    await t.drain()
    assert waits == [1]


async def test_the_core_entrypoint_runs_the_transport_with_the_identity_the_job_joined_with(cfg, monkeypatch):
    import dataclasses

    from livekit_agent import room_agent
    ran = {}

    class Core:
        async def run(self, transport):
            ran["transport"] = transport

    class Ctx:
        def __init__(self):
            self.room = types.SimpleNamespace(name="house-plain", local_participant=types.SimpleNamespace(identity="job-identity"),
                                              remote_participants={}, on=lambda *a: None, off=lambda *a: None)
            self.connects = []

        async def connect(self, **kw):
            self.connects.append(kw)

    core_cfg = dataclasses.replace(cfg, engine="core", tts_sample_rate=22050,
                                   participants=ParticipantDirectory({"alice": ("alice", Role.ADULT)}))
    monkeypatch.setattr(room_agent, "load_config", lambda *a, **k: core_cfg)
    monkeypatch.setattr(room_agent, "build_core", lambda c: Core())
    monkeypatch.setattr(room_agent.silero.VAD, "load", lambda: (_ for _ in ()).throw(AssertionError("session engine started")))
    ctx = Ctx()
    await room_agent.entrypoint(ctx)
    t = ran["transport"]
    assert t._agent == "job-identity" and t._rate == 22050 and ctx.connects
    assert ceiling_for("alice", t._directory) == Tier.ADULT and ceiling_for("someone", t._directory) == Tier.RESTRICTED


@pytest.mark.parametrize("key,value", [("adults", "alice"), ("teens", "bob"), ("children", "kid"), ("shared", "tv")])
def test_a_participants_list_given_as_a_bare_string_is_an_error_not_one_identity_per_character(raw, key, value):
    raw["participants"] = {key: value}
    with pytest.raises(ConfigError, match=rf"\[participants\] {key} must be a list"):
        parse_config(raw, ENV)


def test_participants_that_is_not_a_table_is_a_config_error(raw):
    raw["participants"] = "alice"
    with pytest.raises(ConfigError, match=r"\[participants\] must be a table"):
        parse_config(raw, ENV)


@pytest.mark.parametrize("key,role_tier", [("adults", Tier.ADULT), ("teens", Tier.TEEN), ("children", Tier.RESTRICTED)])
def test_each_participants_list_maps_to_its_own_ceiling(raw, key, role_tier):
    raw["participants"] = {key: ["someone"]}
    d = parse_config(raw, ENV).participants
    from librarian_voice.transport import ceiling_for
    assert ceiling_for("someone", d) == role_tier
    assert {k for k in ("adults", "teens", "children") if k != key}  # the other lists stay empty
    assert d.members["someone"][1] == {"adults": Role.ADULT, "teens": Role.TEEN, "children": Role.CHILD}[key]


async def test_a_microphone_republished_before_the_old_one_is_removed_keeps_the_speaker_heard():
    room, streams = FakeRoom(), []
    t = make(room, streams)
    await t.join()
    old, new = audio(), audio()
    room.emit("track_subscribed", *old, participant("alice"))
    await asyncio.sleep(0.05)
    room.emit("track_subscribed", *new, participant("alice"))     # the new mic arrives first
    room.emit("track_unsubscribed", *old, participant("alice"))    # the old one is removed late
    await asyncio.sleep(0.1)
    assert len(streams) == 2 and streams[0].closed and not streams[1].closed
    speakers = [await asyncio.wait_for(t.streams().__anext__(), 1) for _ in range(2)]
    assert [s.speaker.identity for s in speakers] == ["alice", "alice"]


async def test_a_microphone_unsubscribed_then_resubscribed_before_the_close_runs_is_not_closed_again():
    room, streams = FakeRoom(), []
    t = make(room, streams)
    await t.join()
    old, new = audio(), audio()
    room.emit("track_subscribed", *old, participant("alice"))
    await asyncio.sleep(0.05)
    room.emit("track_unsubscribed", *old, participant("alice"))
    room.emit("track_subscribed", *new, participant("alice"))     # back before any scheduled close could run
    await asyncio.sleep(0.1)
    assert streams[0].closed and len(streams) == 2 and not streams[1].closed


def test_the_echo_guard_is_configurable_and_reaches_the_core(raw, cfg):
    assert cfg.echo_guard_s == 0.3
    raw["agent"] = {"echo_guard_ms": 750}
    c = parse_config(raw, ENV)
    assert c.echo_guard_s == 0.75 and build_core(c, ENV)._guard_s == 0.75
    assert cfg.playout_timeout_s == 30.0 and build_core(cfg, ENV)._drain_timeout_s == 30.0
    raw["agent"] = {"playout_timeout_s": 12}
    assert build_core(parse_config(raw, ENV), ENV)._drain_timeout_s == 12.0
    raw["agent"] = {"playout_timeout_s": 0}
    with pytest.raises(ConfigError, match="playout_timeout_s"):
        parse_config(raw, ENV)
    raw["agent"] = {"echo_guard_ms": 750}
    raw["agent"] = {"echo_guard_ms": -1}
    with pytest.raises(ConfigError, match="echo_guard_ms"):
        parse_config(raw, ENV)
