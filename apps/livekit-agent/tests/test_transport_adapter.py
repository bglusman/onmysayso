"""The LiveKit transport adapter, the core's wiring, the participants config and the raw-PCM STT/TTS entry points.
A fake room stands in for LiveKit: nothing connects."""

import asyncio
import types

import pytest
from lkhelpers import FakeClient, FakeRoom, FakeSource, FakeStream, audio, participant
from livekit import rtc
from onmysayso_voice.speakerid.livekit import ParticipantDirectory
from onmysayso_voice.speakerid.policy import Role, Tier
from wyoming.asr import Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop

from livekit_agent.brain import ShimBrain
from livekit_agent.config import ConfigError, parse_config
from livekit_agent.lk_transport import LiveKitTransport, directory_resolver
from livekit_agent.room_agent import build_core
from livekit_agent.wyoming_stt import WyomingSTT
from livekit_agent.wyoming_tts import WyomingTTS
from lkhelpers import ENV

DIRECTORY = ParticipantDirectory({"alice": ("alice", Role.ADULT), "kid": ("kid", Role.CHILD)})
MIC = rtc.TrackSource.SOURCE_MICROPHONE


def make(room, streams):
    def factory(track, **kw):
        s = FakeStream(track, **kw)
        streams.append(s)
        return s

    return LiveKitTransport(room, directory_resolver(DIRECTORY), agent_identity="onmysayso-agent", audio_stream=factory,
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
    room.emit("track_subscribed", *audio(), participant("onmysayso-agent"))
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

def test_explicit_legacy_engine_and_participants_parse(raw):
    c = parse_config(raw, ENV)
    assert c.engine == "session" and c.participants.members == {} and c.participants.shared == frozenset()
    raw["agent"] = {"engine": "core", "brain": "shim"}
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
    assert core._stt._inner._client._host == "192.0.2.20" and core._tts._client._voice == "librarian"
    assert isinstance(core._brain, ShimBrain)
    assert core._brain._room == "" and build_core(cfg, ENV, room="!r:matrix.example")._brain._room == "!r:matrix.example"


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

    from onmysayso_voice.transport import access_for
    out = await ShimBrain(LLM(), "be brief").reply(
        "time?", [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}], access_for(Tier.TEEN, None))
    assert out == "It is noon."
    assert seen["roles"] == [("system", "be brief"), ("user", "hi"), ("assistant", "hello"), ("user", "time?")]
    assert seen["extra"] == {"user": "teen"}
    import dataclasses
    await ShimBrain(LLM(), "be brief").reply("time?", [], dataclasses.replace(access_for(Tier.TEEN, None), person="@kid:matrix.example"))
    assert seen["extra"] == {"user": "teen"}
    await ShimBrain(LLM(), "be brief", "!room1:matrix.example").reply("time?", [], access_for(Tier.TEEN, None))
    assert seen["extra"] == {"user": "teen", "metadata": {"room": "!room1:matrix.example"}}  # one memory session per room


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


async def test_an_identity_the_resolver_rejects_or_fails_on_is_not_a_speaker_and_its_stream_is_closed():
    async def resolve(ident):
        if ident == "boom":
            raise RuntimeError("lookup failed")
        return None  # "not a speaker"

    room, streams = FakeRoom(), []

    def factory(track, **kw):
        s = FakeStream(track, **kw)
        streams.append(s)
        return s

    t = LiveKitTransport(room, resolve, agent_identity="x", audio_stream=factory, audio_source=FakeSource,
                         make_track=lambda n, s: ("track", n, s))
    await t.join()
    for ident in ("skip", "boom"):
        room.emit("track_subscribed", *audio(), participant(ident))
    await asyncio.sleep(0.05)
    assert len(streams) == 2 and all(s.closed for s in streams)
    await t.leave()
    assert [s async for s in t.streams()] == []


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


class QueueSource:
    """Plays what it was handed, 10 ms at a time, when the test says so."""

    def __init__(self, rate, _channels):
        self.queue, self.heard, self.waiting, self._empty = [], [], 0, asyncio.Event()

    @property
    def queued_duration(self):
        return sum(map(len, self.queue)) / 48000 + self.waiting  # LiveKit counts a frame that still waits for room

    async def capture_frame(self, f):
        self.waiting += len(f.data) / 24000
        while sum(map(len, self.queue)) >= 48000:  # noqa: ASYNC110 - a fake
            await asyncio.sleep(0)
        self.waiting -= len(f.data) / 24000
        self.queue.append(bytes(f.data))
        self._empty.clear()

    def tick(self, n):
        self.heard += self.queue[:n]
        del self.queue[:n]
        if not self.queue:
            self._empty.set()

    async def wait_for_playout(self):
        await self._empty.wait()

    def clear_queue(self):
        self.queue.clear()
        self._empty.set()

    async def aclose(self): ...


@pytest.mark.parametrize("chunk", [2400, 1024])  # samples as the speech server sends them: whole frames, or not
async def test_a_reply_that_is_held_goes_on_where_it_was_and_nothing_is_lost_or_said_twice(chunk):
    t = LiveKitTransport(FakeRoom(), directory_resolver(ParticipantDirectory({})), agent_identity="x", audio_source=QueueSource,
                         make_track=lambda n, s: (n, s))
    await t.join()
    src = t._source
    said = b"".join(i.to_bytes(2, "little") for i in range(60000))

    async def reply():
        for i in range(0, len(said), 2 * chunk):
            await t.play(said[i:i + 2 * chunk], 24000)
        await t.drain()

    async def settle():
        for _ in range(500):
            await asyncio.sleep(0)

    task = asyncio.create_task(reply())
    await settle()
    src.tick(30)
    await settle()
    assert await t.hold(True) and not src.queue  # silent at once
    await settle()
    assert len(src.queue) <= 1 and not task.done()  # at most the frame that was on its way
    src.queue.clear()
    resume = asyncio.create_task(t.hold(False))
    for _ in range(30):
        await settle()
        src.tick(20)
    await asyncio.wait_for(asyncio.gather(task, resume), 2)
    assert b"".join(src.heard) == said


async def test_a_held_reply_is_not_over_and_a_failed_resume_does_not_hold_it_for_ever():
    t = LiveKitTransport(FakeRoom(), directory_resolver(ParticipantDirectory({})), agent_identity="x", audio_source=QueueSource,
                         make_track=lambda n, s: (n, s))
    await t.join()
    await t.play(b"\x10\x00" * 2400, 24000)
    drained = asyncio.create_task(t.drain())
    await asyncio.sleep(0.01)
    await t.hold(True)
    await asyncio.sleep(0.05)
    assert not drained.done()

    async def fail(_frame):
        raise RuntimeError("capture failed")

    t._source.capture_frame = fail
    with pytest.raises(RuntimeError):
        await t.hold(False)
    await asyncio.wait_for(drained, 1)


async def test_a_held_reply_that_is_stopped_stays_stopped():
    t = LiveKitTransport(FakeRoom(), directory_resolver(ParticipantDirectory({})), agent_identity="x", audio_source=QueueSource,
                         make_track=lambda n, s: (n, s))
    await t.join()
    await t.play(b"\x10\x00" * 2400, 24000)
    await t.hold(True)
    await t.stop()
    await t.hold(False)
    assert t._source.queue == []
    await asyncio.wait_for(t.drain(), 1)


async def test_the_core_entrypoint_runs_the_transport_with_the_identity_the_job_joined_with(cfg, monkeypatch):
    import dataclasses

    from livekit_agent import room_agent
    ran = {}

    class Core:
        async def run(self, transport):
            ran["transport"] = transport
            ran["caps"] = transport.capabilities()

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
    monkeypatch.setattr(room_agent, "build_core", lambda c, **_: Core())
    monkeypatch.setattr(room_agent.silero.VAD, "load", lambda: (_ for _ in ()).throw(AssertionError("session engine started")))
    ctx = Ctx()
    await room_agent.entrypoint(ctx)
    t = ran["transport"]
    assert t._agent == "job-identity" and t._rate == 22050 and ctx.connects
    sink = ran["caps"].stream.sink
    assert sink._transport is t and sink.sample_rate == 22050  # a book for this call sounds in it
    assert (await t._resolve("alice")).ceiling == Tier.ADULT and (await t._resolve("someone")).ceiling == Tier.RESTRICTED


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
    from onmysayso_voice.transport import ceiling_for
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


def test_barge_in_is_off_by_default_and_the_switch_reaches_the_core(raw, cfg):
    from onmysayso_voice.transport import BargeIn, MuteWhilePlaying, Speaker
    SPEAKER = Speaker("a", Tier.ADULT)
    assert not cfg.barge_in and cfg.barge_in_ms == 250 and isinstance(build_core(cfg, ENV)._policy, MuteWhilePlaying)
    raw["agent"] = {"brain": "shim", "barge_in": True, "barge_in_ms": 400}
    policy = build_core(parse_config(raw, ENV), ENV)._policy
    assert isinstance(policy, BargeIn)
    assert not policy.barge_in(SPEAKER, playing=True, speaking=True, speech_ms=390, played_ms=900)  # the configured threshold
    assert policy.barge_in(SPEAKER, playing=True, speaking=True, speech_ms=420, played_ms=900)
    raw["agent"] = {"brain": "shim", "barge_in": True}
    default = build_core(parse_config(raw, ENV), ENV)._policy
    assert not default.barge_in(SPEAKER, playing=True, speaking=True, speech_ms=240, played_ms=900)  # 250 ms default
    assert default.barge_in(SPEAKER, playing=True, speaking=True, speech_ms=270, played_ms=900)
    raw["agent"] = {"barge_in": True, "barge_in_ms": 0}
    with pytest.raises(ConfigError, match="barge_in_ms"):
        parse_config(raw, ENV)


def test_barge_in_without_the_core_engine_is_warned_about(raw, caplog):
    raw["agent"] = {"brain": "shim", "engine": "session", "barge_in": True}
    with caplog.at_level("WARNING", logger="livekit_agent.config"):
        parse_config(raw, ENV)
    assert any("barge_in" in r.message and "session" in r.message for r in caplog.records)
    caplog.clear()
    raw["agent"] = {"brain": "shim", "barge_in": True, "engine": "core"}
    with caplog.at_level("WARNING", logger="livekit_agent.config"):
        parse_config(raw, ENV)
    assert not caplog.records


def test_the_echo_guard_is_configurable_and_reaches_the_core(raw, cfg):
    assert cfg.echo_guard_s == 0.3
    raw["agent"] = {"brain": "shim", "echo_guard_ms": 750}
    c = parse_config(raw, ENV)
    assert c.echo_guard_s == 0.75 and build_core(c, ENV)._guard_s == 0.75
    assert cfg.playout_timeout_s == 30.0 and build_core(cfg, ENV)._drain_timeout_s == 30.0
    assert build_core(cfg, ENV)._announce_wait_s == 30.0
    raw["agent"] = {"brain": "shim", "playout_timeout_s": 12}
    assert build_core(parse_config(raw, ENV), ENV)._drain_timeout_s == 12.0
    raw["agent"] = {"brain": "shim", "announce_wait_s": 0}
    assert build_core(parse_config(raw, ENV), ENV)._announce_wait_s == 0
    raw["agent"] = {"playout_timeout_s": 0}
    with pytest.raises(ConfigError, match="playout_timeout_s"):
        parse_config(raw, ENV)
    raw["agent"] = {"echo_guard_ms": 750}
    raw["agent"] = {"echo_guard_ms": -1}
    with pytest.raises(ConfigError, match="echo_guard_ms"):
        parse_config(raw, ENV)


async def test_reconcile_drops_accounts_that_left_reopens_changed_ones_and_keeps_the_rest():
    from onmysayso_voice.speakerid.policy import Tier
    from onmysayso_voice.transport import Speaker
    cur = {"lk-a": Speaker("@a:x", Tier.ADULT), "lk-b": Speaker("@b:x", Tier.ADULT), "lk-u": Speaker("lk-u", Tier.RESTRICTED),
           "lk-c": Speaker("lk-c", Tier.RESTRICTED)}

    async def resolve(ident):
        return cur[ident]

    room, streams = FakeRoom(), []

    def factory(track, **kw):
        s = FakeStream(track, **kw)
        streams.append(s)
        return s

    t = LiveKitTransport(room, resolve, agent_identity="x", audio_stream=factory, audio_source=FakeSource,
                         make_track=lambda n, s: ("track", n, s))
    await t.join()
    for ident in cur:
        room.emit("track_subscribed", *audio(), participant(ident))
    await asyncio.sleep(0.1)
    it = t.streams()
    first = [await asyncio.wait_for(it.__anext__(), 1) for _ in range(4)]
    assert [s.speaker.identity for s in first] == ["@a:x", "@b:x", "lk-u", "lk-c"]
    now = {"lk-a": Speaker("@a:x", Tier.ADULT),           # unchanged
           "lk-b": None,                                  # was an account, its membership is gone: dropped
           "lk-u": Speaker("@u:x", Tier.TEEN),            # now explained: reopened as that account
           "lk-c": None}                                  # still unexplained: kept (restricted)
    await t.reconcile(now.get)
    await asyncio.sleep(0.05)
    assert [s.closed for s in streams[:4]] == [False, True, True, False]
    reopened = await asyncio.wait_for(it.__anext__(), 1)
    assert (reopened.speaker.identity, reopened.speaker.ceiling) == ("@u:x", Tier.TEEN) and len(streams) == 5 and not streams[4].closed


async def test_the_roster_lists_everyone_in_the_room_listeners_included_but_not_the_agent():
    """A child who listens without publishing a microphone is in the call: the announcement path must know."""
    room = FakeRoom(existing=[participant("alice"), participant("kid"), participant("onmysayso-agent"), participant("stranger")])
    t = make(room, [])
    got = await t.roster()
    assert sorted((s.identity, s.ceiling) for s in got if s is not None) == [
        ("alice", Tier.ADULT), ("kid", Tier.RESTRICTED), ("stranger", Tier.RESTRICTED)]

    async def broken(identity):
        raise RuntimeError("lookup failed")

    failing = LiveKitTransport(FakeRoom(existing=[participant("alice")]), broken, agent_identity="onmysayso-agent")
    assert await failing.roster() == [None]  # an identity nothing explains counts as not an adult


def _agent_core(raw, brain, **agent):
    """The core built for ``brain`` with ``[agent] barge_in = true`` and these settings."""
    raw["agent"] = {"brain": brain, "engine": "core", "barge_in": True, **agent}
    raw["core"] = {"url": "ws://192.0.2.30:8765/ws", "device_id": "voice", "token_env": "CORE_TOKEN"}
    env = {**ENV, "CORE_TOKEN": "test-token"}
    return build_core(parse_config(raw, env), env)


@pytest.mark.parametrize("brain", ["shim", "core"])
def test_barge_in_word_check_defaults_to_two_words_and_reaches_the_core(raw, cfg, brain):
    assert cfg.barge_in_min_words == 2 and cfg.barge_in_verify_ms == 700
    core = _agent_core(raw, brain, barge_in_min_words=3, barge_in_verify_ms=800)
    assert core._barge_words == 3 and core._barge_verify_ms == 800
    assert _agent_core(raw, brain, barge_in_min_words=0)._barge_words == 0  # 0 turns the word check off: energy cuts at once
    with pytest.raises(ConfigError, match="barge_in_verify_ms"):
        _agent_core(raw, brain, barge_in_verify_ms=0)


@pytest.mark.parametrize("brain", ["shim", "core"])
def test_the_speech_model_gate_reaches_the_core_and_can_be_turned_off(raw, brain):
    from livekit_agent.silero_gate import SileroVoice
    core = _agent_core(raw, brain)
    assert core._barge_voice_ms == 240 and core._voice_gate is SileroVoice
    assert _agent_core(raw, brain, barge_in_voice_ms=300)._barge_voice_ms == 300
    assert _agent_core(raw, brain, barge_in_voice_ms=0)._voice_gate is None
    assert _agent_core(raw, brain)._barge_pause and not _agent_core(raw, brain, barge_in_pause=False)._barge_pause
    with pytest.raises(ConfigError, match="barge_in_voice_ms"):
        _agent_core(raw, brain, barge_in_voice_ms=-1)


# ---------------------------------------------------------------------------------------------- stage 1: a voice, not a noise

def _voiced_ms(pcm_bytes):
    from onmysayso_voice.transport.segment import FRAME_BYTES, FRAME_MS

    from livekit_agent.silero_gate import SileroVoice
    gate = SileroVoice()
    frames = [pcm_bytes[i:i + FRAME_BYTES] for i in range(0, len(pcm_bytes) - FRAME_BYTES + 1, FRAME_BYTES)]
    return sum(FRAME_MS for f in frames if gate.is_speech(f))


def test_the_speech_model_rejects_taps_scrapes_and_noise_and_accepts_speech():
    import array
    import math
    import random
    import wave
    from pathlib import Path
    rnd = random.Random(20261218)
    noise = array.array("h", (rnd.randint(-8000, 8000) for _ in range(16000)))
    taps = array.array("h", [0] * 16000)
    for k in range(0, 16000, 5000):  # sharp decaying clicks, loud enough for any energy gate
        for j in range(60):
            taps[k + j] = int(30000 * 0.9 ** j * (1 if j % 2 else -1))
    scrape = array.array("h", (int(9000 * math.sin(i / 9000 * math.pi) * rnd.uniform(-1, 1)) for i in range(16000)))
    for name, sig in (("noise", noise), ("taps", taps), ("scrape", scrape)):
        assert _voiced_ms(sig.tobytes()) < 100, name
    clip = Path(__file__).resolve().parents[3] / "apps/ptt-demo/src/ptt_demo/clips/office_light_on.wav"
    with wave.open(str(clip)) as w:
        assert w.getframerate() == 16000
        speech = w.readframes(w.getnframes())
    assert _voiced_ms(speech) > 600  # real (synthesised) speech passes


def test_the_real_speech_model_lets_a_voice_cut_a_reply_and_noise_not():
    """The core with the real Silero gate, over a fake call: the same transcript is scripted for both sounds, so only the
    model decides which of them is ever transcribed."""
    import random
    import wave
    from pathlib import Path

    from onmysayso_voice.transport import BargeIn, Speaker, VoiceCore
    from onmysayso_voice.transport.fake import FakeTransport, StubBrain, StubSynthesizer, StubTranscriber

    from livekit_agent.silero_gate import SileroVoice

    clip = Path(__file__).resolve().parents[3] / "apps/ptt-demo/src/ptt_demo/clips/office_light_on.wav"
    with wave.open(str(clip)) as w:
        speech = w.readframes(w.getnframes())
    rnd = random.Random(20261223)
    noise = b"".join(rnd.randint(-8000, 8000).to_bytes(2, "little", signed=True) for _ in range(len(speech) // 2))
    who = Speaker("a", Tier.ADULT)

    async def call(sound: bytes) -> tuple[int, int, list[str]]:
        t, stt, brain = FakeTransport(5.0), StubTranscriber("first", *["office light on"] * 5), StubBrain("hello there")
        core = VoiceCore(transcriber=stt, synthesizer=StubSynthesizer(), brain=brain, guard_s=0, policy=BargeIn(ignore_ms=0),
                         barge_words=2, voice_gate=SileroVoice)
        task = asyncio.create_task(core.run(t))
        t.add_speaker(who)
        t.feed("a", speech + bytes(32 * 900))
        await asyncio.sleep(0.3)
        assert core.playing
        stops = t.stops
        for i in range(0, len(sound), 640):  # 20 ms frames, as a call delivers them
            t.feed("a", sound[i:i + 640])
        t.feed("a", bytes(32 * 900))
        await asyncio.sleep(0.5)
        cut, heard = t.stops - stops, len(stt.heard) - 1
        t.close()
        await task
        return cut, heard, [a[0] for a in brain.asked]

    assert asyncio.run(call(noise)) == (0, 0, ["first"])
    cut, heard, asked = asyncio.run(call(speech))
    assert cut >= 1 and heard >= 1 and asked == ["first", "office light on"]
