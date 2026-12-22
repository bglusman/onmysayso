"""Shared test data and a fake Wyoming client."""

import asyncio
import types

from livekit import rtc
from wyoming.event import Event

RAW = {
    "livekit": {"url": "ws://192.0.2.10:7880"},
    "rooms": {"names": ["house", "house-plain"]},
    "e2ee": {"default": True, "plaintext_rooms": ["house-plain"], "plaintext_identities": ["owner"]},
    "stt": {"host": "192.0.2.20", "port": 10300},
    "tts": {"host": "192.0.2.20", "port": 10210, "voice": "librarian"},
    "llm": {"base_url": "http://192.0.2.30:11500/v1", "model": "librarian"},
    "agent": {"engine": "session", "brain": "shim"},
}
ENV = {"LIVEKIT_E2EE_KEY": "test-shared-key", "LIVEKIT_API_KEY": "devkey", "LIVEKIT_API_SECRET": "x" * 40}


class FakeClient:
    """A Wyoming client that records writes and replays scripted events."""

    def __init__(self, replies: list[Event], fail: Exception | None = None):
        self.replies, self.sent, self.fail = list(replies), [], fail

    async def __aenter__(self):
        if self.fail:
            raise self.fail
        return self

    async def __aexit__(self, *a):
        return False

    async def write_event(self, event):
        self.sent.append(event)

    async def read_event(self):
        return self.replies.pop(0) if self.replies else None


AUDIO, MIC = rtc.TrackKind.KIND_AUDIO, rtc.TrackSource.SOURCE_MICROPHONE


class FakeRoom:
    def __init__(self, existing=()):
        self.handlers, self.published = {}, []
        self.remote_participants = {p.identity: p for p in existing}
        self.local_participant = types.SimpleNamespace(publish_track=self._publish)
        self.disconnected = False

    async def _publish(self, track, opts):
        self.published.append((track, opts))

    def on(self, ev, cb):
        self.handlers.setdefault(ev, []).append(cb)

    def off(self, ev, cb):
        self.handlers[ev].remove(cb)

    async def disconnect(self):
        self.disconnected = True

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


