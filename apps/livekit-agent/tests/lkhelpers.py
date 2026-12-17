"""Shared test data and a fake Wyoming client."""

from wyoming.event import Event

RAW = {
    "livekit": {"url": "ws://192.0.2.10:7880"},
    "rooms": {"names": ["house", "house-plain"]},
    "e2ee": {"default": True, "plaintext_rooms": ["house-plain"], "plaintext_identities": ["owner"]},
    "stt": {"host": "192.0.2.20", "port": 10300},
    "tts": {"host": "192.0.2.20", "port": 10210, "voice": "librarian"},
    "llm": {"base_url": "http://192.0.2.30:11500/v1", "model": "librarian"},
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
