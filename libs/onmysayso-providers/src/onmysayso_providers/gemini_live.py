"""Raw Gemini Live (BidiGenerateContent) websocket session: model, endpoint and the message helpers.

The caller opens the socket (``websockets.connect(URL, additional_headers={"x-goog-api-key": ...})``) and wraps
it in ``Session``; nothing here reads a key.
Privacy: audio sent through this session leaves the house to Google.
"""

from __future__ import annotations

import base64
import json
import os

MODEL = os.environ.get("GEMINI_LIVE_MODEL", "gemini-4-live")
URL = ("wss://generativelanguage.googleapis.com/ws/"
       "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent")


class Session:
    """Minimal raw BidiGenerateContent websocket client (the google-genai SDK 404'd intermittently on connect)."""

    def __init__(self, ws) -> None:
        self.ws = ws

    async def send(self, obj: dict) -> None:
        await self.ws.send(json.dumps(obj))

    async def audio(self, data: bytes) -> None:
        await self.send({"realtimeInput": {"audio": {"data": base64.b64encode(data).decode(),
                                                     "mimeType": "audio/pcm;rate=16000"}}})

    async def end(self) -> None:
        await self.send({"realtimeInput": {"audioStreamEnd": True}})
