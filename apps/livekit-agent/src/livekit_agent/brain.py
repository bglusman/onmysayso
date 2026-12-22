"""The core's ``Brain``: one request to the shim's OpenAI-compatible endpoint (the same LLM client the session uses)."""

from __future__ import annotations

from typing import Any

from livekit.agents.llm import ChatContext
from librarian_voice.speakerid.access import TurnAccess


class ShimBrain:
    """``llm`` is a ``livekit.plugins.openai.LLM`` built from the validated ``[llm]`` section, so the house-network rule
    applies to this path too. The turn's profile travels as the request's ``user`` field for the shim to use.
    What a room turn may do is the shim's SHIM_ROOM_POLICY."""

    def __init__(self, llm: Any, instructions: str, room: str = "") -> None:
        self._llm, self._instructions, self._room = llm, instructions, room

    def _request_fields(self, access: TurnAccess) -> dict[str, Any]:
        """``user`` as above; ``metadata.room`` names the room so the shim keeps one memory session per room."""
        out: dict[str, Any] = {"user": access.profile}
        if self._room:
            out["metadata"] = {"room": self._room}
        return out

    async def reply(self, text: str, history: list[dict[str, str]], access: TurnAccess) -> str:
        ctx = ChatContext.empty()
        ctx.add_message(role="system", content=self._instructions)
        for m in history:
            ctx.add_message(role="assistant" if m["role"] == "assistant" else "user", content=m["content"])
        ctx.add_message(role="user", content=text)
        parts: list[str] = []
        async with self._llm.chat(chat_ctx=ctx, extra_kwargs=self._request_fields(access)) as stream:
            async for chunk in stream:
                if chunk.delta is not None and chunk.delta.content:
                    parts.append(chunk.delta.content)
        return "".join(parts)
