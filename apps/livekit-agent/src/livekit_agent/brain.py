"""The core's ``Brain``: one request to the shim's OpenAI-compatible endpoint (the same LLM client the session uses)."""

from __future__ import annotations

from typing import Any

from livekit.agents.llm import ChatContext
from librarian_voice.speakerid.access import TurnAccess


class ShimBrain:
    """``llm`` is a ``livekit.plugins.openai.LLM`` built from the validated ``[llm]`` section, so the house-network rule
    applies to this path too. The turn's profile travels as the request's ``user`` field for the shim to use; the shim
    already runs every room turn read-only and private, whatever is sent."""

    def __init__(self, llm: Any, instructions: str) -> None:
        self._llm, self._instructions = llm, instructions

    async def reply(self, text: str, history: list[dict[str, str]], access: TurnAccess) -> str:
        ctx = ChatContext.empty()
        ctx.add_message(role="system", content=self._instructions)
        for m in history:
            ctx.add_message(role="assistant" if m["role"] == "assistant" else "user", content=m["content"])
        ctx.add_message(role="user", content=text)
        parts: list[str] = []
        async with self._llm.chat(chat_ctx=ctx, extra_kwargs={"user": access.profile}) as stream:
            async for chunk in stream:
                if chunk.delta is not None and chunk.delta.content:
                    parts.append(chunk.delta.content)
        return "".join(parts)
