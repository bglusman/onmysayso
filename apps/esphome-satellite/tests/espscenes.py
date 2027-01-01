"""A voice device and its audio server that live in memory. Used by the scene tests and by the simulated household, which also
runs at night on a household's machine, where there is no test runner: nothing here may need one."""

from __future__ import annotations

import asyncio
from typing import Any

from aioesphomeapi import MediaPlayerEntityState, MediaPlayerState, SwitchState
from espfakes import FakeDevice

from esphome_satellite.audio_server import Clip


# ---------------------------------------------------------------------------- in-memory audio + device


class InMemoryAudioServer:
    """Replaces ``AudioServer``'s TCP socket with direct in-memory clip streaming."""

    def __init__(self) -> None:
        self._clip: Clip | None = None
        self.where = "in-memory"

    def offer(self, clip: Clip) -> str:
        self._clip = clip
        return f"http://in-memory{clip.path}"

    def take(self, url: str) -> Clip | None:
        clip = self._clip
        path = url.removeprefix("http://in-memory")
        if clip is None or clip.path != path or clip.fetched_at is not None:
            return None
        return clip

    def cut(self) -> None:
        pass

    async def close(self) -> None:
        self._clip = None


class SceneDevice(FakeDevice):
    """Reuses ``FakeDevice``'s firmware state machine without opening loopback sockets."""

    def __init__(self, server: InMemoryAudioServer, *, speed: float = 40.0, wake_words: list[str] | None = None) -> None:
        super().__init__(speed=speed)
        self._server = server
        self._handler: Any = None
        self._announcing = False
        self._usual_words = list(wake_words or ["okay_nabu"])
        self.words = list(self._usual_words)
        self.wake_words_active: list[str] | None = list(self._usual_words)
        self.wake_words_switched_off = False
        self.up = False
        self.muted = False
        self.wants_flac = False
        self.can_listen_while_playing = True
        self._ids = {"Okay Nabu": "okay_nabu", "Hey Jarvis": "hey_jarvis"}
        self.wake_word_changes: list[list[str]] = []
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    def _track(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def run(self, handler: Any) -> None:
        self._handler = handler

        def state(s: Any) -> None:
            if isinstance(s, SwitchState) and s.key == 2 and s.state != self.muted:
                self.muted = s.state
                handler.on_mute()
            elif isinstance(s, MediaPlayerEntityState) and s.key == 1:
                was, self._announcing = self._announcing, s.state is MediaPlayerState.ANNOUNCING
                if was and not self._announcing:
                    self._track(handler.on_player_quiet())

        async def start(_conv: str, _flags: int, _settings: Any, wake_word: str | None) -> int | None:
            mapped = None if wake_word is None else self._ids.get(wake_word, wake_word)
            if await handler.on_start(mapped) is False:
                return None
            return 0

        async def audio(data: bytes, _second: bytes | None = None) -> None:
            await handler.on_audio(data)

        async def finished(_msg: Any) -> None:
            await handler.on_played()

        self.subscribe_states(state)
        self.subscribe_voice_assistant(
            handle_start=start, handle_stop=handler.on_stop, handle_audio=audio, handle_announcement_finished=finished
        )
        self.up = True
        handler.on_state(None)
        await asyncio.Event().wait()

    def event(self, kind: Any, **data: str) -> None:
        self.send_voice_assistant_event(kind, data or None)

    def announce(self, url: str, *, then_listen: bool) -> None:
        self._track(self.send_voice_assistant_announcement_await_response(url, 600.0, "…", start_conversation=then_listen))

    def play(self, url: str) -> None:
        self.media_player_command(1, media_url=url, announcement=True)

    def stop_playing(self) -> None:
        self.media_player_command(1, command=None, announcement=True)

    async def wake_words_on(self, on: bool) -> None:
        wanted = list(self._usual_words) if on else []
        if self.words != wanted:
            self.words = wanted
            self.wake_words_active = list(wanted)
            self.wake_words_switched_off = not on
            self.wake_word_changes.append(wanted)

    async def hear(self, pcm: bytes, pace_s: float = 0.0002) -> None:
        await super().hear(pcm, pace_s=pace_s)

    async def _fetch(self, url: str) -> None:
        clip = self._server.take(url)
        if clip is None:
            return
        clip.fetch()
        buf = bytearray()
        async for pcm in clip.chunks():
            buf += pcm
            await asyncio.sleep(len(pcm) / (2 * clip.rate) / self.speed)
        self.heard.append(bytes(buf))
