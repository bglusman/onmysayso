"""The connection to one ESPHome voice device: connects, takes its voice channel, and comes back after a drop.

A device has ONE voice client. While another one (Home Assistant) holds it, ours is refused; the only sign is an error line in the
device's own log, which is why that log is read here."""

from __future__ import annotations

import asyncio
import logging
import socket
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Protocol

from aioesphomeapi import (
    LogLevel,
    MediaPlayerCommand,
    MediaPlayerEntityState,
    MediaPlayerFormatPurpose,
    MediaPlayerInfo,
    MediaPlayerState,
    SwitchInfo,
    SwitchState,
    VoiceAssistantEventType,
)
from aioesphomeapi.client import APIClient
from aioesphomeapi.core import APIConnectionError

log = logging.getLogger("esphome_satellite.device")
CONNECT_S = 15.0
BUSY = "another client (Home Assistant?) holds this device's voice channel: disable the device there first"
HALF_DUPLEX = ("m5stack.atom",)  # firmware whose microphone is off while it plays: microphone and speaker share one audio bus
MUTES = ("mute", "mute_microphones")  # Voice PE and Atom, Satellite1
ROOM_RECORDING = "room_recording"
Ev = VoiceAssistantEventType
MEDIA_STATES = {MediaPlayerState.PLAYING: "playing", MediaPlayerState.PAUSED: "paused", MediaPlayerState.IDLE: "ended"}


class Handler(Protocol):
    """What the device reports."""

    async def on_start(self, wake_word: str | None) -> bool | None: ...
    async def on_audio(self, pcm: bytes) -> None: ...
    async def on_stop(self, abort: bool) -> None: ...
    async def on_played(self) -> None: ...
    async def on_player_quiet(self) -> None: ...
    def on_state(self, problem: str | None) -> None: ...
    def on_mute(self) -> None: ...


class Device:
    def __init__(self, host: str, port: int = 6053, *, key: str | None = None, wake_words: Sequence[str] = (),
                 on_address: Callable[[str, str], Awaitable[None]], on_change: Callable[[], None] = lambda: None,
                 retry_s: float = 5.0, make_client: Callable[..., Any] = APIClient) -> None:
        """``on_address`` gets (our address, the device's) before the voice channel is taken."""
        self._host, self._port, self._key, self._wake_words = host, port, key, list(wake_words)
        self._on_address, self._on_change, self._retry_s, self._make = on_address, on_change, retry_s, make_client
        self._client: Any = None
        self._player: int | None = None
        self._media = "ended"
        self.on_media: Callable[[str], None] = lambda _state: None  # the stream beside the voice: playing, paused or ended
        self._mute: int | None = None
        self._room_rec: int | None = None
        self._room_rec_stop: asyncio.Task[None] | None = None
        self.room_recording = False
        self._pending: asyncio.Task[None] | None = None  # kept so that it is not collected while it runs
        self._quiet: asyncio.Task[None] | None = None
        self._announcing = False
        self.can_listen_while_playing = False
        self.muted = False
        self._wake_off = False  # its wake words are switched off (playback mode, button only)
        self._usual_words: list[str] = []  # what is switched on otherwise
        self._switched_off = False  # by this program: only then is anything switched back on
        self.wake_words_active: list[str] | None = None  # last reported active wake words (None: unknown)
        self._switching = asyncio.Lock()  # "back on" that arrives while "off" is being sent waits for it
        self.wants_flac = False  # what it says its announcements must be; one that says nothing takes a WAV
        self.name = host
        self._ids: dict[str, str] = {}  # what the device calls a wake word when it reports one -> its id

    @property
    def wake_words_switched_off(self) -> bool:
        return self._switched_off

    def _set_wake_words_active(self, words: list[str] | None) -> None:
        if words != self.wake_words_active:
            self.wake_words_active = words
            self._on_change()

    async def run(self, handler: Handler) -> None:
        while True:
            gone = asyncio.Event()
            self._refused = False
            try:
                address = await ipv4_address(self._host, self._port)
            except OSError as e:
                handler.on_state(f"cannot find the device on the network ({type(e).__name__})")
                await asyncio.sleep(self._retry_s)
                continue
            client = self._make(address, self._port, None, noise_psk=self._key, client_info="onmysayso")

            async def stopped(_expected: bool, gone: asyncio.Event = gone) -> None:
                gone.set()

            try:
                async with asyncio.timeout(CONNECT_S):
                    await client.connect(on_stop=stopped, login=True)
                    await self._set_up(client, address, handler, gone)
                await gone.wait()
                handler.on_state(BUSY if self._refused else "the device disconnected")
            except (APIConnectionError, OSError, TimeoutError) as e:
                handler.on_state(f"cannot reach the device ({type(e).__name__})")
            finally:
                self._client = None
                self.room_recording = False
                try:
                    await client.disconnect(force=gone.is_set())
                except (APIConnectionError, OSError, TimeoutError) as e:
                    log.debug("disconnect: %s", type(e).__name__)
            await asyncio.sleep(self._retry_s)

    async def _set_up(self, client: Any, address: str, handler: Handler, gone: asyncio.Event) -> None:
        await self._on_address(await local_address(address, self._port), address)
        info = await client.device_info()
        self.name = info.name
        entities, _ = await client.list_entities_services()
        player = next((e for e in entities if isinstance(e, MediaPlayerInfo)), None)
        self._player = player.key if player is not None else None
        self.wants_flac = player is not None and wants_flac(player)
        self._announcing = False
        self.can_listen_while_playing = player is not None and not str(getattr(info, "project_name", "")).lower().startswith(HALF_DUPLEX)
        self._mute = next((e.key for e in entities if isinstance(e, SwitchInfo) and e.object_id in MUTES), None)
        self._room_rec = next((e.key for e in entities if isinstance(e, SwitchInfo) and e.object_id == ROOM_RECORDING), None)
        self.room_recording = False

        def state(s: Any) -> None:
            if isinstance(s, SwitchState) and s.key == self._mute and s.state != self.muted:
                self.muted = s.state
                handler.on_mute()
            elif isinstance(s, SwitchState) and self._room_rec is not None and s.key == self._room_rec:
                was, self.room_recording = self.room_recording, bool(s.state)
                if self.room_recording:
                    if not was:
                        log.warning("Room recording was turned on while running; refusing audio and switching it off")
                        self._room_rec_stop = asyncio.create_task(handler.on_stop(True))
                    self._turn_off_room_recording()
            elif isinstance(s, MediaPlayerEntityState) and s.key == self._player:
                if (media := MEDIA_STATES.get(s.state) if s.state is not None else None) is not None and media != self._media:
                    self._media = media
                    self.on_media(media)
                was, self._announcing = self._announcing, s.state is MediaPlayerState.ANNOUNCING
                if was and not self._announcing:
                    self._quiet = asyncio.create_task(handler.on_player_quiet())

        def line(entry: Any) -> None:
            if b"Multiple API Clients" in entry.message:
                self._refused = True
                gone.set()  # it is not offered again on this connection: come back and ask

        client.subscribe_states(state)
        client.subscribe_logs(line, log_level=LogLevel.LOG_LEVEL_ERROR)

        async def start(_conversation: str, _flags: int, _settings: Any, wake_word: str | None) -> int | None:
            if self.room_recording:
                log.warning("refused voice run because Room recording is on; switching it off")
                self._turn_off_room_recording()
                return None
            if await handler.on_start(None if wake_word is None else self._ids.get(wake_word, wake_word)) is False:
                return None  # refused: the device is told so, and goes back to waiting
            return 0  # audio comes over this connection, not UDP

        async def audio(data: bytes, _second_channel: bytes | None = None) -> None:
            if self.room_recording:
                return
            await handler.on_audio(data)

        async def finished(_msg: Any) -> None:
            await handler.on_played()

        self._client = client
        if self.room_recording:
            self._turn_off_room_recording()
        handler.on_state(None)
        client.subscribe_voice_assistant(handle_start=start, handle_stop=handler.on_stop, handle_audio=audio,
                                         handle_announcement_finished=finished)
        known = await client.get_voice_assistant_configuration(CONNECT_S)
        self._ids = {w.wake_word: w.id for w in known.available_wake_words}
        if not self._ids:
            return  # another client holds the voice channel: the device's log says so next
        if self._wake_words:
            if missing := [w for w in self._wake_words if w not in self._ids.values()]:
                log.error("the device has no wake word %s, only: %s", ", ".join(missing), ", ".join(self._ids.values()))
            self._usual_words = [w for w in self._wake_words if w not in missing]
        self._set_wake_words_active(list(known.active_wake_words))
        if not known.active_wake_words and not self._wake_off:
            log.warning("wake words are off on the device (none active)")
        if self._wake_off:
            await self._switch_off(known.active_wake_words)
        elif self._wake_words or self._switched_off:
            wanted = self._usual_words
            if wanted and sorted(known.active_wake_words) != sorted(wanted):
                # More than one works although firmware 25.6 announces a limit of one: it turns on each word it is sent.
                await self._client.set_voice_assistant_configuration(wanted)
                self._set_wake_words_active(list(wanted))
            self._switched_off = False

    async def _switch_off(self, active: Sequence[str]) -> None:
        """Every wake word off. What the file does not name is put back as it was found; with nothing on, nothing is touched."""
        if not self._wake_words and active:
            self._usual_words = list(active)
        if active and self._usual_words:
            await self._client.set_voice_assistant_configuration([])
            self._switched_off = True
            self._set_wake_words_active([])

    async def wake_words_on(self, on: bool) -> None:
        """Switches the device's wake words off, or back on: switched off, a television cannot even wake it. Its button stays."""
        async with self._switching:
            if self._wake_off is (not on):
                return
            self._wake_off = not on
            if self._client is None:
                return  # said when it is next connected
            try:
                if not on:
                    known = await self._client.get_voice_assistant_configuration(CONNECT_S)
                    await self._switch_off(known.active_wake_words)
                elif self._switched_off and self._usual_words:
                    await self._client.set_voice_assistant_configuration(self._usual_words)
                    self._set_wake_words_active(list(self._usual_words))
                    self._switched_off = False
            except (APIConnectionError, TimeoutError) as e:
                log.warning("could not switch the wake words: %s", type(e).__name__)

    # -- to the device; all of them do nothing while it is away -----------------------------------------------------------
    @property
    def up(self) -> bool:
        return self._client is not None

    def event(self, kind: VoiceAssistantEventType, **data: str) -> None:
        self._send(lambda c: c.send_voice_assistant_event(kind, data or None))

    def announce(self, url: str, *, then_listen: bool) -> None:
        """Play ``url`` although the device did not ask for anything. ``on_played`` follows."""
        async def go(client: Any) -> None:
            try:
                await client.send_voice_assistant_announcement_await_response(url, 600.0, "…", start_conversation=then_listen)
            except (APIConnectionError, TimeoutError) as e:
                log.warning("announcement not confirmed: %s", type(e).__name__)

        def start(client: Any) -> None:
            self._pending = asyncio.create_task(go(client))  # the finish itself is heard by the subscription
        self._send(start)

    def play(self, url: str) -> None:
        """Play ``url`` beside the voice run, whose microphone stays open. ``on_player_quiet`` follows."""
        if self._player is not None:
            key = self._player
            self._send(lambda c: c.media_player_command(key, media_url=url, announcement=True))

    def play_media_url(self, url: str) -> None:
        """Play a background stream URL (core-proxied ``/stream/<token>``) on the device's media player."""
        if (key := self._player) is None:
            raise RuntimeError("this device has no media player")
        self._send(lambda c: c.media_player_command(key, media_url=url, announcement=False))

    def control_media(self, action: str, volume: int | None = None) -> None:
        """Send pause/resume/stop/volume to the device's media player (non-announcement)."""
        if self._player is None:
            return
        key = self._player
        if action == "pause":
            self._send(lambda c: c.media_player_command(key, command=MediaPlayerCommand.PAUSE, announcement=False))
        elif action == "resume":
            self._send(lambda c: c.media_player_command(key, command=MediaPlayerCommand.PLAY, announcement=False))
        elif action == "stop":
            self._send(lambda c: c.media_player_command(key, command=MediaPlayerCommand.STOP, announcement=False))
        elif action == "volume" and volume is not None:
            level = max(0.0, min(1.0, float(volume) / 100.0))
            self._send(lambda c: c.media_player_command(key, volume=level, announcement=False))

    def stop_playing(self) -> None:
        if self._player is not None:
            key = self._player
            self._send(lambda c: c.media_player_command(key, command=MediaPlayerCommand.STOP, announcement=True))

    def _turn_off_room_recording(self) -> None:
        if self._room_rec is None or self._client is None:
            return
        key = self._room_rec
        try:
            self._client.switch_command(key, False)
        except (APIConnectionError, OSError, RuntimeError) as e:
            log.warning("could not turn off Room recording switch: %s", type(e).__name__)

    def _send(self, what: Callable[[Any], None]) -> None:
        if self._client is None:
            return
        try:
            what(self._client)
        except APIConnectionError as e:
            log.warning("could not send to the device: %s", type(e).__name__)


def wants_flac(player: MediaPlayerInfo) -> bool:
    spoken = {f.format for f in player.supported_formats if f.purpose == MediaPlayerFormatPurpose.ANNOUNCEMENT}
    return "flac" in spoken and "wav" not in spoken


async def ipv4_address(host: str, port: int) -> str:
    """The device's IPv4 address. A name often resolves to a link-local IPv6 address first, and that cannot be written in the URL the
    device fetches a reply from: it means nothing without the name of a network interface."""
    found = await asyncio.get_running_loop().getaddrinfo(host, port, family=socket.AF_INET, type=socket.SOCK_STREAM)
    return str(found[0][4][0])


async def local_address(device: str, port: int) -> str:
    """This machine's address as the device sees it. Sends nothing."""
    family, kind, proto, _, where = (await asyncio.get_running_loop().getaddrinfo(device, port, type=socket.SOCK_DGRAM))[0]
    with socket.socket(family, kind, proto) as s:
        s.connect(where)
        return s.getsockname()[0]
