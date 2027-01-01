"""In-process fake house behind the real ``HaClient`` (HTTP answer replaced, zero sockets)."""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager

import asyncio
import contextlib
import json
import re
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

from onmysayso_client.core_brain import _limit_for
from onmysayso_protocol import messages as m
from onmysayso_tools.audiobookshelf import AbsBook, AbsPlayback
from onmysayso_tools.ha import WEATHER_ENTITY, HaClient, HaError
from onmysayso_voice.speakerid.picker import KnownBy

from evals.simhouse.schema import BookSpec, HouseSpec, PersonSpec, Scene

CORE_DIR = Path(__file__).resolve().parents[2] / "core-py"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from household.brain import HouseholdBrain  # noqa: E402
from household.config import parse_config as parse_household_config  # noqa: E402


@dataclass
class FakeLight:
    name: str
    room: str
    entity_id: str
    is_on: bool = False
    brightness: int = 80
    can: tuple[str, ...] = ("brightness",)


@dataclass
class FakePlayer:
    name: str
    room: str
    entity_id: str
    playing: bool = False
    source: str = ""
    media_title: str = ""
    media_kind: str = ""  # "music" | "audiobook" | ""


class InProcessHa(HaClient):
    """Real ``HaClient`` subclass whose ``_req`` answers Home Assistant HTTP routes in memory.

    All allowlists, service checks, URL checks, ``converse()`` response parsing,
    ``music_assistant_search()`` / ``music_assistant_entry()`` parsing, and call logging
    run through the real ``HaClient`` production code.
    """

    def __init__(self, spec: HouseSpec) -> None:
        allow = frozenset({lt.eid for lt in spec.lights} | {"light.office_office_spots"})
        read_allow = frozenset({WEATHER_ENTITY, *(lt.eid for lt in spec.lights), *(pl.eid for pl in spec.players)})
        super().__init__(
            token="simhouse-fake-ha-token",
            url="http://in-memory.ha",
            dry_run=False,
            allowlist=allow,
            read_allowlist=read_allow,
            office_light="light.office_office_spots",
            timeout=5.0,
        )
        self.fail_targets = set(spec.fail_targets)
        self.weather = spec.weather
        self.lights: dict[str, FakeLight] = {
            lt.eid: FakeLight(lt.name, lt.room, lt.eid, lt.on, lt.brightness, lt.can)
            for lt in spec.lights
        }
        self.players: dict[str, FakePlayer] = {
            pl.eid: FakePlayer(pl.name, pl.room, pl.eid, pl.playing, pl.source, pl.media_title)
            for pl in spec.players
        }
        self.tracks = list(spec.tracks)
        self.books = {b.item_id: b.title for b in spec.books}
        self.books_played: list[tuple[str, str]] = []  # (entity_id, title)
        self.music_played: list[tuple[str, str]] = []  # (entity_id, title)
        self.tv_override: bool = False
        self.lock_entity = "lock.front_door"
        self.http_requests: list[tuple[str, str, dict[str, Any] | None]] = []
        self.converse_actions: list[str] = []  # entity_ids changed via /api/conversation/process

    def _fail_if(self, target: str) -> None:
        if target in self.fail_targets or "*" in self.fail_targets:
            raise HaError(f"simulated HTTP 500 on {target}", f"{target} did not respond", status=500)

    def _state_dict(self, entity_id: str) -> dict[str, Any] | None:
        if entity_id == WEATHER_ENTITY:
            return {
                "entity_id": WEATHER_ENTITY,
                "state": self.weather.condition,
                "attributes": {
                    "temperature": self.weather.temperature,
                    "temperature_unit": f"°{self.weather.unit}",
                    "friendly_name": "Forecast Home",
                },
            }
        if entity_id == self.lock_entity:
            return {
                "entity_id": self.lock_entity,
                "state": "locked",
                "attributes": {"friendly_name": "Front Door"},
            }
        if entity_id in self.lights:
            lt = self.lights[entity_id]
            color_modes = ["brightness"] if "brightness" in lt.can else ["onoff"]
            return {
                "entity_id": lt.entity_id,
                "state": "on" if lt.is_on else "off",
                "attributes": {
                    "friendly_name": lt.name,
                    "supported_color_modes": color_modes,
                    "brightness": round(lt.brightness * 2.55) if lt.is_on else None,
                },
            }
        if entity_id in self.players:
            pl = self.players[entity_id]
            st = "playing" if (pl.playing or (pl.source.lower() == "tv" and self.tv_override)) else "idle"
            return {
                "entity_id": pl.entity_id,
                "state": st,
                "attributes": {
                    "friendly_name": pl.name,
                    "source": pl.source,
                    "media_title": pl.media_title,
                    "volume_level": 0.5,
                    "supported_features": 4,
                },
            }
        return None

    def _find_light(self, text: str) -> FakeLight | None:
        low = text.lower()
        for lt in self.lights.values():
            if lt.name.lower() in low or lt.entity_id.lower() in low:
                return lt
        for lt in self.lights.values():
            if lt.room and lt.room in low and ("light" in low or "lamp" in low or "spots" in low):
                return lt
        return None

    def _handle_template(self, tpl: str) -> Any:
        if "integration_entities('music_assistant')" in tpl:
            m_ent = re.search(r"e\s*=\s*'([^']+)'", tpl)
            if m_ent and m_ent.group(1) in self.players:
                return "ma-sim-1"
            return None
        if "dict(ns.m" in tpl:
            return {lt.entity_id: lt.room for lt in self.lights.values()}
        m_area = re.search(r"lower\s*==\s*'([^']+)'", tpl)
        if m_area:
            want = m_area.group(1).strip().lower()
            return [lt.entity_id for lt in self.lights.values() if lt.room == want]
        return {}

    def _handle_converse(self, data: dict[str, Any]) -> dict[str, Any]:
        self._fail_if("conversation")
        text = str(data.get("text") or "")
        low = text.lower()
        if "lock" in low or "front door" in low:
            return {
                "response": {
                    "response_type": "error",
                    "speech": {"plain": {"speech": "Locks are not allowed."}},
                    "data": {"code": "not_allowed"},
                }
            }
        lt = self._find_light(low)
        if lt is None:
            return {
                "response": {
                    "response_type": "error",
                    "speech": {"plain": {"speech": "I couldn't find that device."}},
                    "data": {"code": "no_intent_match"},
                }
            }
        self._fail_if(lt.entity_id)
        if re.search(r"\b(off|out)\b", low) and "on" not in low.split():
            lt.is_on = False
            msg = f"Turned off {lt.name}."
            self.converse_actions.append(lt.entity_id)
        elif re.search(r"\b(on)\b", low):
            lt.is_on = True
            msg = f"Turned on {lt.name}."
            self.converse_actions.append(lt.entity_id)
        else:
            msg = f"{lt.name} is {'on' if lt.is_on else 'off'}."
        return {
            "response": {
                "response_type": "action_done",
                "speech": {"plain": {"speech": msg}},
                "data": {"success": [{"type": "entity", "name": lt.name, "id": lt.entity_id}]},
            }
        }

    def _handle_ma_search(self, data: dict[str, Any]) -> dict[str, Any]:
        q = str(data.get("name") or "").strip().lower()
        limit = int(data.get("limit") or 5)
        hits = [
            {
                "media_type": tr.media_type,
                "uri": f"library://track/{i + 1}",
                "name": tr.title,
                "version": "",
                "image": None,
                "artists": [
                    {"media_type": "artist", "uri": f"library://artist/{i + 1}", "name": tr.artist, "version": "", "image": None}
                ],
            }
            for i, tr in enumerate(self.tracks)
            if q and (q in tr.title.lower() or tr.title.lower() in q or q in tr.artist.lower())
        ][:limit]
        return {
            "changed_states": [],
            "service_response": {
                "artists": [],
                "albums": [],
                "tracks": hits,
                "playlists": [],
                "radio": [],
                "audiobooks": [],
                "podcasts": [],
            },
        }

    def _record_play(self, service: str, entity_id: str, data: dict[str, Any]) -> None:
        pl = self.players.get(entity_id)
        if pl is None:
            return
        if service in ("media_player/media_pause", "media_player/media_stop"):
            pl.playing = False
        elif service == "media_player/media_play":
            pl.playing = True
        elif service == "media_player/play_media":
            pl.playing = True
            uri = str(data.get("media_content_id") or "")
            kind = "audiobook" if "/public/session/" in uri or "audiobook" in uri else "music"
            tail = uri.rsplit("/", 1)[-1]
            title = str(data.get("media_title") or self.books.get(tail) or tail)
            pl.media_kind = kind
            pl.media_title = title
            if kind == "audiobook":
                self.books_played.append((entity_id, title))
            else:
                self.music_played.append((entity_id, title))
        elif service == "music_assistant/play_media":
            pl.playing = True
            pl.media_kind = "music"
            uri = str(data.get("media_id") or "")
            title = next((tr.title for i, tr in enumerate(self.tracks) if f"/{i + 1}" in uri), uri)
            pl.media_title = title
            self.music_played.append((entity_id, title))

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        data = body or {}
        self.http_requests.append((method, path, body))
        if method == "GET":
            if path == "/api/services":
                return [{"domain": "light"}, {"domain": "media_player"}, {"domain": "music_assistant"}]
            if path == "/api/states":
                out = [self._state_dict(WEATHER_ENTITY), self._state_dict(self.lock_entity)]
                out.extend(self._state_dict(eid) for eid in self.lights)
                out.extend(self._state_dict(eid) for eid in self.players)
                return [s for s in out if s is not None]
            if path.startswith("/api/states/"):
                eid = path.removeprefix("/api/states/")
                st = self._state_dict(eid)
                if st is not None:
                    return st
                return {"entity_id": eid, "state": "idle", "attributes": {}}
            raise HaError(f"GET {path}: http 404", "Home Assistant does not know that request", status=404)

        if path == "/api/template":
            return self._handle_template(str(data.get("template") or ""))
        if path == "/api/conversation/process":
            return self._handle_converse(data)
        if path == "/api/services/weather/get_forecasts?return_response":
            eid = str(data.get("entity_id") or WEATHER_ENTITY)
            return {
                "service_response": {
                    eid: {
                        "forecast": [
                            {
                                "condition": self.weather.condition,
                                "temperature": self.weather.temperature,
                                "detailed_description": self.weather.forecast,
                            }
                        ]
                    }
                }
            }
        if path == "/api/services/music_assistant/search?return_response":
            return self._handle_ma_search(data)
        if path == "/api/services/media_player/browse_media?return_response":
            eid = str(data.get("entity_id") or "")
            return {"service_response": {eid: {"children": []}}}
        if path in ("/api/services/light/turn_on", "/api/services/light/turn_off"):
            eid = str(data.get("entity_id") or "")
            self._fail_if(eid)
            if eid in self.lights:
                self.lights[eid].is_on = path.endswith("/turn_on")
            return []
        if path.startswith("/api/services/media_player/") or path == "/api/services/music_assistant/play_media":
            eid = str(data.get("entity_id") or "")
            self._fail_if(eid)
            service = path.removeprefix("/api/services/")
            self._record_play(service, eid, data)
            return []
        if path.startswith("/api/services/notify/") or path == "/api/services/tts/speak":
            return []
        raise HaError(f"POST {path}: http 404", "Home Assistant does not know that request", status=404)


class InProcessAbs:
    """In-memory Audiobookshelf matching ``AbsClient``'s interface (zero network)."""

    def __init__(self, books: tuple[BookSpec, ...]) -> None:
        self._books = list(books)
        self.started: list[tuple[str, str]] = []  # (item_id, title)

    @staticmethod
    def _to_abs(b: BookSpec) -> AbsBook:
        return AbsBook(item_id=b.item_id, title=b.title, author=b.author)

    def search(self, query: str, limit: int = 4) -> list[AbsBook]:
        q = query.strip().lower()
        return [self._to_abs(b) for b in self._books if q and q in b.title.lower()][:limit]

    def in_progress(self, limit: int = 5) -> list[AbsBook]:
        return [self._to_abs(b) for b in self._books if b.in_progress][:limit]

    def recent(self, limit: int = 3) -> tuple[list[AbsBook], int]:
        return [self._to_abs(b) for b in self._books[:limit]], len(self._books)

    def any_one(self, total: int) -> list[AbsBook]:
        del total
        return [self._to_abs(self._books[0])] if self._books else []

    def start(self, item_id: str, title: str = "") -> AbsPlayback:
        b = next((x for x in self._books if x.item_id == item_id), None)
        name = b.title if b else title or item_id
        self.started.append((item_id, name))
        return AbsPlayback(
            item_id=item_id,
            title=name,
            url=f"http://in-memory.abs/public/session/sim/track/1/{item_id}",
            offset_s=0.0,
            track_start_s=0.0,
            duration_s=100.0,
        )

    def save_progress(self, item_id: str, current_s: float, duration_s: float) -> None:
        del item_id, current_s, duration_s


@dataclass
class SimConn:
    """In-process connection for one (account, room) feeding notifications back."""

    account: str
    room: str
    on_notify: Callable[[str, m.Notify], None]
    busy: bool = False
    smoke: bool = False
    in_house: bool = True
    satellite_kind: str | None = None
    sent: list[Any] = field(default_factory=list)
    stoppable: tuple[bool, bool] = (False, False)

    async def send_stoppable(self, running: bool, here: bool) -> None:
        self.stoppable = (running, here)

    async def send_msg(self, msg: Any) -> None:
        self.sent.append(msg)
        if isinstance(msg, m.Notify):
            self.on_notify(self.account, msg)

    async def error(self, code: str, msg: str, turn_id: str | None = None) -> None:
        self.sent.append((code, msg, turn_id))


@dataclass
class TurnRecord:
    turn_id: str
    account: str
    text: str
    turn_source: str | None
    known_by: str | None
    nearest: str
    limit: str | None
    ignored: bool
    reply: str
    started_s: float
    first_word_s: float | None
    finished_s: float
    tool_calls: list[str] = field(default_factory=list)
    core_down: bool = False


class SimBridge:
    """In-process ``CoreBrain`` adapter onto the real ``HouseholdBrain`` with disconnect & reconnect."""

    accepts_check = True
    accepts_voice_context = True
    accepts_known_by = True
    accepts_turn_source = True
    accepts_spoken_question = True
    knows_voice_sessions = True

    def __init__(
        self,
        brain: HouseholdBrain,
        dev: Any,
        room: str,
        *,
        clock: Callable[[], float] = time.monotonic,
        in_house: bool = True,
        satellite_kind: str | None = None,
    ) -> None:
        self.brain = brain
        self.hh_dev = dev
        self.room = room
        self._clock = clock
        self._in_house = in_house
        self._satellite_kind = satellite_kind
        self._conns: dict[str, SimConn] = {}
        self._identified: set[str] = set()
        self._notify_sink: Callable[[str, str, str, str | None, int | None], None] | None = None
        self._household_sink: Callable[[str, str, str, int | None], None] | None = None
        self._seen_notify: set[str] = set()
        self._turn_seq = 0
        self._ignored: dict[str, bool] = {}
        self._verbatim: dict[str, bool] = {}
        self._turn_flags: dict[str, tuple[bool, bool]] = {}
        self._closed = False
        self.server_reachable = True
        self.connected = False
        self.ever_disconnected = False
        self.reconnect_count = 0
        self.turns: list[TurnRecord] = []
        self.announcements: list[tuple[str, str, str]] = []  # (account, room, text)
        self.llm_delay_s = 0.0

    @property
    def core_down(self) -> bool:
        return not self.server_reachable or (self.ever_disconnected and not self.connected)

    def disconnect(self) -> None:
        """Simulate dropping the core WebSocket connection."""
        self.server_reachable = False
        self.connected = False
        self.ever_disconnected = True
        for conn in list(self._conns.values()):
            self.brain.on_disconnect(self.hh_dev, conn)
        self._conns.clear()
        self._identified.clear()

    def restore_server(self) -> None:
        """Make the core reachable again; caller must reconnect via ``ensure_connected``."""
        self.server_reachable = True

    async def ensure_connected(self, account: str) -> str | None:
        """Mirror ``CoreBrain.ensure_connected``: returns ``'core_down'`` if unreachable, else reconnects."""
        if not self.server_reachable:
            return "core_down"
        was_reconnecting = self.ever_disconnected and not self.connected
        await self.ensure_conn(account)
        self.connected = True
        if was_reconnecting:
            self.reconnect_count += 1
        return None

    def set_notify_sink(self, sink: Callable[[str, str, str, str | None, int | None], None] | None) -> None:
        self._notify_sink = sink

    def set_household_notify_sink(self, sink: Callable[[str, str, str, int | None], None] | None) -> None:
        self._household_sink = sink

    def notify_state(self, _account: str, notify_id: str, state: str) -> None:
        self.brain.timers.announcement_state(self.hh_dev.device_id, notify_id, state)

    def _deliver_notify(self, account: str, msg: m.Notify) -> None:
        if msg.notify_id in self._seen_notify:
            return
        self._seen_notify.add(msg.notify_id)
        self.announcements.append((account, self.room, msg.text))
        if self._notify_sink is None:
            return
        if msg.household and self._household_sink is not None:
            self._household_sink(account, msg.notify_id, msg.text, msg.expires_in_s)
            return
        self._notify_sink(account, msg.kind, msg.text, msg.label, msg.duration_s)

    async def ensure_conn(self, account: str) -> SimConn:
        key = account.strip().lower()
        conn = self._conns.get(key)
        if conn is None:
            conn = SimConn(key, self.room, self._deliver_notify, in_house=self._in_house, satellite_kind=self._satellite_kind)
            self._conns[key] = conn
            await self.brain.on_connect(self.hh_dev, conn)
        if key not in self._identified:
            await self.brain.on_speaker_message(self.hh_dev, conn, m.SpeakerIdentify(account=key, method="account"))
            self._identified.add(key)
        return conn

    def take_ignored(self, identity: str) -> bool:
        return self._ignored.pop(identity.strip().lower(), False)

    def take_verbatim(self, identity: str) -> bool:
        return self._verbatim.pop(identity.strip().lower(), False)

    def turn_flags(self, identity: str) -> tuple[bool, bool]:
        return self._turn_flags.get(identity.strip().lower(), (False, False))

    def plays_here(self) -> bool:
        return any(conn.stoppable[1] for conn in self._conns.values())

    def take_listening_mode(self, _identity: str) -> str | None:
        return None

    def listen_start(self, identity: str, source: str = "wake") -> None:
        conn = self._conns.get(identity.strip().lower())
        if conn is not None:
            asyncio.create_task(self.brain.on_listen_start(self.hh_dev, conn, source))  # noqa: RUF006

    def listen_end(self) -> None:
        conn = next(iter(self._conns.values()), None)
        if conn is not None:
            asyncio.create_task(self.brain.on_listen_end(self.hh_dev, conn))  # noqa: RUF006

    async def reply(
        self,
        text: str,
        history: list[dict[str, str]],
        access: Any,
        *,
        check: Any = None,
        listening_mode: str | None = None,
        reply_max_words: int | None = None,
        turn_source: str | None = None,
        spoken_question: str | None = None,
        known_by: KnownBy | None = None,
        on_delta: Callable[[str], None] | None = None,
        on_interim: Callable[[str], None] | None = None,
    ) -> str:
        del history, on_interim
        started = self._clock()
        acct = (access.person or "").strip().lower()
        self._turn_seq += 1
        turn_id = f"sim-{self._turn_seq}"
        if self.core_down:
            if self.server_reachable:
                # Attempt lazy reconnect like CoreBrain.reply does on a fresh turn.
                err = await self.ensure_connected(acct)
                if err is not None:
                    msg = "I can't reach the On My Say-So core right now."
                    if on_delta is not None:
                        on_delta(msg)
                    now = self._clock()
                    self.turns.append(TurnRecord(
                        turn_id=turn_id, account=acct, text=text, turn_source=turn_source,
                        known_by=known_by.how if known_by else None,
                        nearest=known_by.nearest if known_by else "",
                        limit=_limit_for(access), ignored=False, reply=msg,
                        started_s=started, first_word_s=now - started, finished_s=now - started, core_down=True,
                    ))
                    return msg
            else:
                msg = "I can't reach the On My Say-So core right now."
                if on_delta is not None:
                    on_delta(msg)
                now = self._clock()
                self.turns.append(TurnRecord(
                    turn_id=turn_id, account=acct, text=text, turn_source=turn_source,
                    known_by=known_by.how if known_by else None,
                    nearest=known_by.nearest if known_by else "",
                    limit=_limit_for(access), ignored=False, reply=msg,
                    started_s=started, first_word_s=now - started, finished_s=now - started, core_down=True,
                ))
                return msg

        conn = await self.ensure_conn(acct)
        self.connected = True
        limit = _limit_for(access)
        speaker = m.TurnSpeaker(
            account=acct,
            check=m.InlineSpeakerCheck(score=check.score, mixed=bool(check.mixed)) if check is not None else None,
            voice=m.SpeakerVoice(
                how=known_by.how,
                why=known_by.why or None,
                nearest=known_by.nearest or None,
                saved=known_by.saved,
                alike=known_by.alike,
            ) if known_by is not None else None,
        )
        await self.brain.on_turn_start(self.hh_dev, conn, turn_id, speaker)
        from onmysayso_memory.memory import Privacy

        turn_mode = Privacy().resolve(text)
        parts: list[str] = []
        first_word_s: float | None = None
        extra: dict[str, Any] = {"spoken_question": spoken_question} if spoken_question is not None else {}
        hold_fn = getattr(self._clock, "hold", None)
        hold: contextlib.AbstractContextManager[Any] = (
            cast(contextlib.AbstractContextManager[Any], hold_fn()) if callable(hold_fn) else contextlib.nullcontext()
        )
        with hold:
            async for delta in self.brain.reply(
                conn=conn,
                device=self.hh_dev,
                turn_id=turn_id,
                text=text,
                mode=turn_mode,
                guest=False,
                child=False,
                speaker=speaker,
                privacy_hint=limit,
                listening_mode=listening_mode,
                reply_max_words=reply_max_words,
                turn_source=turn_source,
                **extra,
            ):
                if first_word_s is None and delta.strip():
                    first_word_s = self._clock() - started
                parts.append(delta)
                if on_delta is not None:
                    on_delta(delta)
        ignored = self.brain.take_ignored(acct, turn_id)
        verbatim = self.brain.take_verbatim(acct, turn_id)
        self._ignored[acct] = ignored
        self._verbatim[acct] = verbatim
        self._turn_flags[acct] = self.brain.take_turn_flags(acct, turn_id)
        full = "".join(parts)
        finished = self._clock() - started
        self.turns.append(TurnRecord(
            turn_id=turn_id, account=acct, text=text, turn_source=turn_source,
            known_by=known_by.how if known_by else None,
            nearest=known_by.nearest if known_by else "",
            limit=limit, ignored=ignored, reply=full,
            started_s=started, first_word_s=first_word_s, finished_s=finished,
        ))
        await self.brain.on_turn_done(self.hh_dev, conn)
        return full

    async def game_timeout(self, identity: str) -> str:
        acct = identity.strip().lower()
        conn = self._conns.get(acct)
        if conn is None or self.core_down:
            return ""
        self._turn_seq += 1
        turn_id = f"gt-{self._turn_seq}"
        await self.brain.on_turn_start(self.hh_dev, conn, turn_id, m.TurnSpeaker(account=acct))
        res = await self.brain.game_timeout(
            conn=conn, device=self.hh_dev, turn_id=turn_id, mode="normal",
            guest=False, child=False, speaker=m.TurnSpeaker(account=acct),
        )
        self._turn_flags[acct] = self.brain.take_turn_flags(acct, turn_id)
        return res

    async def close(self) -> None:
        """Called by ``VoiceCore`` on disconnect; actual brain shutdown is owned by ``runner.py``."""
        return None

    async def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        for conn in list(self._conns.values()):
            self.brain.on_disconnect(self.hh_dev, conn)
        self._conns.clear()
        await self.brain.shutdown()


class ScriptedDecisionClient:
    """Deterministic decision model for scenes testing the core's ``addressed`` check."""

    binary_noul = False

    def __init__(self, scores: Mapping[str, float]) -> None:
        self._scores = {k.strip().lower().rstrip(".!?"): float(v) for k, v in scores.items()}
        self.calls: list[tuple[str, str]] = []

    def systemone(self, _model: str, state: str, _instructions: Mapping[str, str]) -> tuple[dict[str, float], None]:
        data = json.loads(state)
        utt = str(data.get("utterance", "")).strip().lower().rstrip(".!?")
        src = str(data.get("source", ""))
        self.calls.append((utt, src))
        return {"addressed": self._scores.get(utt, 0.95)}, None

    def choose(
        self, _model: str, _state: str, _instructions: str, options: Mapping[str, str]
    ) -> tuple[dict[str, float], None]:
        return {k: (1.0 if k == "none" else 0.0) for k in options}, None


_HOSTED_KEYS = ("OPENCODE_GO_API_KEY", "OPENCODE_API_KEY")
_KEYS_LOCK = threading.Lock()


@contextmanager
def _no_hosted_keys() -> Iterator[None]:
    """Without these the core builds no hosted decision client, and no words of the household can leave for one."""
    with _KEYS_LOCK:
        held = {name: os.environ.pop(name) for name in _HOSTED_KEYS if name in os.environ}
        try:
            yield
        finally:
            os.environ.update(held)


def build_sim_brain(
    scene: Scene,
    tmp_path: Path,
    llm: Any,
    *,
    device_id: str = "sim-sat",
    unknown_account: str = "@unknown:example.org",
) -> tuple[HouseholdBrain, Any, InProcessHa, InProcessAbs | None]:
    """Construct a real ``HouseholdBrain`` wired to real ``HaClient`` (in-memory HTTP), fake ABS, and LLM."""
    attested: dict[str, dict[str, Any]] = {}
    for p in scene.people:
        if p.known or p.newcomer:
            attested[p.acct] = {"person": p.name, "ceiling": p.role}
    attested[unknown_account] = {"person": "Unknown", "ceiling": "unknown"}

    speakers = {pl.room: pl.eid for pl in scene.house.players} or {scene.room: f"media_player.{scene.room}"}
    default_room = scene.house.default_room if scene.house.default_room in speakers else next(iter(speakers))
    media_cfg: dict[str, Any] = {
        "speakers": speakers,
        "default_room": default_room,
        "music": {"backend": "music_assistant"},
    }
    if scene.house.books:
        media_cfg["audiobookshelf"] = {
            "enabled": True,
            "url": "http://127.0.0.1:9",
            "token_env": "SIM_ABS_TOKEN",
            "library_id": "sim-lib",
        }
    rooms = sorted({scene.room, *(pl.room for pl in scene.house.players), *(lt.room for lt in scene.house.lights)})
    place_name = (scene.place or "home").strip().lower()
    extra_devices = [
        {
            "device_id": f"room-{r}",
            "token_sha256": "b" * 64,
            "gateway": True,
            "ceiling": "unknown",
            "user": None,
            "place": place_name,
            "attested_accounts": attested,
        }
        for r in rooms
        if r != device_id
    ]
    ha_cfg: dict[str, Any] = {
        "url": "http://127.0.0.1:9",
        "token": "sim-fake",
        "dry_run": False,
        "home_tool": True,
        "home_refresh_s": 3600.0,
    }
    raw_cfg: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path / "core_state"),
        "turn_deadline_s": float(scene.settings.get("turn_deadline_s", 12.0)),
        "time_scale": float(scene.settings.get("time_scale", 1.0)),
        "announce": {"mode": "ws_only"},
        "llm": {"url": "http://127.0.0.1:9", "model": "sim-fake"},
        "devices": [
            {
                "device_id": device_id,
                "token_sha256": "a" * 64,
                "gateway": True,
                "ceiling": "unknown",
                "user": None,
                "place": place_name,
                "attested_accounts": attested,
            },
            *extra_devices,
        ],
    }
    if place_name == "home":
        raw_cfg["timezone"] = "America/New_York"
        raw_cfg["ha"] = ha_cfg
        raw_cfg["media"] = media_cfg
    else:
        raw_cfg["places"] = {
            place_name: {
                "timezone": "America/New_York",
                "ha": ha_cfg,
                "media": media_cfg,
            }
        }
    addressed_cfg = scene.settings.get("addressed")
    decisions_cfg: dict[str, Any] = {}
    if isinstance(addressed_cfg, dict):
        decisions_cfg["addressed"] = str(addressed_cfg.get("mode", "on"))
    if decisions_cfg:
        raw_cfg["decisions"] = decisions_cfg
    cfg = parse_household_config(raw_cfg, environ={"SIM_ABS_TOKEN": "sim-abs-fake"})
    with _no_hosted_keys():  # the core reads these from the process itself: a simulated house must not find the real ones
        brain = HouseholdBrain(cfg)
    if isinstance(addressed_cfg, dict):
        from household.skill_router import SkillRouter

        brain._skill_router = SkillRouter(local_client=ScriptedDecisionClient(addressed_cfg.get("scores") or {}))
    ha = InProcessHa(scene.house)
    abs_fake = InProcessAbs(scene.house.books) if scene.house.books else None

    # Inject our real HaClient subclass (in-memory HTTP _req) and fake ABS into the scene's place.
    pl_obj = brain._places[place_name]
    brain._places[place_name] = replace(pl_obj, ha=ha)
    if pl_obj.home is not None:
        pl_obj.home._ha = ha
    if pl_obj.media is not None:
        pl_obj.media.ha = ha
        pl_obj.media.abs = abs_fake  # type: ignore[assignment]
    brain._local_llm = llm  # type: ignore[assignment]
    if pl_obj.home is not None:
        pl_obj.home.refresh()
    hh_dev = cfg.web_devices()[device_id]
    return brain, hh_dev, ha, abs_fake


def person_by_name(people: tuple[PersonSpec, ...], name: str) -> PersonSpec | None:
    low = name.strip().lower()
    return next((p for p in people if p.slug == low), None)


def timer_rows(brain: HouseholdBrain) -> list[tuple[str, str, int, str]]:
    return [
        (str(k), str(lbl), int(fired), str(owner or ""))
        for k, lbl, fired, owner in brain.timers._db.execute(
            "SELECT kind, label, fired, owner FROM timers ORDER BY id"
        ).fetchall()
    ]


def memory_texts(brain: HouseholdBrain, person_slug: str) -> list[str]:
    mem = brain._memory_policy
    if mem is None:
        return []
    mem.flush()
    out: list[str] = []
    window = getattr(mem, "_window", ())
    for row in window:
        said_by = str(getattr(row, "said_by", "") or "").lower()
        scope = str(getattr(row, "visibility", "") or "").lower()
        text = str(getattr(row, "text", "") or "")
        if person_slug in said_by or (scope == "person" and person_slug in text.lower()):
            out.append(text)
    if brain._log_memory is not None:
        with brain._log_memory._lock:
            rows = brain._log_memory.db.execute(
                "SELECT said_by, text FROM events WHERE forgotten_at IS NULL"
            ).fetchall()
        for said_by, text in rows:
            if person_slug in str(said_by or "").lower() and str(text) not in out:
                out.append(str(text))
    return out
