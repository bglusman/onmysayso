"""Regression tests for every review finding, surviving mutant, and cut-off mutant."""

from __future__ import annotations

import asyncio
import io
import threading
import time
import wave
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from onmysayso_books.shelf import EbookShelf
from onmysayso_client.core_brain import CoreBrain, is_loopback_url, stream_http_url
from onmysayso_client.hearing import CallAccountPicker
from onmysayso_client.people import People
from onmysayso_client.settings import CoreConfig, core_section
from onmysayso_protocol import messages as proto_m
from onmysayso_tools.audiobookshelf import AbsBook, AbsClient, AbsPlayback
from onmysayso_tools.ha import HaClient
from onmysayso_tools.media import (
    REFUSED_BOOK,
    CallerTarget,
    MediaConfig,
    MediaTool,
    say_stopped,
)
from onmysayso_tools.outcome import Changed, Untried
from onmysayso_tools.stream_proxy import IterableStreamSource, RangedFile, StreamRegistry
from onmysayso_voice.speakerid.access import Cap
from onmysayso_voice.speakerid.introduce import _STRANGER, Introductions
from onmysayso_voice.speakerid.picker import KnownBy
from onmysayso_voice.speakerid.policy import ProfileStore, Role, Tier, VoiceChannel
from onmysayso_voice.transport import Speaker, VoiceCore
from onmysayso_voice.transport.core import _Heard, _SpeakerState
from onmysayso_voice.transport.wake_gate import TranscriptWakeDetector, WakeGate
from onmysayso_voice.transport.fake import FakeTransport, StubBrain, StubSynthesizer, StubTranscriber
from web_client import server as web_server

LIVING = "media_player.living_room"
KITCHEN = "media_player.kitchen"


def loud(ms: int) -> bytes:
    return np.full(ms * 16, 8000, dtype="<i2").tobytes()


def quiet(ms: int) -> bytes:
    return bytes(ms * 32)


def say(t: FakeTransport, who: Speaker, ms: int = 600) -> None:
    t.feed(who.identity, quiet(300) + loud(ms) + quiet(900))


async def drive(core: VoiceCore, t: FakeTransport, script: Any) -> None:
    task = asyncio.create_task(core.run(t))
    await script()
    t.close()
    await task


def _wav_bytes(n_samples: int = 2400, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x10" * n_samples)
    return buf.getvalue()


def _write_epub(path: Path, title: str, chapters: tuple[str, ...]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr("META-INF/container.xml",
                    '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                    '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        manifest = "".join(f'<item id="c{i}" href="c{i}.xhtml" media-type="application/xhtml+xml"/>' for i in range(len(chapters)))
        spine = "".join(f'<itemref idref="c{i}"/>' for i in range(len(chapters)))
        zf.writestr("OEBPS/content.opf",
                    '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
                    f'<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>{title}</dc:title>'
                    f'<dc:creator>M. Verne</dc:creator></metadata><manifest>{manifest}</manifest><spine>{spine}</spine></package>')
        for i, body in enumerate(chapters):
            zf.writestr(f"OEBPS/c{i}.xhtml",
                        f'<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Ch {i + 1}</title></head>'
                        f'<body><h1>Chapter {i + 1}</h1><p>{body}</p></body></html>')
    return path


class _FakeSynth:
    sample_rate = 24000

    async def synthesize_pcm(self, text: str):
        yield b"\x00\x01" * (self.sample_rate // 2)  # 0.5 s per piece


@dataclass
class _FakeHA(HaClient):
    url: str = "http://ha.internal:8123"
    token: str = "tok"
    dry_run: bool = False
    posts: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def state(self, entity_id: str) -> dict[str, Any]:
        return {"state": "idle", "attributes": {"volume_level": 0.4}}

    def media_call(self, service: str, entity_id: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        self.posts.append((service, {"entity_id": entity_id, **(data or {})}))
        return {}


@dataclass
class _FakeAbs(AbsClient):
    url: str = "http://abs.internal:13378"
    token: str = "secret"
    books: list[AbsBook] = field(default_factory=list)
    track_duration_s: float = 1800.0
    duration_s: float = 3600.0
    saved: list[tuple[str, float, float]] = field(default_factory=list)
    starts: list[str] = field(default_factory=list)

    def search(self, query: str, limit: int = 4) -> list[AbsBook]:
        return [b for b in self.books if query.lower() in b.title.lower()][:limit]

    def start(self, item_id: str, title: str = "") -> AbsPlayback:
        self.starts.append(item_id)
        start_s = self.track_duration_s if self.saved and self.saved[-1][1] >= self.track_duration_s else 0.0
        return AbsPlayback(
            item_id=item_id,
            title=title or item_id,
            url=f"{self.url}/track/{len(self.starts) - 1}",
            offset_s=0.0,
            track_start_s=start_s,
            duration_s=self.duration_s,
            track_duration_s=self.track_duration_s,
        )

    def open_stream(self, playback: AbsPlayback, *, range_start: int | None = None) -> Any:
        return IterableStreamSource([_wav_bytes()], content_type="audio/wav")

    def save_progress(self, item_id: str, current_s: float, duration_s: float) -> None:
        self.saved.append((item_id, current_s, duration_s))


def _cfg(*, speakers: dict[str, str] | None = None, audiobooks: bool = True) -> MediaConfig:
    return MediaConfig(
        speakers=speakers or {"living room": LIVING},
        default_room="living room",
        audiobooks=audiobooks,
        music_backend="none",
        max_volume=80,
        volume_step=10,
    )


def _caller(
    tool: MediaTool,
    *,
    session_id: str,
    device_id: str,
    room: str,
    owner: str,
    in_house: bool = True,
    can_play: bool = True,
    label: str | None = None,
) -> tuple[CallerTarget, list[proto_m.StreamPlay], list[proto_m.StreamControl]]:
    played: list[proto_m.StreamPlay] = []
    controls: list[proto_m.StreamControl] = []

    def send_play(msg: proto_m.StreamPlay) -> None:
        played.append(msg)
        tool.on_stream_state(session_id, msg.stream_id, "playing", position_s=0.0)

    target = CallerTarget(
        session_id=session_id,
        device_id=device_id,
        can_play=can_play,
        in_house=in_house,
        label=label or ("this call" if not in_house else room or "this device"),
        room=room,
        owner=owner,
        send_play=send_play,
        send_control=controls.append,
    )
    return target, played, controls


# ------------------------------------------------------------------ P1 #1

def test_p1_satellite_book_is_stop_here_for_owner_and_other_person() -> None:
    changes: list[int] = []
    ha = _FakeHA()
    ab = _FakeAbs(books=[AbsBook("b1", "Deep Harbor", "M. Verne")], track_duration_s=1800.0, duration_s=1800.0)
    tool = MediaTool(ha, _cfg(), abs=ab, on_change=lambda: changes.append(1))
    alice, played, controls = _caller(tool, session_id="s-alice", device_id="lk", room="!r1:test", owner="alice", in_house=False)
    bob, _, _ = _caller(tool, session_id="s-bob", device_id="lk", room="!r1:test", owner="bob", in_house=False)

    out = tool.run({"action": "play", "kind": "audiobook", "query": "Deep Harbor"}, room_hint="!r1:test",
                   may_play_audiobooks=True, caller=alice)
    assert isinstance(out, Changed) and len(played) == 1 and changes
    assert tool.stop_here("!r1:test", device_id="lk") == {"action": "stop"}
    assert tool.stop_here("!r2:test", device_id="lk") is None

    call = tool.asked_here("!r1:test", "stop", device_id="lk")
    assert call == {"action": "stop"}
    stopped = tool.run(call, room_hint="!r1:test", may_play_audiobooks=False, caller=bob)
    assert isinstance(stopped, Changed) and ha.posts == []
    assert controls and controls[-1].action == "stop"
    # Whoever stops it: the book is Alice's, and it stopped where it stopped.
    tool.on_stream_state("s-alice", played[0].stream_id, "stopped", position_s=300.0)
    assert ab.saved == [("b1", 300.0, 1800.0)]
    assert tool.stop_here("!r1:test", device_id="lk") is None


def test_a_book_that_somebody_else_paused_and_resumed_keeps_its_place() -> None:
    ab = _FakeAbs(books=[AbsBook("b1", "Deep Harbor", "M. Verne")], track_duration_s=9000.0, duration_s=9000.0)
    tool = MediaTool(_FakeHA(), _cfg(), abs=ab)
    alice, played, _ = _caller(tool, session_id="s-alice", device_id="lk", room="!r1:test", owner="alice", in_house=False)
    bob, _, _ = _caller(tool, session_id="s-bob", device_id="lk", room="!r1:test", owner="bob", in_house=False)
    tool.run({"action": "play", "kind": "audiobook", "query": "Deep Harbor"}, room_hint="!r1:test", may_play_audiobooks=True, caller=alice)
    for action, state, at in (("pause", "paused", 100.0), ("resume", "playing", 101.0)):
        assert isinstance(tool.run({"action": action}, room_hint="!r1:test", may_play_audiobooks=True, caller=bob), Changed)
        tool.on_stream_state("s-alice", played[0].stream_id, state, position_s=at)
    assert isinstance(tool.run({"action": "stop"}, room_hint="!r1:test", may_play_audiobooks=True, caller=alice), Changed)
    tool.on_stream_state("s-alice", played[0].stream_id, "stopped", position_s=3005.0)
    assert ab.saved[-1] == ("b1", 3005.0, 9000.0)


def test_p1_satellite_in_room_without_speaker_never_hits_living_room() -> None:
    ha = _FakeHA()
    ab = _FakeAbs(books=[AbsBook("b1", "Deep Harbor", "M. Verne")], track_duration_s=1800.0, duration_s=1800.0)
    tool = MediaTool(ha, _cfg(), abs=ab)
    study, _played, controls = _caller(tool, session_id="s-study", device_id="study-sat", room="study", owner="alice", in_house=True)

    # Nothing playing on study satellite: plain stop must NOT touch the living room.
    refused = tool.run({"action": "stop"}, room_hint="study", may_play_audiobooks=True, caller=study)
    assert isinstance(refused, Untried) and ha.posts == []

    # Start book on study satellite; plain pause/louder/carry on/stop all go to satellite.
    assert isinstance(tool.run({"action": "play", "kind": "audiobook", "query": "Deep Harbor"},
                               room_hint="study", may_play_audiobooks=True, caller=study), Changed)
    for phrase, expected in [("pause", "pause"), ("louder", "volume"), ("carry on", "resume"), ("stop", "stop")]:
        c = tool.asked_here("study", phrase, device_id="study-sat")
        assert c is not None and c["action"] == expected
        res = tool.run(c, room_hint="study", may_play_audiobooks=True, caller=study)
        assert isinstance(res, Changed)
    assert [c.action for c in controls] == ["pause", "volume", "resume", "stop"]
    assert ha.posts == []


def test_p1_satellite_plain_stop_in_wake_word_mode_reaches_core() -> None:
    brain = StubBrain("Stopped on this call.")
    brain.plays_here = lambda: True  # type: ignore[attr-defined]
    gate = WakeGate(TranscriptWakeDetector(("librarian",)), mode="wake_word")
    assert gate.admit("alice", "Librarian, what time is it", b"").action == "pass"
    assert gate.window_open("alice")
    core = VoiceCore(transcriber=StubTranscriber("stop"), synthesizer=(tts := StubSynthesizer()),
                     brain=brain, wake_gate=gate, guard_s=0)
    t = FakeTransport()
    sp = Speaker("alice", Tier.ADULT)

    async def script() -> None:
        t.add_speaker(sp)
        say(t, sp)
        await asyncio.sleep(0.15)

    asyncio.run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["stop"]
    assert tts.said == ["Stopped on this call."]


def test_p1_non_adult_cannot_resume_satellite_book() -> None:
    ha = _FakeHA()
    ab = _FakeAbs(books=[AbsBook("b1", "Deep Harbor", "M. Verne")])
    tool = MediaTool(ha, _cfg(), abs=ab)
    alice, _played, _controls = _caller(tool, session_id="s-alice", device_id="lk", room="!r1:test", owner="alice", in_house=False)
    child, _, _ = _caller(tool, session_id="s-child", device_id="lk", room="!r1:test", owner="child", in_house=False)
    assert isinstance(tool.run({"action": "play", "kind": "audiobook", "query": "Deep Harbor"},
                               room_hint="!r1:test", may_play_audiobooks=True, caller=alice), Changed)
    res = tool.run({"action": "resume"}, room_hint="!r1:test", may_play_audiobooks=False, caller=child)
    assert res == REFUSED_BOOK and ha.posts == []


def test_p1_say_stopped_passes_untried() -> None:
    assert "nothing is playing" in say_stopped(Untried("refused: nothing is playing here.", "nothing is playing here"))


# ------------------------------------------------------------------ P2 #2 & #3

def test_p2_waited_turn_behind_other_speaker_is_not_dropped_by_stale_limit() -> None:
    clock = [100.0]
    t = FakeTransport()
    brain = StubBrain("Dinner is at seven.")
    core = VoiceCore(transcriber=StubTranscriber(), synthesizer=StubSynthesizer(),
                     brain=brain, guard_s=0, wait_sign_s=0, stale_turn_s=6.0, clock=lambda: clock[0])

    async def script() -> None:
        state = _SpeakerState()
        waited = _Heard(loud(400), 99.0, 99.5, (), text="when is dinner today", read=(99.5, 99.8), waited_turn=True)
        state.pending.append(waited)
        clock[0] = 120.0  # far beyond 6.0 s stale_turn_s
        state.closed = True
        await core._work(t, Speaker("alice", Tier.ADULT), state, set())

    asyncio.run(script())
    assert [a[0] for a in brain.asked] == ["when is dinner today"]


def test_of_several_that_waited_only_the_newest_is_answered_late() -> None:
    clock = [100.0]
    brain = StubBrain("Yes.")
    core = VoiceCore(transcriber=StubTranscriber(), synthesizer=StubSynthesizer(), brain=brain, guard_s=0, wait_sign_s=0, stale_turn_s=6.0, clock=lambda: clock[0])

    async def script() -> None:
        state = _SpeakerState()
        state.pending.extend(_Heard(loud(400), 98.0 + n, 98.5 + n, (), text=f"question {n}", read=(98.5 + n, 98.8 + n), waited_turn=True) for n in (1, 2, 3))
        clock[0] = 120.0
        state.closed = True
        await core._work(FakeTransport(), Speaker("alice", Tier.ADULT), state, set())

    asyncio.run(script())
    assert [a[0] for a in brain.asked] == ["question 3"]


def test_p2_multiple_untold_action_results_all_reported_failures_first() -> None:
    core = VoiceCore(transcriber=StubTranscriber("what time is it"), synthesizer=(tts := StubSynthesizer()),
                     brain=StubBrain("It is noon."), guard_s=0)
    sp = Speaker("alice", Tier.ADULT)
    now = core._clock()
    core._untold[sp.identity] = [
        ("I dimmed the hall.", Cap.DEVICE_CONTROL, now + 60, True, False),
        ("Sorry, I couldn't lock the door.", Cap.DEVICE_CONTROL, now + 60, True, False),
    ]
    t = FakeTransport()

    async def script() -> None:
        t.add_speaker(sp)
        say(t, sp)
        while not tts.said:  # noqa: ASYNC110 - closing the call gives up a turn that has not answered yet
            await asyncio.sleep(0.01)

    asyncio.run(asyncio.wait_for(drive(core, t, script), 15))
    assert tts.said == ["Sorry, I couldn't lock the door. I dimmed the hall. It is noon."]

    # Lower-tier turn hears only the allowed untold result and leaves the higher-tier one hidden.
    child = Speaker("kid", Tier.RESTRICTED)
    tts.said.clear()
    core._untold[child.identity] = [
        ("I dimmed the hall.", Cap.LOCAL_ANSWER, core._clock() + 60, True, False),
        ("The door is unlocked.", Cap.LOCKS, core._clock() + 60, True, False),
    ]
    core._stt = StubTranscriber("what time is it")
    t2 = FakeTransport()

    kept_inside: list[str] = []

    async def script_child() -> None:
        t2.add_speaker(child)
        say(t2, child)
        while not tts.said:  # noqa: ASYNC110 - closing the call gives up a turn that has not answered yet
            await asyncio.sleep(0.01)
        kept_inside.extend(e[0] for e in core._untold.get(child.identity, ()))

    asyncio.run(asyncio.wait_for(drive(core, t2, script_child), 15))
    assert tts.said == ["I dimmed the hall. It is noon."]
    assert kept_inside == ["The door is unlocked."]


# ------------------------------------------------------------------ P2 #4 & #5

def test_p2_stream_open_runs_off_event_loop() -> None:
    started = threading.Event()
    release = threading.Event()

    class SlowBrain:
        def open_stream(self, token: str):
            started.set()
            release.wait(2.0)
            return "audio/wav", IterableStreamSource([b"RIFFdata"], content_type="audio/wav")

    async def run() -> None:
        sent_stream: list[dict[str, Any]] = []
        sent_page: list[dict[str, Any]] = []

        async def recv_never():
            await asyncio.sleep(5.0)
            return {"type": "http.disconnect"}

        stream_task = asyncio.create_task(web_server.http(
            {"type": "http", "method": "GET", "path": "/stream/abc", "query_string": b"", "headers": []},
            lambda m: _append_async(sent_stream, m),
            receive=recv_never,
            brain=SlowBrain(),
        ))
        await asyncio.to_thread(started.wait, 2.0)
        t0 = time.monotonic()
        await web_server.http(
            {"type": "http", "method": "GET", "path": "/missing", "query_string": b"", "headers": []},
            lambda m: _append_async(sent_page, m),
            brain=SlowBrain(),
        )
        elapsed = time.monotonic() - t0
        release.set()
        await stream_task
        assert elapsed < 0.2
        assert sent_page[0]["status"] == 404

    asyncio.run(run())


def test_p2_stream_disconnect_stops_fetching_blocks() -> None:
    fetches = 0

    def fetch(start: int, length: int) -> tuple[bytes, int]:
        nonlocal fetches
        fetches += 1
        time.sleep(0.01)
        return b"\x01" * length, length * 20

    rf = RangedFile(fetch, block=1024)

    class BlockSource:
        content_type = "audio/wav"

        def iter_chunks(self):
            while True:
                data = rf.read(1024)
                if not data:
                    return
                yield data

        def close(self) -> None:
            rf.close()

    class BlockBrain:
        def open_stream(self, _tok: str):
            return "audio/wav", BlockSource()

    async def run() -> None:
        sent: list[dict[str, Any]] = []
        calls = 0

        async def recv():
            nonlocal calls
            calls += 1
            if calls == 1:
                await asyncio.sleep(0.03)
                return {"type": "http.disconnect"}
            await asyncio.sleep(5.0)
            return {"type": "http.disconnect"}

        await web_server.http(
            {"type": "http", "method": "GET", "path": "/stream/abc", "query_string": b"", "headers": []},
            lambda m: _append_async(sent, m),
            receive=recv,
            brain=BlockBrain(),
        )

    asyncio.run(run())
    assert fetches < 10 and rf._closed


async def _append_async(buf: list[dict[str, Any]], item: dict[str, Any]) -> None:
    buf.append(item)


# ------------------------------------------------------------------ P2 #6 & #8

def test_p2_early_ended_on_audiobook_saves_place_and_does_not_advance() -> None:
    ha = _FakeHA()
    ab = _FakeAbs(books=[AbsBook("b1", "Long Voyage", "M. Verne")], track_duration_s=1800.0, duration_s=3600.0)
    tool = MediaTool(ha, _cfg(), abs=ab)
    dev, played, _ = _caller(tool, session_id="s-esp", device_id="esp1", room="study", owner="alice", in_house=True)

    assert isinstance(tool.run({"action": "play", "kind": "audiobook", "query": "Long Voyage"},
                               room_hint="study", may_play_audiobooks=True, caller=dev), Changed)
    assert len(ab.starts) == 1
    # Early "ended" at 12 s of an 1800 s file must keep 12 s and NOT start file 2.
    tool.on_stream_state("s-esp", played[0].stream_id, "ended", position_s=12.0)
    assert ab.saved == [("b1", 12.0, 3600.0)]
    assert len(ab.starts) == 1
    assert tool.stop_here("study", device_id="esp1") is None
    assert tool.streams.active_for_session("s-esp") is None

    # Ending near the end (1790 s of 1800 s) DOES save 1800 s and start file 2.
    assert isinstance(tool.run({"action": "play", "kind": "audiobook", "query": "Long Voyage"},
                               room_hint="study", may_play_audiobooks=True, caller=dev), Changed)
    tool.on_stream_state("s-esp", played[1].stream_id, "ended", position_s=1790.0)
    assert ab.saved[-1] == ("b1", 1800.0, 3600.0)
    assert len(ab.starts) == 3


def test_p2_after_book_ends_satellite_no_longer_counts_as_playing() -> None:
    ha = _FakeHA()
    ab = _FakeAbs(books=[AbsBook("b1", "Short Story", "M. Verne")], track_duration_s=100.0, duration_s=100.0)
    tool = MediaTool(ha, _cfg(), abs=ab)
    dev, played, _ = _caller(tool, session_id="s-1", device_id="lk", room="!r1:test", owner="alice", in_house=False)
    assert isinstance(tool.run({"action": "play", "kind": "audiobook", "query": "Short Story"},
                               room_hint="!r1:test", may_play_audiobooks=True, caller=dev), Changed)
    tool.on_stream_state("s-1", played[0].stream_id, "ended", position_s=98.0)
    assert tool.stop_here("!r1:test", device_id="lk") is None
    assert tool.asked_here("!r1:test", "carry on", device_id="lk") is None
    assert tool.streams.active_for_session("s-1") is None
    assert "satellite:s-1" not in tool._books


def test_p2_early_ended_on_ebook_keeps_chapter_and_sentence(tmp_path: Path) -> None:
    _write_epub(tmp_path / "book.epub", "Harbor Notes", ("One. Two. Three.", "Next chapter."))
    shelf = EbookShelf(tmp_path, synth_factory=_FakeSynth)
    ha = _FakeHA()
    tool = MediaTool(ha, _cfg(audiobooks=False), ebooks=shelf)
    dev, played, _ = _caller(tool, session_id="s-eb", device_id="esp1", room="study", owner="alice")
    item_id = shelf.list_books()[0].item_id
    assert isinstance(tool.run({"action": "play", "kind": "ebook", "item_id": item_id},
                               room_hint="study", may_play_audiobooks=True, caller=dev), Changed)
    # Report ended before synthesis even finished.
    tool.on_stream_state("s-eb", played[0].stream_id, "ended", position_s=0.1)
    assert len(played) == 1
    assert shelf.get_progress(item_id).get("chapter_index", 0) == 0


# ------------------------------------------------------------------ P2 #7

def test_p2_esphome_refuses_loopback_stream_url_and_uses_configured_url() -> None:
    assert is_loopback_url("http://127.0.0.1:18765/stream/x")
    assert is_loopback_url("http://localhost:18765/stream/x")
    assert is_loopback_url("http://[::1]:18765/stream/x")
    assert not is_loopback_url("http://192.0.2.10:18765/stream/x")
    assert stream_http_url("ws://127.0.0.1:18765/ws", "/stream/x", base_url="http://192.0.2.10:18765") == "http://192.0.2.10:18765/stream/x"

    errs: list[str] = []
    core_section({"core": {"url": "ws://127.0.0.1:18765/ws", "device_id": "d1", "token_env": "T",
                           "stream_url": "http://127.0.0.1:18765"}}, errs)
    assert any("loopback" in e.lower() for e in errs)

    errs2: list[str] = []
    cfg = core_section({"core": {"url": "ws://127.0.0.1:18765/ws", "device_id": "d1", "token_env": "T",
                                 "stream_url": "http://192.0.2.10:18765"}}, errs2)
    assert errs2 == [] and cfg is not None and cfg.stream_url == "http://192.0.2.10:18765"

    async def run() -> None:
        brain = CoreBrain(CoreConfig("ws://127.0.0.1:1/ws", "d1", "T"), "tok")
        seen: list[str] = []
        reported: list[tuple[str, str | None]] = []
        brain.set_stream_url_handlers(lambda _s, u, *_a: seen.append(u), lambda *_a: None)
        c = brain._client_for("alice")
        c.report_stream_state = lambda _sid, st, _p=None, _v=None, d=None: reported.append((st, d))  # type: ignore[method-assign]
        c._dispatch_stream_play({"type": "stream.play", "stream_id": "s1", "url": "/stream/" + "a" * 24, "kind": "audiobook", "title": "T"})
        assert seen == [] and reported and reported[-1][0] == "error" and "stream_url" in (reported[-1][1] or "")
        await brain.close()

    asyncio.run(run())


# ------------------------------------------------------------------ P2 #9

def test_p2_call_only_voice_does_not_break_house_introduce_or_believe(tmp_path: Path) -> None:
    profiles = tmp_path / "voices.npz"
    store = ProfileStore()
    rng = np.random.default_rng(7)
    vec = rng.normal(size=16).astype(np.float32)
    vec /= np.linalg.norm(vec)
    vec2 = np.roll(vec, 1)
    vec2[0] = -vec2[0]
    vec2 /= np.linalg.norm(vec2)
    cur_vec = [vec]
    store.enroll("robin", Role.ADULT, [vec], channel=VoiceChannel.CALL)
    store.save(profiles)

    intro = Introductions(
        brain=StubBrain("ok"),
        embed=lambda pcm: cur_vec[0],
        profiles=profiles,
        accounts={"robin": "acct-robin"},
        newcomers={"newperson": "acct-new"},
        unknown="acct-unknown",
        picker=lambda _store, _accts: None,  # type: ignore[arg-type,return-value]
        channel=VoiceChannel.HOUSE,
    )
    clip = (np.ones(24000, dtype=np.float32) * 0.2)
    assert intro._believed("robin", clip, vec, keep=False) is False
    # Enrolling a newcomer AND enrolling robin on the house channel must not raise KeyError.
    cur_vec[0] = vec2
    assert intro._learn("newperson", [clip, clip]) is None
    cur_vec[0] = vec
    assert intro._learn("robin", [clip, clip]) is None


# ------------------------------------------------------------------ P3 #10, #11, #12, #13, #14, #15

def test_p3_same_ebook_on_two_satellites_keeps_separate_marks(tmp_path: Path) -> None:
    _write_epub(tmp_path / "book.epub", "Harbor Notes", ("First. Second. Third.",))
    shelf = EbookShelf(tmp_path, synth_factory=_FakeSynth)
    entry = shelf.list_books()[0]
    _ct1, it1, ch1, _ = shelf.stream_chapter(entry, marks_key="sat-a")
    _ct2, it2, ch2, _ = shelf.stream_chapter(entry, marks_key="sat-b")
    next(it1)
    next(it1)
    next(it2)
    shelf.heard(entry.item_id, ch1, 0.0, ended=False, marks_key="sat-a")
    assert shelf.get_progress(entry.item_id)["sentence_index"] == 0
    assert (entry.item_id, ch1, "sat-a") in shelf._marks
    assert (entry.item_id, ch2, "sat-b") in shelf._marks


def test_p3_opening_ebook_stream_twice_returns_wav_header_both_times(tmp_path: Path) -> None:
    _write_epub(tmp_path / "book.epub", "Harbor Notes", ("First line.",))
    shelf = EbookShelf(tmp_path, synth_factory=_FakeSynth)
    tool = MediaTool(_FakeHA(), _cfg(audiobooks=False), ebooks=shelf)
    dev, played, _ = _caller(tool, session_id="s-eb2", device_id="esp1", room="study", owner="alice")
    item_id = shelf.list_books()[0].item_id
    assert isinstance(tool.run({"action": "play", "kind": "ebook", "item_id": item_id},
                               room_hint="study", may_play_audiobooks=True, caller=dev), Changed)
    tok = played[0].url.removeprefix("/stream/")
    o1 = tool.streams.open(tok)
    o2 = tool.streams.open(tok)
    assert o1 is not None and o2 is not None
    assert next(o1[1].iter_chunks()).startswith(b"RIFF")
    assert next(o2[1].iter_chunks()).startswith(b"RIFF")


def test_p3_non_ascii_stream_token_returns_none_not_type_error() -> None:
    reg = StreamRegistry()
    reg.register(session_id="s1", device_id="d1", kind="audiobook", title="T",
                 open_stream=lambda: IterableStreamSource([b"x"]))
    assert reg.open("\u00e9") is None

    sent: list[dict[str, Any]] = []

    class B:
        def open_stream(self, tok: str):
            return reg.open(tok)

    asyncio.run(web_server.http(
        {"type": "http", "method": "GET", "path": "/stream/\u00e9", "query_string": b"", "headers": []},
        lambda m: _append_async(sent, m),
        brain=B(),
    ))
    assert sent[0]["status"] == 404


def test_p3_owner_stop_keeps_final_report_while_revoking_token_immediately() -> None:
    ab = _FakeAbs(books=[AbsBook("b1", "Deep Harbor", "M. Verne")], track_duration_s=1800.0, duration_s=1800.0)
    tool = MediaTool(_FakeHA(), _cfg(), abs=ab)
    alice, played, _ = _caller(tool, session_id="s-alice", device_id="lk", room="!r1:test", owner="alice", in_house=False)
    assert isinstance(tool.run({"action": "play", "kind": "audiobook", "query": "Deep Harbor"},
                               room_hint="!r1:test", may_play_audiobooks=True, caller=alice), Changed)
    tok = played[0].url.removeprefix("/stream/")
    assert isinstance(tool.run({"action": "stop"}, room_hint="!r1:test", may_play_audiobooks=True, caller=alice), Changed)
    assert tool.streams.open(tok) is None
    assert tool.streams.active_for_session("s-alice") is None
    assert tool.on_stream_state("s-alice", played[0].stream_id, "stopped", position_s=42.0) is True
    assert ab.saved == [("b1", 42.0, 1800.0)]


def test_p3_shutdown_saves_active_owner_book_positions() -> None:
    ab = _FakeAbs(books=[AbsBook("b1", "Deep Harbor", "M. Verne")], track_duration_s=1800.0, duration_s=1800.0)
    tool = MediaTool(_FakeHA(), _cfg(), abs=ab)
    alice, played, _ = _caller(tool, session_id="s-alice", device_id="lk", room="!r1:test", owner="alice", in_house=False)
    assert isinstance(tool.run({"action": "play", "kind": "audiobook", "query": "Deep Harbor"},
                               room_hint="!r1:test", may_play_audiobooks=True, caller=alice), Changed)
    tool.on_stream_state("s-alice", played[0].stream_id, "playing", position_s=77.0)
    ab.saved.clear()
    tool.save_satellite_positions()
    assert ab.saved == [("b1", 77.0, 1800.0)]


@pytest.mark.parametrize("phrase", ["Meet tomorrow", "Meet up", "Meet halfway", "Meet today", "Meet later", "Meet together"])
def test_p3_common_words_after_meet_are_not_names(phrase: str) -> None:
    assert _STRANGER.fullmatch(phrase) is None


def test_p3_stranger_still_matches_real_name() -> None:
    m = _STRANGER.fullmatch("Meet Robin")
    assert m is not None and m.group(1) == "Robin"


def test_p3_esphome_url_playing_cancels_previous_timer() -> None:
    async def run() -> None:
        brain = CoreBrain(CoreConfig("ws://127.0.0.1:1/ws", "d1", "T", stream_url="http://192.0.2.10:18765"), "tok")
        brain.set_stream_url_handlers(lambda *_a: None, lambda *_a: None)
        c = brain._client_for("alice")
        c.report_stream_state = lambda *_a, **_kw: None  # type: ignore[method-assign]
        c.stream_id = "st-1"
        c.url_playing("playing")
        t1 = c._url_tick
        assert t1 is not None
        c.url_playing("paused")
        assert t1.cancelled() and c._url_tick is None
        c.url_playing("playing")
        t2 = c._url_tick
        c.url_playing("playing")
        assert t2 is not None and t2.cancelled() and c._url_tick is not None and not c._url_tick.cancelled()
        c.url_playing("paused")
        assert c._url_tick is None
        await brain.close()

    asyncio.run(run())


# ------------------------------------------------------------------ Principle (7): 3 survivors + 5 cut-off mutants

def test_survivor_no_joining_with_picker_or_voice_check() -> None:
    class _Picker:
        async def pick(self, _pcm: bytes) -> str:
            return "alice"

    class _Checker:
        async def check(self, _who: Speaker, _pcm: bytes):
            return None

    sp = Speaker("alice", Tier.ADULT)
    first = _Heard(loud(400), 0.0, 0.5, (), text="turn on the...")
    second = _Heard(loud(400), 0.6, 1.0, (), text="kitchen light")
    c_plain = VoiceCore(transcriber=StubTranscriber(), synthesizer=StubSynthesizer(), brain=StubBrain("ok"), unfinished_wait_s=0.8)
    assert c_plain._can_join(sp, first, second) is True
    c_pick = VoiceCore(transcriber=StubTranscriber(), synthesizer=StubSynthesizer(), brain=StubBrain("ok"),
                       person_picker=_Picker(), unfinished_wait_s=0.8)
    assert c_pick._can_join(sp, first, second) is False
    c_chk = VoiceCore(transcriber=StubTranscriber(), synthesizer=StubSynthesizer(), brain=StubBrain("ok"),
                      turn_checker=_Checker(), unfinished_wait_s=0.8)
    assert c_chk._can_join(sp, first, second) is False


def test_survivor_no_solo_override_respects_required_wake_word_and_turn_source() -> None:
    gate = WakeGate(TranscriptWakeDetector(("librarian",)), mode="wake_word")
    brain = StubBrain("ok")
    brain.accepts_turn_source = True  # type: ignore[attr-defined]
    seen_sources: list[str | None] = []
    orig_reply = brain.reply

    async def capture_reply(text: str, history: list[dict[str, str]], access: Any, **kw: Any) -> str:
        seen_sources.append(kw.get("turn_source"))
        return await orig_reply(text, history, access)

    brain.reply = capture_reply  # type: ignore[method-assign]
    core = VoiceCore(
        transcriber=StubTranscriber("turn on the light", "librarian, what time is it", "and tomorrow"),
        synthesizer=StubSynthesizer(),
        brain=brain,
        wake_gate=gate,
        guard_s=0,
    )
    assert not hasattr(core, "_solo_always_listen")
    alice = Speaker("alice", Tier.ADULT)
    bob = Speaker("bob", Tier.ADULT)

    class _DynamicRoster(FakeTransport):
        def __init__(self) -> None:
            super().__init__()
            self.people: list[Speaker | None] = [alice]

        async def roster(self):
            return list(self.people)

    t = _DynamicRoster()

    async def script() -> None:
        t.add_speaker(alice)
        say(t, alice)
        await asyncio.sleep(0.12)
        say(t, alice)
        await asyncio.sleep(0.12)
        t.people = [alice, bob]
        say(t, alice)
        await asyncio.sleep(0.12)

    asyncio.run(drive(core, t, script))
    assert [a[0] for a in brain.asked] == ["what time is it", "and tomorrow"]
    assert seen_sources == ["wake", "followup"]


def test_survivor_call_account_picker_drops_session_child_to_own_account(tmp_path: Path) -> None:
    profiles = tmp_path / "voices.npz"
    store = ProfileStore()
    v = np.ones(8, dtype=np.float32) / np.sqrt(8)
    store.enroll("kid", Role.CHILD, [v])
    store.save(profiles)
    people = People(model="wespeaker", profiles=profiles, unknown="someone", accounts={"kid": "kid-acct"},
                    threshold=0.4, margin=0.05, keep_s=180.0, stay_threshold=0.15, judge_s=2.5,
                    close_call_ends=False, joined_threshold=0.5, joined_margin=0.05, short_threshold=0.3,
                    newcomers={}, children=frozenset({"kid"}), still_learning=False)

    class _Inner:
        known_by = KnownBy(how="session", why="kept")

        async def pick(self, _pcm: bytes, **_kw: Any) -> str:
            return "kid-acct"

    picker = CallAccountPicker(_Inner(), people, unknown_ceiling=Tier.RESTRICTED)  # type: ignore[arg-type]
    parent = Speaker("parent-acct", Tier.ADULT)
    picked = asyncio.run(picker.pick(b"", default_speaker=parent))
    assert picked == "kid-acct" and picker.ceiling is Tier.RESTRICTED


def test_mutant_disconnect_revokes_stream() -> None:
    ab = _FakeAbs(books=[AbsBook("b1", "Deep Harbor", "M. Verne")])
    tool = MediaTool(_FakeHA(), _cfg(), abs=ab)
    alice, played, _ = _caller(tool, session_id="s-disc", device_id="lk", room="!r1:test", owner="alice", in_house=False)
    assert isinstance(tool.run({"action": "play", "kind": "audiobook", "query": "Deep Harbor"},
                               room_hint="!r1:test", may_play_audiobooks=True, caller=alice), Changed)
    tok = played[0].url.removeprefix("/stream/")
    assert tool.streams.open(tok) is not None
    tool.disconnect_caller("s-disc")
    assert tool.streams.open(tok) is None


def test_mutant_stop_revokes_stream() -> None:
    ab = _FakeAbs(books=[AbsBook("b1", "Deep Harbor", "M. Verne")])
    tool = MediaTool(_FakeHA(), _cfg(), abs=ab)
    alice, played, _ = _caller(tool, session_id="s-stop", device_id="lk", room="!r1:test", owner="alice", in_house=False)
    assert isinstance(tool.run({"action": "play", "kind": "audiobook", "query": "Deep Harbor"},
                               room_hint="!r1:test", may_play_audiobooks=True, caller=alice), Changed)
    tok = played[0].url.removeprefix("/stream/")
    assert isinstance(tool.run({"action": "stop"}, room_hint="!r1:test", may_play_audiobooks=True, caller=alice), Changed)
    assert tool.streams.open(tok) is None


def test_mutant_outside_cannot_play_in_house_without_naming_room() -> None:
    ha = _FakeHA()
    ab = _FakeAbs(books=[AbsBook("b1", "Deep Harbor", "M. Verne")])
    tool = MediaTool(ha, _cfg(), abs=ab)
    outside, _, _ = _caller(tool, session_id="s-out", device_id="chat", room="!r1:test", owner="alice",
                            in_house=False, can_play=False)
    out = tool.run({"action": "play", "kind": "audiobook", "query": "Deep Harbor"},
                   room_hint="!r1:test", may_play_audiobooks=True, caller=outside)
    assert isinstance(out, Untried) and ha.posts == []


def test_mutant_ebooks_refused_without_adult(tmp_path: Path) -> None:
    _write_epub(tmp_path / "book.epub", "Harbor Notes", ("First line.",))
    shelf = EbookShelf(tmp_path, synth_factory=_FakeSynth)
    tool = MediaTool(_FakeHA(), _cfg(audiobooks=False), ebooks=shelf)
    dev, played, _ = _caller(tool, session_id="s-kid", device_id="esp1", room="study", owner="kid")
    out = tool.run({"action": "play", "kind": "ebook", "query": "Harbor Notes"},
                   room_hint="study", may_play_audiobooks=False, caller=dev)
    assert out == REFUSED_BOOK and played == []


def test_mutant_turn_acting_frame_is_sent_by_core(tmp_path: Path) -> None:
    import sys

    core_dir = str(Path(__file__).resolve().parents[1] / "core-py")
    if core_dir not in sys.path:
        sys.path.append(core_dir)
    from household.brain import HouseholdBrain
    from household.config import parse_config

    class _Conn:
        room = "kitchen"
        busy = False
        smoke = False
        def __init__(self) -> None:
            self.caps: dict[str, list[str]] = {"audio_out": []}
            self.sent: list[Any] = []

        async def send_msg(self, msg: Any) -> None:
            self.sent.append(msg)

        async def send_stoppable(self, _r: bool, _h: bool) -> None:
            pass

        async def error(self, code: str, msg: str, turn_id: str | None = None) -> None:
            raise AssertionError((code, msg, turn_id))

    class _ToolModel:
        label, private_capable = "local:fake", True

        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, **_: Any) -> Any:
            if any(x.get("role") == "tool" for x in messages):
                yield ("text", "Timer set.")
                return
            yield ("tool_calls", [{"id": "c1", "name": "timer_set", "args": {"seconds": 30, "label": "tea"}}])

    cfg = parse_config({
        "version": 1, "state_dir": str(tmp_path / "state"), "timezone": "America/New_York",
        "llm": {"url": "http://127.0.0.1:9", "model": "m"}, "ha": {"url": "http://127.0.0.1:9", "dry_run": True},
        "devices": [{"device_id": "kitchen", "token_sha256": "a" * 64, "gateway": True, "ceiling": "unknown", "user": None,
                     "attested_accounts": {"@alice:example.org": {"person": "Alice", "ceiling": "adult"}}}],
    })

    async def run() -> list[Any]:
        brain = HouseholdBrain(cfg)
        brain._local_llm = _ToolModel()  # type: ignore[assignment]
        await brain.startup()
        try:
            dev = next(iter(cfg.web_devices().values()))
            conn = _Conn()
            await brain.on_connect(dev, conn)
            await brain.on_speaker_message(dev, conn, proto_m.SpeakerIdentify("@alice:example.org", "voice", 0.9))
            _ = [d async for d in brain.reply(
                conn=conn, device=dev, turn_id="t-act", text="set a timer for 30 seconds for tea",
                mode="normal", guest=False, child=False,
                speaker=proto_m.TurnSpeaker("@alice:example.org", voice=proto_m.SpeakerVoice(how="voice")),
                turn_source="wake",
            )]
            return conn.sent
        finally:
            await brain.shutdown()

    sent = asyncio.run(run())
    assert any(isinstance(msg, proto_m.TurnActing) and msg.turn_id == "t-act" for msg in sent)
