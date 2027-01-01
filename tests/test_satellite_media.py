"""Tests for satellite media routing, streaming grants, ebooks, DRM refusal, generic queries, and near-match offers."""

from __future__ import annotations

import io
import json
import stat
import wave
import zipfile
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest
from onmysayso_books.shelf import EbookShelf, EpubDrmError, is_drm_protected
from onmysayso_protocol import messages as proto_m
from onmysayso_tools.audiobookshelf import AbsBook, AbsClient, AbsPlayback
from onmysayso_tools.ha import HaClient
from onmysayso_tools.media import (
    DRM_EBOOK_MSG,
    PLEX_NO_STREAM,
    REFUSED_BOOK,
    REFUSED_SEARCH,
    SPOTIFY_NO_STREAM,
    CallerTarget,
    ConfirmAsk,
    MediaConfig,
    MediaTool,
)
from onmysayso_tools.outcome import Changed, Heard, Untried
from onmysayso_tools.spotify import Found, SpotifyClient
from onmysayso_tools.stream_proxy import IterableStreamSource, StreamRegistry

SOUNDBAR = "media_player.living_room_sonos"
KITCHEN = "media_player.kitchen_sonos"
ABS_TOKEN = "SECRET_ABS_TOKEN_99999"
ABS_URL = "http://abs.internal.lan:13378"


def _wav_bytes(n_samples: int = 2400, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x10" * n_samples)
    return buf.getvalue()


@dataclass
class FakeHA(HaClient):
    url: str = "http://ha.internal:8123"
    token: str = "ha-tok"
    dry_run: bool = False
    states: dict[str, dict[str, Any]] = field(default_factory=dict)
    posts: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    ma_catalog: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def service_domains(self) -> set[str]:
        return {"music_assistant", "media_player"}

    def music_assistant_entry(self, entity_id: str) -> str | None:
        return "ma-entry-1"

    def music_assistant_search(self, config_entry_id: str, name: str, *, media_type: str | None = None,
                               artist: str | None = None, limit: int = 5) -> dict[str, list[dict[str, Any]]]:
        return self.ma_catalog

    def state(self, entity_id: str) -> dict[str, Any]:
        return self.states.get(entity_id, {"state": "idle", "attributes": {"volume_level": 0.4}})

    def media_call(self, service: str, entity_id: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        self.posts.append((f"/api/services/{service}", {"entity_id": entity_id, **(data or {})}))
        return {}


@dataclass
class FakeAbs(AbsClient):
    url: str = ABS_URL
    token: str = ABS_TOKEN
    books: list[AbsBook] = field(default_factory=list)
    saved: list[tuple[str, float, float]] = field(default_factory=list)
    opened: list[str] = field(default_factory=list)
    offset_s: float = 0.0

    def search(self, query: str, limit: int = 4) -> list[AbsBook]:
        q = query.lower()
        return [b for b in self.books if q in b.title.lower() or q in b.author.lower()][:limit]

    def start(self, item_id: str, title: str = "") -> AbsPlayback:
        self.opened.append(item_id)
        book = next(b for b in self.books if b.item_id == item_id)
        return AbsPlayback(
            item_id=item_id,
            title=title or book.title,
            url=f"{self.url}/public/session/sess1/track/1",
            offset_s=self.offset_s,
            track_start_s=0.0,
            duration_s=3600.0,
            track_duration_s=3600.0,
        )

    def open_stream(self, playback: AbsPlayback, *, range_start: int | None = None) -> Any:
        return IterableStreamSource([_wav_bytes()], content_type="audio/wav")

    def save_progress(self, item_id: str, current_s: float, duration_s: float) -> None:
        self.saved.append((item_id, current_s, duration_s))


class FakeSpotify(SpotifyClient):
    def __init__(self, hit: Found | None = None) -> None:
        super().__init__(client_id="cid", client_secret="csec")
        self._hit = hit

    def check(self) -> None:
        return

    def find(self, name: str, kind: str | None = None) -> Found | None:
        return self._hit


class FakeSynth:
    sample_rate = 24000

    async def synthesize_pcm(self, text: str) -> AsyncGenerator[bytes, None]:
        yield b"\x00\x20" * max(100, len(text) * 10)


class AnsweringTool(MediaTool):
    """With a satellite at the other end that says it plays, as a real one does once sound comes out."""

    def run(self, args: Any, *, caller: CallerTarget | None = None, **kw: Any) -> str:
        if caller is None or caller.send_play is None:
            return super().run(args, caller=caller, **kw)
        send = caller.send_play

        def play(msg: proto_m.StreamPlay) -> None:
            send(msg)
            self.on_stream_state(caller.session_id, msg.stream_id, "playing", position_s=0.0)

        return super().run(args, caller=replace(caller, send_play=play), **kw)


class RecordingCaller:
    def __init__(self, session_id: str = "s-call-1", *, can_play: bool = True, in_house: bool = False,
                 label: str = "this call") -> None:
        self.played: list[proto_m.StreamPlay] = []
        self.controls: list[proto_m.StreamControl] = []
        self.target = CallerTarget(
            session_id=session_id,
            device_id="dev-1",
            can_play=can_play,
            in_house=in_house,
            label=label,
            send_play=self.played.append,
            send_control=self.controls.append,
        )


def _cfg(backend: str = "music_assistant", *, audiobooks: bool = True) -> MediaConfig:
    return MediaConfig(
        speakers={"living room": SOUNDBAR, "kitchen": KITCHEN},
        default_room="living room",
        music_backend=backend,
        audiobooks=audiobooks,
    )


def _ma_track(name: str, artist: str, uri: str = "library://track/1") -> dict[str, Any]:
    return {"name": name, "uri": uri, "media_type": "track", "artists": [{"name": artist}]}


def _write_epub(path: Path, *, title: str = "Harbor Signal", author: str = "M. Verne",
                chapters: tuple[str, ...] = ("Chapter One", "Chapter Two"),
                extra_files: dict[str, bytes] | None = None) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr("META-INF/container.xml",
                    '<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                    '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        manifest = "".join(
            f'<item id="c{i}" href="ch{i}.xhtml" media-type="application/xhtml+xml"/>' for i in range(len(chapters))
        )
        spine = "".join(f'<itemref idref="c{i}"/>' for i in range(len(chapters)))
        zf.writestr("OEBPS/content.opf",
                    f'<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
                    f'<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
                    f'<dc:title>{title}</dc:title><dc:creator>{author}</dc:creator><dc:language>en</dc:language>'
                    f'<dc:identifier>id-1</dc:identifier></metadata>'
                    f'<manifest>{manifest}</manifest><spine>{spine}</spine></package>')
        for i, ch_title in enumerate(chapters):
            zf.writestr(f"OEBPS/ch{i}.xhtml",
                        f'<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><head><title>{ch_title}</title></head>'
                        f'<body><h1>{ch_title}</h1><p>The tide turned quietly in the bay. Bells rang far away.</p></body></html>')
        for name, data in (extra_files or {}).items():
            zf.writestr(name, data)
    return path


# ------------------------------------------------------------------ 1. WHERE


def test_here_and_this_device_play_on_asking_satellite_not_living_room() -> None:
    ha = FakeHA(ma_catalog={"tracks": [_ma_track("Rainlight", "Northbound")]})
    caller = RecordingCaller(in_house=True, label="this device")
    tool = AnsweringTool(ha, _cfg(), stream_opener=lambda _f, _k: IterableStreamSource([_wav_bytes()]))

    out = tool.run(
        {"action": "play", "kind": "music", "query": "Rainlight", "room": "this device"},
        room_hint="living room",
        said="Can you play Rainlight on this device?",
        may_send_out=True,
        caller=caller.target,
    )
    assert isinstance(out, Changed)
    assert ha.posts == [], "must never start music in the living room when asked for this device"
    assert len(caller.played) == 1
    assert caller.played[0].url.startswith("/stream/")
    assert "this device" in out


@pytest.mark.parametrize("said", ["play the audiobook Deep Harbor on the device that I'm talking to you on",
                                  "play the audiobook Deep Harbor on the phone I\u2019m speaking on", "play Deep Harbor on this computer"])
def test_the_device_somebody_talks_to_is_meant_also_in_a_room_with_a_speaker(said: str) -> None:
    ha, caller = FakeHA(), RecordingCaller(in_house=True, label="this device")
    tool = AnsweringTool(ha, _cfg(), abs=FakeAbs(books=[AbsBook("b1", "Deep Harbor", "J. Conrad")]))
    tool.run({"action": "play", "kind": "audiobook", "query": "Deep Harbor"}, room_hint="living room", said=said, may_play_audiobooks=True,
             caller=caller.target)
    assert len(caller.played) == 1 and ha.posts == []


def test_outside_house_without_named_room_plays_on_satellite_never_living_room() -> None:
    ha = FakeHA(ma_catalog={"tracks": [_ma_track("Rainlight", "Northbound")]})
    caller = RecordingCaller(in_house=False, label="this call")
    tool = AnsweringTool(ha, _cfg(), stream_opener=lambda _f, _k: IterableStreamSource([_wav_bytes()]))

    out = tool.run(
        {"action": "play", "kind": "music", "query": "Rainlight"},
        room_hint="!abc123:example.org",
        said="play Rainlight",
        may_send_out=True,
        caller=caller.target,
    )
    assert isinstance(out, Changed)
    assert ha.posts == []
    assert len(caller.played) == 1
    assert "this call" in out


def test_outside_house_without_stream_support_refuses_instead_of_living_room() -> None:
    ha = FakeHA(ma_catalog={"tracks": [_ma_track("Rainlight", "Northbound")]})
    caller = RecordingCaller(can_play=False, in_house=False, label="this call")
    tool = AnsweringTool(ha, _cfg())

    out = tool.run(
        {"action": "play", "kind": "music", "query": "Rainlight"},
        room_hint="!abc123:example.org",
        said="play Rainlight",
        may_send_out=True,
        caller=caller.target,
    )
    assert isinstance(out, Untried)
    assert ha.posts == [] and caller.played == []


def test_outside_house_naming_a_room_plays_there_and_says_which_room() -> None:
    ha = FakeHA(ma_catalog={"tracks": [_ma_track("Rainlight", "Northbound")]})
    caller = RecordingCaller(in_house=False, label="this call")
    tool = AnsweringTool(ha, _cfg())

    out = tool.run(
        {"action": "play", "kind": "music", "query": "Rainlight", "room": "living room"},
        room_hint="!abc123:example.org",
        said="play Rainlight in the living room",
        may_send_out=True,
        caller=caller.target,
    )
    assert isinstance(out, Changed) and not isinstance(out, Heard)
    assert "living room" in out.lower()
    assert len(ha.posts) == 1 and caller.played == []


def test_in_house_room_without_speaker_falls_back_to_asking_satellite() -> None:
    ha = FakeHA(ma_catalog={"tracks": [_ma_track("Rainlight", "Northbound")]})
    caller = RecordingCaller(in_house=True, label="this device")
    tool = AnsweringTool(ha, _cfg(), stream_opener=lambda _f, _k: IterableStreamSource([_wav_bytes()]))

    out = tool.run(
        {"action": "play", "kind": "music", "query": "Rainlight"},
        room_hint="study",  # not in speakers
        said="play Rainlight",
        may_send_out=True,
        caller=caller.target,
    )
    assert isinstance(out, Changed)
    assert ha.posts == []
    assert len(caller.played) == 1


def test_outside_house_control_never_touches_house_speaker_unasked() -> None:
    ha = FakeHA()
    caller = RecordingCaller(can_play=False, in_house=False, label="this call")
    tool = AnsweringTool(ha, _cfg())

    out = tool.run({"action": "pause"}, room_hint="!abc123:example.org", said="pause", caller=caller.target)
    assert isinstance(out, Untried)
    assert ha.posts == []


# ------------------------------------------------------------------ 2. WHAT (generic & near-match offers)


@pytest.mark.parametrize("query", ["music", "some music", "a song", "something", "songs"])
def test_generic_music_request_is_not_treated_as_an_album_title(query: str) -> None:
    ha = FakeHA(ma_catalog={"albums": [{"name": "Music", "uri": "library://album/1", "media_type": "album", "artists": []}]})
    tool = AnsweringTool(ha, _cfg())

    out = tool.run({"action": "play", "kind": "music", "query": query}, room_hint="living room",
                   said=f"can I have you play me {query}", may_send_out=True)
    assert isinstance(out, Untried)
    assert ha.posts == []


def test_resembling_title_is_offered_not_played() -> None:
    # "Harbour" resembles "Harbour Song" (ratio < 0.8), so it must be offered instead of played.
    ha = FakeHA(ma_catalog={"tracks": [_ma_track("Harbour Song", "The Rovers", uri="library://track/harbour")]})
    tool = AnsweringTool(ha, _cfg())

    out = tool.run({"action": "play", "kind": "music", "query": "Harbour"}, room_hint="living room",
                   said="play Harbour", may_send_out=True)
    assert isinstance(out, ConfirmAsk)
    assert "did you mean" in out.lower()
    assert "harbour song" in out.lower()
    assert ha.posts == []

    # Saying yes runs the exact action.
    out2 = tool.run({"_exact": out.confirm[1]["_exact"]}, room_hint="living room", may_send_out=True)
    assert isinstance(out2, Changed)
    assert len(ha.posts) == 1


# ------------------------------------------------------------------ 3. AUDIOBOOKS & EBOOKS


def test_audiobook_streams_to_satellite_without_leaking_upstream_url_or_token() -> None:
    fake_abs = FakeAbs(books=[AbsBook("b1", "Deep Harbor", "J. Conrad")], offset_s=120.0)
    caller = RecordingCaller(in_house=False, label="this call")
    tool = AnsweringTool(FakeHA(), _cfg(), abs=fake_abs)

    out = tool.run(
        {"action": "play", "kind": "audiobook", "query": "Deep Harbor"},
        room_hint="!abc123:example.org",
        said="play the audiobook Deep Harbor",
        may_play_audiobooks=True,
        caller=caller.target,
    )
    assert isinstance(out, Changed) and "resuming at 2 minutes" in out.lower()
    assert len(caller.played) == 1
    sent = caller.played[0]
    assert sent.url.startswith("/stream/")
    assert ABS_TOKEN not in sent.url and ABS_URL not in sent.url and ABS_TOKEN not in out
    assert sent.seek_s is None  # the stream begins at the place: a satellite need not find it in the file

    # Position report from owning session saves progress back to Audiobookshelf.
    assert tool.on_stream_state(caller.target.session_id, sent.stream_id, "paused", position_s=245.5) is True
    assert fake_abs.saved == [("b1", 120.0 + 245.5, 3600.0)]

    # Another session CANNOT spoof stream state or save progress.
    assert tool.on_stream_state("other-session", sent.stream_id, "stopped", position_s=999.0) is False
    assert len(fake_abs.saved) == 1


def test_ebook_offered_when_no_audiobook_and_streams_chapter_by_chapter(tmp_path: Path) -> None:
    _write_epub(tmp_path / "harbor.epub", title="Harbor Signal", author="M. Verne",
                chapters=("First Crossing", "Second Crossing"))
    shelf = EbookShelf(tmp_path, progress_path=tmp_path / "ebook-progress.json",
                       synth_factory=FakeSynth)
    caller = RecordingCaller(in_house=False, label="this call")
    tool = AnsweringTool(FakeHA(), _cfg(audiobooks=False), ebooks=shelf)

    # First ask: only ebook exists -> ask first!
    out = tool.run(
        {"action": "play", "query": "Harbor Signal by M. Verne"},
        room_hint="!abc123:example.org",
        said="Can you play Harbor Signal by M. Verne",
        may_play_audiobooks=True,
        caller=caller.target,
    )
    assert isinstance(out, ConfirmAsk)
    assert "ebook" in out.lower() and "shall i read it to you" in out.lower()
    assert caller.played == []

    # Confirm: streams chapter 1!
    out2 = tool.run({"_exact": out.confirm[1]["_exact"]}, may_play_audiobooks=True, caller=caller.target)
    assert isinstance(out2, Changed) and "chapter 1 of 2" in out2.lower()
    assert len(caller.played) == 1
    first = caller.played[0]

    # Open the stream and drain chapter 1 bytes (verifies WAV header + progress saved with 0600 mode).
    opened = tool.streams.open(first.url.removeprefix("/stream/"))
    assert opened is not None
    ctype, src = opened
    assert ctype == "audio/wav"
    data = b"".join(src.iter_chunks())
    assert data.startswith(b"RIFF") and len(data) > 44
    # The place is what was heard, not what was made ahead of it.
    assert shelf.get_progress(out.confirm[1]["_exact"].item_id)["chapter_index"] == 0
    assert shelf.get_progress(out.confirm[1]["_exact"].item_id)["sentence_index"] == 0
    prog_mode = stat.S_IMODE((tmp_path / "ebook-progress.json").stat().st_mode)
    assert prog_mode == 0o600

    # When chapter 1 ends, chapter 2 starts automatically.
    assert tool.on_stream_state(caller.target.session_id, first.stream_id, "ended", position_s=5.0) is True
    assert len(caller.played) == 2
    assert "chapter 2 of 2" in caller.played[1].title.lower()


def test_both_audiobook_and_ebook_ask_which_one(tmp_path: Path) -> None:
    _write_epub(tmp_path / "signal.epub", title="Harbor Signal", author="M. Verne")
    shelf = EbookShelf(tmp_path, synth_factory=FakeSynth)
    fake_abs = FakeAbs(books=[AbsBook("b1", "Harbor Signal", "M. Verne")])
    caller = RecordingCaller(in_house=False, label="this call")
    tool = AnsweringTool(FakeHA(), _cfg(), abs=fake_abs, ebooks=shelf)

    out = tool.run(
        {"action": "play", "query": "Harbor Signal by M. Verne"},
        room_hint="!abc123:example.org",
        said="Can you play Harbor Signal by M. Verne",
        may_play_audiobooks=True,
        caller=caller.target,
    )
    assert "both an audiobook and an ebook" in out.lower()
    assert caller.played == []


def test_drm_protected_ebook_is_refused_honestly(tmp_path: Path) -> None:
    lcp = _write_epub(tmp_path / "lcp.epub", title="Locked Tales", author="A. Writer",
                      extra_files={"META-INF/license.lcpl": b"{}"})
    enc = _write_epub(tmp_path / "enc.epub", title="Sealed Volume", author="B. Writer",
                      extra_files={"META-INF/encryption.xml": (
                          b'<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                          b'<EncryptedData xmlns="http://www.w3.org/2001/04/xmlenc#">'
                          b'<EncryptionMethod Algorithm="http://www.w3.org/2001/04/xmlenc#aes128-cbc"/>'
                          b'<CipherData><CipherReference URI="OEBPS/ch0.xhtml"/></CipherData>'
                          b'</EncryptedData></encryption>')})
    font_obf = _write_epub(tmp_path / "font.epub", title="Open Typography", author="C. Writer",
                           extra_files={"META-INF/encryption.xml": (
                               b'<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                               b'<EncryptedData xmlns="http://www.w3.org/2001/04/xmlenc#">'
                               b'<EncryptionMethod Algorithm="http://www.idpf.org/2008/embedding"/>'
                               b'<CipherData><CipherReference URI="OEBPS/fonts/body.ttf"/></CipherData>'
                               b'</EncryptedData></encryption>')})
    assert is_drm_protected(lcp) is True
    assert is_drm_protected(enc) is True
    assert is_drm_protected(font_obf) is False

    shelf = EbookShelf(tmp_path, synth_factory=FakeSynth)
    entry_lcp = next(e for e in shelf.list_books() if e.title == "Locked Tales")
    with pytest.raises(EpubDrmError):
        shelf.read_book(entry_lcp)

    caller = RecordingCaller(in_house=False, label="this call")
    tool = AnsweringTool(FakeHA(), _cfg(audiobooks=False), ebooks=shelf)
    out = tool.run({"action": "play", "kind": "ebook", "query": "Locked Tales"},
                   may_play_audiobooks=True, caller=caller.target)
    assert isinstance(out, Untried) and DRM_EBOOK_MSG in out.said
    assert "unprotected" in out.lower() and "audiobook" in out.lower()
    assert caller.played == []


# ------------------------------------------------------------------ 4. UNSTREAMABLE & RIGHTS


def test_spotify_and_plex_on_satellite_refuse_honestly() -> None:
    caller = RecordingCaller(in_house=False, label="this call")
    sp_tool = AnsweringTool(FakeHA(), _cfg("spotify"), spotify=FakeSpotify(Found("track", "X", "Y", ("spotify:track:1234567890",), True)))
    out_sp = sp_tool.run({"action": "play", "kind": "music", "query": "X"}, may_send_out=True, caller=caller.target)
    assert out_sp is SPOTIFY_NO_STREAM and caller.played == []

    plex_tool = AnsweringTool(FakeHA(), _cfg("plex"))
    out_plex = plex_tool.run({"action": "play", "kind": "music", "query": "X"}, may_send_out=True, caller=caller.target)
    assert out_plex is PLEX_NO_STREAM and caller.played == []


def test_guest_and_private_turn_rules_preserved_on_satellite(tmp_path: Path) -> None:
    _write_epub(tmp_path / "open.epub", title="Public Harbor", author="D. Writer")
    shelf = EbookShelf(tmp_path, synth_factory=FakeSynth)
    fake_abs = FakeAbs(books=[AbsBook("b1", "Deep Harbor", "J. Conrad")])
    caller = RecordingCaller(in_house=False, label="this call")
    tool = AnsweringTool(FakeHA(), _cfg(), abs=fake_abs, ebooks=shelf)

    assert tool.run({"action": "play", "kind": "ebook", "query": "Public Harbor"},
                    may_play_audiobooks=False, caller=caller.target) is REFUSED_BOOK
    assert tool.run({"action": "play", "kind": "audiobook", "query": "Deep Harbor"},
                    may_play_audiobooks=False, caller=caller.target) is REFUSED_BOOK
    assert tool.run({"action": "play", "kind": "music", "query": "Rainlight"},
                    may_send_out=False, caller=caller.target) is REFUSED_SEARCH
    assert caller.played == []


def test_stream_registry_expiry_revocation_and_opaque_token() -> None:
    now = [100.0]
    reg = StreamRegistry(clock=lambda: now[0], default_ttl_s=60.0)
    secret_url = "http://abs.internal:13378/secret?token=TOPSECRET"
    grant = reg.register(
        session_id="s1",
        device_id="d1",
        kind="audiobook",
        title="Book",
        open_stream=lambda: IterableStreamSource([b"abc"]),
    )
    assert secret_url not in grant.path and "TOPSECRET" not in grant.path
    assert grant.path.startswith("/stream/")
    assert reg.open("wrong-token") is None
    assert reg.open(grant.token) is not None

    # Expiry blocks access: also to an address that was opened, whose sound goes on (a book is longer than an address lives).
    never = reg.register(session_id="s0", device_id="d0", kind="audiobook", title="Other", open_stream=lambda: IterableStreamSource([b"abc"]))
    now[0] = 161.0
    assert reg.open(grant.token) is None and reg.open(never.token) is None
    assert reg.get(never.stream_id) is None and reg.get(grant.stream_id) is grant
    reg.revoke_session("s1")

    # Disconnect revokes active grants immediately.
    g2 = reg.register(session_id="s2", device_id="d2", kind="music", title="Song",
                      open_stream=lambda: IterableStreamSource([b"xyz"]))
    reg.revoke_session("s2")
    assert reg.open(g2.token) is None
    assert reg.count() == 0


def test_protocol_stream_messages_reject_upstream_urls_and_tokens() -> None:
    ok_path = "/stream/" + "a" * 32
    play = proto_m.StreamPlay("st-1", ok_path, "audiobook", "Deep Harbor", seek_s=12.5, volume=70)
    assert proto_m.parse_server(proto_m.encode(play)) == play

    ctrl = proto_m.StreamControl("st-1", "pause")
    assert proto_m.parse_server(proto_m.encode(ctrl)) == ctrl

    st = proto_m.StreamState("st-1", "playing", position_s=42.0, volume=70)
    assert proto_m.parse_client(proto_m.encode(st)) == st

    for bad_url in (
        "http://abs.internal:13378/public/session/s1/track/1",
        "https://cdn.example.com/song.mp3?token=secret",
        "/stream/short",
        "/stream/" + "a" * 32 + "?x=1",
        "/api/items/123",
    ):
        with pytest.raises(proto_m.ProtocolError):
            proto_m.parse_server(json.dumps({
                "type": "stream.play", "stream_id": "st-1", "url": bad_url, "kind": "music", "title": "X",
            }))


def test_satellite_controls_and_volume_cap() -> None:
    ha = FakeHA(ma_catalog={"tracks": [_ma_track("Rainlight", "Northbound")]})
    caller = RecordingCaller(in_house=False, label="this call")
    tool = AnsweringTool(ha, _cfg(), stream_opener=lambda _f, _k: IterableStreamSource([_wav_bytes()]))

    tool.run({"action": "play", "kind": "music", "query": "Rainlight"}, may_send_out=True, caller=caller.target)
    assert "playing" in tool.run({"action": "now_playing"}, caller=caller.target).lower()
    tool.run({"action": "pause"}, caller=caller.target)
    tool.run({"action": "resume"}, caller=caller.target)
    vol_out = tool.run({"action": "volume", "level": 95}, caller=caller.target)
    assert "70 percent" in vol_out and "most i will set" in vol_out.lower()
    tool.run({"action": "stop"}, caller=caller.target)
    assert [c.action for c in caller.controls] == ["pause", "resume", "volume", "stop"]
    assert caller.controls[2].volume == 70
    assert tool.streams.active_for_session(caller.target.session_id) is None
