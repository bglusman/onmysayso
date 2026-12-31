"""Tests for Booklore shelf, token renewal, exact DTOs, place resolution, safe write-back, and streaming."""

from __future__ import annotations

import asyncio
import json
import stat
from pathlib import Path
from typing import Any

import pytest
from books_fakes import FakeSynthesizer, make_epub3
from fake_booklore import FakeBooklore, make_mobi

from onmysayso_books.booklore import (
    BookloreClient,
    BookProgress,
    ReadingSession,
    Shelf,
    parse_book_query,
    resolve_book_place,
    write_reading_place,
)
from onmysayso_books.cfi import CfiMatchKind, position_to_cfi
from onmysayso_books.mobi import read_book
from onmysayso_books.place import (
    HttpResponse,
    PlaceAuthError,
    PlaceConfigError,
    PlaceResponseError,
    SyncAction,
    TextPlace,
    position_to_xpointer,
)
from onmysayso_books.speak import speak_from_place_async

SECRET_USER = "shelf-reader"
SECRET_PASS = "s3cr3t-not-logged-pw"


def _make_sample_epub(path: Path, *, title: str = "The Salt Almanac") -> Path:
    return make_epub3(
        path,
        title=title,
        author="C. Compass",
        chapters=[
            ("c1", "ch1.xhtml", "<h1>One</h1><p>First bell rang. Second lantern lit. Third wave broke.</p>"),
            ("c2", "ch2.xhtml", "<h1>Two</h1><p>Fourth gull cried. Fifth sail rose. Sixth rope held.</p>"),
        ],
    )


def _book_dto(
    *,
    book_id: int,
    file_id: int,
    title: str,
    authors: list[str],
    book_type: str = "EPUB",
    file_name: str | None = None,
    epub_progress: dict[str, Any] | None = None,
    koreader_progress: dict[str, Any] | None = None,
    last_read_time: str | None = None,
    read_status: str = "UNREAD",
    date_finished: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    primary: dict[str, Any] = {"id": file_id, "bookType": book_type, "unknownFileField": "ignored"}
    if file_name is not None:
        primary["fileName"] = file_name
    dto: dict[str, Any] = {
        "id": book_id,
        "metadata": {"title": title, "authors": authors, "unknownMetaField": 42},
        "primaryFile": primary,
        "epubProgress": epub_progress,
        "koreaderProgress": koreader_progress,
        "lastReadTime": last_read_time,
        "readStatus": read_status,
        "dateFinished": date_finished,
        "unknownTopField": True,
    }
    if extra:
        dto.update(extra)
    return dto


def test_parse_book_query_spoken_forms() -> None:
    assert parse_book_query("Harbour Lights by Ada Quillfeather") == ("Harbour Lights", "Ada Quillfeather")
    assert parse_book_query("The Salt Almanac by C. Compass") == ("The Salt Almanac", "C. Compass")
    assert parse_book_query("by Ada Quillfeather") == ("", "Ada Quillfeather")
    assert parse_book_query("Salt Almanac") == ("Salt Almanac", "")


def test_default_transport_allows_large_book_download_up_to_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from onmysayso_books.place import MAX_RESPONSE_BYTES, _default_transport

    big = b"B" * (MAX_RESPONSE_BYTES + 2048)

    class _StubResp:
        status = 200

        def read(self, n: int) -> bytes:
            return big[:n]

    class _StubConn:
        def __init__(self, *_a: object, **_kw: object) -> None:
            pass

        def request(self, *_a: object, **_kw: object) -> None:
            pass

        def getresponse(self) -> _StubResp:
            return _StubResp()

        def close(self) -> None:
            pass

    monkeypatch.setattr("http.client.HTTPConnection", _StubConn)
    resp = _default_transport("GET", "http://127.0.0.1:6060/api/v1/books/1/content", {}, None, 2.0, max_bytes=len(big))
    assert len(resp.body) == len(big)
    with pytest.raises(PlaceResponseError, match="too large"):
        _default_transport("GET", "http://127.0.0.1:6060/api/v1/books/1/content", {}, None, 2.0, max_bytes=len(big) - 1)


def test_from_env_url_policy_secret_redaction_and_token_renewal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Public http is rejected; private http and https are accepted.
    with pytest.raises(PlaceConfigError):
        BookloreClient("http://books.example.com", SECRET_USER, SECRET_PASS)

    monkeypatch.setenv("BL_TEST_USER", SECRET_USER)
    monkeypatch.setenv("BL_TEST_PASS", SECRET_PASS)

    fake = FakeBooklore(user=SECRET_USER, password=SECRET_PASS, expired_status=401, require_token_403=True)
    epub = _make_sample_epub(tmp_path / "almanac.epub")
    fake.add_book(
        "1",
        _book_dto(book_id=1, file_id=101, title="The Salt Almanac", authors=["C. Compass"]),
        epub.read_bytes(),
    )

    client = BookloreClient.from_env(
        "http://127.0.0.1:6060",
        user_env="BL_TEST_USER",
        password_env="BL_TEST_PASS",
        transport=fake,
        cache_dir=tmp_path / "cache",
    )
    assert isinstance(client, Shelf)

    # Secrets never appear in repr.
    rep = repr(client)
    assert SECRET_USER not in rep and SECRET_PASS not in rep

    # Confirm Booklore really returns 403 when called without a token.
    unauth = fake("GET", "http://127.0.0.1:6060/api/v1/books", {}, None, 5.0)
    assert unauth.status == 403

    # First call signs in automatically (ignoring extra isDefaultPassword field).
    books = client.list_books()
    assert len(books) == 1 and books[0].title == "The Salt Almanac"
    assert books[0].progress.book_file_id == 101
    assert "fake-access-1" not in repr(client)

    # Expire access token -> client renews via /api/v1/auth/refresh transparently.
    fake.expire_all_access_tokens()
    books2 = client.list_books()
    assert len(books2) == 1
    assert any(p == "/api/v1/auth/refresh" for _m, p, _h, _b in fake.requests)

    # Expire access token AND return 403 (Booklore quirk) + expire refresh token -> falls back to re-login!
    fake.expired_status = 403
    fake.expire_all_access_tokens()
    fake.expire_all_refresh_tokens()
    books3 = client.list_books()
    assert len(books3) == 1
    login_count = sum(1 for _m, p, _h, _b in fake.requests if p == "/api/v1/auth/login")
    assert login_count == 2

    # Wrong password raises PlaceAuthError without leaking credentials.
    bad = BookloreClient("http://127.0.0.1:6060", SECRET_USER, "wrong-pw", transport=fake)
    with pytest.raises(PlaceAuthError) as exc:
        bad.list_books()
    assert "wrong-pw" not in str(exc.value) and SECRET_USER not in str(exc.value)


def test_missing_required_server_fields_raise_clear_errors() -> None:
    def _bad_login_transport(method: str, url: str, _h: dict[str, str], _b: bytes | None, _t: float) -> HttpResponse:
        return HttpResponse(200, json.dumps({"accessToken": "only-access"}).encode("utf-8"))

    c_login = BookloreClient("http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=_bad_login_transport)
    with pytest.raises(PlaceResponseError, match="refreshToken"):
        c_login.list_books()

    base = _book_dto(book_id=1, file_id=10, title="Sample", authors=["A. Writer"])
    for missing_key, match in (
        ("id", "id"),
        ("metadata", "metadata"),
        ("primaryFile", "primaryFile"),
    ):
        broken = dict(base)
        del broken[missing_key]
        fake = FakeBooklore(user=SECRET_USER, password=SECRET_PASS)
        fake.books["1"] = broken
        client = BookloreClient("http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=fake)
        with pytest.raises(PlaceResponseError, match=match):
            client.list_books()

    no_title = _book_dto(book_id=2, file_id=11, title="X", authors=["A"])
    del no_title["metadata"]["title"]
    fake_t = FakeBooklore(user=SECRET_USER, password=SECRET_PASS)
    fake_t.books["2"] = no_title
    with pytest.raises(PlaceResponseError, match="metadata.title"):
        BookloreClient("http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=fake_t).list_books()

    no_authors = _book_dto(book_id=3, file_id=12, title="X", authors=["A"])
    del no_authors["metadata"]["authors"]
    fake_a = FakeBooklore(user=SECRET_USER, password=SECRET_PASS)
    fake_a.books["3"] = no_authors
    with pytest.raises(PlaceResponseError, match="metadata.authors"):
        BookloreClient("http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=fake_a).list_books()

    no_fid = _book_dto(book_id=4, file_id=13, title="X", authors=["A"])
    del no_fid["primaryFile"]["id"]
    fake_f = FakeBooklore(user=SECRET_USER, password=SECRET_PASS)
    fake_f.books["4"] = no_fid
    with pytest.raises(PlaceResponseError, match="primaryFile.id"):
        BookloreClient("http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=fake_f).list_books()


def test_find_reading_newest_first_0_to_100_pct_and_private_fetch(tmp_path: Path) -> None:
    epub = _make_sample_epub(tmp_path / "almanac.epub")
    fake = FakeBooklore(user=SECRET_USER, password=SECRET_PASS)
    fake.add_book(
        "10",
        _book_dto(
            book_id=10,
            file_id=110,
            title="Harbour Lights",
            authors=["Ada Quillfeather"],
            epub_progress={"cfi": "epubcfi(/6/2!/4/2/1:0)", "href": "ch1.xhtml", "percentage": 0.5, "extra": 1},
            last_read_time="2026-12-28T10:00:00Z",
            read_status="READING",
        ),
        epub.read_bytes(),
    )
    fake.add_book(
        "20",
        _book_dto(
            book_id=20,
            file_id=120,
            title="The Salt Almanac",
            authors=["C. Compass"],
            epub_progress={"cfi": "epubcfi(/6/2!/4/2/1:10)", "href": "ch1.xhtml", "percentage": 4.21735},
            koreader_progress={"percentage": 1.0, "extra": "ignored"},
            last_read_time="2026-12-30T20:00:00Z",
            read_status="READING",
        ),
        epub.read_bytes(),
    )
    # Book with no progress (should not appear in reading()).
    fake.add_book("30", _book_dto(book_id=30, file_id=130, title="Quiet Harbor", authors=["D. Anchor"]))
    # Finished book (should not appear in reading()).
    fake.add_book(
        "40",
        _book_dto(
            book_id=40,
            file_id=140,
            title="Done Voyage",
            authors=["E. Helm"],
            epub_progress={"cfi": "epubcfi(/6/2!/4/2/1:0)", "href": "ch1.xhtml", "percentage": 100.0},
            read_status="READ",
            date_finished="2026-12-29T00:00:00Z",
        ),
    )

    client = BookloreClient(
        "http://127.0.0.1:6060",
        SECRET_USER,
        SECRET_PASS,
        transport=fake,
        cache_dir=tmp_path / "cache",
    )

    # Percentages 0.5 and 1.0 are NEVER multiplied by 100 (Booklore is strictly 0..100).
    b10 = client.get_book("10")
    assert b10.progress.epub_percentage == pytest.approx(0.5)
    b20 = client.get_book("20")
    assert b20.progress.epub_percentage == pytest.approx(4.21735)
    assert b20.progress.koreader_percentage == pytest.approx(1.0)
    assert b20.progress.epub_href == "ch1.xhtml"

    # Spoken queries
    assert client.find("Harbour Lights by Ada Quillfeather")[0].book_id == "10"
    assert client.find("Harbour")[0].book_id == "10"
    assert client.find("Salt Almanac")[0].book_id == "20"
    assert client.find("Harbour Lights by Wrong Author") == []

    # Currently reading, newest first ("my book" is index 0).
    reading = client.reading()
    assert [b.book_id for b in reading] == ["20", "10"]

    # Fetch writes file with private 0600 mode.
    saved = client.fetch("20")
    assert saved.read_bytes() == epub.read_bytes()
    assert stat.S_IMODE(saved.stat().st_mode) == 0o600

    # Download size limit: just at limit succeeds, 1 byte past fails.
    exact_size = len(epub.read_bytes())
    ok_client = BookloreClient(
        "http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=fake, max_book_bytes=exact_size
    )
    ok_client.fetch("20", dest=tmp_path / "ok.epub")
    small_client = BookloreClient(
        "http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=fake, max_book_bytes=exact_size - 1
    )
    with pytest.raises(PlaceResponseError, match="size limit"):
        small_client.fetch("20", dest=tmp_path / "too_big.epub")


def test_resolve_place_takes_newest_of_web_and_koreader_and_handles_no_progress(tmp_path: Path) -> None:
    epub = _make_sample_epub(tmp_path / "dual.epub")
    web_cfi, web_pct = position_to_cfi(epub, TextPlace(1, 1, 10), as_range=True)
    ko_xp, ko_pct_01 = position_to_xpointer(epub, TextPlace(2, 1, 0))
    ko_pct_100 = ko_pct_01 * 100.0

    # Case 1: KOReader is newer -> pick KOReader.
    prog_ko_newer = BookProgress(
        book_id="1",
        book_file_id=11,
        epub_progress=web_cfi,
        epub_percentage=web_pct,
        epub_updated_at=100.0,
        koreader_progress=ko_xp,
        koreader_percentage=ko_pct_100,
        koreader_updated_at=200.0,
    )
    res_ko = resolve_book_place(epub, prog_ko_newer)
    assert res_ko.source == "koreader"
    assert res_ko.place.chapter_index == 2
    assert res_ko.match_kind is CfiMatchKind.EXACT

    # Case 2: Web reader is newer -> pick web reader (CFI range start).
    prog_web_newer = BookProgress(
        book_id="1",
        book_file_id=11,
        epub_progress=web_cfi,
        epub_percentage=web_pct,
        epub_updated_at=300.0,
        koreader_progress=ko_xp,
        koreader_percentage=ko_pct_100,
        koreader_updated_at=200.0,
    )
    res_web = resolve_book_place(epub, prog_web_newer)
    assert res_web.source == "web"
    assert res_web.place.key == (1, 1, 10)
    assert res_web.match_kind is CfiMatchKind.EXACT

    # Case 3: Book without progress -> start of book, has_progress=False.
    res_none = resolve_book_place(epub, BookProgress(book_id="1", book_file_id=11))
    assert res_none.source == "none"
    assert res_none.has_progress is False
    assert res_none.match_kind == "start"
    assert res_none.place.key == (1, 0, 0)


def test_write_uses_file_progress_204_0_to_100_and_is_readable_in_list(tmp_path: Path) -> None:
    epub = _make_sample_epub(tmp_path / "write.epub")
    start_place = TextPlace(1, 1, 0)
    start_cfi, start_pct = position_to_cfi(epub, start_place)
    ahead_place = TextPlace(2, 1, 0)
    behind_place = TextPlace(1, 0, 0)

    fake = FakeBooklore(user=SECRET_USER, password=SECRET_PASS)
    fake.add_book(
        "7",
        _book_dto(
            book_id=7,
            file_id=707,
            title="The Salt Almanac",
            authors=["C. Compass"],
            epub_progress={"cfi": start_cfi, "href": "ch1.xhtml", "percentage": start_pct},
            last_read_time="2026-12-30T10:00:00Z",
            read_status="READING",
        ),
        epub.read_bytes(),
    )
    client = BookloreClient("http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=fake)

    # 1. dry_run reports what would be written without mutating server.
    dry = write_reading_place(client, "7", epub, ahead_place, before=start_place, dry_run=True)
    assert dry.action is SyncAction.WRITE and dry.dry_run is True and dry.written is False
    assert dry.cfi.startswith("epubcfi(")
    assert 1.0 < dry.percentage <= 100.0
    assert client.get_progress("7").epub_progress == start_cfi

    # 2. Moving backwards refused unless allow_back=True.
    back_kept = write_reading_place(client, "7", epub, behind_place, before=start_place)
    assert back_kept.action is SyncAction.KEEP and back_kept.written is False
    assert client.get_progress("7").epub_progress == start_cfi

    # 3. Normal forward write sends fileProgress (NO epubProgress), expects 204, verifies via GET,
    #    and is readable in the GET /api/v1/books list as well!
    ok = write_reading_place(client, "7", epub, ahead_place, before=start_place)
    assert ok.action is SyncAction.WRITE and ok.written is True and ok.verified is True
    assert ok.percentage > 1.0
    post_req = next(b for m, p, _h, b in fake.requests if m == "POST" and p == "/api/v1/books/progress")
    sent = json.loads((post_req or b"{}").decode("utf-8"))
    assert "epubProgress" not in sent
    assert sent["bookId"] == 7
    assert sent["fileProgress"] == {
        "bookFileId": 707,
        "positionData": ok.cfi,
        "positionHref": "OEBPS/text/ch2.xhtml",
        "progressPercent": round(ok.percentage, 6),
        "ttsPositionCfi": None,
    }
    assert client.get_progress("7").epub_progress == ok.cfi
    listed = client.list_books()
    assert listed[0].progress.epub_progress == ok.cfi
    assert listed[0].progress.epub_percentage == pytest.approx(ok.percentage, abs=0.01)

    # 4. Read-back catches a broken server that drops writes!
    further = TextPlace(2, 1, 15)
    fake.fail_next_write_mode = "drop"
    dropped = write_reading_place(client, "7", epub, further, before=ahead_place)
    assert dropped.written is True and dropped.verified is False
    assert "did not match" in dropped.reason

    # 5. Another device moved progress meanwhile -> refused (SyncAction.ASK), not overwritten!
    other_cfi, other_pct = position_to_cfi(epub, TextPlace(2, 1, 30))
    fake.move_progress_externally("7", cfi=other_cfi, percentage=other_pct)
    conflict = write_reading_place(client, "7", epub, further, before=ahead_place)
    assert conflict.action is SyncAction.ASK and conflict.written is False
    assert "another device" in conflict.reason
    assert client.get_progress("7").epub_progress == other_cfi


def test_reading_session_saves_on_interval_pause_end_and_stops_on_conflict(tmp_path: Path) -> None:
    epub = _make_sample_epub(tmp_path / "sess.epub")
    p0 = TextPlace(1, 0, 0)
    p1 = TextPlace(1, 1, 0)
    p2 = TextPlace(2, 0, 0)
    p3 = TextPlace(2, 1, 0)
    c0, pct0 = position_to_cfi(epub, p0)

    fake = FakeBooklore(user=SECRET_USER, password=SECRET_PASS)
    fake.add_book(
        "9",
        _book_dto(
            book_id=9,
            file_id=909,
            title="Session Book",
            authors=["X"],
            epub_progress={"cfi": c0, "href": "ch1.xhtml", "percentage": pct0},
            read_status="READING",
        ),
    )
    client = BookloreClient("http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=fake)

    resolved = resolve_book_place(epub, client.get_progress("9"))
    sess = ReadingSession(client, "9", epub, resolved, save_interval_s=180.0, started_at=0.0)
    # Just under interval -> no save.
    assert sess.on_progress(p1, now=179.0) is None
    # At interval -> saves and verifies.
    r1 = sess.on_progress(p1, now=180.0)
    assert r1 is not None and r1.written is True and r1.verified is True
    # Pause -> saves immediately.
    r2 = sess.on_pause(p2, now=190.0)
    assert r2.written is True and r2.verified is True

    # Another device moves it -> end save sees conflict and does NOT overwrite.
    other_cfi, other_pct = position_to_cfi(epub, p3)
    fake.move_progress_externally("9", cfi=other_cfi, percentage=other_pct)
    r3 = sess.on_end(TextPlace(2, 1, 5), now=200.0)
    assert r3.action is SyncAction.ASK and r3.written is False
    assert client.get_progress("9").epub_progress == other_cfi


def test_streaming_from_resolved_place_works_for_epub_and_mobi(tmp_path: Path) -> None:
    epub = _make_sample_epub(tmp_path / "stream.epub")
    mobi = make_mobi(
        tmp_path / "stream.mobi",
        "<html><body><h1>One</h1><p>Alpha one. Bravo two.</p><mbp:pagebreak/><h1>Two</h1><p>Charlie three.</p></body></html>",
        compressed=True,
    )
    for path, expected_start in (
        (epub, "Second lantern lit."),
        (mobi, "Charlie three."),
    ):
        book = read_book(path)
        target_sent = next(s for ch in book.active_chapters for s in ch.sentences if s.text == expected_start)
        start_place = TextPlace(target_sent.chapter_index, target_sent.anchor.paragraph, target_sent.anchor.char_start)
        cfi, pct = position_to_cfi(path, start_place, as_range=True)
        resolved = resolve_book_place(
            path,
            BookProgress("1", book_file_id=1, epub_progress=cfi, epub_percentage=pct, epub_updated_at=100.0),
        )
        assert resolved.match_kind is CfiMatchKind.EXACT

        async def _first_two(b=book, p=resolved.place, w=tmp_path / f"w_{path.suffix[1:]}") -> list[str]:
            out: list[str] = []
            gen = speak_from_place_async(b, w, FakeSynthesizer(), place=p, lookahead=2)
            try:
                async for sp in gen:
                    out.append(sp.sentence.text)
                    if len(out) >= 2:
                        break
            finally:
                await gen.aclose()
            return out

        got = asyncio.run(_first_two())
        assert got[0] == expected_start


# ------------------------------------------------------------------ Round 3: booklore & session repairs


def test_lost_reply_and_unverified_write_recover_instead_of_locking_session(tmp_path: Path) -> None:
    epub = _make_sample_epub(tmp_path / "recover.epub")
    p0 = TextPlace(1, 0, 0)
    p1 = TextPlace(1, 1, 0)
    p2 = TextPlace(2, 0, 0)
    p3 = TextPlace(2, 1, 0)
    c0, pct0 = position_to_cfi(epub, p0)

    fake = FakeBooklore(user=SECRET_USER, password=SECRET_PASS)
    fake.add_book(
        "5",
        _book_dto(
            book_id=5,
            file_id=505,
            title="Recovery Book",
            authors=["R. Writer"],
            epub_progress={"cfi": c0, "href": "OEBPS/text/ch1.xhtml", "percentage": pct0},
            read_status="READING",
        ),
        epub.read_bytes(),
    )

    # Simulate timeout AFTER server actually stored our write!
    class _TimeoutAfterStore:
        def __init__(self, inner: BookloreClient) -> None:
            self._inner = inner
            self.fail_next_put = False

        def get_progress(self, bid: str) -> BookProgress:
            return self._inner.get_progress(bid)

        def put_progress(self, bid: str, prog: BookProgress) -> None:
            self._inner.put_progress(bid, prog)
            if self.fail_next_put:
                self.fail_next_put = False
                raise TimeoutError("reply lost after server stored progress")

    inner = BookloreClient("http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=fake)
    wrapped = _TimeoutAfterStore(inner)
    resolved = resolve_book_place(epub, wrapped.get_progress("5"))
    sess = ReadingSession(wrapped, "5", epub, resolved, save_interval_s=10.0, started_at=100.0)  # type: ignore[arg-type]

    wrapped.fail_next_put = True
    with pytest.raises(TimeoutError):
        sess.on_progress(p1, now=110.0)
    assert sess.conflict is None

    # Failed periodic save is NOT retried on every tick (must wait full interval).
    assert sess.on_progress(p2, now=115.0) is None

    # Next scheduled save meets our OWN stored CFI and continues saving cleanly!
    r2 = sess.on_progress(p2, now=120.0)
    assert r2 is not None and r2.written is True and r2.verified is True
    assert sess.conflict is None

    # External move to a DIFFERENT CFI still conflicts and stays conflicted for the whole session.
    other_cfi, other_pct = position_to_cfi(epub, p3)
    fake.move_progress_externally("5", cfi=other_cfi, percentage=other_pct)
    r3 = sess.on_pause(TextPlace(2, 1, 5), now=130.0)
    assert r3.action is SyncAction.ASK and r3.written is False
    gets_before = sum(1 for m, p, _h, _b in fake.requests if m == "GET" and p == "/api/v1/books/5")
    r4 = sess.on_end(TextPlace(2, 1, 10), now=140.0)
    gets_after = sum(1 for m, p, _h, _b in fake.requests if m == "GET" and p == "/api/v1/books/5")
    assert r4.action is SyncAction.ASK and gets_after == gets_before


def test_unverified_write_does_not_advance_before_and_detects_pct_mismatch(tmp_path: Path) -> None:
    epub = _make_sample_epub(tmp_path / "verify.epub")
    p0 = TextPlace(1, 0, 0)
    p1 = TextPlace(1, 1, 0)
    c0, pct0 = position_to_cfi(epub, p0)

    fake = FakeBooklore(user=SECRET_USER, password=SECRET_PASS)
    fake.add_book(
        "6",
        _book_dto(
            book_id=6,
            file_id=606,
            title="Verify Book",
            authors=["V. Author"],
            epub_progress={"cfi": c0, "href": "OEBPS/text/ch1.xhtml", "percentage": pct0},
            read_status="READING",
        ),
    )
    client = BookloreClient("http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=fake)
    resolved = resolve_book_place(epub, client.get_progress("6"))
    sess = ReadingSession(client, "6", epub, resolved, save_interval_s=10.0, started_at=0.0)

    # Read-back returns altered percentage -> verified=False and before does NOT advance!
    fake.fail_next_write_mode = "alter_pct"
    r1 = sess.on_pause(p1, now=10.0)
    assert r1.written is True and r1.verified is False
    assert "percentage" in r1.reason
    assert resolved.web_place is not None
    assert sess.before == resolved.web_place.place


def test_koreader_and_web_shared_timestamp_and_koreader_only_book(tmp_path: Path) -> None:
    epub = _make_sample_epub(tmp_path / "ko_web.epub")
    web_cfi, _ = position_to_cfi(epub, TextPlace(1, 0, 0))
    ko_xp, ko_pct_01 = position_to_xpointer(epub, TextPlace(2, 1, 0))
    ko_pct_100 = ko_pct_01 * 100.0

    # Shared lastReadTime with KOReader at ~90% and web at 0%: picks KOReader, never falsely claims web is newer!
    prog_shared = BookProgress(
        book_id="1",
        book_file_id=11,
        epub_progress=web_cfi,
        epub_percentage=0.0,
        epub_updated_at=1000.4,
        koreader_progress=ko_xp,
        koreader_percentage=ko_pct_100,
        koreader_updated_at=1000.4,
        shared_timestamp=True,
    )
    res_shared = resolve_book_place(epub, prog_shared)
    assert res_shared.source == "koreader"
    assert res_shared.place.chapter_index == 2
    assert "web reader place is newer" not in res_shared.reason.lower()

    # Live KOReader timestamp 0.4s before Booklore's lastReadTime is NOT discarded!
    class _StubKoSync:
        def get(self, p: Path, *, include_skipped: bool = False) -> TextPlace:
            return TextPlace(2, 1, 0, pct=90.0, exact=True, xpointer=ko_xp, device="koreader", timestamp=1000.0)

    res_live = resolve_book_place(epub, prog_shared, koreader_sync=_StubKoSync())  # type: ignore[arg-type]
    assert res_live.source == "koreader"
    assert res_live.place.chapter_index == 2

    # Book with ONLY KOReader progress (40%, no web progress):
    # before=None must return ASK instead of blindly writing 0%!
    fake = FakeBooklore(user=SECRET_USER, password=SECRET_PASS)
    fake.add_book(
        "8",
        _book_dto(
            book_id=8,
            file_id=808,
            title="KO Only",
            authors=["K. Reader"],
            koreader_progress={"percentage": 40.0},
            last_read_time="2026-12-30T10:00:00Z",
            read_status="READING",
        ),
    )
    client = BookloreClient("http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=fake)
    out_none = write_reading_place(client, "8", epub, TextPlace(1, 0, 0), before=None)
    assert out_none.action is SyncAction.ASK and out_none.written is False


def test_file_tied_to_book_and_get_book_id_check(tmp_path: Path) -> None:
    epub = _make_sample_epub(tmp_path / "tied.epub")
    p0 = TextPlace(1, 0, 0)
    p1 = TextPlace(1, 1, 0)
    c0, pct0 = position_to_cfi(epub, p0)

    fake = FakeBooklore(user=SECRET_USER, password=SECRET_PASS)
    fake.add_book(
        "7",
        _book_dto(
            book_id=7,
            file_id=707,
            title="Tied Book",
            authors=["T. Author"],
            epub_progress={"cfi": c0, "href": "OEBPS/text/ch1.xhtml", "percentage": pct0},
            read_status="READING",
        ),
    )
    client = BookloreClient("http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=fake)

    # primaryFile.id changed on server (707 -> 999) -> refuse write!
    fake.books["7"]["primaryFile"]["id"] = 999
    swapped = write_reading_place(client, "7", epub, p1, before=p0, expected_file_id=707)
    assert swapped.action is SyncAction.ASK and swapped.written is False and swapped.verified is False
    assert "file changed" in swapped.reason.lower()

    # GET /books/7 answering with id 8 raises PlaceResponseError.
    def _wrong_id(method: str, url: str, h: dict[str, str], b: bytes | None, t: float) -> HttpResponse:
        if method == "GET" and url.endswith("/api/v1/books/7"):
            return HttpResponse(200, json.dumps(_book_dto(book_id=8, file_id=808, title="Other", authors=["X"])).encode("utf-8"))
        return fake(method, url, h, b, t)

    bad_client = BookloreClient("http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=_wrong_id)
    with pytest.raises(PlaceResponseError, match="book id 8"):
        bad_client.get_book("7")


def test_list_books_handles_large_library_and_skips_odd_records(caplog: pytest.LogCaptureFixture) -> None:
    fake = FakeBooklore(user=SECRET_USER, password=SECRET_PASS)
    pad = "d" * 3200
    for i in range(1, 401):
        fake.add_book(
            str(i),
            _book_dto(book_id=i, file_id=1000 + i, title=f"Book {i}", authors=["A. Writer"], extra={"description": pad}),
        )
    client = BookloreClient("http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=fake)
    listed = client.list_books()
    assert len(listed) == 400
    assert client.last_skipped_books == 0

    # Just under vs past max_list_bytes
    raw_len = len(json.dumps(list(fake.books.values())).encode("utf-8"))
    ok_lim = BookloreClient("http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=fake, max_list_bytes=raw_len)
    assert len(ok_lim.list_books()) == 400
    tight = BookloreClient("http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=fake, max_list_bytes=raw_len - 1)
    with pytest.raises(PlaceResponseError, match="size limit"):
        tight.list_books()

    # Mix of valid and odd records: skips the odd ones and counts them without failing the shelf.
    fake2 = FakeBooklore(user=SECRET_USER, password=SECRET_PASS)
    fake2.add_book("1", _book_dto(book_id=1, file_id=101, title="Good Book", authors=["G. Writer"]))
    fake2.books["2"] = {"id": 2, "metadata": None, "primaryFile": {"id": 102}}
    fake2.books["3"] = {"id": 3, "metadata": {"title": "No Authors", "authors": None}, "primaryFile": {"id": 103}}
    fake2.books["4"] = {"id": 4, "metadata": {"title": "Physical", "authors": ["P"]}, "primaryFile": None}
    fake2.books["5"] = _book_dto(book_id=5, file_id=105, title="Bad Pct", authors=["B"], epub_progress={"cfi": "", "percentage": 100.0001})
    c2 = BookloreClient("http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=fake2)
    with caplog.at_level("WARNING", logger="onmysayso_books.booklore"):
        res = c2.list_books()
    assert [b.book_id for b in res] == ["1"]
    assert c2.last_skipped_books == 4
    assert len(c2.last_list_warnings) == 4


def test_match_books_accounts_for_all_words_stand_by_me_and_exact_wins() -> None:
    from onmysayso_books.booklore import BookRecord, match_books

    def _rec(bid: str, title: str, author: str = "A") -> BookRecord:
        return BookRecord(bid, title, (author,), ("epub",), None, BookProgress(bid, book_file_id=1))

    shelf = [
        _rec("1", "The Salt Almanac", "C. Compass"),
        _rec("2", "Dune", "F. Herbert"),
        _rec("3", "Stand by Me", "S. King"),
        _rec("4", "Harbour Lights", "A. Quill"),
        _rec("5", "Harbour Lights: Illustrated", "M. Archivist"),
    ]
    assert match_books(shelf, "salt recipe") == []
    assert match_books(shelf, "dune messiah") == []
    assert match_books(shelf, "man") == []
    assert match_books(shelf, "the") == []
    assert [b.book_id for b in match_books(shelf, "Stand by Me")] == ["3"]
    assert [b.book_id for b in match_books(shelf, "Harbour Lights")] == ["4"]


def test_fetch_rejects_200_html_and_non_200_put_rejects_200_and_default_started_at(tmp_path: Path) -> None:
    epub = _make_sample_epub(tmp_path / "good.epub")
    cached = tmp_path / "cache" / "1.epub"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(epub.read_bytes())

    def _html_200(method: str, url: str, h: dict[str, str], b: bytes | None, t: float) -> HttpResponse:
        if method == "POST" and url.endswith("/api/v1/auth/login"):
            return HttpResponse(200, json.dumps({"accessToken": "a", "refreshToken": "r"}).encode("utf-8"))
        if method == "GET" and url.endswith("/api/v1/books/1/content"):
            return HttpResponse(200, b"<html><body>Error</body></html>")
        if method == "GET" and url.endswith("/api/v1/books/2/content"):
            return HttpResponse(500, b"boom")
        if method == "POST" and url.endswith("/api/v1/books/progress"):
            return HttpResponse(200, b"{}")  # 200 instead of 204 must be rejected!
        return HttpResponse(404, b"")

    c = BookloreClient("http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=_html_200)
    with pytest.raises(PlaceResponseError, match="error page"):
        c.fetch("1", dest=cached)
    assert cached.read_bytes() == epub.read_bytes()

    with pytest.raises(PlaceResponseError, match="HTTP 500"):
        c.fetch("2", dest=tmp_path / "x.epub")

    with pytest.raises(PlaceResponseError, match="expected 204"):
        c.put_progress("1", BookProgress("1", book_file_id=1, epub_progress="epubcfi(/6/2!/4/2/1:0)", epub_percentage=1.0))

    # ReadingSession with default started_at=None does NOT save immediately on first real-clock tick.
    class _NoSaveShelf:
        def get_progress(self, _bid: str) -> BookProgress:
            raise AssertionError("should not save on first tick")

        def put_progress(self, _bid: str, _prog: BookProgress) -> None:
            raise AssertionError("should not save on first tick")

    from onmysayso_books.booklore import ResolvedPlace

    sess = ReadingSession(
        _NoSaveShelf(),  # type: ignore[arg-type]
        "1",
        epub,
        ResolvedPlace(TextPlace(1, 0, 0), "none", "start", "no progress", book_file_id=1),
        save_interval_s=180.0,
    )
    assert sess.on_progress(TextPlace(1, 1, 0), now=1_767_000_000.0) is None
    assert sess.on_progress(TextPlace(1, 1, 0), now=1_767_000_179.0) is None


# ------------------------------------------------------------------ Round 4: P2 & P3 session repairs


def test_session_resuming_from_koreader_compares_web_and_refuses_behind(tmp_path: Path) -> None:
    epub = _make_sample_epub(tmp_path / "ko_resume.epub")
    web_p = TextPlace(1, 0, 0)
    ko_p = TextPlace(2, 0, 0)
    behind_ko = TextPlace(1, 1, 0)
    ahead_ko = TextPlace(2, 1, 0)
    web_cfi, web_pct = position_to_cfi(epub, web_p)
    ko_xp, ko_pct_01 = position_to_xpointer(epub, ko_p)

    # Case 1: Web at 0%, KOReader (live sync exact) ahead in chapter 2.
    fake = FakeBooklore(user=SECRET_USER, password=SECRET_PASS)
    fake.add_book(
        "10",
        _book_dto(
            book_id=10,
            file_id=1010,
            title="Both Readers",
            authors=["B. Author"],
            epub_progress={"cfi": web_cfi, "href": "OEBPS/text/ch1.xhtml", "percentage": web_pct},
            koreader_progress={"percentage": ko_pct_01 * 100.0},
            last_read_time="2026-12-30T10:00:00Z",
            read_status="READING",
        ),
    )

    class _StubKo:
        def get(self, _p: Path, *, include_skipped: bool = False) -> TextPlace:
            return TextPlace(
                2, 0, 0, pct=ko_pct_01 * 100.0, exact=True, xpointer=ko_xp, device="ko", timestamp=2_000_000_000.0
            )

    client = BookloreClient("http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=fake)
    resolved = resolve_book_place(epub, client.get_progress("10"), koreader_sync=_StubKo())  # type: ignore[arg-type]
    assert resolved.source == "koreader" and resolved.web_place is not None and resolved.koreader_place is not None

    sess = ReadingSession(client, "10", epub, resolved, save_interval_s=10.0, started_at=0.0)
    assert sess.expected_file_id == 1010

    # Still behind KOReader -> refused, does NOT lock session, leaves web place at 0%.
    r_behind = sess.on_pause(behind_ko, now=5.0)
    assert r_behind.written is False and r_behind.action is SyncAction.KEEP
    assert "koreader" in r_behind.reason.lower()
    assert sess.conflict is None
    assert client.get_progress("10").epub_progress == web_cfi

    # Ahead of KOReader -> compares server with WEB place (0%) and writes cleanly!
    r_ahead = sess.on_pause(ahead_ko, now=15.0)
    assert r_ahead.written is True and r_ahead.verified is True
    assert client.get_progress("10").epub_progress == r_ahead.cfi


def test_session_koreader_percentage_only_writes_only_after_sentence_past_pct(tmp_path: Path) -> None:
    epub = _make_sample_epub(tmp_path / "ko_pct_only.epub")
    book = read_book(epub)
    sents = [s for ch in book.active_chapters for s in ch.sentences]
    assert len(sents) >= 4
    # Pick a sentence near the middle and set KOReader's percentage strictly inside it.
    target = sents[1]
    ko_pct = (target.pct_start + target.pct_end) / 2.0
    nxt = sents[2]

    fake = FakeBooklore(user=SECRET_USER, password=SECRET_PASS)
    fake.add_book(
        "12",
        _book_dto(
            book_id=12,
            file_id=1212,
            title="Pct Only",
            authors=["P. Author"],
            koreader_progress={"percentage": ko_pct},
            last_read_time="2026-12-30T10:00:00Z",
            read_status="READING",
        ),
    )
    client = BookloreClient("http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=fake)
    resolved = resolve_book_place(epub, client.get_progress("12"))
    assert resolved.source == "koreader" and resolved.web_place is None
    assert resolved.koreader_place is not None and resolved.koreader_place.exact is False

    sess = ReadingSession(client, "12", epub, resolved, save_interval_s=10.0, started_at=0.0)
    before_target = TextPlace(sents[0].chapter_index, sents[0].anchor.paragraph, sents[0].anchor.char_start)
    inside_target = TextPlace(target.chapter_index, target.anchor.paragraph, target.anchor.char_start)
    past_target = TextPlace(nxt.chapter_index, nxt.anchor.paragraph, nxt.anchor.char_start)

    # Before the percentage -> NOT written.
    r1 = sess.on_pause(before_target, now=5.0)
    assert r1.written is False and r1.action is SyncAction.KEEP
    assert client.get_progress("12").has_web_progress is False

    # Inside the sentence covering the percentage (not read to its end) -> NOT written.
    r2 = sess.on_pause(inside_target, now=15.0)
    assert r2.written is False and r2.action is SyncAction.KEEP
    assert client.get_progress("12").has_web_progress is False

    # Sentence covering the percentage finished (at start of next sentence) -> WRITTEN!
    r3 = sess.on_pause(past_target, now=25.0)
    assert r3.written is True and r3.verified is True
    assert client.get_progress("12").epub_progress == r3.cfi

    # If KOReader moves ahead before the first save, session refuses with ASK.
    fake2 = FakeBooklore(user=SECRET_USER, password=SECRET_PASS)
    fake2.add_book(
        "13",
        _book_dto(
            book_id=13,
            file_id=1313,
            title="Pct Moved",
            authors=["P. Author"],
            koreader_progress={"percentage": ko_pct},
            last_read_time="2026-12-30T10:00:00Z",
            read_status="READING",
        ),
    )
    c2 = BookloreClient("http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=fake2)
    res2 = resolve_book_place(epub, c2.get_progress("13"))
    s2 = ReadingSession(c2, "13", epub, res2, save_interval_s=10.0, started_at=0.0)
    fake2.books["13"]["koreaderProgress"]["percentage"] = min(99.0, ko_pct + 20.0)
    r_moved = s2.on_pause(past_target, now=5.0)
    assert r_moved.action is SyncAction.ASK and r_moved.written is False


def test_session_always_keeps_expected_file_id(tmp_path: Path) -> None:
    from onmysayso_books.booklore import ResolvedPlace
    from onmysayso_books.place import PlaceConfigError

    epub = _make_sample_epub(tmp_path / "keep_fid.epub")
    p0 = TextPlace(1, 0, 0)
    p1 = TextPlace(1, 1, 0)
    c0, pct0 = position_to_cfi(epub, p0)

    fake = FakeBooklore(user=SECRET_USER, password=SECRET_PASS)
    fake.add_book(
        "14",
        _book_dto(
            book_id=14,
            file_id=707,
            title="Keep File Id",
            authors=["F. Author"],
            epub_progress={"cfi": c0, "href": "OEBPS/text/ch1.xhtml", "percentage": pct0},
            read_status="READING",
        ),
    )
    client = BookloreClient("http://127.0.0.1:6060", SECRET_USER, SECRET_PASS, transport=fake)

    # Missing file id is rejected immediately.
    with pytest.raises(PlaceConfigError, match="expected_file_id"):
        ReadingSession(client, "14", epub, ResolvedPlace(p0, "none", "start", "no progress"))

    # Caller does NOT pass expected_file_id explicitly -> session keeps resolved.book_file_id (707).
    resolved = resolve_book_place(epub, client.get_progress("14"))
    assert resolved.book_file_id == 707
    sess = ReadingSession(client, "14", epub, resolved, save_interval_s=10.0, started_at=0.0)
    assert sess.expected_file_id == 707

    # File changes 707 -> 999 BEFORE the first save -> refused!
    fake.books["14"]["primaryFile"]["id"] = 999
    r_swap = sess.on_pause(p1, now=10.0)
    assert r_swap.action is SyncAction.ASK and r_swap.written is False
    assert "file changed" in r_swap.reason.lower()
