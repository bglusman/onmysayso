"""The owner's books in a call: a real core, a fake Booklore and a fake voice, played into the call's audio line."""

from __future__ import annotations

import asyncio
import dataclasses
import sqlite3
from pathlib import Path

from onmysayso_books.mobi import read_book
from onmysayso_books.place import TextPlace, partial_md5, position_to_xpointer
from book_fakes import NARRATOR, PASSWORD, RATE, SENTENCES, FakeBooklore, FakeVoice, books_sections, epub_bytes
from core_fixture import CoreProcess, wait_until
from onmysayso_client.hearing import KnownBy
from onmysayso_voice.transport import access_for
from onmysayso_voice.speakerid.policy import Tier
from test_call_media import MEDIA, in_call, pitch

ALICE = dataclasses.replace(access_for(Tier.ADULT, None), person="@alice:example.org")
SAM = dataclasses.replace(ALICE, person="@sam:example.org")  # the core knows this account as a child


async def test_books_are_found_offered_read_from_their_place_and_saved_in_a_call(tmp_path: Path) -> None:
    booklore, voice = FakeBooklore(), FakeVoice()
    await voice.start()
    core = CoreProcess(tmp_path, env={"BOOKS_PW": PASSWORD}, media=MEDIA, books=books_sections(booklore, voice))
    core.start()
    brain, transport, line = await in_call(core)

    async def say(text: str, who=ALICE) -> str:
        return await brain.reply(text, [], who, known_by=KnownBy("voice"))

    try:
        said = await say("read me The Salt Almanac", SAM)  # a child is not offered the skill: the model has the words only
        assert said == "Heard: read me The Salt Almanac" and booklore.paths == [] and voice.read == []

        # Half read: started at once, named, from about half way.
        said = await say("read me The Salt Almanac")
        assert said.startswith("Reading The Salt Almanac by C. Compass"), said
        await wait_until(lambda: len(line.sent) > 5 * RATE, 15)  # two and a half seconds of it
        assert abs(pitch(bytes(line.sent[RATE:3 * RATE])) - NARRATOR) < 5
        assert voice.read[0] in SENTENCES[17:23], voice.read[:3]
        said = await say("stop reading")
        assert said.startswith("Stopped reading The Salt Almanac"), said
        await wait_until(lambda: bool(booklore.saved), 10)
        assert booklore.saved[-1]["progressPercent"] > 50.0 and booklore.saved[-1]["bookFileId"] == 101

        # Never started: asked first, and nothing is read until the yes.
        heard = len(voice.read)
        said = await say("read me Harbour Lights")
        assert "haven't started" in said and "from the start" in said, said
        assert len(voice.read) == heard
        said = await say("yes")
        assert said.startswith("Reading Harbour Lights by Ida Sund"), said
        await wait_until(lambda: len(voice.read) > heard + 1, 10)
        assert SENTENCES[0] in voice.read[heard:heard + 2], voice.read[heard:]  # from the start, after the chapter's name
        await say("stop reading")

        assert "couldn't find" in await say("read me the book The Lost Compass")
        assert core.ha.requests == []  # nothing in any room of the house
        sent_to_model = str(core.llm.requests)
        assert PASSWORD not in sent_to_model and "Harbour Lights by Ida Sund" not in sent_to_model
    finally:
        await brain.close()
        await transport.leave()
        core.stop()
        voice.stop()
        booklore.stop()
        await asyncio.sleep(0)


async def test_an_unreachable_booklore_is_said_not_guessed_around(tmp_path: Path) -> None:
    booklore, voice = FakeBooklore(), FakeVoice()
    await voice.start()
    booklore.stop()
    core = CoreProcess(tmp_path, env={"BOOKS_PW": PASSWORD}, media=MEDIA, books=books_sections(booklore, voice))
    core.start()
    brain, transport, line = await in_call(core)
    try:
        for said in ("read me the book The Salt Almanac", "read me my book"):
            reply = await brain.reply(said, [], ALICE, known_by=KnownBy("voice"))
            assert "couldn't reach" in reply, reply
        assert not line.sent and voice.read == [] and core.llm.requests == []
    finally:
        await brain.close()
        await transport.leave()
        core.stop()
        voice.stop()


async def test_a_calibre_library_and_an_ebook_folder_are_read_to_their_owner_only(tmp_path: Path) -> None:
    voice = FakeVoice()
    await voice.start()
    calibre, folder = tmp_path / "calibre", tmp_path / "ebooks"
    (calibre / "C" / "Lamp").mkdir(parents=True)
    folder.mkdir()
    (calibre / "C" / "Lamp" / "lamp.epub").write_bytes(epub_bytes("The Lamp Room", "C. Compass"))
    (folder / "gulls.epub").write_bytes(epub_bytes("Gulls", "Ida Sund"))
    with sqlite3.connect(calibre / "metadata.db") as con:
        con.executescript("CREATE TABLE books(id INTEGER PRIMARY KEY, uuid TEXT, title TEXT, path TEXT);"
                          "CREATE TABLE authors(id INTEGER PRIMARY KEY, name TEXT);"
                          "CREATE TABLE books_authors_link(id INTEGER PRIMARY KEY, book INTEGER, author INTEGER);"
                          "CREATE TABLE data(book INTEGER, format TEXT, name TEXT);"
                          "INSERT INTO books VALUES (1, 'u', 'The Lamp Room', 'C/Lamp');"
                          "INSERT INTO data VALUES (1, 'EPUB', 'lamp');")
    media = {**MEDIA, "ebooks": {"folder": str(folder), "tts": {"host": "127.0.0.1", "port": voice.port}}}
    core = CoreProcess(tmp_path, media=media, books={"calibre": str(calibre), "owner": "Alice"})
    core.start()
    brain, transport, line = await in_call(core)

    async def say(text: str, who=ALICE) -> str:
        return await brain.reply(text, [], who, known_by=KnownBy("voice"))

    try:
        bob = dataclasses.replace(ALICE, person="@bob:example.org")
        assert "another person's books" in await say("read me the book The Lamp Room", bob)
        assert voice.read == []
        for title in ("The Lamp Room", "Gulls"):
            heard, sent = len(voice.read), len(line.sent)
            assert "haven't started" in await say(f"read me the book {title}")
            assert (await say("yes")).startswith(f"Reading {title}")
            await wait_until(lambda h=heard, s=sent: len(voice.read) > h + 1 and len(line.sent) > s + RATE, 15)
            await say("stop reading")
        await wait_until(lambda: (tmp_path / "core_state" / "books-places.json").exists(), 10)
    finally:
        await brain.close()
        await transport.leave()
        core.stop()
        voice.stop()


async def test_an_opds_catalog_and_a_koreader_login_are_enough(tmp_path: Path) -> None:
    voice = FakeVoice()
    await voice.start()
    booklore = FakeBooklore()
    copy = tmp_path / "copy.epub"
    copy.write_bytes(booklore.files[1])
    document = partial_md5(copy)
    middle = read_book(copy).chapters[0].sentences[20]
    xpointer, _ = position_to_xpointer(copy, TextPlace(middle.chapter_index, middle.anchor.paragraph, middle.anchor.char_start))
    booklore.koreader[document] = {"percentage": middle.pct_start / 100, "progress": xpointer, "timestamp": 1.0}
    books = {"owner": "Alice", "tts": {"host": "127.0.0.1", "port": voice.port},
             "opds": {"url": f"{booklore.url}/api/v1/opds", "user": "catalog", "password_env": "BOOKS_PW"},
             "koreader": {"url": f"{booklore.url}/api/koreader", "user": "device", "password_env": "BOOKS_PW"}}
    core = CoreProcess(tmp_path, media=MEDIA, books=books, env={"BOOKS_PW": PASSWORD})
    core.start()
    brain, transport, line = await in_call(core)
    try:
        reply = await brain.reply("read me the book The Salt Almanac", [], ALICE, known_by=KnownBy("voice"))
        assert reply.startswith("Reading The Salt Almanac"), reply
        await wait_until(lambda: len(voice.read) > 2 and len(line.sent) > 4 * RATE, 15)
        assert all(text not in voice.read for text in SENTENCES[:20])  # from the KOReader place, not the beginning
        await brain.reply("stop reading", [], ALICE, known_by=KnownBy("voice"))
        await wait_until(lambda: booklore.koreader[document]["percentage"] > middle.pct_start / 100, 15)
        assert not any("/auth/login" in p for p in booklore.paths)
    finally:
        await brain.close()
        await transport.leave()
        core.stop()
        voice.stop()
        booklore.stop()
