"""The owner's books on a computer satellite: the real core, a fake Booklore and voice, the fake room's speaker."""

import asyncio
import json
from pathlib import Path

import numpy as np
from book_fakes import NARRATOR, PASSWORD, FakeBooklore, FakeVoice, books_sections
from core_fixture import CoreProcess, sha256_hex
from satfakes import ACCOUNT, FakeRoom, Stt, Tts, config, parts, until, wake_and

from local_satellite.session import Session
from onmysayso_voice.speakerid.picker import KnownBy

TOKEN = "CANARY_SATELLITE_TOKEN_1234"


class Recognized:
    """Voice recognition that knows the owner: the books policy takes nobody else, also on the owner's own computer."""

    certain = True

    def __init__(self) -> None:
        self.known_by = KnownBy("voice")

    async def pick(self, pcm: bytes) -> str:
        return ACCOUNT


def _narrated(room: FakeRoom, rate: int = 48000) -> float:
    """Seconds of the narrator's pitch that came out of the speaker."""
    seconds = 0.0
    window = rate // 10
    for at in range(0, len(room.played) - window, window):
        piece = room.played[at:at + window]
        if np.abs(piece).max() > 0.01:  # quieter while the satellite listens for an answer
            peak = np.argmax(np.abs(np.fft.rfft(piece))) * rate / window
            seconds += 0.1 if abs(peak - NARRATOR) <= 10 else 0.0
    return seconds


async def test_a_half_read_book_is_read_on_this_computer_stopped_and_its_place_kept(tmp_path: Path) -> None:
    booklore, voice = FakeBooklore(), FakeVoice()
    await voice.start()
    core = CoreProcess(tmp_path, env={"BOOKS_PW": PASSWORD},
                       media={"speakers": {"living room": "media_player.living"}, "default_room": "living room"},
                       books=books_sections(booklore, voice))
    raw = json.loads(core.cfg_path.read_text())
    raw["devices"].append({"device_id": "office-satellite", "token_sha256": sha256_hex(TOKEN), "user": None, "ceiling": "unknown",
                           "gateway": True, "attested_accounts": {ACCOUNT: {"person": "Alice", "ceiling": "adult"}}})
    core.cfg_path.write_text(json.dumps(raw))
    core.start()
    room, tts = FakeRoom(), Tts()
    session = Session(config(core={"url": core.ws_url}), room, stt=Stt("Librarian, read me The Salt Almanac", "Librarian, stop reading"), tts=tts,
                      picker=Recognized(), **parts(environ={"SAT_TOKEN": TOKEN}))
    task = asyncio.create_task(session.run())
    try:
        await until(lambda: session._core_problem is None)
        room.speak(wake_and())
        await until(lambda: _narrated(room) > 3.0, 20)
        assert " ".join(tts.said).startswith("Reading The Salt Almanac by C. Compass"), tts.said
        assert core.ha.requests == []  # on this computer, not in the living room
        room.speak(wake_and())
        # The place is saved as soon as the book pauses to listen, which is before anything is said about stopping.
        await until(lambda: "Stopped reading The Salt Almanac" in " ".join(tts.said), 20)
        await until(lambda: bool(booklore.saved), 20)
    finally:
        session.quit()
        await asyncio.wait_for(task, 10)
        core.stop()
        voice.stop()
        booklore.stop()
    assert booklore.saved[-1]["progressPercent"] > 50.0
