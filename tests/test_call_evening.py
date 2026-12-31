"""An evening in a call, as one conversation.

A family once used the assistant in a call from another town: it answered 12 s late in the middle and 34 s at worst, because each
sentence waited until the one before it had been answered to the end; a new name was not learned; music started in an empty living room;
and the title of a book, cut at a pause, became a song. This is that evening with made-up names: the call's real wiring (``build_core``),
the real voice loop, introductions, media tool and ebook shelf, on a clock of its own. Only the recognizer, the model and the speech are
made up. ``evening()`` also runs on older code, to count what it gets wrong: ``python tests/test_call_evening.py``.
"""

from __future__ import annotations

import asyncio
import contextlib
import heapq
import itertools
import json
import tempfile
import time
import zipfile
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
from livekit_agent import room_agent
from livekit_agent.config import ConfigError, parse_config
from onmysayso_client import people as people_module
from onmysayso_tools import media
from onmysayso_tools.audiobookshelf import AbsBook, AbsClient, AbsPlayback
from onmysayso_tools.ha import HaClient
from onmysayso_voice.speakerid.policy import ProfileStore, Role, Tier
from onmysayso_voice.transport import Speaker
from onmysayso_voice.transport.types import SpeakerStream, Transport

RINA, THEO = 1, 2  # voices
ACCOUNT = "@rina:example.test"
MOST_WAIT_S = 1.5  # beyond the time the core takes
SLOW = "Tell me the whole history of lighthouses."
TWELVE = [f"And here is thought number {n} about the trip." for n in ("one", "two", "three", "four", "five", "six", "seven", "eight",
                                                                      "nine", "ten", "eleven", "twelve")]

# (seconds of silence before it, who, what, how long the core takes, how long the answer lasts)
SCRIPT: list[tuple[float, int, str, float, float]] = [
    (1.0, RINA, "SaySo, what time is it?", 1.0, 2.0),
    (6.0, RINA, "Meet Theo.", 1.0, 4.0),
    (9.0, THEO, "Yes, you can learn my voice.", 1.0, 4.0),
    (8.0, RINA, "Stop.", 1.0, 2.0),
    (5.0, RINA, "I wonder how far away the moon is.", 2.0, 4.0),
    *((8.0 if n == 0 else 0.9, RINA, text, 3.0, 6.0) for n, text in enumerate(TWELVE)),
    (12.0, RINA, SLOW, 9.0, 10.0),
    (1.5, RINA, "I want the music stopped.", 1.5, 2.0),
    (8.0, RINA, "Can I have you play me some music?", 1.5, 4.0),
    (9.0, RINA, "Then play it on the device that I'm talking to you on.", 1.5, 2.0),
    (8.0, RINA, "Can you play Harbour Lights", 3.0, 3.0),
    (0.9, RINA, "of the North by Ida Sund?", 3.0, 4.0),
    (9.0, RINA, "Yes, please.", 1.0, 3.0),
]


class Clock:
    """Time that passes only when everybody waits."""

    def __init__(self) -> None:
        self.t, self._n = 1000.0, itertools.count()
        self._heap: list[tuple[float, int, asyncio.Future[None]]] = []
        self._breathe = asyncio.sleep

    def now(self) -> float:
        return self.t

    async def sleep(self, delay: float, _result: Any = None) -> None:
        if delay <= 0:
            await self._breathe(0)
            return
        done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        heapq.heappush(self._heap, (self.t + delay, next(self._n), done))
        await done

    async def run(self, task: asyncio.Task[Any]) -> None:
        # A real alarm (asyncio.wait_for) would be judged by this clock: on a machine started a few minutes ago it goes off at once.
        give_up = time.monotonic() + 120
        while not task.done():
            if time.monotonic() > give_up:
                raise RuntimeError(f"got nowhere at {self.t:.1f}")
            for _ in range(40):
                await self._breathe(0)
            while self._heap and self._heap[0][2].done():
                heapq.heappop(self._heap)
            if task.done():
                return
            if not self._heap:
                raise RuntimeError(f"everybody waits for ever at {self.t:.1f}")
            at, _, done = heapq.heappop(self._heap)
            self.t = max(self.t, at)
            if not done.done():
                done.set_result(None)


class Line(Transport):
    """The call: one microphone, and a loudspeaker that takes as long as the sound is."""

    def __init__(self, clock: Clock) -> None:
        self._clock, self._mic, self._until = clock, asyncio.Queue[bytes | None](), 0.0
        self.begun: list[tuple[float, int]] = []  # when each piece of speech could be heard, and which it is
        self._who, self.over = Speaker(ACCOUNT, Tier.ADULT), asyncio.Event()

    async def join(self) -> None: ...

    async def leave(self) -> None: ...

    async def streams(self) -> AsyncIterator[SpeakerStream]:
        async def frames() -> AsyncIterator[bytes]:
            while (f := await self._mic.get()) is not None:
                yield f
        yield SpeakerStream(self._who, frames())
        await self.over.wait()

    async def roster(self) -> list[Speaker | None]:
        return [self._who]

    async def play(self, pcm: bytes, sample_rate: int) -> None:
        begins = max(self._until, self._clock.t)
        self._until = begins + int.from_bytes(pcm[:4], "big") / 1000
        self.begun.append((begins, int.from_bytes(pcm[4:8], "big")))

    async def drain(self) -> None:
        while self._until > self._clock.t:
            await self._clock.sleep(min(0.05, self._until - self._clock.t))

    async def stop(self) -> None:
        self._until = 0.0

    async def hold(self, on: bool) -> bool:
        return False


def sound(voice: int, line: int, ms: int) -> bytes:
    """Speech of ``voice``: its loudness says whose it is, and a little more of it which line of the script."""
    return np.full(16 * ms, voice * 3000 + line * 4, "<i2").tobytes()


def print_of(x: np.ndarray) -> np.ndarray:
    level = float(np.mean(x[np.abs(x) > 0.01])) * 32768 / 3000
    v = np.zeros(6)
    v[int(level)], v[int(level) + 1] = 1 - level % 1, level % 1
    return v


class House(HaClient):
    """The house nobody is in."""

    def __init__(self) -> None:
        super().__init__(token="t", url="http://ha.invalid", dry_run=False)
        self.posts: list[tuple[str, dict[str, Any]]] = []

    def service_domains(self) -> set[str]:
        return {"music_assistant", "media_player"}

    def music_assistant_entry(self, entity_id: str) -> str | None:
        return "ma"

    def music_assistant_search(self, config_entry_id: str, name: str, *, media_type: str | None = None, artist: str | None = None,
                               limit: int = 5) -> dict[str, list[dict[str, Any]]]:
        def item(kind: str, title: str) -> dict[str, Any]:
            return {"name": title, "uri": f"library://{kind}/1", "media_type": kind, "artists": [{"name": "The Paper Boats"}]}
        return {"albums": [item("album", "Music")] if name.lower() == "music" else [],
                "tracks": [item("track", "Harbour Lights")] if name.lower().startswith("harbour lights") else []}

    def state(self, entity_id: str) -> dict[str, Any]:
        return {"state": "idle", "attributes": {"volume_level": 0.4}}

    def media_call(self, service: str, entity_id: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        self.posts.append((service, dict(data or {})))
        return {}


class Books(AbsClient):
    def __init__(self) -> None:
        super().__init__("http://books.invalid", "t", "lib")

    def search(self, query: str, limit: int = 4) -> list[AbsBook]:
        return [AbsBook("b1", "The Quiet Harbour", "I. Sund")] if "harbour" in query.lower() else []

    def start(self, item_id: str, title: str = "") -> AbsPlayback:
        return AbsPlayback(item_id=item_id, title=title, url="http://books.invalid/1", offset_s=0.0, track_start_s=0.0, duration_s=900.0,
                           track_duration_s=900.0)


def epub(folder: Path) -> None:
    with zipfile.ZipFile(folder / "harbour_lights.epub", "w") as z:
        z.writestr("META-INF/container.xml", '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles><rootfile '
                   'full-path="b.opf" media-type="application/oebps-package+xml"/></rootfiles></container>')
        z.writestr("b.opf", '<package xmlns="http://www.idpf.org/2007/opf" version="3.0"><metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
                   '<dc:title>Harbour Lights of the North</dc:title><dc:creator>Ida Sund</dc:creator></metadata><manifest><item id="c" href="c.xhtml" '
                   'media-type="application/xhtml+xml"/></manifest><spine><itemref idref="c"/></spine></package>')
        z.writestr("c.xhtml", '<html xmlns="http://www.w3.org/1999/xhtml"><body><h1>One</h1><p>Snow fell on the herd.</p></body></html>')


def media_tool(house: House, folder: Path) -> tuple[Any, dict[str, Any], list[Any]]:
    """The core's media tool for a caller in this call, and what the call was given to play. An older tool knows neither a caller nor ebooks."""
    cfg = media.MediaConfig(speakers={"living room": "media_player.living"}, default_room="living room", music_backend="music_assistant",
                            audiobooks=True)
    if not hasattr(media, "CallerTarget"):
        return media.MediaTool(house, cfg, Books()), {}, []
    from onmysayso_books.shelf import EbookShelf

    tool = media.MediaTool(house, cfg, Books(), ebooks=EbookShelf(folder, synth_factory=lambda: Voice(Clock())))
    played: list[Any] = []

    def play(msg: Any) -> None:
        played.append(msg)
        tool.on_stream_state("s1", msg.stream_id, "playing", 0.0)

    caller = media.CallerTarget("s1", "matrix-call", can_play=True, in_house=False, label="this call", send_play=play, send_control=lambda _m: None)
    return tool, {"caller": caller}, played


class MadeUpCore:
    """Answers as the real core does at the points that matter here: one turn at a time; a follow-up without the wake phrase may be judged
    not meant for it; a turn given up is remembered as heard. The media tool is the real one."""

    accepts_check = accepts_voice_context = accepts_known_by = accepts_turn_source = accepts_spoken_question = True
    accepts_stream = accepts_interim = False

    def __init__(self, clock: Clock, folder: Path) -> None:
        self._clock, self._lock = clock, asyncio.Lock()
        self.house = House()
        self._tool, self._caller, self.played = media_tool(self.house, folder)
        self.asked: list[tuple[float, str]] = []
        self.done: list[tuple[float, str]] = []
        self.answers: list[tuple[float, str, str, float]] = []  # when, to what, what, and how long it took
        self._unanswered, self._offer, self._ignored = "", None, False
        self.times = {text: (core_s, reply_s) for _, _, text, core_s, reply_s in SCRIPT}

    def __getattr__(self, name: str) -> Any:
        if name in ("set_notify_sink", "set_household_notify_sink", "set_stream_duck"):
            return lambda *_a: None
        raise AttributeError(name)

    def take_verbatim(self, _identity: str) -> bool:
        return False

    def take_ignored(self, _identity: str) -> bool:
        was, self._ignored = self._ignored, False
        return was

    def take_listening_mode(self, _identity: str) -> None:
        return None

    def turn_flags(self, _identity: str) -> tuple[bool, bool]:
        return (False, False)

    def _media(self, args: dict[str, Any], said: str) -> str:
        out = self._tool.run(args, room_hint="!call:example.test", may_play_audiobooks=True, said=said, may_send_out=True, **self._caller)
        self._offer = getattr(out, "confirm", (None, None))[1]
        return getattr(out, "said", None) or str(out)

    def _answer(self, text: str) -> str:
        low = text.lower()
        if "music stopped" in low:
            return "The music is off."
        if "some music" in low:
            return self._media({"action": "play", "kind": "music", "query": "music"}, text)
        if "talking to you on" in low:
            return self._media({"action": "play", "kind": "audiobook", "query": "The Quiet Harbour"}, text)
        if "harbour lights" in low:
            return self._media({"action": "play", "kind": "music", "query": low.partition("play ")[2].strip(" ?")}, text)
        if low.startswith("yes") and self._offer is not None:
            return self._media(self._offer, text)
        return f"About: {text}"

    async def reply(self, text: str, _history: Any, _access: Any, *, turn_source: str | None = None, **_kw: Any) -> str:
        async with self._lock:
            self.asked.append((self._clock.t, text))
            known = next((said for said in self.times if text in said), None)  # the wake phrase is off, or two pieces are one
            core_s = self.times[known][0] if known else 2.0
            try:
                await self._clock.sleep(core_s)
            except asyncio.CancelledError:
                self._unanswered = text
                raise
            if turn_source == "followup" and "wonder" in text:
                self._ignored = True
                return ""
            whole, self._unanswered = f"{self._unanswered} {text}" if text.startswith("of the") else text, ""
            out = self._answer(whole)
            self.done.append((self._clock.t, whole))
            self.answers.append((self._clock.t, whole, out, core_s))
            return out


class Voice:
    """Speech whose length is written into it."""

    sample_rate = 24000

    def __init__(self, clock: Clock) -> None:
        self._clock, self.texts = clock, list[str]()

    async def synthesize_pcm(self, text: str) -> AsyncGenerator[bytes]:
        await self._clock.sleep(0.2)
        self.texts.append(text)
        seconds = next((reply_s for _, _, said, _, reply_s in SCRIPT if said in text), max(1.0, len(text) / 15))
        yield int(seconds * 1000).to_bytes(4, "big") + (len(self.texts) - 1).to_bytes(4, "big")


class Ears:
    def __init__(self, clock: Clock, wake: str) -> None:
        self._clock, self._wake = clock, wake

    async def transcribe(self, pcm: bytes) -> str:
        """The wake phrase as this recognizer writes it, and the rest as it was said."""
        loud = int(np.max(np.frombuffer(pcm, "<i2")))
        await self._clock.sleep(0.3)
        return SCRIPT[(loud % 3000) // 4][2].replace("SaySo", self._wake) if loud else ""


def configuration(folder: Path, wake_word: str) -> Any:
    store = ProfileStore()
    store.enroll("rina", Role.ADULT, [np.eye(6)[RINA]])
    store.save(folder / "voices.npz")
    raw: dict[str, Any] = {
        "livekit": {"url": "ws://192.0.2.10:7880"}, "rooms": {"names": ["!call:example.test"]},
        "e2ee": {"default": False, "plaintext_rooms": ["!call:example.test"]},
        "stt": {"host": "192.0.2.20", "port": 10300}, "tts": {"host": "192.0.2.20", "port": 10210},
        "core": {"url": "ws://127.0.0.1:1/ws", "device_id": "matrix-call", "token_env": "T"},
        "agent": {"engine": "core", "brain": "core", "barge_in": True, "wake_word": wake_word, "wake_phrases": ["say so"]},
        "participants": {"adults": [ACCOUNT]},
        "people": {"profiles": str(folder / "voices.npz"), "unknown": "acct-someone", "accounts": {"rina": "acct-rina"},
                   "newcomers": {"theo": "acct-theo"}},
    }
    try:
        return parse_config(raw, {"T": "tok"})
    except ConfigError:  # a call that knows nobody
        del raw["people"]
        return parse_config(raw, {"T": "tok"})


@contextlib.contextmanager
def made_up(clock: Clock, core: MadeUpCore, voice: Voice, ears: Ears) -> Iterator[None]:
    async def at_once(work: Any, *args: Any, **kw: Any) -> Any:  # a thread would take real time
        return work(*args, **kw)

    with (mock.patch.object(room_agent, "CoreBrain", lambda *_a, **_k: core),
          mock.patch.object(room_agent, "WyomingSTT", lambda *_a, **_k: ears),
          mock.patch.object(room_agent, "WyomingTTS", lambda *_a, **_k: voice),
          mock.patch.object(room_agent, "voice_gate_for", lambda _cfg: None),
          mock.patch.object(people_module, "load_embedder", lambda _m: print_of),
          mock.patch.object(asyncio, "sleep", clock.sleep), mock.patch.object(asyncio, "to_thread", at_once),
          mock.patch.object(asyncio.get_running_loop(), "time", clock.now)):
        yield


async def _evening(folder: Path, wake: str, wake_word: str) -> tuple[list[tuple[str, bool, str]], list[float]]:
    clock = Clock()
    epub(folder)
    core, voice = MadeUpCore(clock, folder), Voice(clock)
    ends: dict[str, float] = {}
    with made_up(clock, core, voice, Ears(clock, wake)):
        line = Line(clock)
        loop_ = room_agent.build_core(configuration(folder, wake_word), {"T": "tok"}, room="!call:example.test")
        loop_._clock, loop_._sleep, loop_._gate._clock = clock.now, clock.sleep, clock.now

        async def talk() -> None:
            running = asyncio.create_task(loop_.run(line))
            for n, (before, who, text, _, _) in enumerate(SCRIPT):
                line._mic.put_nowait(bytes(32 * 200))
                await clock.sleep(before)
                for _ in range(max(10, len(text) * 6 // 10)):  # 60 ms a letter, in tenths of a second
                    line._mic.put_nowait(sound(who, n, 100))
                    await clock.sleep(0.1)
                ends[text] = clock.t
                line._mic.put_nowait(bytes(32 * 900))  # the quiet after it, which is waited for in advance: it adds nothing here
            await clock.sleep(40)
            line._mic.put_nowait(None)
            line.over.set()
            await running

        task = asyncio.create_task(talk())
        await clock.run(task)
        await task

    heard = [(at, voice.texts[n]) for at, n in line.begun]
    asked, said = [t for _, t in core.asked], [t for _, t in heard]

    def heard_after(text: str, wanted: str, within: float) -> bool:
        return any(wanted in t and ends[text] <= at <= ends[text] + within for at, t in heard)

    # From the end of the last words an answer is about to its first word, less the time the core took: a sign ("one moment") is no answer.
    waits = []
    for done, whole, answer, core_s in core.answers:
        end = max((at for text, at in ends.items() if whole.endswith(text.removeprefix("SaySo, "))), default=done)
        waits += [at - end - core_s for at, t in heard if at >= done and answer and answer[:50] in t][:1]
    slow_done = [at for at, t in core.done if t == SLOW]
    stopped = [at for at, t in core.done if "music stopped" in t]
    kinds = [m.kind for m in core.played]
    points = [
        ("the wake phrase as one word", "what time is it?" in asked, f"asked {asked[:1]}"),
        ("Meet Theo, by an adult", "Meet Theo." not in asked and heard_after("Meet Theo.", "Theo", 4)
         and heard_after("Yes, you can learn my voice.", "What did you do today", 4), f"said {said[1:3]}"),
        ("a remark, alone in the call", heard_after("I wonder how far away the moon is.", "the moon", 5), "answered or not"),
        ("twelve sentences in a row: the last is answered in time", heard_after(TWELVE[-1], TWELVE[-1], 3.0 + MOST_WAIT_S), "answered or not"),
        ("twelve sentences in a row: the core hears each", all(any(t in a for a in asked) for t in TWELVE),
         f"{sum(any(t in a for a in asked) for t in TWELVE)} of 12"),
        ("the music is stopped at once, and once", len(stopped) == 1 and stopped[0] <= ends["I want the music stopped."] + 1.5 + 1.0,
         f"{[round(s - ends['I want the music stopped.'], 1) for s in stopped]} s after it was said"),
        ("nobody hears the answer that was given up", SLOW in asked and not slow_done and not any("lighthouses" in t for t in said), "given up or not"),
        ("some music is no album", heard_after("Can I have you play me some music?", "on this device yet", 6) and not any("Music" in t or "library://album" in json.dumps(p) for p in core.house.posts for t in p),
         f"{core.house.posts[:1]}, said {[t for t in said if 'usic' in t][-1:]}"),
        ("on the device I'm talking to you on", kinds[:1] == ["audiobook"], f"the call was given {kinds}, the house {len(core.house.posts)}"),
        ("a title cut at a pause is no song", any("Harbour Lights" in t for t in asked) and not any("track" in json.dumps(p) for p in core.house.posts), f"{core.house.posts}"),
        ("the ebook is offered", heard_after("of the North by Ida Sund?", "as an ebook. Shall I read it", 3 + MOST_WAIT_S), "offered or not"),
        ("and read after a yes", kinds[1:] == ["ebook"], f"the call was given {kinds}"),
        ("nothing in the empty house", bool(kinds) and not core.house.posts, f"{len(core.house.posts)} commands"),
        (f"no first word later than the core's time and {MOST_WAIT_S} s", bool(waits) and max(waits) <= MOST_WAIT_S,
         f"longest {max(waits, default=0):.1f} s, half of them over {sorted(waits)[len(waits) // 2] if waits else 0:.1f} s, {len(waits)} answers"),
    ]
    return points, waits


def evening(wake: str = "SaySo", wake_word: str = "off") -> tuple[list[tuple[str, bool, str]], list[float]]:
    with tempfile.TemporaryDirectory() as folder:
        return asyncio.run(_evening(Path(folder), wake, wake_word))


def test_the_evening() -> None:
    points, _ = evening(wake_word="off")
    by_name = {what: good for what, good, _ in points}
    # Owner decided on 2026-12-31 that what is not meant for the assistant never leads to an action,
    # so the remark ("I wonder ...", alone in the call) may now be dropped by the addressed check.
    assert by_name["a remark, alone in the call"] is False
    assert [f"{what}: {found}" for what, good, found in points
            if not good and what != "a remark, alone in the call"] == []


def test_the_evening_respects_required_wake_word() -> None:
    points, _ = evening(wake="SaySo", wake_word="required")
    by_name = {what: good for what, good, _ in points}
    assert by_name["the wake phrase as one word"] is True
    assert by_name["Meet Theo, by an adult"] is True
    # After "Stop." closes the window, an unaddressed remark must be dropped when wake_word is required.
    assert by_name["a remark, alone in the call"] is False


if __name__ == "__main__":  # then with the wake phrase in two words, and with none needed, where older code gets further
    for how in (("SaySo", "required"), ("Say so", "required"), ("Say so", "off")):
        print(how)
        for what, good, found in evening(*how)[0]:
            print("ok  " if good else "FAIL", what, "-", found)
