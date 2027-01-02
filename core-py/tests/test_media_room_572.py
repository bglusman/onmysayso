"""Whole-turn tests through ``HouseholdBrain.reply`` and the gateway (no sockets).

Every point (1-9) runs against a scripted model, fake Home Assistant, and optional fake Audiobookshelf / addressed router /
program clock / two memory zones.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from onmysayso_protocol import messages as m
from onmysayso_tools.audiobookshelf import AbsBook, AbsPlayback
from onmysayso_tools.ha import HaClient
from onmysayso_tools.media import MEDIA_ROOM_DECISION, MEDIA_TOOL, MediaRoomFacts, decide_media_room
from onmysayso_voice.speakerid.access import Cap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from household.brain import HouseholdBrain  # noqa: E402
from household.config import parse_config  # noqa: E402
from household.confirm import ANSWER_S  # noqa: E402
from household.policy_engine import PolicyDispatcher, PolicySpec  # noqa: E402
from household.policy_lua import default_policy_engines  # noqa: E402
from household.programs import STARTED  # noqa: E402
from household.skill_spec import Offer, OfferReason, Skill, SkillResult, SkillStatus  # noqa: E402

LIVING = "media_player.living_room"
KITCHEN = "media_player.kitchen"
ALICE = "@alice:example.org"
BOB = "@bob:example.org"
SAM = "@sam:example.org"
KID = "@kid:example.org"


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _ma_track(name: str, artist: str, uri: str) -> dict[str, Any]:
    return {
        "media_type": "track", "uri": uri, "name": name, "version": "", "image": None,
        "artists": [{"media_type": "artist", "uri": f"library://artist/{artist}", "name": artist, "version": "", "image": None}],
    }


class _FakeHA(HaClient):
    def __init__(self, catalog: dict[str, list[dict[str, Any]]] | None = None) -> None:
        super().__init__(token="t", url="http://ha.example:8123", dry_run=False)
        self.posts: list[tuple[str, dict[str, Any]]] = []
        self.reads: list[tuple[str, dict[str, Any]]] = []
        self.states: dict[str, dict[str, Any]] = {}
        self.catalog = catalog if catalog is not None else {
            "artists": [], "albums": [], "playlists": [], "radio": [], "audiobooks": [], "podcasts": [],
            "tracks": [
                _ma_track("Moonlight Sonata", "Ludwig", "spotify://track/1"),
                _ma_track("Blue Horizon", "Drift", "spotify://track/2"),
                _ma_track("Heavy Water", "A Band", "spotify://track/3"),
                _ma_track("Bohemian Rhapsody", "Queen", "spotify://track/4"),
                _ma_track("You Are My Sunshine on a Rainy Day", "The Traveling Band", "spotify://track/5"),
                _ma_track("Dancing in the Dark", "The Midnight Band", "spotify://track/6"),
            ],
        }

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        if method == "GET":
            return self.states.get(path.rsplit("/", 1)[-1], {"state": "idle", "attributes": {}})
        data = body or {}
        if path == "/api/template":
            self.reads.append((path, data))
            return "ma-entry-1"
        if path == "/api/services/music_assistant/search?return_response":
            self.reads.append((path, data))
            q = str(data.get("name") or "").lower()
            artist = str(data.get("artist") or "").lower()
            tracks = [
                t for t in self.catalog.get("tracks", ())
                if q in t["name"].lower()
                or any(w in t["name"].lower() for w in q.split() if len(w) > 3)
                or (artist and any(artist in a["name"].lower() for a in t.get("artists") or ()))
            ]
            return {"changed_states": [], "service_response": {**self.catalog, "tracks": tracks}}
        self.posts.append((path, data))
        ent = data.get("entity_id")
        if isinstance(ent, str):
            if path.endswith(("play_media", "media_play")):
                title = next((t["name"] for t in self.catalog.get("tracks", ()) if t["uri"] == data.get("media_id")), "")
                self.states[ent] = {"state": "playing", "attributes": {"media_title": title, "volume_level": 0.4}}
            elif path.endswith("media_pause"):
                cur = self.states.get(ent, {"attributes": {"volume_level": 0.4}})
                self.states[ent] = {"state": "paused", "attributes": dict(cur.get("attributes") or {})}
            elif path.endswith("media_stop"):
                self.states[ent] = {"state": "idle", "attributes": {"volume_level": 0.4}}
            elif path.endswith("volume_set"):
                cur = self.states.get(ent, {"state": "playing", "attributes": {}})
                self.states[ent] = {**cur, "attributes": {**(cur.get("attributes") or {}), "volume_level": data.get("volume_level", 0.4)}}
        return []

    def search_count(self) -> int:
        return sum(1 for p, _ in self.reads if "search" in p)


class _FakeAbs:
    def __init__(self, books: list[AbsBook]) -> None:
        self.books = list(books)
        self.searches: list[str] = []
        self.started: list[tuple[str, str]] = []

    def search(self, query: str) -> list[AbsBook]:
        self.searches.append(query)
        q = query.lower()
        return [b for b in self.books if q in b.title.lower() or b.title.lower() in q]

    def in_progress(self, limit: int = 3) -> list[AbsBook]:
        return self.books[:limit]

    def recent(self, limit: int = 4) -> tuple[list[AbsBook], int]:
        return self.books[:limit], len(self.books)

    def any_one(self, total: int) -> list[AbsBook]:
        return self.books[:1]

    def start(self, item_id: str, title: str = "") -> AbsPlayback:
        self.started.append((item_id, title))
        book = next((b for b in self.books if b.item_id == item_id), None)
        return AbsPlayback(item_id=item_id, url=f"http://abs.example/audio/{item_id}.mp3", offset_s=0.0, track_start_s=0.0,
                           duration_s=3600.0, title=book.title if book else title)

    def save_progress(self, item_id: str, position_s: float, duration_s: float) -> None:
        return None


class _ScriptLLM:
    """Scripted model: ``handler(messages) -> list[tuple[kind, val]]``."""

    def __init__(self, handler: Callable[[list[dict[str, Any]]], list[tuple[str, Any]]]) -> None:
        self._handler = handler
        self.calls: list[list[dict[str, Any]]] = []
        self.name = "script"

    def chat(self, messages: list[dict[str, Any]], tools: Any, **kw: Any) -> Iterator[tuple[str, Any]]:
        self.calls.append(messages)
        for item in self._handler(messages):
            yield item


class _FakeNoul:
    def __init__(self, score: float = 0.9) -> None:
        self.score = score
        self.calls: list[dict[str, Any]] = []

    def systemone(self, model: str, state: str, questions: dict[str, str]) -> tuple[dict[str, float], None, float]:
        del model, questions
        self.calls.append(json.loads(state))
        return {"addressed": self.score}, None, 1.0

    def choose(self, model: str, state: str, instructions: str, options: dict[str, str]) -> tuple[dict[str, float], None, float]:
        del model, state, instructions
        return {k: (0.99 if k == "none" else 0.01) for k in options}, None, 1.0


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeping = 0

    def __call__(self) -> float:
        return self.now

    def wait(self, event: threading.Event, seconds: float) -> bool:
        until = self.now + seconds
        self.sleeping += 1
        try:
            while self.now < until:
                if event.wait(0.002):
                    return True
            return event.is_set()
        finally:
            self.sleeping -= 1


class _Conn:
    def __init__(self, room: str | None = "office") -> None:
        self.room = room
        self.sent: list[Any] = []
        self.busy = False

    async def send_msg(self, msg: Any) -> None:
        self.sent.append(msg)

    async def error(self, code: str, msg: str, turn_id: str | None = None) -> None:
        self.sent.append((code, msg, turn_id))


class _GatewayRig:
    """Drives real ``HouseholdBrain.reply`` through gateway devices without opening any sockets."""

    def __init__(
        self,
        tmp_path: Path,
        llm_fn: Callable[[list[dict[str, Any]]], list[tuple[str, Any]]],
        *,
        speakers: dict[str, str] | None = None,
        aliases: dict[str, str] | None = None,
        catalog: dict[str, list[dict[str, Any]]] | None = None,
        books: list[AbsBook] | None = None,
        policy: PolicyDispatcher | None = None,
        noul: _FakeNoul | None = None,
        programs: dict[str, Any] | None = None,
        zones: bool = False,
        skills: dict[str, Any] | None = None,
    ) -> None:
        sp = speakers if speakers is not None else {"living room": LIVING, "kitchen": KITCHEN}
        accounts = {
            ALICE: {"person": "Alice", "ceiling": "adult"},
            BOB: {"person": "Bob", "ceiling": "adult"},
            SAM: {"person": "Sam", "ceiling": "teen"},
            KID: {"person": "Kid", "ceiling": "child"},
        }
        raw: dict[str, Any] = {
            "version": 1,
            "state_dir": str(tmp_path / "state"),
            "turn_deadline_s": 5.0,
            "devices": [
                {"device_id": "sat-1", "token_sha256": _sha("t1"), "user": None, "ceiling": "unknown",
                 "gateway": True, "attested_accounts": accounts},
                {"device_id": "sat-2", "token_sha256": _sha("t2"), "user": None, "ceiling": "unknown",
                 "gateway": True, "attested_accounts": accounts},
            ],
            "llm": {"url": "http://127.0.0.1:9999", "model": "local-m", "private_capable": True},
            "ha": {"url": "http://127.0.0.1:9998", "token": "ha-tok", "dry_run": False},
            "media": {
                "speakers": sp,
                "default_room": next(iter(sp)),
                "aliases": aliases if aliases is not None else {"sonos": next(iter(sp))},
                "music": {"backend": "music_assistant"},
                **({"audiobookshelf": {"enabled": True, "url": "http://abs.example", "token_env": "ABS_T", "library_id": "lib"}}
                   if books is not None else {}),
            },
        }
        if noul is not None:
            raw["decisions"] = {"router": "gemini-decision-2", "addressed": "on"}
        if programs is not None:
            raw["programs"] = programs
        if skills is not None:
            raw["skills"] = skills
        if zones:
            tmp_path.mkdir(parents=True, exist_ok=True)
            pfile = tmp_path / "people.toml"
            pfile.write_text(
                '[people.alice]\nprofile = "adult"\nmatrix = ["@alice:example.org"]\n\n'
                '[people.bob]\nprofile = "adult"\nmatrix = ["@bob:example.org"]\n\n'
                '[people.sam]\nprofile = "teen"\nmatrix = ["@sam:example.org"]\n\n'
                '[people.kid]\nprofile = "child"\nmatrix = ["@kid:example.org"]\n\n'
                "[privacy]\nstore_guests = false\nstore_children = true\n",
                encoding="utf-8",
            )
            zfile = tmp_path / "zones.toml"
            zfile.write_text(
                'default_zone = "home"\n\n'
                '[zones.home]\nengine = "log"\nreaders = ["alice", "bob"]\ncross_zone_read = []\nallow_person_private = true\n'
                f'[zones.home.location]\nkind = "local"\npath = "{tmp_path / "home.sqlite"}"\n\n'
                '[zones.work]\nengine = "log"\nreaders = ["alice"]\ncross_zone_read = []\nallow_person_private = false\n'
                f'[zones.work.location]\nkind = "local"\npath = "{tmp_path / "work.sqlite"}"\n\n'
                '[[rules]]\nzone = "work"\nrooms = ["study"]\n',
                encoding="utf-8",
            )
            raw["memory"] = {"people_path": str(pfile), "zones_path": str(zfile)}

        self.cfg = parse_config(raw, environ={"ABS_T": "abs-tok"})
        self.brain = HouseholdBrain(self.cfg, decision_client=noul, policy=policy)
        self.ha = _FakeHA(catalog=catalog)
        self.abs = _FakeAbs(books) if books is not None else None
        assert self.brain._media is not None
        self.brain._ha = self.ha
        self.brain._media.ha = self.ha
        self.brain._media.abs = self.abs  # type: ignore[assignment]
        self.llm = _ScriptLLM(llm_fn)
        self.brain._local_llm = self.llm
        self.brain._hosted_llm = None
        self.clock = _Clock()
        self.brain._program_clock = self.clock
        self.brain._program_wait_fn = self.clock.wait
        self.devs = self.cfg.web_devices()
        self.conns: dict[str, _Conn] = {}
        self._turns = itertools.count(1)

    def conn(self, device_id: str = "sat-1", room: str | None = "office") -> _Conn:
        if device_id not in self.conns:
            self.conns[device_id] = _Conn(room)
        elif room is not None:
            self.conns[device_id].room = room
        return self.conns[device_id]

    async def identify(self, acct: str = ALICE, *, device_id: str = "sat-1", room: str | None = "office") -> None:
        await self.brain.on_speaker_message(self.devs[device_id], self.conn(device_id, room),
                                            m.SpeakerIdentify(account=acct, method="both", score=0.9))

    async def say(
        self,
        text: str,
        *,
        acct: str | None = ALICE,
        device_id: str = "sat-1",
        room: str | None = "office",
        turn_source: str | None = "wake",
        mode: str = "normal",
        privacy_hint: str | None = None,
        reply_max_words: int | None = 40,
        voice: m.SpeakerVoice | None = None,
        check: m.InlineSpeakerCheck | None = None,
        playing: bool = False,
    ) -> str:
        tid = f"t{next(self._turns)}"
        c = self.conn(device_id, room)
        if room is None:
            c.room = None
        speaker = m.TurnSpeaker(account=acct, check=check, voice=voice) if acct is not None else None
        out = [
            d async for d in self.brain.reply(
                conn=c, device=self.devs[device_id], turn_id=tid, text=text,
                mode=mode, guest=False, child=False, speaker=speaker,
                privacy_hint=privacy_hint, listening_mode="wake_word",
                reply_max_words=reply_max_words, turn_source=turn_source, playing=playing,
            )
        ]
        return "".join(str(x) for x in out)

    async def close(self) -> None:
        await self.brain.shutdown()


def _after_tool(msgs: list[dict[str, Any]]) -> bool:
    last_u = max(i for i, x in enumerate(msgs) if x["role"] == "user")
    return any(x["role"] == "tool" for x in msgs[last_u:])


def _last_user(msgs: list[dict[str, Any]]) -> str:
    return next(x["content"] for x in reversed(msgs) if x["role"] == "user")


def _last_tool_out(msgs: list[dict[str, Any]]) -> str:
    return next((x["content"] for x in reversed(msgs) if x["role"] == "tool"), "")


def _call(name: str, args: dict[str, Any], cid: str = "c1") -> tuple[str, Any]:
    return ("tool_calls", [{"id": cid, "name": name, "args": args}])


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


# ------------------------------------------------------------------ 1. No near_only track offers (back to main)

def test_1_similar_song_plays_directly_not_offered(tmp_path: Path) -> None:
    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", "Done.")]
        return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Bohemian Rapsody"})]

    async def case() -> None:
        rig = _GatewayRig(tmp_path, llm)
        try:
            await rig.identify(room="living room")
            await rig.say("play Bohemian Rapsody", room="living room")
            assert rig.ha.posts == [("/api/services/music_assistant/play_media",
                                     {"media_id": "spotify://track/4", "media_type": "track", "enqueue": "replace", "entity_id": LIVING})]
        finally:
            await rig.close()

    _run(case())


# ------------------------------------------------------------------ 2. Model-invented room ignored; said/alias/own/followup accepted

def test_2_model_invented_room_ignored_and_alias_or_followup_accepted(tmp_path: Path) -> None:
    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", _last_tool_out(msgs))]
        u = _last_user(msgs)
        if "Blue Horizon" in u and "sonos" in u.lower():
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Blue Horizon", "room": "living room"})]
        if "Blue Horizon" in u:
            # Model fills in living room by itself even though user never said it!
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Blue Horizon", "room": "living room"})]
        if "Moonlight Sonata" in u:
            # Model repeats living room from earlier turn!
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Moonlight Sonata", "room": "living room"})]
        if "Heavy Water" in u:
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Heavy Water", "room": "kitchen"})]
        if "the audiobook" in u:
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "audiobook", "query": "Heavy Water", "room": "kitchen"})]
        return [("text", "Okay.")]

    async def case() -> None:
        books = [AbsBook(item_id="b_hw", title="Heavy Water", author="An Author")]
        rig = _GatewayRig(tmp_path, llm, books=books)
        try:
            await rig.identify(room="office")
            # 2a. Model fills in living room unasked -> treated as no room -> asks!
            r1 = await rig.say("play Blue Horizon", room="office")
            assert "There's no speaker in the office." in r1 and "living room" in r1 and "?" in r1
            assert rig.ha.posts == []

            # 2b. Person names alias "sonos" -> counts -> plays in living room!
            r2 = await rig.say("play Blue Horizon on the sonos", room="office")
            assert "living room" in r2 and len(rig.ha.posts) == 1 and rig.ha.posts[-1][1]["entity_id"] == LIVING

            # 2c. Next turn (within 5 min): model repeats room="living room" from last media call -> counts -> plays!
            rig.ha.posts.clear()
            r3 = await rig.say("play Moonlight Sonata", room="office")
            assert "living room" in r3 and len(rig.ha.posts) == 1 and rig.ha.posts[-1][1]["entity_id"] == LIVING

            # 2d. Follow-up to OUR OWN disambiguation question preserves the room the person said ("kitchen")!
            rig.ha.posts.clear()
            r4 = await rig.say("play Heavy Water in the kitchen", room="office")
            assert "audiobook" in r4.lower() and rig.ha.posts == []
            r5 = await rig.say("the audiobook", room="office")
            assert "kitchen" in r5 and rig.abs is not None and rig.abs.started == [("b_hw", "Heavy Water")]
            assert rig.ha.posts[-1][1]["entity_id"] == KITCHEN
        finally:
            await rig.close()

    _run(case())


# ------------------------------------------------------------------ 3. Own speakerless room named by model -> media_room; person-named unknown room -> lists speakers

def test_3_own_room_without_speaker_asks_and_person_named_room_lists_speakers(tmp_path: Path) -> None:
    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", _last_tool_out(msgs))]
        u = _last_user(msgs)
        if "patio" in u:
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Blue Horizon", "room": "patio"})]
        # Model names the device's own room ("office") even though user didn't say "office"
        return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Blue Horizon", "room": "office"})]

    async def case() -> None:
        rig = _GatewayRig(tmp_path, llm)
        try:
            await rig.identify(room="office")
            r1 = await rig.say("play Blue Horizon", room="office")
            assert "I don't know that speaker" not in r1
            assert "There's no speaker in the office." in r1 and "living room" in r1 and "?" in r1
            assert rig.ha.posts == []

            r2 = await rig.say("play Blue Horizon in the patio", room="office")
            assert "patio" in r2 and "kitchen" in r2 and "living room" in r2 and rig.ha.posts == []
        finally:
            await rig.close()

    _run(case())


# ------------------------------------------------------------------ 4. Stored call is exact (no new search, disambiguation BEFORE room question, long titles)

def test_4_exact_stored_call_disambiguates_before_room_question_and_runs_without_research(tmp_path: Path) -> None:
    long_book = "The Very Long Adventures of Captain Nobody Across the Seven Distant Seas"

    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", _last_tool_out(msgs))]
        u = _last_user(msgs)
        if "Heavy Water" in u:
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Heavy Water"})]
        if "the book" in u:
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "audiobook", "query": "Heavy Water"})]
        if "Dune" in u:
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "audiobook", "query": "Dune"})]
        if "the second" in u:
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "audiobook", "item_id": "b_d2", "query": "Dune"})]
        if "Captain Nobody" in u:
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": long_book})]
        return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "You Are My Sunshine on a Rainy Day by The Traveling Band"})]

    async def case() -> None:
        books = [
            AbsBook(item_id="b_hw", title="Heavy Water", author="An Author"),
            AbsBook(item_id="b_d1", title="Dune", author="Author One"),
            AbsBook(item_id="b_d2", title="Dune", author="Author Two"),
            AbsBook(item_id="b_long", title=long_book, author="Author Two"),
        ]
        rig = _GatewayRig(tmp_path, llm, books=books)
        try:
            await rig.identify(room="office")
            # 4a. Title that is both book and song: asks book-vs-song BEFORE room question!
            r1 = await rig.say("play Heavy Water", room="office")
            assert "audiobook" in r1.lower() and "Shall I play" not in r1 and rig.ha.posts == []
            r2 = await rig.say("the book", room="office")
            assert "There's no speaker in the office." in r2 and "Heavy Water" in r2 and "living room" in r2
            assert rig.abs is not None
            searches_before = len(rig.abs.searches)
            llm_before = len(rig.llm.calls)
            r3 = await rig.say("yes", room="office")
            assert "Playing Heavy Water on the living room speaker." == r3
            assert len(rig.abs.searches) == searches_before  # ZERO new search!
            assert len(rig.llm.calls) == llm_before  # ZERO new LLM call!
            assert rig.abs.started[-1] == ("b_hw", "Heavy Water")

            # 4b. Duplicate books: asks which book BEFORE room question, then exact item_id!
            r4 = await rig.say("play Dune", room="office")
            assert "Several audiobooks match" in r4 and "Shall I play" not in r4
            r5 = await rig.say("the second one", room="office")
            assert "There's no speaker in the office." in r5 and "Dune" in r5
            searches_before = len(rig.abs.searches)
            r6 = await rig.say("yes", room="office")
            assert "Dune" in r6 and rig.abs.started[-1] == ("b_d2", "Dune")
            assert len(rig.abs.searches) == searches_before

            # 4c. Long book title (> 8 words) works through confirm without re-searching!
            r7 = await rig.say(f"play {long_book}", room="office")
            assert "There's no speaker in the office." in r7 and long_book in r7
            searches_before = len(rig.abs.searches)
            r8 = await rig.say("yes", room="office")
            assert long_book in r8 and rig.abs.started[-1][0] == "b_long"
            assert len(rig.abs.searches) == searches_before

            # 4d. Long song title: exact URI stored, ZERO new MA search on yes!
            rig.ha.posts.clear()
            r9 = await rig.say("play You Are My Sunshine on a Rainy Day by The Traveling Band", room="office")
            assert "There's no speaker in the office." in r9 and "You Are My Sunshine" in r9
            ma_before = rig.ha.search_count()
            r10 = await rig.say("yes", room="office")
            assert "You Are My Sunshine on a Rainy Day" in r10
            assert rig.ha.search_count() == ma_before
            assert rig.ha.posts[-1][1]["media_id"] == "spotify://track/5"
        finally:
            await rig.close()

    _run(case())


# ------------------------------------------------------------------ 5. Lifetime, exact yes/no, clearing, and addressed check

@pytest.mark.parametrize("yes_word", [
    "yes", "yes please", "sure", "okay",
    "yes, play it", "play it", "yes do", "yes, do that",
    "yes, that's fine", "that's fine", "go ahead", "please do", "yes, there",
])
def test_5a_whole_sentence_yes_words_execute_offer(tmp_path: Path, yes_word: str) -> None:
    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", "Done.")]
        return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Blue Horizon"})]

    async def case() -> None:
        rig = _GatewayRig(tmp_path, llm)
        try:
            await rig.identify(room="office")
            await rig.say("play Blue Horizon", room="office")
            assert rig.ha.posts == []
            reply = await rig.say(yes_word, room="office")
            assert "Playing Blue Horizon by Drift on the living room speaker." == reply
            assert len(rig.ha.posts) == 1
        finally:
            await rig.close()

    _run(case())


@pytest.mark.parametrize("no_word", ["no", "no thanks", "cancel", "never mind"])
def test_5b_whole_sentence_no_words_cancel_and_clear_offer(tmp_path: Path, no_word: str) -> None:
    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", "Done.")]
        if "Blue Horizon" in _last_user(msgs):
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Blue Horizon"})]
        return [("text", "Nothing pending.")]

    async def case() -> None:
        rig = _GatewayRig(tmp_path, llm)
        try:
            await rig.identify(room="office")
            await rig.say("play Blue Horizon", room="office")
            r_no = await rig.say(no_word, room="office")
            assert "won't do that" in r_no and rig.ha.posts == []
            # Subsequent yes does nothing because offer was cleared.
            r_after = await rig.say("yes", room="office")
            assert r_after == "Nothing pending." and rig.ha.posts == []
        finally:
            await rig.close()

    _run(case())


def test_5c_stop_skip_and_yes_but_clear_offer_and_run_normally(tmp_path: Path) -> None:
    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", _last_tool_out(msgs))]
        u = _last_user(msgs)
        if "in the kitchen" in u:
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Blue Horizon", "room": "kitchen"})]
        if "Blue Horizon" in u:
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Blue Horizon"})]
        if u == "skip":
            return [_call(MEDIA_TOOL, {"action": "next"})]
        if u == "stop":
            return [_call(MEDIA_TOOL, {"action": "stop"})]
        return [("text", "Cleared.")]

    async def case() -> None:
        rig = _GatewayRig(tmp_path, llm)
        try:
            await rig.identify(room="office")
            # First start something in kitchen so stop/skip have an active speaker.
            await rig.say("play Blue Horizon in the kitchen", room="office")
            assert rig.ha.posts[-1][1]["entity_id"] == KITCHEN

            # Offer in office, then "skip" -> clears offer, skips in kitchen (not swallowed as "no"!).
            await rig.say("play Blue Horizon", room="office")
            rig.ha.posts.clear()
            r_skip = await rig.say("skip", room="office")
            assert "won't do that" not in r_skip and rig.ha.posts[-1][0].endswith("media_next_track")
            assert rig.ha.posts[-1][1]["entity_id"] == KITCHEN

            # Offer in office, then "stop" -> clears offer, stops in kitchen (not swallowed as "no"!).
            await rig.say("play Blue Horizon", room="office")
            rig.ha.posts.clear()
            r_stop = await rig.say("stop", room="office")
            assert "won't do that" not in r_stop and rig.ha.posts[-1][0].endswith("media_stop")

            # Offer in office, then "yes, but in the kitchen" -> clears offer, plays in KITCHEN, NOT living room!
            await rig.say("play Blue Horizon", room="office")
            rig.ha.posts.clear()
            r_but = await rig.say("yes, but in the kitchen", room="office")
            assert "kitchen" in r_but and len(rig.ha.posts) == 1 and rig.ha.posts[0][1]["entity_id"] == KITCHEN
            # Offer was cleared: a later "yes" does NOT start living room!
            rig.ha.posts.clear()
            r_later = await rig.say("yes", room="office")
            assert r_later == "Cleared." and rig.ha.posts == []

            # "yes, and ..." and "play it in the kitchen" are also NOT whole-yes confirmations.
            for non_yes in ("yes, and play it in the kitchen", "play it in the kitchen"):
                rig.ha.states[KITCHEN] = {"state": "idle", "attributes": {}}
                await rig.say("play Blue Horizon", room="office")
                rig.ha.posts.clear()
                r_ny = await rig.say(non_yes, room="office")
                assert "kitchen" in r_ny and len(rig.ha.posts) == 1 and rig.ha.posts[0][1]["entity_id"] == KITCHEN
        finally:
            await rig.close()

    _run(case())


def test_5d_addressed_check_not_skipped_and_ignored_turn_clears_nothing(tmp_path: Path) -> None:
    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", "Done.")]
        return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Blue Horizon"})]

    async def case() -> None:
        noul = _FakeNoul(score=0.95)
        rig = _GatewayRig(tmp_path, llm, noul=noul)
        try:
            await rig.identify(room="office")
            r1 = await rig.say("play Blue Horizon", room="office", turn_source="wake")
            assert "Shall I play" in r1 and rig.ha.posts == []

            # Background chatter below cutoff: addressed check MUST run, drop it, clear NOTHING, start NOTHING.
            noul.calls.clear()
            noul.score = 0.01
            r_noise = await rig.say("pass the butter please", room="office", turn_source="followup")
            assert r_noise == "" and len(noul.calls) == 1 and rig.ha.posts == []

            # Real "yes" right after still executes the preserved offer!
            r_yes = await rig.say("yes", room="office", turn_source="followup")
            assert "Playing Blue Horizon by Drift on the living room speaker." == r_yes
            assert len(rig.ha.posts) == 1
        finally:
            await rig.close()

    _run(case())


# ------------------------------------------------------------------ 6. Controls & what's playing without a room

def test_6_controls_and_now_playing_follow_own_active_or_paused_room_then_default(tmp_path: Path) -> None:
    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", _last_tool_out(msgs))]
        u = _last_user(msgs)
        if "in the kitchen" in u:
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Blue Horizon", "room": "kitchen"})]
        if "in the living room" in u:
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Moonlight Sonata", "room": "living room"})]
        if u == "what's playing":
            return [_call(MEDIA_TOOL, {"action": "now_playing"})]
        if u == "volume down":
            return [_call(MEDIA_TOOL, {"action": "volume", "change": "down"})]
        return [_call(MEDIA_TOOL, {"action": u})]

    async def case() -> None:
        # Single speaker with external playback: "what's playing" from office names whatever plays, as on main.
        rig_one = _GatewayRig(tmp_path / "one", llm, speakers={"living room": LIVING})
        try:
            await rig_one.identify(room="office")
            rig_one.ha.states[LIVING] = {"state": "playing", "attributes": {"media_title": "External Song", "media_artist": "Someone"}}
            r_one = await rig_one.say("what's playing", room="office")
            assert "External Song" in r_one and "?" not in r_one and rig_one.ha.posts == []
        finally:
            await rig_one.close()

        rig = _GatewayRig(tmp_path / "two", llm)
        try:
            await rig.identify(room="office")
            # Nothing of ours playing: "what's playing" and controls use default_room, NO question (as on main).
            r_np0 = await rig.say("what's playing", room="office")
            assert "?" not in r_np0 and "living room" in r_np0 and rig.ha.posts == []
            rig.ha.states[LIVING] = {"state": "idle", "attributes": {"volume_level": 0.4}}
            for act in ("pause", "resume", "stop", "next", "previous", "volume down"):
                rig.ha.posts.clear()
                r_c = await rig.say(act, room="office")
                assert "?" not in r_c and len(rig.ha.posts) == 1 and rig.ha.posts[0][1]["entity_id"] == LIVING

            # Start in kitchen, then pause -> paused room STILL gets resume, volume, now_playing before default!
            await rig.say("play Blue Horizon in the kitchen", room="office")
            rig.ha.posts.clear()
            await rig.say("pause", room="office")
            assert rig.ha.posts[-1] == ("/api/services/media_player/media_pause", {"entity_id": KITCHEN})
            r_np1 = await rig.say("what's playing", room="office")
            assert "kitchen" in r_np1 and "paused" in r_np1
            await rig.say("resume", room="office")
            assert rig.ha.posts[-1] == ("/api/services/media_player/media_play", {"entity_id": KITCHEN})

            # Start in living room too -> living room is now the LAST acted on!
            await rig.say("play Moonlight Sonata in the living room", room="office")
            rig.ha.posts.clear()
            await rig.say("volume down", room="office")
            assert rig.ha.posts[-1][1]["entity_id"] == LIVING
            await rig.say("next", room="office")
            assert rig.ha.posts[-1] == ("/api/services/media_player/media_next_track", {"entity_id": LIVING})
            await rig.say("previous", room="office")
            assert rig.ha.posts[-1] == ("/api/services/media_player/media_previous_track", {"entity_id": LIVING})
            r_np2 = await rig.say("what's playing", room="office")
            assert "living room" in r_np2 and "Moonlight Sonata" in r_np2
            await rig.say("stop", room="office")
            assert rig.ha.posts[-1] == ("/api/services/media_player/media_stop", {"entity_id": LIVING})
            # After stopping living room, kitchen is still playing -> stop hits kitchen!
            await rig.say("stop", room="office")
            assert rig.ha.posts[-1] == ("/api/services/media_player/media_stop", {"entity_id": KITCHEN})
        finally:
            await rig.close()

    _run(case())


def test_6b_control_in_program_decides_room_when_step_runs(tmp_path: Path) -> None:
    pause_code = 'sleep(10)\ncall("media", {action = "pause"})'

    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", _last_tool_out(msgs))]
        u = _last_user(msgs)
        if "pause" in u:
            return [_call("run_program", {"code": pause_code})]
        return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Blue Horizon", "room": "kitchen"})]

    async def case() -> None:
        rig = _GatewayRig(tmp_path, llm, programs={"foreground_s": 1.0})
        try:
            await rig.identify(room="office")
            # Start program BEFORE music starts; control step is NOT refused upfront.
            r1 = await rig.say("in ten seconds pause the music", room="office")
            assert STARTED in r1 and rig.brain._background is not None and len(rig.brain._background._jobs) == 1
            for _ in range(500):
                if rig.clock.sleeping:
                    break
                await asyncio.sleep(0.005)
            # While sleeping, user starts music in kitchen -> when the step runs, it pauses kitchen!
            await rig.say("play Blue Horizon in the kitchen", room="office")
            rig.ha.posts.clear()
            rig.clock.now += 10.0
            for _ in range(500):
                if not rig.brain._background._jobs:
                    break
                await asyncio.sleep(0.005)
            assert rig.ha.posts == [("/api/services/media_player/media_pause", {"entity_id": KITCHEN})]
        finally:
            await rig.close()

    _run(case())


# ------------------------------------------------------------------ 7. Programs: no question inside; refuse sound start before any step runs

def test_7_program_starting_sound_without_room_refused_before_any_step_runs(tmp_path: Path) -> None:
    multi_code = 'call("office_light", {on = true})\nsleep(10)\ncall("media", {action = "play", kind = "music", query = "Blue Horizon"})'
    kitchen_code = 'sleep(10)\ncall("media", {action = "play", kind = "music", query = "Blue Horizon", room = "kitchen"})'
    plain_code = 'sleep(10)\ncall("media", {action = "play", kind = "music", query = "Blue Horizon"})'

    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", _last_tool_out(msgs))]
        u = _last_user(msgs)
        if "light" in u:
            return [_call("run_program", {"code": multi_code})]
        if "kitchen" in u:
            return [_call("run_program", {"code": kitchen_code})]
        if "living room" in u or "from speaker" in u:
            return [_call("run_program", {"code": plain_code})]
        return [("text", "Nothing pending.")]

    async def case() -> None:
        rig = _GatewayRig(tmp_path, llm, programs={"foreground_s": 1.0})
        try:
            await rig.identify(room="office")
            r1 = await rig.say("turn on the light and in ten seconds play Blue Horizon", room="office")
            assert STARTED not in r1 and "?" not in r1
            assert "there's no speaker in the office. Say which room, for example the living room." in r1.lower() or (
                "there's no speaker in the office. Say which room, for example the living room." in r1
            )
            assert "Say which room, for example the living room." in r1
            assert rig.ha.posts == []  # light step did NOT run!
            assert rig.brain._background is not None and rig.brain._background._jobs == []
            # No question was kept: saying yes starts nothing.
            r_yes = await rig.say("yes", room="office")
            assert r_yes == "Nothing pending." and rig.ha.posts == []

            # With a room said: runs as on main.
            r2 = await rig.say("in ten seconds play Blue Horizon in the kitchen", room="office")
            assert STARTED in r2 and len(rig.brain._background._jobs) == 1
            for _ in range(500):
                if rig.clock.sleeping:
                    break
                await asyncio.sleep(0.005)
            rig.clock.now += 10.0
            for _ in range(500):
                if not rig.brain._background._jobs:
                    break
                await asyncio.sleep(0.005)
            assert rig.ha.posts[-1][1]["entity_id"] == KITCHEN

            # From a room with a speaker: runs as on main.
            rig.ha.posts.clear()
            r3 = await rig.say("from speaker play Blue Horizon in ten seconds", room="living room")
            assert STARTED in r3 and len(rig.brain._background._jobs) == 1
            for _ in range(500):
                if rig.clock.sleeping:
                    break
                await asyncio.sleep(0.005)
            rig.clock.now += 10.0
            for _ in range(500):
                if not rig.brain._background._jobs:
                    break
                await asyncio.sleep(0.005)
            assert rig.ha.posts[-1][1]["entity_id"] == LIVING
        finally:
            await rig.close()

    _run(case())


def test_7b_later_program_cannot_ask_or_keep_question(tmp_path: Path) -> None:
    """Even if a background program somehow calls media dynamically for a speakerless room later, it fails and keeps NO question."""
    # Dynamic tool name so pre-check cannot tell in advance; once running in background, media MUST refuse instead of asking/keeping.
    dyn_code = 'sleep(10)\nlocal t = "med" .. "ia"\ncall(t, {action = "play", kind = "music", query = "Blue Horizon"})'

    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", "Done.")]
        if "later" in _last_user(msgs):
            return [_call("run_program", {"code": dyn_code})]
        return [("text", "Nothing pending.")]

    async def case() -> None:
        rig = _GatewayRig(tmp_path, llm, programs={"foreground_s": 1.0})
        try:
            await rig.identify(room="office")
            r1 = await rig.say("do something later", room="office")
            # Either refused/asked upfront OR admitted and refused when it wakes up; in neither case may a later step keep a question!
            if STARTED in r1:
                assert rig.brain._background is not None
                told: list[str] = []
                rig.brain._background.tell = lambda _d, _o, text: told.append(text)
                for _ in range(500):
                    if rig.clock.sleeping:
                        break
                    await asyncio.sleep(0.005)
                rig.clock.now += 10.0
                for _ in range(500):
                    if not rig.brain._background._jobs:
                        break
                    await asyncio.sleep(0.005)
                assert rig.ha.posts == []
                assert any("no speaker in the office" in t for t in told), told
                state = rig.brain._conn_state(rig.devs["sat-1"], rig.conn("sat-1", "office"))
                assert state.pending_offer is None
                # Saying yes after the failed later program must NOT start anything.
                r2 = await rig.say("yes", room="office")
                assert r2 == "Nothing pending." and rig.ha.posts == []
            else:
                # Refused or asked upfront before saying Okay -> also never starts unasked!
                assert rig.ha.posts == []
        finally:
            await rig.close()

    _run(case())


def test_7c_foreground_program_starting_sound_without_room_refused_before_any_step_runs(tmp_path: Path) -> None:
    fg_code = 'call("office_light", {on = true})\ncall("media", {action = "play", kind = "music", query = "Blue Horizon"})'

    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", _last_tool_out(msgs))]
        if "moment" in _last_user(msgs):
            return [_call("run_program", {"code": fg_code})]
        return [("text", "Nothing pending.")]

    async def case() -> None:
        rig = _GatewayRig(tmp_path, llm, programs={"foreground_s": 5.0})
        try:
            await rig.identify(room="office")
            rig.brain._program_clock = None
            rig.brain._program_wait_fn = None
            r1 = await rig.say("in a moment play Blue Horizon", room="office")
            assert STARTED not in r1 and "?" not in r1
            assert "there's no speaker in the office" in r1.lower()
            assert "Say which room, for example the living room." in r1
            assert rig.ha.posts == []  # office_light did NOT run!
            assert await rig.say("yes", room="office") == "Nothing pending." and rig.ha.posts == []
        finally:
            await rig.close()

    _run(case())


# ------------------------------------------------------------------ 8. Same-turn retry blocked, except "in the office and the kitchen"

def test_8_failed_room_blocks_unasked_retry_but_office_and_kitchen_plays_kitchen(tmp_path: Path) -> None:
    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", "Tried both.")]
        u = _last_user(msgs)
        if "and the kitchen" in u:
            return [("tool_calls", [
                {"id": "c1", "name": MEDIA_TOOL, "args": {"action": "play", "kind": "music", "query": "Blue Horizon", "room": "office"}},
                {"id": "c2", "name": MEDIA_TOOL, "args": {"action": "play", "kind": "music", "query": "Blue Horizon", "room": "kitchen"}},
            ])]
        return [("tool_calls", [
            {"id": "c1", "name": MEDIA_TOOL, "args": {"action": "play", "kind": "music", "query": "Blue Horizon", "room": "office"}},
            {"id": "c2", "name": MEDIA_TOOL, "args": {"action": "play", "kind": "music", "query": "Blue Horizon", "room": "living room"}},
            {"id": "c3", "name": MEDIA_TOOL, "args": {"action": "play", "kind": "music", "query": "Blue Horizon"}},
        ])]

    async def case() -> None:
        rig = _GatewayRig(tmp_path, llm)
        try:
            await rig.identify(room="office")
            # 8a. Person said "in the office" only -> c1 fails on office, c2 & c3 blocked!
            r1 = await rig.say("play Blue Horizon in the office", room="office")
            assert rig.ha.posts == [] and "I didn't start it in another room" in r1

            # 8b. Person said "in the office and the kitchen" -> c1 fails on office, c2 STILL plays in kitchen!
            await rig.say("play Blue Horizon in the office and the kitchen", room="office")
            assert len(rig.ha.posts) == 1 and rig.ha.posts[0][1]["entity_id"] == KITCHEN
        finally:
            await rig.close()

    _run(case())


# ------------------------------------------------------------------ 9. Gateway isolation, expiry, clearing, and media_room policy wiring

def _play_blue_llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
    if _after_tool(msgs):
        return [("text", _last_tool_out(msgs))]
    if "Blue Horizon" in _last_user(msgs):
        return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Blue Horizon"})]
    return [("text", "Normal reply.")]


def test_9_question_kept_and_cleared_on_next_turn(tmp_path: Path) -> None:
    async def case() -> None:
        rig = _GatewayRig(tmp_path / "keep", _play_blue_llm)
        try:
            await rig.identify(ALICE, room="office")
            r1 = await rig.say("play Blue Horizon", acct=ALICE, room="office")
            assert "Shall I play" in r1 and rig.ha.posts == []
            # Kept: immediate yes plays it.
            r2 = await rig.say("yes", acct=ALICE, room="office")
            assert "Playing Blue Horizon by Drift on the living room speaker." == r2 and len(rig.ha.posts) == 1
            # Cleared: another turn in between clears the offer so a later yes does nothing.
            rig.ha.posts.clear()
            await rig.say("play Blue Horizon", acct=ALICE, room="office")
            assert await rig.say("what time is it", acct=ALICE, room="office") == "Normal reply."
            assert await rig.say("yes", acct=ALICE, room="office") == "Normal reply."
            assert rig.ha.posts == []
        finally:
            await rig.close()

    _run(case())


def test_9_late_yes_does_not_play(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1000.0]
    monkeypatch.setattr("household.brain.time.monotonic", lambda: now[0])

    async def case() -> None:
        rig = _GatewayRig(tmp_path, _play_blue_llm)
        try:
            await rig.identify(ALICE, room="office")
            r1 = await rig.say("play Blue Horizon", acct=ALICE, room="office")
            assert "Shall I play" in r1 and rig.ha.posts == []
            now[0] += ANSWER_S + 1.0
            r_late = await rig.say("yes", acct=ALICE, room="office")
            assert "while ago" in r_late and rig.ha.posts == []
        finally:
            await rig.close()

    _run(case())


def test_9_yes_from_other_person_device_or_zone_does_not_play(tmp_path: Path) -> None:
    async def case() -> None:
        # Other person (adult Bob, teen Sam, child Kid)
        for other in (BOB, SAM, KID):
            rig = _GatewayRig(tmp_path / f"person_{other}", _play_blue_llm)
            try:
                await rig.identify(ALICE, room="office")
                await rig.identify(other, room="office")
                await rig.say("play Blue Horizon", acct=ALICE, room="office")
                assert await rig.say("yes", acct=other, room="office") == "Normal reply."
                assert rig.ha.posts == []
            finally:
                await rig.close()

        # Other device (sat-2)
        rig_d = _GatewayRig(tmp_path / "device", _play_blue_llm)
        try:
            await rig_d.identify(ALICE, device_id="sat-1", room="office")
            await rig_d.identify(ALICE, device_id="sat-2", room="office")
            await rig_d.say("play Blue Horizon", acct=ALICE, device_id="sat-1", room="office")
            assert await rig_d.say("yes", acct=ALICE, device_id="sat-2", room="office") == "Normal reply."
            assert rig_d.ha.posts == []
        finally:
            await rig_d.close()

        # Other memory zone (same person, same device, same slot, zone changed home -> work via real room rule)
        rig_z = _GatewayRig(tmp_path / "zone", _play_blue_llm, zones=True)
        try:
            await rig_z.identify(ALICE, room="office")
            await rig_z.say("play Blue Horizon", acct=ALICE, room="office")
            assert await rig_z.say("yes", acct=ALICE, room="study") == "Normal reply."
            assert rig_z.ha.posts == []
        finally:
            await rig_z.close()

        # Same person answering yes in private mode is refused (own turn's rights enforced).
        rig_p = _GatewayRig(tmp_path / "private", _play_blue_llm)
        try:
            await rig_p.identify(ALICE, room="office")
            await rig_p.say("play Blue Horizon", acct=ALICE, room="office")
            r_priv = await rig_p.say("yes", acct=ALICE, room="office", mode="private")
            assert rig_p.ha.posts == [] and "private" in r_priv.lower()
        finally:
            await rig_p.close()

    _run(case())


def test_9_media_room_policy_wired_through_brain(tmp_path: Path) -> None:
    engines = default_policy_engines()

    async def case() -> None:
        allow_default = PolicyDispatcher(
            engines=engines,
            policies={MEDIA_ROOM_DECISION: PolicySpec(engine="lua", source='function decide(f) return {action="default_room"} end')},
        )
        rig_ok = _GatewayRig(tmp_path / "lua_allow", _play_blue_llm, policy=allow_default)
        try:
            await rig_ok.identify(ALICE, room="office")
            r_ok = await rig_ok.say("play Blue Horizon", acct=ALICE, room="office")
            assert "Blue Horizon" in r_ok and "living room" in r_ok and len(rig_ok.ha.posts) == 1
        finally:
            await rig_ok.close()

        broken = PolicyDispatcher(
            engines=engines,
            policies={MEDIA_ROOM_DECISION: PolicySpec(engine="lua", source='function decide(f) error("boom") end')},
        )
        rig_bad = _GatewayRig(tmp_path / "lua_broken", _play_blue_llm, policy=broken)
        try:
            await rig_bad.identify(ALICE, room="office")
            r_bad = await rig_bad.say("play Blue Horizon", acct=ALICE, room="office")
            assert rig_bad.ha.posts == [] and "Shall I play" not in r_bad
        finally:
            await rig_bad.close()

        # From a chat nothing plays in the house unasked (somebody in another town once started music in an empty room); a
        # named room does, and a household's own rule may allow the usual one. No default refuses in decide_media_room.
        rig_single = _GatewayRig(tmp_path / "single", _play_blue_llm, speakers={"living room": LIVING})
        try:
            await rig_single.identify(ALICE, room="!chat:example.org")
            await rig_single.say("play Blue Horizon", acct=ALICE, room="!chat:example.org")
            assert rig_single.ha.posts == []
        finally:
            await rig_single.close()

        rig_own = _GatewayRig(tmp_path / "own", _play_blue_llm, speakers={"living room": LIVING}, policy=allow_default)
        try:
            await rig_own.identify(ALICE, room="!chat:example.org")
            await rig_own.say("play Blue Horizon", acct=ALICE, room="!chat:example.org")
            assert len(rig_own.ha.posts) == 1 and rig_own.ha.posts[0][1]["entity_id"] == LIVING
        finally:
            await rig_own.close()

        assert decide_media_room(MediaRoomFacts(True, False, False, False, "start", False)).action == "refuse"
        assert decide_media_room(MediaRoomFacts(False, False, True, False, "start", True)).action == "default_room"
        assert decide_media_room(MediaRoomFacts(False, False, True, False, "start", True, outside=True)).action == "refuse"

    _run(case())


@pytest.mark.parametrize("hint", ["restricted", "teen"])
def test_a_short_yes_that_is_not_known_by_its_voice_still_agrees_to_ones_own_request(tmp_path: Path, hint: str) -> None:
    async def case() -> None:
        rig = _GatewayRig(tmp_path / "own", _play_blue_llm)
        try:
            await rig.identify(ALICE, room="office")
            await rig.say("play Blue Horizon", acct=ALICE, room="office")
            await rig.say("yes", acct=ALICE, room="office", turn_source="followup", privacy_hint=hint)
            assert len(rig.ha.posts) == 1
        finally:
            await rig.close()
        # After a wake word anybody may be speaking: then the answer has only the rights it comes with.
        rig = _GatewayRig(tmp_path / "wake", _play_blue_llm)
        try:
            await rig.identify(ALICE, room="office")
            await rig.say("play Blue Horizon", acct=ALICE, room="office")
            await rig.say("yes", acct=ALICE, room="office", turn_source="wake", privacy_hint="restricted")
            assert rig.ha.posts == []
        finally:
            await rig.close()

    _run(case())


# ------------------------------------------------------------------ Round 2 tests (items 3, 5, 6, 7)

def test_r2_start_room_compact_recent_unknown_place_and_title_phrase(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1000.0]
    monkeypatch.setattr("household.memory_view.time.monotonic", lambda: now[0])

    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", _last_tool_out(msgs))]
        u = _last_user(msgs)
        if "Dancing in the Dark" in u:
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Dancing in the Dark", "room": "living room"})]
        if "Moonlight Sonata" in u:
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Moonlight Sonata", "room": "kitchen"})]
        if "in the kitchen" in u:
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Blue Horizon", "room": "kitchen"})]
        return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Blue Horizon", "room": "living room"})]

    async def case() -> None:
        rig = _GatewayRig(tmp_path / "main", llm)
        try:
            await rig.identify(room="office")
            # Space- and case-insensitive match ("livingroom" -> "living room") counts!
            r_compact = await rig.say("play Blue Horizon in the LivingRoom", room="office")
            assert "living room" in r_compact and len(rig.ha.posts) == 1 and rig.ha.posts[-1][1]["entity_id"] == LIVING

            # Play in kitchen, then within 5 min model passes kitchen -> counts!
            rig.ha.posts.clear()
            await rig.say("play Blue Horizon in the kitchen", room="office")
            assert rig.ha.posts[-1][1]["entity_id"] == KITCHEN
            rig.ha.posts.clear()
            now[0] += 120.0
            await rig.say("play Moonlight Sonata", room="office")
            assert len(rig.ha.posts) == 1 and rig.ha.posts[-1][1]["entity_id"] == KITCHEN

            # After > 5 min, last media call expired -> model's kitchen does NOT count -> asks!
            rig.ha.posts.clear()
            now[0] += 305.0
            r_exp = await rig.say("play Moonlight Sonata", room="office")
            assert "There's no speaker in the office." in r_exp and "?" in r_exp and rig.ha.posts == []

            # From kitchen (has speaker!), unknown place ("in the lounge", "in the other room", "over there") + untrusted room -> asks!
            for phrase in ("play Blue Horizon in the lounge", "play Blue Horizon in the other room", "play Blue Horizon over there"):
                rig.ha.posts.clear()
                r_unk = await rig.say(phrase, room="kitchen")
                assert "Shall I play" in r_unk and "living room" in r_unk and "?" in r_unk and rig.ha.posts == []

            # From kitchen, untrusted room="living room" with NO place said -> plays in device's own room (kitchen)!
            rig.ha.posts.clear()
            r_own = await rig.say("play Blue Horizon", room="kitchen")
            assert "?" not in r_own and len(rig.ha.posts) == 1 and rig.ha.posts[0][1]["entity_id"] == KITCHEN

            # From kitchen, "in the dark" IS part of title found ("Dancing in the Dark") -> plays in kitchen, does NOT ask!
            rig.ha.posts.clear()
            r_title = await rig.say("play Dancing in the Dark", room="kitchen")
            assert "?" not in r_title and len(rig.ha.posts) == 1 and rig.ha.posts[0][1]["entity_id"] == KITCHEN
        finally:
            await rig.close()

        # When "living room" is NOT a speaker, "in the livingroom" with model guessing "den" asks about den!
        def llm_den(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
            if _after_tool(msgs):
                return [("text", _last_tool_out(msgs))]
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Blue Horizon", "room": "den"})]

        rig_nolr = _GatewayRig(tmp_path / "nolr", llm_den, speakers={"den": LIVING, "kitchen": KITCHEN})
        try:
            await rig_nolr.identify(room="kitchen")
            r_lr = await rig_nolr.say("play Blue Horizon in the livingroom", room="kitchen")
            assert "Shall I play" in r_lr and "den" in r_lr and "?" in r_lr and rig_nolr.ha.posts == []
        finally:
            await rig_nolr.close()

    _run(case())


def test_r2_person_says_in_the_office_lists_speakers_without_old_text(tmp_path: Path) -> None:
    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", "")]
        return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Blue Horizon", "room": "office"})]

    async def case() -> None:
        rig = _GatewayRig(tmp_path, llm)
        try:
            await rig.identify(room="office")
            reply = await rig.say("play Blue Horizon in the office", room="office")
            assert "there's no speaker in the office. I can play in: kitchen, living room" in reply.lower() or (
                "there's no speaker in the office. I can play in: kitchen, living room" in reply
            )
            assert "I can play in: kitchen, living room" in reply
            assert "I don't know that speaker" not in reply
            assert rig.ha.posts == []
        finally:
            await rig.close()

    _run(case())


def test_r2_denial_lowered_guest(tmp_path: Path) -> None:
    """Removing ``decision.lowered`` from ``same_request`` lets a guest followup run with ``asked_with``."""
    def book_llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", _last_tool_out(msgs))]
        return [_call(MEDIA_TOOL, {"action": "play", "kind": "audiobook", "query": "Heavy Water"})]

    async def case() -> None:
        books = [AbsBook(item_id="b_hw", title="Heavy Water", author="An Author")]
        rig_g = _GatewayRig(tmp_path / "guest", book_llm, books=books)
        try:
            await rig_g.identify(ALICE, room="office")
            await rig_g.say("play Heavy Water audiobook", acct=ALICE, room="office")
            r_g = await rig_g.say("yes", acct=ALICE, room="office", turn_source="followup", privacy_hint="guest")
            assert rig_g.ha.posts == [] and rig_g.abs is not None and rig_g.abs.started == [] and "adult" in r_g.lower()
        finally:
            await rig_g.close()

    _run(case())


def test_r2_denial_lowered_demoted_tv(tmp_path: Path) -> None:
    """Removing ``decision.lowered`` from ``same_request`` lets a demoted/TV followup run with ``asked_with``."""
    async def case() -> None:
        rig_tv = _GatewayRig(tmp_path / "tv", _play_blue_llm)
        try:
            await rig_tv.identify(ALICE, room="office")
            bad = m.InlineSpeakerCheck(score=0.05, mixed=False)
            await rig_tv.say("play Blue Horizon", acct=ALICE, room="office", check=bad)
            r_tv = await rig_tv.say("yes", acct=ALICE, room="office", turn_source="followup", check=bad)
            assert rig_tv.ha.posts == [] and "sorry" in r_tv.lower()
        finally:
            await rig_tv.close()

    _run(case())


def test_r2_denial_private_turn_on_lowered_followup(tmp_path: Path) -> None:
    """Removing ``not decision.private_turn`` from ``same_request`` lets a lowered private followup play."""
    async def case() -> None:
        rig = _GatewayRig(tmp_path, _play_blue_llm)
        try:
            await rig.identify(ALICE, room="office")
            await rig.say("play Blue Horizon", acct=ALICE, room="office")
            r = await rig.say("yes", acct=ALICE, room="office", turn_source="followup", privacy_hint="teen", mode="private")
            assert rig.ha.posts == [] and "private" in r.lower()
        finally:
            await rig.close()

    _run(case())


def test_r2_denial_adult_check_for_stored_audiobook(tmp_path: Path) -> None:
    """Removing the adult check in ``MediaTool.execute`` lets a non-adult confirm a stored audiobook."""
    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", _last_tool_out(msgs))]
        return [_call(MEDIA_TOOL, {"action": "play", "kind": "audiobook", "query": "Heavy Water"})]

    async def case() -> None:
        books = [AbsBook(item_id="b_hw", title="Heavy Water", author="An Author")]
        for hint in ("guest", "teen"):
            rig = _GatewayRig(tmp_path / hint, llm, books=books)
            try:
                await rig.identify(ALICE, room="office")
                r1 = await rig.say("play Heavy Water audiobook", acct=ALICE, room="office")
                assert "Shall I play Heavy Water in the living room?" in r1
                # Wake turn: uses own rights (guest/teen has DEVICE_CONTROL, not adult).
                r2 = await rig.say("yes", acct=ALICE, room="office", turn_source="wake", privacy_hint=hint)
                assert rig.ha.posts == [] and rig.abs is not None and rig.abs.started == []
                assert "adult" in r2.lower()
            finally:
                await rig.close()

    _run(case())


def test_r2_denial_web_right_for_stored_search_result(tmp_path: Path) -> None:
    """Removing ``act.needs_egress and not may_send_out`` in ``MediaTool.execute`` lets a turn without WEB_EGRESS play it."""
    async def case() -> None:
        rig = _GatewayRig(tmp_path, _play_blue_llm)
        try:
            await rig.identify(ALICE, room="office")
            r1 = await rig.say("play Blue Horizon", acct=ALICE, room="office")
            assert "Shall I play" in r1
            # Wake turn lowered to teen: has DEVICE_CONTROL, lacks WEB_EGRESS.
            r2 = await rig.say("yes", acct=ALICE, room="office", turn_source="wake", privacy_hint="teen")
            assert rig.ha.posts == [] and "no music search may leave" in r2.lower()
        finally:
            await rig.close()

    _run(case())


def test_r2_denial_nearest_names_someone_else(tmp_path: Path) -> None:
    """With ``how == "session"`` a ``nearest`` belongs to that account (even spelled differently from core person);
    with any other ``how``, a set ``nearest`` withholds the asker's rights; another account never matches."""
    async def case() -> None:
        # how="session" with nearest spelled differently from core person ("Alice" vs saved voice "ally") -> allowed!
        for nearest in (None, "ally"):
            rig_ok = _GatewayRig(tmp_path / f"ok_{nearest}", _play_blue_llm)
            try:
                await rig_ok.identify(ALICE, room="office")
                await rig_ok.say("play Blue Horizon", acct=ALICE, room="office")
                await rig_ok.say(
                    "yes", acct=ALICE, room="office", turn_source="followup", privacy_hint="restricted",
                    voice=m.SpeakerVoice(how="session", nearest=nearest),
                )
                assert len(rig_ok.ha.posts) == 1
            finally:
                await rig_ok.close()

        # how="none" with a nearest -> does NOT get asker's rights!
        for nearest in ("kid", "alice"):
            rig_none = _GatewayRig(tmp_path / f"none_{nearest}", _play_blue_llm)
            try:
                await rig_none.identify(ALICE, room="office")
                await rig_none.say("play Blue Horizon", acct=ALICE, room="office")
                r_none = await rig_none.say(
                    "yes", acct=ALICE, room="office", turn_source="followup", privacy_hint="restricted",
                    voice=m.SpeakerVoice(how="none", nearest=nearest),
                )
                assert rig_none.ha.posts == [] and "sorry" in r_none.lower()
            finally:
                await rig_none.close()

        # how="session" on another account -> does NOT play!
        rig_bob = _GatewayRig(tmp_path / "other_acct", _play_blue_llm)
        try:
            await rig_bob.identify(ALICE, room="office")
            await rig_bob.identify(BOB, room="office")
            await rig_bob.say("play Blue Horizon", acct=ALICE, room="office")
            r_bob = await rig_bob.say(
                "yes", acct=BOB, room="office", turn_source="followup", privacy_hint="restricted",
                voice=m.SpeakerVoice(how="session", nearest="bob"),
            )
            assert rig_bob.ha.posts == [] and r_bob == "Normal reply."
        finally:
            await rig_bob.close()

    _run(case())


@pytest.mark.parametrize("source", ["wake", "followup"])
def test_a_television_neither_answers_nor_ends_the_question(tmp_path: Path, source: str) -> None:
    """While something plays, a "yes" or "no" without a known voice does not read the stored offer (nor end it),
    and the person who was asked can still answer."""
    async def case() -> None:
        rig = _GatewayRig(tmp_path, _play_blue_llm)
        try:
            await rig.identify(ALICE, room="office")
            assert "Shall I" in await rig.say("play Blue Horizon", acct=ALICE, room="office")
            for said in ("yes", "no", "yes, play it"):
                calls_before = len(rig.llm.calls)
                reply = await rig.say(said, acct=ALICE, room="office", turn_source=source, playing=True)
                assert rig.ha.posts == [], said
                assert "won't do that" not in reply.lower(), (said, reply)
                assert "not allowed" not in reply.lower(), (said, reply)
                assert len(rig.llm.calls) == calls_before + 1, (said, reply)
            await rig.say("yes", acct=ALICE, room="office", turn_source=None, playing=True)  # a button press is a person
            assert rig.ha.posts != []
        finally:
            await rig.close()

    _run(case())


# ------------------------------------------------------------------ Round 3 tests (items 1, 2, 3, 5)

def test_r3_1_look_or_control_that_found_its_room_does_not_remember_for_start(tmp_path: Path) -> None:
    """Another person's music plays in kitchen; from office 'what's playing' or 'turn it down' must NOT remember kitchen."""
    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", _last_tool_out(msgs))]
        u = _last_user(msgs)
        if "what's playing" in u:
            return [_call(MEDIA_TOOL, {"action": "now_playing", "room": "kitchen"})]
        if "turn it down" in u:
            return [_call(MEDIA_TOOL, {"action": "volume", "change": "down", "room": "kitchen"})]
        if "so what" in u.lower():
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "So What", "room": "kitchen"})]
        return [("text", "Okay.")]

    catalog = {
        "artists": [], "albums": [], "playlists": [], "radio": [], "audiobooks": [], "podcasts": [],
        "tracks": [_ma_track("So What", "Miles", "spotify://track/sw")],
    }

    async def case() -> None:
        # 1a. Another person's music in kitchen; from office "what's playing" -> "play so what" (model fills kitchen): ask!
        rig1 = _GatewayRig(tmp_path / "look", llm, catalog=catalog)
        try:
            await rig1.identify(room="office")
            rig1.ha.states[KITCHEN] = {"state": "playing", "attributes": {"media_title": "Other Tune", "volume_level": 0.4}}
            r_np = await rig1.say("what's playing", room="office")
            assert "Other Tune" in r_np and rig1.ha.posts == []
            r_play = await rig1.say("play so what", room="office")
            assert "There's no speaker in the office." in r_play and "?" in r_play and rig1.ha.posts == []
        finally:
            await rig1.close()

        # 1b. From office "turn it down" (model fills kitchen) -> "play so what" (model fills kitchen): ask!
        rig2 = _GatewayRig(tmp_path / "ctrl", llm, catalog=catalog)
        try:
            await rig2.identify(room="office")
            rig2.ha.states[KITCHEN] = {"state": "playing", "attributes": {"media_title": "Other Tune", "volume_level": 0.4}}
            await rig2.say("turn it down", room="office")
            assert len(rig2.ha.posts) == 1 and rig2.ha.posts[0][1]["entity_id"] == KITCHEN
            rig2.ha.posts.clear()
            r_play2 = await rig2.say("play so what", room="office")
            assert "There's no speaker in the office." in r_play2 and "?" in r_play2 and rig2.ha.posts == []
        finally:
            await rig2.close()

        # 1c. Positive: when the person SAID the room ("what's playing in the kitchen"), kitchen IS remembered!
        rig3 = _GatewayRig(tmp_path / "said", llm, catalog=catalog)
        try:
            await rig3.identify(room="office")
            rig3.ha.states[KITCHEN] = {"state": "playing", "attributes": {"media_title": "Other Tune", "volume_level": 0.4}}
            await rig3.say("what's playing in the kitchen", room="office")
            r_play3 = await rig3.say("play so what", room="office")
            assert "?" not in r_play3 and len(rig3.ha.posts) == 1 and rig3.ha.posts[0][1]["entity_id"] == KITCHEN
        finally:
            await rig3.close()

    _run(case())


def test_r3_2_programs_with_variable_table_loop_function_run_when_rooms_said_and_call_still_checks(tmp_path: Path) -> None:
    """Rooms in a variable, table, loop or function play when said; missing or unsaid room is still refused at the call."""
    loop_code = (
        'for _, r in ipairs({"kitchen", "living room"}) do\n'
        '  call("media", {action = "play", kind = "music", query = "Blue Horizon", room = r})\n'
        'end'
    )
    var_code = 'local r = "kitchen"\nsleep(2)\ncall("media", {action = "play", kind = "music", query = "Blue Horizon", room = r})'
    tbl_code = 'local req = {action = "play", kind = "music", query = "Blue Horizon", room = "kitchen"}\ncall("media", req)'
    fn_code = (
        'local function go(rm)\n'
        '  call("media", {action = "play", kind = "music", query = "Blue Horizon", room = rm})\n'
        'end\n'
        'go("kitchen")'
    )
    wrong_room_code = 'local r = "living room"\ncall("media", {action = "play", kind = "music", query = "Blue Horizon", room = r})'
    missing_room_code = 'local req = {action = "play", kind = "music", query = "Blue Horizon"}\ncall("media", req)'

    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", _last_tool_out(msgs))]
        u = _last_user(msgs)
        if "and the living room" in u:
            return [_call("run_program", {"code": loop_code})]
        if "in two seconds" in u:
            return [_call("run_program", {"code": var_code})]
        if "via table" in u:
            return [_call("run_program", {"code": tbl_code})]
        if "via function" in u:
            return [_call("run_program", {"code": fn_code})]
        if "wrong room" in u:
            return [_call("run_program", {"code": wrong_room_code})]
        if "missing room" in u:
            return [_call("run_program", {"code": missing_room_code})]
        return [("text", "Okay.")]

    async def case() -> None:
        rig = _GatewayRig(tmp_path, llm, programs={"foreground_s": 1.0})
        try:
            await rig.identify(room="office")
            # Loop over kitchen and living room
            await rig.say("play Blue Horizon in the kitchen and the living room", room="office")
            assert [p[1]["entity_id"] for p in rig.ha.posts] == [KITCHEN, LIVING]

            # Variable with sleep(2)
            rig.ha.posts.clear()
            rig.ha.states.clear()
            r_var = await rig.say("in two seconds play Blue Horizon in the kitchen", room="office")
            assert STARTED in r_var and rig.brain._background is not None
            for _ in range(500):
                if rig.clock.sleeping:
                    break
                await asyncio.sleep(0.005)
            rig.clock.now += 2.0
            for _ in range(500):
                if not rig.brain._background._jobs:
                    break
                await asyncio.sleep(0.005)
            assert [p[1]["entity_id"] for p in rig.ha.posts] == [KITCHEN]

            # Table and function
            rig.ha.posts.clear()
            rig.ha.states.clear()
            await rig.say("via table play Blue Horizon in the kitchen", room="office")
            assert [p[1]["entity_id"] for p in rig.ha.posts] == [KITCHEN]

            rig.ha.posts.clear()
            rig.ha.states.clear()
            await rig.say("via function play Blue Horizon in the kitchen", room="office")
            assert [p[1]["entity_id"] for p in rig.ha.posts] == [KITCHEN]

            # Call-time check still refuses unsaid room and missing room!
            rig.ha.posts.clear()
            r_wrong = await rig.say("wrong room play Blue Horizon in the kitchen", room="office")
            assert rig.ha.posts == [] and ("refused" in r_wrong.lower() or "no speaker" in r_wrong.lower())

            rig.ha.posts.clear()
            r_miss = await rig.say("missing room play Blue Horizon in the kitchen", room="office")
            assert rig.ha.posts == [] and ("refused" in r_miss.lower() or "no speaker" in r_miss.lower())
        finally:
            await rig.close()

    _run(case())


def test_r3_3_said_room_survives_one_question_back_with_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Room said in request survives ONE question back (ours or model's), up to 60s, same account/device, not after no/never mind/stop."""
    now = [1000.0]
    monkeypatch.setattr("household.memory_view.time.monotonic", lambda: now[0])

    catalog = {
        "artists": [], "albums": [], "playlists": [], "radio": [], "audiobooks": [], "podcasts": [],
        "tracks": [
            _ma_track("Last Train", "Rail", "spotify://track/lt"),
            _ma_track("Blue Horizon", "Drift", "spotify://track/2"),
        ],
    }

    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if any(msg["role"] == "system" and "no_action" in msg["content"] for msg in msgs):
            return [_call("no_action", {"reason": "asking the user"})]
        if _after_tool(msgs):
            return [("text", _last_tool_out(msgs))]
        u = _last_user(msgs)
        if "from yesterday" in u:
            return [("text", "Did you mean Last Train?")]
        if "something in the kitchen" in u:
            return [("text", "What would you like to hear?")]
        if u == "yes":
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Last Train", "room": "kitchen"})]
        if u == "Blue Horizon":
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Blue Horizon", "room": "kitchen"})]
        if u == "which album?":
            return [("text", "Do you want the studio version?")]
        if u == "the studio one":
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Last Train", "room": "kitchen"})]
        if u in ("no", "never mind", "stop"):
            return [("text", "Okay.")]
        if u == "play Blue Horizon":
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Blue Horizon", "room": "kitchen"})]
        return [("text", "Okay.")]

    async def case() -> None:
        # 3a. Model's own "Did you mean Last Train?" -> "yes" within 59s -> plays in kitchen!
        rig = _GatewayRig(tmp_path / "main", llm, catalog=catalog)
        try:
            await rig.identify(ALICE, room="office")
            r1 = await rig.say("play that thing from yesterday in the kitchen", acct=ALICE, room="office")
            assert r1 == "Did you mean Last Train?" and rig.ha.posts == []
            now[0] += 59.0
            r2 = await rig.say("yes", acct=ALICE, room="office")
            assert "?" not in r2 and len(rig.ha.posts) == 1 and rig.ha.posts[0][1]["entity_id"] == KITCHEN
        finally:
            await rig.close()

        # 3b. Model's own "What would you like to hear?" -> "Blue Horizon" -> plays in kitchen!
        rig2 = _GatewayRig(tmp_path / "what", llm, catalog=catalog)
        try:
            await rig2.identify(ALICE, room="office")
            assert await rig2.say("play something in the kitchen", acct=ALICE, room="office") == "What would you like to hear?"
            r_bh = await rig2.say("Blue Horizon", acct=ALICE, room="office")
            assert "?" not in r_bh and len(rig2.ha.posts) == 1 and rig2.ha.posts[0][1]["entity_id"] == KITCHEN
        finally:
            await rig2.close()

        # 3c. Past 60 s (61 s): does NOT survive -> asks!
        rig3 = _GatewayRig(tmp_path / "expired", llm, catalog=catalog)
        try:
            await rig3.identify(ALICE, room="office")
            await rig3.say("play that thing from yesterday in the kitchen", acct=ALICE, room="office")
            now[0] += 61.0
            r_exp = await rig3.say("yes", acct=ALICE, room="office")
            assert "There's no speaker in the office." in r_exp and "?" in r_exp and rig3.ha.posts == []
        finally:
            await rig3.close()

        # 3d. Only ONE question back (a second question does NOT carry kitchen forward)!
        rig4 = _GatewayRig(tmp_path / "two_q", llm, catalog=catalog)
        try:
            await rig4.identify(ALICE, room="office")
            await rig4.say("play that thing from yesterday in the kitchen", acct=ALICE, room="office")
            await rig4.say("which album?", acct=ALICE, room="office")
            r_two = await rig4.say("the studio one", acct=ALICE, room="office")
            assert "There's no speaker in the office." in r_two and "?" in r_two and rig4.ha.posts == []
        finally:
            await rig4.close()

        # 3e. Not after an answer that ended the request ("no", "never mind", "stop")!
        for ender in ("no", "never mind", "stop"):
            rig_e = _GatewayRig(tmp_path / f"end_{ender}", llm, catalog=catalog)
            try:
                await rig_e.identify(ALICE, room="office")
                await rig_e.say("play that thing from yesterday in the kitchen", acct=ALICE, room="office")
                await rig_e.say(ender, acct=ALICE, room="office")
                r_after = await rig_e.say("play Blue Horizon", acct=ALICE, room="office")
                assert "There's no speaker in the office." in r_after and "?" in r_after and rig_e.ha.posts == []
            finally:
                await rig_e.close()

        # 3f. Even if the model tries to play on the "no"/"never mind"/"stop" turn itself, it must NOT use kitchen!
        def eager_llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
            if any(msg["role"] == "system" and "no_action" in msg["content"] for msg in msgs):
                return [_call("no_action", {"reason": "asking the user"})]
            if _after_tool(msgs):
                return [("text", _last_tool_out(msgs))]
            if "from yesterday" in _last_user(msgs):
                return [("text", "Did you mean Last Train?")]
            return [_call(MEDIA_TOOL, {"action": "play", "kind": "music", "query": "Last Train", "room": "kitchen"})]

        for ender in ("no", "never mind", "stop"):
            rig_es = _GatewayRig(tmp_path / f"eager_{ender}", eager_llm, catalog=catalog)
            try:
                await rig_es.identify(ALICE, room="office")
                await rig_es.say("play that thing from yesterday in the kitchen", acct=ALICE, room="office")
                r_es = await rig_es.say(ender, acct=ALICE, room="office")
                assert "There's no speaker in the office." in r_es and rig_es.ha.posts == []
            finally:
                await rig_es.close()

        # 3g. Not for another account or another device!
        rig_acct = _GatewayRig(tmp_path / "acct", llm, catalog=catalog)
        try:
            await rig_acct.identify(ALICE, room="office")
            await rig_acct.identify(BOB, room="office")
            await rig_acct.say("play that thing from yesterday in the kitchen", acct=ALICE, room="office")
            r_bob = await rig_acct.say("yes", acct=BOB, room="office")
            assert "There's no speaker in the office." in r_bob and "?" in r_bob and rig_acct.ha.posts == []
        finally:
            await rig_acct.close()

        rig_dev = _GatewayRig(tmp_path / "dev", llm, catalog=catalog)
        try:
            await rig_dev.identify(ALICE, device_id="sat-1", room="office")
            await rig_dev.identify(ALICE, device_id="sat-2", room="office")
            await rig_dev.say("play that thing from yesterday in the kitchen", acct=ALICE, device_id="sat-1", room="office")
            r_d2 = await rig_dev.say("yes", acct=ALICE, device_id="sat-2", room="office")
            assert "There's no speaker in the office." in r_d2 and "?" in r_d2 and rig_dev.ha.posts == []
        finally:
            await rig_dev.close()

    _run(case())


def test_r3_5_program_from_speaker_room_with_unknown_place_refused_before_any_step(tmp_path: Path) -> None:
    """From a room WITH a speaker, a program starting sound in an unknown place ('in the lounge', model passes living room)
    must refuse at once before any step with the sentence that names the rooms."""
    prog_code = (
        'call("office_light", {on = true})\n'
        'sleep(2)\n'
        'call("media", {action = "play", kind = "music", query = "Blue Horizon", room = "living room"})'
    )
    dark_code = 'sleep(2)\ncall("media", {action = "play", kind = "music", query = "Dancing in the Dark", room = "living room"})'

    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", _last_tool_out(msgs))]
        u = _last_user(msgs)
        if "Dancing in the Dark" in u:
            return [_call("run_program", {"code": dark_code})]
        return [_call("run_program", {"code": prog_code})]

    async def case() -> None:
        rig = _GatewayRig(tmp_path, llm, programs={"foreground_s": 1.0})
        try:
            await rig.identify(room="kitchen")
            r1 = await rig.say("in two seconds play Blue Horizon in the lounge", room="kitchen")
            assert STARTED not in r1 and "?" not in r1
            assert "lounge" in r1.lower() and "kitchen" in r1 and "living room" in r1
            assert rig.ha.posts == []  # office_light did NOT run!
            assert rig.brain._background is not None and rig.brain._background._jobs == []

            # Control: "Dancing in the Dark" is a song title, NOT an unknown place -> runs and plays in kitchen!
            r2 = await rig.say("in two seconds play Dancing in the Dark", room="kitchen")
            assert STARTED in r2 and len(rig.brain._background._jobs) == 1
            for _ in range(500):
                if rig.clock.sleeping:
                    break
                await asyncio.sleep(0.005)
            rig.clock.now += 2.0
            for _ in range(500):
                if not rig.brain._background._jobs:
                    break
                await asyncio.sleep(0.005)
            assert len(rig.ha.posts) == 1 and rig.ha.posts[0][1]["entity_id"] == KITCHEN
        finally:
            await rig.close()

    _run(case())


@pytest.mark.parametrize("said", ["in the morning, in two seconds, play Blue Horizon", "in two seconds play Blue Horizon in the background",
                                  "in two seconds play Blue Horizon on the speaker"])
@pytest.mark.parametrize("room", ["kitchen", "living room"])
def test_r4_a_time_of_day_is_no_place(tmp_path: Path, said: str, room: str) -> None:
    """From the kitchen, with the model's own room or another one in the program: it is set, and no "no speaker in the morning"."""
    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", _last_tool_out(msgs))]
        return [_call("run_program", {"code": f'sleep(2)\ncall("media", {{action = "play", kind = "music", query = "Blue Horizon", room = "{room}"}})'})]

    async def case() -> None:
        rig = _GatewayRig(tmp_path, llm, programs={"foreground_s": 1.0})
        try:
            await rig.identify(room="kitchen")
            assert STARTED in await rig.say(said, room="kitchen")
        finally:
            await rig.close()

    _run(case())


def test_r4_the_persons_own_room_in_a_program_is_never_an_unknown_place(tmp_path: Path) -> None:
    def llm(msgs: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(msgs):
            return [("text", _last_tool_out(msgs))]
        return [_call("run_program", {"code": 'sleep(2)\ncall("media", {action = "play", kind = "music", query = "Blue Horizon", room = "kitchen"})'})]

    async def case() -> None:
        rig = _GatewayRig(tmp_path, llm, programs={"foreground_s": 1.0})
        try:
            await rig.identify(room="kitchen")
            assert STARTED in await rig.say("in the holidays, in two seconds, play Blue Horizon", room="kitchen")
        finally:
            await rig.close()

    _run(case())


class _PicksTheGroup(_FakeNoul):
    def choose(self, model: str, state: str, instructions: str, options: dict[str, str]) -> tuple[dict[str, float], None, float]:
        del model, instructions
        said = json.loads(state)["utterance"]
        pick = next((k for k in options if k.startswith("group_")), "none") if said.startswith("listen") else "none"
        return {k: (0.99 if k == pick else 0.001) for k in options}, None, 1.0


@pytest.mark.parametrize(("private", "own_words", "answer"), [
    (False, False, "yes"), (False, True, "yes"), (False, False, "no, the audiobook"), (True, False, "yes"),
])
def test_a_skill_that_only_asks_for_the_room_has_started_nothing(tmp_path: Path, private: bool, own_words: bool, answer: str) -> None:
    """Two skills that overlap; the one that wins plays through the media tool, in a room without a speaker."""
    ran: list[str] = []

    async def case() -> None:
        rig = _GatewayRig(tmp_path, lambda _msgs: [("text", "CHAT")], noul=_PicksTheGroup())
        assert rig.brain._skills is not None
        rig.brain._skills.register(Skill(
            name="tunes", description="Play music", examples=("play {x}", "listen to {x}"),
            read_args=lambda _s: {"action": "play", "query": "Blue Horizon"}, run=None, tool="media",
            speak=lambda r: "Playing it." if own_words else str(r.value), cap=Cap.WEB_EGRESS, egress=True, changes=True,
            allow_private=False, allow_guest=False, allow_child=False, kinds=("song",),
            undo_start=lambda _a, _c, _r: ran.append("undo tunes"),
            consider=lambda _s, _c: Offer("Blue Horizon", OfferReason.IN_PROGRESS, {"action": "play", "query": "Blue Horizon"}, private=private)))
        rig.brain._skills.register(Skill(
            name="spoken", description="Play audiobooks", examples=("play {x}", "listen to {x}"),
            read_args=lambda _s: {}, run=lambda _a, _c: (ran.append("audiobook"), SkillResult(SkillStatus.OK, "Reading Blue Horizon."))[1],
            speak=lambda r: str(r.value), cap=Cap.LOCAL_ANSWER, egress=False, changes=True,
            allow_private=True, allow_guest=False, allow_child=False, kinds=("audiobook",),
            consider=lambda _s, _c: Offer("Blue Horizon", OfferReason.OWN, {})))
        await rig.brain.startup()
        try:
            await rig.identify(ALICE)
            first = await rig.say("listen to Blue Horizon")
            assert "Started" not in first and "Playing" not in first and rig.ha.posts == [] and ran == []
            second = await rig.say(answer, turn_source="followup")
            if private:  # the title is said to nobody: not now, and not by the reply to a "yes"
                assert first == "I can't start the song here. Say which room."
                assert rig.ha.posts == [] and "Blue Horizon" not in second
            elif answer == "yes":
                assert "Shall I play Blue Horizon" in first and "living room" in first
                assert len([1 for path, _ in rig.ha.posts if "play" in path]) == 1
            else:
                assert ran == ["audiobook"] and rig.ha.posts == []  # and nothing was undone: nothing had started
        finally:
            await rig.close()

    _run(case())


@pytest.mark.parametrize("why", ["between_two", None])
def test_what_one_of_two_who_sound_alike_asked_is_not_done_on_a_later_lowered_yes(tmp_path: Path, why: str | None) -> None:
    """Their turns are on the account of every unknown voice: a stranger's yes must not get the rights of who asked."""
    async def case() -> None:
        rig = _GatewayRig(tmp_path, _play_blue_llm)
        try:
            await rig.identify(ALICE, room="office")
            asked = m.SpeakerVoice(how="none" if why else "voice", why=why)
            assert "Shall I play" in await rig.say("play Blue Horizon", acct=ALICE, room="office", turn_source="wake", voice=asked)
            await rig.say("yes", acct=ALICE, room="office", turn_source="followup", privacy_hint="restricted", voice=m.SpeakerVoice(how="none", why="not_alike"))
            assert len(rig.ha.posts) == (0 if why else 1)  # the yes of a voice that was too short to know still counts for who was known
        finally:
            await rig.close()

    _run(case())
