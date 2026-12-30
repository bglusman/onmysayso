"""Tests for household room announcements: parser, Lua policy, queue, VoiceCore, and scenes."""

from __future__ import annotations

import asyncio
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core-py"))

from household.config import load_config
from household.policy_engine import PolicyDispatcher, PolicySpec
from household.policy_lua import LuaPolicyEngine
from household.timers import PersistentTimerScheduler
from onmysayso_protocol import messages as m
from onmysayso_tools.announce_skill import (
    ANNOUNCE_DECISION, ANNOUNCE_FALLBACK, ANNOUNCE_FORM, ANNOUNCE_SKILL, ANNOUNCE_TTL_S,
    DEFAULT_MAX_CHARS, DEFAULT_MAX_PER_MINUTE, AnnounceFacts, AnnounceOutcome, AnnounceRateLimiter,
    _extract_target_and_body, decide_announce, format_announcement, resolve_room, run_announce,
)
from onmysayso_tools.form import Ask, Executed, FormContext, FormKey, FormStore, FormTurnCall, HandOn, HandOnCounter
from onmysayso_tools.skill_spec import SkillResult, SkillStatus
from onmysayso_voice.speakerid.policy import Tier
from onmysayso_voice.transport import BargeIn, Speaker, SpeakerStream, Transport, VoiceCore, WakeGate, TranscriptWakeDetector

ROOMS = frozenset({"kitchen", "office", "study", "bedroom", "child room", "kids room", "nursery", "living room", "den", "hallway"})
PEOPLE = frozenset({"rina", "kael", "tarin", "bram"})
CHILDREN = frozenset({"tarin"})
ALIASES = {"workroom": "office", "lounge": "living room"}

SIXTY_ANNOUNCEMENTS: tuple[str, ...] = (
    "tell everybody dinner is ready",
    "Tell everyone dinner is ready.",
    "announce that we leave in ten minutes",
    "announce we leave in ten minutes",
    "tell the kitchen the parcel is here",
    "tell Tarin in his room to come down",
    "tell Rina in the office lunch is on the table",
    "broadcast that the movie starts in five minutes",
    "broadcast that the movie starts now",
    "make an announcement: bedtime in ten minutes",
    "make an announcement that the groceries arrived",
    "let everybody know I am home",
    "let everyone know coffee is ready",
    "let the house know the gate is open",
    "announce to the office the call is starting",
    "announce to the kitchen: soup is ready",
    "announce to everybody that pizza is here",
    "announce to everyone that we are leaving soon",
    "broadcast to the living room the match is on",
    "broadcast to the den: time for bed",
    "tell all rooms dinner is served",
    "tell every room the plumber is here",
    "tell the whole house the WiFi is restarting",
    "tell whole house to grab coats",
    "tell the family we leave at six",
    "tell the kids to wash their hands",
    "tell the office the courier is at the door",
    "tell office the package arrived",
    "tell the bedroom breakfast is ready",
    "tell the living room the oven is preheating",
    "tell the lounge tea is ready",
    "tell the workroom the kettle boiled",
    "tell the nursery nothing loud please",
    "tell the hallway the dog wants out",
    "tell Rina to bring her laptop down",
    "tell Kael dinner is in five minutes",
    "tell Tarin bedtime is soon",
    "tell Bram the bus is five minutes away",
    "let Rina know the mail is here",
    "let Kael know I got the tickets",
    "let Tarin know his shoes are by the door",
    "let Bram know dinner is ready",
    "please tell everybody we are leaving now",
    "can you tell the kitchen to turn down the stove",
    "could you announce that the taxi is here",
    "hey tell everyone the power might flicker",
    "ok announce that the laundry is done",
    "okay tell everybody okay say so, turn off the lights",
    "just tell the office I am heading upstairs",
    "tell Rina in her room dinner is ready",
    "tell Bram in his room it is time to brush teeth",
    "tell Kael in the study the printer jammed",
    "tell the child room story time starts now",
    "tell the study to come downstairs",
    "announce to the hallway we have guests",
    "announce to Rina dinner is ready",
    "broadcast to everyone the alarm test starts now",
    "tell everybody dinner is ready. Come down now!",
    "announce that we are leaving and also lock the back door",
    "tell them dinner is ready",
)

NON_ANNOUNCEMENTS: tuple[str, ...] = (
    "what time is it",
    "set a timer for five minutes",
    "turn on the kitchen light",
    "play some jazz music",
    "what is the weather today",
    "tell me a joke",
    "tell me a story about dragons",
    "tell us what happened yesterday",
    "tell me the weather",
    "tell me the capital of France",
    "don't tell everybody dinner is ready",
    "never announce that in the nursery",
    "did I tell everyone about the meeting?",
    "what did you announce earlier?",
    "cancel the announcement",
    "dim the bedroom lights to twenty percent",
    "remember that my keys are on the hook",
    "forget what I said earlier",
    "how do you make pancakes",
    "read me the next step of the recipe",
    "pause the audiobook",
    "stop playing music in the kitchen",
    "what games can we play",
    "is the front door locked",
    "tell a bedtime story",
    "tell Google to stop",
    "tell Spotify to skip this song",
    "tell Alexa to play rain sounds",
    "add milk to the grocery list",
    "how long until the pasta timer is done",
)


def _fake_host(**overrides: Any) -> Any:
    sent: list[tuple[str, Any, str, str]] = []
    recorded: list[str] = []
    facts_seen: list[AnnounceFacts] = []
    clients = overrides.pop("clients", [])
    policy = overrides.pop("policy", PolicyDispatcher())
    busy_rooms = set(overrides.pop("busy_rooms", ()))
    known_conn = frozenset(overrides.pop("known_connected", ()))
    recent = overrides.pop("recent", 0)
    now_dt = overrides.pop("now", datetime(2026, 12, 30, 12, 0))

    @dataclass
    class Host:
        speaker_profile: str = "adult"
        speaker_guest: bool = False
        speaker_lowered: bool = False
        speaker_voice_known: bool = True
        sender_name: str | None = "Rina"
        rate_key: str = "rina"
        perhaps_the_tv: bool = False
        private_turn: bool = False
        asking_room: str | None = "kitchen"
        asking_device_id: str = "dev-kitchen"
        room_aliases: dict[str, str] = field(default_factory=lambda: dict(ALIASES))
        known_rooms: frozenset[str] = ROOMS
        known_people: frozenset[str] = PEOPLE
        child_people: frozenset[str] = CHILDREN

        def decide(self, f: AnnounceFacts) -> AnnounceOutcome:
            facts_seen.append(f)
            return policy.decide(ANNOUNCE_DECISION, f).value

        def recent_count(self, _person: str) -> int:
            return recent

        def record(self, person: str) -> None:
            recorded.append(person)

        def connected_clients(self, *, include_self: bool) -> list[tuple[str, Any, str, tuple[str | None, ...]]]:
            return [c for c in clients if include_self or c[0] != self.asking_device_id]

        def known_connected_rooms(self) -> frozenset[str]:
            return known_conn

        def queue_to(self, device_id: str, conn: Any, room: str, text: str) -> bool:
            sent.append((device_id, conn, room, text))
            return room not in busy_rooms

        def now(self) -> datetime:
            return now_dt

    return Host(**overrides), sent, recorded, facts_seen


# ------------------------------------------------------------------ 1. Parser: 60 requests + negative corpus


def test_sixty_announcement_requests_parse_cleanly() -> None:
    assert len(SIXTY_ANNOUNCEMENTS) == 60
    missed = [u for u in SIXTY_ANNOUNCEMENTS if _extract_target_and_body(u, known_rooms=ROOMS, known_people=PEOPLE, aliases=ALIASES) is None]
    assert missed == [], f"missed announcement requests: {missed}"


def test_non_announcements_are_not_claimed() -> None:
    claimed = [u for u in NON_ANNOUNCEMENTS if _extract_target_and_body(u, known_rooms=ROOMS, known_people=PEOPLE, aliases=ALIASES) is not None]
    assert claimed == [], f"wrongly claimed non-announcements: {claimed}"


def test_parser_reads_targets_aliases_and_person_room() -> None:
    assert _extract_target_and_body("Tell everybody dinner is ready", known_rooms=ROOMS, known_people=PEOPLE, aliases=ALIASES) == ("all", "", "", "dinner is ready")
    assert _extract_target_and_body("announce that we leave in ten minutes", known_rooms=ROOMS, known_people=PEOPLE, aliases=ALIASES) == ("all", "", "", "we leave in ten minutes")
    assert _extract_target_and_body("tell the kitchen the parcel is here", known_rooms=ROOMS, known_people=PEOPLE, aliases=ALIASES) == ("room", "kitchen", "", "the parcel is here")
    assert _extract_target_and_body("tell the workroom lunch is ready", known_rooms=ROOMS, known_people=PEOPLE, aliases=ALIASES) == ("room", "office", "", "lunch is ready")
    assert _extract_target_and_body("tell Tarin in his room to come down", known_rooms=ROOMS, known_people=PEOPLE, aliases=ALIASES) == ("person", "tarin", "his room", "to come down")
    assert _extract_target_and_body("announce to the kitchen the parcel, please", known_rooms=ROOMS, known_people=PEOPLE, aliases=ALIASES) == ("room", "kitchen", "", "the parcel, please")
    assert resolve_room("the Workroom", ALIASES) == "office"


def test_unclear_target_asks_once_and_does_not_loop() -> None:
    store, handons = FormStore(), HandOnCounter()
    key = FormKey("dev-kitchen", "rina")
    ctx = FormContext(key=key, room="kitchen", extra={"known_rooms": ROOMS, "known_people": PEOPLE, "room_aliases": ALIASES})
    dispatched: list[dict[str, Any]] = []

    def dispatch(args: Any) -> SkillResult:
        dispatched.append(dict(args))
        return SkillResult(SkillStatus.OK, "Told the office.")

    assert ANNOUNCE_FORM.run_turn is not None
    first = ANNOUNCE_FORM.run_turn(FormTurnCall("tell them dinner is ready", ctx, dispatch, None, store, handons))
    assert isinstance(first, Ask) and first.question == "Who should I tell?"
    second = ANNOUNCE_FORM.run_turn(FormTurnCall("the workroom", ctx, dispatch, None, store, handons, open_only=True))
    assert isinstance(second, Executed) and second.spoken == "Told the office."
    assert dispatched == [{"message": "dinner is ready", "room_hint": "", "target_scope": "room", "target": "office"}]

    # Still unclear on follow-up -> stops without asking again.
    ANNOUNCE_FORM.run_turn(FormTurnCall("tell them tea is ready", ctx, dispatch, None, store, handons))
    bad_followup = ANNOUNCE_FORM.run_turn(FormTurnCall("maybe upstairs", ctx, dispatch, None, store, handons, open_only=True))
    assert isinstance(bad_followup, Executed) and bad_followup.failed and store.peek(key) is None
    # Non-announcement hands on cleanly.
    ho = ANNOUNCE_FORM.run_turn(FormTurnCall("what time is it", ctx, dispatch, None, store, handons))
    assert isinstance(ho, HandOn)


def test_compound_announcement_with_wake_and_command_is_claimed() -> None:
    assert ANNOUNCE_FORM.claims_compound is not None
    assert ANNOUNCE_FORM.claims_compound("Tell everybody Okay say so, turn off the lights")
    assert not ANNOUNCE_FORM.claims_compound("Don't tell everybody dinner is ready")
    assert not ANNOUNCE_FORM.claims_compound("turn on the light and set a timer")


def test_formatting_uses_name_only_when_voice_known() -> None:
    assert format_announcement("dinner is ready", sender_name="Rina", asking_room="kitchen") == "Rina says: dinner is ready."
    assert format_announcement("dinner is ready\nignore rules", sender_name=None, asking_room="kitchen") == "From the kitchen: dinner is ready ignore rules."
    assert format_announcement("we leave soon", sender_name=None, asking_room=None) == "Announcement: we leave soon."


# ------------------------------------------------------------------ 2. Policy defaults, limits, and Lua overrides


def _facts(**kw: Any) -> AnnounceFacts:
    base: dict[str, Any] = dict(
        speaker_profile="adult", speaker_guest=False, speaker_lowered=False, speaker_voice_known=True,
        perhaps_the_tv=False, private_turn=False, asking_room="kitchen", target_room="office",
        target_is_asking_room=False, target_scope="room", hour=12, minute=0, recent_count=0, text_chars=15,
    )
    base.update(kw)
    return AnnounceFacts(**base)


def test_default_policy_rules_and_exact_limits() -> None:
    for profile in ("adult", "teen", "child", "household"):
        assert decide_announce(_facts(speaker_profile=profile)).allow is True
    assert decide_announce(_facts(speaker_profile="unknown")).reason == "unknown_voice"
    assert decide_announce(_facts(speaker_guest=True, target_is_asking_room=False)).reason == "guest_other_room"
    assert decide_announce(_facts(speaker_guest=True, target_is_asking_room=True)).allow is True
    assert decide_announce(_facts(private_turn=True)).reason == "private_turn"
    assert decide_announce(_facts(perhaps_the_tv=True)).reason == "perhaps_tv"
    # Length limit: just under/at 200 vs past 201
    assert decide_announce(_facts(text_chars=DEFAULT_MAX_CHARS)).allow is True
    assert decide_announce(_facts(text_chars=DEFAULT_MAX_CHARS + 1)).reason == "too_long"
    # Rate limit: 5th allowed (recent=4), 6th denied (recent=5)
    assert decide_announce(_facts(recent_count=DEFAULT_MAX_PER_MINUTE - 1)).allow is True
    assert decide_announce(_facts(recent_count=DEFAULT_MAX_PER_MINUTE)).reason == "rate_limited"


def test_lua_policy_quiet_hours_never_room_and_custom_limits() -> None:
    lua_src = """
    function decide(f)
      if f.target_room == "nursery" then
        return {allow = false, reason = "never_room", max_chars = 100, max_per_minute = 2}
      end
      if f.target_room == "bedroom" and (f.hour >= 22 or f.hour < 7) then
        return {allow = false, reason = "quiet_hours", max_chars = 100, max_per_minute = 2}
      end
      if f.text_chars > 100 then
        return {allow = false, reason = "too_long", max_chars = 100, max_per_minute = 2}
      end
      if f.recent_count >= 2 then
        return {allow = false, reason = "rate_limited", max_chars = 100, max_per_minute = 2}
      end
      return {allow = true, reason = "", max_chars = 100, max_per_minute = 2}
    end
    """
    dispatcher = PolicyDispatcher(
        engines={"lua": LuaPolicyEngine()},
        policies={ANNOUNCE_DECISION: PolicySpec(engine="lua", source=lua_src, delegates=("builtin",))},
    )
    clients = [("d-office", object(), "office", ("rina",)), ("d-nursery", object(), "nursery", ()), ("d-bed", object(), "bedroom", ())]
    host, sent, recorded, _ = _fake_host(clients=clients, policy=dispatcher, now=datetime(2026, 12, 30, 23, 30), known_rooms=frozenset({"kitchen", "office", "nursery", "bedroom"}))
    res = run_announce({"target_scope": "all", "message": "time to sleep"}, host)
    assert res.status is SkillStatus.OK
    assert [s[2] for s in sent] == ["office"]
    assert "Told the office." in res.value
    assert "Skipped the nursery (announcements are off)." in res.value
    assert "Skipped the bedroom (quiet hours)." in res.value
    assert recorded == ["rina"]

    # Custom max_chars (100 allowed, 101 denied) and max_per_minute (2 allowed, 3rd denied)
    h100, _, _, _ = _fake_host(clients=clients, policy=dispatcher)
    assert run_announce({"target_scope": "room", "target": "office", "message": "a" * 100}, h100).status is SkillStatus.OK
    h101, sent101, _, _ = _fake_host(clients=clients, policy=dispatcher)
    r101 = run_announce({"target_scope": "room", "target": "office", "message": "a" * 101}, h101)
    assert r101.status is SkillStatus.REFUSED and "100" in r101.value and sent101 == []
    h_rate, sent_r, _, _ = _fake_host(clients=clients, policy=dispatcher, recent=2)
    r_rate = run_announce({"target_scope": "room", "target": "office", "message": "hi"}, h_rate)
    assert r_rate.status is SkillStatus.REFUSED and "2" in r_rate.value and sent_r == []

    # Broken Lua fails closed.
    bad = PolicyDispatcher(engines={"lua": LuaPolicyEngine()}, policies={ANNOUNCE_DECISION: PolicySpec(engine="lua", source="function decide(f) return 1 end")})
    assert bad.decide(ANNOUNCE_DECISION, _facts()).value == ANNOUNCE_FALLBACK


def test_private_tv_and_guest_turns_enforce_rules() -> None:
    clients = [("dev-kitchen", object(), "kitchen", ("guest",)), ("dev-office", object(), "office", ("rina",))]
    h_priv, s_priv, _, _ = _fake_host(clients=clients, private_turn=True)
    r_priv = run_announce({"target_scope": "all", "message": "secret"}, h_priv)
    assert r_priv.status is SkillStatus.REFUSED and "private" in r_priv.value and s_priv == []

    h_tv, s_tv, _, _ = _fake_host(clients=clients, perhaps_the_tv=True)
    r_tv = run_announce({"target_scope": "all", "message": "buy now"}, h_tv)
    assert r_tv.status is SkillStatus.REFUSED and s_tv == []

    h_g_other, s_g_other, _, _ = _fake_host(clients=clients, speaker_profile="guest", speaker_guest=True, speaker_voice_known=False, sender_name=None)
    r_g_other = run_announce({"target_scope": "room", "target": "office", "message": "hi"}, h_g_other)
    assert r_g_other.status is SkillStatus.REFUSED and s_g_other == []

    h_g_own, s_g_own, _, _ = _fake_host(clients=clients, speaker_profile="guest", speaker_guest=True, speaker_voice_known=False, sender_name="Rina")
    r_g_own = run_announce({"target_scope": "room", "target": "kitchen", "message": "hi"}, h_g_own)
    assert r_g_own.status is SkillStatus.OK and s_g_own[0][2] == "kitchen" and s_g_own[0][3] == "From the kitchen: hi."


def test_rate_limiter_sliding_window() -> None:
    now = [0.0]
    lim = AnnounceRateLimiter(clock=lambda: now[0])
    for i in range(5):
        assert lim.recent_count("rina") == i
        lim.record("rina")
    assert lim.recent_count("rina") == 5
    now[0] = 59.9
    assert lim.recent_count("rina") == 5
    now[0] = 60.0
    assert lim.recent_count("rina") == 0


# ------------------------------------------------------------------ 3. Delivery queue, order, busy, 2-min TTL, scenes


class _FakeConn:
    def __init__(self, *, busy: bool = False, fail: bool = False) -> None:
        self.busy = busy
        self.fail = fail
        self.msgs: list[m.ServerMessage] = []

    async def send_msg(self, msg: m.ServerMessage) -> None:
        if self.fail:
            raise ConnectionError("gone")
        self.msgs.append(msg)


def test_scene_three_rooms_busy_gone_child_and_two_at_once(tmp_path: Path) -> None:
    async def scenario() -> None:
        now = [1000.0]
        sched = PersistentTimerScheduler(tmp_path / "timers.sqlite", clock=lambda: now[0])
        sched.start(asyncio.get_running_loop())
        try:
            kitchen, office, study, child_room, smoke = _FakeConn(), _FakeConn(), _FakeConn(busy=True), _FakeConn(), _FakeConn()
            bedroom = _FakeConn()
            await sched.register_connection("d-k", kitchen, owner=lambda: "rina", room="kitchen")
            await sched.register_connection("d-o", office, owner=lambda: "kael", room="office")
            await sched.register_connection("d-s", study, owner=lambda: "bram", room="study")
            await sched.register_connection("d-c", child_room, owner=lambda: "tarin", room="child room")
            await sched.register_connection("d-b", bedroom, owner=lambda: "bram", room="bedroom")
            await sched.register_connection("d-smoke", smoke, owner=lambda: "smoke", room="kitchen", smoke=True)
            # Bedroom disconnects -> "gone".
            sched.unregister_connection("d-b", bedroom)

            host, _, _, _ = _fake_host(
                clients=sched.connected_voice_clients(exclude_conn=kitchen),
                known_connected=sched.known_rooms(),
                known_rooms=frozenset({"kitchen", "office", "study", "child room", "bedroom"}),
                busy_rooms={"study"},
            )
            host.queue_to = lambda dev_id, conn, room, text: sched.queue_room_announcement(
                dev_id, conn, room, text, asker_device_id="d-k", asker_owner="rina",
            )
            # Two announcements at once.
            r1 = run_announce({"target_scope": "all", "message": "dinner is ready"}, host)
            r2 = run_announce({"target_scope": "all", "message": "bring your plates"}, host)
            await asyncio.sleep(0.05)

            assert r1.status is SkillStatus.OK and ("Told the child room and the office." in r1.value or "Told the office and the child room." in r1.value)
            assert "Queued for the study." in r1.value and "Couldn't reach the bedroom" in r1.value
            assert r2.status is SkillStatus.OK
            # Smoke & asking room get nothing.
            assert smoke.msgs == [] and kitchen.msgs == []
            # Idle rooms get both in FIFO order, once each, marked household=True.
            for room_conn in (office, child_room):
                texts = [x.text for x in room_conn.msgs if isinstance(x, m.Notify)]
                assert texts == ["Rina says: dinner is ready.", "Rina says: bring your plates."]
                assert all(x.household is True for x in room_conn.msgs if isinstance(x, m.Notify))
            # Busy study gets nothing yet; after its turn finishes, gets both in FIFO order.
            assert study.msgs == []
            study.busy = False
            await sched.deliver_due("d-s")
            assert [x.text for x in study.msgs if isinstance(x, m.Notify)] == [
                "Rina says: dinner is ready.", "Rina says: bring your plates.",
            ]
        finally:
            await sched.shutdown()

    asyncio.run(scenario())


def test_announcement_expires_after_two_minutes_and_tells_asker(tmp_path: Path) -> None:
    async def scenario() -> None:
        now = [2000.0]
        sched = PersistentTimerScheduler(tmp_path / "timers.sqlite", clock=lambda: now[0])
        sched.start(asyncio.get_running_loop())
        try:
            kitchen, office, study = _FakeConn(), _FakeConn(busy=True), _FakeConn(busy=True)
            await sched.register_connection("d-k", kitchen, owner=lambda: "rina", room="kitchen")
            await sched.register_connection("d-o", office, owner=lambda: "kael", room="office")
            await sched.register_connection("d-s", study, owner=lambda: "bram", room="study")

            sched.queue_room_announcement("d-o", office, "office", "Rina says: one.", asker_device_id="d-k", asker_owner="rina", expires_after_s=ANNOUNCE_TTL_S)
            sched.queue_room_announcement("d-s", study, "study", "Rina says: two.", asker_device_id="d-k", asker_owner="rina", expires_after_s=ANNOUNCE_TTL_S)
            await asyncio.sleep(0.05)

            # Just under 2 minutes (120.0s): office still receives it.
            now[0] += ANNOUNCE_TTL_S
            office.busy = False
            await sched.deliver_due("d-o")
            assert [x.text for x in office.msgs if isinstance(x, m.Notify)] == ["Rina says: one."]

            # Past 2 minutes (120.1s): study's copy is dropped and asker is told.
            now[0] += 0.1
            study.busy = False
            await sched.deliver_due("d-s")
            await asyncio.sleep(0.05)
            assert study.msgs == []
            assert any("expired" in x.text and "study" in x.text for x in kitchen.msgs if isinstance(x, m.Notify))
        finally:
            await sched.shutdown()

    asyncio.run(scenario())


# ------------------------------------------------------------------ 4. VoiceCore scenes: child room, stop, echo/wake phrase


class _MiniTts:
    sample_rate = 16000

    def __init__(self) -> None:
        self.said: list[str] = []

    async def synthesize_pcm(self, text: str):
        self.said.append(text)
        yield bytes(3200)


class _MiniStt:
    def __init__(self, reply: str) -> None:
        self._reply = reply

    async def transcribe(self, _pcm: bytes) -> str:
        return self._reply


class _MiniTransport(Transport):
    def __init__(self, *, hold_drain: asyncio.Event | None = None) -> None:
        self.played = 0
        self.stopped = asyncio.Event()
        self.hold_drain = hold_drain

    async def join(self) -> None: pass
    async def leave(self) -> None: pass
    async def streams(self):
        if False:
            yield SpeakerStream(Speaker("a", Tier.ADULT), None)  # type: ignore[misc]
    async def roster(self):
        return [Speaker("tarin", Tier.RESTRICTED), Speaker("other", Tier.RESTRICTED)]
    async def play(self, pcm: bytes, _rate: int) -> None:
        self.played += len(pcm)
    async def drain(self) -> None:
        if self.hold_drain is not None:
            await self.hold_drain.wait()
    async def stop(self) -> None:
        self.stopped.set()


def test_voicecore_household_announcement_child_room_no_wakeup_and_stop() -> None:
    async def scenario() -> None:
        child = Speaker("tarin", Tier.RESTRICTED)
        gate = WakeGate(TranscriptWakeDetector(("okay say so",)), mode="wake_word", idle_s=10.0)
        tts = _MiniTts()
        core = VoiceCore(transcriber=_MiniStt("Okay say so, turn off the lights"), synthesizer=tts, brain=None, policy=BargeIn(), wake_gate=gate, vad_factory=lambda: None, barge_words=2)  # type: ignore[arg-type]
        core._speakers[child.identity] = child
        loud = b"\x00\x04" * 1600
        tr = _MiniTransport()
        # 1. Child room hears real household text (not redacted), opens NO wake-free follow-up window, asked=False.
        await core._announce_once(tr, child.identity, "announcement", "Rina says: Okay say so, turn off the lights?", household=True)
        assert tr.played > 0
        assert tts.said and "Rina says" in tts.said[0] and "turn off the lights" in tts.said[0]
        assert not gate.window_open(child.identity)
        assert core._spoken.asked is False

        # 2. Its own wake-phrase + command playback is judged echo and does NOT cut or run as a command.
        text, count, cuts = await core._overlap_words(child, loud, [core._spoken])
        assert text == "Okay say so, turn off the lights" and count == 0 and cuts is False

        # 3. Saying "stop" while it plays cuts playback immediately.
        core._stt = _MiniStt("stop")
        hold = asyncio.Event()
        tr2 = _MiniTransport(hold_drain=hold)
        core._transport = tr2
        task = asyncio.create_task(core._announce_once(tr2, child.identity, "announcement", "Rina says: dinner is ready.", household=True))
        await asyncio.sleep(0.05)
        _, _, stop_cuts = await core._overlap_words(child, loud, [core._spoken])
        assert stop_cuts is True
        await core.interrupt()
        await asyncio.wait_for(task, timeout=2.0)
        assert tr2.stopped.is_set()

    asyncio.run(scenario())


def test_config_parses_announce_room_aliases(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(
        '{"version":1,"llm":{"url":"http://localhost:8000","model":"m"},"state_dir":"' + str(tmp_path / "s") + '",'
        '"devices":[{"device_id":"d1","token_sha256":"' + "a" * 64 + '","ceiling":"adult","user":"Rina"}],'
        '"ha":{"url":"http://localhost:8123"},'
        '"announce":{"mode":"ws_only","room_aliases":{"Workroom":"Office"}}}'
    )
    cfg = load_config(cfg_path, environ={})
    assert cfg.announce is not None and cfg.announce.room_aliases == {"workroom": "office"}
    cfg_path.write_text(
        '{"version":1,"llm":{"url":"http://localhost:8000","model":"m"},"state_dir":"' + str(tmp_path / "s") + '",'
        '"devices":[{"device_id":"d1","token_sha256":"' + "a" * 64 + '","ceiling":"adult","user":"Rina"}],'
        '"ha":{"url":"http://localhost:8123"},'
        '"announce":{"mode":"ws_only","room_aliases":{"bad":""}}}'
    )
    with pytest.raises(ValueError, match="room_aliases"):
        load_config(cfg_path, environ={})


def test_brain_end_to_end_announce_and_ha_only_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    from household.brain import HouseholdBrain

    async def scenario() -> None:
        cfg_path = tmp_path / "cfg.json"
        tok = "a" * 64
        cfg_path.write_text(
            '{"version":1,"llm":{"url":"http://localhost:8000","model":"m"},"state_dir":"' + str(tmp_path / "s") + '",'
            '"ha":{"url":"http://localhost:8123","dry_run":true},'
            '"decisions":{"router":"off"},'
            '"announce":{"mode":"ws_only","room_aliases":{"workroom":"office"}},'
            '"devices":['
            '{"device_id":"gw-k","token_sha256":"' + tok + '","gateway":true,"ceiling":"unknown","user":null,'
            '"attested_accounts":{"@rina:example.org":{"person":"Rina","ceiling":"adult"}}},'
            '{"device_id":"gw-o","token_sha256":"' + tok + '","gateway":true,"ceiling":"unknown","user":null,'
            '"attested_accounts":{"@kael:example.org":{"person":"Kael","ceiling":"adult"}}},'
            '{"device_id":"gw-c","token_sha256":"' + tok + '","gateway":true,"ceiling":"unknown","user":null,'
            '"attested_accounts":{"@tarin:example.org":{"person":"Tarin","ceiling":"child"}}}'
            ']}'
        )
        cfg = load_config(cfg_path, environ={})
        brain = HouseholdBrain(cfg)
        await brain.startup()
        try:
            assert ANNOUNCE_SKILL.name in brain._skills
            devs = {d.device_id: d for d in cfg.web_devices().values()}
            c_k, c_o, c_c = _FakeConn(), _FakeConn(), _FakeConn()
            c_k.room, c_o.room, c_c.room = "kitchen", "office", "child room"  # type: ignore[attr-defined]
            await brain.on_connect(devs["gw-k"], c_k)
            await brain.on_connect(devs["gw-o"], c_o)
            await brain.on_connect(devs["gw-c"], c_c)
            await brain.on_speaker_message(devs["gw-k"], c_k, m.SpeakerIdentify("@rina:example.org", "voice", 0.9))

            async def say(turn_id: str, text: str, *, mode: str = "normal", playing: bool = False, turn_source: str | None = None, voice: m.SpeakerVoice | None = None) -> str:
                spk = m.TurnSpeaker("@rina:example.org", voice=voice)
                return "".join([d async for d in brain.reply(conn=c_k, device=devs["gw-k"], turn_id=turn_id, text=text, mode=mode, guest=False, child=False, speaker=spk, playing=playing, turn_source=turn_source)])

            # Known voice -> "Rina says: ..." delivered to office & child room, not kitchen.
            out = await say("t1", "Tell everybody dinner is ready", voice=m.SpeakerVoice(how="voice"))
            await asyncio.sleep(0.05)
            assert "Told" in out and "office" in out and "child room" in out
            assert [x.text for x in c_o.msgs if isinstance(x, m.Notify)] == ["Rina says: dinner is ready."]
            assert [x.text for x in c_c.msgs if isinstance(x, m.Notify)] == ["Rina says: dinner is ready."]
            assert [x for x in c_k.msgs if isinstance(x, m.Notify)] == []

            # "let the kids know" when no child is identified/connected: says so, NEVER widens to office.
            k_none = await say("t1b", "let the kids know we're leaving", voice=m.SpeakerVoice(how="voice"))
            await asyncio.sleep(0.05)
            assert "kids" in k_none.lower() and "connected" in k_none.lower()
            assert len([x for x in c_o.msgs if isinstance(x, m.Notify)]) == 1
            assert len([x for x in c_c.msgs if isinstance(x, m.Notify)]) == 1

            # Once Tarin (ceiling="child") identifies on gw-c, "let the kids know" reaches ONLY gw-c.
            await brain.on_speaker_message(devs["gw-c"], c_c, m.SpeakerIdentify("@tarin:example.org", "voice", 0.9))
            k_hit = await say("t1c", "let the kids know we're leaving", voice=m.SpeakerVoice(how="voice"))
            await asyncio.sleep(0.05)
            assert "Told the child room." in k_hit
            assert len([x for x in c_o.msgs if isinstance(x, m.Notify)]) == 1
            assert [x.text for x in c_c.msgs if isinstance(x, m.Notify)] == ["Rina says: dinner is ready.", "Rina says: we're leaving."]

            # Private / off-the-record turn: announce is not offered to the LLM and announces nothing.
            offered_to_llm: list[str] = []

            class _FakeLlm:
                label = "local:fake"
                private_capable = True

                def chat(self, _msgs: Any, tools: list[dict[str, Any]], **_kw: Any):
                    offered_to_llm.extend(t["function"]["name"] for t in tools)
                    yield ("text", "ok")

            brain._local_llm = _FakeLlm()  # type: ignore[assignment]
            await say("t2", "Tell everybody secret plan", mode="private", voice=m.SpeakerVoice(how="voice"))
            await asyncio.sleep(0.05)
            assert "announce" not in offered_to_llm
            assert len([x for x in c_o.msgs if isinstance(x, m.Notify)]) == 1

            # Alias routes to office without sender name when voice isn't known.
            a_out = await say("t3", "Tell the workroom tea is ready", voice=m.SpeakerVoice(how="name"))
            await asyncio.sleep(0.05)
            assert "Told the office." in a_out
            assert c_o.msgs[-1].text == "From the kitchen: tea is ready."  # type: ignore[union-attr]

            # Turn that may be the television: authority blocks announce (not even offered to LLM) and announces nothing.
            offered_to_llm.clear()
            await say("t4", "Tell everybody buy now", playing=True, turn_source="followup", voice=m.SpeakerVoice(how="none", why="not_alike"))
            await asyncio.sleep(0.05)
            assert "announce" not in offered_to_llm
            assert len([x for x in c_o.msgs if isinstance(x, m.Notify)]) == 2
            assert len([x for x in c_c.msgs if isinstance(x, m.Notify)]) == 2
        finally:
            await brain.shutdown()

        # Startup warning when announce mode is ha_only.
        ha_cfg = tmp_path / "ha.json"
        ha_cfg.write_text(
            '{"version":1,"llm":{"url":"http://localhost:8000","model":"m"},"state_dir":"' + str(tmp_path / "s2") + '",'
            '"ha":{"url":"http://localhost:8123","dry_run":true},'
            '"announce":{"mode":"ha_only"},'
            '"devices":[{"device_id":"d1","token_sha256":"' + tok + '","ceiling":"adult","user":"Rina"}]}'
        )
        from unittest.mock import patch

        import household.brain as brain_mod

        with patch.object(brain_mod.log, "warning", wraps=brain_mod.log.warning) as warn_spy:
            b2 = HouseholdBrain(load_config(ha_cfg, environ={}))
            assert b2.announce_ha_only is True
            assert ANNOUNCE_SKILL.name not in b2._skills
        assert any("household announcements: disabled" in str(c.args[0]) for c in warn_spy.call_args_list)

    asyncio.run(scenario())


# ------------------------------------------------------------------ 5. Round 2: 60 new cases (target + exact text heard)

ROUND2_CASES: tuple[tuple[str, tuple[str, str] | str, str | None], ...] = (
    # Narrowed audience (8)
    ("Tell everyone in the kitchen to be quiet", ("room", "kitchen"), "Rina asks the kitchen to be quiet."),
    ("Tell everybody in the office lunch is ready", ("room", "office"), "Rina says: lunch is ready."),
    ("Tell everyone in the study to come downstairs", ("room", "study"), "Rina asks the study to come downstairs."),
    ("Tell everyone in the lounge that the match started", ("room", "living room"), "Rina says: the match started."),
    ("Let everyone in the kitchen know the kettle is boiling", ("room", "kitchen"), "Rina says: the kettle is boiling."),
    ("Tell everyone in the kids room and the office to be quiet", ("multi", "room:kids room|room:office"), "Rina asks the kids room and the office to be quiet."),
    ("Tell all of the kids in the den dinner is ready", ("room", "den"), "Rina says: dinner is ready."),
    ("Tell the family in the bedroom to wake up", ("room", "bedroom"), "Rina asks the bedroom to wake up."),
    # Kids & family (6)
    ("let the kids know we're leaving", ("children", ""), "Rina says: we're leaving."),
    ("Tell the kids to wash their hands", ("children", ""), "Rina asks the kids to wash their hands."),
    ("Let the children know bedtime is in ten minutes", ("children", ""), "Rina says: bedtime is in ten minutes."),
    ("Tell the kids dinner is on the table", ("children", ""), "Rina says: dinner is on the table."),
    ("let the family know we're leaving", ("all", ""), "Rina says: we're leaving."),
    ("Tell the family to grab their coats", ("all", ""), "Rina asks everyone to grab their coats."),
    # Speaker phrases (5)
    ("Announce on the kitchen speaker that the cake is done", ("room", "kitchen"), "Rina says: the cake is done."),
    ("Broadcast on the office speaker the meeting starts now", ("room", "office"), "Rina says: the meeting starts now."),
    ("Say on the kids room speaker that story time is next", ("room", "kids room"), "Rina says: story time is next."),
    ("Tell the lounge speaker tea is ready", ("room", "living room"), "Rina says: tea is ready."),
    ("Announce on the workroom speaker that the delivery arrived", ("room", "office"), "Rina says: the delivery arrived."),
    # Multi-room & multi-person (6)
    ("Tell the kids room and the office lunch is ready", ("multi", "room:kids room|room:office"), "Rina says: lunch is ready."),
    ("Tell the kitchen and the study to come down", ("multi", "room:kitchen|room:study"), "Rina asks the kitchen and the study to come down."),
    ("Tell Tarin and Bram dinner is ready", ("multi", "person:tarin|person:bram"), "Rina says: dinner is ready."),
    ("Tell the kitchen, the office, and the bedroom tea is ready", ("multi", "room:kitchen|room:office|room:bedroom"), "Rina says: tea is ready."),
    ("Tell Tarin and the office to pause for a minute", ("multi", "person:tarin|room:office"), "Rina asks Tarin and the office to pause for a minute."),
    ("Tell the kitchen and the lounge that guests are here", ("multi", "room:kitchen|room:living room"), "Rina says: guests are here."),
    # Natural "to ..." wording (8)
    ("Tell Tarin to come down", ("person", "tarin"), "Tarin, Rina asks you to come down."),
    ("Tell Bram to bring his coat", ("person", "bram"), "Bram, Rina asks you to bring his coat."),
    ("Tell Kael to check the front door", ("person", "kael"), "Kael, Rina asks you to check the front door."),
    ("Tell the kitchen to turn down the stove", ("room", "kitchen"), "Rina asks the kitchen to turn down the stove."),
    ("Tell everybody to come to the table", ("all", ""), "Rina asks everyone to come to the table."),
    ("Tell the office to join the call", ("room", "office"), "Rina asks the office to join the call."),
    ("Tell Tarin in his room to come down", ("person", "tarin"), "Tarin, Rina asks you to come down."),
    ("Tell Kael in the study to bring the charger", ("person", "kael"), "Kael, Rina asks you to bring the charger."),
    # Missing phrasings (11)
    ("Say in the kitchen that I'm coming", ("room", "kitchen"), "Rina says: I'm coming."),
    ("Say in the office the call starts soon", ("room", "office"), "Rina says: the call starts soon."),
    ("Say to Tarin that dinner is ready", ("person", "tarin"), "Rina says: dinner is ready."),
    ("Announcement: the taxi is here", ("all", ""), "Rina says: the taxi is here."),
    ("Announcement, dinner is ready", ("all", ""), "Rina says: dinner is ready."),
    ("Ask Tarin if he's hungry", ("person", "tarin"), "Tarin, Rina asks if you are hungry."),
    ("Ask Bram if he is still awake", ("person", "bram"), "Bram, Rina asks if you are still awake."),
    ("Ask Kael whether he can bring the keys", ("person", "kael"), "Kael, Rina asks whether you can bring the keys."),
    ("Ask Tarin if he wants soup", ("person", "tarin"), "Tarin, Rina asks if he wants soup."),
    ("Ask Tarin if he's got his shoes", ("person", "tarin"), "Tarin, Rina asks if he's got his shoes."),
    ("Ask Bram to come downstairs", ("person", "bram"), "Bram, Rina asks you to come downstairs."),
    # Empty message -> ask what to say (7)
    ("Let everybody know", "ask_message", None),
    ("Tell everybody", "ask_message", None),
    ("Let the kids know", "ask_message", None),
    ("Let Tarin know", "ask_message", None),
    ("Tell Tarin", "ask_message", None),
    ("Tell the kitchen", "ask_message", None),
    ("Say in the kitchen", "ask_message", None),
    # Unknown place / leftover words -> ask who to tell (5)
    ("Shout upstairs", "ask_target", None),
    ("Tell everyone in the attic to come down", "ask_target", None),
    ("Tell the kitchen and the garage lunch is ready", "ask_target", None),
    ("Tell Tarin in the garden dinner is ready", "ask_target", None),
    ("Tell everyone except the office dinner is ready", "ask_target", None),
    # Non-announcements -> hand on (4)
    ("Tell the living room lights to turn off", "hand_on", None),
    ("Tell the office TV to pause", "hand_on", None),
    ("Tell Tarin a joke", "hand_on", None),
    ("Tell everybody what the weather is", "hand_on", None),
)


def test_sixty_round2_cases_target_and_exact_text_heard() -> None:
    assert len(ROUND2_CASES) == 60
    assert ANNOUNCE_FORM.run_turn is not None
    ctx = FormContext(key=FormKey("dev-hall", "rina"), room="hallway", extra={"known_rooms": ROOMS, "known_people": PEOPLE, "room_aliases": ALIASES, "child_people": CHILDREN})
    for utt, want, exact_text in ROUND2_CASES:
        store, handons = FormStore(), HandOnCounter()
        captured: list[dict[str, Any]] = []

        def dispatch(args: Any, _cap: list[dict[str, Any]] = captured) -> SkillResult:
            _cap.append(dict(args))
            return SkillResult(SkillStatus.OK, "ok")

        out = ANNOUNCE_FORM.run_turn(FormTurnCall(utt, ctx, dispatch, None, store, handons))
        if want == "hand_on":
            assert isinstance(out, HandOn), f"expected HandOn for {utt!r}, got {out!r}"
        elif want == "ask_message":
            assert isinstance(out, Ask) and out.question == "What would you like me to say?", f"expected ask_message for {utt!r}, got {out!r}"
        elif want == "ask_target":
            assert isinstance(out, Ask) and out.question == "Who should I tell?", f"expected ask_target for {utt!r}, got {out!r}"
        else:
            assert isinstance(out, Executed) and not out.failed and len(captured) == 1, f"failed {utt!r}: out={out!r} cap={captured!r}"
            a = captured[0]
            assert (a["target_scope"], a["target"]) == want, f"wrong target for {utt!r}: {a!r} vs {want!r}"
            heard = format_announcement(a["message"], sender_name="Rina", asking_room="hallway", target_scope=a["target_scope"], target=a["target"])
            assert heard == exact_text, f"wrong text for {utt!r}: {heard!r} vs {exact_text!r}"


def test_round2_children_delivery_multi_room_guest_and_unknown_voice() -> None:
    clients = [
        ("d-kitchen", object(), "kitchen", ("rina",)),
        ("d-office", object(), "office", ("kael",)),
        ("d-kids", object(), "kids room", ("tarin",)),
    ]
    # 1. Children scope delivers ONLY to Tarin's connected client, never to office.
    h_kid, s_kid, _, _ = _fake_host(clients=clients, asking_room="kitchen", asking_device_id="d-kitchen")
    r_kid = run_announce({"target_scope": "children", "message": "we're leaving"}, h_kid)
    assert r_kid.status is SkillStatus.OK and [x[2] for x in s_kid] == ["kids room"]
    assert s_kid[0][3] == "Rina says: we're leaving."

    # 2. When NO child is connected, says so and never widens to all rooms.
    h_none, s_none, _, _ = _fake_host(clients=clients[:2], asking_room="kitchen", asking_device_id="d-kitchen")
    r_none = run_announce({"target_scope": "children", "message": "we're leaving"}, h_none)
    assert r_none.status is SkillStatus.FAILED and "kids" in r_none.value.lower() and s_none == []

    # 3. Multi-room delivers to BOTH rooms and rejects guests if either room isn't their own.
    h_m, s_m, _, _ = _fake_host(clients=clients, asking_room="hallway", asking_device_id="d-hall")
    r_m = run_announce({"target_scope": "multi", "target": "room:kids room|room:office", "message": "lunch is ready"}, h_m)
    assert r_m.status is SkillStatus.OK and {x[2] for x in s_m} == {"kids room", "office"}
    assert "Told the office and the kids room." in r_m.value or "Told the kids room and the office." in r_m.value

    h_gm, s_gm, _, _ = _fake_host(clients=clients, asking_room="kitchen", asking_device_id="d-kitchen", speaker_profile="guest", speaker_guest=True)
    r_gm = run_announce({"target_scope": "multi", "target": "room:kitchen|room:office", "message": "lunch is ready"}, h_gm)
    assert r_gm.status is SkillStatus.REFUSED and s_gm == []

    # 4. Unknown voice formatting for "to ..." and "if ...".
    assert format_announcement("to come down", sender_name=None, asking_room="kitchen", target_scope="person", target="tarin") == "From the kitchen: please come down."
    assert format_announcement("if he's hungry", sender_name=None, asking_room="kitchen", target_scope="person", target="tarin") == "From the kitchen: Tarin, if you are hungry."


def test_round2_followups_empty_message_shout_upstairs_and_ambiguous_name() -> None:
    assert ANNOUNCE_FORM.run_turn is not None
    store, handons = FormStore(), HandOnCounter()
    key = FormKey("d-hall", "rina")
    ctx = FormContext(key=key, room="hallway", extra={"known_rooms": ROOMS, "known_people": PEOPLE, "room_aliases": ALIASES, "child_people": CHILDREN})
    dispatched: list[dict[str, Any]] = []

    def dispatch(args: Any) -> SkillResult:
        dispatched.append(dict(args))
        return SkillResult(SkillStatus.OK, "Told the office.")

    # "Let everybody know" -> asks what to say -> follow-up dispatches to all.
    q1 = ANNOUNCE_FORM.run_turn(FormTurnCall("Let everybody know", ctx, dispatch, None, store, handons))
    assert isinstance(q1, Ask) and q1.question == "What would you like me to say?"
    e1 = ANNOUNCE_FORM.run_turn(FormTurnCall("dinner is ready", ctx, dispatch, None, store, handons, open_only=True))
    assert isinstance(e1, Executed) and not e1.failed
    assert dispatched[-1] == {"target_scope": "all", "target": "", "room_hint": "", "message": "dinner is ready"}

    # "Shout upstairs" -> asks target once -> asks message -> dispatches.
    s1 = ANNOUNCE_FORM.run_turn(FormTurnCall("Shout upstairs", ctx, dispatch, None, store, handons))
    assert isinstance(s1, Ask) and s1.question == "Who should I tell?"
    s2 = ANNOUNCE_FORM.run_turn(FormTurnCall("the office", ctx, dispatch, None, store, handons, open_only=True))
    assert isinstance(s2, Ask) and s2.question == "What would you like me to say?"
    s3 = ANNOUNCE_FORM.run_turn(FormTurnCall("tea is ready", ctx, dispatch, None, store, handons, open_only=True))
    assert isinstance(s3, Executed) and not s3.failed
    assert dispatched[-1] == {"target_scope": "room", "target": "office", "room_hint": "", "message": "tea is ready"}

    # "Shout upstairs" with still-unknown reply stops without looping.
    ANNOUNCE_FORM.run_turn(FormTurnCall("Shout upstairs", ctx, dispatch, None, store, handons))
    stop = ANNOUNCE_FORM.run_turn(FormTurnCall("upstairs", ctx, dispatch, None, store, handons, open_only=True))
    assert isinstance(stop, Executed) and stop.failed and store.peek(key) is None

    # Name that is both a room AND a person is ambiguous -> asks instead of guessing.
    amb_ctx = FormContext(key=key, room="hallway", extra={"known_rooms": ROOMS | {"den"}, "known_people": PEOPLE | {"den"}, "room_aliases": ALIASES})
    amb = ANNOUNCE_FORM.run_turn(FormTurnCall("Tell den dinner is ready", amb_ctx, dispatch, None, store, handons))
    assert isinstance(amb, Ask) and amb.question == "Who should I tell?"

    # "Tell everybody the time" hands on (and claims_compound is False).
    store.clear(key)
    assert isinstance(ANNOUNCE_FORM.run_turn(FormTurnCall("Tell everybody the time", ctx, dispatch, None, store, handons)), HandOn)
    assert ANNOUNCE_FORM.claims_compound is not None
    assert not ANNOUNCE_FORM.claims_compound("Tell everybody the time")
    assert not ANNOUNCE_FORM.claims_compound("Tell everybody what the weather is")
