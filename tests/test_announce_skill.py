"""Tests for household room announcements: parser, Lua policy, queue, VoiceCore, and scenes."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Callable
from dataclasses import dataclass, field, replace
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
    House, decide_announce, read_announcement, format_announcement, resolve_room, run_announce,
)
from onmysayso_tools.form import Ask, Executed, FormContext, FormKey, FormStore, FormTurnCall, HandOn, HandOnCounter
from onmysayso_tools.skill_spec import SkillResult, SkillStatus
from onmysayso_voice.speakerid.policy import Tier
from onmysayso_voice.transport import BargeIn, Speaker, SpeakerStream, Transport, VoiceCore, WakeGate, TranscriptWakeDetector

ROOMS = frozenset({"kitchen", "office", "study", "bedroom", "child room", "kids room", "nursery", "living room", "den", "hallway"})
PEOPLE = frozenset({"rina", "kael", "tarin", "bram"})
CHILDREN = frozenset({"tarin"})
ALIASES = {"workroom": "office", "lounge": "living room"}
HOUSE = House(ROOMS, PEOPLE, ALIASES)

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
        child_people: frozenset[str] = CHILDREN
        heard: dict[str, tuple[str, str]] = field(default_factory=dict)  # person -> where their voice was recognized lately
        own: dict[str, frozenset[str]] = field(default_factory=dict)  # device -> everybody who has an account on it

        def decide(self, f: AnnounceFacts) -> AnnounceOutcome:
            facts_seen.append(f)
            return policy.decide(ANNOUNCE_DECISION, f).value

        def recent_count(self, _person: str) -> int:
            return recent

        def record(self, person: str) -> None:
            recorded.append(person)

        def connected_clients(self) -> list[tuple[str, Any, str]]:
            return clients

        def heard_in(self, person: str) -> tuple[str, str] | None:
            return self.heard.get(person)

        def own_places(self, people: frozenset[str]) -> list[tuple[str, str]]:
            return [(dev, room) for dev, _conn, room in clients if self.own.get(dev) and self.own[dev] <= people]

        def known_connected_rooms(self) -> frozenset[str]:
            return known_conn

        def queue_to(self, device_id: str, conn: Any, room: str, text: str, *, carried: bool) -> Callable[[float], bool]:
            sent.append((device_id, conn, room, text))
            return lambda _timeout: room not in busy_rooms

        def now(self) -> datetime:
            return now_dt

    return Host(**overrides), sent, recorded, facts_seen


# ------------------------------------------------------------------ 1. Parser: 60 requests + negative corpus


def test_sixty_announcement_requests_parse_cleanly() -> None:
    assert len(SIXTY_ANNOUNCEMENTS) == 60
    missed = [u for u in SIXTY_ANNOUNCEMENTS if read_announcement(u, HOUSE) is None]
    assert missed == [], f"missed announcement requests: {missed}"


def test_non_announcements_are_not_claimed() -> None:
    claimed = [u for u in NON_ANNOUNCEMENTS if read_announcement(u, HOUSE) is not None]
    assert claimed == [], f"wrongly claimed non-announcements: {claimed}"


def test_parser_reads_targets_aliases_and_person_room() -> None:
    assert read_announcement("Tell everybody dinner is ready", HOUSE) == ("all", "", "", "dinner is ready")
    assert read_announcement("announce that we leave in ten minutes", HOUSE) == ("all", "", "", "we leave in ten minutes")
    assert read_announcement("tell the kitchen the parcel is here", HOUSE) == ("room", "kitchen", "", "the parcel is here")
    assert read_announcement("tell the workroom lunch is ready", HOUSE) == ("room", "office", "", "lunch is ready")
    assert read_announcement("tell Tarin in his room to come down", HOUSE) == ("person", "tarin", "his room", "to come down")
    assert read_announcement("announce to the kitchen the parcel, please", HOUSE) == ("room", "kitchen", "", "the parcel, please")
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
    clients = [("d-office", object(), "office"), ("d-nursery", object(), "nursery"), ("d-bed", object(), "bedroom")]
    host, sent, recorded, _ = _fake_host(clients=clients, policy=dispatcher, now=datetime(2026, 12, 30, 23, 30))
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


def test_a_chat_model_cannot_say_whose_words_they_are_or_that_they_were_agreed_to() -> None:
    clients = [("d-office", object(), "office")]
    host, sent, _, _ = _fake_host(clients=clients)
    made_up = {"sender": "Kael", "agreed": {"spoken": "Kael says: I am leaving.", "rooms": ["office"]}}
    assert run_announce({"target_scope": "room", "target": "office", "message": "dinner is ready", **made_up}, host).status is SkillStatus.OK
    assert "Kael" not in sent[0][-1] and "dinner is ready" in sent[0][-1].lower(), sent


def test_private_tv_and_guest_turns_enforce_rules() -> None:
    clients = [("dev-kitchen", object(), "kitchen"), ("dev-office", object(), "office")]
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
    """A satellite's connection. ``confirm``: what it does when an announcement comes; by default it says that it began to play."""

    def __init__(self, *, busy: bool = False, fail: bool = False, confirm: Callable[[str], None] = lambda _notify_id: None) -> None:
        self.confirm = confirm
        self.busy = busy
        self.fail = fail
        self.msgs: list[m.ServerMessage] = []

    async def send_msg(self, msg: m.ServerMessage) -> None:
        if self.fail:
            raise ConnectionError("gone")
        self.msgs.append(msg)
        if isinstance(msg, m.Notify) and msg.household:
            self.confirm(msg.notify_id)


def test_scene_three_rooms_busy_gone_child_and_two_at_once(tmp_path: Path) -> None:
    async def scenario() -> None:
        now = [1000.0]
        sched = PersistentTimerScheduler(tmp_path / "timers.sqlite", clock=lambda: now[0], may_say_hosted=lambda: False)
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
            for device, conn in (("d-o", office), ("d-s", study), ("d-c", child_room)):
                conn.confirm = lambda nid, device=device: sched.announcement_state(device, nid, "playing")
            # Bedroom disconnects -> "gone".
            sched.unregister_connection("d-b", bedroom)

            host, _, _, _ = _fake_host(
                clients=[c[:3] for c in sched.connected_voice_clients()], asking_device_id="d-k",
                known_connected=sched.known_rooms(),
            )
            host.queue_to = lambda dev_id, conn, room, text, carried: sched.queue_room_announcement(
                dev_id, conn, room, text, asker_device_id="d-k", asker_owner="rina", hosted_voice=False,
            )
            # Two announcements at once.
            r1 = await asyncio.to_thread(run_announce, {"target_scope": "all", "message": "dinner is ready"}, host)
            r2 = await asyncio.to_thread(run_announce, {"target_scope": "all", "message": "bring your plates"}, host)
            await asyncio.sleep(0.05)

            assert r1.status is SkillStatus.OK and ("Told the child room and the office." in r1.value or "Told the office and the child room." in r1.value)
            assert "I'll tell the study as soon as it's free." in r1.value and "Couldn't reach the bedroom" in r1.value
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
        sched = PersistentTimerScheduler(tmp_path / "timers.sqlite", clock=lambda: now[0], may_say_hosted=lambda: False)
        sched.start(asyncio.get_running_loop())
        try:
            kitchen, office, study = _FakeConn(), _FakeConn(busy=True), _FakeConn(busy=True)
            await sched.register_connection("d-k", kitchen, owner=lambda: "rina", room="kitchen")
            await sched.register_connection("d-o", office, owner=lambda: "kael", room="office")
            await sched.register_connection("d-s", study, owner=lambda: "bram", room="study")

            sched.queue_room_announcement("d-o", office, "office", "Rina says: one.", asker_device_id="d-k", asker_owner="rina", hosted_voice=False, expires_after_s=ANNOUNCE_TTL_S)
            sched.queue_room_announcement("d-s", study, "study", "Rina says: two.", asker_device_id="d-k", asker_owner="rina", hosted_voice=False, expires_after_s=ANNOUNCE_TTL_S)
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
            for device, conn in (("gw-o", c_o), ("gw-c", c_c)):
                conn.confirm = lambda nid, device=device: brain.timers.announcement_state(device, nid, "playing")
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

            # "let the kids know": gw-c is Tarin's alone, so it goes there, and NEVER to the office.
            k_hit = await say("t1c", "let the kids know we're leaving", voice=m.SpeakerVoice(how="voice"))
            await asyncio.sleep(0.05)
            assert k_hit == "Told the child room."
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
            assert isinstance(out, Ask) and out.question in ("Who should I tell?", "I can't leave anybody out of an announcement. Which room should I tell?"), f"expected ask_target for {utt!r}, got {out!r}"
        else:
            assert isinstance(out, Executed) and not out.failed and len(captured) == 1, f"failed {utt!r}: out={out!r} cap={captured!r}"
            a = captured[0]
            assert (a["target_scope"], a["target"]) == want, f"wrong target for {utt!r}: {a!r} vs {want!r}"
            heard = format_announcement(a["message"], sender_name="Rina", asking_room="hallway", target_scope=a["target_scope"], target=a["target"])
            assert heard == exact_text, f"wrong text for {utt!r}: {heard!r} vs {exact_text!r}"


def test_round2_children_delivery_multi_room_guest_and_unknown_voice() -> None:
    clients = [
        ("d-kitchen", object(), "kitchen"),
        ("d-office", object(), "office"),
        ("d-kids", object(), "kids room"),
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


# ------------------------------------------------------------------ 6. Sixty more sentences: who hears what, word for word

WHOM, LEAVE_OUT, WHAT = "Who should I tell?", "I can't leave anybody out of an announcement. Which room should I tell?", "What would you like me to say?"
NOT_HOW, NOT_PRIVATE = "I can't choose how loudly", "Whoever is in the room hears an announcement"
NOT_NOW, NOT_BOTH, WHERE_IS = "I can only announce right away", "I can't announce something and do something else", "I don't know where "
EVERYWHERE = ("bedroom", "den", "kids room", "office")

# What is said in the kitchen, where it is heard, and the words that are heard; or how the answer begins. "hand on" is for the other skills and the model.
# Rina is in the kitchen. Kael was heard in the office a moment ago, Bram's own satellite is the den, nobody knows where Tarin is.
HEARD: tuple[tuple[str, tuple[str, ...] | str, str], ...] = (
    # everybody, a room, a person: exactly those
    ("Tell everyone we're out of milk", EVERYWHERE, "Rina says: we're out of milk."),
    ("Could you let everybody know that the taxi is outside?", EVERYWHERE, "Rina says: the taxi is outside."),
    ("tell the family grandma just landed", EVERYWHERE, "Rina says: grandma just landed."),
    ("tell the house the power goes off at noon", EVERYWHERE, "Rina says: the power goes off at noon."),
    ("announce the bus leaves at nine", EVERYWHERE, "Rina says: the bus leaves at nine."),
    ("tell everybody there's cake in the kitchen", EVERYWHERE, "Rina says: there's cake in the kitchen."),
    ("announce bedtime in ten minutes", EVERYWHERE, "Rina says: bedtime in ten minutes."),
    ("tell Kael his phone is ringing in the bedroom", ("office",), "Rina says: his phone is ringing in the bedroom."),
    ("tell Kael not to wake the baby", ("office",), "Kael, Rina asks you not to wake the baby."),
    ("tell Bram from me that I love him", ("den",), "Rina says: I love him."),
    ("tell Kael in the bedroom to bring a blanket", ("bedroom",), "Kael, Rina asks you to bring a blanket."),
    ("tell Bram and the office that the soup is on", ("den", "office"), "Rina says: the soup is on."),
    ("tell Bram in the bedroom and Kael that lunch is served", ("bedroom", "office"), "Rina says: lunch is served."),
    ("tell all the kids to wash up", ("kids room",), "Rina asks the kids to wash up."),
    ("tell just the office that the call is over", ("office",), "Rina says: the call is over."),
    ("only tell the den that the match is on", ("den",), "Rina says: the match is on."),
    ("tell the office, the den is a mess", ("office",), "Rina says: the den is a mess."),
    ("tell the den Kael and Tarin are home", ("den",), "Rina says: Kael and Tarin are home."),
    ("broadcast that the plumber is here to the office", ("office",), "Rina says: the plumber is here."),
    ("tell anybody in the den to turn off the heater", ("den",), "Rina asks the den to turn off the heater."),
    ("tell the office is anybody there?", ("office",), "Rina says: is anybody there?"),
    ("tell Kael everything is packed except the tent", ("office",), "Rina says: everything is packed except the tent."),
    ("tell the kids room to play quietly", ("kids room",), "Rina asks the kids room to play quietly."),
    ("tell Kael to call me when he is home", ("office",), "Kael, Rina asks you to call me when he is home."),
    ("announce that we're going to the office", EVERYWHERE, "Rina says: we're going to the office."),
    # a limit is asked about or refused, and never read out
    ("tell everybody the presents are here except Tarin", LEAVE_OUT, ""),
    ("tell everyone but Kael that the cake is hidden", LEAVE_OUT, ""),
    ("announce that the cake is hidden but not in the bedroom", LEAVE_OUT, ""),
    ("announce to everybody except the kids that the presents are here", LEAVE_OUT, ""),
    ("tell the office and the den but not the kids room that it's a surprise", LEAVE_OUT, ""),
    ("tell everybody the party is on Friday and don't tell Tarin", LEAVE_OUT, ""),
    ("let Kael know the ring arrived without telling Bram", "I'd say in the office: \"Rina says: the ring arrived without telling Bram.\" Shall I?", ""),
    ("tell the grown-ups that the presents are in the garage", WHOM, ""),
    ("tell whoever is upstairs that dinner is ready", WHOM, ""),
    ("tell everybody who isn't asleep that the film starts", WHOM, ""),
    ("announce that dinner is ready in the bedroom", EVERYWHERE, "Rina says: dinner is ready in the bedroom."),
    ("announce for Kael that the parcel came", WHOM, ""),
    ("tell the others lunch is ready", WHOM, ""),
    ("announce dinner is ready to the grown-ups", WHOM, ""),
    ("tell everybody quietly that the baby sleeps", NOT_HOW, ""),
    ("announce loudly that we have to go", NOT_HOW, ""),
    ("whisper to Kael that the cake is hidden", NOT_HOW, ""),
    ("tell only Kael that the ring arrived", NOT_PRIVATE, ""),
    ("secretly tell Bram the cake is hidden", NOT_PRIVATE, ""),
    ("tell Kael in private that I failed the test", NOT_PRIVATE, ""),
    ("tell Kael when he is home that dinner is in the oven", NOT_NOW, ""),
    ("tell Kael dinner is in the oven when he gets back", NOT_NOW, ""),
    ("if Bram is awake tell him breakfast is ready", NOT_NOW, ""),
    ("tell everybody lunch is ready and turn off the oven", NOT_BOTH, ""),
    ("tell Tarin that his bike is fixed", WHERE_IS, ""),
    # not a message, but a wish for the assistant
    ("tell the family calendar we're away on Friday", "hand on", ""),
    ("tell the family doctor I'm running late", "hand on", ""),
    ("announce the winner of the match", "hand on", ""),
    ("tell all the jokes you know", "hand on", ""),
    ("tell house music to stop", "hand on", ""),
    ("tell the kids a story about a dragon who can't fly", "hand on", ""),
    ("tell Kael who called", "hand on", ""),
    ("say in Italian that I'm hungry", "hand on", ""),
    ("let the kids know tomorrow's weather", "hand on", ""),
    ("tell the office staff to stop", "hand on", ""),
)


def _house(**kw: Any) -> Any:
    clients = [("d-kitchen", object(), "kitchen"), ("d-office", object(), "Office"), ("d-den", object(), "den"), ("d-bed", object(), "bedroom"), ("d-kids", object(), "kids room")]
    return _fake_host(clients=clients, asking_device_id="d-kitchen", heard={"kael": ("d-office", "Office")}, own={"d-den": frozenset({"bram"}), "d-office": PEOPLE}, **kw)


def _say(text: str, host: Any, store: FormStore, **extra: Any) -> Any:
    ctx = FormContext(key=FormKey("d-kitchen", "rina"), room="kitchen", extra={"known_rooms": ROOMS, "known_people": PEOPLE, "room_aliases": ALIASES, **extra})
    assert ANNOUNCE_FORM.run_turn is not None
    call = FormTurnCall(text, ctx, lambda args: run_announce(args, host), None, store, HandOnCounter(), open_only=store.peek(ctx.key) is not None)
    out = ANNOUNCE_FORM.run_turn(call)
    return ANNOUNCE_FORM.run_turn(replace(call, open_only=False)) if out is None and store.peek(ctx.key) is None else out  # another request: the usual way


def test_sixty_more_sentences_reach_exactly_whom_they_name() -> None:
    assert len(HEARD) == 60 and len({t for t, _, _ in HEARD}) == 60
    wrong: list[str] = []
    for text, want, words in HEARD:
        host, sent, _, _ = _house()
        out = _say(text, host, FormStore())
        said = out.question if isinstance(out, Ask) else out.spoken if isinstance(out, Executed) else "hand on"
        got = (tuple(sorted(r for _, _, r, _ in sent)), {t for *_, t in sent})
        if (got != (want, {words})) if isinstance(want, tuple) else (sent or not said.startswith(want)):
            wrong.append(f"{text!r}: heard {got}, answered {said!r}")
    assert wrong == [], "\n".join(wrong)


@pytest.mark.parametrize(("first", "answers", "rooms", "words"), [
    ("tell everybody the presents are here except Tarin", ("the office and the den",), ("den", "office"), "Rina says: the presents are here."),
    ("tell the grown-ups that the presents are in the garage", ("Kael",), ("office",), "Rina says: the presents are in the garage."),
    ("announce dinner in the bedroom", ("only the bedroom", "yes"), ("bedroom",), "Rina says: dinner in the bedroom."),
    ("tell Tarin that his bike is fixed", ("the kids room please",), ("kids room",), "Tarin, Rina says: his bike is fixed."),
    ("tell Tarin to come down", ("everybody",), EVERYWHERE, "Tarin, Rina asks you to come down."),
    ("tell everybody but Kael the cake is hidden", ("the den", "the cake is hidden"), ("den",), "Rina says: the cake is hidden."),
])
def test_what_was_left_open_is_filled_by_the_answers(first: str, answers: tuple[str, ...], rooms: tuple[str, ...], words: str) -> None:
    host, sent, _, _ = _house()
    store = FormStore()
    for text in (first, *answers):
        assert sent == []
        _say(text, host, store)
    assert (tuple(sorted(r for _, _, r, _ in sent)), {t for *_, t in sent}) == (rooms, {words})


def test_all_and_house_alone_are_no_beginning_of_an_announcement() -> None:
    for text in ("tell all", "tell house", "tell family"):
        assert isinstance(_say(text, _house()[0], FormStore()), HandOn), text
    for text in ("tell everybody", "tell the family", "tell the house"):
        assert isinstance(_say(text, _house()[0], FormStore()), Ask), text


def test_a_limit_in_the_answer_is_a_limit_too() -> None:
    host, sent, _, _ = _house()
    store = FormStore()
    for first, second in (("tell everybody", "the party is on Friday except Tarin"), ("tell the grown-ups that the party is on Friday except Tarin", "everybody")):
        _say(first, host, store)
        out = _say(second, host, store)
        assert isinstance(out, Ask) and out.question == LEAVE_OUT
        _say("never mind", host, store)
    assert sent == []


@pytest.mark.parametrize("answer", [
    "never mind", "Nevermind.", "cancel", "cancel that", "stop", "no", "no thanks", "nothing", "oh nothing", "forget it", "um", "wait", "I don't know",
    "sorry, wrong button", "leave it please", "what time is it?", "is the oven on", "how long is left", "are you coming down?", "turn off the lights", "set a timer for five minutes",
    "play some jazz", "remind me to call Bram", "tell me a joke", "send Kael a message that I'm late", "go off the record",
])
@pytest.mark.parametrize("first", ["tell everybody", "tell the grown-ups that dinner is ready"])
def test_the_open_question_is_closed_by_anything_that_is_no_answer(first: str, answer: str) -> None:
    host, sent, _, _ = _house()
    store = FormStore()
    assert isinstance(_say(first, host, store), Ask)
    out = _say(answer, host, store)
    assert isinstance(out, HandOn) or out.spoken.endswith("nothing was announced.")
    later = _say("dinner is on the table", host, store)
    assert isinstance(later, HandOn) and sent == []


@pytest.mark.parametrize(("answer", "words"), [
    ("dinner is ready", "Rina says: dinner is ready."), ("Say that dinner is ready.", "Rina says: dinner is ready."), ("tell them dinner is ready", "Rina says: dinner is ready."),
    ("come down please", "Rina says: come down please."), ("to come down", "Rina asks everyone to come down."), ("start without me", "Rina says: start without me."),
    ("no school tomorrow", "Rina says: no school tomorrow."), ("wait for me", "Rina says: wait for me."), ("stop fighting", "Rina says: stop fighting."),
])
def test_a_message_is_the_answer(answer: str, words: str) -> None:
    host, sent, _, _ = _house()
    store = FormStore()
    _say("tell everybody", host, store)
    _say(answer, host, store)
    assert {t for *_, t in sent} == {words}


def test_another_request_and_another_voice_are_no_answer() -> None:
    host, sent, _, _ = _house()
    store = FormStore()
    _say("tell everybody", host, store)
    assert _say("the show starts now", host, store, another_voice=True) is None and sent == []  # the question stays open for Rina
    _say("tell Kael lunch is ready", host, store)
    assert [r for _, _, r, _ in sent] == ["office"]


def test_a_name_in_the_name_of_a_room_is_not_that_person() -> None:
    clients = [(f"d-{r}", object(), r) for r in ("kitchen", "bedroom", "garden room", "hall", "ed's room", "fred's room")]
    for person, rooms in (("ed", ["ed's room"]), ("den", []), ("kit", []), ("al", []), ("red", [])):
        host, sent, _, _ = _fake_host(clients=clients, asking_device_id="d-hall", asking_room="hall")
        res = run_announce({"target_scope": "person", "target": person, "message": "the present is hidden"}, host)
        assert [r for _, _, r, _ in sent] == rooms, person
        assert rooms or res.value == f"I don't know where {person.capitalize()} is. Which room should I tell, or everybody?"
    host, sent, _, _ = _fake_host(clients=clients, asking_device_id="d-hall", asking_room="hall")
    assert run_announce({"target_scope": "person", "target": "ed", "room_hint": "his room", "message": "hi"}, host).value == "Told Ed's room."


def test_somebody_heard_beside_the_asker_is_not_looked_for_elsewhere() -> None:
    host, sent, _, _ = _house()
    host.heard["kael"] = ("d-kitchen", "kitchen")
    host.own["d-bed"] = frozenset({"kael"})
    res = run_announce({"target_scope": "person", "target": "kael", "message": "hi"}, host)
    assert sent == [] and res.value == "I last heard Kael here in the kitchen. Which other room should I tell, or everybody?"


def test_the_policy_is_asked_about_the_rooms_that_are_meant() -> None:
    """Quiet hours in the kitchen do not silence who stands in it."""
    @dataclass
    class Policy:
        closed: str

        def decide(self, _name: str, f: AnnounceFacts) -> Any:
            return type("D", (), {"value": replace(decide_announce(f), allow=False, reason="quiet_hours") if f.target_room == self.closed else decide_announce(f)})()

    host, sent, _, facts = _house(policy=Policy("kitchen"))
    assert run_announce({"target_scope": "room", "target": "office", "message": "I am going to bed"}, host).value == "Told the office."
    assert {f.target_room for f in facts} == {"office"}
    host, sent, _, _ = _house(policy=Policy("office"))
    res = run_announce({"target_scope": "room", "target": "office", "message": "hello"}, host)
    assert res.status is SkillStatus.REFUSED and res.value == "It's quiet hours there, so nothing was announced." and sent == []


# ------------------------------------------------------------------ 7. With a name in it: read back, unless it is plainly a statement

# The reviewer's sentences: each leaves somebody out, or could mean to.
LIMITED_BY_THE_REVIEWER: tuple[str, ...] = (
    "tell everybody dinner is ready as long as Tarin isn't there",
    'tell everyone but the kids that the cake is hidden',
    'tell all adults that the cake is hidden',
    'tell everybody older than ten the film is starting',
    'tell everybody the cake is hidden, Tarin excluded',
    'tell everybody, Tarin excepted, the cake is hidden',
    'tell everybody minus Tarin the cake is hidden',
    'tell everybody the cake is hidden but Tarin',
    'tell everybody the cake is hidden just not Tarin',
    'tell everybody the cake is hidden, not the kids though',
    'tell everybody the cake is hidden unless Tarin is there',
    'announce the cake is hidden to the grown-ups',
    'announce the cake is hidden for the adults',
    'announce that the cake is hidden, just for Kael',
    'announce the cake is hidden in the office only',
    'announce the cake is hidden over the office speaker',
    'broadcast to everyone except the kids room the cake is hidden',
    'broadcast everywhere except the kids room that the cake is hidden',
    'announce everywhere but the kids room that the cake is hidden',
    'announce to adults only the cake is hidden',
    'tell the house except Tarin the cake is hidden',
    'tell the grown ups the cake is hidden',
    'tell Kael in secret that the cake is hidden',
    'tell Kael when Tarin is gone that the cake is hidden',
    "tell Kael the cake is hidden when Tarin isn't around",
    "tell Kael the cake is hidden once she's asleep",
    'tell Kael the cake is hidden without Tarin hearing',
    "tell Kael the cake is hidden, out of Tarin's hearing",
    "tell Kael the cake is hidden but make sure Tarin can't hear",
    "tell Kael the cake is hidden if he's alone",
    "tell everybody the cake is hidden so Tarin doesn't hear",
    'announce the cake is hidden so that only Kael hears',
    'announce the cake is hidden where Kael is',
    'announce the cake is hidden wherever Kael is',
    "announce the cake is hidden on Kael's speaker",
    'announce loud and clear that lunch is ready',
    'announce my arrival',
    'announce that upstairs only',
    'tell everybody who is awake the cake is hidden',
    'tell everybody awake the cake is hidden',
    'tell all of us the cake is hidden',
    'tell the whole family except the kids the cake is hidden',
    'tell the family minus the kids the cake is hidden',
    'tell both of them the cake is hidden',
    'tell the two of them the cake is hidden',
    'tell Kael the cake is hidden and Bram too',
    'tell Kael the cake is hidden, Bram as well',
    'tell Kael the cake is hidden and tell Bram the same',
    'tell Kael and nobody else that the cake is hidden',
    'tell Kael that nobody but Bram knows',
    'tell everybody the cake is hidden, but keep it from Tarin',
    'tell everybody but keep it from Tarin that the cake is hidden',
    "tell everybody the party is Friday, Tarin shouldn't know",
    'tell everybody the party is Friday, nobody tell Tarin',
    "tell everybody the party is Friday, it's a surprise for Tarin",
    "tell everybody the party is Friday and don't let Tarin hear",
)
# Forty more ways to say it.
LIMITED: tuple[str, ...] = (
    "tell everybody the present is in the garage, only Tarin doesn't get to know",
    "tell everybody the bike is wrapped, Tarin mustn't find out",
    'tell everybody the bike is wrapped and Tarin has no clue',
    'tell everybody the bike is wrapped, leave Tarin out of it',
    'tell everybody the bike is wrapped, skip the kids room',
    'tell everybody skip Tarin the bike is wrapped',
    'tell everybody bar Tarin the bike is wrapped',
    'tell everybody save for Tarin the bike is wrapped',
    'tell everybody the bike is wrapped, Tarin is not included',
    "tell everybody the bike is wrapped, that doesn't go for Tarin",
    "tell everybody the bike is wrapped, mum's the word around Tarin",
    'tell everybody the bike is wrapped, keep Tarin in the dark',
    'tell everybody the bike is wrapped, wait till Tarin is asleep',
    'tell everybody the bike is wrapped before Tarin comes home',
    'tell everybody the bike is wrapped while Tarin is out',
    'tell everybody the bike is wrapped, adults only',
    'tell everybody the bike is wrapped, grown ups ears only',
    'tell everybody the bike is wrapped, not in front of the children',
    'tell everybody the bike is wrapped, away from the kids',
    'tell everybody the bike is wrapped, kids room off',
    'tell everybody the bike is wrapped with the kids room muted',
    "tell everybody the bike is wrapped behind Tarin's back",
    'tell everybody the bike is wrapped, Kael and Bram first',
    'tell everybody the bike is wrapped, meaning Kael and Bram',
    'tell everybody the bike is wrapped, in particular Kael',
    'tell everybody Tarin excluded the bike is wrapped',
    'tell everybody Tarin aside the bike is wrapped',
    'tell everybody the bike is wrapped Tarin aside',
    "tell everybody the bike is wrapped if Tarin can't hear it",
    'tell everybody the bike is wrapped, just the office and the den',
    'announce the bike is wrapped using the den speaker',
    'announce that the bike is wrapped through the office',
    'announce the bike is wrapped near Kael',
    "announce the bike is wrapped by the grown ups' door",
    'announce the bike is wrapped among the adults',
    'tell the kids room and the den the bike is wrapped, not Tarin',
    'tell the den the bike is wrapped, provided Tarin has left',
    'tell the kids school is closed, Tarin already knows',
    'tell Kael the bike is wrapped, but quietly because of Tarin',
    'tell Kael when you catch him that the bike is wrapped',
)
PLAIN: tuple[str, ...] = (
    'tell everybody Kael is home',
    'tell everybody Tarin won the race',
    'tell everybody the kids are asleep',
    'tell everybody dinner is in the kitchen',
    'tell everybody Kael said yes',
    'tell everybody Tarin has a fever',
    'tell everybody Bram is bringing pizza',
    'tell everybody that Kael and Tarin are here',
    'tell everybody there are cookies in the kitchen',
    "tell everybody there's a leak in the garage",
    "tell everybody it's Tarin's birthday",
    'tell everybody happy birthday to Tarin',
    'tell everybody to come to the kitchen',
    'tell everybody to meet in the living room',
    'tell everybody to stay out of the garage',
    "tell everybody we're in the den",
    'tell everybody the office is closed today',
    'tell everybody the kitchen light is broken',
    "tell everybody Kael's car is blocked",
    "tell everybody Bram's here",
    'tell everybody the movie starts in the living room at eight',
    'tell everybody the kids have a game tomorrow',
    'tell the kids Kael is home',
    'tell the kids dinner is on the table',
    'tell the kids to help Kael with the dishes',
    'tell the kids to be nice to Bram',
    'tell the kids to clean up the kids room',
    'tell the kids to let Tarin sleep',
    'tell the kids Rina is on the phone',
    'tell the kids Bram made pancakes',
    'tell the office Bram is looking for the charger',
    'tell the office the parcel for Kael is here',
    'tell the office Tarin needs a ride',
    'tell the office to call the kitchen',
    'tell the office lunch is in the kitchen',
    'tell the den Kael and Tarin are home',
    'tell the den to bring the plates to the kitchen',
    'tell the bedroom Tarin is up',
    'tell the bedroom the baby is crying',
    'tell Kael and Tarin that Tarin is asleep',
    'tell Kael and Tarin to come to the office',
    'tell Kael Bram is on the phone',
    'tell Kael his mother called about Tarin',
    "tell Kael I'm in the den with Tarin",
    'tell Kael to pick up Tarin at five',
    'tell Kael the kids are hungry',
    "tell Kael it's a surprise for Tarin",
    'tell Kael to turn off the attic light',
    'tell Tarin Kael is waiting in the garage',
    'tell Tarin to bring Bram his coat',
    'announce that Kael is home',
    'announce that lunch is in the den',
    'announce that the kids are back from school',
    'announce that Tarin has a concert tonight',
    'announce that everyone should come to the kitchen',
    "announce that we're going to the office",
    'announce Bram is here',
    'announce that the bathroom is free',
    "let everybody know Tarin isn't feeling well",
    'let everybody know that Bram is making tea in the kitchen',
)


@pytest.mark.parametrize("sentences", [LIMITED_BY_THE_REVIEWER, LIMITED], ids=["reviewer", "own"])
def test_nobody_hears_a_message_that_may_leave_somebody_out(sentences: tuple[str, ...]) -> None:
    assert len(LIMITED) == 40
    heard: list[str] = []
    for text in sentences:
        host, sent, _, _ = _house()
        _say(text, host, FormStore())
        heard += [text] if sent else []
    assert heard == []


def test_plain_sentences_with_names_in_them_go_out_unasked() -> None:
    assert len(set(PLAIN)) == 60
    asked: list[str] = []
    for text in PLAIN:
        host, sent, _, _ = _house()
        host.heard |= {"tarin": ("d-kids", "kids room"), "bram": ("d-den", "den"), "rina": ("d-kids", "kids room")}
        out = _say(text, host, FormStore())
        if not sent:
            asked.append(text)
            assert isinstance(out, Ask), text
    assert len(asked) <= 3, asked


HIDDEN = "tell everybody the cake is hidden, not the kids though"
READ = "I'd say in the office, the den, the bedroom, and the kids room: \"Rina says: the cake is hidden, not the kids though.\" Shall I?"


@pytest.mark.parametrize("answer", ["yes", "Yes please.", "okay", "go ahead", "yes, do it", "that's right"])
def test_a_yes_sends_exactly_what_was_read_back(answer: str) -> None:
    host, sent, _, _ = _house()
    store = FormStore()
    out = _say(HIDDEN, host, store)
    assert isinstance(out, Ask) and out.question == READ and sent == []
    _say(answer, host, store)
    assert {r for _, _, r, _ in sent} == set(EVERYWHERE) and {t for *_, t in sent} == {"Rina says: the cake is hidden, not the kids though."}


@pytest.mark.parametrize("answer", ["no", "never mind", "not the kids", "wait", "hm", "what time is it?", "turn off the lights", "yes but not the kids", "dinner is ready"])
def test_anything_but_a_yes_closes_it(answer: str) -> None:
    host, sent, _, _ = _house()
    store = FormStore()
    _say(HIDDEN, host, store)
    _say(answer, host, store)
    assert sent == [] and store.peek(FormKey("d-kitchen", "rina")) is None


def test_a_yes_counts_only_for_the_rooms_that_were_read_back() -> None:
    host, sent, _, _ = _house()
    store = FormStore()
    _say("tell Kael when you see him that I called", host, store)
    host.heard["kael"] = ("d-bed", "bedroom")
    out = _say("yes", host, store)
    assert isinstance(out, Ask) and out.question == "I'd say in the bedroom: \"Rina says: when you see him that I called.\" Shall I?" and sent == []
    _say("yes", host, store)
    assert [r for _, _, r, _ in sent] == ["bedroom"]


@pytest.mark.parametrize("text", [
    "tell the kids room to be quiet and the office that lunch is ready", "tell the kids to come down and Kael that lunch is ready",
    "tell Kael dinner is ready and Bram to bring the chairs", "tell the den the match is on, the office to be quiet",
])
def test_two_messages_in_one_sentence_are_not_mixed_up(text: str) -> None:
    host, sent, _, _ = _house()
    out = _say(text, host, FormStore())
    assert isinstance(out, Executed) and out.spoken.startswith("I can only announce one message at a time") and sent == []


@pytest.mark.parametrize("answer", ["lights off", "kitchen lights off", "next song", "timer five minutes", "pasta timer ten minutes", "wake me at seven am", "louder please", "is Kael home",
                                    "I want to hear jazz", "I need a timer", "what's the weather tomorrow", "I changed my mind", "scratch that", "that wasn't for you", "let me think", "go away", "okay"])
def test_a_request_or_a_change_of_mind_is_no_message(answer: str) -> None:
    host, sent, _, _ = _house()
    store = FormStore()
    _say("tell everybody", host, store)
    out = _say(answer, host, store)
    assert (isinstance(out, HandOn) or out.spoken == "Okay, nothing was announced.") and sent == []
    assert store.peek(FormKey("d-kitchen", "rina")) is None


@pytest.mark.parametrize(("answer", "rooms"), [("only Kael", ["office"]), ("no, I meant the bedroom", ["bedroom"]), ("just the office", ["office"]), ("the kids", ["kids room"]), ("Bram and the office", ["den", "office"])])
def test_a_correction_changes_whom_and_asks_again(answer: str, rooms: list[str]) -> None:
    host, sent, _, _ = _house()
    store = FormStore()
    _say("tell everybody", host, store)
    out = _say(answer, host, store)
    assert isinstance(out, Ask) and out.question == WHAT and sent == []
    _say("dinner is ready", host, store)
    assert sorted(r for _, _, r, _ in sent) == rooms


@pytest.mark.parametrize("answer", ["he's in the den", "I think he's in the den", "in the den I think", "probably the den", "try the den please"])
def test_where_somebody_is_can_be_said_in_the_usual_words(answer: str) -> None:
    host, sent, _, _ = _house()
    store = FormStore()
    _say("tell Tarin that his bike is fixed", host, store)
    _say(answer, host, store)
    assert [(r, t) for _, _, r, t in sent] == [("den", "Tarin, Rina says: his bike is fixed.")]


def test_the_answer_tells_a_refusal_from_a_wait_and_names_who_is_beside_the_asker() -> None:
    host, sent, _, _ = _house()
    host.heard["bram"] = ("d-kitchen", "kitchen")
    host.queue_to = lambda _dev, _conn, room, _text, carried: lambda _timeout: None if room == "office" else True
    res = run_announce({"target_scope": "multi", "target": "person:kael|person:bram|room:den", "message": "lunch"}, host)
    assert res.value == "Told the den. It couldn't be played in the office. Bram is here with you."
    assert run_announce({"target_scope": "person", "target": "kael", "message": "lunch"}, host).status is SkillStatus.FAILED


def test_control_characters_are_not_spoken_and_a_policys_length_holds() -> None:
    host, sent, _, _ = _house()
    _say("tell the office din\x07ner is\x1b ready\u2028now", host, FormStore())
    assert [t for *_, t in sent] == ["Rina says: din ner is ready now."]

    class Short:
        def decide(self, _name: str, f: AnnounceFacts) -> Any:
            return type("D", (), {"value": replace(decide_announce(f), max_chars=10)})()

    host, sent, _, _ = _house(policy=Short())
    assert run_announce({"target_scope": "room", "target": "office", "message": "a" * 10}, host).status is SkillStatus.OK
    res = run_announce({"target_scope": "room", "target": "office", "message": "a" * 11}, host)
    assert res.status is SkillStatus.REFUSED and "10 characters" in res.value and len(sent) == 1


@pytest.mark.parametrize(("text", "rooms", "words"), [
    ("Tell everybody d-d-dinner is ready", EVERYWHERE, "Rina says: dinner is ready."),
    ("tell tell the office the the parcel is here", ("office",), "Rina says: the parcel is here."), ("t-tell the o-office to to c-come down", ("office",), "Rina asks the office to come down."),
    ("tell everybody bye bye", EVERYWHERE, "Rina says: bye bye."), ("tell the office no no no", ("office",), "Rina says: no no no."),
    ("tell Kael his t-shirt is is on the the chair", ("office",), "Rina says: his t-shirt is on the chair."),
])
def test_a_stutter_is_not_carried_into_the_house(text: str, rooms: tuple[str, ...], words: str) -> None:
    host, sent, _, _ = _house()
    _say(text, host, FormStore())
    assert (tuple(sorted(r for _, _, r, _ in sent)), {t for *_, t in sent}) == (rooms, {words})


def test_neither_is_it_read_back_nor_kept_in_an_answer() -> None:
    host, sent, _, _ = _house()
    store = FormStore()
    out = _say("tell the office the the c-cake is hidden, not the kids though", host, store)
    assert isinstance(out, Ask) and out.question == "I'd say in the office: \"Rina says: the cake is hidden, not the kids though.\" Shall I?"
    _say("yes", host, store)
    _say("tell the den", host, store)
    _say("d-d-dinner is is ready", host, store)
    assert [t for *_, t in sent] == ["Rina says: the cake is hidden, not the kids though.", "Rina says: dinner is ready."]


# ------------------------------------------------------------------ 8. The words of a day, names that are words, and a short yes

EVERYDAY: tuple[str, ...] = (
    'dinner is ready',
    'dinner will be ready in ten minutes',
    'breakfast is on the table',
    'lunch is ready in the kitchen',
    'the pizza is here',
    "there's cake in the kitchen",
    'snacks are on the counter',
    'the coffee is ready',
    'we leave in five minutes',
    "we're leaving at eight",
    'put your shoes on',
    'get your coats',
    'the car is running',
    'the bus is here',
    'the taxi is waiting outside',
    "I'm home",
    "we're home",
    'Kael is home',
    'Kael just got home',
    'Bram is at the door',
    'Grandma is on the phone',
    'someone is at the door',
    'the package arrived',
    "Kael's package arrived",
    'the plumber is here',
    'the plumber is working in the kitchen',
    'the power is going off for a minute',
    'the internet is down',
    'the washing machine is done',
    'the shower is free',
    'the bathroom is free',
    'the kitchen floor is still wet',
    'please keep it down',
    'the kids are in bed',
    'the kids are asleep',
    'Tarin is asleep in the kids room',
    'Tarin is in bed',
    'Tarin has a fever',
    "it's bedtime",
    "it's time for bed",
    "it's time to go",
    'time to brush your teeth',
    'turn off your lights',
    'the movie starts now',
    'the movie starts in the attic',
    'the game is on',
    'Kael scored a goal',
    'Bram got the job',
    'Tarin got an A on her test',
    "it's snowing",
    "it's raining so close the windows",
    'close the windows please',
    "don't use the hot water",
    "don't let the cat out",
    'the dog is out',
    'the dog needs a walk',
    "I'm going to the store",
    "I'm going to pick up Tarin",
    "I'll be in the office",
    'Kael and I will be back at nine',
)


def _house_with() -> tuple[Any, list[Any]]:
    host, sent, _, _ = _house()
    host.heard |= {"tarin": ("d-kids", "kids room"), "bram": ("d-den", "den"), "will": ("d-bed", "bedroom"), "mark": ("d-den", "den")}
    return host, sent


@pytest.mark.parametrize("people", [(), ("will", "mark", "may", "rose", "hope")])
@pytest.mark.parametrize("start", ["tell everybody ", "announce that ", "tell the office ", "tell Kael "])
def test_an_ordinary_day_is_announced_without_questions(start: str, people: tuple[str, ...]) -> None:
    """The reviewer's sixty sentences; also where somebody is called Will, Mark, May, Rose or Hope."""
    assert len(EVERYDAY) == 60
    asked = []
    for text in EVERYDAY:
        host, sent = _house_with()
        _say(start + text, host, FormStore(), known_people=PEOPLE | set(people))
        asked += [] if sent else [text]
    assert asked == []


@pytest.mark.parametrize("text", [
    "dinner will be ready in ten minutes", "it will rain", "we will leave at six", "you may go out now", "mark your calendars", "the rose is in bloom", "I hope you're hungry", "prices rose again",
    "may I have your attention", "the kids will be late", "Kael will be late", "will you come down please", "the bus may be late", "the kids are in bed", "Tarin is excited",
])
def test_a_word_that_is_also_a_name_is_a_word_where_no_name_can_stand(text: str) -> None:
    host, sent = _house_with()
    _say(f"tell everybody {text}", host, FormStore(), known_people=PEOPLE | {"will", "mark", "may", "rose", "hope"})
    assert sent != []


@pytest.mark.parametrize("lower", [False, True], ids=["written", "all in small letters"])
@pytest.mark.parametrize("sentences", [LIMITED_BY_THE_REVIEWER, LIMITED], ids=["reviewer", "own"])
def test_nobody_called_will_or_mark_hears_what_leaves_them_out(sentences: tuple[str, ...], lower: bool) -> None:
    heard = []
    for text in sentences:
        said = text.replace("Tarin", "Will").replace("Bram", "Mark")
        host, sent = _house_with()
        _say(said.lower() if lower else said, host, FormStore(), known_people=PEOPLE | {"will", "mark"})
        heard += [said] if sent else []
    assert heard == []


@pytest.mark.parametrize("text", [
    "the cake is hidden but she can't know", "the cake is hidden and he must not find out", "the cake is hidden without the birthday girl noticing", "the cake is hidden just between us",
    "the cake is hidden not for little ears", "the cake is hidden don't spoil it for the little one", "the cake is hidden, nobody should hear of it but us", "the cake is hidden, don't let him know",
])
def test_a_limit_without_a_name_is_not_read_out(text: str) -> None:
    host, sent = _house_with()
    assert isinstance(_say(f"tell everybody {text}", host, FormStore()), Ask) and sent == []


def test_what_is_not_to_be_let_out_may_be_a_cat() -> None:
    host, sent = _house_with()
    _say("tell everybody don't let the cat out", host, FormStore())
    assert {t for *_, t in sent} == {"Rina says: don't let the cat out."}


def test_a_pause_is_a_reason_to_ask() -> None:
    host, sent = _house_with()
    assert isinstance(_say("tell everybody Tarin is out, dinner at six", host, FormStore()), Ask) and sent == []


@pytest.mark.parametrize("answer", ["of course", "absolutely", "alright", "fine", "sure thing", "uh huh"])
def test_a_yes_has_many_words_and_needs_no_recognized_voice(answer: str) -> None:
    host, sent = _house_with()
    store = FormStore()
    _say(HIDDEN, host, store)
    host.speaker_voice_known, host.sender_name = False, None  # too short to know a voice by
    _say(answer, host, store)
    assert {t for *_, t in sent} == {"Rina says: the cake is hidden, not the kids though."} and len(sent) == 4


@pytest.mark.parametrize(("answer", "room"), [("yes, only the office", "office"), ("just Kael", "office"), ("no, only in the den", "den"), ("yes to the office", "office")])
def test_the_rooms_can_be_corrected_when_it_is_read_back(answer: str, room: str) -> None:
    host, sent = _house_with()
    store = FormStore()
    _say(HIDDEN, host, store)
    host.speaker_voice_known, host.sender_name = False, None
    out = _say(answer, host, store)
    assert isinstance(out, Ask) and out.question == f"I'd say in the {room}: \"Rina says: the cake is hidden, not the kids though.\" Shall I?" and sent == []
    _say("yes", host, store)
    assert [r for _, _, r, _ in sent] == [room]


def test_words_agreed_to_after_a_read_back_are_said_to_be_carried_over() -> None:
    host, _, _, _ = _house()
    carried: list[bool] = []
    host.queue_to = lambda _dev, _conn, _room, _text, carried_=carried, **kw: carried_.append(kw["carried"]) or (lambda _timeout: True)
    store = FormStore()
    assert run_announce({"target_scope": "all", "message": "dinner is ready"}, host).status is SkillStatus.OK
    assert carried and not any(carried)
    carried.clear()
    _say(HIDDEN, host, store)
    _say("yes", host, store)
    assert carried and all(carried)
