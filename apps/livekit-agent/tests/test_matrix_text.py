"""Typed messages as core turns."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time

from onmysayso_voice.speakerid.livekit import ParticipantDirectory
from onmysayso_voice.speakerid.policy import Role, Tier
from onmysayso_voice.transport.access import access_for
from test_matrix import DM, FakeHomeserver, dm_watcher, serve, watcher  # here, not in a test: it makes a logger on import
from test_matrix import ROOM as LISTED

from livekit_agent.matrix_text import ENCRYPTED_NOTICE, NOT_ALONE_NOTICE, TOO_LONG_NOTICE, TextChats

ME, ALICE, KID, ROOM = "@bot:x", "@alice:x", "@kid:x", "!r:x"


def member(user, membership="join"):
    return {"type": "m.room.member", "state_key": user, "content": {"membership": membership}}


class Client:
    def __init__(self, others=()) -> None:
        self.posted: list[tuple[str, str]] = []
        self.others = list(others)
        self.asking = ALICE

    async def room_state(self, room_id: str) -> list[dict]:
        return [member(ME), member(self.asking), *map(member, self.others), member("@gone:x", "leave")]

    async def send_notice(self, room_id: str, text: str, *, notify: bool = False) -> None:
        self.posted.append((room_id, text))
        self.notified = notify


class Brain:
    def __init__(self) -> None:
        self.asked: list[tuple[str, str, str]] = []
        self.sink = None
        self.closed = False

    def set_notify_sink(self, sink) -> None:
        self.sink = sink

    async def reply(self, text, history, access):
        self.asked.append((text, access.person, access.profile))
        await asyncio.sleep(0.02 if text == "first" else 0)
        if text == "boom":
            raise RuntimeError("nope")
        return "re: " + text

    async def close(self) -> None:
        self.closed = True


def said(body, sender=ALICE, n=None, msgtype="m.text", kind="m.room.message", age_s=0.0, **content):
    return {"type": kind, "sender": sender, "event_id": f"${n or body}{sender}{kind}",
            "origin_server_ts": int((time.time() + 1 - age_s) * 1000),
            "content": {"msgtype": msgtype, "body": body, **content}}


async def settled(chats):
    """Wait for everything the chats have started (answers, notices, hang-ups), however long the machine takes."""
    async with asyncio.timeout(30):
        while chats._tasks:
            await asyncio.wait(set(chats._tasks))


async def run_through(w, hs):
    """Run the watcher until it has handled every scripted sync (it asks for the next one only then), then stop and close it."""
    wanted = len(hs.syncs) + 1
    task = asyncio.create_task(w.run())
    async with asyncio.timeout(30):
        while sum(c["path"].endswith("/sync") for c in hs.calls) < wanted:
            assert not task.done(), task
            await asyncio.sleep(0.01)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    await w._c.close()


@contextlib.contextmanager
def stopped_clock():
    """The running loop's time stands still until it is moved on, so a quiet time ends when the test says so."""
    loop = asyncio.get_running_loop()
    real, now = loop.time, [loop.time()]
    loop.time = lambda: now[0]

    async def pass_time(seconds):
        now[0] += seconds
        for _ in range(3):  # a timer that is now due is run, and starts its task
            await asyncio.sleep(0)

    try:
        yield pass_time
    finally:
        loop.time = real


async def heard(*events, listed=None, others=(), asking=ALICE, then=None):
    client, brain = Client(others), Brain()
    client.asking = asking
    chats = TextChats(client, ME, ParticipantDirectory({ALICE: ("alice", Role.ADULT), KID: ("kid", Role.CHILD)}), lambda room: brain)
    chats.heard(ROOM, list(events), listed)
    await settled(chats)
    if then is not None:
        then(client, brain)
        await settled(chats)
    await chats.close()
    return client, brain


async def test_a_message_is_answered_in_its_room_in_order_with_the_senders_own_rights():
    client, brain = await heard(said("first"), said("second"))
    assert client.posted == [(ROOM, "re: first"), (ROOM, "re: second")]
    assert [(p, r) for _, p, r in brain.asked] == [(ALICE, "adult"), (ALICE, "adult")]
    _, brain = await heard(said("mine", sender=KID), asking=KID)
    assert brain.asked[0][1:] == (KID, access_for(Tier.RESTRICTED, None).profile)


async def test_nothing_is_asked_where_somebody_else_could_read_the_answer():
    client, brain = await heard(said("my diary?"), said("again?"), others=[KID])
    assert brain.asked == [] and client.posted == [(ROOM, NOT_ALONE_NOTICE)]


async def test_a_timer_set_in_the_chat_is_told_there_and_not_to_a_room_others_have_since_joined():
    def due(client, brain):
        brain.sink(ALICE, "timer", "Your timer is done.", None, 60)

    client, _ = await heard(said("set a timer"), then=due)
    assert client.posted[-1] == (ROOM, "Your timer is done.") and client.notified

    def joined_then_due(client, brain):
        client.others = [KID]
        due(client, brain)

    client, _ = await heard(said("set a timer"), then=joined_then_due)
    assert client.posted == [(ROOM, "re: set a timer")]


async def test_history_overlong_and_malformed_messages_are_not_turns():
    client, brain = await heard(said("yesterday", age_s=86_400), said("x" * 2001), said("odd", **{"m.relates_to": "x"}))
    assert [t for t, _, _ in brain.asked] == ["odd"] and client.posted[0] == (ROOM, TOO_LONG_NOTICE)


async def test_only_new_typed_messages_of_listed_people_are_turns():
    client, brain = await heard(
        said("own", sender=ME), said("who", sender="@stranger:x"), said("bot", msgtype="m.notice"), said("  "),
        said("edit", **{"m.relates_to": {"rel_type": "m.replace"}}), said("once", n="1"), said("once", n="1"))
    assert [t for t, _, _ in brain.asked] == ["once"] and len(client.posted) == 1
    _, brain = await heard(said("hi"), listed=lambda sender: False)
    assert brain.asked == []


async def test_an_encrypted_message_is_refused_out_loud_once_and_a_failed_turn_does_not_stop_the_next():
    client, brain = await heard(said("x", kind="m.room.encrypted"), said("y", kind="m.room.encrypted"), said("boom"), said("after"))
    assert client.posted == [(ROOM, ENCRYPTED_NOTICE), (ROOM, "re: after")]


async def test_the_watcher_hands_over_what_is_written_after_it_started_and_nothing_from_before(tmp_path):
    class Heard:
        def __init__(self) -> None:
            self.got: list = []

        def heard(self, room_id, events, listed=None):
            self.got += [(room_id, e["content"]["body"], listed) for e in events]

        async def close(self) -> None:
            pass

    def batch(token, body):
        return {"next_batch": token, "rooms": {"join": {LISTED: {"timeline": {"events": [said(body)]}}}}}

    hs = FakeHomeserver()
    hs.syncs = [batch("s1", "old"), batch("s2", "new")]
    async with serve(hs) as url:
        w = watcher(url)
        w._text = chats = Heard()
        await run_through(w, hs)
    assert chats.got == [(LISTED, "new", None)]


async def test_the_connection_is_closed_once_the_chat_goes_quiet_and_not_before():
    client, brain = Client(), Brain()
    chats = TextChats(client, ME, ParticipantDirectory({ALICE: ("alice", Role.ADULT)}), lambda room: brain, idle_s=100)
    with stopped_clock() as pass_time:
        chats.heard(ROOM, [said("hi")])
        await settled(chats)
        await pass_time(99)
        assert not brain.closed
        await pass_time(2)
        await settled(chats)
        assert brain.closed
    await chats.close()


async def test_typed_messages_are_asked_for_only_when_they_will_be_read():
    for text, expected in ((None, False), (TextChats(Client(), ME, ParticipantDirectory({}), lambda room: Brain()), True)):
        hs = FakeHomeserver()
        hs.syncs = [{"next_batch": "s1"}]
        async with serve(hs) as url:
            w = watcher(url)
            w._text = text
            asked = []
            sync = w._c.sync

            async def spy(*args, sync=sync, asked=asked, **kw):
                asked.append(kw.get("messages"))
                return await sync(*args, **kw)

            w._c.sync = spy
            await run_through(w, hs)
        assert asked[0] is expected


async def test_the_sync_filter_names_messages_when_they_are_wanted():
    from livekit_agent.matrix_client import MatrixClient

    client, seen = MatrixClient("http://127.0.0.1:1", "t"), []

    async def call(what, method, url, **kw):
        seen.append(json.loads(kw["params"]["filter"])["room"]["timeline"])
        return {}

    client._call = call
    await client.sync(None, 0, None)
    await client.sync(None, 0, None, messages=True)
    await client.close()
    assert "m.room.message" not in seen[0]["types"] and seen[0]["limit"] == 1
    assert {"m.room.message", "m.room.encrypted"} <= set(seen[1]["types"]) and seen[1]["limit"] == 20


async def test_in_a_direct_chat_learned_later_only_those_listed_for_it_are_heard(tmp_path):
    class Heard:
        def __init__(self) -> None:
            self.listed = []

        def heard(self, room_id, events, listed=None):
            self.listed.append(listed)

        async def close(self) -> None:
            pass

    hs = FakeHomeserver()
    hs.syncs = [{"next_batch": "s1"}, {"next_batch": "s2", "rooms": {"join": {DM: {}}}}]
    async with serve(hs) as url:
        w = dm_watcher(url, tmp_path)
        w._dm_rooms, w._text = [DM], (chats := Heard())
        await run_through(w, hs)
    assert chats.listed and chats.listed[0] is not None
    assert chats.listed[0]("@friend:example.test") and not chats.listed[0]("@other:example.test")


async def test_each_message_starts_the_quiet_time_again_also_one_that_was_refused():
    client, brain = Client(), Brain()
    chats = TextChats(client, ME, ParticipantDirectory({ALICE: ("alice", Role.ADULT)}), lambda room: brain, idle_s=300)
    with stopped_clock() as pass_time:
        chats.heard(ROOM, [said("one")])
        await settled(chats)
        await pass_time(200)
        client.others = [KID]
        chats.heard(ROOM, [said("refused")])
        await settled(chats)
        await pass_time(200)
        assert not brain.closed  # the first quiet time would be over by now
        await pass_time(150)
        await settled(chats)
        assert brain.closed
    await chats.close()


async def test_a_timer_message_notifies_and_an_answer_does_not():
    from livekit_agent.matrix_client import MatrixClient

    client, sent = MatrixClient("http://127.0.0.1:1", "t"), []

    async def call(what, method, url, **kw):
        sent.append(kw["json"]["msgtype"])
        return {}

    client._call = call
    await client.send_notice("!r:x", "a")
    await client.send_notice("!r:x", "b", notify=True)
    await client.close()
    assert sent == ["m.notice", "m.text"]
