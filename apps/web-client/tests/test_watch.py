"""The core tells a voice device whether a player it named is playing."""

import asyncio
from types import SimpleNamespace

from web_client import server


def test_it_is_told_each_change_and_three_failed_reads_count_as_not_playing(monkeypatch):
    monkeypatch.setattr(server, "WATCH_EVERY_S", 0)
    reads = iter([None, False, True, True, None, None, None, True])
    sent: list[bool] = []

    async def any_playing(players):
        assert players == ["media_player.den"]
        try:
            return next(reads)
        except StopIteration:
            raise asyncio.CancelledError from None

    async def send_msg(msg):
        sent.append(msg.on)

    conn = SimpleNamespace(cfg=SimpleNamespace(brain=SimpleNamespace(any_playing=any_playing)), watch=["media_player.den"],
                           send_msg=send_msg)

    async def case():
        try:
            await server.Connection.watch_players(conn)
        except asyncio.CancelledError:
            pass

    asyncio.run(case())
    assert sent == [False, True, False, True]


def test_one_failed_read_says_nothing_three_say_not_playing_and_a_raising_read_counts(monkeypatch):
    monkeypatch.setattr(server, "WATCH_EVERY_S", 0)
    reads = iter([True, None, None, True, None, None, RuntimeError("reset"), True])
    sent: list[tuple[int, bool]] = []
    count = [0]

    async def any_playing(players):
        try:
            got = next(reads)
        except StopIteration:
            raise asyncio.CancelledError from None
        count[0] += 1
        if isinstance(got, Exception):
            raise got
        return got

    async def send_msg(msg):
        sent.append((count[0], msg.on))

    conn = SimpleNamespace(cfg=SimpleNamespace(brain=SimpleNamespace(any_playing=any_playing)), watch=["media_player.den"],
                           send_msg=send_msg)

    async def case():
        try:
            await server.Connection.watch_players(conn)
        except asyncio.CancelledError:
            pass

    asyncio.run(case())
    assert sent == [(1, True), (7, False), (8, True)]
