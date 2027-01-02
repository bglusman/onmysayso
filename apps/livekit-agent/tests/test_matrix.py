"""The Matrix (Element Call) adapter against a fake homeserver and jwt service on loopback. No real homeserver, SFU,
device or network beyond 127.0.0.1; the LiveKit room is a fake."""

import asyncio
import contextlib
import hashlib
import json
import logging
import time
from typing import ClassVar

import pytest
from aiohttp import web
from fake_homeserver import BOT, DEVICE, ROOM, ROOM_V12, TOKEN, FakeHomeserver, bodies, event, member, power
from lkhelpers import ENV, FakeRoom
from onmysayso_voice.speakerid.livekit import ParticipantDirectory
from onmysayso_voice.speakerid.policy import Role, Tier

from livekit_agent import matrix_rtc as R
from livekit_agent.config import ConfigError, parse_config
from livekit_agent.matrix_call import (
    CallSession, MatrixIdentities, MembershipPublisher, NoKeyProvider, decide_join,
)
from livekit_agent.matrix_client import MatrixClient, MatrixError
from livekit_agent.matrix_config import doctor_findings, parse_matrix
from livekit_agent.matrix_main import check
from livekit_agent.matrix_watcher import Watcher

ALICE, KID = "@alice:example.test", "@kid:example.test"
RAW_M = {"homeserver_url": "https://matrix.example.test", "user_id": BOT, "device_id": DEVICE, "rooms": [ROOM]}


@contextlib.asynccontextmanager
async def serve(hs: FakeHomeserver):
    runner = web.AppRunner(hs.app())
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        await runner.cleanup()


async def until(pred, task=None):
    """Wait for the result itself, however slow the machine: the 30 s only end a test that would hang."""
    async with asyncio.timeout(30):
        while not pred():
            if task is not None and task.done():
                task.result()  # its own error says more than a time-out
                raise AssertionError("it ended before the result came")
            await asyncio.sleep(0.01)


def joined_call(hs):
    return any(x["json"] and x["json"].get("application") == "m.call" for x in hs.calls)


def requests(hs, end):
    return sum(x["path"].endswith(end) for x in hs.calls)


def mcfg(url="http://127.0.0.1:1", **kw):
    return parse_matrix({"matrix": {**RAW_M, "homeserver_url": url, **kw}})


def lk_cfg(raw_extra=None):
    from lkhelpers import RAW
    raw = {**RAW, "participants": {"adults": [ALICE]}, **(raw_extra or {})}
    return parse_config(raw, ENV)


# ---------------------------------------------------------------------------------------------- rules

def sha(parts):
    import base64
    return base64.b64encode(hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).digest()).decode().rstrip("=")


def test_livekit_identity_is_the_documented_hash_of_user_and_member_id():
    ids = R.livekit_identities(ALICE, "D1", "mid")
    assert sha([ALICE, "mid"]) in ids and sha([ALICE, "D1", "mid"]) in ids and f"{ALICE}:D1" in ids
    assert R._hash(["@a:x", "@a:x:D"]) == "vwtUUWkZhh3xHbhx19FKMiIERwHWNMUFPKuDux6Awk8"  # pinned: a change here breaks every identity lookup
    assert len(R._hash(["a"])) == 43 and "=" not in R._hash(["a"])  # sha256, unpadded base64


def test_members_come_from_authenticated_senders_not_from_content():
    forged = member(ALICE, "D1")
    forged["content"]["claimed_user_id"] = "@admin:example.test"
    forged["sender"] = "@mallory:example.test"
    left = event(R.CALL_MEMBER, KID, {}, "_k")
    expired = member("@old:example.test", "D", ts=1_000, expires=10)
    other_app = event(R.CALL_MEMBER, ALICE, {"application": "m.other", "device_id": "x"}, "k")
    bad = event(R.CALL_MEMBER, ALICE, {"application": "m.call"}, "k2")  # no device id
    joins = [event("m.room.member", u, {"membership": "join"}, u) for u in ("@mallory:example.test", ALICE, KID, "@old:example.test")]
    got = R.parse_members([*joins, forged, left, expired, other_app, bad, member(ALICE, "D2")], now_ms=2_000_000, default_ttl_ms=TTL)
    assert [(m.user_id, m.device_id) for m in got] == [("@mallory:example.test", "D1"), (ALICE, "D2")]


NOW = 5_000_000
JOINED = [event("m.room.member", ALICE, {"membership": "join"}, ALICE)]


def call_event(**content):
    c = {"application": "m.call", "device_id": "D", **content}
    return event(R.CALL_MEMBER, ALICE, c, "_k", ts=1_000_000)


TTL = 3_600_000  # the default lifetime given to an event that states none


@pytest.mark.parametrize("content,active", [
    ({"expires": 4_000_000}, True),            # ts + expires == now (5_000_000): still valid at the boundary
    ({"expires": 3_999_999}, False),           # one millisecond past
    ({"expires": "soon"}, False),              # a stated but unusable value is expired, never endless
    ({"expires": True}, False),
    ({"expires": float("inf")}, False),
    ({"expires": float("nan")}, False),
    ({"expires": -float("inf")}, False),
    ({"expires": -5}, False),
])
def test_expiry_boundaries_for_a_stated_expires(content, active):
    assert bool(R.parse_members([*JOINED, call_event(**content)], NOW, default_ttl_ms=TTL)) is active


@pytest.mark.parametrize("content", [{}, {"expires": None}])
def test_an_event_with_no_expires_is_live_for_as_long_as_its_sender_is_joined(content):
    """matrix-js-sdk types SessionMembershipData.expires as optional (src/matrixrtc/membershipData/session.ts); null counts as
    absent. A state event is the LATEST from its device by construction (one event per state key), so while the sender is
    joined it is the device's current membership however old it is: a long call must not read as empty."""
    ev = call_event(**content)
    assert R.parse_members([*JOINED, ev], 1_000_000 + 1, default_ttl_ms=TTL)
    assert R.parse_members([*JOINED, ev], 1_000_000 + 30 * 24 * 3_600_000, default_ttl_ms=TTL)  # a month later, still joined
    left = [event("m.room.member", ALICE, {"membership": "leave"}, ALICE)]
    assert not R.parse_members([*left, ev], 1_500_000, default_ttl_ms=TTL)          # kicked or left: gone at once


@pytest.mark.parametrize("big", [10**400, -(10**400)])
def test_a_huge_integer_expires_or_timestamp_is_expired_and_never_crashes_the_parser(big):
    assert R.parse_members([*JOINED, call_event(expires=big)], NOW, default_ttl_ms=TTL) == []
    ev = call_event()
    ev["origin_server_ts"] = big
    assert R.parse_members([*JOINED, ev], NOW, default_ttl_ms=TTL) == []


def test_the_hash_is_over_utf8_json_not_ascii_escaped_json():
    """Expected values are sha256 over the literal bytes serde_json writes (non-ASCII kept as UTF-8), computed outside this code."""
    assert R._hash(["@\u00e9:x", "d"]) == "aSlwdko/ytXkUfYCr+ZuV7cINGYdzWfdquNpcD9ywT8"
    assert R._hash(["@\u00e9:x", "d"]) != "akfKlc5dnD3oZNpB1hVGNvaE4QKQVVdKpHu4d2/Tk1Y"  # the \u00e9-escaped form


def test_an_errcode_with_control_characters_is_not_copied_into_the_error():
    e = MatrixError("x", 400, "M_BAD\n\x1b[31mFORGED log line")
    assert "\n" not in str(e) and "\x1b" not in str(e) and "FORGED" not in str(e)
    assert "M_LIMIT_EXCEEDED" in str(MatrixError("x", 429, "M_LIMIT_EXCEEDED"))


def test_an_event_without_a_timestamp_is_expired_and_a_sender_who_left_is_ignored():
    ev = call_event(expires=10**9)
    del ev["origin_server_ts"]
    assert R.parse_members([*JOINED, ev], NOW, default_ttl_ms=TTL) == []
    left = [event("m.room.member", ALICE, {"membership": "leave"}, ALICE)]
    assert R.parse_members([*left, call_event(expires=10**9)], NOW, default_ttl_ms=TTL) == []
    assert R.parse_members([call_event(expires=10**9)], NOW, default_ttl_ms=TTL) == []  # no m.room.member at all: not joined as far as we can tell


def test_an_account_cannot_claim_another_accounts_hashed_livekit_identity():
    alice = R.Member(ALICE, "D", "same-mid")
    mallory = R.Member("@mallory:example.test", "D", "same-mid")  # copies alice's device and membershipID
    idx = R.identity_index([alice, mallory])
    for ident in R.livekit_identities(ALICE, "D", "same-mid") - {f"{ALICE}:D"}:
        assert idx[ident] == ALICE
    assert idx[sha([ALICE, "same-mid"])] == ALICE and sha(["@mallory:example.test", "same-mid"]) in idx


def test_a_plain_livekit_identity_two_accounts_could_both_produce_belongs_to_neither():
    """The pre-hash form is ``user:device``: "@x:srv" + device "8448:D" and "@x:srv:8448" + device "D" give the same string.
    An identity that maps to more than one sender is rejected (unknown, restricted), never given to either."""
    a = R.Member("@x:srv", "8448:D", "m1")
    b = R.Member("@x:srv:8448", "D", "m2")
    idx = R.identity_index([a, b])
    assert "@x:srv:8448:D" not in idx
    assert idx[sha(["@x:srv", "m1"])] == "@x:srv" and idx[sha(["@x:srv:8448", "m2"])] == "@x:srv:8448"  # their hashes are theirs


def test_power_levels_decide_whether_we_may_send_the_membership_event():
    assert R.can_send_state([power(50)], BOT)
    assert not R.can_send_state([power(0)], BOT)
    assert not R.can_send_state([], BOT)  # no power-levels event: not assumed
    pl = event("m.room.power_levels", "@a:x", {"users": {BOT: 0}, "events": {R.CALL_MEMBER: 0}, "state_default": 50})
    assert R.can_send_state([pl], BOT)


def _create(version, sender=BOT, extra=None):
    content = {"room_version": version, **({"additional_creators": extra} if extra else {})}
    return event("m.room.create", sender, content)


def test_room_v12_creators_may_send_state_without_a_power_levels_entry():
    assert R.can_send_state([_create("12")], BOT)  # v12: no power-levels event needed, the creator has infinite power
    assert R.can_send_state([_create("12"), power(0)], BOT)  # their level in the event is irrelevant
    assert R.can_send_state([_create("12", "@admin:example.test", [BOT])], BOT)  # an additional creator
    assert not R.can_send_state([_create("12", "@admin:example.test")], BOT)  # not a creator
    assert not R.can_send_state([_create("12", "@admin:example.test"), power(0)], BOT)
    assert R.can_send_state([_create("12", "@admin:example.test"), power(50)], BOT)  # power levels still grant power to non-creators


@pytest.mark.parametrize("version,creator_power", [
    ("12", True), ("13", True), ("100", True), ("012", True),
    ("11", False), ("10", False), ("1", False), ("0", False),  # before v12 a creator is a user like any other
    (12, False), (None, False), ("", False), ("12 ", False), ("v12", False), ("12.0", False), ("-12", False),  # not a version string
    ("²", False), ("١٢", False),  # Unicode digits: str.isdigit() is true for them and int() may raise or accept them
    ("org.matrix.hydra.11", False),
])
def test_only_a_room_version_of_12_or_later_gives_its_creator_power(version, creator_power):
    assert R.can_send_state([_create(version)], BOT) is creator_power
    assert R.can_send_state([_create(version), power(50)], BOT)  # their own power-levels entry always still counts


def test_creator_power_ignores_a_create_event_that_is_not_the_room_create_state_event():
    odd = event("m.room.create", BOT, {"room_version": "12"}, key="x")
    assert not R.can_send_state([odd], BOT)
    assert not R.can_send_state([event("m.room.name", BOT, {"room_version": "12"})], BOT)
    assert not R.can_send_state([event("m.room.create", BOT, "not a dict")], BOT)


@pytest.mark.parametrize("extra,expected", [
    ([BOT], True), (["@x:example.test", BOT], True), ([None, 5, BOT], True),  # non-strings are skipped, not fatal
    (BOT, False), ({BOT: 1}, False), ([], False), (None, False), (["@x:example.test"], False),  # not a list of creators
])
def test_additional_creators_must_be_a_list_of_ids(extra, expected):
    create = event("m.room.create", "@admin:example.test", {"room_version": "12", "additional_creators": extra})
    assert R.can_send_state([create], BOT) is expected


def test_the_create_events_sender_counts_as_a_creator_even_without_additional_creators():
    assert R.can_send_state([_create("12", BOT)], BOT)
    assert not R.can_send_state([_create("12", BOT)], "@other:example.test")


def test_membership_contents_match_what_element_writes():
    c = R.legacy_content(BOT, DEVICE, [{"type": "m.livekit", "livekit_service_url": "wss://s"}], expires_ms=5, created_ts=7)
    assert c["application"] == "m.call" and c["call_id"] == "" and c["device_id"] == DEVICE and c["expires"] == 5
    assert c["foci_preferred"] == [{"type": "livekit", "livekit_service_url": "wss://s"}]  # always the legacy type name
    assert c["membershipID"] == f"{BOT}:{DEVICE}" and c["created_ts"] == 7
    assert R.state_key(BOT, DEVICE) == f"_{BOT}_{DEVICE}_m.call"
    s = R.sticky_content(BOT, DEVICE, [])
    assert s["msc4354_sticky_key"] == s["member"]["id"] and s["member"]["membership"] == "join"


# ---------------------------------------------------------------------------------------------- config

def test_matrix_defaults_are_encrypted_first_and_legacy():
    m = mcfg()
    assert m.allow_unencrypted_rooms is False and m.membership == "legacy" and m.jwt_mode == "homeserver"
    assert doctor_findings(m) == []


def test_a_homeserver_without_delayed_events_is_a_doctor_finding():
    flags = doctor_findings(mcfg(), delayed_events=False)
    assert len(flags) == 1 and "WARNING" in flags[0] and "delayed events" in flags[0]
    assert doctor_findings(mcfg(), delayed_events=True) == [] and doctor_findings(mcfg()) == []
    notes = doctor_findings(mcfg(membership="sticky"), delayed_events=False)
    assert len(notes) == 1 and notes[0].startswith("NOTE") and "sticky" in notes[0] and "verified default" not in notes[0]


def test_allowing_unencrypted_rooms_is_flagged_in_the_doctor_output():
    flags = doctor_findings(mcfg(allow_unencrypted_rooms=True))
    assert len(flags) == 1 and "WARNING" in flags[0] and "allow_unencrypted_rooms" in flags[0]


@pytest.mark.parametrize("patch,msg", [
    ({"allow_unencrypted_rooms": "maybe"}, "allow_unencrypted_rooms"),
    ({"rooms": []}, "at least one room"),
    ({"rooms": ["#alias:x"]}, "not a room id"),
    ({"user_id": "alice"}, "user_id"),
    ({"homeserver_url": "http://matrix.example.org"}, "https"),
    ({"membership": "other"}, "membership"),
    ({"jwt_mode": "service"}, "jwt_service_url"),
    ({"restart_ms": 20_000}, "restart_ms"),
    ({"sfu_url": "https://x"}, "sfu_url"),
    ({"fallback_expires_ms": 1000}, "fallback_expires_ms"),
    ({"jwt_mode": "service", "jwt_service_url": "http://jwt.public.example"}, "jwt_service_url must be https"),
    ({"sfu_url": "ws://sfu.public.example"}, "sfu_url must be wss"),
])
def test_bad_matrix_settings_are_rejected(patch, msg):
    with pytest.raises(ConfigError, match=msg):
        parse_matrix({"matrix": {**RAW_M, **patch}})


def test_service_and_sfu_urls_on_the_house_network_may_be_plain():
    m = mcfg(jwt_mode="service", jwt_service_url="http://192.0.2.5:8080", sfu_url="ws://192.0.2.5:7880")
    assert m.jwt_service_url == "http://192.0.2.5:8080" and m.sfu_url == "ws://192.0.2.5:7880"


def test_matrix_rooms_accept_v12_and_legacy_ids_and_reject_invalid_ids():
    assert mcfg(rooms=[ROOM_V12]).rooms == (ROOM_V12,)
    assert mcfg(rooms=[ROOM, ROOM_V12]).rooms == (ROOM, ROOM_V12)
    for bad in ("#alias:x", "", "   ", "!", "!room id", "!room\tid", "!a b:example.test",
                "room:example.test", "MADE-UP-ROOM-ID_0123456789_abcdefghijklmnop"):
        with pytest.raises(ConfigError, match="not a room id"):
            parse_matrix({"matrix": {**RAW_M, "rooms": [bad]}})


# ---------------------------------------------------------------------------------------------- client

async def test_client_discovers_transports_and_falls_back_to_the_well_known():
    hs = FakeHomeserver()
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        assert (await c.rtc_transports())[0]["livekit_service_url"] == "wss://sfu.example.test"
        hs.transports, hs.well_known = None, [{"type": "livekit", "livekit_service_url": "https://svc/livekit/jwt"}]
        assert (await c.rtc_transports())[0]["livekit_service_url"] == "https://svc/livekit/jwt"
        await c.close()


async def test_rtc_transports_accepts_stable_tuwunel_shape_and_normalizes_url_field():
    hs = FakeHomeserver.tuwunel()
    hs.well_known_status = 404
    hs.transports = [
        "not-a-dict",
        {"type": "other", "url": "wss://ignored.example.test"},
        {"type": "livekit"},
        {"type": "livekit", "url": 123},
        {"type": "livekit", "url": None},
        {"type": "livekit", "url": "wss://sfu1.example.test"},
        {"type": "m.livekit", "url": "wss://sfu2.example.test"},
        {"type": "livekit", "url": "wss://fallback.example.test", "livekit_service_url": "wss://preferred.example.test"},
    ]
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        got = await c.rtc_transports()
        assert [(t["type"], t["livekit_service_url"]) for t in got] == [
            ("livekit", "wss://sfu1.example.test"),
            ("m.livekit", "wss://sfu2.example.test"),
            ("livekit", "wss://preferred.example.test"),
        ]
        assert not [x for x in hs.calls if "well-known" in x["path"]]
        hs.transports_key = "rtc_transports"
        hs.transports = [{"type": "livekit", "url": "wss://legacy-key.example.test"}]
        got_legacy = await c.rtc_transports()
        assert [t["livekit_service_url"] for t in got_legacy] == ["wss://legacy-key.example.test"]
        await c.close()


@pytest.mark.parametrize("status", [404, 405])
async def test_rtc_transports_falls_back_to_well_known_on_404_and_405_with_url_field(status):
    hs = FakeHomeserver()
    hs.transports, hs.transports_status = None, status
    hs.well_known = [
        {"type": "other", "url": "wss://ignored.example.test"},
        {"type": "m.livekit", "url": "wss://wk-sfu.example.test"},
        {"type": "livekit", "livekit_service_url": "wss://wk-old.example.test"},
    ]
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        got = await c.rtc_transports()
        await c.close()
    assert [(t["type"], t["livekit_service_url"]) for t in got] == [
        ("m.livekit", "wss://wk-sfu.example.test"),
        ("livekit", "wss://wk-old.example.test"),
    ]


async def test_client_sends_the_documented_get_token_request_with_a_bearer_token():
    hs = FakeHomeserver()
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        assert await c.livekit_token(ROOM, R.SLOT_ID, "wss://sfu.example.test", "mid") == "jwt-for-test"
        await c.close()
    (call,) = bodies(hs, "/rtc/livekit/get_token")
    assert call["json"] == {"room_id": ROOM, "slot_id": "m.call#ROOM", "url": "wss://sfu.example.test", "member_id": "mid"}
    assert call["auth"] == f"Bearer {TOKEN}"


async def test_service_mode_sends_an_openid_token_to_the_service_not_the_access_token():
    hs = FakeHomeserver()
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        sfu, jwt = await c.service_token(url + "/svc", ROOM, R.SLOT_ID, BOT, DEVICE, "mid")
        await c.close()
    assert (sfu, jwt) == ("wss://sfu.example.test", "jwt-for-test")
    (call,) = bodies(hs, "/svc/get_token")
    assert call["auth"] is None and call["json"]["openid_token"]["access_token"] == "openid-token"
    assert call["json"]["member"] == {"id": "mid", "claimed_user_id": BOT, "claimed_device_id": DEVICE}


async def test_errors_name_the_call_and_status_but_never_the_token():
    hs = FakeHomeserver()
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        with pytest.raises(MatrixError) as e:
            await c.room_state("!unknown:example.test")
        await c.close()
    assert e.value.status == 403 and "room state" in str(e.value) and TOKEN not in str(e.value)
    with pytest.raises(MatrixError) as e2:
        await MatrixClient("http://127.0.0.1:1", TOKEN).whoami()
    assert e2.value.status == 0 and TOKEN not in str(e2.value)


async def test_sync_is_limited_to_the_allowlisted_rooms():
    hs = FakeHomeserver()
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        await c.sync(None, 1000, (ROOM,))
        await c.close()
    flt = json.loads(hs.calls[-1]["query"]["filter"])
    assert flt["room"]["rooms"] == [ROOM] and flt["presence"]["types"] == []
    wake = {"org.matrix.msc3401.call.member", "m.room.member", "m.room.encryption", "m.call.invite"}
    assert set(flt["room"]["timeline"]["types"]) == wake  # chat does not wake us; an encryption change does, and a call of the old kind, to say so
    assert set(flt["room"]["state"]["types"]) == {"org.matrix.msc3401.call.member", "m.room.encryption"}


# ---------------------------------------------------------------------------------------------- join decision

class Keys:
    async def e2ee_options(self, room_id):
        return object()


async def test_join_decision_never_prefers_the_unencrypted_path():
    assert not (await decide_join(ROOM, True, True, NoKeyProvider())).join  # encrypted, no keys: refused even if allowed
    assert not (await decide_join(ROOM, False, False, Keys())).join  # unencrypted needs the explicit flag
    d = await decide_join(ROOM, False, True, NoKeyProvider())
    assert d.join and d.encryption is None and "UNENCRYPTED" in d.reason
    d = await decide_join(ROOM, True, False, Keys())
    assert d.join and d.encryption is not None  # an encrypted room with a key provider joins, flag irrelevant


# ---------------------------------------------------------------------------------------------- membership

async def test_membership_schedules_the_delayed_leave_first_then_joins_then_keeps_it_alive_and_clears_on_stop():
    """Endpoint shapes follow MSC4140 (proposals/4140, "Unstable prefix") and matrix-js-sdk client.ts scheduleDelayedEvent /
    updateScheduledDelayedEvent (read 2026-12-17): PUT .../unstable/org.matrix.msc4140/rooms/{room}/delayed_event/{type}/{txn}
    with {delay_ms, content, state_key}; POST .../delayed_events/{delay_id}/{action}."""
    hs = FakeHomeserver()
    async with serve(hs) as url:
        m = mcfg(url, delayed_leave_ms=200, restart_ms=50)
        c = MatrixClient(url, TOKEN)
        pub = MembershipPublisher(c, m, ROOM, [{"type": "livekit", "livekit_service_url": "wss://s"}])
        await pub.start()
        await until(lambda: requests(hs, "/delayed_events/delay1/restart") >= 2)
        await pub.stop()
        await c.close()
    key = R.state_key(BOT, DEVICE)
    calls = [x for x in hs.calls if "/delayed_event/" in x["path"] or "/state/" in x["path"]]
    first = calls[0]
    assert first["path"].startswith("/_matrix/client/unstable/org.matrix.msc4140/rooms/") and "/delayed_event/" in first["path"]
    assert first["json"] == {"delay_ms": 200, "content": {}, "state_key": key}  # the delayed LEAVE is scheduled before anything else
    join = calls[1]
    assert join["path"].endswith("/state/org.matrix.msc3401.call.member/" + key) and join["json"]["application"] == "m.call"
    actions = [x["path"].rsplit("/", 1)[-1] for x in hs.calls if "/delayed_events/delay1/" in x["path"]]
    assert actions.count("restart") >= 2
    assert actions[-1] == "send"  # on stop the homeserver sends the scheduled leave itself, so no stale leave remains
    assert not pub.lost.is_set() and not pub.degraded


async def test_membership_is_reported_lost_after_repeated_keepalive_failures():
    hs = FakeHomeserver()
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        pub = MembershipPublisher(c, mcfg(url, delayed_leave_ms=200, restart_ms=20), ROOM, [])
        await pub.start()
        hs.fail_restart = True
        await asyncio.wait_for(pub.lost.wait(), 3)
        await pub.stop()
        await c.close()


async def test_sticky_membership_sends_a_sticky_event_and_a_leave():
    hs = FakeHomeserver()
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        pub = MembershipPublisher(c, mcfg(url, membership="sticky"), ROOM, [])
        await pub.start()
        await pub.stop()
        await c.close()
    sends = [x for x in hs.calls if "/send/m.rtc.member/" in x["path"]]
    assert [s["json"]["member"].get("membership") for s in sends] == ["join", "leave"]
    assert all(s["query"]["org.matrix.msc4354.sticky_duration_ms"] == "3600000" for s in sends)
    assert not [x for x in hs.calls if "delayed" in x["path"]]


async def test_the_join_is_refreshed_before_it_expires_and_a_sticky_one_before_its_shorter_lifetime():
    for membership, expires, advance, sends in (("legacy", 600_000, 301.0, "state"), ("sticky", 14_400_000, 1801.0, "send")):
        hs = FakeHomeserver()
        clk, looks = [10_000.0], []
        async with serve(hs) as url:
            c = MatrixClient(url, TOKEN)
            m = mcfg(url, membership=membership, membership_expires_ms=expires, delayed_leave_ms=200, restart_ms=20)
            pub = MembershipPublisher(c, m, ROOM, [], clock=lambda clk=clk, looks=looks: looks.append(1) or clk[0])
            await pub.start()
            seen = len(looks)
            await until(lambda seen=seen, looks=looks: len(looks) >= seen + 3)  # the keep-alive has looked at the clock again
            first = len(joins(hs, membership))
            clk[0] += advance  # past half the membership's lifetime (a sticky one lives at most an hour)
            await until(lambda hs=hs, membership=membership: len(joins(hs, membership)) >= 2)
            await pub.stop()
            await c.close()
        assert first == 1 and len(joins(hs, membership)) >= 2, (membership, sends)
        if membership == "legacy":
            stamps = [x["json"]["created_ts"] for x in joins(hs, membership)]
            assert stamps[1] > stamps[0]


def joins(hs, membership):
    if membership == "legacy":
        return [x for x in hs.calls if x["method"] == "PUT" and x["json"] and x["json"].get("application") == "m.call"]
    return [x for x in hs.calls if "/send/m.rtc.member/" in x["path"] and x["json"]["member"].get("membership") == "join"]


async def test_the_sticky_event_is_sent_with_a_lifetime_no_longer_than_the_membership_expiry_or_an_hour():
    hs = FakeHomeserver()
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        pub = MembershipPublisher(c, mcfg(url, membership="sticky", membership_expires_ms=900_000), ROOM, [])
        await pub.start()
        await pub.stop()
        await c.close()
    assert {x["query"]["org.matrix.msc4354.sticky_duration_ms"] for x in hs.calls if "/send/" in x["path"]} == {"900000"}


async def test_two_failed_restarts_are_survived_and_three_in_a_row_lose_the_membership():
    async def go(pattern):
        hs = FakeHomeserver()
        async with serve(hs) as url:
            c = MatrixClient(url, TOKEN)
            pub = MembershipPublisher(c, mcfg(url, delayed_leave_ms=200, restart_ms=20), ROOM, [])
            await pub.start()
            for fails in pattern:
                hs.fail_restart_n = fails
                await until(lambda: hs.fail_restart_n == 0 or pub.lost.is_set())
                # the next restart succeeds, and the one after it is only asked for once that answer was taken in
                seen = requests(hs, "/restart")
                await until(lambda seen=seen: requests(hs, "/restart") >= seen + 2 or pub.lost.is_set())
            lost = pub.lost.is_set()
            await pub.stop()
            await c.close()
            return lost

    assert await go([2]) is False
    assert await go([2, 2, 2]) is False  # a success in between resets the count
    assert await go([3]) is True


async def test_an_older_server_that_only_knows_the_delay_query_parameter_is_driven_the_older_way():
    """matrix-js-sdk falls back on M_UNRECOGNIZED to PUT {v3 state path}?org.matrix.msc4140.delay=N and to
    POST .../delayed_events/{id} with {"action": ...} in the body."""
    hs = FakeHomeserver()
    hs.delayed = "legacy"
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        pub = MembershipPublisher(c, mcfg(url, delayed_leave_ms=200, restart_ms=20), ROOM, [])
        await pub.start()
        await until(lambda: {"action": "restart"} in [x["json"] for x in hs.calls])
        await pub.stop()
        await c.close()
    sched = [x for x in hs.calls if x["query"].get("org.matrix.msc4140.delay")]
    assert sched and sched[0]["path"].startswith("/_matrix/client/v3/rooms/") and sched[0]["json"] == {}
    acts = [x["json"] for x in hs.calls if x["path"].endswith("/delayed_events/delay1")]
    assert {"action": "restart"} in acts and acts[-1] == {"action": "send"} and not pub.degraded


async def test_a_homeserver_without_delayed_events_gets_a_plain_short_lived_join_and_a_loud_warning(caplog):
    hs = FakeHomeserver()
    hs.delayed = "none"
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        m = mcfg(url, membership_expires_ms=14_400_000, fallback_expires_ms=40_000)
        pub = MembershipPublisher(c, m, ROOM, [], clock=lambda: 10_000.0)
        with caplog.at_level(logging.WARNING, logger="livekit_agent.matrix"):
            await pub.start()
        joins_sent = [x for x in hs.calls if x["method"] == "PUT" and x["json"] and x["json"].get("application") == "m.call"]
        await pub.stop()
        await c.close()
    assert pub.degraded and pub.lifetime_ms == 40_000 and joins_sent[0]["json"]["expires"] == 40_000
    assert "WARNING" in caplog.text and "delayed events" in caplog.text
    assert not [x for x in hs.calls if "delayed" in x["path"] and x["method"] != "GET"]  # nothing was scheduled
    assert [e for e in hs.state[ROOM] if e["type"] == R.CALL_MEMBER][0]["content"] == {}  # still cleared on stop


async def test_a_server_that_advertises_delayed_events_but_rejects_the_call_also_falls_back():
    hs = FakeHomeserver()
    hs.delayed = "legacy"
    orig = hs._put_state

    async def reject(req):
        if "org.matrix.msc4140.delay" in req.query:
            return web.json_response({"errcode": "M_UNRECOGNIZED"}, status=404)
        return await orig(req)

    hs._put_state = reject
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        pub = MembershipPublisher(c, mcfg(url), ROOM, [])
        await pub.start()
        await pub.stop()
        await c.close()
    assert pub.degraded


async def test_a_delayed_leave_that_cannot_be_sent_on_stop_is_cancelled_with_retries_after_the_plain_leave():
    hs = FakeHomeserver()
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        pub = MembershipPublisher(c, mcfg(url, delayed_leave_ms=2000, restart_ms=500), ROOM, [])
        await pub.start()
        hs.fail_restart_n = 3  # "send" fails, then the first two "cancel" attempts fail, the third succeeds
        await pub.stop()
        await c.close()
    acts = [x["path"].rsplit("/", 1)[-1] for x in hs.calls if "/delayed_events/delay1/" in x["path"]]
    assert acts[-4:] == ["send", "cancel", "cancel", "cancel"]
    key = R.state_key(BOT, DEVICE)
    assert [e for e in hs.state[ROOM] if e["state_key"] == key][0]["content"] == {}  # the plain leave was sent in between


async def test_the_client_talks_only_to_the_homeserver_and_the_configured_jwt_service():
    hs, other = FakeHomeserver(), FakeHomeserver()
    async with serve(hs) as url, serve(other) as other_url:
        c = MatrixClient(url, TOKEN, extra_hosts=[other_url])  # the configured jwt service host is allowed
        await c.whoami()
        with pytest.raises(MatrixError, match="refusing"):
            await c.service_token("http://evil.example/svc", ROOM, R.SLOT_ID, BOT, DEVICE, "mid")
        with pytest.raises(MatrixError, match="refusing"):
            await c._call("x", "GET", "http://127.0.0.1:1/_matrix/client/v3/account/whoami")  # another port is another host
        await c.close()
    assert not other.calls


async def test_a_redirect_is_an_error_and_the_token_is_never_sent_to_the_target():
    target = FakeHomeserver()
    async with serve(target) as target_url:
        async def redirect(req):
            raise web.HTTPTemporaryRedirect(target_url + "/_matrix/client/v3/account/whoami")

        class Redirecting:
            def app(self):
                a = web.Application()
                a.add_routes([web.get("/_matrix/client/v3/account/whoami", redirect)])
                return a

        async with serve(Redirecting()) as url:
            c = MatrixClient(url, TOKEN)
            with pytest.raises(MatrixError) as e:
                await c.whoami()
            await c.close()
    assert e.value.status == 307 and not target.calls


async def test_a_stale_delayed_leave_of_our_own_device_is_cancelled_on_start_and_other_ones_are_left_alone():
    hs = FakeHomeserver()
    key = R.state_key(BOT, DEVICE)
    hs.pending["old1"] = (ROOM, R.CALL_MEMBER, key, {})                      # ours, left by a crashed run
    hs.pending["other"] = (ROOM, R.CALL_MEMBER, "_@x:srv_Y_m.call", {})       # someone else's device
    hs.pending["msg"] = (ROOM, "m.room.message", "", {"body": "x"})           # not a membership at all
    hs.pending["otherroom"] = ("!other:example.test", R.CALL_MEMBER, key, {})   # the same key in another room
    hs.pending["othertype"] = (ROOM, "org.example.call.member", key, {})        # the same key under another event type
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        pub = MembershipPublisher(c, mcfg(url), ROOM, [])
        await pub.start()
        await pub.stop()
        await c.close()
    assert "old1" not in hs.pending and {"other", "msg", "otherroom", "othertype"} <= set(hs.pending)
    cancels = [x["path"] for x in hs.calls if x["path"].endswith("/delayed_events/old1/cancel")]
    assert len(cancels) == 1
    first_schedule = next(i for i, x in enumerate(hs.calls) if "/delayed_event/" in x["path"])
    assert hs.calls.index(next(x for x in hs.calls if x["path"].endswith("/old1/cancel"))) < first_schedule  # cancelled first


async def test_a_200_reply_without_a_delay_id_degrades_instead_of_aborting_the_join(caplog):
    hs = FakeHomeserver()
    hs.delay_reply_without_id = True
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        pub = MembershipPublisher(c, mcfg(url, fallback_expires_ms=40_000), ROOM, [], clock=lambda: 10_000.0)
        with caplog.at_level(logging.WARNING, logger="livekit_agent.matrix"):
            await pub.start()
        await pub.stop()
        await c.close()
    assert pub.degraded and pub.lifetime_ms == 40_000 and "delayed events" in caplog.text


async def test_the_degraded_membership_is_refreshed_as_a_fake_clock_moves():
    hs = FakeHomeserver()
    hs.delayed = "none"
    clk, looks = [10_000.0], []

    def clock():
        looks.append(1)
        return clk[0]

    async def kept_alive():  # it has looked at the clock again, more than once
        seen = len(looks)
        await until(lambda: len(looks) >= seen + 3)

    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        pub = MembershipPublisher(c, mcfg(url, fallback_expires_ms=40_000, restart_ms=20, delayed_leave_ms=100),
                                  ROOM, [], clock=clock)
        await pub.start()
        await kept_alive()
        assert len(joins(hs, "legacy")) == 1
        clk[0] += 19.0  # still inside the first half of the 40 s lifetime
        await kept_alive()
        assert len(joins(hs, "legacy")) == 1
        clk[0] += 2.0   # past half of it
        await until(lambda: len(joins(hs, "legacy")) >= 2)
        await kept_alive()
        assert len(joins(hs, "legacy")) == 2 and pub.degraded
        stamps = [x["json"]["created_ts"] for x in joins(hs, "legacy")]
        assert stamps[1] > stamps[0] and all(x["json"]["expires"] == 40_000 for x in joins(hs, "legacy"))
        await pub.stop()
        await c.close()


async def test_a_versions_endpoint_that_fails_is_treated_as_no_delayed_events_not_a_crash(caplog):
    hs = FakeHomeserver()

    async def broken(req):
        return web.json_response({"errcode": "M_UNKNOWN"}, status=500)

    hs._versions = broken
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        pub = MembershipPublisher(c, mcfg(url), ROOM, [])
        with caplog.at_level(logging.WARNING, logger="livekit_agent.matrix"):
            await pub.start()
        await pub.stop()
        await c.close()
    assert pub.degraded and "delayed events" in caplog.text


# ---------------------------------------------------------------------------------------------- identities

async def test_a_participant_is_the_account_its_membership_names_never_its_display_name():
    hs = FakeHomeserver()
    hs.state[ROOM] += [member(ALICE, "AD", mid="alice-mid"), member(KID, "KD")]
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        ids = MatrixIdentities(c, ROOM, ParticipantDirectory({ALICE: ("alice", Role.ADULT)}), (BOT, DEVICE), wait_s=0)
        await ids.refresh()
        a = await ids.resolve(sha([ALICE, "alice-mid"]))
        k = await ids.resolve(sha([KID, f"{KID}:KD"]))
        stranger = await ids.resolve("not-in-any-membership")
        own = await ids.resolve(sha([BOT, f"{BOT}:{DEVICE}"]))
        await c.close()
    assert (a.identity, a.ceiling) == (ALICE, Tier.ADULT)
    assert (k.identity, k.ceiling) == (KID, Tier.RESTRICTED)  # a member who is not in [participants] is unknown
    assert (stranger.identity, stranger.ceiling) == ("not-in-any-membership", Tier.RESTRICTED)
    assert own is None


async def test_a_participant_that_joins_before_its_membership_event_is_resolved_once_it_appears():
    hs = FakeHomeserver()
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        ids = MatrixIdentities(c, ROOM, ParticipantDirectory({ALICE: ("alice", Role.ADULT)}), (BOT, DEVICE), wait_s=3)
        task = asyncio.create_task(ids.resolve(sha([ALICE, f"{ALICE}:AD"])))
        await asyncio.sleep(0.2)
        hs.state[ROOM].append(member(ALICE, "AD"))
        s = await asyncio.wait_for(task, 5)
        await c.close()
    assert (s.identity, s.ceiling) == (ALICE, Tier.ADULT)


async def test_a_legacy_well_known_service_url_is_never_used_as_the_sfu_in_homeserver_mode():
    hs = FakeHomeserver()
    hs.transports, hs.well_known = None, [{"type": "livekit", "livekit_service_url": "https://svc.example.test/livekit/jwt"}]
    async with serve(hs) as url:
        s, _, _, connected, c = session_for(url, hs, allow_unencrypted_rooms=True)
        with pytest.raises(MatrixError, match="jwt_mode = service"):
            await asyncio.wait_for(s.run(), 5)
        await c.close()
    assert connected == [] and not bodies(hs, "/rtc/livekit/get_token")


async def test_the_published_transport_is_the_sfu_url_clients_discover_and_an_explicit_sfu_url_needs_no_discovery():
    hs = FakeHomeserver()
    hs.transports, hs.well_known_status = None, 404  # nothing advertised at all
    async with serve(hs) as url:
        s, _, core, connected, c = session_for(url, hs, allow_unencrypted_rooms=True, sfu_url="wss://override.example.test")
        task = asyncio.create_task(s.run())
        await until(lambda: connected, task)
        s.stop.set()
        await asyncio.wait_for(task, 5)
        await c.close()
    assert connected[0][0] == "wss://override.example.test"
    assert not [x for x in hs.calls if "transports" in x["path"] or "well-known" in x["path"]]  # no discovery attempted
    published = [x["json"]["foci_preferred"] for x in hs.calls if x["json"] and x["json"].get("application") == "m.call"]
    # the shape Element Call itself publishes for a native SFU; livekit_service_url would make Element miss our media
    assert published[0] == [{"type": "livekit", "url": "wss://override.example.test"}]


async def test_a_homeserver_advertising_nothing_is_an_error_naming_the_override():
    hs = FakeHomeserver()
    hs.transports, hs.well_known_status = None, 404
    async with serve(hs) as url:
        s, _, _, connected, c = session_for(url, hs, allow_unencrypted_rooms=True)
        with pytest.raises(MatrixError, match="matrix.sfu_url"):
            await s.run()
        await c.close()


# ---------------------------------------------------------------------------------------------- the call

class StubCore:
    def __init__(self):
        self.transports = []

    async def run(self, transport):
        self.transports.append(transport)
        await transport.join()
        await asyncio.Event().wait()


def session_for(url, hs, **kw):
    room, core = FakeRoom(), StubCore()
    cfg, m = lk_cfg(), mcfg(url, **{"delayed_leave_ms": 400, "restart_ms": 100, "resolve_wait_s": 0, **kw})
    connected = []

    async def connect(sfu, jwt, enc):
        connected.append((sfu, jwt, enc))
        return room

    c = MatrixClient(url, TOKEN)
    ids = MatrixIdentities(c, ROOM, cfg.participants, (BOT, DEVICE), 0)
    def build(_cfg, **kw):
        core.built_with = kw
        return core
    return CallSession(cfg, m, c, ROOM, ids, build, connect=connect), room, core, connected, c


async def test_an_unencrypted_call_is_joined_when_allowed_publishes_membership_and_clears_it_on_stop():
    hs = FakeHomeserver()
    async with serve(hs) as url:
        s, room, core, connected, c = session_for(url, hs, allow_unencrypted_rooms=True)
        task = asyncio.create_task(s.run())
        await until(lambda: joined_call(hs) and core.transports and room.published, task)
        assert connected == [("wss://sfu.example.test", "jwt-for-test", None)]
        assert core.transports and room.published  # the core runs on the LiveKit transport
        assert core.built_with == {"room": ROOM}  # the brain gets the room id (metadata.room: one memory session per room)
        live = [e for e in hs.state[ROOM] if e["type"] == R.CALL_MEMBER]
        assert live and live[0]["content"]["application"] == "m.call"
        s.stop.set()
        await asyncio.wait_for(task, 5)
        after = [e for e in hs.state[ROOM] if e["type"] == R.CALL_MEMBER]
        assert after[0]["content"] == {} and room.disconnected
        await c.close()


async def test_by_default_no_call_is_joined_and_nothing_is_written():
    hs = FakeHomeserver()
    async with serve(hs) as url:
        s, room, core, connected, c = session_for(url, hs)
        await asyncio.wait_for(s.run(), 5)
        await c.close()
    assert connected == [] and core.transports == [] and s.refused and not s.failed
    assert not [x for x in hs.calls if x["method"] in ("PUT", "POST")]
    assert not [x for x in hs.calls if "get_token" in x["path"]]  # not even an SFU token was requested


async def test_an_encrypted_room_is_refused_while_no_key_provider_exists_even_if_unencrypted_is_allowed():
    hs = FakeHomeserver()
    hs.state[ROOM].append(event("m.room.encryption", "@admin:example.test", {"algorithm": "m.megolm.v1.aes-sha2"}))
    async with serve(hs) as url:
        s, _, _, connected, c = session_for(url, hs, allow_unencrypted_rooms=True)
        await asyncio.wait_for(s.run(), 5)
        await c.close()
    assert connected == [] and not [x for x in hs.calls if x["method"] in ("PUT", "POST")]


async def test_no_call_is_joined_without_the_power_level_to_announce_it():
    hs = FakeHomeserver()
    hs.state[ROOM] = [power(bot_level=0)]
    async with serve(hs) as url:
        s, _, _, connected, c = session_for(url, hs, allow_unencrypted_rooms=True)
        await asyncio.wait_for(s.run(), 5)
        await c.close()
    assert connected == [] and s.refused  # no power to announce: refused, so the watcher does not keep retrying


async def test_a_v12_room_without_a_power_levels_entry_is_joined_by_its_creator():
    hs = FakeHomeserver()
    hs.state[ROOM] = [_create("12", BOT)]  # v12: no power-levels event at all; the creator may send state
    async with serve(hs) as url:
        s, _, _, connected, c = session_for(url, hs, allow_unencrypted_rooms=True)
        s._build_core = lambda _cfg, **_: QuickCore()  # the call is over at once; what matters is that the join was allowed
        await asyncio.wait_for(s.run(), 5)
        await c.close()
    assert connected and s.joined and not s.refused and not s.failed


async def test_a_v12_room_without_a_power_levels_entry_refuses_a_non_creator():
    hs = FakeHomeserver()
    hs.state[ROOM] = [_create("12", "@admin:example.test")]
    async with serve(hs) as url:
        s, _, _, connected, c = session_for(url, hs, allow_unencrypted_rooms=True)
        await asyncio.wait_for(s.run(), 5)
        await c.close()
    assert connected == [] and s.refused


@pytest.mark.parametrize("creator,can", [(BOT, True), ("@admin:example.test", False)])
async def test_check_credits_a_v12_creator_with_the_power_to_announce(creator, can):
    hs = FakeHomeserver()
    hs.state[ROOM] = [_create("12", creator)]
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        lines = await check(mcfg(url, allow_unencrypted_rooms=True), c)
        await c.close()
    room_line = next(x for x in lines if x.startswith((f"{ROOM}:", f"FAIL {ROOM}:")))
    assert (f"; can send {R.CALL_MEMBER}" in room_line) is can and (f"; cannot send {R.CALL_MEMBER}" in room_line) is not can
    assert room_line.startswith("FAIL ") is not can


class DyingCore:
    async def run(self, transport):
        await transport.join()
        raise ConnectionError("stt down: secret words")


async def test_a_core_that_dies_ends_the_call_is_logged_by_type_only_and_clears_the_membership(caplog):
    hs = FakeHomeserver()
    async with serve(hs) as url:
        s, room, _, _, c = session_for(url, hs, allow_unencrypted_rooms=True)
        s._build_core = lambda _cfg, **_: DyingCore()
        with caplog.at_level(logging.INFO, logger="livekit_agent.matrix"):
            await asyncio.wait_for(s.run(), 5)
        after = [e for e in hs.state[ROOM] if e["type"] == R.CALL_MEMBER]
        await c.close()
    assert s.failed and s.joined and room.disconnected and after[0]["content"] == {}
    assert "ConnectionError" in caplog.text and "secret words" not in caplog.text


async def test_a_lost_membership_ends_the_call_and_marks_it_failed():
    hs = FakeHomeserver()
    async with serve(hs) as url:
        s, room, core, _, c = session_for(url, hs, allow_unencrypted_rooms=True, delayed_leave_ms=200, restart_ms=20)
        task = asyncio.create_task(s.run())
        await until(lambda: joined_call(hs), task)
        hs.fail_restart = True
        await asyncio.wait_for(task, 5)
        await c.close()
    assert s.failed and room.disconnected


class QuickCore(StubCore):
    async def run(self, transport):
        await transport.join()  # returns at once: the call was over on the transport's side


async def test_a_core_that_returns_normally_ends_the_call_cleanly_clears_the_membership_and_is_not_a_failure():
    hs = FakeHomeserver()
    async with serve(hs) as url:
        s, room, _, _, c = session_for(url, hs, allow_unencrypted_rooms=True)
        s._build_core = lambda _cfg, **_: QuickCore()
        await asyncio.wait_for(s.run(), 5)
        after = [e for e in hs.state[ROOM] if e["type"] == R.CALL_MEMBER]
        await c.close()
    assert s.joined and not s.failed and not s.refused and room.disconnected and after[0]["content"] == {}


async def test_a_membership_that_cannot_be_published_ends_the_session_with_an_error_and_leaves_nothing_behind():
    hs = FakeHomeserver()

    async def deny(req):
        if req.method == "PUT" and "org.matrix.msc4140.delay" not in req.query and (await req.json()):
            return web.json_response({"errcode": "M_FORBIDDEN"}, status=403)
        return await orig(req)

    orig = hs._put_state
    hs._put_state = deny
    async with serve(hs) as url:
        s, room, core, connected, c = session_for(url, hs, allow_unencrypted_rooms=True)
        with pytest.raises(MatrixError):
            await asyncio.wait_for(s.run(), 5)
        await c.close()
    assert connected and room.disconnected and not s.joined  # the call was connected, then torn down again
    assert all(e["content"] == {} for e in hs.state[ROOM] if e["type"] == R.CALL_MEMBER)  # never announced (only the leave)


async def test_the_session_refreshes_who_may_be_heard_when_the_membership_changes():
    from lkhelpers import FakeSource, FakeStream, audio, participant
    hs = FakeHomeserver()
    alice_lk = sha([ALICE, "alice-mid"])
    hs.state[ROOM] += [member(ALICE, "AD", mid="alice-mid")]
    streams = []

    def stream_factory(track, **kw):
        st = FakeStream(track, **kw)
        streams.append(st)
        return st

    async with serve(hs) as url:
        s, room, core, connected, c = session_for(url, hs, allow_unencrypted_rooms=True)
        s._transport_kwargs = {"audio_stream": stream_factory, "audio_source": FakeSource, "make_track": lambda n, src: ("t", n, src)}
        task = asyncio.create_task(s.run())
        await until(lambda: room.handlers.get("track_subscribed"), task)
        room.emit("track_subscribed", *audio(), participant(alice_lk))
        await until(lambda: streams, task)
        assert len(streams) == 1 and not streams[0].closed
        await s.refresh()
        assert not streams[0].closed  # nothing changed: nothing happens
        hs.state[ROOM] = [e for e in hs.state[ROOM] if e["type"] != R.CALL_MEMBER]  # alice leaves the call...
        hs.left.add(ALICE)
        hs.state[ROOM].append(event("m.room.member", ALICE, {"membership": "leave"}, ALICE))
        await s.refresh()
        assert streams[0].closed  # ...and her stream is dropped
        s.stop.set()
        await asyncio.wait_for(task, 5)
        await c.close()


# ---------------------------------------------------------------------------------------------- watcher

class SpySession:
    created: ClassVar[list] = []
    ends = "stop"  # how run() ends: "stop" (waits for stop), "refuse" (returns at once), "crash" (raises)
    teardown_s = 0.0  # how long clearing the membership and disconnecting takes after stop

    def __init__(self, cfg, m, c, room_id, ids, build, keys):
        self.room_id, self.stop, self.failed, self.refused = room_id, asyncio.Event(), False, False
        self.refreshes = 0
        SpySession.created.append(self)

    async def refresh(self):
        self.refreshes += 1

    async def run(self):
        if SpySession.ends == "refuse":
            self.refused = True
            return
        if SpySession.ends == "crash":
            raise RuntimeError("boom")
        await self.stop.wait()
        await asyncio.sleep(SpySession.teardown_s)


def watcher(url, cooldown_s=60.0, sleep=asyncio.sleep, **kw):
    SpySession.created, SpySession.ends, SpySession.teardown_s = [], "stop", 0.0
    return Watcher(lk_cfg(), mcfg(url, **kw), MatrixClient(url, TOKEN), lambda c: None, session_factory=SpySession,
                   clock=lambda: 2_000.0, cooldown_s=cooldown_s, sleep=sleep)


async def test_a_call_starting_in_an_allowlisted_room_is_joined_and_left_when_empty():
    hs = FakeHomeserver()
    async with serve(hs) as url:
        w = watcher(url)
        await w.evaluate(ROOM)
        assert SpySession.created == []  # nobody in a call
        hs.state[ROOM].append(member(ALICE, "AD"))
        await w.evaluate(ROOM)
        await asyncio.sleep(0)
        assert [s.room_id for s in SpySession.created] == [ROOM] and w.in_calls == {ROOM}
        await w.evaluate(ROOM)
        assert len(SpySession.created) == 1  # not joined twice
        hs.state[ROOM] = [e for e in hs.state[ROOM] if e["type"] != R.CALL_MEMBER] + [event(R.CALL_MEMBER, ALICE, {}, "k")]
        await w.evaluate(ROOM)
        assert SpySession.created[0].stop.is_set()
        await w.shutdown()


async def test_our_own_membership_does_not_count_as_somebody_in_the_call():
    hs = FakeHomeserver()
    hs.state[ROOM].append(member(BOT, DEVICE))
    async with serve(hs) as url:
        w = watcher(url)
        await w.evaluate(ROOM)
        assert SpySession.created == []


async def test_a_room_outside_the_allowlist_is_never_joined():
    hs = FakeHomeserver()
    other = "!other:example.test"
    hs.state[other] = [power(), member(ALICE, "AD")]
    async with serve(hs) as url:
        w = watcher(url)
        await w.evaluate(other)
        assert SpySession.created == [] and not [c for c in hs.calls if other in c["path"]]


async def test_the_sync_loop_joins_only_after_a_sync_names_the_room_and_ignores_other_rooms():
    hs = FakeHomeserver()
    other = "!other:example.test"
    hs.state[other] = [power(), member(ALICE, "AD")]

    seen = {}

    def call_starts():
        seen["before_naming"] = len(SpySession.created)
        hs.state[ROOM].append(member(ALICE, "AD"))
        return {"next_batch": "s2", "rooms": {"join": {other: {}}}}  # a sync that names only ANOTHER room

    def names_the_room():
        seen["after_other_room_sync"] = len(SpySession.created)
        return {"next_batch": "s3", "rooms": {"join": {ROOM: {}}}}

    hs.syncs = [{"next_batch": "s1"}, call_starts, names_the_room]
    async with serve(hs) as url:
        w = watcher(url)
        await run_watcher(w, hs)
    assert seen == {"before_naming": 0, "after_other_room_sync": 0}  # the member existed but no sync had named the room
    assert [s.room_id for s in SpySession.created] == [ROOM]
    assert not [c for c in hs.calls if "!other:" in c["path"]]  # a room outside the allowlist is never even read
    reads = [i for i, c in enumerate(hs.calls) if c["path"].endswith(f"/rooms/{ROOM}/state")]
    syncs = [i for i, c in enumerate(hs.calls) if c["path"].endswith("/sync")]
    assert reads and syncs[0] < reads[0]  # the first sync (invites) comes before the first look at the rooms
    assert all(s.stop.is_set() for s in SpySession.created)


async def test_an_invite_to_an_allowlisted_room_is_accepted_and_one_to_any_other_room_is_ignored(caplog):
    hs = FakeHomeserver()
    hs.state.pop(ROOM)  # not joined yet: reading it is forbidden
    hs.syncs = [{"next_batch": "s1", "rooms": {"invite": {ROOM: {}, "!stranger:example.test": {}}}}]
    async with serve(hs) as url:
        w = watcher(url)
        with caplog.at_level(logging.INFO, logger="livekit_agent.matrix"):
            await run_watcher(w, hs)
    assert hs.joins == [ROOM] and "accepted the invite to allowlisted room" in caplog.text
    assert not [c for c in hs.calls if "stranger" in c["path"]]


async def test_a_failed_call_is_retried_when_the_cooldown_ends_without_any_new_event_but_a_refused_one_is_not():
    for ends, retried in (("crash", True), ("refuse", False)):
        hs = FakeHomeserver()
        hs.state[ROOM].append(member(ALICE, "AD"))
        async with serve(hs) as url:
            w = watcher(url, cooldown_s=0.2)
            w._clock = time.time  # a real clock: the cooldown is real time here
            SpySession.ends = ends
            await w.evaluate(ROOM)
            await until(lambda w=w: not w.in_calls)
            assert len(SpySession.created) == 1
            SpySession.ends = "stop"
            if retried:  # no sync event, no evaluate() call: only the watcher's own retry can start a session
                await until(lambda: len(SpySession.created) == 2)
            else:  # and a refused one has set nothing going that could
                assert not w._tasks and len(SpySession.created) == 1
            await w.shutdown()


async def test_a_call_that_starts_while_the_previous_one_is_tearing_down_is_joined_afterwards():
    hs = FakeHomeserver()
    hs.state[ROOM].append(member(ALICE, "AD"))
    async with serve(hs) as url:
        w = watcher(url)
        SpySession.teardown_s = 0.3
        await w.evaluate(ROOM)
        first = SpySession.created[0]
        hs.state[ROOM] = [e for e in hs.state[ROOM] if e["type"] != R.CALL_MEMBER]
        await w.evaluate(ROOM)  # everyone left: the first session is asked to end
        hs.state[ROOM].append(member(KID, "KD"))  # a new call starts while the old session is still unwinding
        await w.evaluate(ROOM)
        assert len(SpySession.created) == 1  # the old one is still counted as running
        await until(lambda: len(SpySession.created) == 2)
        assert first.stop.is_set() and len(SpySession.created) == 2  # joined once the old one finished, with no new event
        await w.shutdown()


@pytest.mark.parametrize("ends", ["crash", "refuse"])
async def test_a_failed_or_refused_join_is_not_retried_on_every_event_until_the_cooldown_passes(ends):
    hs = FakeHomeserver()
    hs.state[ROOM].append(member(ALICE, "AD"))
    now = [2_000.0]
    async with serve(hs) as url:
        w = watcher(url, cooldown_s=60)
        w._clock = lambda: now[0]
        SpySession.ends = ends
        await w.evaluate(ROOM)
        await until(lambda: not w.in_calls)
        for _ in range(5):  # a burst of room events right after
            await w.evaluate(ROOM)
        assert len(SpySession.created) == 1
        now[0] += 61
        await w.evaluate(ROOM)
        assert len(SpySession.created) == 2
        await w.shutdown()


async def test_check_reports_each_room_and_flags_the_unencrypted_switch():
    hs = FakeHomeserver()
    async with serve(hs) as url:
        m = mcfg(url, allow_unencrypted_rooms=True)
        c = MatrixClient(url, TOKEN)
        lines = await check(m, c)
        hs.whoami = {"user_id": "@other:example.test", "device_id": DEVICE}
        bad = await check(m, c)
        await c.close()
    assert any("WARNING" in x for x in lines) and any("would join" in x and "UNENCRYPTED" in x for x in lines)
    assert not any(x.startswith("FAIL") for x in lines)
    assert any(x.startswith("FAIL") and "different account" in x for x in bad)
    assert TOKEN not in "\n".join(lines + bad)


async def test_check_says_how_to_proceed_for_a_room_the_agent_has_not_joined_and_skips_discovery_with_an_sfu_url():
    hs = FakeHomeserver()
    hs.state.pop(ROOM)
    hs.transports, hs.well_known_status = None, 404
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        lines = await check(mcfg(url, sfu_url="wss://sfu.example.test"), c)
        await c.close()
    assert any("not joined yet" in x for x in lines) and not any(x.startswith("FAIL") for x in lines)
    assert any("matrix.sfu_url" in x for x in lines) and not [x for x in hs.calls if "transports" in x["path"]]


@pytest.mark.parametrize(("case", "code"), [("error", 1), ("no_right", 1), ("not_joined", 0), ("good", 0)])
async def test_check_exits_1_for_any_room_that_failed(tmp_path, monkeypatch, capsys, case, code):
    from livekit_agent import matrix_main
    hs = FakeHomeserver()
    if case == "no_right":
        hs.state[ROOM] = [_create("12", "@admin:example.test")]
    elif case == "not_joined":
        hs.state.pop(ROOM)
    if case == "error":
        async def broken(self, room):
            raise MatrixError(f"GET {room}/state answered 500", status=500)
        monkeypatch.setattr(MatrixClient, "room_state", broken)
    async with serve(hs) as url:
        site = write_site(tmp_path, url)
        for k, v in ENV.items():
            monkeypatch.setenv(k, v)
        monkeypatch.setenv("MATRIX_ACCESS_TOKEN", TOKEN)
        assert await matrix_main._run("check", site) == code
    failed = [x for x in capsys.readouterr().out.splitlines() if x.startswith("FAIL")]
    assert [x.startswith(f"FAIL {ROOM}:") for x in failed] == [True] * code


async def test_a_call_already_running_when_the_agent_starts_is_joined_by_the_first_pass():
    hs = FakeHomeserver()
    hs.state[ROOM].append(member(ALICE, "AD"))
    async with serve(hs) as url:
        w = watcher(url)
        task = asyncio.create_task(w.run())
        await until(lambda: SpySession.created, task)
        assert [s.room_id for s in SpySession.created] == [ROOM]  # no sync event named the room: only the first pass saw it
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_service_mode_goes_through_the_call_session_with_an_openid_token_and_publishes_the_service_url():
    hs = FakeHomeserver()
    async with serve(hs) as url:
        s, room, core, connected, c = session_for(url, hs, allow_unencrypted_rooms=True, jwt_mode="service", jwt_service_url=url + "/svc")
        task = asyncio.create_task(s.run())
        await until(lambda: joined_call(hs), task)
        s.stop.set()
        await asyncio.wait_for(task, 5)
        await c.close()
    assert connected == [("wss://sfu.example.test", "jwt-for-test", None)]
    (svc,) = bodies(hs, "/svc/get_token")
    assert svc["auth"] is None and svc["json"]["openid_token"]["access_token"] == "openid-token"
    assert not bodies(hs, "/rtc/livekit/get_token") and not [x for x in hs.calls if "transports" in x["path"]]
    published = [x["json"]["foci_preferred"] for x in hs.calls if x["json"] and x["json"].get("application") == "m.call"]
    assert published[0] == [{"type": "livekit", "livekit_service_url": url + "/svc"}]


@pytest.mark.parametrize("how", ["discovered", "service", "override_ok"])
async def test_a_cleartext_sfu_url_off_the_house_network_is_refused_wherever_it_comes_from(how):
    hs = FakeHomeserver()
    kw = {"allow_unencrypted_rooms": True}
    if how == "discovered":
        hs.transports = [{"type": "livekit", "livekit_service_url": "ws://sfu.public.example"}]
    elif how == "service":
        hs.svc_sfu_url = "ws://sfu.public.example"
    async with serve(hs) as url:
        if how == "service":
            kw.update(jwt_mode="service", jwt_service_url=url + "/svc")
        if how == "override_ok":
            hs.transports = [{"type": "livekit", "livekit_service_url": "ws://192.0.2.7:7880"}]  # house network: plain is fine
        s, _, _, connected, c = session_for(url, hs, **kw)
        task = asyncio.create_task(s.run())
        if how == "override_ok":
            await until(lambda: connected, task)
            s.stop.set()
            await asyncio.wait_for(task, 5)
            assert connected[0][0] == "ws://192.0.2.7:7880"
        else:
            with pytest.raises(MatrixError, match="wss"):
                await asyncio.wait_for(task, 5)
            assert connected == []
        await c.close()


def write_site(tmp_path, url, **matrix):
    from lkhelpers import RAW
    lines = [f"[{sec}]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in vals.items())
             for sec, vals in {**RAW, "matrix": {**RAW_M, "homeserver_url": url, **matrix}}.items()]
    p = tmp_path / "site.toml"
    p.write_text("\n".join(lines))
    return str(p)


async def test_the_access_token_comes_only_from_the_named_environment_variable(tmp_path, monkeypatch, capsys):
    from livekit_agent import matrix_main
    from livekit_agent.matrix_config import load_matrix
    hs = FakeHomeserver()
    async with serve(hs) as url:
        site = write_site(tmp_path, url, access_token_env="MY_MATRIX_TOKEN")
        for k, v in ENV.items():
            monkeypatch.setenv(k, v)
        monkeypatch.delenv("MY_MATRIX_TOKEN", raising=False)
        monkeypatch.delenv("MATRIX_ACCESS_TOKEN", raising=False)
        with pytest.raises(ConfigError, match="MY_MATRIX_TOKEN"):
            load_matrix(site)
        monkeypatch.setenv("MATRIX_ACCESS_TOKEN", "the-wrong-variable")  # the default name must not be consulted
        with pytest.raises(ConfigError, match="MY_MATRIX_TOKEN"):
            load_matrix(site)
        monkeypatch.setenv("MY_MATRIX_TOKEN", TOKEN)
        assert await matrix_main._run("check", site) == 0
    assert {c["auth"] for c in hs.calls if c["auth"]} == {f"Bearer {TOKEN}"}
    out = capsys.readouterr().out
    assert "would NOT join" in out and TOKEN not in out  # default config: unencrypted rooms are not joined


async def test_sigterm_ends_the_run_cleanly_through_the_watchers_shutdown():
    import os
    import signal

    from livekit_agent.matrix_main import run_until_signal
    state = {}

    async def work():
        state["started"] = True  # only now is the signal sure to be caught
        try:
            await asyncio.sleep(30)
        finally:
            state["cleaned"] = True

    async def poke():
        await until(lambda: "started" in state)
        os.kill(os.getpid(), signal.SIGTERM)

    previous = signal.signal(signal.SIGTERM, lambda *a: state.setdefault("unhandled", True))  # never kill the test runner
    try:
        poker = asyncio.create_task(poke())
        assert await asyncio.wait_for(run_until_signal(work()), 5) == 0
        await poker
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert state == {"started": True, "cleaned": True}


async def test_the_session_stops_the_core_before_it_clears_the_membership_and_leaves_the_call():
    hs = FakeHomeserver()
    order = []
    async with serve(hs) as url:
        s, room, core, connected, c = session_for(url, hs, allow_unencrypted_rooms=True)
        orig_stop = MembershipPublisher.stop

        async def spy_stop(self):
            order.append("membership cleared")
            await orig_stop(self)

        async def disconnect():
            order.append("disconnected")

        class Core(StubCore):
            async def run(self, transport):
                try:
                    await super().run(transport)
                finally:
                    order.append("core stopped")

        s._build_core = lambda _cfg, **_: Core()
        room.disconnect = disconnect
        MembershipPublisher.stop = spy_stop
        try:
            task = asyncio.create_task(s.run())
            await until(lambda: joined_call(hs), task)
            s.stop.set()
            await asyncio.wait_for(task, 5)
        finally:
            MembershipPublisher.stop = orig_stop
        await c.close()
    assert order == ["core stopped", "membership cleared", "disconnected"]


async def test_a_running_call_is_asked_to_refresh_who_is_in_it_on_every_wake_up_for_its_room():
    hs = FakeHomeserver()
    hs.state[ROOM].append(member(ALICE, "AD"))
    async with serve(hs) as url:
        w = watcher(url)
        await w.evaluate(ROOM)
        await w.evaluate(ROOM)
        await w.evaluate(ROOM)
        assert SpySession.created[0].refreshes == 2  # the first evaluate started it; the next two refreshed
        await w.shutdown()


async def test_failed_attempts_are_retried_with_a_growing_delay_up_to_a_cap():
    hs = FakeHomeserver()
    hs.state[ROOM].append(member(ALICE, "AD"))
    delays, clk = [], [2_000.0]

    async def fake_sleep(d):
        if d > 0:
            delays.append(d)
            clk[0] += d  # the retry delay passes on the watcher's clock
            await asyncio.sleep(0.01)

    async with serve(hs) as url:
        w = watcher(url, cooldown_s=10.0, sleep=fake_sleep)
        w._clock = lambda: clk[0]
        w._max_backoff_s = 50.0
        SpySession.ends = "crash"
        await w.evaluate(ROOM)
        await until(lambda: len(delays) >= 6)
        await w.shutdown()
    assert delays[:6] == [10.0, 20.0, 40.0, 50.0, 50.0, 50.0]


async def test_a_room_that_could_not_be_read_is_retried_and_joined_without_a_new_event():
    hs = FakeHomeserver()
    hs.state[ROOM].append(member(ALICE, "AD"))
    real_get = hs._get_state
    fails = {"n": 2}

    async def flaky(req):
        if fails["n"] > 0:
            fails["n"] -= 1
            return web.json_response({"errcode": "M_UNKNOWN"}, status=500)
        return await real_get(req)

    hs._get_state = flaky
    async with serve(hs) as url:
        async def quick(d):
            await asyncio.sleep(0.01)

        w = watcher(url, cooldown_s=0.01, sleep=quick)
        await w.evaluate(ROOM)
        assert SpySession.created == []
        await until(lambda: SpySession.created)
        assert [s.room_id for s in SpySession.created] == [ROOM]
        await w.shutdown()


async def test_an_unreadable_room_is_retried_with_a_doubling_delay_up_to_the_cap():
    hs = FakeHomeserver()
    hs.state[ROOM].append(member(ALICE, "AD"))

    async def forbidden(req):
        return web.json_response({"errcode": "M_FORBIDDEN"}, status=403)

    hs._get_state = forbidden
    delays = []

    async def fake_sleep(d):
        delays.append(d)
        await asyncio.sleep(0.005)

    async with serve(hs) as url:
        w = watcher(url, cooldown_s=10.0, sleep=fake_sleep)
        w._max_backoff_s = 50.0
        await w.evaluate(ROOM)
        await until(lambda: len(delays) >= 6)
        await w.shutdown()
    assert delays[:6] == [10.0, 20.0, 40.0, 50.0, 50.0, 50.0]


async def test_a_failure_in_one_room_never_stops_the_watcher_or_the_other_rooms():
    other = "!other:example.test"
    hs = FakeHomeserver()
    hs.state[ROOM].append(member(ALICE, "AD"))
    hs.state[other] = [power(), member(ALICE, "AD")]
    async with serve(hs) as url:
        w = watcher(url)
        w._m = mcfg(url, rooms=[ROOM, other])
        real = R.parse_members

        calls = []

        def boom(state, now, **kw):
            calls.append(1)
            if len(calls) == 1:
                raise OverflowError("int too large")  # the first room's parse blows up
            return real(state, now, **kw)

        R.parse_members = boom
        try:
            await w.evaluate_all()  # the first room blows up; the second must still be evaluated
        finally:
            R.parse_members = real
        await asyncio.sleep(0)
        assert [s.room_id for s in SpySession.created] == [other]  # the second room was still evaluated and joined
        await w.shutdown()


async def test_a_room_that_becomes_encrypted_mid_call_ends_the_call_when_no_key_provider_exists():
    hs = FakeHomeserver()
    async with serve(hs) as url:
        s, room, core, connected, c = session_for(url, hs, allow_unencrypted_rooms=True)
        task = asyncio.create_task(s.run())
        await until(lambda: s.joined, task)
        await s.refresh()
        assert not s.stop.is_set()  # still unencrypted: the call goes on
        hs.state[ROOM].append(event("m.room.encryption", "@admin:example.test", {"algorithm": "m.megolm.v1.aes-sha2"}))
        await s.refresh()
        assert s.stop.is_set() and s.refused
        await asyncio.wait_for(task, 5)
        await c.close()
    assert room.disconnected


async def test_a_dropped_account_is_not_heard_again_when_its_microphone_comes_back_until_a_membership_explains_it():
    from onmysayso_voice.speakerid.policy import Tier
    from onmysayso_voice.transport import Speaker
    from lkhelpers import FakeSource, FakeStream, audio, participant
    from livekit_agent.lk_transport import LiveKitTransport
    explained = {"lk-a": Speaker("@a:x", Tier.ADULT)}

    async def resolve(ident):
        return explained.get(ident) or Speaker(ident, Tier.RESTRICTED)

    room, streams = FakeRoom(), []

    def factory(track, **kw):
        st = FakeStream(track, **kw)
        streams.append(st)
        return st

    t = LiveKitTransport(room, resolve, agent_identity="x", audio_stream=factory, audio_source=FakeSource,
                         make_track=lambda n, s: ("track", n, s))
    await t.join()
    mic = audio()
    room.emit("track_subscribed", *mic, participant("lk-a"))
    await asyncio.sleep(0.05)
    await t.reconcile({}.get)  # a's membership is gone: dropped
    await asyncio.sleep(0.05)
    assert streams[0].closed
    room.emit("track_subscribed", *audio(), participant("lk-a"))  # the microphone comes back (republished)
    await asyncio.sleep(0.05)
    assert len(streams) == 1  # not heard again, not even as an unknown restricted speaker
    await t.reconcile(explained.get)  # the account is a member again
    await asyncio.sleep(0.05)
    assert len(streams) == 2 and not streams[1].closed


async def test_a_reopened_stream_whose_participant_leaves_before_it_is_announced_is_closed_not_leaked():
    from onmysayso_voice.speakerid.policy import Tier
    from onmysayso_voice.transport import Speaker
    from lkhelpers import FakeSource, FakeStream, audio, participant
    from livekit_agent.lk_transport import LiveKitTransport

    async def resolve(ident):
        return Speaker(ident, Tier.RESTRICTED)

    room, streams = FakeRoom(), []

    def factory(track, **kw):
        st = FakeStream(track, **kw)
        streams.append(st)
        return st

    t = LiveKitTransport(room, resolve, agent_identity="x", audio_stream=factory, audio_source=FakeSource,
                         make_track=lambda n, s: ("track", n, s))
    await t.join()
    room.emit("track_subscribed", *audio(), participant("lk-u"))
    await asyncio.sleep(0.05)
    await t.reconcile({"lk-u": Speaker("@u:x", Tier.ADULT)}.get)  # reopen as @u ...
    room.emit("participant_disconnected", participant("lk-u"))    # ... and the participant leaves before it is announced
    await asyncio.sleep(0.1)
    assert all(s.closed for s in streams)                            # nothing leaked, no KeyError
    got = []
    it = t.streams()
    t._new.put_nowait(None)
    async for sp in it:
        got.append(sp)
    assert [g.speaker.identity for g in got] == ["lk-u"]  # only the original announcement; no second stream for a gone participant


async def test_a_stale_reopened_stream_is_closed_and_never_announced_when_the_microphone_is_republished_first():
    from onmysayso_voice.speakerid.policy import Tier
    from onmysayso_voice.transport import Speaker
    from lkhelpers import FakeSource, FakeStream, audio, participant

    from livekit_agent.lk_transport import LiveKitTransport

    async def resolve(ident):
        return Speaker(ident, Tier.RESTRICTED)

    room, streams = FakeRoom(), []

    def factory(track, **kw):
        st = FakeStream(track, **kw)
        streams.append(st)
        return st

    t = LiveKitTransport(room, resolve, agent_identity="x", audio_stream=factory, audio_source=FakeSource,
                         make_track=lambda n, s: ("track", n, s))
    await t.join()
    room.emit("track_subscribed", *audio(), participant("lk-u"))
    await asyncio.sleep(0.05)
    await t.reconcile({"lk-u": Speaker("@u:x", Tier.ADULT)}.get)   # reopens (stream 2), announce pending
    room.emit("track_subscribed", *audio(), participant("lk-u"))   # the mic is republished before that announce runs (stream 3)
    await asyncio.sleep(0.1)
    assert streams[1].closed and not streams[2].closed             # the stale reopened stream is closed
    t._new.put_nowait(None)
    announced = [sp.speaker.identity async for sp in t.streams()]
    assert announced.count("@u:x") == 0 and len(announced) == 2    # the original and the republished one; never the stale one


async def test_an_encryption_event_alone_wakes_the_running_call_and_makes_it_leave():
    hs = FakeHomeserver()
    hs.state[ROOM].append(member(ALICE, "AD"))  # somebody else is in the call, so it is "running and present"
    room, core = FakeRoom(), StubCore()
    sessions = []

    async def connect(sfu, jwt, enc):
        return room

    def factory(cfg, m, c, room_id, ids, build, keys):
        s = CallSession(cfg, m, c, room_id, ids, lambda _c, **_: core, keys, connect=connect)
        sessions.append(s)
        return s

    def becomes_encrypted():
        hs.state[ROOM].append(event("m.room.encryption", "@admin:example.test", {"algorithm": "m.megolm.v1.aes-sha2"}))
        return {"next_batch": "s2", "rooms": {"join": {ROOM: {}}}}  # the ONLY thing that changed in the room

    hs.syncs = [{"next_batch": "s1"}]
    async with serve(hs) as url:
        w = Watcher(lk_cfg(), mcfg(url, allow_unencrypted_rooms=True, delayed_leave_ms=400, restart_ms=100, resolve_wait_s=0),
                    MatrixClient(url, TOKEN), lambda c: None, session_factory=factory, clock=time.time)
        task = asyncio.create_task(w.run())
        await until(lambda: sessions and sessions[0].joined, task)
        hs.syncs.append(becomes_encrypted)  # only now: the call is running when the room turns encrypted
        await until(lambda: sessions[0].stop.is_set() and room.disconnected, task)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert sessions and sessions[0].joined and sessions[0].stop.is_set() and sessions[0].refused
    assert room.disconnected


async def test_a_participant_that_leaves_while_its_identity_is_being_resolved_is_never_announced():
    from onmysayso_voice.speakerid.policy import Tier
    from onmysayso_voice.transport import Speaker
    from lkhelpers import FakeSource, FakeStream, audio, participant

    from livekit_agent.lk_transport import LiveKitTransport
    release = asyncio.Event()

    async def slow_resolve(ident):
        await release.wait()
        return Speaker(ident, Tier.RESTRICTED)

    room, streams = FakeRoom(), []

    def factory(track, **kw):
        st = FakeStream(track, **kw)
        streams.append(st)
        return st

    t = LiveKitTransport(room, slow_resolve, agent_identity="x", audio_stream=factory, audio_source=FakeSource,
                         make_track=lambda n, s: ("track", n, s))
    await t.join()
    room.emit("track_subscribed", *audio(), participant("lk-u"))
    await asyncio.sleep(0.05)
    room.emit("participant_disconnected", participant("lk-u"))  # gone while the lookup is still pending
    release.set()
    await asyncio.sleep(0.1)
    t._new.put_nowait(None)
    assert [sp async for sp in t.streams()] == [] and streams[0].closed


async def test_a_dropped_account_that_leaves_the_call_is_forgotten_so_a_later_join_is_not_blocked_or_resurrected():
    from onmysayso_voice.speakerid.policy import Tier
    from onmysayso_voice.transport import Speaker
    from lkhelpers import FakeSource, FakeStream, audio, participant

    from livekit_agent.lk_transport import LiveKitTransport
    explained = {"lk-a": Speaker("@a:x", Tier.ADULT)}

    async def resolve(ident):
        return explained.get(ident) or Speaker(ident, Tier.RESTRICTED)

    room, streams = FakeRoom(), []

    def factory(track, **kw):
        st = FakeStream(track, **kw)
        streams.append(st)
        return st

    t = LiveKitTransport(room, resolve, agent_identity="x", audio_stream=factory, audio_source=FakeSource,
                         make_track=lambda n, s: ("track", n, s))
    await t.join()
    room.emit("track_subscribed", *audio(), participant("lk-a"))
    await asyncio.sleep(0.05)
    await t.reconcile({}.get)                                   # dropped: its membership is gone
    room.emit("participant_disconnected", participant("lk-a"))  # and it leaves the call for good
    assert t._dropped == {}
    await t.reconcile(explained.get)                            # a later explanation must not resurrect a dead track
    await asyncio.sleep(0.05)
    assert len(streams) == 1
    room.emit("track_subscribed", *audio(), participant("lk-a"))  # a fresh join is a fresh participant
    await asyncio.sleep(0.05)
    assert len(streams) == 2 and not streams[1].closed


async def test_a_microphone_republished_while_the_first_lookup_is_pending_is_announced_once():
    from onmysayso_voice.speakerid.policy import Tier
    from onmysayso_voice.transport import Speaker
    from lkhelpers import FakeSource, FakeStream, audio, participant

    from livekit_agent.lk_transport import LiveKitTransport
    release = asyncio.Event()

    async def slow_resolve(ident):
        await release.wait()
        return Speaker(ident, Tier.RESTRICTED)

    room, streams = FakeRoom(), []

    def factory(track, **kw):
        st = FakeStream(track, **kw)
        streams.append(st)
        return st

    t = LiveKitTransport(room, slow_resolve, agent_identity="x", audio_stream=factory, audio_source=FakeSource,
                         make_track=lambda n, s: ("track", n, s))
    await t.join()
    room.emit("track_subscribed", *audio(), participant("lk-u"))
    await asyncio.sleep(0.05)
    room.emit("track_subscribed", *audio(), participant("lk-u"))  # republished before the first lookup finished
    release.set()
    await asyncio.sleep(0.1)
    t._new.put_nowait(None)
    announced = [sp async for sp in t.streams()]
    assert len(announced) == 1 and streams[0].closed and not streams[1].closed  # one live stream, the newest


# ---------------------------------------------------------------------------------------------- direct-message calls

DM = "!dm:example.test"
FRIEND = "@friend:example.test"


def dm_invite(sender=FRIEND, direct=True, room=DM):
    return {"next_batch": "s1", "rooms": {"invite": {room: {"invite_state": {"events": [
        {"type": "m.room.member", "sender": sender, "state_key": BOT, "content": {"membership": "invite", "is_direct": direct}}]}}}}}


def dm_watcher(url, tmp_path, accept=(FRIEND,), auto=True, **kw):
    w = watcher(url, accept_dm_from=list(accept), dm_auto_allow=auto, **kw)
    w._state_path = tmp_path / "matrix-dm-rooms.json"
    w._load_learned()
    return w


async def run_watcher(w, hs, done=lambda: True):
    """Run the watcher until it has handled every scripted sync (only then does it ask for the next one) and until
    ``done``, then stop it and close its connection."""
    wanted = requests(hs, "/sync") + len(hs.syncs) + 1
    task = asyncio.create_task(w.run())
    await until(lambda: requests(hs, "/sync") >= wanted and done(), task)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    await w._c.close()


def test_dm_settings_default_to_off_and_are_validated():
    m = mcfg()
    assert m.accept_dm_from == () and m.dm_auto_allow is False and m.display_name is None
    m = mcfg(accept_dm_from=[FRIEND], dm_auto_allow=True, display_name="Librarian")
    assert m.accept_dm_from == (FRIEND,) and m.dm_auto_allow and m.display_name == "Librarian"
    with pytest.raises(ConfigError, match="accept_dm_from"):
        mcfg(accept_dm_from=["friend"])
    with pytest.raises(ConfigError, match="dm_auto_allow"):
        mcfg(dm_auto_allow="maybe")


async def test_a_direct_invite_from_a_listed_account_is_accepted_and_the_room_learned(tmp_path):
    hs = FakeHomeserver()
    hs.syncs = [dm_invite()]
    async with serve(hs) as url:
        w = dm_watcher(url, tmp_path)
        await run_watcher(w, hs)
        assert hs.joins == [DM] and DM in w.rooms
        again = dm_watcher(url, tmp_path)  # a restart: remembered from the state file, not from the site file
        assert DM in again.rooms and DM not in mcfg(url).rooms
        hs.state[DM].append(member(FRIEND, "BD"))
        await again.evaluate(DM)
        assert [s.room_id for s in SpySession.created] == [DM]  # a call in the DM is joined like one in a listed room
        await again.shutdown()
    assert json.loads((tmp_path / "matrix-dm-rooms.json").read_text())["dm_rooms"] == [DM]


@pytest.mark.parametrize("sender,direct,accept,auto", [
    ("@mallory:example.test", True, (FRIEND,), True),  # not a listed account
    (FRIEND, False, (FRIEND,), True),                    # a listed account, but not a direct chat
    (FRIEND, True, (), True),                           # the default: nobody is listed
    (FRIEND, True, (FRIEND,), False),                    # listed, but rooms are not learned automatically
])
async def test_other_invites_are_not_accepted(tmp_path, sender, direct, accept, auto):
    hs = FakeHomeserver()
    hs.syncs = [dm_invite(sender, direct)]
    async with serve(hs) as url:
        hs.state[DM] = [power(), member(FRIEND, "FD")]  # a call is on: a watcher that had learned the room would join it
        w = dm_watcher(url, tmp_path, accept=accept, auto=auto)
        await run_watcher(w, hs)
        assert hs.joins == [] and DM not in w.rooms
        after = dm_watcher(url, tmp_path, accept=accept, auto=auto)  # a stopped watcher evaluates nothing: ask a new one
        await after.evaluate(DM)
        assert SpySession.created == [] and not [c for c in hs.calls if DM in c["path"]]
        await after.shutdown()


async def test_an_encrypted_direct_chat_is_refused_with_one_explanation_in_the_room(tmp_path):
    hs = FakeHomeserver()
    hs.state[DM] = [power(), event("m.room.encryption", FRIEND, {"algorithm": "m.megolm.v1.aes-sha2"})]
    hs.syncs = [dm_invite(), dm_invite()]
    async with serve(hs) as url:
        w = dm_watcher(url, tmp_path)
        await run_watcher(w, hs)
        notes = [c for c in hs.calls if c["method"] == "PUT" and f"/rooms/{DM}/send/m.room.message/" in c["path"]]
        assert DM not in w.rooms and len(notes) == 1  # asked twice, told once
        assert notes[0]["json"]["msgtype"] == "m.notice" and "encrypted" in notes[0]["json"]["body"]
        again = dm_watcher(url, tmp_path)
        hs.syncs = [dm_invite()]
        await run_watcher(again, hs)
        assert len([c for c in hs.calls if "/send/m.room.message/" in c["path"]]) == 1  # not after a restart either
        assert DM not in again.rooms


async def test_a_listed_account_that_invited_somebody_else_does_not_vouch_for_the_room(tmp_path):
    """The invite state can hold other people's member events: only the one that invites the agent says who invited it."""
    hs = FakeHomeserver()
    sync = dm_invite("@mallory:example.test")
    sync["rooms"]["invite"][DM]["invite_state"]["events"].insert(0, {
        "type": "m.room.member", "sender": FRIEND, "state_key": "@mallory:example.test",
        "content": {"membership": "invite", "is_direct": True}})
    hs.syncs = [sync]
    async with serve(hs) as url:
        w = dm_watcher(url, tmp_path)
        await run_watcher(w, hs)
        assert hs.joins == [] and DM not in w.rooms


def learned_dm(tmp_path):
    """The state file of an earlier run in which FRIEND's direct chat was accepted."""
    (tmp_path / "matrix-dm-rooms.json").write_text(json.dumps({"dm_rooms": [DM], "explained": []}))


@pytest.mark.parametrize("accept", [(), ("@other:example.test",)])
async def test_a_learned_direct_chat_stops_working_when_its_account_is_no_longer_listed(tmp_path, accept):
    hs = FakeHomeserver()
    hs.state[DM] = [power(), member(FRIEND, "FD")]
    async with serve(hs) as url:
        learned_dm(tmp_path)
        w = dm_watcher(url, tmp_path, accept=accept)
        await w.evaluate(DM)
        assert SpySession.created == []
        await w.shutdown()


async def test_only_a_listed_account_can_start_a_call_in_a_direct_chat(tmp_path):
    hs = FakeHomeserver()
    hs.state[DM] = [power(), member("@guest:example.test", "GD")]  # somebody the listed account let into the chat
    async with serve(hs) as url:
        learned_dm(tmp_path)
        w = dm_watcher(url, tmp_path)
        await w.evaluate(DM)
        assert SpySession.created == []
        hs.state[DM].append(member(FRIEND, "FD"))
        await w.evaluate(DM)
        assert [s.room_id for s in SpySession.created] == [DM]
        hs.state[DM] = [power(), member("@guest:example.test", "GD")]  # the listed account hangs up, the guest stays on
        await w.evaluate(DM)
        assert SpySession.created[0].stop.is_set()
        await w.shutdown()


@pytest.mark.parametrize("encrypted", [False, True])
async def test_a_direct_chat_whose_state_cannot_be_read_after_joining_is_not_lost(tmp_path, encrypted):
    hs = FakeHomeserver()
    hs.syncs = [dm_invite()]  # after the join the invite is never sent again
    hs.state[DM] = [power(), member(FRIEND, "FD")]
    if encrypted:
        hs.state[DM].append(event("m.room.encryption", FRIEND, {"algorithm": "m.megolm.v1.aes-sha2"}))
    async with serve(hs) as url:
        w = dm_watcher(url, tmp_path, allow_unencrypted_rooms=True)
        real, failed = w._c.room_state, []

        async def flaky(room_id):
            if not failed:
                failed.append(room_id)
                raise MatrixError("transient", 500)
            return await real(room_id)

        w._c.room_state = flaky
        if encrypted:
            w._factory = CallSession
        await run_watcher(w, hs, done=(lambda: not w.in_calls) if encrypted else (lambda: True))
        assert failed == [DM]
        if encrypted:  # refused at the call, as for a chat encrypted later
            assert not [c for c in hs.calls if "get_token" in c["path"]]
        else:
            assert [s.room_id for s in SpySession.created] == [DM]
        assert DM in dm_watcher(url, tmp_path).rooms  # also after a restart


async def test_a_direct_chat_encrypted_after_it_was_accepted_is_refused_at_the_call(tmp_path):
    hs = FakeHomeserver()
    hs.state[DM] = [power(), member(FRIEND, "FD"), event("m.room.encryption", FRIEND, {"algorithm": "m.megolm.v1.aes-sha2"})]
    async with serve(hs) as url:
        learned_dm(tmp_path)
        w = dm_watcher(url, tmp_path, allow_unencrypted_rooms=True)
        w._factory = CallSession
        await w.evaluate(DM)
        assert DM in w._calls  # a call was tried
        await until(lambda: not w.in_calls)
        assert w.in_calls == set() and not [c for c in hs.calls if "get_token" in c["path"]]
        await w.shutdown()


async def test_the_display_name_is_set_only_when_it_differs(tmp_path):
    hs = FakeHomeserver()
    async with serve(hs) as url:
        w = watcher(url, display_name="Librarian")
        await run_watcher(w, hs)
        assert hs.displayname == {BOT: "Librarian"}
        n = len([c for c in hs.calls if c["method"] == "PUT" and "displayname" in c["path"]])
        await run_watcher(watcher(url, display_name="Librarian"), hs)
        assert len([c for c in hs.calls if c["method"] == "PUT" and "displayname" in c["path"]]) == n  # already right
    hs2 = FakeHomeserver()
    async with serve(hs2) as url:
        await run_watcher(watcher(url), hs2)
        assert not [c for c in hs2.calls if "displayname" in c["path"]]  # not configured: not touched


async def test_sync_sees_every_room_only_when_direct_chats_are_accepted(tmp_path):
    hs = FakeHomeserver()
    async with serve(hs) as url:
        await run_watcher(dm_watcher(url, tmp_path), hs)
        flt = json.loads([c for c in hs.calls if c["path"].endswith("/sync")][0]["query"]["filter"])
        assert "rooms" not in flt["room"]
        hs.calls.clear()
        await run_watcher(watcher(url), hs)
        flt = json.loads([c for c in hs.calls if c["path"].endswith("/sync")][0]["query"]["filter"])
        assert flt["room"]["rooms"] == [ROOM]


async def test_a_direct_room_the_agent_makes_is_unencrypted_and_learned_by_a_running_watcher(tmp_path):
    from livekit_agent.matrix_main import make_direct_room
    hs = FakeHomeserver()
    async with serve(hs) as url:
        w = dm_watcher(url, tmp_path)
        c = MatrixClient(url, TOKEN)
        room = await make_direct_room(mcfg(url, accept_dm_from=[FRIEND]), c, FRIEND, w._state_path)
        await c.close()
        body = hs.created[0]
        assert body["is_direct"] is True and body["invite"] == [FRIEND] and not any(
            e.get("type") == "m.room.encryption" for e in body.get("initial_state", []))
        w._load_learned()  # what the running watcher does when it sees a room it does not know
        assert room in w.rooms
        with pytest.raises(ConfigError):
            await make_direct_room(mcfg(url, accept_dm_from=[FRIEND]), MatrixClient(url, TOKEN), "@mallory:example.test", w._state_path)


# ---------------------------------------------------------------------------------------------- room v12 and Tuwunel MSC4143

async def test_tuwunel_transports_discovery_connects_the_call_session_to_the_advertised_sfu():
    hs = FakeHomeserver.tuwunel()
    hs.well_known_status = 404
    async with serve(hs) as url:
        s, room, core, connected, c = session_for(url, hs, allow_unencrypted_rooms=True)
        task = asyncio.create_task(s.run())
        await until(lambda: task.done() or joined_call(hs))
        s.stop.set()
        try:
            await asyncio.wait_for(task, 5)
        finally:
            await c.close()
    assert connected == [("wss://sfu.example.test", "jwt-for-test", None)]
    (tok,) = bodies(hs, "/rtc/livekit/get_token")
    assert tok["json"]["url"] == "wss://sfu.example.test"
    published = [x["json"]["foci_preferred"] for x in hs.calls if x["json"] and x["json"].get("application") == "m.call"]
    assert published and published[0] == [{"type": "livekit", "url": "wss://sfu.example.test"}]


@pytest.mark.parametrize("case", ["wk_wss", "wk_https", "public_ws", "house_ws"])
async def test_tuwunel_discovered_urls_keep_wss_and_jwt_service_rules(case):
    hs = FakeHomeserver.tuwunel()
    hs.well_known_status = 404
    if case == "wk_wss":
        hs.transports, hs.well_known_status = None, 200
        hs.well_known = [{"type": "livekit", "url": "wss://wk-sfu.example.test"}]
    elif case == "wk_https":
        hs.transports, hs.well_known_status = None, 200
        hs.well_known = [{"type": "livekit", "url": "https://svc.example.test/livekit/jwt"}]
    elif case == "public_ws":
        hs.transports = [{"type": "livekit", "url": "ws://sfu.public.example"}]
    else:
        hs.transports = [{"type": "livekit", "url": "ws://192.0.2.7:7880"}]
    async with serve(hs) as url:
        s, _, _, connected, c = session_for(url, hs, allow_unencrypted_rooms=True)
        task = asyncio.create_task(s.run())
        try:
            if case in ("wk_wss", "house_ws"):
                await until(lambda: task.done() or connected)
                s.stop.set()
                await asyncio.wait_for(task, 5)
                expected = "wss://wk-sfu.example.test" if case == "wk_wss" else "ws://192.0.2.7:7880"
                assert connected and connected[0][0] == expected
            else:
                match = "jwt_mode = service" if case == "wk_https" else "wss"
                with pytest.raises(MatrixError, match=match):
                    await asyncio.wait_for(task, 5)
                assert connected == [] and not bodies(hs, "/rtc/livekit/get_token")
        finally:
            await c.close()


@pytest.mark.parametrize("body,want", [
    # both keys present: the stable `transports` wins over `rtc_transports`
    ({"transports": [{"type": "livekit", "url": "wss://stable.example.test"}],
      "rtc_transports": [{"type": "livekit", "livekit_service_url": "wss://unstable.example.test"}]}, ["wss://stable.example.test"]),
    # an empty or unusable stable list falls through to the other key
    ({"transports": [], "rtc_transports": [{"type": "livekit", "livekit_service_url": "wss://u.example.test"}]}, ["wss://u.example.test"]),
    ({"transports": [{"type": "other", "url": "wss://x"}],
      "rtc_transports": [{"type": "livekit", "url": "wss://u.example.test"}]}, ["wss://u.example.test"]),
    # livekit_service_url wins over url, unless it is empty or not a string
    ({"transports": [{"type": "livekit", "livekit_service_url": "wss://a.example.test", "url": "wss://b.example.test"}]}, ["wss://a.example.test"]),
    ({"transports": [{"type": "livekit", "livekit_service_url": "", "url": "wss://b.example.test"}]}, ["wss://b.example.test"]),
    ({"transports": [{"type": "m.livekit", "livekit_service_url": 5, "url": "wss://b.example.test"}]}, ["wss://b.example.test"]),
    # entries without a usable URL or of another type are skipped, order is kept
    ({"transports": [{"type": "livekit", "url": ""}, "x", {"type": "livekit"}, {"type": "livekit", "url": "wss://1"},
                     {"type": "m.livekit", "url": "wss://2"}]}, ["wss://1", "wss://2"]),
])
async def test_rtc_transports_picks_and_normalizes_the_usable_entries(body, want):
    hs = FakeHomeserver()
    hs.transports_body = body
    hs.well_known_status = 404
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        got = await c.rtc_transports()
        await c.close()
    assert [t["livekit_service_url"] for t in got] == want


@pytest.mark.parametrize("body", [
    {"transports": [{"type": "other", "url": "wss://x"}]},   # advertised, but nothing we can use
    {"transports": [{"type": "livekit", "url": ""}, "junk"]},
    {"transports": "nope", "rtc_transports": 5},
    {"transports": []},
    {},
])
async def test_an_endpoint_with_nothing_usable_falls_back_to_the_well_known(body):
    hs = FakeHomeserver()
    hs.transports_body = body
    hs.well_known = [{"type": "livekit", "url": "wss://wk.example.test", "extra": 1}]
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        got = await c.rtc_transports()
        await c.close()
    assert got == [{"type": "livekit", "url": "wss://wk.example.test", "extra": 1, "livekit_service_url": "wss://wk.example.test"}]
    assert any("well-known" in x["path"] for x in hs.calls)


async def test_a_well_known_that_is_not_a_list_yields_no_transports():
    hs = FakeHomeserver()
    hs.transports = None
    hs.well_known = {"type": "livekit", "url": "wss://x"}
    async with serve(hs) as url:
        c = MatrixClient(url, TOKEN)
        got = await c.rtc_transports()
        await c.close()
    assert got == []


async def test_check_reports_tuwunel_advertised_transport():
    hs = FakeHomeserver.tuwunel()
    hs.well_known_status = 404
    async with serve(hs) as url:
        m = mcfg(url, allow_unencrypted_rooms=True)
        c = MatrixClient(url, TOKEN)
        lines = await check(m, c)
        await c.close()
    assert any(x.startswith("ok") and "SFU transports advertised: 1" in x for x in lines)
    assert not any(x.startswith("FAIL") for x in lines)


async def test_a_call_in_a_v12_room_is_joined_and_left_end_to_end():
    hs = FakeHomeserver()
    hs.state.pop(ROOM_V12)
    room, core, connected, sessions = FakeRoom(), StubCore(), [], []

    async def connect(sfu, jwt, enc):
        connected.append((sfu, jwt, enc))
        return room

    def factory(cfg, m, c, room_id, ids, build, keys):
        s = CallSession(cfg, m, c, room_id, ids, lambda _c, **_: core, keys, connect=connect)
        sessions.append(s)
        return s

    def alice_calls():
        hs.state[ROOM_V12].append(member(ALICE, "AD"))
        return {"next_batch": "s2", "rooms": {"join": {ROOM_V12: {}}}}

    hs.syncs = [{"next_batch": "s1", "rooms": {"invite": {ROOM_V12: {}}}}]
    async with serve(hs) as url:
        m = mcfg(url, rooms=[ROOM_V12], allow_unencrypted_rooms=True,
                 delayed_leave_ms=400, restart_ms=100, resolve_wait_s=0)
        c = MatrixClient(url, TOKEN)
        w = Watcher(lk_cfg(), m, c, lambda _c: None, session_factory=factory, clock=time.time)
        task = asyncio.create_task(w.run())
        try:
            await until(lambda: hs.joins == [ROOM_V12], task)
            assert hs.joins == [ROOM_V12]
            hs.syncs.append(alice_calls)
            await until(lambda: sessions and sessions[0].joined, task)
            assert sessions and sessions[0].joined
            key = R.state_key(BOT, DEVICE)
            live = [e for e in hs.state[ROOM_V12] if e["type"] == R.CALL_MEMBER and e["state_key"] == key]
            assert live and live[0]["content"]["application"] == "m.call"
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await c.close()
    assert connected == [("wss://sfu.example.test", "jwt-for-test", None)]
    first_sync = next(x for x in hs.calls if x["path"].endswith("/sync"))
    assert json.loads(first_sync["query"]["filter"])["room"]["rooms"] == [ROOM_V12]
    (tok,) = bodies(hs, "/rtc/livekit/get_token")
    assert tok["json"]["room_id"] == ROOM_V12
    assert any(x["path"].endswith(f"/rooms/{ROOM_V12}/state") for x in hs.calls)
    assert any(f"/rooms/{ROOM_V12}/delayed_event/" in x["path"] for x in hs.calls)
    after = [e for e in hs.state[ROOM_V12] if e["type"] == R.CALL_MEMBER and e["state_key"] == R.state_key(BOT, DEVICE)]
    assert after and after[0]["content"] == {} and room.disconnected
