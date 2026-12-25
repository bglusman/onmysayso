"""Protocol tests for optional ``hello.room``."""

from __future__ import annotations

import json

import pytest

from onmysayso_protocol import messages as m


def _hello(**kw: object) -> str:
    base: dict[str, object] = {
        "type": "hello",
        "protocol": 1,
        "device_id": "matrix-gw",
        "token": "t0k3n-value",
        "client_kind": "satellite",
    }
    return json.dumps(base | kw)


def test_hello_room_roundtrip_and_default_omission() -> None:
    plain = m.parse_client(_hello())
    assert isinstance(plain, m.Hello)
    assert plain.room is None
    assert "room" not in m.to_dict(plain)

    with_room = m.parse_client(_hello(room="!study:example.org"))
    assert isinstance(with_room, m.Hello)
    assert with_room.room == "!study:example.org"
    encoded = m.encode(with_room)
    assert m.parse_client(encoded) == with_room
    assert m.to_dict(with_room)["room"] == "!study:example.org"

    explicit_null = m.parse_client(_hello(room=None))
    assert isinstance(explicit_null, m.Hello)
    assert explicit_null.room is None


@pytest.mark.parametrize(
    "bad_room",
    [
        "",
        "   ",
        "r" * 129,
        "room\nname",
        "room\rname",
        "room\x00name",
        "room\x1fname",
        "room\x7fname",
        123,
        True,
        ["room"],
        {"room": "x"},
    ],
)
def test_hello_room_rejects_invalid_values(bad_room: object) -> None:
    with pytest.raises(m.ProtocolError) as exc:
        m.parse_client(_hello(room=bad_room))
    assert exc.value.code == "bad_message"


def test_hello_room_accepts_max_length_printable() -> None:
    room = "r" * 128
    msg = m.parse_client(_hello(room=room))
    assert isinstance(msg, m.Hello) and msg.room == room
