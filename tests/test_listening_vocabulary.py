"""The listening-mode names are kept in the protocol (the wire) and in the voice library (the gate); they must agree."""

from onmysayso_protocol.messages import LISTENING_MODES as WIRE
from onmysayso_voice.transport.wake_gate import LISTENING_MODES as GATE


def test_the_wire_and_the_gate_name_the_same_listening_modes() -> None:
    assert set(WIRE) == set(GATE)
