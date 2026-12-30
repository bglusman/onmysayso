"""Multi-room fake home for evaluating and testing ``LightSkill`` without network I/O."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from onmysayso_tools.ha import Device
from onmysayso_tools.outcome import Changed, Failed, Unsure

_FULL_CAN = ("brightness", "colour", "warm or cool white")
_WHITE_CAN = ("brightness", "warm or cool white")
_DIM_CAN = ("brightness",)


@dataclass
class FakeLightState:
    is_on: bool = False
    brightness_pct: int = 50
    color_temp_kelvin: int = 3000
    rgb_color: tuple[int, int, int] = (255, 255, 255)


def default_devices() -> tuple[Device, ...]:
    return (
        # Kitchen: dimmable ceiling + full-colour under-cabinet strip
        Device("Kitchen Ceiling Light", "light", "light.kitchen_ceiling", can=_DIM_CAN),
        Device("Kitchen Strip", "light", "light.kitchen_strip", can=_FULL_CAN),
        # Office: full colour lamp
        Device("Office Lamp", "light", "light.office_lamp", can=_FULL_CAN),
        # Den: tunable white spots
        Device("Den Spots", "light", "light.den_spots", can=_WHITE_CAN),
        # Bedroom: two lamps (for ambiguity testing)
        Device("Bedroom Desk Lamp", "light", "light.bedroom_desk", can=_WHITE_CAN),
        Device("Bedroom Floor Lamp", "light", "light.bedroom_floor", can=_DIM_CAN),
        # Hall: on/off only (for unsupported brightness/colour/warmth testing)
        Device("Hall Light", "light", "light.hall", can=()),
        # Dining room: full colour chandelier
        Device("Dining Chandelier", "light", "light.dining_chandelier", can=_FULL_CAN),
        # Porch: dimmable wall light
        Device("Porch Light", "light", "light.porch", can=_DIM_CAN),
        # Non-light devices and collisions
        Device("Hall Fan", "fan", "fan.hall"),
        Device("Porch Plug", "switch", "switch.porch_plug"),
        Device("Patio Light", "light", "light.patio"),
        Device("Patio Light", "switch", "switch.patio"),
        # Duplicate light name (must be blocked)
        Device("Attic Bulb", "light", "light.attic_1"),
        Device("attic bulb", "light", "light.attic_2"),
        # Restricted devices (screened, never offered)
        Device("Front Door", "lock", "lock.front_door"),
        Device("Garage Door", "cover", "cover.garage_door"),
        Device("Entry Camera", "camera", "camera.entry"),
        Device("Front Door Light", "light", "light.front_door"),
        Device("Alarm Status Light", "light", "light.alarm_status"),
    )


def default_device_rooms() -> dict[str, str]:
    return {
        "light.kitchen_ceiling": "kitchen",
        "light.kitchen_strip": "kitchen",
        "light.office_lamp": "office",
        "light.den_spots": "den",
        "light.bedroom_desk": "bedroom",
        "light.bedroom_floor": "bedroom",
        "light.hall": "hall",
        "light.dining_chandelier": "dining room",
        "light.porch": "porch",
        "light.patio": "patio",
        "light.attic_1": "attic",
        "light.attic_2": "attic",
        "light.front_door": "entry",
        "light.alarm_status": "entry",
    }


def default_states() -> dict[str, FakeLightState]:
    return {
        "light.kitchen_ceiling": FakeLightState(is_on=True, brightness_pct=60),
        "light.kitchen_strip": FakeLightState(is_on=False, brightness_pct=40, color_temp_kelvin=3000),
        "light.office_lamp": FakeLightState(is_on=True, brightness_pct=50, color_temp_kelvin=3500),
        "light.den_spots": FakeLightState(is_on=True, brightness_pct=70, color_temp_kelvin=3200),
        "light.bedroom_desk": FakeLightState(is_on=False, brightness_pct=30, color_temp_kelvin=2700),
        "light.bedroom_floor": FakeLightState(is_on=True, brightness_pct=80),
        "light.hall": FakeLightState(is_on=False),
        "light.dining_chandelier": FakeLightState(is_on=True, brightness_pct=50, color_temp_kelvin=3000),
        "light.porch": FakeLightState(is_on=False, brightness_pct=100),
    }


@dataclass
class FakeHome:
    """In-memory multi-room home supporting gated dispatch, state reads, and failure injection."""

    devices: tuple[Device, ...] = field(default_factory=default_devices)
    device_rooms: dict[str, str] = field(default_factory=default_device_rooms)
    states: dict[str, FakeLightState] = field(default_factory=default_states)
    fail_targets: set[str] = field(default_factory=set)
    unsure_targets: set[str] = field(default_factory=set)
    unconfirmed_targets: set[str] = field(default_factory=set)
    requests: list[str] = field(default_factory=list)

    def offered_devices(self, *, allow_locks: bool = False, allow_people: bool = False) -> tuple[Device, ...]:
        restricted = {"lock", "cover"} if not allow_locks else set()
        if not allow_people:
            restricted |= {"camera", "alarm_control_panel", "person", "device_tracker"}
        return tuple(d for d in self.devices if d.domain not in restricted)

    def screening_names(self, *, allow_locks: bool = False, allow_people: bool = False) -> tuple[tuple[str, str], ...]:
        restricted = {"lock", "cover"} if not allow_locks else set()
        if not allow_people:
            restricted |= {"camera", "alarm_control_panel", "person", "device_tracker"}
        return tuple((d.name, "__blocked__" if d.domain in restricted else d.domain) for d in self.devices)

    def read_state(self, entity_id: str) -> dict[str, Any] | None:
        st = self.states.get(entity_id)
        if st is None:
            return None
        return {
            "state": "on" if st.is_on else "off",
            "attributes": {
                "brightness": round(st.brightness_pct * 2.55),
                "color_temp_kelvin": st.color_temp_kelvin,
                "rgb_color": list(st.rgb_color),
            },
        }

    def _find_by_request(self, text: str) -> Device | None:
        low = text.lower()
        matches = [d for d in self.devices if d.domain == "light" and d.name.lower() in low]
        if not matches:
            return None
        return max(matches, key=lambda d: len(d.name))

    def dispatch(self, args: dict[str, Any]) -> str:
        req = str(args.get("request", "")).strip()
        self.requests.append(req)
        dev = self._find_by_request(req)
        if dev is None:
            return Failed("failed: no valid targets", "I didn't find that")
        if dev.name in self.fail_targets or dev.entity_id in self.fail_targets:
            return Failed(f"failed: {dev.name} did not respond", f"{dev.name} didn't change")
        if dev.name in self.unsure_targets or dev.entity_id in self.unsure_targets:
            return Unsure("error: timeout", "I didn't hear back about that")
        if dev.name in self.unconfirmed_targets or dev.entity_id in self.unconfirmed_targets:
            return "ok: sent"  # NOT a Changed outcome: unconfirmed!

        st = self.states.setdefault(dev.entity_id, FakeLightState())
        low = req.lower()
        if low.startswith("turn on "):
            st.is_on = True
        elif low.startswith("turn off "):
            st.is_on = False
        if m := re.search(r"(\d+)\s+percent", low):
            pct = max(0, min(100, int(m.group(1))))
            st.is_on = pct > 0
            if pct > 0:
                st.brightness_pct = pct
        if m := re.search(r"(\d+)\s+kelvin", low):
            st.is_on = True
            st.color_temp_kelvin = int(m.group(1))
        return Changed(f"done: updated {dev.name}", name=dev.name, named=f"{dev.name} did change")
