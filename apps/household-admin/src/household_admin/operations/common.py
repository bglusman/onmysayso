"""What several groups share: often used inputs, and small views."""

from __future__ import annotations

import re
from typing import Any

from household_admin.classes import leaves
from household_admin.engine import Context
from household_admin.files import has_password
from household_admin.shapes import Shape, choice, text
from household_admin.store import Draft, Refused, _keyed, not_found
from household_admin.words import satellite_name

SATELLITE = text("the id of the satellite, as satellites.list gives it", longest=63, pattern=r"[a-z0-9][a-z0-9._-]*", example="kitchen-speaker")
PERSON = text("a person, by name", longest=60, example="Maya")
NAME = text("a name for people to read", longest=60, pattern=r"[^\x00-\x1f\x7f<>]*\S[^\x00-\x1f\x7f<>]*", example="Kitchen speaker")
ROOM = text("a room", longest=40, pattern=r"[^\x00-\x1f\x7f\"<>]*\S[^\x00-\x1f\x7f\"<>]*", example="kitchen")
ROLE = choice("adult", "teen", "child", what="what somebody counts as")
ADDRESS = text("an address that starts with http:// or https://", longest=300, pattern=r"https?://[^\s\"<>]+", example="http://model-server.example:8000/v1")
KEY_NAME = text("the name of a key, never the key itself", longest=64, pattern=r"[A-Z][A-Z0-9_]+", example="LLM_API_KEY")
STR: Shape = {"type": "string"}


_KEY_PLACE = "Keep the key itself under Keys, and choose its name here."


def plain_address(address: str) -> str:
    """An address without anything secret in it. An address is shown, and written down in many places."""
    address = address.strip()
    if has_password(address) or "?" in address or "#" in address:
        raise Refused("A name, a password or a key does not belong in an address.", code="bad_input", status=400, hint=_KEY_PLACE)
    return address


def no_new_password(before: dict[str, Any], after: dict[str, Any]) -> None:
    """The same for a whole text of settings. What stood there already stays: the core takes it."""
    old = {v for v in leaves(_keyed(before)).values() if has_password(v)}
    for path, value in leaves(_keyed(after)).items():
        if has_password(value) and value not in old:
            raise Refused(f"A name or a password does not belong in the address at {'.'.join(path)}.", code="bad_input", status=400, hint="Keep the key itself under Keys, and name it with token_env or api_key_env.")


def slug(name: str) -> str:
    out = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    if not out:
        raise Refused("A name needs at least one letter from a to z or a digit.", code="bad_input", status=400)
    return out[:40]


def say_satellite(draft: Draft, device_id: str) -> str:
    draft.device(device_id)
    return satellite_name(draft.labels, device_id)


def gateway(draft: Draft, device_id: str) -> dict[str, Any]:
    """The accounts of a satellite that several people speak at."""
    device = draft.device(device_id)
    accounts = device.get("attested_accounts")
    if not device.get("gateway") or not isinstance(accounts, dict):
        raise Refused(f"{satellite_name(draft.labels, device_id)} belongs to one person, so nobody else can be added to it.")
    return accounts


def accounts_of(draft: Draft, person: str) -> list[tuple[str, str, dict[str, Any]]]:
    """(device, account, settings) of everything a person speaks through."""
    out = [(d["device_id"], a, s) for d in draft.household.get("devices", []) if isinstance(d, dict)
           for a, s in (d.get("attested_accounts") or {}).items() if isinstance(s, dict) and s.get("person") == person]
    if not out and not any(isinstance(d, dict) and d.get("user") == person for d in draft.household.get("devices", [])):
        raise not_found("person of that name")
    return out


def section(doc: dict[str, Any], *path: str) -> dict[str, Any]:
    """A nested object of the settings, made when it is not there."""
    for part in path:
        value = doc.setdefault(part, {})
        if not isinstance(value, dict):
            raise Refused(f"“{part}” in the settings is not what is expected. Repair it under Settings.")
        doc = value
    return doc


def set_or_drop(doc: dict[str, Any], key: str, value: Any, default: Any) -> None:
    """Leave a setting out when it says what counts anyway, unless it is written down already."""
    if value == default and key not in doc:
        return
    doc[key] = value


def is_on(ctx: Context, name: str) -> bool:
    from onmysayso_tools.about import abouts

    about = next(a for a in abouts() if a.name == name)
    return about.switch is None or about.switch.is_on(ctx.ws.current().draft.household)
