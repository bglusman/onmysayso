"""One good call of every operation, against the made-up household. ``test_one_registry`` fails when one is missing."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from admin_rig import Page

SILENT = 'function decide(facts) return { mode = "silent" } end'


def _undo(page: Page) -> dict[str, Any]:
    return {"id": page.do("satellites.rename", {"satellite": "office-mac", "name": "Before"})["id"]}


def _code(page: Page) -> dict[str, Any]:
    return {"code": page.do("satellites.add", EXAMPLES["satellites.add"])["code"]}


def _pending(page: Page) -> dict[str, Any]:
    return {"id": page.do("satellites.add", EXAMPLES["satellites.add"])["id"]}


def _app(page: Page) -> dict[str, Any]:
    return {"id": page.do("admin.let_in", {"name": "An app"})["app"]["id"]}


def _backup(page: Page) -> dict[str, Any]:
    made = page.do("settings.make_backup", {"name": "first"})
    page.do("settings.set_basics", {"language": "German"})
    return {"id": made["id"]}


def _document(page: Page) -> dict[str, Any]:
    document = page.op("settings.export")["result"]
    page.do("settings.set_basics", {"language": "German"})
    return {"document": document}


def _text(page: Page) -> dict[str, Any]:
    text = json.loads(page.op("settings.text")["result"]["text"])
    return {"text": json.dumps(text | {"language": "French"})}


def _own_rule(page: Page) -> dict[str, Any]:
    page.do("behaviour.set_script", {"decision": "unsure_wake", "script": SILENT})
    return {"decision": "unsure_wake"}


def _request(page: Page) -> dict[str, Any]:
    return {"request": next(r["id"] for r in page.op("activity.list")["result"]["requests"] if not r["private"])}


EXAMPLES: dict[str, dict[str, Any] | Callable[[Page], dict[str, Any]]] = {
    "overview.show": {}, "satellites.list": {}, "satellites.waiting": {}, "people.list": {}, "people.compare": {}, "skills.list": {}, "privacy.show": {}, "models.list": {},
    "models.test": {"slot": "chat"}, "behaviour.list": {}, "behaviour.try": {"decision": "unsure_wake", "script": SILENT}, "activity.list": {"search": "lights", "limit": 5},
    "devices.list": {}, "devices.look": {}, "settings.show": {}, "settings.checks": {}, "settings.text": {}, "settings.backups": {}, "settings.export": {}, "history.list": {}, "admin.apps": {},
    "satellites.rename": {"satellite": "kitchen-speaker", "name": "Kitchen table"},
    "satellites.set_place": {"satellite": "kitchen-speaker", "place": "The cabin"},
    "satellites.set_room": {"satellite": "kitchen-speaker", "room": "Pantry"},
    "satellites.set_unknown": {"satellite": "kitchen-speaker", "may": "teen"},
    "satellites.set_listening": {"satellite": "living-room-speaker", "while_playing": "button", "after_answer_s": 9},
    "satellites.set_privacy": {"satellite": "kitchen-speaker", "mode": "private"},
    "satellites.remove": {"satellite": "maya-phone"},
    "satellites.mute": {"satellite": "kitchen-speaker", "muted": True},
    "satellites.add": {"kind": "computer", "name": "Studio", "room": "studio", "room_kind": "shared", "people": [{"name": "Maya", "role": "adult"}]},
    "satellites.cancel_code": _pending, "satellites.redeem": _code,
    "people.add": {"name": "Robin", "role": "teen", "satellites": ["kitchen-speaker"]},
    "people.change": {"name": "Ida", "role": "adult"},
    "people.set_right": {"name": "Jonas", "right": "LOCKS", "allowed": True},
    "people.remove": {"name": "Theo"},
    "people.forget_voice": {"satellite": "kitchen-speaker", "voice": "theo"},
    "people.set_voice_kind": {"satellite": "kitchen-speaker", "voice": "robin", "role": "child"},
    "skills.switch": {"skill": "recipes", "on": False}, "skills.set_order": {"order": ["song", "ebook"]}, "skills.set_word": {"word": "tune", "skill": "song"},
    "skills.set_music": {"service": "none"},
    "privacy.set_record": {"on": False}, "privacy.delete_record": {},
    "models.set_chat": {"address": "https://chat.example.net/v1", "model": "other"},
    "models.set_second": {"on": False}, "models.set_decision": {"where": "off"}, "models.set_home_assistant": {"practice": True},
    "models.set_speech": {"satellite": "kitchen-speaker", "hearing": "other-server.invalid:10301"},
    "models.set_key": {"name": "SPARE_KEY", "value": "spare-made-up-value", "service": "chat"}, "models.confirm_key": {"name": "HA_TOKEN"},
    "models.remove_key": lambda page: page.do("models.set_key", {"name": "SPARE_KEY", "value": "spare-made-up-value", "service": "chat"}) and {"name": "SPARE_KEY"},
    "behaviour.set_script": {"decision": "unsure_wake", "script": SILENT}, "behaviour.use_builtin": _own_rule,
    "activity.mark_wrong": lambda page: {**_request(page), "note": "it should have asked"}, "activity.unmark": _request,
    "devices.show": {"entity": "light.hall", "shown": False},
    "settings.set_basics": {"language": "Dutch", "longest_wait_s": 30}, "settings.set_words": {"words": ["Pumpernickel", "Sunroom"]}, "settings.restarted": {}, "settings.write_text": _text, "settings.make_backup": {"name": "mine"},
    "settings.restore": _backup, "settings.import": _document,
    "history.undo": _undo,
    "admin.let_in": {"name": "My phone", "groups": ["satellites"], "words": True}, "admin.shut_out": _app,
    "admin.change_password": {"old": "a few made up words", "new": "some other made up words"},
}


def example(name: str, page: Page) -> dict[str, Any]:
    given = EXAMPLES[name]
    return given(page) if callable(given) else dict(given)
