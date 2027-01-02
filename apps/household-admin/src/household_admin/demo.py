"""A made-up household for looking around: ``--demo``.

Its settings are real files in a temporary folder that is deleted at the end, so everything that changes settings runs the same
code as in a real home: preview, check by the core, atomic write, history, undo. What a running home would add is played here in
memory: satellites that listen and speak, requests that come in, services that fail now and then. Nobody here exists.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import tempfile
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from onmysayso_protocol.version import BuildVersion, compare_versions
from onmysayso_tools.skill_spec import Skill, speak_tool_result
from onmysayso_voice.speakerid.access import Cap

from household_admin.files import write_atomic
from household_admin.live import PRIVATE, _service, device_view
from household_admin.pairing import settings_file
from household_admin.store import Refused, Workspace, not_found

# Names under .invalid can never exist. Names such as homeassistant.local are real devices in real homes. A voice device has to be on the
# house network, so the made-up ones are "this computer".
_SPEECH = {"stt": ("speech-server.invalid", 10300), "tts": ("speech-server.invalid", 10210)}
CORE = "wss://core-server.invalid:8765/ws"
PEOPLE = {"Maya": "adult", "Jonas": "adult", "Ida": "teen", "Theo": "child"}


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _satellite(device_id: str, people: Iterable[str]) -> dict[str, Any]:
    accounts = {f"{device_id}-{p.lower()}": {"person": p, "ceiling": PEOPLE[p]} for p in people}
    accounts[f"{device_id}-unknown"] = {"person": "Unknown", "ceiling": "unknown"}
    return {"device_id": device_id, "token_sha256": _digest(f"made up {device_id}"), "user": None, "ceiling": "unknown", "default_mode": "normal", "gateway": True, "attested_accounts": accounts}


def _household() -> dict[str, Any]:
    everybody = tuple(PEOPLE)
    return {
        "version": 1, "state_dir": "/var/lib/onmysayso", "turn_deadline_s": 20, "language": "English", "wait_line_after_s": 1.0,
        "devices": [_satellite("kitchen-speaker", everybody), _satellite("living-room-speaker", everybody), _satellite("kids-room-speaker", ("Ida", "Theo", "Maya")), _satellite("office-mac", ("Maya",)),
                    {"device_id": "maya-phone", "token_sha256": _digest("made up phone"), "user": "Maya", "ceiling": "adult", "default_mode": "normal"}],
        "gateway": {"attested_adult_caps": "all_but_high_harm"},
        "people": {"Maya": {"style": "Short answers. She is usually on her way somewhere."}, "Jonas": {"style": "Dry humour is welcome."},
                   "Theo": {"style": "Simple words, for a younger child. Never talk down to him.", "ask_first": True}},
        "llm": {"url": "http://model-server.invalid:8000/v1", "model": "qwen3.5-9b", "api_key_env": "CHAT_MODEL_KEY", "private_capable": True},
        "hosted": {"url": "https://api.example.com/v1", "model": "large-online-model", "prefer": True, "api_key_env": "ONLINE_MODEL_KEY"},
        "ha": {"url": "http://homeassistant.invalid:8123", "token_env": "HA_TOKEN", "home_tool": True, "dry_run": False},
        "announce": {"mode": "ws_only"},
        "media": {"speakers": {"kitchen": "media_player.kitchen", "living room": "media_player.living_room"}, "default_room": "kitchen", "music": {"backend": "music_assistant"}, "max_volume": 70},
        "recipes": {"enabled": True},
        "decisions": {"router": "gemini-decision-2", "routes": ["timers", "lights"], "target_picker": "exact", "addressed": "on", "skill_order": ["audiobook", "song", "ebook"],
                      "skill_words": {"bedtime story": "audiobook"}},
        "debug": {"save_requests": True, "keep_days": 7, "save_everyone": True},
        "policy": {"dir": "policies", "decisions": {}},
    }


def _toml(device_id: str, *, room: str, kind: str, private: bool, people: Iterable[str] = (), children: Iterable[str] = (), newcomers: Iterable[str] = (), playing: str = "") -> str:
    out = settings_file(kind=kind, device_id=device_id, room=room, private=private, account=f"{device_id}-{'maya' if private else 'unknown'}", core_url=CORE, speech=_SPEECH, host="127.0.0.1")
    if people:
        accounts = ", ".join(f'{p.lower()} = "{device_id}-{p.lower()}"' for p in people)
        out += f'\n[people]\nprofiles = "~/.config/onmysayso/voices.npz"\nunknown = "{device_id}-unknown"\nunknown_ceiling = "restricted"  # what a voice it does not know may do\naccounts = {{ {accounts} }}\n'
        if newcomers:
            out += f'newcomers = {{ {", ".join(f"""{n.lower()} = "{device_id}-{n.lower()}" """.strip() for n in newcomers)} }}\n'
        out += f"children = {json.dumps([c.lower() for c in children])}\n"
    if kind == "voice":
        out += "\n[listening]\nlisten_s = 7  # after a wake or an answer\nbarge_in = true\n"
        out = out.replace("\n[room]", '\nwake_word = "okay_say_so"\n\n[room]', 1)
    if playing:
        out += f'\n[while_playing]\nsources = ["{playing}"]\nbehavior = "careful"  # with a film on, only known voices count\n'
    return out


def make_folder(where: Path | None = None) -> Path:
    root = Path(tempfile.mkdtemp(prefix="onmysayso-demo-", dir=where))
    write_atomic(root / "household.json", json.dumps(_household(), indent=2))
    (root / "policies").mkdir()
    sats = {
        "kitchen-speaker": _toml("kitchen-speaker", room="kitchen", kind="voice", private=False, people=("Maya", "Jonas", "Theo"), children=("Theo",), newcomers=("Ida",)),
        "living-room-speaker": _toml("living-room-speaker", room="living room", kind="voice", private=False, people=("Maya", "Jonas", "Ida", "Theo"), children=("Theo",), playing="media_player.living_room_tv"),
        "kids-room-speaker": _toml("kids-room-speaker", room="kids' room", kind="voice", private=False, people=("Maya", "Ida", "Theo"), children=("Theo",)),
        "office-mac": _toml("office-mac", room="office", kind="computer", private=True),
    }
    for name, text in sats.items():
        write_atomic(root / "satellites" / f"{name}.toml", text)
    write_atomic(root / "admin" / "labels.json", json.dumps({"satellites": {
        "kitchen-speaker": {"name": "Kitchen", "place": "Home"}, "living-room-speaker": {"name": "Living room", "place": "Home"}, "kids-room-speaker": {"name": "Kids’ room", "place": "Home"},
        "office-mac": {"name": "Office Mac", "place": "Home"}, "maya-phone": {"name": "Maya’s phone", "place": "Out and about"}}}))
    made_up = {"CHAT_MODEL_KEY": "chat", "ONLINE_MODEL_KEY": "online", "HA_TOKEN": "home", "OPENCODE_GO_API_KEY": "decision"}
    write_atomic(root / "secrets.env", "".join(f"{k}=made-up-{v}-key-for-the-demo\n" for k, v in made_up.items()))
    return root


def remove_folder(root: Path) -> None:
    shutil.rmtree(root, ignore_errors=True)


# who, where, what was said, what it answered, what it did, skill, why, about how long
SCENES: tuple[tuple[str, str, str, str, str, str, str, int], ...] = (
    ("Maya", "kitchen-speaker", "set a timer for the eggs, six minutes", "Six minutes.", "Timers", "timers", "It chose the skill at once.", 640),
    ("Theo", "kitchen-speaker", "turn the heat up to 75", "That one needs a grown-up.", "Said no", "home", "Theo counts as a child, and a child may not use devices.", 410),
    ("Maya", "kitchen-speaker", "turn the heat up to 75", "Heat’s going up to 75.", "Lights and devices", "home", "Maya is an adult it knows.", 980),
    ("Jonas", "living-room-speaker", "play some jazz", "", "Music and audiobooks", "music", "The music starts, and that is the answer.", 1450),
    ("", "living-room-speaker", "turn off the lights", "", "Said nothing", "home", "A film is on, and it does not know this voice.", 380),
    ("Theo", "kids-room-speaker", "why does the moon change shape", "Good one. What do you think is lighting it up?", "Answered", "", "Theo likes to be asked first.", 1720),
    ("Jonas", "kitchen-speaker", "how do I convert a fraction to a percentage", "Divide the top by the bottom, then times a hundred.", "Answered", "", "The chat model worked out the answer.", 1580),
    ("Maya", "office-mac", "what is on my to-do list", "I can’t read lists yet.", "Answered", "", "There is no skill for lists yet.", 1210),
    ("Jonas", "kitchen-speaker", "find a recipe for pancakes", "Pancakes: flour, milk, two eggs, a pinch of salt. Shall I read the steps?", "Recipes", "recipes", "It chose the skill at once.", 2240),
    ("", "kitchen-speaker", "what time is it", "It’s ten past seven.", "Time and date", "clock", "Anybody may ask the time.", 520),
    ("Jonas", "living-room-speaker", "listen to the old lighthouse", "Reading The Old Lighthouse, from where you stopped.", "Music and audiobooks", "music", "A song has that name too. The audiobook comes first in your order.", 1890),
    ("Maya", "kitchen-speaker", "lights on in the kitchen and off in the hall", "Kitchen lights on, hall light off.", "Lights and devices", "home", "Maya is an adult it knows.", 870),
    ("", "living-room-speaker", "I said okay, so what did she say", "Did you mean me?", "Asked back", "", "It was not sure that this was meant for it.", 460),
    ("Maya", "maya-phone", "is the living room lamp still on", "The living room lamp is on, at 40 percent brightness.", "Lights and devices", "home", "Maya is an adult it knows.", 690),
    ("Theo", "kids-room-speaker", "let’s play the question game", "That game is only for grown-ups here.", "Said no", "game", "The question game is switched off for children.", 430),
    ("private", "office-mac", "", "", "", "", "", 0),
)
_DEVICES = (("Kitchen lights", "light.kitchen", "light", "Kitchen"), ("Hall light", "light.hall", "light", "Hall"), ("Living room lamp", "light.living_room_lamp", "light", "Living room"),
            ("Kids’ night light", "light.kids_night", "light", "Kids’ room"), ("Thermostat", "climate.house", "climate", "Hall"), ("Coffee machine", "switch.coffee", "switch", "Kitchen"),
            ("Kitchen speaker", "media_player.kitchen", "media_player", "Kitchen"), ("Living room speaker", "media_player.living_room", "media_player", "Living room"),
            ("Living room blinds", "cover.living_room", "cover", "Living room"), ("Garage door", "cover.garage", "cover", "Garage"), ("Office temperature", "sensor.office_temperature", "sensor", "Office"),
            ("Front door", "lock.front_door", "lock", "Hall"), ("House alarm", "alarm_control_panel.house", "alarm_control_panel", "Hall"), ("Doorbell camera", "camera.doorbell", "camera", "Hall"))


def _made_up(name: str, description: str, *examples: str, kinds: tuple[str, ...]) -> Skill:
    return Skill(name=name, description=description, examples=examples, read_args=lambda _t: None, run=None, tool="media", speak=speak_tool_result, cap=Cap.DEVICE_CONTROL, changes=True,
                 egress=False, allow_private=False, allow_guest=False, allow_child=False, kinds=kinds)


class DemoLive:
    """Plays a home. All of it follows from the clock and one seed, so there is nothing to run in the background."""

    demo = True
    EVERY_S = 23.0  # a new request about this often

    def __init__(self, ws: Workspace, *, clock: Callable[[], float] = time.time, seed: int = 7) -> None:
        self._ws, self._clock, self._seed = ws, clock, seed
        self._start = clock()
        self._deleted_before = 0.0
        self._muted: set[str] = set()
        self._hidden: set[str] = {"switch.coffee"}
        self._restarted = 0.0
        self._applied_revision = ws.current().revision
        self._applied_at: float | None = self._start
        self._core_started_at: float | None = self._start
        self._voices = {"kitchen-speaker": ["maya", "jonas", "theo"], "living-room-speaker": ["maya", "jonas", "ida", "theo"], "kids-room-speaker": ["maya", "ida", "theo"]}

    def gaps(self) -> dict[str, str]:
        return {}

    # ---------------------------------------------------------------- the play

    def _requests(self) -> list[dict[str, Any]]:
        """Forty requests before the start, and a new one every now and then."""
        now, out = self._clock(), []
        there = {d.get("device_id") for d in self._ws.read().household.get("devices", [])}
        newest = int((now - self._start) / self.EVERY_S)
        for n in range(newest, newest - 60, -1):
            rng = random.Random(self._seed * 1000 + n)
            at = self._start + n * self.EVERY_S if n > 0 else self._start - 90 - (-n) * 1100 - rng.random() * 600
            who, where, heard, reply, did, skill, why, ms = SCENES[(n * 7 + 3) % len(SCENES)]
            if at <= self._deleted_before or at > now or where not in there:
                continue
            base = {"id": f"demo{n + 1000}", "at": at}
            if who == "private":
                out.append({**base, **PRIVATE})
                continue
            out.append({**base, "private": False, "satellite": where, "person": who, "heard": heard, "reply": reply, "did": did, "skill": skill, "why": why, "outcome": "complete",
                        "ms": ms + rng.randrange(-120, 260)})
        return out

    def beat(self) -> str:
        now = self._clock()
        return f"{int((now - self._start) / 4)}"

    def satellites(self, ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        now, t = self._clock(), self._clock() - self._start
        latest = next((r for r in self._requests() if not r["private"]), None)
        core_ver = BuildVersion(commit="abcdef0002", date="2027-01-10")
        older_ver = BuildVersion(commit="abcdef0001", date="2026-12-31")
        out = {}
        for i in ids:
            last = next((r["at"] for r in self._requests() if r["satellite"] == i), None)
            state, says, playing = "ready", "Waits for its name" if i != "maya-phone" else "Connected", ""
            if i == "living-room-speaker" and t % 150 < 90:
                state, playing, says = "playing", "Jazz for a slow evening", "Plays music"
            if i == "kids-room-speaker" and 200 < t % 420 < 260:
                state, says = "away", "Not connected"
            if i in self._muted:
                state, says, playing = "muted", "Its microphone is closed", ""
            elif state != "away" and latest and latest["satellite"] == i and now - latest["at"] < 9:
                state, says = ("listening", "Listens") if now - latest["at"] < 4 else ("speaking", f"Answers {latest['person'] or 'somebody'}")
            sat_ver = older_ver if i == "kids-room-speaker" else (None if i == "maya-phone" else core_ver)
            ver_state, ver_says = compare_versions(sat_ver, core_ver)
            out[i] = {"state": state, "says": says, "last_seen": now if state != "away" else now - 60, "muted": i in self._muted, "playing": playing,
                      "version_state": ver_state, "version_says": ver_says, "sound": "unknown", "last_sound": None}
            if last is None and i not in self._voices and i not in ("office-mac", "maya-phone"):
                out[i].update(state="new", says="Has not called yet", last_seen=None, version_state="unknown", version_says="not known")
        return out

    def services(self) -> list[dict[str, Any]]:
        t, cfg = self._clock() - self._start, self._ws.current().cfg
        slow = 70 < t % 300 < 130
        out = [_service("core", "The assistant itself", "ok", "It is running."), _service("chat", "Chat model", "ok", "Answers in 0.6 seconds.")]
        if cfg is not None and cfg.hosted is not None and cfg.hosted.prefer:
            out.append(_service("second", "Second chat model", "warn" if slow else "ok", "Slow just now: 4 seconds." if slow else "Answers in 0.9 seconds.",
                                "Nothing to do: the chat model at home takes over meanwhile." if slow else ""))
        if cfg is not None and cfg.decisions.router != "off":
            out.append(_service("decision", "Decision model", "ok", "Decides in 0.2 seconds."))
        return [*out, _service("home", "Home Assistant", "ok", f"{len(_DEVICES)} devices."), _service("music", "Music Assistant", "ok", "Two speakers ready."),
                _service("hearing", "Speech to text", "ok", "It answers."), _service("speaking", "Voice", "ok", "It answers.")]

    def activity(self) -> tuple[list[dict[str, Any]], str]:
        cfg = self._ws.current().cfg
        if cfg is not None and not cfg.debug.save_requests:
            return [], "The record of requests is off, so there is nothing to show. You can switch it on under Privacy."
        return self._requests(), ""

    def delete_activity(self) -> int:
        self._deleted_before = self._clock()
        return 1

    def devices(self) -> dict[str, Any]:
        return {"known": True, "says": "", "devices": [device_view(n, e, k, offered=k not in ("alarm_control_panel", "camera"), shown=e not in self._hidden, room=r) for n, e, k, r in _DEVICES]}

    def look_for_devices(self) -> dict[str, Any]:
        return self.devices()

    def show_device(self, entity: str, *, shown: bool) -> None:
        kind = next((k for _, e, k, _ in _DEVICES if e == entity), None)
        if kind is None:
            raise not_found("device of that name")
        if shown and kind in ("alarm_control_panel", "camera"):
            raise Refused("Alarms and cameras are never offered to the assistant.")
        self._hidden = self._hidden - {entity} if shown else self._hidden | {entity}

    def test(self, slot: str) -> dict[str, Any]:
        found = next((s for s in self.services() if s["id"] == slot), None)
        if found is None:
            raise Refused("There is nothing set up to test here.", code="not_set_up")
        time.sleep(0.4)
        return {"ok": found["state"] == "ok", "says": found["says"], "ms": 400 + random.Random(self._clock()).randrange(300)}

    def mute(self, device_id: str, *, muted: bool) -> None:
        self._muted = self._muted | {device_id} if muted else self._muted - {device_id}

    def stored(self) -> list[dict[str, Any]]:
        cfg, n = self._ws.current().cfg, len(self._requests())
        on = cfg is not None and cfg.debug.save_requests
        return [{"id": "memory", "title": "Memory", "says": "What people asked it to remember, and recent conversations. Kept until somebody says “forget that”.", "bytes": 1_840_000, "can_delete": False,
                 "why_not": "Memory cannot be cleared from here yet. Say “forget what I said about …” to the assistant."},
                {"id": "timers", "title": "Timers", "says": "Running timers, so that a restart does not lose them. Gone when they ring.", "bytes": 24_000, "can_delete": False,
                 "why_not": "Say “cancel all timers” to the assistant."},
                {"id": "record", "title": "Record of requests", "bytes": n * 21_000, "can_delete": True, "why_not": "",
                 "says": f"What was said and answered, for finding mistakes. Deleted after {cfg.debug.keep_days} days." if cfg is not None and on else "Switched off. Nothing new is written down."}]

    def restart(self) -> bool:
        now = self._clock()
        self._restarted = now
        self._core_started_at = now
        return True

    def apply_status(self) -> dict[str, Any]:
        rev = self._ws.current().revision
        if self._applied_revision == rev and self._applied_at is not None:
            if self._core_started_at is not None and self._core_started_at >= self._applied_at:
                return {"state": "in_use", "message": "The assistant started with these settings.",
                        "command": "sudo onmysayso-admin-apply", "applied_at": self._applied_at, "in_use_since": self._core_started_at}
            return {"state": "applied", "message": "Applied to the assistant's settings. Restart the assistant to put them in use.",
                    "command": "sudo onmysayso-admin-apply", "applied_at": self._applied_at, "in_use_since": None}
        return {"state": "draft", "message": "Saved here, not in use yet. To use it, run this on the machine: sudo onmysayso-admin-apply",
                "command": "sudo onmysayso-admin-apply", "applied_at": self._applied_at, "in_use_since": None}

    def voices(self) -> dict[str, list[str]]:
        there = self._ws.current().draft.satellites
        return {d: list(v) for d, v in self._voices.items() if d in there}

    def introduced_voices(self) -> dict[str, dict[str, dict[str, Any]]]:
        return {}

    def pending_clear(self) -> list[dict[str, str]]:
        return []

    def close_voices(self) -> dict[str, dict[str, list[str]]]:
        return {}

    def forget_voice(self, device_id: str, voice: str) -> None:
        if voice not in self._voices.get(device_id, []):
            raise not_found("saved voice of that name")
        self._voices[device_id].remove(voice)

    def set_voice_kind(self, device_id: str, voice: str, role: str) -> None:
        if voice not in self._voices.get(device_id, []):
            raise not_found("saved voice of that name")
        if voice != "theo":  # the one made-up voice that was met by voice, so that the demo can change a role
            raise Refused(f"{voice.title()} is configured in the household settings, not introduced by voice.",
                          code="bad_input", status=400)

    def more_skills(self) -> tuple[Skill, ...]:
        """Three made-up skills that want the same sentences, because the ones that exist today do not overlap."""
        return (_made_up("song", "Play a song by its title.", "play {title}", "listen to {title}", kinds=("song",)),
                _made_up("audiobook", "Play an audiobook by its title.", "play {title}", "listen to {title}", kinds=("audiobook",)),
                _made_up("ebook", "Read an ebook aloud.", "listen to {title}", "read me {title}", kinds=("ebook",)))
