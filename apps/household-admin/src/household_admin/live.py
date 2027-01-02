"""What goes on now, as opposed to what is set: is everything reachable, what did it do lately, which devices are there.

``Live`` is what the operations ask. ``RealLive`` answers from the outside, with the read-only probes of ``onmysayso_infra`` and the
core's own record of requests: the core has no door for live questions yet. What it therefore cannot know or do is named in
``gaps``, in words that the page shows in place of a button.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import subprocess
import time
import tomllib
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

from onmysayso_infra.probes import LocalProbes, Probes
from onmysayso_tools.about import abouts
from onmysayso_tools.ha import HaClient, HaError
from onmysayso_tools.home import LOCK_DOMAINS
from onmysayso_tools.skill_spec import Skill
from onmysayso_voice.speakerid.policy import Policy, ProfileStore, changing, close_map, load_pending_clear, record_pending_clear
from onmysayso_voice.transport.raw_audio import last_sound

from household_admin.core import LOCAL_SCENES_DIR, MARKED_MOMENTS_DIR, REQUEST_LOG_DIR, HouseholdConfig
from household_admin.files import read_json
from household_admin.store import Draft, Refused, Workspace, not_found, satellite_config
from household_admin.words import host_of, satellite_name

TIMEOUT_S = 2.0
APPLY_COMMAND = "sudo onmysayso-admin-apply"
REFRESH_COMMAND = "sudo onmysayso-admin-apply --refresh-page"
CORE_UNIT = "onmysayso-core.service"
STAMP_FILE = ".onmysayso-stamp.json"
DEFAULT_CONFIG_DIR = "/etc/onmysayso"
_HEX64 = re.compile(r"[0-9a-f]{64}")
_MARK_FILE = re.compile(r"[0-9a-f]{12}\.json")
_SCENE_FILE = re.compile(r"[0-9a-f]{12}\.yaml")
MOST_READ = 20_000_000  # bytes of the record that are read for one look
PRIVATE = {"private": True, "satellite": "", "person": "", "heard": "", "reply": "", "did": "", "why": "", "skill": "", "outcome": "", "ms": None}
GAPS = {
    "now": "The core does not tell yet what a satellite is doing.",
    "mute": "The core cannot mute a satellite yet. Use the switch or key on the satellite itself.",
    "hide_device": "The core has no list of hidden devices yet. Stop sharing a device in Home Assistant, under Voice assistants.",
    "forget_memory": "Memory cannot be cleared from here yet. Say “forget what I said about …” to the assistant.",
    "restart": "Restart it on the computer where it runs, then press “I have restarted it”.",
    "time_zone": "The core uses the time zone of its computer. The installer sets it.",
}
NOT_VISIBLE = "The assistant keeps this in a folder of its own that this page may not open."
SENSITIVE_WHY = {
    "lock": "A lock: needs the right to open locks.",
    "cover": "Garage doors and blinds need the right to open locks.",
    "valve": "Valves need the right to open locks.",
    "alarm_control_panel": "Alarms are never offered by name. A request about one needs the right to open locks.",
    "camera": "Cameras are never offered.",
    "person": "Where people are is never offered.",
    "device_tracker": "Where people are is never offered.",
}
_WHY = {
    "model": "The chat model worked out what to do.", "direct": "The core knew what to do by itself.",
    "ignored": "It decided that this was not meant for it.", "unsure_wake": "It was not sure that this was meant for it.",
}


class Live(Protocol):
    demo: bool

    def gaps(self) -> dict[str, str]: ...
    def satellites(self, ids: Iterable[str]) -> dict[str, dict[str, Any]]: ...
    def services(self) -> list[dict[str, Any]]: ...
    def activity(self) -> tuple[list[dict[str, Any]], str]: ...
    def delete_activity(self) -> int: ...
    def devices(self) -> dict[str, Any]: ...
    def look_for_devices(self) -> dict[str, Any]: ...
    def show_device(self, entity: str, *, shown: bool) -> None: ...
    def test(self, slot: str) -> dict[str, Any]: ...
    def mute(self, device_id: str, *, muted: bool) -> None: ...
    def stored(self) -> list[dict[str, Any]]: ...
    def restart(self) -> bool: ...
    def apply_status(self) -> dict[str, Any]: ...
    def beat(self) -> str: ...
    def voices(self) -> dict[str, list[str]]: ...
    def introduced_voices(self) -> dict[str, dict[str, dict[str, Any]]]: ...
    def pending_clear(self) -> list[dict[str, str]]: ...
    def close_voices(self) -> dict[str, dict[str, list[str]]]: ...
    def forget_voice(self, device_id: str, voice: str) -> None: ...
    def set_voice_kind(self, device_id: str, voice: str, role: str) -> None: ...
    def more_skills(self) -> tuple[Skill, ...]: ...


def tool_titles() -> dict[str, tuple[str, str]]:
    return {t: (a.name, a.title) for a in abouts() for t in a.tools}


def device_view(name: str, entity: str, domain: str, *, offered: bool, shown: bool = True, room: str = "") -> dict[str, Any]:
    return {"name": name, "entity": entity, "kind": domain, "room": room, "offered": offered, "shown": shown,
            "sensitive": domain in SENSITIVE_WHY, "note": SENSITIVE_WHY.get(domain, "")}


class RealLive:
    demo = False

    def __init__(
        self,
        ws: Workspace,
        *,
        core: tuple[str, int],
        probes: Probes | None = None,
        clock: Callable[[], float] = time.time,
        core_start: Callable[[], tuple[str, int] | None] | None = None,
        config_dir: str = DEFAULT_CONFIG_DIR,
    ) -> None:
        self._ws, self._core, self._probes, self._clock = ws, core, probes or LocalProbes(), clock
        self._core_start_fn = core_start
        self._config_dir = config_dir
        self._devices: dict[str, Any] = {"known": False, "devices": [], "says": "Home Assistant has not been asked yet."}
        self._services: tuple[float, str, list[dict[str, Any]]] = (0.0, "", [])

    def gaps(self) -> dict[str, str]:
        return dict(GAPS)

    def beat(self) -> str:
        return ""  # nothing here changes by itself without a file changing

    # ---------------------------------------------------------------- satellites

    def satellites(self, ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        """All that can be known from here is when a satellite last wrote something into the record of requests."""
        if (records := self._records()) is None:
            return {i: {"state": "unknown", "says": NOT_VISIBLE, "last_seen": None, "muted": None, "playing": "",
                        "version_state": "unknown", "version_says": "not known", **self._sound(i)} for i in ids}
        last: dict[str, float] = {}
        for turn in self._turns(records):
            device = str(turn.get("device_id") or "")
            last[device] = max(last.get(device, 0.0), _when(turn))
        return {i: {"state": "unknown", "says": "No news of it", "last_seen": last.get(i), "muted": None, "playing": "",
                    "version_state": "unknown", "version_says": "not known", **self._sound(i)} for i in ids}

    def _sound(self, device_id: str) -> dict[str, Any]:
        """For a satellite set to record: what its folder on this computer proves. "": it is not set to record."""
        text = self._ws.current().draft.satellites.get(device_id)
        try:
            recording = satellite_config(tomllib.loads(text)).recording if text is not None else None
        except ValueError:
            recording = None
        if recording is None or not recording.enabled:
            return {"sound": "", "last_sound": None}
        state, written = last_sound(recording.dir) if os.path.isabs(recording.dir) else ("unknown", None)
        return {"sound": state, "last_sound": written}

    def _satellite_people(self, device_id: str) -> Any | None:
        text = self._ws.current().draft.satellites.get(device_id)
        try:
            return satellite_config(tomllib.loads(text)).people if text is not None else None
        except ValueError:
            return None

    def _voice_file(self, device_id: str) -> Path | None:
        people = self._satellite_people(device_id)
        try:
            return people.profiles if people is not None and people.profiles.is_file() else None
        except PermissionError:
            return None

    def voices(self) -> dict[str, list[str]]:
        """The names of the voices each satellite knows, for the voice files that are on this computer."""
        out = {}
        for device_id in self._ws.current().draft.satellites:
            if (file := self._voice_file(device_id)) is not None:
                try:
                    out[device_id] = sorted(ProfileStore.load(file).roles)
                except (OSError, ValueError, KeyError):
                    continue
        return out

    def introduced_voices(self) -> dict[str, dict[str, dict[str, Any]]]:
        """For each satellite with a local voice file, voice-introduced name -> metadata dict."""
        out: dict[str, dict[str, dict[str, Any]]] = {}
        for device_id in self._ws.current().draft.satellites:
            if (file := self._voice_file(device_id)) is not None:
                people = self._satellite_people(device_id)
                children = set(people.children) if people is not None else set()
                try:
                    store = ProfileStore.load(file)
                    if store.introduced:
                        out[device_id] = {
                            name: {
                                "account": meta.account,
                                "role": "child" if name in children else store.roles[name].value,
                                "by": meta.by,
                                "day": meta.day,
                                "at": meta.at,
                            }
                            for name, meta in sorted(store.introduced.items())
                            if name in store.roles
                        }
                except (OSError, ValueError, KeyError):
                    continue
        return out

    def close_voices(self) -> dict[str, dict[str, list[str]]]:
        """For each satellite with a local voice file, voice -> voices it sounds close to or cannot be told apart from."""
        out: dict[str, dict[str, list[str]]] = {}
        for device_id, text in self._ws.current().draft.satellites.items():
            try:
                people = satellite_config(tomllib.loads(text)).people
            except ValueError:
                continue
            if people is None or not people.profiles.is_file():
                continue
            try:
                store = ProfileStore.load(people.profiles)
                policy = Policy(threshold=people.threshold, margin=people.margin)
                out[device_id] = close_map(store, policy, names={*people.accounts, *people.newcomers})
            except (OSError, ValueError, KeyError):
                continue
        return out

    def pending_clear(self) -> list[dict[str, str]]:
        """Voice-introduced accounts whose voice print was deleted but whose core records still need clearing."""
        says = {
            "unsupported_store": "This memory store cannot clear this account's records. Only the account name is kept here until a store that can clear it is used.",
            "core_down": "The core could not be reached. Only the account name is kept here and will be retried when the core is reachable again.",
            "refused": "The core did not allow clearing this account. Only the account name is kept here and will be retried when an authorized adult speaks.",
            "no_forget_method": "This satellite connection cannot ask the core to clear this account. Only the account name is kept here until it can.",
            "pending": "Waiting to clear this account's records on the core. Only the account name is kept here and will be retried when the core is reachable.",
        }
        seen: set[tuple[Path, str]] = set()
        out: list[dict[str, str]] = []
        for device_id in self._ws.current().draft.satellites:
            if (file := self._voice_file(device_id)) is None:
                continue
            try:
                resolved = file.resolve()
                entries = load_pending_clear(file)
            except (OSError, ValueError):
                continue
            for acct, reason in sorted(entries.items()):
                if (resolved, acct) in seen:
                    continue
                seen.add((resolved, acct))
                out.append({"satellite": device_id, "account": acct, "reason": reason, "says": says.get(reason, says["pending"])})
        return out

    def forget_voice(self, device_id: str, voice: str) -> None:
        file = self._voice_file(device_id)
        if file is None:
            raise Refused("The voices of this satellite are kept on its own computer.", code="not_here",
                          hint=f"Ask a known adult to say \u201cforget {voice}\u201d to it.")
        with changing(file) as store:
            if voice not in store.roles:
                raise not_found("saved voice of that name")
            if voice in store.introduced:
                record_pending_clear(file, store.introduced[voice].account, "pending")
            store.forget(voice)

    def set_voice_kind(self, device_id: str, voice: str, role: str) -> None:
        from onmysayso_voice.speakerid.policy import Role

        file = self._voice_file(device_id)
        if file is None:
            raise Refused("The voices of this satellite are kept on its own computer.", code="not_here",
                          hint=f"Ask a known adult to change {voice} there.")
        people = self._satellite_people(device_id)
        children = people.children if people is not None else ()
        with changing(file) as store:
            if voice not in store.roles:
                raise not_found("saved voice of that name")
            if voice not in store.introduced:
                raise Refused(f"{voice.title()} is configured in the household settings, not introduced by voice.",
                              code="bad_input", status=400)
            target_role = Role(role)
            if voice in children and target_role is not Role.CHILD:
                raise Refused(f"{voice.title()} is listed as a child in this satellite's settings.",
                              code="bad_input", status=400)
            store.roles[voice] = target_role

    def more_skills(self) -> tuple[Skill, ...]:
        return ()

    # ---------------------------------------------------------------- services

    def _look(self, name: str, title: str, url: str, says_down: str, next_step: str, *, path: str = "") -> dict[str, Any]:
        plain = urlsplit(url)._replace(query="", fragment="").geturl()  # a key in an address is a key too
        got = self._probes.http_get(plain.rstrip("/") + path, TIMEOUT_S)
        ok = got.status is not None and got.status < 500
        return _service(name, title, "ok" if ok else "bad", f"{host_of(url)} answers." if ok else f"{says_down} ({got.reason or got.status}).", "" if ok else next_step)

    def services(self) -> list[dict[str, Any]]:
        now = self._ws.current()
        if self._services[2] and self._services[1] == now.revision and self._clock() - self._services[0] < 15:
            return self._services[2]
        out = [self._core_service()]
        if (cfg := now.cfg) is not None:
            out += self._model_services(cfg)
            if cfg.ha is None:
                out.append(_service("home", "Home Assistant", "off", "Not set up for home.", ""))
            elif cfg.ha.dry_run and cfg.ha.token is None:
                out.append(_service("home", "Home Assistant", "warn", "Not connected: practice mode, nothing is really switched.", "Set its address and key under Models and services."))
            else:
                out.append(self._look("home", "Home Assistant", cfg.ha.url, f"{host_of(cfg.ha.url)} does not answer", "Is Home Assistant running? Its address is under Models and services."))
        out += self._speech_services(now.draft)
        self._services = (self._clock(), now.revision, out)
        return out

    def _core_service(self) -> dict[str, Any]:
        host, port = self._core
        got = self._probes.tcp_connect(host, port, TIMEOUT_S)
        return _service("core", "The assistant itself", "ok" if got.ok else "bad", "It is running." if got.ok else f"Nothing answers at {host}, port {port} ({got.reason}).",
                        "" if got.ok else "Start the core on its computer, and read its log if it stops again.")

    def _model_services(self, cfg: HouseholdConfig) -> list[dict[str, Any]]:
        step = "Check the address under Models and services."
        out = [self._look("chat", "Chat model", cfg.llm.base_url, f"{host_of(cfg.llm.url)} does not answer", step, path="/v1/models")]
        if cfg.hosted is not None and cfg.hosted.prefer:
            out.append(self._look("second", "Second chat model", cfg.hosted.base_url, f"{host_of(cfg.hosted.url)} does not answer", step, path="/v1/models"))
        if cfg.decisions.local is not None:
            out.append(self._look("decision", "Decision model", cfg.decisions.local.base_url, f"{host_of(cfg.decisions.local.url)} does not answer", step, path="/v1/models"))
        return out

    def _speech_services(self, draft: Draft) -> list[dict[str, Any]]:
        found: dict[tuple[str, str, int], None] = {}
        for text in draft.satellites.values():
            try:
                cfg = satellite_config(tomllib.loads(text))
            except ValueError:
                continue
            found[("hearing", cfg.stt.host, cfg.stt.port)] = None
            found[("speaking", cfg.tts.host, cfg.tts.port)] = None
        unseen = unseen_satellites(draft.household, draft.satellites, draft.labels)
        out = []
        for name, title in (("hearing", "Speech to text"), ("speaking", "Voice")):
            places = [(h, p) for n, h, p in found if n == name]
            bad = [f"{h}, port {p}" for h, p in places if not self._probes.tcp_connect(h, p, TIMEOUT_S).ok]
            if places:
                says = f"Nothing answers at {'; '.join(bad)}." if bad else "It answers."
                next_step = "Start the speech server. A satellite may use an address that only works on its own computer." if bad else ""
                if unseen:
                    next_step = f"{next_step} Settings of {', '.join(unseen)} are on those satellites and not seen here.".strip()
                out.append(_service(name, title, "bad" if bad else "ok", says, next_step))
            elif unseen:
                out.append(unseen_speech_service(name, title, unseen))
        return out

    def test(self, slot: str) -> dict[str, Any]:
        started = time.perf_counter()
        self._services = (0.0, "", [])
        found = next((s for s in self.services() if s["id"] == slot), None)
        if found is None:
            raise Refused("There is nothing set up to test here.", code="not_set_up")
        return {"ok": found["state"] == "ok", "says": found["says"] + (" Whether its key is right shows with the first question." if found["state"] == "ok" and slot in ("chat", "second", "decision") else ""),
                "ms": int((time.perf_counter() - started) * 1000)}

    # ---------------------------------------------------------------- the record of requests

    def _folder(self) -> Path | None:
        cfg = self._ws.current().cfg
        return cfg.state_dir.expanduser() / REQUEST_LOG_DIR if cfg is not None else None

    def _records(self) -> list[Path] | None:
        """The files of the record, newest first. None: this app may not look into the core's folder, as when it runs as a user of its own."""
        folder = self._folder()
        try:
            return sorted(folder.glob("requests-????-??-??.jsonl"), reverse=True) if folder is not None and folder.is_dir() else []
        except PermissionError:
            return None

    def _turns(self, records: list[Path] | None = None) -> list[dict[str, Any]]:
        left, out = MOST_READ, list[dict[str, Any]]()
        files = self._records() if records is None else records
        for path in files or ():
            if left <= 0:
                break
            try:
                size = path.stat().st_size
                with path.open("rb") as f:
                    f.seek(max(0, size - left))
                    lines = f.read(left).splitlines()
            except OSError:
                continue
            left -= size
            for line in reversed(lines):
                try:
                    turn = json.loads(line)
                except ValueError:
                    continue  # the first line of a part that was cut
                if isinstance(turn, dict):
                    out.append(turn)
        return out

    def activity(self) -> tuple[list[dict[str, Any]], str]:
        cfg = self._ws.config()
        if (files := self._records()) is None:
            return [], NOT_VISIBLE
        if not cfg.debug.save_requests:
            says = "The record of requests is off, so there is nothing to show. You can switch it on under Privacy."
            return [_shown(t) for t in self._turns(files)], says
        return [_shown(t) for t in self._turns(files)], ""

    def _matching_files(self, subdir: str, pattern: re.Pattern[str]) -> list[Path] | None:
        cfg = self._ws.current().cfg
        if cfg is None:
            return None
        folder = cfg.state_dir.expanduser() / subdir
        try:
            info = folder.lstat()
        except FileNotFoundError:
            return []
        except PermissionError:
            return None
        if not stat.S_ISDIR(info.st_mode):
            return []
        try:
            out: list[Path] = []
            for p in sorted(folder.iterdir()):
                if not pattern.fullmatch(p.name):
                    continue
                if stat.S_ISREG(p.lstat().st_mode):
                    out.append(p)
            return out
        except PermissionError:
            return None

    def delete_activity(self) -> int:
        if (files := self._records()) is None:
            raise Refused(f"{NOT_VISIBLE} So nothing was deleted.", code="not_visible")
        moments = self._matching_files(MARKED_MOMENTS_DIR, _MARK_FILE)
        scenes = self._matching_files(LOCAL_SCENES_DIR, _SCENE_FILE)
        if moments is None or scenes is None:
            raise Refused(f"{NOT_VISIBLE} So nothing was deleted.", code="not_visible")
        for path in (*files, *moments, *scenes):
            path.unlink(missing_ok=True)
        return len(files)

    # ---------------------------------------------------------------- devices of the home

    def devices(self) -> dict[str, Any]:
        return self._devices

    def look_for_devices(self) -> dict[str, Any]:
        cfg = self._ws.config()
        if cfg.ha is None:
            raise Refused("Home Assistant is not configured for home.", code="not_configured")
        if not cfg.ha.token or cfg.ha.token == "not-visible-here":
            raise Refused("Home Assistant cannot be asked from here: its key is not known to this app.", code="key_missing",
                          hint="Set it under Models and services.")
        draft = self._ws.current().draft
        home = next((d for d in self._ws.destinations(draft.household, {}) if d.service == "home"), None)
        if home is None or not all(self._ws.keys.allowed(k, home) for k in home.keys):
            raise Refused(f"The key of Home Assistant was not typed for {home.host if home else 'this address'}, so it is not sent there.", code="key_unconfirmed",
                          hint="Type it again under Models, or agree to the address there.")
        client = HaClient(token=cfg.ha.token, url=cfg.ha.url, dry_run=True, via_curl=cfg.ha.via_curl, timeout=5.0)
        try:
            offered = client.exposed_devices()
            locked = client.restricted_names()
        except HaError as exc:
            raise Refused(f"Home Assistant did not answer ({exc.reason or 'no reason given'}).", code="not_reachable") from None
        rows = [device_view(d.name, d.entity_id, d.domain, offered=cfg.ha.home_tool) for d in offered]
        have = {(r["name"], r["kind"]) for r in rows}
        rows += [device_view(n, "", k, offered=k in LOCK_DOMAINS and k != "alarm_control_panel" and cfg.ha.home_tool) for n, k in locked if (n, k) not in have]
        self._devices = {"known": True, "devices": rows, "says": ""}
        return self._devices

    def show_device(self, entity: str, *, shown: bool) -> None:
        raise Refused(GAPS["hide_device"], code="not_built")

    def mute(self, device_id: str, *, muted: bool) -> None:
        raise Refused(GAPS["mute"], code="not_built")

    def restart(self) -> bool:
        return False

    def _core_start(self) -> tuple[str, int] | None:
        if self._core_start_fn is not None:
            return self._core_start_fn()
        try:
            boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
            proc = subprocess.run(
                ["systemctl", "show", CORE_UNIT, "--property=ActiveState", "--property=ActiveEnterTimestampMonotonic"],
                capture_output=True, text=True, timeout=3.0, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if not boot_id or proc.returncode != 0:
            return None
        props = {k: v for line in proc.stdout.splitlines() if "=" in line for k, _, v in (line.partition("="),)}
        raw_mono = props.get("ActiveEnterTimestampMonotonic", "").strip()
        if props.get("ActiveState") != "active" or not raw_mono.isdigit() or int(raw_mono) <= 0:
            return None
        return boot_id, int(raw_mono)

    def _read_stamp(self) -> dict[str, Any] | None:
        path = Path(self._config_dir) / STAMP_FILE
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        keys = ("digest", "household_sha", "policies_sha", "satellites_sha", "secrets_sha", "page_secrets_sha")
        if not all(isinstance(data.get(k), str) and _HEX64.fullmatch(data[k]) for k in keys):
            return None
        want = hashlib.sha256(f"{data['household_sha']}\n{data['policies_sha']}\n{data['satellites_sha']}\n{data['secrets_sha']}".encode()).hexdigest()
        if data["digest"] != want:
            return None
        return data

    def _draft_hashes(self) -> tuple[str, str, str, str] | None:
        try:
            hh = json.loads(self._ws.household_path.read_text(encoding="utf-8"))
            if not isinstance(hh, dict):
                return None
            pol = hh.get("policy")
            if isinstance(pol, dict) and isinstance(pol.get("dir"), str) and (pol["dir"] == "policies" or pol["dir"].replace("\\", "/").endswith("/policies")):
                pol["dir"] = "policies"
            hh_sha = hashlib.sha256(json.dumps(hh, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
            pol_dir = self._ws.root / "policies"
            pol_items = sorted(
                (p.relative_to(pol_dir).as_posix(), p.read_bytes())
                for p in (pol_dir.rglob("*.lua") if pol_dir.is_dir() else ())
                if p.is_file() and not any(part.startswith(".") for part in p.relative_to(pol_dir).parts)
            )
            pol_sha = hashlib.sha256("".join(f"{k}\0{hashlib.sha256(v).hexdigest()}\n" for k, v in pol_items).encode("utf-8")).hexdigest()
            sat_dir = self._ws.satellite_dir
            sat_items = sorted(
                (p.name, p.read_bytes())
                for p in (sat_dir.glob("*.toml") if sat_dir.is_dir() else ())
                if p.is_file() and not p.name.startswith(".")
            )
            sat_sha = hashlib.sha256("".join(f"{k}\0{hashlib.sha256(v).hexdigest()}\n" for k, v in sat_items).encode("utf-8")).hexdigest()
            sec_raw = self._ws.secrets_path.read_bytes() if self._ws.secrets_path.is_file() else b""
            sec_sha = hashlib.sha256(sec_raw).hexdigest()
            return hh_sha, pol_sha, sat_sha, sec_sha
        except (OSError, ValueError):
            return None

    def _has_pending_deletions(self) -> bool:
        dk = read_json(self._ws.admin / "deleted-keys.json", [])
        df = read_json(self._ws.admin / "deleted-files.json", {})
        return bool(dk) or any(bool(v) for v in df.values() if isinstance(v, dict))

    def apply_status(self) -> dict[str, Any]:
        stamp = self._read_stamp()
        raw_at = stamp.get("applied_at") if stamp else None
        applied_at = float(raw_at) if isinstance(raw_at, (int, float)) and not isinstance(raw_at, bool) and math.isfinite(raw_at) else None
        if stamp is None:
            return {
                "state": "draft",
                "message": f"Saved here, not in use yet. To use it, run this on the machine: {APPLY_COMMAND}",
                "command": APPLY_COMMAND,
                "applied_at": None,
                "in_use_since": None,
            }
        try:
            hh_stat = os.lstat(Path(self._config_dir) / "household.json")
        except OSError:
            hh_stat = None
        if hh_stat is None or not stat.S_ISREG(hh_stat.st_mode):
            return {
                "state": "draft",
                "message": f"Changed outside this page: run {REFRESH_COMMAND}",
                "command": REFRESH_COMMAND,
                "applied_at": applied_at,
                "in_use_since": None,
            }
        meta_keys = ("household_mtime_ns", "household_size", "household_ino")
        has_meta = all(isinstance(stamp.get(k), int) and not isinstance(stamp.get(k), bool) for k in meta_keys)
        changed_outside = (
            (hh_stat.st_mtime_ns, hh_stat.st_size, hh_stat.st_ino) != (stamp["household_mtime_ns"], stamp["household_size"], stamp["household_ino"])
            if has_meta
            else (applied_at is None or hh_stat.st_mtime > applied_at)
        )
        if changed_outside:
            return {
                "state": "draft",
                "message": f"Changed outside this page: run {REFRESH_COMMAND}",
                "command": REFRESH_COMMAND,
                "applied_at": applied_at,
                "in_use_since": None,
            }
        now = self._clock()
        if applied_at is None or applied_at > now or hh_stat.st_mtime > now:
            return {
                "state": "draft",
                "message": f"The stamp time does not match the clock: run {REFRESH_COMMAND}",
                "command": REFRESH_COMMAND,
                "applied_at": applied_at,
                "in_use_since": None,
            }
        hashes = self._draft_hashes()
        if (
            hashes is None
            or self._has_pending_deletions()
            or hashes != (stamp["household_sha"], stamp["policies_sha"], stamp["satellites_sha"], stamp["page_secrets_sha"])
        ):
            return {
                "state": "draft",
                "message": f"Saved here, not in use yet. To use it, run this on the machine: {APPLY_COMMAND}",
                "command": APPLY_COMMAND,
                "applied_at": applied_at,
                "in_use_since": None,
            }
        stamp_boot = stamp.get("boot_id") if isinstance(stamp.get("boot_id"), str) else ""
        stamp_mono = stamp.get("monotonic_us")
        core = self._core_start()
        same_boot_after = (
            core is not None
            and bool(stamp_boot)
            and core[0] == stamp_boot
            and isinstance(stamp_mono, int)
            and not isinstance(stamp_mono, bool)
            and stamp_mono > 0
            and core[1] >= stamp_mono
        )
        rebooted = core is not None and bool(stamp_boot) and bool(core[0]) and core[0] != stamp_boot
        if same_boot_after or rebooted:
            in_use_since = (
                applied_at + (core[1] - stamp_mono) / 1_000_000.0
                if same_boot_after and core is not None and isinstance(stamp_mono, int) and not isinstance(stamp_mono, bool)
                else None
            )
            return {
                "state": "in_use",
                "message": "The assistant started with these settings.",
                "command": APPLY_COMMAND,
                "applied_at": applied_at,
                "in_use_since": in_use_since,
            }
        return {
            "state": "applied",
            "message": "Applied to the assistant's settings. Restart the assistant to put them in use.",
            "command": APPLY_COMMAND,
            "applied_at": applied_at,
            "in_use_since": None,
        }

    # ---------------------------------------------------------------- what is kept

    def stored(self) -> list[dict[str, Any]]:
        cfg = self._ws.current().cfg
        if cfg is None:
            return []
        state = cfg.state_dir.expanduser()

        def size(*paths: Path) -> int:
            total = 0
            for p in paths:
                try:
                    total += p.stat().st_size
                except OSError:
                    continue
            return total

        files = self._records()
        kept = [
            {"id": "memory", "title": "Memory", "says": "What people asked it to remember, and recent conversations. Kept until somebody says “forget that”.",
             "bytes": size(state / "memory.sqlite", state / "memory.sqlite-wal"), "can_delete": False, "why_not": GAPS["forget_memory"]},
            {"id": "timers", "title": "Timers", "says": "Running timers, so that a restart does not lose them. Gone when they ring.",
             "bytes": size(state / "timers.sqlite"), "can_delete": False, "why_not": "Say “cancel all timers” to the assistant."},
            {"id": "record", "title": "Record of requests", "bytes": size(*(files or ())), "can_delete": True, "why_not": "",
             "says": f"What was said and answered, for finding mistakes. Deleted after {cfg.debug.keep_days} days." if cfg.debug.save_requests
             else "Switched off. Nothing new is written down."},
        ]
        if files is None:  # an empty folder and one that cannot be opened are not the same
            for row in kept:
                row |= {"bytes": None, "says": f"{row['says']} {NOT_VISIBLE}", "can_delete": False, "why_not": row["why_not"] or NOT_VISIBLE}
        return kept


def unseen_satellites(household: dict[str, Any], satellites: dict[str, str], labels: dict[str, Any]) -> list[str]:
    """Gateway satellites listed in household.json whose settings file is not in this folder."""
    gateways = [str(d.get("device_id") or "").strip() for d in household.get("devices", []) if isinstance(d, dict) and d.get("gateway")]
    return [satellite_name(labels, d) for d in gateways if d and d not in satellites]  # spaces around an id are cut as the core does


def unseen_speech_service(name: str, title: str, unseen: list[str]) -> dict[str, Any]:
    what_speech = "speech to text" if name == "hearing" else "voice"
    return _service(
        name,
        title,
        "unknown",
        f"Each satellite brings its own {what_speech}, and this page does not see those settings. Listed: {', '.join(unseen)}.",
        "Check the settings file on each satellite.",
    )


def _service(name: str, title: str, state: str, says: str, next_step: str = "") -> dict[str, Any]:
    return {"id": name, "title": title, "state": state, "says": says, "next": next_step}


def _when(turn: dict[str, Any]) -> float:
    try:
        return datetime.fromisoformat(str(turn.get("ts"))).timestamp()
    except ValueError:
        return 0.0


def _shown(turn: dict[str, Any]) -> dict[str, Any]:
    """One request for the page. Only a turn that the core itself marked as not private is shown; an older record has no mark, so it
    counts as private. Of a private one there is only the time."""
    request_id = hashlib.sha256(f"{turn.get('session_id')}/{turn.get('turn_id')}".encode()).hexdigest()[:12]
    base = {"id": request_id, "at": _when(turn)}
    if turn.get("private") is not False or turn.get("mode") != "normal":
        return {**base, **PRIVATE}
    titles = tool_titles()
    tools = [str(t) for t in turn.get("tools") or []]
    calls = [c for c in turn.get("calls") or [] if isinstance(c, dict)]
    ms = sum(c["total_ms"] for c in calls if isinstance(c.get("total_ms"), (int, float)))
    via = str(turn.get("via") or "")
    skill, did = next(((titles[t][0], titles[t][1]) for t in tools if t in titles), ("", "Answered" if turn.get("reply") else "Said nothing"))
    reason = re.sub(r"[_-]", " ", str(turn.get("reason") or ""))
    return {**base, "private": False, "satellite": str(turn.get("device_id") or ""), "person": str(turn.get("person") or ""), "heard": str(turn.get("heard") or ""),
            "reply": str(turn.get("reply") or ""), "did": did, "skill": skill, "outcome": str(turn.get("outcome") or ""),
            "why": _WHY.get(via, f"It chose the skill “{via}” at once." if via else "") + (f" ({reason})" if reason else ""), "ms": int(ms) if calls else None}


def name_of(ws: Workspace, device_id: str) -> str:
    return satellite_name(ws.current().draft.labels, device_id)


def version() -> str:
    """The commit this runs from, when it runs from a checkout."""
    head = Path(__file__).resolve().parents[4] / ".git"
    try:
        if head.is_file():
            head = Path(head.read_text().partition("gitdir: ")[2].strip())
        ref = (head / "HEAD").read_text().strip()
        if ref.startswith("ref: "):
            name = ref[5:]
            common = head / "commondir"
            root = (head / common.read_text().strip()) if common.is_file() else head
            ref = (root / name).read_text().strip()
        return ref[:10]
    except OSError:
        return os.environ.get("ONMYSAYSO_COMMIT", "")[:10]
