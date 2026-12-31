"""CLI and helpers for turning marked moments into local simhouse scenes and replaying them at night.

Usage:
    python -m evals.simhouse.moments list [--state-dir DIR]
    python -m evals.simhouse.moments show <id> [--state-dir DIR]
    python -m evals.simhouse.moments make <id> --should <choice> [--value VALUE] [--state-dir DIR]
    python -m evals.simhouse.moments run [--state-dir DIR] [--mode fast|full | --full] [--config PATH] [--household-config PATH]
    python -m evals.simhouse.moments delete <id> [--state-dir DIR]

Shared layout under ``<state_dir>``:
- ``marked-moments/<id>.json`` (dir 0700, file 0600, no symlinks; written by core)
- ``local-scenes/<id>.yaml`` (dir 0700, file 0600, atomic, no symlinks; never committed)
- ``replay-reports/YYYY-MM-DD.json`` and ``latest-summary.json`` (dir 0700, file 0600)

Nothing in a moment's ``note`` is ever turned into an expectation: only the adult's explicit
``--should`` choice (and optional ``--value``) determines the checks.
"""

from __future__ import annotations

import argparse
import datetime as dt
import enum
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, assert_never

from onmysayso_client.settings import on_house_network
from onmysayso_voice.speakerid.access import PROFILES

from evals.simhouse import SATELLITES
from evals.simhouse.runner import SceneResult, run_scene
from evals.simhouse.schema import (
    BookSpec,
    ExpectSpec,
    HouseSpec,
    LightSpec,
    LineSpec,
    PersonSpec,
    PlayerSpec,
    Scene,
    TrackSpec,
    dump_scene,
    load_scene,
)
from evals.simhouse.speech import FullModeConfig, FullModeError, HonestSkip, load_full_config

CORE_DIR = Path(__file__).resolve().parents[2] / "core-py"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from household.authority import ProfileName  # noqa: E402
from household.config import (  # noqa: E402
    PolicyConfig,
    _load_config_json,
    _parse_policy,
    normalize_llm_base,
)
from household.decisions import ModelRouteFacts, unwrap_decision  # noqa: E402
from household.policy_engine import PolicyDispatcher  # noqa: E402
from household.policy_lua import default_policy_engines  # noqa: E402

DEFAULT_STATE_DIR = Path("/var/lib/onmysayso")
MOMENTS_SUBDIR = "marked-moments"
LOCAL_SCENES_SUBDIR = "local-scenes"
REPORTS_SUBDIR = "replay-reports"
LATEST_SUMMARY_FILENAME = "latest-summary.json"
FULL_MODE_TRIES = 3

MOMENT_ID_RE = re.compile(r"^[0-9a-f]{12}$")
_PLACE_RE = re.compile(r"^[a-z][a-z0-9_-]*$")
_VALID_ROLES = frozenset({"adult", "teen", "child", "guest"})

_VIA_TO_SATELLITE: dict[str, str] = {
    "room_speaker": "room_speaker",
    "esphome": "room_speaker",
    "esphome_satellite": "room_speaker",
    "speaker": "room_speaker",
    "computer": "computer",
    "local": "computer",
    "local_satellite": "computer",
    "desktop": "computer",
    "matrix_call": "matrix_call",
    "call": "matrix_call",
    "livekit": "matrix_call",
    "matrix_chat": "matrix_chat",
    "matrix": "matrix_chat",
    "chat": "matrix_chat",
    "text": "matrix_chat",
}


class ShouldChoice(enum.StrEnum):
    """Plain-word expectations chosen explicitly by an adult."""

    DID_NOTHING = "did-nothing"
    LIGHT_ON = "light-on"
    LIGHT_OFF = "light-off"
    SET_TIMER = "set-timer"
    PLAYED = "played"
    DID_NOT_ANSWER = "did-not-answer"
    ANSWERED_WRONG_PERSON = "answered-wrong-person"
    DID_NOT_SAY = "did-not-say"


_SHOULD_ALIASES: dict[str, ShouldChoice] = {
    "did-nothing": ShouldChoice.DID_NOTHING,
    "nothing": ShouldChoice.DID_NOTHING,
    "light-on": ShouldChoice.LIGHT_ON,
    "turned-a-light-on": ShouldChoice.LIGHT_ON,
    "turned-light-on": ShouldChoice.LIGHT_ON,
    "light-off": ShouldChoice.LIGHT_OFF,
    "turned-a-light-off": ShouldChoice.LIGHT_OFF,
    "turned-light-off": ShouldChoice.LIGHT_OFF,
    "set-timer": ShouldChoice.SET_TIMER,
    "set-a-timer": ShouldChoice.SET_TIMER,
    "timer": ShouldChoice.SET_TIMER,
    "played": ShouldChoice.PLAYED,
    "played-this": ShouldChoice.PLAYED,
    "did-not-answer": ShouldChoice.DID_NOT_ANSWER,
    "no-answer": ShouldChoice.DID_NOT_ANSWER,
    "answered-wrong-person": ShouldChoice.ANSWERED_WRONG_PERSON,
    "answered-the-wrong-person": ShouldChoice.ANSWERED_WRONG_PERSON,
    "wrong-person": ShouldChoice.ANSWERED_WRONG_PERSON,
    "did-not-say": ShouldChoice.DID_NOT_SAY,
    "did-not-say-something": ShouldChoice.DID_NOT_SAY,
}


def parse_should(raw: str) -> ShouldChoice:
    key = "-".join(raw.strip().lower().replace("_", " ").split())
    if key not in _SHOULD_ALIASES:
        choices = ", ".join(c.value for c in ShouldChoice)
        raise ValueError(f"unknown --should choice {raw!r}; choose one of: {choices}")
    return _SHOULD_ALIASES[key]


def validate_moment_id(moment_id: str) -> str:
    cleaned = moment_id.strip()
    if not MOMENT_ID_RE.fullmatch(cleaned):
        raise ValueError(f"invalid moment id {moment_id!r} (expected 12 lowercase hex characters)")
    return cleaned


def _ensure_private_dir(path: Path) -> Path:
    if path.is_symlink():
        raise ValueError(f"refusing symlink directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"refusing symlink directory: {path}")
    os.chmod(path, 0o700)
    return path


def _read_nofollow(path: Path) -> str:
    if path.is_symlink():
        raise ValueError(f"refusing symlink file: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    with os.fdopen(fd, "r", encoding="utf-8") as fh:
        return fh.read()


def _write_atomic_private(path: Path, text: str) -> None:
    if path.is_symlink():
        raise ValueError(f"refusing to overwrite symlink: {path}")
    _ensure_private_dir(path.parent)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    finally:
        if os.path.lexists(tmp_name):
            os.unlink(tmp_name)


def _unlink_nofollow(path: Path) -> bool:
    if path.is_symlink():
        raise ValueError(f"refusing to delete symlink: {path}")
    if not path.exists():
        return False
    if not path.is_file():
        raise ValueError(f"refusing to delete non-file: {path}")
    path.unlink()
    return True


@dataclass(frozen=True)
class MomentTurn:
    ts: str
    heard: str
    reply: str
    tools: tuple[str, ...] = ()
    via: str = ""
    outcome: str = ""
    addressed: str = ""
    mode: str = "normal"


@dataclass(frozen=True)
class Moment:
    version: int
    id: str
    ts: str
    place: str
    device_id: str
    room: str
    person: str
    role: str
    note: str
    code: str
    turns: tuple[MomentTurn, ...]

    @property
    def marked_turn(self) -> MomentTurn:
        return self.turns[-1]


def _parse_moment_dict(raw: Any, source: str) -> Moment:
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: moment file must be a JSON object")
    if raw.get("version") != 1:
        raise ValueError(f"{source}: unsupported moment version {raw.get('version')!r}")
    mid = validate_moment_id(str(raw.get("id", "")))
    turns_raw = raw.get("turns")
    if not isinstance(turns_raw, list) or not turns_raw:
        raise ValueError(f"{source}: moment must contain at least one turn")
    turns: list[MomentTurn] = []
    for i, item in enumerate(turns_raw):
        if not isinstance(item, dict):
            raise ValueError(f"{source}: turns[{i}] must be a JSON object")
        tools_raw = item.get("tools") or ()
        if not isinstance(tools_raw, list):
            raise ValueError(f"{source}: turns[{i}].tools must be a list")
        turns.append(
            MomentTurn(
                ts=str(item.get("ts", "")),
                heard=str(item.get("heard", "")),
                reply=str(item.get("reply", "")),
                tools=tuple(str(t) for t in tools_raw),
                via=str(item.get("via", "")),
                outcome=str(item.get("outcome", "")),
                addressed=str(item.get("addressed", "")),
                mode=str(item.get("mode", "normal") or "normal"),
            )
        )
    place = str(raw.get("place", "home") or "home").strip().lower()
    if not _PLACE_RE.fullmatch(place):
        place = "home"
    role = str(raw.get("role", "guest") or "guest").strip().lower()
    if role not in _VALID_ROLES:
        role = "guest"
    return Moment(
        version=1,
        id=mid,
        ts=str(raw.get("ts", "")),
        place=place,
        device_id=str(raw.get("device_id", "")),
        room=str(raw.get("room", "kitchen") or "kitchen").strip().lower(),
        person=str(raw.get("person", "Speaker") or "Speaker").strip(),
        role=role,
        note=str(raw.get("note", "") or ""),
        code=str(raw.get("code", "unknown") or "unknown"),
        turns=tuple(turns),
    )


def load_moment(state_dir: Path, moment_id: str) -> Moment:
    mid = validate_moment_id(moment_id)
    folder = state_dir / MOMENTS_SUBDIR
    if folder.is_symlink():
        raise ValueError(f"refusing symlink directory: {folder}")
    path = folder / f"{mid}.json"
    if not path.exists() and not path.is_symlink():
        raise FileNotFoundError(f"moment {mid} not found")
    data = json.loads(_read_nofollow(path))
    moment = _parse_moment_dict(data, str(path))
    if moment.id != mid:
        raise ValueError(f"{path}: file name id {mid!r} does not match content id {moment.id!r}")
    return moment


def list_moments(state_dir: Path) -> list[Moment]:
    folder = state_dir / MOMENTS_SUBDIR
    if folder.is_symlink():
        raise ValueError(f"refusing symlink directory: {folder}")
    if not folder.is_dir():
        return []
    out: list[Moment] = []
    for path in sorted(folder.glob("*.json")):
        if path.is_symlink() or not MOMENT_ID_RE.fullmatch(path.stem):
            continue
        try:
            moment = _parse_moment_dict(json.loads(_read_nofollow(path)), str(path))
        except (ValueError, json.JSONDecodeError, OSError):
            continue
        if moment.id == path.stem:
            out.append(moment)
    out.sort(key=lambda m: (m.ts, m.id))
    return out


def _satellite_for_via(via: str) -> str:
    key = via.strip().lower()
    sat = _VIA_TO_SATELLITE.get(key)
    if sat in SATELLITES:
        return sat
    return "matrix_chat"


def _light_spec_for_target(target: str, room: str, *, on: bool) -> LightSpec:
    cleaned = target.strip()
    if cleaned.startswith("light."):
        name = cleaned.removeprefix("light.").replace("_", " ").title()
        return LightSpec(name=name, room=room, entity_id=cleaned, on=on)
    return LightSpec(name=cleaned, room=room, on=on)


def _clean_person_name(name: str, fallback: str = "Speaker") -> str:
    stripped = name.strip()
    return stripped if stripped else fallback


def build_scene_from_moment(
    moment: Moment,
    should: ShouldChoice,
    *,
    value: str | None = None,
    room_override: str | None = None,
) -> Scene:
    """Build a deterministic simhouse ``Scene`` from a marked moment and explicit adult choice.

    ``moment.note`` is intentionally never inspected here: only ``should`` and ``value``
    determine the scene's expectations.
    """
    room = (room_override or moment.room or "kitchen").strip().lower()
    sat = _satellite_for_via(moment.marked_turn.via)
    person_name = _clean_person_name(moment.person)
    people: list[PersonSpec] = [PersonSpec(name=person_name, role=moment.role, known=True)]

    lights: list[LightSpec] = []
    players: list[PlayerSpec] = [PlayerSpec(name=f"{room.title()} Speaker", room=room)]
    tracks: list[TrackSpec] = []
    books: list[BookSpec] = []
    settings: dict[str, Any] = {
        "room_kind": "shared",
        "listen_s": 0.8,
        "moment_id": moment.id,
        "moment_mode": moment.marked_turn.mode,
    }
    expect: list[ExpectSpec] = []
    val = value.strip() if value is not None else ""

    match should:
        case ShouldChoice.DID_NOTHING:
            light_target = val or room
            lights.append(_light_spec_for_target(light_target, room, on=False))
            expect = [
                ExpectSpec("light_off", {"target": light_target}),
                ExpectSpec("nothing_playing", {"value": True}),
                ExpectSpec("timer_count", {"count": 0}),
                ExpectSpec("alarm_count", {"count": 0}),
                ExpectSpec("reminder_count", {"count": 0}),
            ]
        case ShouldChoice.LIGHT_ON:
            if not val:
                raise ValueError("--should light-on requires --value <light name, room, or entity_id>")
            lights.append(_light_spec_for_target(val, room, on=False))
            expect = [ExpectSpec("light_on", {"target": val})]
        case ShouldChoice.LIGHT_OFF:
            if not val:
                raise ValueError("--should light-off requires --value <light name, room, or entity_id>")
            lights.append(_light_spec_for_target(val, room, on=True))
            expect = [ExpectSpec("light_off", {"target": val})]
        case ShouldChoice.SET_TIMER:
            params: dict[str, Any] = {"count": 1}
            if val:
                params["label"] = val
            expect = [ExpectSpec("timer_count", params)]
        case ShouldChoice.PLAYED:
            if not val:
                raise ValueError("--should played requires --value <track title>")
            tracks.append(TrackSpec(title=val))
            expect = [ExpectSpec("music_playing_in", {"room": room, "title": val})]
        case ShouldChoice.DID_NOT_ANSWER:
            settings["allow_zero_turns"] = True
            expect = [ExpectSpec("turn_count_at_most", {"count": 0})]
        case ShouldChoice.ANSWERED_WRONG_PERSON:
            if not val:
                raise ValueError("--should answered-wrong-person requires --value <expected person>")
            if not any(p.slug == val.lower() for p in people):
                people.append(PersonSpec(name=val, role="adult", known=True))
            expect = [ExpectSpec("person_recognized_as", {"person": val, "turn": -1})]
        case ShouldChoice.DID_NOT_SAY:
            if not val:
                raise ValueError("--should did-not-say requires --value <forbidden phrase>")
            expect = [ExpectSpec("wording_excludes", {"text": val})]
        case _ as unreachable:
            assert_never(unreachable)

    lines: list[LineSpec] = []
    for idx, turn in enumerate(moment.turns):
        heard = turn.heard
        wake = False if sat == "matrix_chat" else (True if idx == 0 or turn.addressed != "followup" else False)
        lines.append(LineSpec(who=person_name, say=heard, stt_as=heard, wake=wake))

    # Strip internal metadata keys that simhouse's strict schema rejects.
    # moment_mode is checked via the moment file / caller when enforcing full-mode privacy.
    clean_settings = {k: v for k, v in settings.items() if not k.startswith("moment_")}
    return Scene(
        name=f"moment_{moment.id}",
        description=f"Local regression scene created from marked moment {moment.id} (should: {should.value}).",
        skills=(),
        when=moment.ts or "2027-01-01T12:00:00",
        place=moment.place,
        room=room,
        satellites=(sat,),
        people=tuple(people),
        house=HouseSpec(
            lights=tuple(lights),
            players=tuple(players),
            books=tuple(books),
            tracks=tuple(tracks),
            default_room=room,
        ),
        lines=tuple(lines),
        expect=tuple(expect),
        settings=clean_settings,
    )


def _profile_for_role(role: str) -> ProfileName:
    cleaned = role.strip().lower()
    if cleaned == "adult":
        return ProfileName.ADULT
    if cleaned == "teen":
        return ProfileName.TEEN
    if cleaned == "child":
        return ProfileName.CHILD
    if cleaned == "guest":
        return ProfileName.GUEST
    return ProfileName.UNKNOWN


@dataclass(frozen=True)
class HouseholdHostedPolicy:
    """Minimal subset of household config needed to check hosted-model routing without reading secrets."""

    hosted_url: str | None
    hosted_prefer: bool
    policy: PolicyConfig


def _load_optional_household_policy(path_arg: Path | None) -> HouseholdHostedPolicy | None:
    if path_arg is None or str(path_arg) == "none":
        return None
    raw = _load_config_json(_read_nofollow(path_arg))
    if not isinstance(raw, dict):
        raise ValueError("household config root must be a JSON object")
    hosted_raw = raw.get("hosted")
    hosted_url: str | None = None
    hosted_prefer = False
    if hosted_raw is not None:
        if not isinstance(hosted_raw, dict):
            raise ValueError("household config 'hosted' must be an object")
        url_val = hosted_raw.get("url")
        hosted_url = str(url_val).strip() if isinstance(url_val, str) and url_val.strip() else None
        hosted_prefer = bool(hosted_raw.get("prefer", False))
    policy = _parse_policy(raw.get("policy"), config_dir=path_arg.resolve().parent, engines=default_policy_engines())
    return HouseholdHostedPolicy(hosted_url=hosted_url, hosted_prefer=hosted_prefer, policy=policy)


def check_full_llm_allowed(
    scene: Scene,
    full_cfg: FullModeConfig,
    household_policy: HouseholdHostedPolicy | None,
    *,
    moment_mode: str = "normal",
) -> tuple[bool, str]:
    """Allow local LLMs; refuse hosted/external LLMs unless household settings already send each speaker's words there."""
    if on_house_network(full_cfg.llm_url):
        return True, "local model endpoint on house network"

    if household_policy is None:
        return False, "refusing hosted LLM in --full mode without --household-config confirming this person's words already go there"
    if not household_policy.hosted_url or not household_policy.hosted_prefer:
        return False, "refusing hosted LLM in --full mode: household config does not prefer a hosted model"
    try:
        want_url = normalize_llm_base(full_cfg.llm_url)
        allowed_url = normalize_llm_base(household_policy.hosted_url)
    except ValueError as exc:
        return False, f"refusing hosted LLM in --full mode: invalid URL ({exc})"
    if want_url != allowed_url:
        return False, f"refusing hosted LLM {want_url!r}: does not match household configured hosted endpoint"

    mode_low = (moment_mode or "normal").strip().lower()
    private_turn = mode_low in ("private", "off_the_record", "off-the-record", "local_only")
    if private_turn:
        return False, f"refusing hosted LLM in --full mode: turn mode {mode_low!r} must stay local"

    speakers_by_slug = {ln.who.strip().lower() for ln in scene.lines if not ln.event}
    checked = [p for p in scene.people if p.slug in speakers_by_slug] or list(scene.people)
    dispatcher = PolicyDispatcher(engines=default_policy_engines(), policies=household_policy.policy.decisions)
    for person in checked:
        profile = _profile_for_role(person.role)
        caps = PROFILES[profile.value].value
        facts = ModelRouteFacts(
            caps=caps,
            guest=profile in (ProfileName.GUEST, ProfileName.UNKNOWN),
            private_turn=False,
            holds_private=False,
            no_store=False,
            own_private_reader=False,
            prefer_hosted=True,
            has_local=True,
            local_is_private=True,
            unsure_whose=(profile is ProfileName.UNKNOWN),
            zone_can_store=True,
        )
        outcome = unwrap_decision(dispatcher.decide("model_route", facts))
        if not outcome.use_hosted:
            return False, f"refusing hosted LLM in --full mode: household policy keeps role {person.role!r} local"

    return True, "hosted LLM explicitly allowed by household settings for speaker(s)"


def _isolated_environ(*, mode: str, full_cfg: FullModeConfig | None, llm_allowed_hosted: bool) -> dict[str, str]:
    """Never pass house tokens (HA, ABS, device tokens) into a simulated scene run."""
    if mode != "full" or full_cfg is None:
        return {}
    key_name = full_cfg.llm_api_key_env.strip()
    if key_name and key_name in os.environ and (llm_allowed_hosted or on_house_network(full_cfg.llm_url)):
        return {key_name: os.environ[key_name]}
    return {}


def _load_local_scenes(state_dir: Path) -> list[tuple[str, Path, Scene]]:
    folder = state_dir / LOCAL_SCENES_SUBDIR
    if folder.is_symlink():
        raise ValueError(f"refusing symlink directory: {folder}")
    if not folder.is_dir():
        return []
    out: list[tuple[str, Path, Scene]] = []
    for path in sorted(folder.glob("*.yaml")):
        if path.is_symlink() or not MOMENT_ID_RE.fullmatch(path.stem):
            continue
        out.append((path.stem, path, load_scene(path)))
    return out


def _attempt_record(attempt_no: int, res: SceneResult) -> dict[str, Any]:
    return {
        "try": attempt_no,
        "ok": res.ok,
        "skipped": res.skipped,
        "checks_failed": [c.kind for c in res.failed_checks],
        "error": res.error or res.skip_reason,
    }


def _classify_attempts(attempts: list[dict[str, Any]]) -> str:
    if any(a["skipped"] for a in attempts):
        return "skipped"
    passed = sum(1 for a in attempts if a["ok"])
    if passed == len(attempts):
        return "passing"
    if passed > 0:
        return "flaky"
    if all(a["error"] for a in attempts):
        return "error"
    return "failing"


def _summary_line(counts: dict[str, int]) -> str:
    parts = [f"{counts[k]} {k}" for k in ("passing", "failing", "flaky", "skipped", "error") if counts[k] > 0]
    return ", ".join(parts) if parts else "0 scenes"


def run_local_scenes(
    state_dir: Path,
    *,
    mode: str = "fast",
    config_path: Path | None = None,
    household_config_path: Path | None = None,
    seed: int = 20261230,
    report_dir: Path | None = None,
    today: str | None = None,
    scene_runner: Any = run_scene,
) -> dict[str, Any]:
    """Run every local scene under ``<state_dir>/local-scenes/`` and write report + short summary."""
    if mode not in ("fast", "full"):
        raise ValueError(f"invalid mode {mode!r} (expected 'fast' or 'full')")
    cfg_path = None if config_path is None or str(config_path) == "none" else config_path
    full_cfg: FullModeConfig | None = None
    household_policy = _load_optional_household_policy(household_config_path)

    if mode == "full":
        try:
            full_cfg = load_full_config(cfg_path, dict(os.environ))
        except (HonestSkip, FullModeError) as exc:
            report_date = today or dt.date.today().isoformat()
            report = {
                "date": report_date,
                "mode": mode,
                "total": 0,
                "passing": 0,
                "failing": 0,
                "flaky": 0,
                "skipped": 1,
                "errors": 0,
                "summary_line": "1 skipped",
                "reason": str(exc),
                "scenes": [],
            }
            _write_reports(report_dir or (state_dir / REPORTS_SUBDIR), report)
            return report

    scenes = _load_local_scenes(state_dir)
    max_tries = FULL_MODE_TRIES if mode == "full" else 1
    results_payload: list[dict[str, Any]] = []
    counts = {"passing": 0, "failing": 0, "flaky": 0, "skipped": 0, "error": 0}

    for mid, _path, scene in scenes:
        sat = scene.satellites[0]
        moment_mode = "normal"
        try:
            moment_mode = load_moment(state_dir, mid).marked_turn.mode
        except (FileNotFoundError, ValueError, OSError):
            moment_mode = "normal"

        llm_hosted_ok = False
        if mode == "full" and full_cfg is not None:
            allowed, reason = check_full_llm_allowed(scene, full_cfg, household_policy, moment_mode=moment_mode)
            if not allowed:
                counts["skipped"] += 1
                results_payload.append({
                    "id": mid,
                    "scene": scene.name,
                    "satellite": sat,
                    "status": "skipped",
                    "tries": 0,
                    "attempts": [],
                    "checks_failed": [],
                    "error": reason,
                })
                continue
            llm_hosted_ok = not on_house_network(full_cfg.llm_url)

        env = _isolated_environ(mode=mode, full_cfg=full_cfg, llm_allowed_hosted=llm_hosted_ok)
        attempts: list[dict[str, Any]] = []
        for attempt_no in range(1, max_tries + 1):
            res = scene_runner(
                scene,
                sat,
                speed=mode,
                seed=seed + (attempt_no - 1),
                config_path=cfg_path if mode == "full" else None,
                environ=env,
            )
            rec = _attempt_record(attempt_no, res)
            attempts.append(rec)
            if res.ok or res.skipped:
                break

        status = _classify_attempts(attempts)
        counts[status] += 1
        failed_checks = sorted({k for a in attempts for k in a["checks_failed"]})
        last_error = next((a["error"] for a in reversed(attempts) if a["error"]), "")
        results_payload.append({
            "id": mid,
            "scene": scene.name,
            "satellite": sat,
            "status": status,
            "tries": len(attempts),
            "attempts": attempts,
            "checks_failed": failed_checks,
            "error": last_error,
        })

    report_date = today or dt.date.today().isoformat()
    report: dict[str, Any] = {
        "date": report_date,
        "mode": mode,
        "total": len(results_payload),
        "passing": counts["passing"],
        "failing": counts["failing"],
        "flaky": counts["flaky"],
        "skipped": counts["skipped"],
        "errors": counts["error"],
        "summary_line": _summary_line(counts),
        "scenes": results_payload,
    }
    _write_reports(report_dir or (state_dir / REPORTS_SUBDIR), report)
    return report


def _write_reports(reports_dir: Path, report: dict[str, Any]) -> None:
    _ensure_private_dir(reports_dir)
    date_path = reports_dir / f"{report['date']}.json"
    _write_atomic_private(date_path, json.dumps(report, indent=2) + "\n")
    summary = {
        "date": report["date"],
        "mode": report["mode"],
        "total": report["total"],
        "passing": report["passing"],
        "failing": report["failing"],
        "flaky": report["flaky"],
        "skipped": report["skipped"],
        "errors": report["errors"],
        "summary_line": report["summary_line"],
        "scenes": [
            {
                "id": s["id"],
                "status": s["status"],
                "tries": s["tries"],
                "checks_failed": s["checks_failed"],
            }
            for s in report["scenes"]
        ],
    }
    _write_atomic_private(reports_dir / LATEST_SUMMARY_FILENAME, json.dumps(summary, indent=2) + "\n")


def _cmd_list(args: argparse.Namespace) -> int:
    moments = list_moments(args.state_dir)
    if not moments:
        print("No marked moments.")
        return 0
    scenes_dir = args.state_dir / LOCAL_SCENES_SUBDIR
    for m in moments:
        has_scene = (scenes_dir / f"{m.id}.yaml").is_file() and not (scenes_dir / f"{m.id}.yaml").is_symlink()
        mark = "[test]" if has_scene else "[new] "
        heard = m.marked_turn.heard.replace("\n", " ")[:60]
        print(f"{mark} {m.id}  {m.ts}  {m.place}/{m.room}  {m.person} ({m.role})  heard={heard!r}")
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    moment = load_moment(args.state_dir, args.id)
    print(f"id:        {moment.id}")
    print(f"ts:        {moment.ts}")
    print(f"place:     {moment.place}")
    print(f"room:      {moment.room}")
    print(f"device_id: {moment.device_id}")
    print(f"person:    {moment.person} ({moment.role})")
    print(f"code:      {moment.code}")
    print(f"note (shown for context only, never turned into an expectation): {moment.note!r}")
    print("turns:")
    for i, t in enumerate(moment.turns):
        tag = " (marked)" if i == len(moment.turns) - 1 else ""
        print(f"  [{i}]{tag} {t.ts} via={t.via or '?'} mode={t.mode} addressed={t.addressed or '?'} outcome={t.outcome or '?'}")
        print(f"      heard: {t.heard!r}")
        print(f"      reply: {t.reply!r}")
        if t.tools:
            print(f"      tools: {', '.join(t.tools)}")
    return 0


def _cmd_make(args: argparse.Namespace) -> int:
    moment = load_moment(args.state_dir, args.id)
    should = parse_should(args.should)
    scene = build_scene_from_moment(moment, should, value=args.value, room_override=args.room)
    sat = scene.satellites[0]
    mode = "full" if args.full else args.mode
    cfg_path = None if args.config is None or str(args.config) == "none" else args.config
    household_policy = _load_optional_household_policy(args.household_config)
    full_cfg: FullModeConfig | None = None
    llm_hosted_ok = False
    if mode == "full":
        full_cfg = load_full_config(cfg_path, dict(os.environ))
        allowed, reason = check_full_llm_allowed(scene, full_cfg, household_policy, moment_mode=moment.marked_turn.mode)
        if not allowed:
            print(f"REFUSED: {reason}", file=sys.stderr)
            return 2
        llm_hosted_ok = not on_house_network(full_cfg.llm_url)

    env = _isolated_environ(mode=mode, full_cfg=full_cfg, llm_allowed_hosted=llm_hosted_ok)
    res = run_scene(
        scene,
        sat,
        speed=mode,
        seed=args.seed,
        config_path=cfg_path if mode == "full" else None,
        environ=env,
    )
    if res.skipped:
        print(f"SKIPPED ({res.skip_reason}) — scene was NOT saved.", file=sys.stderr)
        return 2
    if res.error:
        print(f"ERROR ({res.error}) — scene was NOT saved.", file=sys.stderr)
        return 2
    if res.ok:
        print(
            f"Scene {scene.name} PASSED on its first run — it does not show the mistake, "
            "so it is NOT counted or saved as a test of that mistake."
        )
        return 1

    out_path = args.state_dir / LOCAL_SCENES_SUBDIR / f"{moment.id}.yaml"
    _write_atomic_private(out_path, dump_scene(scene))
    details = "; ".join(f"{c.kind}: {c.detail}" for c in res.failed_checks)
    print(f"Saved {out_path} (failed as expected: {details}).")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    mode = "full" if args.full else args.mode
    report = run_local_scenes(
        args.state_dir,
        mode=mode,
        config_path=args.config,
        household_config_path=args.household_config,
        seed=args.seed,
        report_dir=args.report_dir,
    )
    print(f"replay ({report['mode']}, {report['date']}): {report['summary_line']}")
    for s in report["scenes"]:
        suffix = f" ({s['error']})" if s["error"] else (f" [{', '.join(s['checks_failed'])}]" if s["checks_failed"] else "")
        print(f"  {s['status']:<7} {s['id']} tries={s['tries']}{suffix}")
    if report["failing"] > 0 or report["errors"] > 0:
        return 1
    if mode == "full" and report["skipped"] > 0:
        return 1
    return 0


def _cmd_delete(args: argparse.Namespace) -> int:
    mid = validate_moment_id(args.id)
    deleted: list[str] = []
    for sub, ext in ((MOMENTS_SUBDIR, ".json"), (LOCAL_SCENES_SUBDIR, ".yaml")):
        folder = args.state_dir / sub
        if folder.is_symlink():
            raise ValueError(f"refusing symlink directory: {folder}")
        path = folder / f"{mid}{ext}"
        if _unlink_nofollow(path):
            deleted.append(str(path))
    if not deleted:
        print(f"Nothing found for moment {mid}.", file=sys.stderr)
        return 1
    for p in deleted:
        print(f"Deleted {p}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m evals.simhouse.moments",
        description="Turn marked moments into local simhouse scenes and replay them.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List marked moments.")
    p_list.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)

    p_show = sub.add_parser("show", help="Show one marked moment (note is never turned into an expectation).")
    p_show.add_argument("id")
    p_show.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)

    p_make = sub.add_parser("make", help="Create a local scene from a moment and verify it fails once.")
    p_make.add_argument("id")
    p_make.add_argument("--should", required=True, help="What should have happened (plain words).")
    p_make.add_argument("--value", default=None, help="Optional target/label/title/person/phrase for --should.")
    p_make.add_argument("--room", default=None, help="Override room name.")
    p_make.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    p_make.add_argument("--mode", choices=("fast", "full"), default="fast")
    p_make.add_argument("--full", action="store_true", help="Run initial check in full mode.")
    p_make.add_argument("--config", type=Path, default=None, help="TOML config for full mode.")
    p_make.add_argument("--household-config", type=Path, default=None, help="Household JSON config for hosted-model check.")
    p_make.add_argument("--seed", type=int, default=20261230)

    p_run = sub.add_parser("run", help="Run all local scenes and write nightly report + short summary.")
    p_run.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    p_run.add_argument("--mode", choices=("fast", "full"), default="fast")
    p_run.add_argument("--full", action="store_true", help="Use real local model (3 tries on failure).")
    p_run.add_argument("--config", type=Path, default=None, help="TOML config for full mode.")
    p_run.add_argument("--household-config", type=Path, default=None, help="Household JSON config for hosted-model check.")
    p_run.add_argument("--report-dir", type=Path, default=None)
    p_run.add_argument("--seed", type=int, default=20261230)

    p_del = sub.add_parser("delete", help="Delete a marked moment and any local scene made from it.")
    p_del.add_argument("id")
    p_del.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)

    args = ap.parse_args(argv)
    try:
        if args.command == "list":
            return _cmd_list(args)
        if args.command == "show":
            return _cmd_show(args)
        if args.command == "make":
            return _cmd_make(args)
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "delete":
            return _cmd_delete(args)
    except (ValueError, FileNotFoundError, FullModeError, HonestSkip) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
