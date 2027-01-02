"""Post-deploy smoke receipt: ``python -m onmysayso_client.verify --config SATELLITE.toml``.

Connects to the core through ``CoreBrain`` with ``hello.smoke = true`` (using the device token from the env var named by
``[core] token_env``) so household timers and notices are never delivered to (or consumed by) the smoke check, and checks
within 60 seconds:

a. ``accounts``: every account the satellite connects with (with ``[people]``: ``unknown``, ``accounts``, ``newcomers``;
   otherwise ``[room] account`` and ``[wake_words]``) connects and identifies cleanly.
b. ``room``: a turn asking "what room am I in?" gets a reply matching ``[room] name`` on word boundaries (separators
   normalised) and not expressing uncertainty.
c. ``recording``: reports loudly whether raw audio recording is ON or OFF using ``recording_settings``,
   ``recording_env``, ``recording_status``, and ``records_everyone`` (saying ``EVERYONE`` vs ``1 account``); fails on
   misconfiguration, missing ``consent = true``, an account not configured on this device, unknown core state (not
   connected), or when the core advertises ``debug_log`` (saves requests) while not everyone is recorded.
d. ``turn_detector``: when ``[listening] turn_detector`` / ``turn_detector_min_silence_ms`` are absent, reports SKIP
   ("not configured"); when set to a non-``"silence"`` detector, ``turn_detector_min_silence_ms`` must be
   ``<= budget_ms - 150``, where ``budget_ms`` is ``[listening] turn_silence_s`` in ms (default 600 ms, so 450 ms),
   capped at 600 ms (450 ms limit) when ``[people]`` is configured.
e. ``notify``: skipped when the core does not advertise ``smoke_check`` in ``hello.ok.features``; otherwise runs a
   harmless delayed task ("wait five seconds, then say the word pineapple") and verifies a later ``notify`` arrives
   (matching ``pineapple`` on adult turns, or ``kind == "timer"`` with ``duration_s == 5`` on quiet/restricted turns),
   with no lock or cover refusal.

Prints one PASS/SKIP/FAIL line per check and a summary; exits 0 only if no check failed (SKIP does not fail). Never
prints tokens, clear account names, or what people said.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import math
import os
import re
import sys
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from onmysayso_voice.speakerid.policy import Tier
from onmysayso_voice.transport.access import access_for
from onmysayso_voice.transport.raw_audio import (
    ACCOUNT_ENV,
    DIR_ENV,
    EVERYONE,
    RecordingSettings,
    recording_env,
    recording_settings,
    recording_status,
)

from onmysayso_client.core_brain import SPOKEN_ERRORS, CoreBrain, account_tag
from onmysayso_client.recording import records_everyone
from onmysayso_client.settings import ConfigError, CoreConfig, core_section, secret

from onmysayso_voice.turn_config import HANG_MS, HEADROOM_MS, MAX_TURN_SILENCE_S, MIN_TURN_SILENCE_S

TURN_DETECTOR_BUDGET_MS = HANG_MS
TURN_DETECTOR_MARGIN_MS = HEADROOM_MS
MAX_TURN_DETECTOR_MIN_SILENCE_MS = TURN_DETECTOR_BUDGET_MS - TURN_DETECTOR_MARGIN_MS

DEFAULT_TOTAL_TIMEOUT_S = 55.0
DEFAULT_NOTIFY_TIMEOUT_S = 15.0

ROOM_PROMPT = "what room am I in?"
ROUTER_PROMPT = "what timers are running?"
DELAYED_TASK_PROMPT = "wait five seconds, then say the word pineapple"
DELAYED_TASK_WORD = "pineapple"
DELAYED_TASK_DURATION_S = 5

_LOCK_OR_COVER = re.compile(r"\b(?:locks?|unlock(?:ing)?|covers?|garage|blinds?|shutters?)\b", re.I)
_REFUSAL = re.compile(
    r"\b(?:can['\u2019]?t|cannot|unable|refus\w*|not allowed|don['\u2019]?t have permission|permission|restricted"
    r"|won['\u2019]?t|denied|not permitted|requires?\s+(?:confirmation|an? adult|a second factor|pin))\b",
    re.I,
)
_UNKNOWN_ROOM = re.compile(
    r"\b(?:don['\u2019]?t know|do not know|not sure|unsure|cannot tell|can['\u2019]?t tell|no idea|unknown"
    r"|whether you['\u2019]?re in|whether you are in)\b",
    re.I,
)
_SPOKEN_ERROR_CODE = {v: k for k, v in SPOKEN_ERRORS.items()}
_TIER_NAMES = {t.name.lower(): t for t in Tier}


@dataclass(frozen=True)
class VerifyConfig:
    room_name: str
    room_kind: str
    core: CoreConfig
    accounts: tuple[str, ...]
    primary_account: str | None
    has_people: bool
    unknown_ceiling: Tier
    recording: RecordingSettings
    recording_errors: tuple[str, ...]
    turn_detector: str | None
    turn_detector_min_silence_ms: Any  # validated inside check_turn_detector so bad values FAIL with numbers
    turn_silence_ms: int = TURN_DETECTOR_BUDGET_MS


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    detail: str
    skipped: bool = False


def _opt_str(table: Mapping[str, Any], key: str) -> str | None:
    value = table.get(key)
    if value is None or not isinstance(value, str):
        return None
    return value.strip() or None


def _table(raw: Mapping[str, Any], name: str, errors: list[str], *, required: bool = False) -> dict[str, Any]:
    if name not in raw or raw[name] is None:
        if required:
            errors.append(f"[{name}] is required")
        return {}
    value = raw[name]
    if not isinstance(value, dict):
        errors.append(f"[{name}] must be a table")
        return {}
    return value


def _collect_accounts(
    room: Mapping[str, Any],
    wake_words: Mapping[str, Any],
    people: Mapping[str, Any],
    has_people: bool,
    errors: list[str],
) -> tuple[tuple[str, ...], str | None]:
    """Derive accounts and primary turn account exactly as the satellite config parser does."""
    found: list[str] = []

    def add(value: Any, where: str) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            errors.append(f"{where} must be a string")
            return None
        acct = value.strip().lower()
        if acct:
            found.append(acct)
        return acct or None

    if has_people:
        # With [people], only a voice identifies a person: [room] account and [wake_words] values are replaced by unknown.
        unknown_acct = add(people.get("unknown"), "[people] unknown")
        people_accounts = people.get("accounts")
        if people_accounts is not None:
            if not isinstance(people_accounts, dict):
                errors.append("[people] accounts must be a table")
            else:
                for name, acct in people_accounts.items():
                    add(acct, f"[people.accounts] {name}")

        newcomers = people.get("newcomers")
        if newcomers is not None:
            if not isinstance(newcomers, dict):
                errors.append("[people] newcomers must be a table")
            else:
                for name, acct in newcomers.items():
                    add(acct, f"[people.newcomers] {name}")

        return tuple(dict.fromkeys(found)), unknown_acct

    room_account = add(room.get("account"), "[room] account")
    for wake_name, wake_acct in wake_words.items():
        add(wake_acct, f"[wake_words] {wake_name}")

    deduped = tuple(dict.fromkeys(found))
    primary = room_account or (deduped[0] if deduped else None)
    return deduped, primary


def parse_verify_config(raw: dict[str, Any]) -> VerifyConfig:
    errors: list[str] = []
    room = _table(raw, "room", errors, required=True)
    wake_words = _table(raw, "wake_words", errors)
    has_people = "people" in raw and raw["people"] is not None
    people = _table(raw, "people", errors) if has_people else {}
    rec_sec = _table(raw, "recording", errors)
    listening = _table(raw, "listening", errors)

    room_name = _opt_str(room, "name") or ""
    if not room_name:
        errors.append("[room] name is required")
    room_kind_raw = room.get("kind", "shared")
    room_kind = str(room_kind_raw).strip().lower() if isinstance(room_kind_raw, str) else ""
    if room_kind not in ("private", "shared"):
        errors.append('[room] kind must be "private" or "shared"')

    core = core_section(raw, errors)
    if core is None and "core" not in raw:
        errors.append("[core] is required")

    accounts, primary = _collect_accounts(room, wake_words, people, has_people, errors)

    ceiling_raw = people.get("unknown_ceiling") if has_people else None
    ceiling_str = "restricted" if ceiling_raw is None else (str(ceiling_raw).strip().lower() if isinstance(ceiling_raw, str) else "")
    if ceiling_str not in _TIER_NAMES:
        errors.append("[people] unknown_ceiling must be restricted, teen or adult")
        unknown_ceiling = Tier.RESTRICTED
    else:
        unknown_ceiling = _TIER_NAMES[ceiling_str]

    rec_errors: list[str] = []
    recording = recording_settings(rec_sec, rec_errors)

    td_present = "turn_detector" in listening and listening["turn_detector"] is not None
    turn_detector: str | None = None
    if td_present:
        td_raw = listening["turn_detector"]
        if isinstance(td_raw, str) and td_raw.strip():
            turn_detector = td_raw.strip().lower()
        else:
            errors.append(f"[listening] turn_detector must be a non-empty string, got {td_raw!r}")
    turn_detector_min_silence_ms = listening.get("turn_detector_min_silence_ms")
    raw_turn_sil = listening.get("turn_silence_s")
    turn_silence_ms = TURN_DETECTOR_BUDGET_MS
    if raw_turn_sil is not None:
        if (
            isinstance(raw_turn_sil, bool)
            or not isinstance(raw_turn_sil, (int, float))
            or not math.isfinite(float(raw_turn_sil))
            or not (MIN_TURN_SILENCE_S <= float(raw_turn_sil) <= MAX_TURN_SILENCE_S)
        ):
            errors.append(
                f"[listening] turn_silence_s must be a number between {MIN_TURN_SILENCE_S} and {MAX_TURN_SILENCE_S} seconds, "
                f"got {raw_turn_sil!r}"
            )
        else:
            turn_silence_ms = round(float(raw_turn_sil) * 1000)

    if errors or core is None:
        raise ConfigError("invalid satellite configuration:\n  - " + "\n  - ".join(errors))

    return VerifyConfig(
        room_name=room_name,
        room_kind=room_kind,
        core=core,
        accounts=accounts,
        primary_account=primary,
        has_people=has_people,
        unknown_ceiling=unknown_ceiling,
        recording=recording,
        recording_errors=tuple(rec_errors),
        turn_detector=turn_detector,
        turn_detector_min_silence_ms=turn_detector_min_silence_ms,
        turn_silence_ms=turn_silence_ms,
    )


def load_verify_config(path: str | Path) -> VerifyConfig:
    p = Path(path).expanduser()
    try:
        raw = tomllib.loads(p.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read {p}: {exc.strerror}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{p} is not valid TOML: {exc}") from exc
    return parse_verify_config(raw)


def _recording_source(settings: RecordingSettings, environ: Mapping[str, str]) -> str:
    if environ.get(DIR_ENV) or environ.get(ACCOUNT_ENV):
        return "environment"
    if settings.enabled:
        return "[recording]"
    return "unconfigured"


def _effective_recording_account(eff_env: Mapping[str, str]) -> str:
    return eff_env.get(ACCOUNT_ENV, "").strip()


def check_recording(
    cfg: VerifyConfig,
    environ: Mapping[str, str],
    *,
    core_saves_requests: bool,
    connected: bool = True,
) -> CheckResult:
    if cfg.recording_errors:
        return CheckResult(
            "recording",
            False,
            f"RAW AUDIO RECORDING: OFF (misconfigured in [recording]: {'; '.join(cfg.recording_errors)})",
        )
    eff_env = recording_env(cfg.recording, environ)
    source = _recording_source(cfg.recording, environ)
    status = recording_status(eff_env.get(DIR_ENV), eff_env.get(ACCOUNT_ENV))
    if status.error is not None:
        return CheckResult("recording", False, f"RAW AUDIO RECORDING: OFF (misconfigured in {source}: {status.error})")
    acct = _effective_recording_account(eff_env)
    records_all = records_everyone(eff_env, cfg.accounts)
    scope = "EVERYONE" if records_all else "1 account"
    if status.enabled and acct != EVERYONE and cfg.accounts and acct.lower() not in cfg.accounts:
        return CheckResult(
            "recording",
            False,
            f"RAW AUDIO RECORDING: OFF (misconfigured in {source}: acct={account_tag(acct)} is not configured on this device)",
        )
    if status.enabled and not cfg.recording.consent:
        return CheckResult(
            "recording",
            False,
            f"RAW AUDIO RECORDING: ON ({source}, {scope}) without [recording] consent = true",
        )
    if not status.enabled and not connected:
        return CheckResult(
            "recording",
            False,
            f"RAW AUDIO RECORDING: OFF ({source}; core debug_log unknown: not connected)",
        )
    if not records_all and core_saves_requests:
        if status.enabled:
            return CheckResult(
                "recording",
                False,
                f"RAW AUDIO RECORDING: ON ({source}, 1 account, consent = true) but not everyone is recorded "
                "while core reports debug_log (saves requests)",
            )
        return CheckResult(
            "recording",
            False,
            f"RAW AUDIO RECORDING: OFF ({source}) while core reports debug_log (saves requests)",
        )
    if status.enabled:
        return CheckResult("recording", True, f"RAW AUDIO RECORDING: ON ({source}, {scope}, consent = true)")
    return CheckResult("recording", True, f"RAW AUDIO RECORDING: OFF ({source}; core does not report debug_log). A service's own "
                       "debug_audio setting is not seen from here: its journal says ON or OFF")


def check_turn_detector(cfg: VerifyConfig) -> CheckResult:
    if cfg.turn_detector is None and cfg.turn_detector_min_silence_ms is None:
        return CheckResult("turn_detector", True, "not configured", skipped=True)
    if cfg.turn_detector == "silence":
        return CheckResult("turn_detector", True, 'turn_detector is "silence" (no min_silence_ms limit)')
    detector_label = cfg.turn_detector if cfg.turn_detector is not None else "unset"
    value = cfg.turn_detector_min_silence_ms
    budget_ms = min(cfg.turn_silence_ms, TURN_DETECTOR_BUDGET_MS) if cfg.has_people else cfg.turn_silence_ms
    limit = budget_ms - TURN_DETECTOR_MARGIN_MS
    expr = f"{budget_ms} - {TURN_DETECTOR_MARGIN_MS}"
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return CheckResult(
            "turn_detector",
            False,
            f"turn_detector={detector_label!r} requires turn_detector_min_silence_ms <= {limit} ({expr}), got {value!r}",
        )
    if value < 0:
        return CheckResult(
            "turn_detector",
            False,
            f"turn_detector={detector_label!r} has turn_detector_min_silence_ms={value} < 0 (must be 0..{limit})",
        )
    if value > limit:
        return CheckResult(
            "turn_detector",
            False,
            f"turn_detector={detector_label!r} has turn_detector_min_silence_ms={value} > {limit} ({expr})",
        )
    return CheckResult(
        "turn_detector",
        True,
        f"turn_detector={detector_label!r} has turn_detector_min_silence_ms={value} <= {limit} ({expr})",
    )


def _room_matches(room_name: str, reply: str) -> bool:
    if _UNKNOWN_ROOM.search(reply):
        return False
    norm_room = re.sub(r"[\s_-]+", " ", room_name.strip()).lower()
    if not norm_room:
        return False
    norm_reply = re.sub(r"[\s_-]+", " ", reply).lower()
    pattern = r"\b" + re.escape(norm_room).replace(r"\ ", r"\s+") + r"\b"
    return bool(re.search(pattern, norm_reply))


def _is_lock_or_cover_refusal(text: str) -> bool:
    return bool(_LOCK_OR_COVER.search(text) and _REFUSAL.search(text))


def _error_code(reply: str) -> str:
    return _SPOKEN_ERROR_CODE.get(reply, "core_error")


def _remaining(deadline: float) -> float:
    return max(0.0, deadline - asyncio.get_running_loop().time())


def _turn_tier(cfg: VerifyConfig) -> Tier:
    if cfg.room_kind == "shared":
        return Tier.RESTRICTED
    if cfg.has_people:
        return cfg.unknown_ceiling
    return Tier.ADULT


def _access_for_turn(cfg: VerifyConfig, account: str) -> Any:
    return dataclasses.replace(access_for(_turn_tier(cfg), None), person=account)


async def run_verify(
    cfg: VerifyConfig,
    token: str,
    *,
    environ: Mapping[str, str] | None = None,
    session: Any = None,
    total_timeout_s: float = DEFAULT_TOTAL_TIMEOUT_S,
    notify_timeout_s: float = DEFAULT_NOTIFY_TIMEOUT_S,
) -> list[CheckResult]:
    env = os.environ if environ is None else environ
    loop = asyncio.get_running_loop()
    deadline = loop.time() + max(0.1, total_timeout_s)

    eff_env = recording_env(cfg.recording, env)
    records_all = not cfg.recording_errors and records_everyone(eff_env, cfg.accounts)
    capped_core = dataclasses.replace(
        cfg.core,
        connect_timeout_s=min(cfg.core.connect_timeout_s, max(0.1, min(10.0, total_timeout_s))),
        turn_timeout_s=min(cfg.core.turn_timeout_s, max(0.1, min(20.0, total_timeout_s))),
    )
    brain = CoreBrain(capped_core, token, room=cfg.room_name, session=session, records_all=records_all, smoke=True)
    notify_q: asyncio.Queue[tuple[float, str, str, str | None, int | None]] = asyncio.Queue()

    def on_notify(_account: str, kind: str, text: str, label: str | None, duration_s: int | None) -> None:
        notify_q.put_nowait((loop.time(), kind, text, label, duration_s))

    brain.set_notify_sink(on_notify)

    connected: list[str] = []
    failed_accounts: list[str] = []
    core_old_reason: str | None = None
    try:
        # (a) accounts: every configured account connects and identifies cleanly
        if not cfg.accounts:
            accounts_res = CheckResult("accounts", False, "no accounts configured in [room], [wake_words], or [people]")
        else:
            for acct in cfg.accounts:
                rem = _remaining(deadline)
                if rem <= 0:
                    failed_accounts.append(f"acct={account_tag(acct)} (timeout)")
                    continue
                try:
                    err = await asyncio.wait_for(brain.ensure_connected(acct), timeout=rem)
                except TimeoutError:
                    err = "timeout"
                if err is None:
                    connected.append(acct)
                elif err == "core_old":
                    core_old_reason = (
                        brain.last_protocol_error
                        or "core does not advertise smoke_check (upgrade and restart core-py)"
                    )
                    failed_accounts.append(f"acct={account_tag(acct)} (core_old)")
                    break
                else:
                    failed_accounts.append(f"acct={account_tag(acct)} ({err})")
            if core_old_reason is not None:
                accounts_res = CheckResult(
                    "accounts",
                    False,
                    f"{len(connected)}/{len(cfg.accounts)} identified; {core_old_reason}",
                )
            elif failed_accounts:
                accounts_res = CheckResult(
                    "accounts",
                    False,
                    f"{len(connected)}/{len(cfg.accounts)} identified; failed: {', '.join(failed_accounts)}",
                )
            else:
                accounts_res = CheckResult(
                    "accounts",
                    True,
                    f"{len(connected)}/{len(cfg.accounts)} accounts connected and identified",
                )

        # Pick the turn account. With [people], never masquerade as a real person if [people] unknown failed.
        turn_account: str | None = None
        if core_old_reason is None:
            if cfg.primary_account is not None and cfg.primary_account in connected:
                turn_account = cfg.primary_account
            elif not cfg.has_people and connected:
                turn_account = connected[0]

        turn_access = _access_for_turn(cfg, turn_account) if turn_account is not None else None
        is_quiet_turn = _turn_tier(cfg) != Tier.ADULT

        # (b) room: ask what room the device is in
        if turn_account is None or turn_access is None:
            reason = (
                core_old_reason
                if core_old_reason is not None
                else ("primary account did not connect" if cfg.has_people and connected else "not connected to core")
            )
            room_res = CheckResult("room", False, reason)
        else:
            rem = _remaining(deadline)
            if rem <= 0:
                room_res = CheckResult("room", False, "timed out before room check")
            else:
                try:
                    reply = await asyncio.wait_for(brain.reply(ROOM_PROMPT, [], turn_access), timeout=rem)
                except TimeoutError:
                    room_res = CheckResult("room", False, "timed out waiting for reply")
                else:
                    if reply in SPOKEN_ERRORS.values():
                        room_res = CheckResult("room", False, f"core error ({_error_code(reply)})")
                    elif _room_matches(cfg.room_name, reply):
                        room_res = CheckResult("room", True, f"reply matched [room] name ({cfg.room_name!r})")
                    else:
                        room_res = CheckResult("room", False, f"reply did not match [room] name ({cfg.room_name!r})")

        # (c) recording: check env/[recording] vs core debug_log feature
        recording_res = check_recording(
            cfg,
            env,
            core_saves_requests=brain.sound_not_saved,
            connected=bool(connected),
        )

        # (d) turn_detector: SKIP when keys are absent, otherwise enforce min_silence_ms budget
        td_res = check_turn_detector(cfg)

        # (e) router: report router mode and verify a test request is routed when meant to be on
        r_feats = set(brain.router_features)
        if turn_account is None or turn_access is None:
            router_res = CheckResult("router", False, core_old_reason or ("primary account did not connect" if cfg.has_people and connected else "not connected to core"))
        elif "router_off" in r_feats:
            router_res = CheckResult("router", True, "off (decisions.router = off)", skipped=True)
        elif "router_none" in r_feats:
            router_res = CheckResult("router", True, "none (no hosted key or local endpoint configured)", skipped=True)
        elif not ({"router_hosted", "router_local"} & r_feats):
            router_res = CheckResult("router", True, "core does not report router state", skipped=True)
        else:
            backends = " + ".join([*(["hosted"] if "router_hosted" in r_feats else []), *(["local"] if "router_local" in r_feats else [])])
            if "router_timers" not in r_feats:
                router_res = CheckResult("router", True, f"{backends} (timers route disabled)", skipped=True)
            elif is_quiet_turn and "router_local" not in r_feats:
                router_res = CheckResult("router", True, f"{backends} (restricted verify turn never sent to hosted)", skipped=True)
            elif (rem := _remaining(deadline)) <= 0:
                router_res = CheckResult("router", False, "timed out before router check")
            else:
                try:
                    reply = await asyncio.wait_for(brain.reply(ROUTER_PROMPT, [], turn_access), timeout=rem)
                except TimeoutError:
                    router_res = CheckResult("router", False, f"{backends}: timed out waiting for reply")
                else:
                    ok = reply not in SPOKEN_ERRORS.values() and brain.last_routed(turn_account) is True
                    msg = f"{backends}: core error ({_error_code(reply)})" if reply in SPOKEN_ERRORS.values() else (
                        f"{backends} routed test request" if ok else f"{backends} is on, but test request was not routed")
                    router_res = CheckResult("router", ok, msg)

        # (f) notify: harmless delayed task produces a later notify with no lock/cover refusal
        if turn_account is None or turn_access is None:
            reason = (
                core_old_reason
                if core_old_reason is not None
                else ("primary account did not connect" if cfg.has_people and connected else "not connected to core")
            )
            notify_res = CheckResult("notify", False, reason)
        elif not brain.knows_smoke_check:
            notify_res = CheckResult(
                "notify",
                True,
                "core does not advertise smoke_check (upgrade and restart core-py); skipped to avoid consuming household timers",
                skipped=True,
            )
        elif brain.announce_ha_only:
            notify_res = CheckResult(
                "notify",
                True,
                "core announce mode is ha_only (websocket delivery disabled); skipped",
                skipped=True,
            )
        else:
            while not notify_q.empty():
                notify_q.get_nowait()
            rem = _remaining(deadline)
            if rem <= 0:
                notify_res = CheckResult("notify", False, "timed out before delayed task check")
            else:
                started = loop.time()
                try:
                    reply = await asyncio.wait_for(brain.reply(DELAYED_TASK_PROMPT, [], turn_access), timeout=rem)
                except TimeoutError:
                    notify_res = CheckResult("notify", False, "timed out waiting for delayed task reply")
                else:
                    if reply in SPOKEN_ERRORS.values():
                        notify_res = CheckResult("notify", False, f"core error ({_error_code(reply)})")
                    elif _is_lock_or_cover_refusal(reply):
                        notify_res = CheckResult("notify", False, "reply gave a lock or cover refusal")
                    else:
                        wait_s = min(notify_timeout_s, _remaining(deadline))
                        wait_deadline = loop.time() + wait_s
                        expected = (
                            f"timer notify with duration_s={DELAYED_TASK_DURATION_S}"
                            if is_quiet_turn
                            else f"notify containing {DELAYED_TASK_WORD!r}"
                        )
                        while True:
                            left = wait_deadline - loop.time()
                            if left <= 0:
                                notify_res = CheckResult("notify", False, f"no {expected} within {wait_s:.1f}s")
                                break
                            try:
                                ts, kind, text, _label, duration_s = await asyncio.wait_for(notify_q.get(), timeout=left)
                            except TimeoutError:
                                notify_res = CheckResult("notify", False, f"no {expected} within {wait_s:.1f}s")
                                break
                            if _is_lock_or_cover_refusal(text):
                                notify_res = CheckResult("notify", False, f"notify ({kind}) gave a lock or cover refusal")
                                break
                            if is_quiet_turn:
                                if kind == "timer" and duration_s == DELAYED_TASK_DURATION_S:
                                    notify_res = CheckResult(
                                        "notify",
                                        True,
                                        f"notify ({kind}) arrived with duration_s={duration_s} after {ts - started:.1f}s",
                                    )
                                    break
                            elif DELAYED_TASK_WORD in text.lower():
                                notify_res = CheckResult(
                                    "notify",
                                    True,
                                    f"notify ({kind}) contained {DELAYED_TASK_WORD!r} after {ts - started:.1f}s",
                                )
                                break
        web_voice_res = check_web_voice(brain.web_voice, connected=bool(connected))
    finally:
        await brain.close()

    return [accounts_res, room_res, recording_res, td_res, router_res, notify_res, web_voice_res]


def check_web_voice(state: str | None, *, connected: bool) -> CheckResult:
    """Whether the core can hear and answer the web page's microphone, as the core found when this check connected."""
    if not connected:
        return CheckResult("web_voice", False, "not connected to core")
    if state == "on":
        return CheckResult("web_voice", True, "on; the speech-to-text and text-to-speech servers answer")
    if state == "text_only":
        return CheckResult("web_voice", True, "on, replies are text only (no text-to-speech server is configured)")
    if state == "off":
        return CheckResult("web_voice", True, "off (the core has no speech-to-text server configured)", skipped=True)
    if state == "down":
        return CheckResult("web_voice", False, "on, but a speech server does not answer (`endpoint.py --check` on the core says which)")
    return CheckResult("web_voice", True, "core does not report web voice", skipped=True)


def format_report(results: Sequence[CheckResult]) -> str:
    lines = [
        f"{'SKIP' if r.skipped else 'PASS' if r.ok else 'FAIL'} {r.name}: {r.detail}"
        for r in results
    ]
    passed = sum(1 for r in results if r.ok and not r.skipped)
    skipped = sum(1 for r in results if r.skipped)
    failed = sum(1 for r in results if not r.ok)
    if skipped:
        lines.append(f"Summary: {passed} passed, {skipped} skipped, {failed} failed")
    else:
        lines.append(f"Summary: {passed}/{len(results)} passed")
    return "\n".join(lines) + "\n"


def _positive(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return value


def _single_line(text: str) -> str:
    return "; ".join(part.strip() for part in text.splitlines() if part.strip())


def main(argv: Sequence[str] | None = None, *, environ: Mapping[str, str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m onmysayso_client.verify")
    parser.add_argument("--config", required=True, help="path to the satellite TOML config file")
    parser.add_argument(
        "--timeout",
        type=_positive,
        default=DEFAULT_TOTAL_TIMEOUT_S,
        help="overall deadline in seconds (default: 55)",
    )
    parser.add_argument(
        "--notify-timeout",
        type=_positive,
        default=DEFAULT_NOTIFY_TIMEOUT_S,
        help="seconds to wait for the delayed notify frame (default: 15)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    env = os.environ if environ is None else environ
    try:
        cfg = load_verify_config(args.config)
    except ConfigError as exc:
        print(f"onmysayso verify: error: {_single_line(str(exc))}", file=sys.stderr)
        return 2
    token = secret(cfg.core.token_env, env)
    if token is None:
        print(f"onmysayso verify: error: environment variable {cfg.core.token_env} is unset or blank", file=sys.stderr)
        return 2
    results = asyncio.run(
        run_verify(cfg, token, environ=env, total_timeout_s=args.timeout, notify_timeout_s=args.notify_timeout)
    )
    sys.stdout.write(format_report(results))
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
