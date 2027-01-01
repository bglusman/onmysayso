"""The fast path in front of the LLM: route a new user utterance, run a confident skill directly, else fall through.

Per utterance (a request whose last message is a user message; a request carrying tool results is the LLM's
follow-up and is never routed): ``HedgedRouter.route(text, private=...)``, with hosted Jev raced against the local
router (text only, never audio), then

* a confident, executable skill: the shim runs it and replies, no LLM call;
* no skill, an ambiguous result, a skill the shim declines, or any router failure: the LLM, exactly as before.

Every utterance leaves one line in the route log (``routelog.FIELDS``).
"""

from __future__ import annotations

import datetime
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from onmysayso_memory.memory import Privacy
from onmysayso_router.route import extract_params
from onmysayso_voice.speakerid.access import ALL, TurnAccess
from onmysayso_voice.speakerid.context import session_key
from onmysayso_voice.speakerid.gate import privacy_from_text

from ha_voice_shim.identity import SKILL_CAP, IdentityRuntime, acts_as_device_owner
from ha_voice_shim.routelog import RouteLog
from ha_voice_shim.skills import ROOM_SKILLS, Skills
from ha_voice_shim.timers import DEFAULT_DB, AnnounceConfig, Announcer, TimerScheduler
from ha_voice_shim.translate import conversation_id

log = logging.getLogger("ha_voice_shim")
REPLY_LOG_CHARS = 300
RETRY_S = 60.0


@dataclass
class Turn:
    """One utterance's routing decision, filled in by ``FastPath.begin`` and completed by ``FastPath.finish``."""
    row: dict[str, Any]
    t0: float
    reply: str | None = None  # set when a skill answered: the LLM is skipped
    private: bool = False
    no_store: bool = False
    access: TurnAccess | None = None  # None: identity mode off, nothing below applies
    ts: dict[str, float] = field(default_factory=dict)

    @property
    def quiet(self) -> bool:
        """No utterance text and no reply text in the log: off the record, or a turn below the full-adult tier."""
        return self.no_store or (self.access is not None and not self.access.logs_text)


class FastPath:
    def __init__(self, mode: str, skills: Skills, log_: RouteLog, router: Any | None = None,
                 tools: Any | None = None, user: str = "robin", identity: IdentityRuntime | None = None) -> None:
        self.user = user
        self.identity = identity
        self.mode, self.skills, self.log, self.router, self.tools = mode, skills, log_, router, tools
        self.privacy = Privacy()
        self.router_error = ""
        self._factory: Any = None
        self._thread: threading.Thread | None = None
        self._failed_at = 0.0

    # ------------------------------------------------------------------ router lifecycle
    def start_router(self, factory: Any) -> threading.Thread:
        """Build the router off the request path (the hosted head refits on first run); until it is ready every
        utterance goes to the LLM and the log says so."""
        self._factory = factory

        def run() -> None:
            try:
                self.router = factory()
                log.info("router ready: mode=%s hosted=%s", self.mode, bool(getattr(self.router, "hosted", None)))
            except Exception as e:  # noqa: BLE001 - startup stage, error logged; turns keep going to the LLM
                self.router_error = f"{type(e).__name__}: {str(e)[:100]}"
                self._failed_at = time.monotonic()
                log.error("router build failed: %s", self.router_error)
        t = threading.Thread(target=run, daemon=True, name="router-build")
        t.start()
        self._thread = t
        return t

    def _maybe_retry_router(self) -> None:
        """A failed build is retried on a later utterance, at most once a minute (the LLM answers meanwhile)."""
        if (self.router is None and self.router_error and self._factory is not None
                and not (self._thread and self._thread.is_alive()) and time.monotonic() - self._failed_at > RETRY_S):
            self.router_error = ""
            self.start_router(self._factory)

    # ------------------------------------------------------------------ one utterance
    def _base_turn(self, text: str, messages: list[dict[str, Any]], backend: str,
                   access: TurnAccess | None = None) -> Turn:
        t0 = time.perf_counter()
        # Text may only tighten: the tier's floor (a turn that may not use hosted models is private) is a minimum.
        mode = self.privacy.resolve(text) if access is None else privacy_from_text(access.privacy_floor, self.privacy.resolve(text))
        quiet = mode == "off_the_record" or (access is not None and not access.logs_text)
        device = self.identity.device if self.identity is not None else ""
        row: dict[str, Any] = {
            "ts": datetime.datetime.now(datetime.UTC).isoformat(timespec="milliseconds"),
            # An off-the-record turn keeps timings and scores but nothing that could link it to a conversation.
            # Below the full-adult tier no utterance text is stored; the id is keyed by device and tier.
            "conversation_id": None if mode == "off_the_record" else (
                conversation_id(messages) if access is None else session_key(device, access.profile, messages)),
            "user": self.user if access is None or acts_as_device_owner(access) else (access.person or access.profile),
            "turn": sum(1 for m in messages if m.get("role") == "user"),
            "text": None if quiet else text,
            "privacy_mode": mode, "router_mode": self.mode, "router_used": "none", "hosted_won": False,
            "decision": "llm", "backend": backend, "result": "ok",
            "access": None if access is None else access.profile,
        }
        return Turn(row, t0, private=mode != "normal", no_store=mode == "off_the_record", access=access)

    @staticmethod
    def _redact_room(turn: Turn) -> None:
        """A room has no per-person identity (a child or a guest may be speaking): route locally, never to the hosted router,
        and keep neither the words nor the owner's name (nor an id derived from the words) in the log."""
        turn.private = turn.no_store = True
        turn.row.update(user="room", text=None, conversation_id=None,
                        privacy_mode="private" if turn.row["privacy_mode"] == "normal" else turn.row["privacy_mode"])

    def log_direct(self, text: str, messages: list[dict[str, Any]], reply: str, *, backend: str,
                   backend_ms: float, access: TurnAccess | None = None, room: bool = False) -> None:
        """Log a turn another backend answered without routing (Hermes, or a refused directive). Only a normal-privacy turn is
        sent to Hermes. ``room``: the turn came from a voice room and gets the same redaction as ``begin`` gives it."""
        turn = self._base_turn(text, messages, backend, access)
        if room:
            self._redact_room(turn)
        turn.row["hermes_ms"] = round(backend_ms, 1)
        self.finish(turn, reply)

    def begin(self, text: str, messages: list[dict[str, Any]], *, actuate: bool = True,
              access: TurnAccess | None = None) -> Turn:
        """``actuate=False`` (a voice room) keeps device-changing skills from running: they fall through to the LLM.
        ``access`` (identity on): the tier decided before this call; skills it lacks the capability for fall through."""
        turn = self._base_turn(text, messages, "qwen", access)
        row = turn.row
        if not actuate:
            self._redact_room(turn)
        self._maybe_retry_router()
        r = self.router
        if r is None:
            row["router_reason"] = f"router not ready{': ' + self.router_error if self.router_error else ''}"
            return turn
        t1 = time.perf_counter()
        try:
            routed = r.route(text, private=turn.private)
        except Exception as e:  # noqa: BLE001 - fallback stage, error logged
            row["router_reason"] = f"router error: {type(e).__name__}: {str(e)[:100]}"
            row["route_ms"] = _ms(t1)
            log.warning("%s", row["router_reason"])
            return turn
        row["route_ms"] = _ms(t1)
        res = routed.result
        row.update(router_used=routed.used, hosted_won=routed.used in ("hosted", "gemini-choice"), router_reason=routed.reason,
                   ambiguous=bool(res.ambiguous))
        ranked = sorted(res.scores.items(), key=lambda kv: kv[1], reverse=True)[:2]
        if ranked:
            row["top_skill"], row["top_score"] = ranked[0][0], round(float(ranked[0][1]), 4)
        if len(ranked) > 1:
            row["runner_up"], row["runner_up_score"] = ranked[1][0], round(float(ranked[1][1]), 4)
        if res.ambiguous:
            row["decision"] = "ambiguous"
            return turn
        if res.skill is None:
            return turn
        # The router's params win; the shared rule extractor fills any key it left out (as the demo does).
        params = {**extract_params(res.skill, text), **(res.params or {})}
        if not actuate and res.skill not in ROOM_SKILLS:  # a room runs only the allowlisted read-only skills
            row["skill_declined"] = None if turn.quiet else f"{res.skill}: this session may not run it"
            return turn
        if access is not None and not access.allows(SKILL_CAP.get(res.skill, ALL)):
            row["skill_declined"] = None if turn.quiet else f"{res.skill}: not allowed for this speaker"
            return turn
        t2 = time.perf_counter()
        out = self.skills.run(res.skill, params, text, no_store=turn.no_store, private=turn.private)
        row["skill_ms"] = _ms(t2)
        if not out.handled:
            row["skill_declined"] = None if turn.quiet else f"{out.skill}: {out.note}"
            return turn
        row.update(decision="skill", backend="skill", skill=out.skill, result="ok" if out.ok else "error",
                   error=None if out.ok else out.note)
        turn.reply = out.reply
        return turn

    def finish(self, turn: Turn, reply: str, *, llm_ms: float | None = None, error: str | None = None) -> None:
        """Complete and write the row. ``error`` marks an LLM-path failure (the shim spoke an apology)."""
        row = turn.row
        if llm_ms is not None:
            row["llm_ms"] = round(llm_ms, 1)
        if error:
            row["result"], row["error"] = "error", error
        row["total_ms"] = _ms(turn.t0)
        row["reply"] = None if turn.quiet else reply[:REPLY_LOG_CHARS]
        self.log.write(row)


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


# ------------------------------------------------------------------------------------------------- wiring

CHOICE_TIMEOUT_S = 0.4  # the report's budget for the choice router; past it the turn goes to the LLM
ROUTERS = ("jev-hedged", "gemini-choice")


def build_fastpath(mode: str, *, timeout: float, omlx_base: str, model: str, log_path: Path | str | None = None,
                   ha: Any | None = None, memory_db: Path | str | None = None,
                   router: str = "jev-hedged", timer_db: Path | str | None = None) -> FastPath | None:
    """The production wiring: the demo's router config (hosted Jev + head raced against the local Qwen router),
    HA from the environment, the household memory store. ``mode`` off returns None (no fast path at all).
    Credentials come from the environment (OPENCODE_GO_API_KEY or OPENCODE_API_KEY, HOME_ASSISTANT_TOKEN,
    OMLX_API_KEY) and are never printed."""
    if mode == "off":
        return None
    if router not in ROUTERS:
        raise ValueError(f"router must be one of {ROUTERS}, got {router!r}")
    from onmysayso_memory.memory import make_memory
    from onmysayso_router.factory import make_hosted_router, make_local_router
    from onmysayso_router.hedged import ChoiceRouter, HedgedRouter
    from onmysayso_tools.ha import HaClient

    from ha_voice_shim.skills import ShimTools

    user = (os.environ.get("SHIM_DEFAULT_USER") or "robin").strip().lower()  # no HA identity reaches the shim yet
    ha_client: HaClient = ha if ha is not None else HaClient.from_env(dry_run=os.environ.get("SHIM_HA_DRY_RUN") == "1")
    announce = AnnounceConfig.from_env()
    if not announce.configured:
        log.warning("timers: no announcement target is set (SHIM_ANNOUNCE_NOTIFY, or SHIM_ANNOUNCE_TTS_ENGINE with "
                    "SHIM_ANNOUNCE_MEDIA_PLAYER): a finished timer will not be announced anywhere")
    timers = TimerScheduler(timer_db or os.environ.get("SHIM_TIMER_DB") or DEFAULT_DB,
                            Announcer(ha_client, announce) if announce.configured else None, announce,
                            can_deliver=ha_client.has_token and not ha_client.dry_run)
    if announce.configured and not (ha_client.has_token and not ha_client.dry_run):
        log.warning("timers: announcements are configured but HA is in dry-run or has no token: nothing will be sent")
    timers.start()  # fires what came due while the service was down (late), then runs the loop
    memory = None
    try:
        db = memory_db or os.environ.get("SHIM_MEMORY_DB") or "~/onmysayso-data/memory/events.sqlite"
        memory = make_memory("log", {"memory": {"log": {"path": str(db)}}})
    except Exception as e:  # noqa: BLE001 - startup stage: no memory tools, everything else works
        log.error("memory store unavailable, memory tools off: %s: %s", type(e).__name__, e)
    fp = FastPath(mode, Skills(ha_client, timers), RouteLog(log_path), tools=ShimTools(ha_client, timers, memory, user), user=user)
    log.info("HA: token=%s url=%s %s", "found" if ha_client.has_token else "MISSING", ha_client.url,
             "DRY-RUN" if ha_client.dry_run else "REAL")

    def choice_factory() -> ChoiceRouter:
        from onmysayso_providers.opencode_go import OpenCodeGo
        from onmysayso_router.gemini_decision import GeminiDecisionRouter
        hosted = None
        try:  # frozen v4, tau 0.7, nu 0.1; a call past the budget is abandoned, so no retries and a short timeout
            hosted = GeminiDecisionRouter(client=OpenCodeGo(timeout=CHOICE_TIMEOUT_S * 3, retries=0))
        except Exception as e:  # noqa: BLE001 - fallback stage, error logged: normal turns go to the LLM
            log.warning("choice router unavailable, normal turns go to the LLM: %s: %s", type(e).__name__, e)
        local = None
        try:
            local = make_local_router(model, omlx_base, None)
            if local is not None:
                local.route("warm up")  # private turns use it: load it now, not on the first one
        except Exception as e:  # noqa: BLE001 - fallback stage, error logged: private turns go to the LLM
            log.warning("local router unavailable, private turns go to the LLM: %s: %s", type(e).__name__, e)
            local = None
        return ChoiceRouter(hosted, local, CHOICE_TIMEOUT_S)

    def factory() -> HedgedRouter:
        hosted = None
        if mode != "local":
            try:
                hosted = make_hosted_router()
            except Exception as e:  # noqa: BLE001 - fallback stage, error logged (as the demo does)
                log.warning("hosted router unavailable, using local only: %s: %s", type(e).__name__, e)
        local = make_local_router(model, omlx_base, None)
        if local is not None:
            local.route("warm up")  # load the local router now, not on the first utterance
        return HedgedRouter(mode, hosted, local, timeout)

    if router == "gemini-choice" and mode == "local":
        log.warning("SHIM_ROUTER=gemini-choice ignored: SHIM_ROUTER_MODE=local never sends text out")
    if router == "gemini-choice" and mode != "local":
        fp.mode = "gemini-choice"  # the route log's router_mode
        fp.start_router(choice_factory)
    else:
        fp.start_router(factory)
    return fp
