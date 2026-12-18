"""The route decision log: one JSON line per user utterance (``~/ha-voice/logs/route.jsonl`` on the main model server).

Transcripts are kept: ``text`` is stored, except for an "off the record" turn (``text`` is null:
nothing said then is stored) and, with identity on, any turn below the full-adult tier (``text`` and ``reply`` null). The file is created owner-only (0600). A failed write is logged and never breaks the
turn. Summaries and labelling helpers: ``ha_voice_shim.route_report``.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

log = logging.getLogger("ha_voice_shim")
DEFAULT_PATH = Path.home() / "ha-voice" / "logs" / "route.jsonl"

# Every row has exactly these keys (null when not applicable); tests pin the set.
FIELDS: tuple[str, ...] = (
    "ts",               # UTC ISO-8601, milliseconds
    "conversation_id",  # derived: HA's Ollama integration sends none, so a hash of the first user message
    "user",             # SHIM_DEFAULT_USER (identity off); with identity on, a lowered tier logs its profile name instead
    "turn",             # 1-based count of user messages in the request
    "text",             # the utterance (null on an off-the-record turn)
    "privacy_mode",     # normal | private | off_the_record (household phrases; private turns route locally)
    "router_mode",      # hedged | hosted | local | gemini-choice (not comparable with hedged win rates)
    "router_used",      # hosted | local | gemini-choice | none (router missing, still loading, or failed)
    "hosted_won",       # the hosted answer was used
    "router_reason",    # why that router was used (timeout, error, ...)
    "top_skill", "top_score", "runner_up", "runner_up_score",
    "ambiguous",        # the router flagged the utterance as ambiguous
    "decision",         # skill | llm | ambiguous
    "backend",          # what answered: skill | qwen (the local model) | hermes
    "skill",            # the skill that ran (timer, weather, time, ha_device), when decision is skill
    "skill_declined",   # the router picked a skill the shim would not or could not run: why
    "route_ms", "skill_ms", "llm_ms", "total_ms",
    "hermes_ms",        # time Hermes took (answered, or failed and fell back to the local model)
    "hermes_error",     # why a "ask Hermes" turn fell back to the local model (exception type), else null
    "result",           # ok | error
    "error",            # exception type or short reason when result is error
    "reply",            # what was spoken (first 300 characters)
    "access",           # identity on: the profile the turn ran as (adult, household, child, unknown, ...); else null
)


class RouteLog:
    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path).expanduser() if path else DEFAULT_PATH
        self._lock = threading.Lock()

    def write(self, row: dict[str, Any]) -> None:
        line = json.dumps({k: row.get(k) for k in FIELDS}, ensure_ascii=False, default=str)
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
        except OSError as e:
            log.warning("route log write failed: %s", e)
