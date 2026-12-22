"""Home Assistant conversation tool with exposed-name hints and 3-layer lock/cover gating.

Pure module (no network I/O; ``librarian_tools.ha`` remains the single HA egress module). Extracted from the voice
shim for ``core-py``; the shim keeps its own copy until it is retired.
"""

from __future__ import annotations

import logging
import re
import threading
from typing import Any

from librarian_tools.ha import RESTRICTED_READ_DOMAINS, HaClient

log = logging.getLogger(__name__)

HOME_TOOL = "home_assistant"
HOME_TOOL_TEXT = ("Control or query anything in the home: lights, thermostat, heating, cooling, temperature, covers, media, "
                  "sensors, scenes. For anything about the home ALWAYS call home_assistant; never say you lack access. Pass the "
                  "request in plain words (for example 'turn on the office light' or 'what is the thermostat set to').")
HOME_REFRESH_S = 600.0
HOME_NAME_LIMIT = 150
_STOP = frozenset({"the", "a", "an", "of", "to", "in", "on", "off", "is", "what", "whats", "set", "turn", "my", "it", "up", "down",
                   "for", "and", "please", "me", "at"})

# Domains gated by Cap.LOCKS (cover includes garage doors).
LOCK_DOMAINS: tuple[str, ...] = ("lock", "cover")
# Fixed token backstop for allow_locks=False (conservative; deliberately allowed to over-refuse e.g. "open the window").
LOCK_WORDS: frozenset[str] = frozenset({
    "lock", "unlock", "locked", "deadbolt", "door", "doors", "garage", "gate",
    "cover", "covers", "shutter", "shutters", "blind", "blinds", "curtain", "curtains",
    "awning", "open", "close", "shut",
})
REFUSED_LOCKS = "refused: locks and covers need a higher permission for this turn"
# Questions a guest or child may not put to the home agent (people, cameras, the alarm); allowed to over-refuse.
PEOPLE_WORDS: frozenset[str] = frozenset({"alarm", "camera", "cameras", "who", "whos", "anyone", "anybody", "someone", "somebody",
                                          "away", "armed", "disarm", "arm"})
REFUSED_UNSCREENED = "refused: the home's device list is not available yet, so this request cannot be checked"
REFUSED_PEOPLE = "refused: questions about people, cameras and the alarm need a household member"


def home_schema(devices: str = "") -> dict[str, Any]:
    """The tool's schema. The device list sits at the END of the description so the prompt prefix stays stable between refreshes."""
    return {"type": "function", "function": {
        "name": HOME_TOOL, "description": HOME_TOOL_TEXT + (f" Devices: {devices}." if devices else ""),
        "parameters": {"type": "object", "properties": {"request": {"type": "string", "description": "what to do or ask"}},
                       "required": ["request"]}}}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def closest_name(request: str, names: list[str]) -> str | None:
    """The one exposed name sharing the most (non-stop) words with the request; None on no overlap or a tie. Nothing fuzzy."""
    words = set(_tokens(request)) - _STOP
    scored = sorted(((len(words & (set(_tokens(n)) - _STOP)), n) for n in names), reverse=True)
    if not scored or scored[0][0] == 0 or (len(scored) > 1 and scored[1][0] == scored[0][0]):
        return None
    return scored[0][1]


def rewrite_with_name(request: str, name: str) -> str:
    """Replace the request's words that appear in ``name`` with the whole name (first occurrence of each word's run)."""
    shared = (set(_tokens(request)) - _STOP) & set(_tokens(name))
    first = next((m for m in re.finditer(r"[A-Za-z0-9]+", request) if m.group(0).lower() in shared), None)
    if first is None:
        return request
    end = first.end()
    for m in re.finditer(r"[A-Za-z0-9]+", request[first.end():]):  # extend over an adjacent run of shared words
        if m.group(0).lower() in shared and request[end:first.end() + m.start()].strip() == "":
            end = first.end() + m.end()
        else:
            break
    return f"{request[:first.start()]}{name}{request[end:]}"


def _restricted_target_count(out: dict[str, Any]) -> int:
    """Count entity targets in HA's conversation reply belonging to ``LOCK_DOMAINS``."""
    targets: list[str] = []
    raw_targets = out.get("targets")
    if isinstance(raw_targets, list):
        targets.extend(t for t in raw_targets if isinstance(t, str))
    else:
        data = out.get("data")
        if isinstance(data, dict) and isinstance(data.get("success"), list):
            for item in data["success"]:
                if (
                    isinstance(item, dict)
                    and item.get("type") == "entity"
                    and isinstance(item.get("id"), str)
                ):
                    targets.append(item["id"])
    return sum(1 for eid in targets if "." in eid and eid.split(".", 1)[0] in LOCK_DOMAINS)


class HomeTool:
    """Run free-text Home Assistant requests through the built-in conversation agent with lock/cover gating.

    When ``allow_locks=False``, gating is enforced in three layers (no fuzzy matching):
    1. Offer: ``schema(allow_locks=False)`` omits ``LOCK_DOMAINS`` (``lock``, ``cover``) from the exposed device list.
    2. Pre-screen (fail closed): ``run(allow_locks=False)`` refuses, without calling HA, any request containing a token
       from ``LOCK_WORDS`` or matching an exposed lock/cover friendly name via exact token overlap against the full
       internal name list. This is a conservative backstop and is allowed to over-refuse (e.g. "open the window").
    3. Post-check (detection, not prevention): after a call with ``allow_locks=False``, if HA's reply reports any
       ``lock.*`` or ``cover.*`` entity target in ``response.data.success``, logs one ``home_lock_bypass`` warning
       (count only, never request text or entity IDs) and returns a ``failed:`` message telling the model not to retry.
       The action may already have happened; layer 2 and HA's own Assist exposure settings are the prevention.
    """

    def __init__(self, ha: HaClient) -> None:
        self._ha = ha
        self._lock = threading.Lock()
        self.names: list[tuple[str, str]] = []
        # Locks, covers, alarm, cameras, people: screened, never offered. None until Home Assistant has listed them.
        self.screen_names: list[tuple[str, str]] | None = None

    def refresh(self) -> int:
        """Fetch exposed ``(friendly_name, domain)`` pairs (read-only). On failure, keep the previous list and return 0."""
        try:
            found = self._ha.exposed_names(HOME_NAME_LIMIT)
            screen = self._ha.restricted_names()
        except Exception as e:  # noqa: BLE001 - startup/refresh stage, error type logged; the old list stays
            log.warning("home device list refresh failed: %s", type(e).__name__)
            return 0
        with self._lock:
            self.names = list(found)
            self.screen_names = list(screen)
        return len(found)

    def start_refresh(
        self,
        every: float = HOME_REFRESH_S,
        stop: threading.Event | None = None,
    ) -> threading.Thread:
        """Refresh now and then every ``every`` seconds on a daemon thread until ``stop`` is set."""
        ev = stop if stop is not None else threading.Event()

        def loop() -> None:
            while not ev.is_set():
                self.refresh()
                if ev.wait(every):
                    break

        t = threading.Thread(target=loop, daemon=True, name="home-names")
        t.start()
        return t

    def _is_people_request(self, request: str) -> bool:
        tokens = _tokens(request)
        if set(tokens) & PEOPLE_WORDS:
            return True
        with self._lock:
            exposed, screen = list(self.names), list(self.screen_names or ())
        left = [t for t in tokens if t not in _STOP]
        # A device named in full and in order ("Alex lamp") is not a question about the person who shares a word with
        # it. A one-word device name accounts for nothing: it could be that person's name.
        for name, domain in exposed:
            said = [t for t in _tokens(name) if t not in _STOP]
            if domain in (*RESTRICTED_READ_DOMAINS, *LOCK_DOMAINS) or len(said) < 2:
                continue
            for i in range(len(left) - len(said) + 1):
                if left[i:i + len(said)] == said:
                    left[i:i + len(said)] = [""]  # a placeholder keeps the words around it apart
                    break
        return any(domain in RESTRICTED_READ_DOMAINS - set(LOCK_DOMAINS) and (set(_tokens(name)) - _STOP) & set(left)
                   for name, domain in exposed + screen)

    def schema(self, *, allow_locks: bool, allow_people: bool = True) -> dict[str, Any]:
        """Tool schema for this turn. When ``allow_locks`` is False, lock and cover names are omitted."""
        with self._lock:
            names = list(self.names)
        shown = [n for n, d in names if (allow_locks or d not in LOCK_DOMAINS)
                 and (allow_people or d not in RESTRICTED_READ_DOMAINS)]
        return home_schema("; ".join(shown))

    def _is_lock_or_cover_request(self, request: str) -> bool:
        raw_tokens = set(_tokens(request))
        if raw_tokens & LOCK_WORDS:
            return True
        req_words = raw_tokens - _STOP
        if not req_words:
            return False
        with self._lock:
            names = list(self.names) + [(n, d) for n, d in self.screen_names or () if d in LOCK_DOMAINS]
        for name, domain in names:
            if domain not in LOCK_DOMAINS:
                continue
            name_words = set(_tokens(name)) - _STOP
            if name_words and name_words <= req_words:
                return True
        scored = [
            (len(req_words & (set(_tokens(name)) - _STOP)), domain)
            for name, domain in names
        ]
        if scored:
            best = max(s for s, _ in scored)
            if best > 0:
                top_domains = {d for s, d in scored if s == best}
                if top_domains <= set(LOCK_DOMAINS):
                    return True
        return False

    def run(self, args: dict[str, Any], *, allow_locks: bool, allow_people: bool = True) -> str:
        """Send one request to Home Assistant's built-in conversation agent. Never raises; never logs request text."""
        request = args.get("request") if isinstance(args, dict) else None
        if not isinstance(request, str) or not request.strip():
            return "error: missing argument(s) ['request']"
        request = request.strip()[:500]
        if not (allow_locks and allow_people) and self.screen_names is None:
            self.refresh()  # the start-up attempt may have run while Home Assistant was still booting
            if self.screen_names is None:
                return REFUSED_UNSCREENED
        if not allow_locks and self._is_lock_or_cover_request(request):
            return REFUSED_LOCKS
        if not allow_people and self._is_people_request(request):
            return REFUSED_PEOPLE
        try:
            out = self._ha.converse(request)
            if not allow_locks and (bypassed := _restricted_target_count(out)) > 0:
                log.warning("home_lock_bypass count=%d", bypassed)
                return "failed: a restricted lock or cover entity was affected; do not retry this request"
            if not out["ok"] and out.get("code") in ("no_intent_match", "no_valid_targets"):
                with self._lock:
                    candidates = [n for n, d in self.names if allow_locks or d not in LOCK_DOMAINS]
                if (name := closest_name(request, candidates)) is not None:
                    again = rewrite_with_name(request, name)
                    if again != request:  # one retry, with the target named as HA knows it
                        if not allow_locks and self._is_lock_or_cover_request(again):
                            return REFUSED_LOCKS
                        out = self._ha.converse(again)
                        if not allow_locks and (bypassed := _restricted_target_count(out)) > 0:
                            log.warning("home_lock_bypass count=%d", bypassed)
                            return "failed: a restricted lock or cover entity was affected; do not retry this request"
            targets = [t for t in out.get("targets") or [] if isinstance(t, str)]
            if not allow_people and any(t.split(".", 1)[0] in RESTRICTED_READ_DOMAINS for t in targets):
                return REFUSED_PEOPLE  # the reply is about something this turn may not read
        except Exception as e:  # noqa: BLE001 - reported to the model; type only (the request may be household content)
            return f"error: Home Assistant did not answer: {type(e).__name__}"
        return f"{'done' if out['ok'] else 'failed'}: {out['speech']}".strip()
