"""One push-to-talk turn: STT -> wake strip -> privacy -> router -> skill fast path or tool agent -> streamed TTS.

Skills are only a fast path: any turn the router does not confidently own (no skill, a follow-up such as "make it
ten minutes", or a second unresolved clarify) goes to the tool-enabled agent (librarian_tools.agent) when one is
configured, else to plain LLM chat. Every turn is written to memory (librarian_memory.memory) after it is spoken.

Components are injected so tests can swap in fakes. No stage failure crashes a turn: hosted stages fall back to
local, and anything else speaks a short error.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from librarian_tools.ha import AllowlistError, HaClient
from librarian_tools.logic import (
    Action,
    TimerManager,
    describe_duration,
    describe_timers,
    is_followup,
    plan_action,
    strip_wake,
)
from librarian_memory.memory import Privacy, mode_flags, most_restrictive
from librarian_router.hedged import HedgedRouter, scores_brief
from librarian_voice.chunking import clause_chunks
from librarian_voice.wake import match_wake
from librarian_router.route import extract_params

log = logging.getLogger(__name__)
STT = Callable[[np.ndarray], tuple[str, dict[str, Any]]]


@dataclass
class Components:
    stt: STT
    router: HedgedRouter
    llm: Any | None  # .stream(text) -> Iterator[str]; .name
    local_llm: Any | None
    tts: tuple[int, Callable[[str], Iterator]]
    sink: Any  # WavSink | SpeakerSink
    ha: HaClient
    stt_fallback: STT | None = None  # always LOCAL (Qwen3-ASR); used on errors and whenever a turn must stay local
    stt_hosted: bool = False  # the primary STT uploads audio (gemini): turns that must stay local use stt_fallback
    timer_scale: float = 1.0
    # Hidden local emergency voice: private turns on a hosted voice, and any TTS failure before a clause's first
    # audio. It is never user-selectable (stock Chatterbox Turbo; Kokoro only behind Turbo itself).
    tts_local: tuple[int, Callable[[str], Iterator]] | None = None
    tts_local_name: str = "local fallback"
    tts_hosted: bool = True  # private turns switch to tts_local only when the chosen voice is hosted
    # Emphasis SHADOW scoring (librarian_voice.emphasis): runs after the reply is spoken, is printed and logged, and is
    # never read by routing or actions. ``calibration`` is the speaker's store (None = guest, always untrained).
    emphasis: Any | None = None  # .score(audio, calibration) -> EmphResult
    calibration: Any | None = None
    emph_learn: bool = False  # organic training from mentions and repair turns (needs a known user)
    emph_log: Any | None = None  # Path: one JSON line of features and score per turn (numbers only, no audio)
    # General agent (librarian_tools.agent): tool-calling clients; None for both = plain chat via llm/local_llm.
    agent_hosted: Any | None = None  # .chat(messages, tools) -> Iterator[(kind, value)]; .name
    agent_local: Any | None = None
    memory: Any | None = None  # librarian_memory.memory.MemoryPolicy
    user: str = "household"
    max_steps: int = 4
    # Privacy and guest mode. privacy: librarian_memory.memory.Privacy (None = household
    # defaults). guest: nothing persisted, own session window only, and every reply carries a marker.
    privacy: Any | None = None
    guest: bool = False
    child: bool = False  # [users.<name>] child = true: same HA read denylist as guests
    guest_markers: tuple[str, str] = ("Guest mode, I won't remember this.", "Guest mode:")  # (first, later)


@dataclass
class TurnLog:
    tag: str
    transcript: str = ""
    command: str = ""
    private: bool = False
    mode: str = "normal"  # privacy mode: normal | private | off_the_record
    guest: bool = False
    route: dict[str, Any] = field(default_factory=dict)
    action: str = ""
    reply: str = ""
    ms: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    emph: dict[str, Any] = field(default_factory=dict)
    tool_results: list[tuple[str, dict[str, Any], str]] = field(default_factory=list)
    no_store: bool = False

    def line(self) -> str:
        m = self.ms
        f = lambda k: f"{m[k]:.0f}" if k in m else "-"
        return (("[GUEST] " if self.guest else "") + f"[{self.tag}] stt {f('stt')} | route {f('router')} ({self.route.get('used', '-')}) | "
                f"{self.action}" + (f" tools={self.route['tools']}" if self.route.get("tools") else "") +
                f" first {f('first_token')} | tts {f('tts_first_audio')} | "
                f"TOTAL release->audio {f('total_first_audio')} ms | {self.command!r} -> {self.reply[:60]!r}"
                + (f" | {self.emph['brief']}" if self.emph.get("brief") else ""))

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class Assistant:
    def __init__(self, c: Components) -> None:
        self.c = c
        self.speak_lock = threading.RLock()
        self.timers = TimerManager(self._timer_done, scale=c.timer_scale)
        self.turns: list[TurnLog] = []
        self.speaking = 0  # >0 while any reply or timer announcement is playing (hands-free mutes the mic)
        self.agent = None
        if c.memory is not None and c.memory.open_items_fn is None:
            c.memory.open_items_fn = self.open_items
        if c.agent_hosted is not None or c.agent_local is not None:
            from librarian_tools.agent import Agent
            from librarian_memory.memory import MemoryPolicy, NoMemory
            if c.memory is None:
                c.memory = MemoryPolicy(NoMemory(), open_items=self.open_items)
            self.agent = Agent(c.agent_hosted, c.agent_local, c.memory, self, c.user, c.max_steps, guest=c.guest)
        self._guest_marked: str | None = None  # session id whose first guest reply had the long marker

    def open_items(self) -> list[str]:
        """Live skill state for the agent's context (never from the memory log)."""
        return [f"timer '{label}' running, {describe_timers([(label, s)]).split(' left')[0]} left"
                for label, s in self.timers.remaining()]

    # ------------------------------------------------------------------ speaking
    def speak(self, chunks: Iterable[str], tag: str, t_release: float | None = None,
              log_: TurnLog | None = None, private: bool = False) -> str:
        local = self.c.tts_local
        sr, synth = local if (private and self.c.tts_hosted and local is not None) else self.c.tts
        said = []
        with self.speak_lock:
            self.speaking += 1
            self.c.sink.start(sr)
            try:
                for chunk in chunks:
                    said.append(chunk)
                    t0 = time.perf_counter()
                    wrote = False
                    try:
                        for a in synth(chunk):
                            self._emit(a, t0, t_release, log_)
                            wrote = True
                    except Exception as e:  # chosen voice failed before audio: emergency local voice
                        if wrote or local is None or synth is local[1] or local[0] != sr:
                            raise
                        msg = (f"EMERGENCY TTS FALLBACK to {self.c.tts_local_name}: chosen voice failed "
                               f"before audio: {type(e).__name__}: {e}")
                        log.error(msg)
                        print(f"\n*** {msg} ***", flush=True)
                        if log_ is not None:
                            log_.notes.append(f"tts fallback ({self.c.tts_local_name}): "
                                              f"{type(e).__name__}: {str(e)[:80]}")
                        synth = local[1]
                        for a in synth(chunk):
                            self._emit(a, t0, t_release, log_)
            except Exception as e:  # noqa: BLE001 - fallback stage, error logged
                log.error("TTS failed: %s", e)
                if log_ is not None:
                    log_.notes.append(f"tts error: {e}")
            finally:
                self.c.sink.finish(tag)
                self.speaking -= 1
        return " ".join(said)

    def _emit(self, a: Any, t0: float, t_release: float | None, log_: TurnLog | None) -> None:
        if log_ is not None and "tts_first_audio" not in log_.ms:
            now = time.perf_counter()
            log_.ms["tts_first_audio"] = (now - t0) * 1000
            if t_release is not None:
                log_.ms["total_first_audio"] = (now - t_release) * 1000
        self.c.sink.write(np.asarray(a))

    def _timer_done(self, label: str) -> None:
        log.warning("TIMER DONE: %s", label)
        print(f"\n*** timer done ({label}) ***", flush=True)
        self.speak([f"Your {label} timer is done."], "timer_done")

    # ------------------------------------------------------------------ stages
    def stt_must_be_local(self) -> bool:
        """Decided BEFORE any audio leaves the house: a guest, or a private / off-the-record device or user
        default, keeps STT local. (A phrase in the utterance can only be known after STT; that turn's audio
        already went to the chosen STT, which is why the device and user defaults exist.)"""
        p = self.c.privacy or Privacy()
        return self.c.guest or most_restrictive(p.device_mode, p.user_mode) != "normal"

    def _stt(self, audio: np.ndarray, t: TurnLog) -> str:
        t0 = time.perf_counter()
        if self.stt_must_be_local() and (self.c.stt_hosted or self.c.stt_fallback is not None):
            if self.c.stt_fallback is None:
                raise RuntimeError("this turn must stay local and no local STT is loaded; audio not sent")
            t.notes.append("stt local: guest or private/off-the-record default (hosted STT skipped)")
            text, info = self.c.stt_fallback(audio)
            t.ms["stt"] = (time.perf_counter() - t0) * 1000
            t.notes.append(f"stt filter={info.get('filter')} raw={info.get('raw')!r}")
            return text
        try:
            text, info = self.c.stt(audio)
        except Exception as e:
            if self.c.stt_fallback is None:
                raise
            t.notes.append(f"stt fallback: {type(e).__name__}: {str(e)[:100]}")
            text, info = self.c.stt_fallback(audio)
        t.ms["stt"] = (time.perf_counter() - t0) * 1000
        t.notes.append(f"stt filter={info.get('filter')} raw={info.get('raw')!r}")
        return text

    def _llm_tokens(self, text: str, private: bool, t: TurnLog, t0: float) -> Iterator[str]:
        llm = self.c.local_llm if private or self.c.llm is None else self.c.llm
        order = [llm] + ([self.c.local_llm] if llm is not self.c.local_llm and self.c.local_llm else [])
        for i, m in enumerate(order):
            if m is None:
                continue
            try:
                first = True
                for tok in m.stream(text):
                    if first:
                        t.ms["first_token"] = (time.perf_counter() - t0) * 1000
                        t.route["llm"] = m.name
                        first = False
                    yield tok
                if not first:
                    return
                raise RuntimeError("empty reply")
            except Exception as e:  # noqa: BLE001 - fallback stage, error logged
                t.notes.append(f"llm {m.name} failed: {type(e).__name__}: {str(e)[:100]}")
                log.warning("LLM %s failed: %s", m.name, e)
        yield "Sorry, I can't answer that right now."

    def _act(self, a: Action, command: str, private: bool, t: TurnLog) -> Iterable[str]:
        t0 = time.perf_counter()
        t.action = a.kind
        if a.kind == "llm":
            if self.agent is not None:  # the agent keeps guests on the local LLM itself (Agent.guest)
                return clause_chunks(self.agent.run(command, private, t, no_store=t.no_store, turn_id=t.tag))
            return clause_chunks(self._llm_tokens(command, private or t.guest, t, t0))
        if a.kind == "timer":
            if a.params["action"] == "cancel":
                n = self.timers.cancel_all()
                say = f"Cancelled {n} timer{'s' if n != 1 else ''}." if n else "There are no timers running."
            elif a.params["action"] in ("query", "list"):
                say = describe_timers(self.timers.remaining())
            else:
                self.timers.set(a.params["duration_s"])
                say = f"Timer set for {describe_duration(a.params['duration_s'])}."
        elif a.kind == "light":
            on = a.params["on"]
            try:
                call = self.c.ha.light(self.c.ha.office_light_id(), on)
                say = f"Office light {'on' if on else 'off'}" + (", dry run." if call["dry_run"] else ".")
            except AllowlistError as e:
                say = "I'm not allowed to control that."
                t.notes.append(f"allowlist refused: {e}")
            except Exception as e:  # noqa: BLE001 - fallback stage, error logged
                say = "Sorry, I couldn't reach Home Assistant."
                t.notes.append(f"ha error: {e}")
        elif a.kind == "weather":
            say = self._weather()
        else:
            say = a.say
        t.ms["first_token"] = (time.perf_counter() - t0) * 1000
        return [say]

    def _weather(self) -> str:
        """Read-only HA weather entity (weather.forecast_home); stub if HA is unavailable."""
        try:
            s = self.c.ha.state("weather.forecast_home")
            a = s.get("attributes", {})
            temp = a.get("temperature")
            unit = {"°F": "degrees Fahrenheit", "°C": "degrees Celsius"}.get(a.get("temperature_unit"), "degrees")
            cond = {"clear-night": "clear", "partlycloudy": "partly cloudy"}.get(s.get("state"), str(s.get("state")))
            return f"It's {cond.replace('-', ' ')} and {temp} {unit} outside."
        except Exception as e:  # noqa: BLE001 - fallback stage, error logged
            log.info("weather stub (%s)", e)
            return "Weather is a stub in this demo: assume it's mild and dry."

    # ------------------------------------------------------------------ turn
    def turn(self, audio: np.ndarray, tag: str = "turn", t_release: float | None = None,
             require_wake: bool = False) -> TurnLog:
        """One turn. ``require_wake`` (hands-free): the transcript must start with the wake word (the tolerant
        STT confirm after the acoustic detector); otherwise the turn is dropped silently as a false trigger."""
        t_release = t_release or time.perf_counter()
        t = TurnLog(tag, guest=self.c.guest)
        skill: str | None = None
        # Defaults first (device, user), so every path before the phrase is known (STT, errors) is already as
        # restrictive as they require; the utterance can only make it stricter.
        p = self.c.privacy or Privacy()
        t.mode = most_restrictive(p.device_mode, p.user_mode)
        t.private, t.no_store = t.mode != "normal", t.mode == "off_the_record"
        try:
            t.transcript = self._stt(audio, t)
            if not t.transcript.strip():
                t.action = "none"
                t.reply = self.speak(self._marked(["Sorry, I didn't catch that."], t), tag, t_release, t,
                                     private=t.private or t.guest)
                return self._done(t)
            if require_wake and match_wake(t.transcript) is None:
                t.action = "no_wake"
                t.notes.append("wake confirm rejected the transcript (false trigger)")
                return self._done(t)
            t.command = strip_wake(t.transcript)
            t.mode = (self.c.privacy or Privacy()).resolve(t.command)
            t.private, t.no_store = t.mode != "normal", t.mode == "off_the_record"
            if self.c.memory is not None:
                self.c.memory.session_id()  # rolls the session window after the idle timeout
            # Guests use the local router, local LLM and local TTS only.
            local_only = t.private or t.guest
            try:
                routed = self.c.router.route(t.command, private=local_only)
                skill = routed.result.skill
                t.ms["router"] = routed.ms
                t.route = {"used": routed.used, "reason": routed.reason, **scores_brief(routed.result)}
                # Router params win; the shared rule extractor fills any key the router left out.
                params = {**extract_params(routed.result.skill, t.command), **(routed.result.params or {})}
                t.route["params"] = params
                a = plan_action(routed.result.skill, routed.result.ambiguous, params, t.command)
                if self.agent is not None and a.kind != "llm" and (
                        is_followup(t.command) or (a.kind == "clarify" and self._last_action() == "clarify")):
                    t.notes.append(f"fast path {a.kind} handed to the agent "
                                   f"({'follow-up' if is_followup(t.command) else 'unresolved clarify'})")
                    a = Action("llm")
            except Exception as e:  # noqa: BLE001 - fallback stage, error logged
                t.notes.append(f"router failed: {type(e).__name__}: {str(e)[:100]}")
                t.route = {"used": "none"}
                a = Action("llm")
            t.reply = self.speak(self._marked(self._act(a, t.command, t.private, t), t), tag, t_release, t,
                                 private=local_only)
            self._remember_turn(t)
        except Exception as e:
            log.exception("turn failed")
            t.notes.append(f"turn error: {type(e).__name__}: {e}")
            t.reply = self.speak(self._marked(["Sorry, something went wrong."], t), tag, t_release, t,
                                 private=t.private or t.guest)
        if t.transcript.strip():
            self._shadow_emphasis(audio, t, skill)
        return self._done(t)

    def _marked(self, chunks: Iterable[str], t: TurnLog) -> Iterator[str]:
        """Guest mode: prefix every reply with the guest marker (long on a session's first reply, then short)."""
        if t.guest:
            sid = self.c.memory.session_id() if self.c.memory is not None else "process"
            first, later = self.c.guest_markers
            yield first if sid != self._guest_marked else later
            self._guest_marked = sid
        yield from chunks

    def _last_action(self) -> str:
        return self.turns[-1].action if self.turns else ""

    def _remember_turn(self, t: TurnLog) -> None:
        """Queue the turn for memory (async): raw transcript + command, tool results, final reply."""
        m = self.c.memory
        if m is None:
            return
        from librarian_tools.agent import TOOL_NOTE_CHARS
        from librarian_memory.memory import Event
        vis, no_store = mode_flags(t.mode)
        sid = m.session_id()
        base = {"session_id": sid, "said_by": self.c.user, "turn_id": t.tag, "visibility": vis,
                "no_store": no_store, "guest": t.guest}
        m.append(Event(kind="utterance", text=t.command, raw_transcript=t.transcript, **base,
                       meta={"route": t.route.get("skill"), "action": t.action}))
        for name, args, out in t.tool_results:
            if name in ("remember", "forget"):
                continue
            m.append(Event(kind="tool_result", text=out[:TOOL_NOTE_CHARS], meta={"tool": name, "args": args}, **base))
        m.append(Event(kind="assistant", text=t.reply, **base))

    def _shadow_emphasis(self, audio: np.ndarray, t: TurnLog, skill: str | None) -> None:
        """Shadow only: score stress, log it, maybe learn from it. Runs after the action; its result is never read
        by routing or actions, and any failure is noted and ignored. Guest and off-the-record turns are scored for
        the console only: no calibration update and no emphasis.jsonl line (nothing stored)."""
        if self.c.emphasis is None:
            return
        keep = not (t.guest or t.no_store or self.c.guest)
        from librarian_voice.emphasis import organic_label
        t0 = time.perf_counter()
        try:
            r = self.c.emphasis.score(audio, self.c.calibration)
            t.emph = {**r.as_dict(), "brief": r.brief()}
            if keep and self.c.emph_learn and self.c.calibration is not None and r.keyword and r.cues:
                lab = organic_label(t.command, r.keyword, skill)
                if lab is not None:
                    self.c.calibration.add(r.keyword, r.cues, stressed=lab[0], source=lab[1])
                    self.c.calibration.save()
                    t.emph["learned"] = lab[1]
        except Exception as e:  # noqa: BLE001 - shadow stage, error logged
            t.notes.append(f"emphasis shadow failed: {type(e).__name__}: {str(e)[:100]}")
            t.emph = {"brief": "emph: error"}
        t.ms["emph_shadow"] = (time.perf_counter() - t0) * 1000
        if keep and self.c.emph_log is not None and t.emph:
            try:
                with open(self.c.emph_log, "a") as f:
                    user = getattr(self.c.calibration, "user", None)
                    f.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "tag": t.tag, "user": user,
                                        "routed": skill, **{k: v for k, v in t.emph.items() if k != "brief"}},
                                       default=str) + "\n")
            except OSError as e:
                t.notes.append(f"emphasis log failed: {e}")

    def _done(self, t: TurnLog) -> TurnLog:
        self.turns.append(t)
        print(t.line(), flush=True)
        log.info("turn %s", json.dumps(t.as_dict(), default=str))
        return t
