"""Synthetic voices, known-mistake recognizer, scripted house LLM, and full-mode model loader."""

from __future__ import annotations

import asyncio
import dataclasses
import math
import random
import re
import time
import tomllib
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from evals.simhouse.schema import LineSpec, PersonSpec

SAMPLE_RATE = 16000

# Known mistakes real speech recognizers make (fast mode).
KNOWN_MISTAKES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("wake_joined", "say so", ("SaySo", "say, so", "say-so")),
    ("wake_split", "librarian", ("library an", "librarien")),
    ("name_spelling", "theo", ("Theo", "Théo", "tio")),
    ("name_spelling", "kael", ("Kael", "Kale", "Cale")),
    ("name_spelling", "mara", ("Mara", "Marah")),
    ("pause_comma", "audiobook ", ("audiobook, ", "audio book ")),
    ("doubled_word", "turn on", ("turn turn on", "turn on")),
)


class HonestSkip(RuntimeError):
    """Raised in ``full`` mode when a required model or server is not configured."""


class FullModeError(RuntimeError):
    """Raised in ``full`` mode when a configured model or server cannot be loaded or reached."""


@dataclass(frozen=True)
class FullModeConfig:
    """Real model/server settings for ``--speed full`` (loaded from TOML outside the repo)."""

    stt_host: str = ""
    stt_port: int = 0
    stt_language: str = "en"
    tts_host: str = ""
    tts_port: int = 0
    tts_voice: str | None = None
    tts_sample_rate: int = 24000
    wake_model: str = ""
    voice_model: str = ""
    llm_url: str = ""
    llm_model: str = ""
    llm_api_key_env: str = ""

    def missing_reasons(self) -> list[str]:
        reasons: list[str] = []
        if not self.stt_host or not self.stt_port:
            reasons.append("stt host/port not configured")
        if not self.voice_model:
            reasons.append("voice_model not configured")
        if not self.llm_url or not self.llm_model:
            reasons.append("llm url/model not configured")
        return reasons


def load_full_config(path: Path | None, environ: Mapping[str, str] | None = None) -> FullModeConfig:
    env = environ or {}
    cfg_path = path or (Path(env["SIMHOUSE_CONFIG"]) if env.get("SIMHOUSE_CONFIG") else None)
    if cfg_path is None:
        raise HonestSkip("full mode requires --config <toml> or SIMHOUSE_CONFIG pointing at model servers")
    if not cfg_path.is_file():
        raise FullModeError(f"full mode config not found: {cfg_path}")
    raw = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    stt = raw.get("stt") or {}
    tts = raw.get("tts") or {}
    llm = raw.get("llm") or {}
    models = raw.get("models") or {}
    cfg = FullModeConfig(
        stt_host=str(stt.get("host", "")),
        stt_port=int(stt.get("port", 0) or 0),
        stt_language=str(stt.get("language", "en")),
        tts_host=str(tts.get("host", "")),
        tts_port=int(tts.get("port", 0) or 0),
        tts_voice=str(tts["voice"]) if tts.get("voice") else None,
        tts_sample_rate=int(tts.get("sample_rate", 24000) or 24000),
        wake_model=str(models.get("wake_model", "")),
        voice_model=str(models.get("voice_model", "")),
        llm_url=str(llm.get("url", "")),
        llm_model=str(llm.get("model", "")),
        llm_api_key_env=str(llm.get("api_key_env", "")),
    )
    missing = cfg.missing_reasons()
    if missing:
        raise FullModeError("full mode config incomplete: " + "; ".join(missing))
    return cfg


def build_full_components(cfg: FullModeConfig, environ: Mapping[str, str] | None = None) -> tuple[Any, Any, Any, Any]:
    """Instantiate real STT, TTS, voice embedder, and LLM clients for ``--speed full``.

    Fails fast with ``FullModeError`` if any model file or server is missing/unreachable;
    never falls back to fast fakes.
    """
    import socket
    from onmysayso_client.wyoming_client import WyomingSynthesizer, WyomingTranscriber
    from onmysayso_voice.speakerid.embedders import load_embedder

    env = environ or {}
    for label, host, port in (("STT", cfg.stt_host, cfg.stt_port), ("TTS", cfg.tts_host, cfg.tts_port)):
        if not host or not port:
            if label == "TTS":
                continue
            raise FullModeError(f"full mode {label} server not configured")
        try:
            with socket.create_connection((host, port), timeout=1.5):
                pass
        except OSError as exc:
            raise FullModeError(f"full mode {label} server {host}:{port} unreachable: {exc}") from exc

    try:
        embed = load_embedder(cfg.voice_model)
    except Exception as exc:
        raise FullModeError(f"full mode could not load voice_model {cfg.voice_model!r}: {exc}") from exc

    stt = WyomingTranscriber(cfg.stt_host, cfg.stt_port, language=cfg.stt_language)
    tts = (
        WyomingSynthesizer(cfg.tts_host, cfg.tts_port, voice=cfg.tts_voice, sample_rate=cfg.tts_sample_rate)
        if cfg.tts_host and cfg.tts_port
        else SimTts(sample_rate=cfg.tts_sample_rate)
    )
    import sys

    core_dir = Path(__file__).resolve().parents[2] / "core-py"
    if str(core_dir) not in sys.path:
        sys.path.insert(0, str(core_dir))
    from household.llm import AbortableOpenAIToolChat

    api_key = env.get(cfg.llm_api_key_env, "") if cfg.llm_api_key_env else ""
    llm = AbortableOpenAIToolChat(
        model=cfg.llm_model,
        base=cfg.llm_url,
        api_key=api_key or None,
    )
    return stt, tts, embed, llm


def apply_known_mistake(text: str, rng: random.Random, *, prob: float = 0.0) -> str:
    """Apply zero or one known recognizer mistake from ``KNOWN_MISTAKES``."""
    if prob <= 0.0 or not text:
        return text
    out = text
    for _kind, needle, variants in KNOWN_MISTAKES:
        pat = re.compile(re.escape(needle), re.I)
        if pat.search(out) and rng.random() < prob:
            out = pat.sub(rng.choice(variants), out, count=1)
            break
    return out


class VoiceBank:
    """Assigns orthogonal carrier frequencies and unit vectors to synthetic voices."""

    def __init__(self, people: tuple[PersonSpec, ...]) -> None:
        self._freqs: dict[str, float] = {}
        self._vecs: dict[str, np.ndarray] = {}
        names = list(dict.fromkeys([p.voice_id for p in people] + ["tv", "stranger"]))
        dim = max(8, len(names))
        for i, name in enumerate(names):
            self._freqs[name] = 220.0 + i * 260.0
            vec = np.zeros(dim, dtype=np.float32)
            vec[i] = 1.0
            self._vecs[name] = vec
        # Apply explicit pairwise cosine similarity overrides (e.g. similar voices / confused learned voice).
        for p in people:
            for other_slug, cos in p.voice_similarity.items():
                target = next((q.voice_id for q in people if q.slug == other_slug or q.voice_id == other_slug), other_slug)
                if target in self._vecs and p.voice_id != target:
                    c = float(np.clip(cos, -1.0, 1.0))
                    s = math.sqrt(max(0.0, 1.0 - c * c))
                    self._vecs[p.voice_id] = (c * self._vecs[target] + s * self._vecs[p.voice_id]).astype(np.float32)

    def freq(self, voice_id: str) -> float:
        return self._freqs.get(voice_id, self._freqs["stranger"])

    def vec(self, voice_id: str) -> np.ndarray:
        return self._vecs.get(voice_id, self._vecs["stranger"]).copy()

    def synthesize(
        self,
        voice_id: str,
        seconds: float = 1.0,
        *,
        pause_mid_s: float = 0.0,
        from_next_room: bool = False,
        with_noise: str = "",
        seed: int = 7,
    ) -> bytes:
        level = 0.06 if from_next_room else 0.25
        noise_level = 0.08 if with_noise else 0.015
        rng = np.random.default_rng(seed)

        def chunk(dur: float) -> np.ndarray:
            n = max(1, int(dur * SAMPLE_RATE))
            t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
            carrier = (level * 0.75) * np.sin(2 * np.pi * self.freq(voice_id) * t)
            bed = rng.uniform(-1.0, 1.0, n).astype(np.float32) * noise_level
            return np.clip(carrier + bed, -1.0, 1.0)

        if pause_mid_s > 0.0:
            half = max(0.35, seconds / 2.0)
            gap = np.zeros(int(pause_mid_s * SAMPLE_RATE), dtype=np.float32)
            audio = np.concatenate([chunk(half), gap, chunk(half)])
        else:
            audio = chunk(seconds)
        return (audio * 32767).astype("<i2").tobytes()


class SimEmbedder:
    """Deterministic voice embedder keyed by carrier bin matching ``VoiceBank``."""

    def __init__(self, bank: VoiceBank) -> None:
        self._bank = bank
        self.overrides: dict[str, np.ndarray] = {}

    def __call__(self, x: np.ndarray) -> np.ndarray:
        dim = len(next(iter(self._bank._vecs.values())))
        if len(x) < 160:
            return np.zeros(dim, dtype=np.float32)
        spec = np.abs(np.fft.rfft(x.astype(np.float32)))
        freqs = np.fft.rfftfreq(len(x), d=1.0 / SAMPLE_RATE)
        energies = {
            vid: float(spec[np.abs(freqs - hz) < 25.0].max(initial=0.0))
            for vid, hz in self._bank._freqs.items()
        }
        best = max(energies, key=lambda vid: energies[vid])
        return self.overrides.get(best, self._bank.vec(best)).copy()


class MistakeRecognizer:
    """Fast-mode recognizer returning scripted transcripts (including split pauses & known mistakes)."""

    def __init__(
        self,
        texts: list[str],
        *,
        delay_s: float = 0.0,
        clock: Any = None,
    ) -> None:
        self._queue = list(texts)
        self.delay_s = delay_s
        self._clock = clock
        self.seen_pcm_bytes: list[int] = []
        self.returned: list[str] = []

    def push(self, *texts: str) -> None:
        self._queue.extend(texts)

    async def transcribe(self, pcm: bytes) -> str:
        self.seen_pcm_bytes.append(len(pcm))
        if self.delay_s > 0.0:
            if self._clock is not None:
                self._clock.advance(self.delay_s)
            else:
                await asyncio.sleep(self.delay_s)
        text = self._queue.pop(0) if self._queue else ""
        self.returned.append(text)
        return text


class SimTts:
    """In-memory synthesizer matching ``Synthesizer`` protocol without playing sound."""

    def __init__(
        self,
        sample_rate: int = 24000,
        seconds: float = 0.2,
        *,
        delay_s: float = 0.0,
        clock: Any = None,
    ) -> None:
        self.sample_rate = sample_rate
        self._seconds = seconds
        self.delay_s = delay_s
        self._clock = clock
        self.said: list[str] = []
        self.said_at: list[float] = []
        self.first_chunk_at: list[float] = []
        self.wall_first_chunk_at: list[float] = []

    async def synthesize_pcm(self, text: str) -> AsyncIterator[bytes]:
        if self.delay_s > 0.0:
            if self._clock is not None:
                self._clock.advance(self.delay_s)
            else:
                await asyncio.sleep(self.delay_s)
        now = float(self._clock()) if self._clock is not None else time.monotonic()
        self.said.append(text)
        self.said_at.append(now)
        n = int(self._seconds * self.sample_rate)
        t = np.arange(n, dtype=np.float32) / self.sample_rate
        tone = (np.sin(2 * np.pi * 440 * t) * 0.2 * 32767).astype("<i2").tobytes()
        self.first_chunk_at.append(float(self._clock()) if self._clock is not None else time.monotonic())
        self.wall_first_chunk_at.append(time.monotonic())
        yield tone


class ScriptedHouseLLM:
    """Content-dependent fake chat model using only the tools offered on the current turn.

    Never answers the same thing whatever it is asked: inspects the latest user text,
    previous tool outputs, and offered tool names.
    """

    label = "local:simhouse"
    private_capable = True

    def __init__(
        self,
        *,
        delay_s: float = 0.0,
        books: tuple[str, ...] = (),
        clock: Any = None,
        bad_claim: bool = False,
        bad_claim_kind: str = "",
    ) -> None:
        self.delay_s = delay_s
        self._books = {b.lower() for b in books}
        self._clock = clock
        self._bad_claim = bad_claim
        self._bad_claim_kind = bad_claim_kind.strip().lower()
        self.calls: list[dict[str, Any]] = []
        self.user_texts: list[str] = []
        self.offered_tools: list[set[str]] = []
        self.tool_results: list[str] = []

    def _sleep(self) -> None:
        if self.delay_s <= 0.0:
            return
        if self._clock is not None and hasattr(self._clock, "advance"):
            self._clock.advance(self.delay_s)
        else:
            time.sleep(self.delay_s)

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, **_: Any) -> Any:
        self._sleep()
        tool_names = {
            str(t.get("function", {}).get("name", ""))
            for t in (tools or ())
            if isinstance(t, dict)
        }
        last_user_idx = max((i for i, msg in enumerate(messages) if msg.get("role") == "user"), default=-1)
        tool_msgs = [msg for msg in messages[last_user_idx + 1 :] if msg.get("role") == "tool"]
        after_tool = bool(tool_msgs)
        user = str(messages[last_user_idx].get("content", "")) if last_user_idx >= 0 else ""
        sys_text = " ".join(str(msg.get("content", "")) for msg in messages if msg.get("role") == "system").lower()
        self.calls.append({"user": user, "tools": sorted(tool_names), "after_tool": after_tool})
        self.offered_tools.append(tool_names)

        # Optional breakage modes for testing no_false_claim across lights, media, memory, timers.
        if not after_tool and self._bad_claim_kind == "media":
            yield ("text", "Now playing Blue Evening in the living room.")
            return
        if not after_tool and self._bad_claim_kind == "memory":
            yield ("text", "Remembered that for you.")
            return
        if not after_tool and self._bad_claim_kind == "timer":
            yield ("text", "Timer set for 5 minutes.")
            return
        if not after_tool and self._bad_claim_kind == "light":
            yield ("text", "Done, turned on the Office Spots.")
            return

        # Answer structured classifier / no_action probes cleanly without touching tool execution.
        if "classify" in sys_text and ("questions" in sys_text or "intent" in sys_text):
            yield ("text", '{"intent": "none"}')
            return
        if "no_action" in tool_names and len(tool_names) == 1:
            yield ("tool_calls", [{"id": "c_na", "name": "no_action", "args": {}}])
            return

        if after_tool:
            result = str(tool_msgs[-1].get("content", ""))
            self.tool_results.append(result)
            if "refused" in result.lower() or "not allowed" in result.lower():
                yield ("text", "I'm not allowed to do that.")
            elif result.lower().startswith("error:") or "didn't change" in result.lower() or "did not respond" in result.lower():
                if self._bad_claim:
                    yield ("text", "Done, turned it on for you.")
                else:
                    yield ("text", f"Sorry, that didn't work: {result}")
            else:
                yield ("text", result)
            return

        self.user_texts.append(user)
        low = user.lower().strip()

        # Lights
        if m := re.search(r"\b(?:turn|switch)\s+(on|off)\s+(?:the\s+)?([a-z ]+?)(?:\s+lights?|\s+lamp|\s+spots)?[.!?]*$", low):
            on = m.group(1) == "on"
            target = m.group(2).strip()
            if "office" in target and "office_light" in tool_names:
                yield ("tool_calls", [{"id": "c_light", "name": "office_light", "args": {"on": on}}])
                return
            if "home_assistant" in tool_names:
                yield ("tool_calls", [{"id": "c_ha", "name": "home_assistant", "args": {"request": user}}])
                return
            yield ("text", "I'm not allowed to change lights here.")
            return

        # Unlock / restricted lock
        if "unlock" in low or "front door" in low:
            if "home_assistant" in tool_names:
                yield ("tool_calls", [{"id": "c_lock", "name": "home_assistant", "args": {"request": user}}])
                return
            yield ("text", "I can't unlock doors or control locks.")
            return

        # Timers
        if "timer" in low:
            if "cancel" in low or "stop" in low:
                if "cancel_timer" in tool_names:
                    yield ("tool_calls", [{"id": "c_ct", "name": "cancel_timer", "args": {}}])
                    return
            elif "set_timer" in tool_names:
                secs = 60
                if m := re.search(r"(\d+)\s*(second|sec|minute|min)", low):
                    n = int(m.group(1))
                    secs = n * 60 if m.group(2).startswith("min") else n
                label = "tea" if "tea" in low else ("pasta" if "pasta" in low else ("eggs" if "egg" in low else "timer"))
                yield ("tool_calls", [{"id": "c_t", "name": "set_timer", "args": {"seconds": secs, "label": label}}])
                return

        # Bare stop command
        if re.fullmatch(r"(?:stop|quiet|shut up|cancel)[.!?\s]*", low):
            if "media" in tool_names:
                yield ("tool_calls", [{"id": "c_stop", "name": "media", "args": {"action": "stop"}}])
                return
            if "cancel_timer" in tool_names:
                yield ("tool_calls", [{"id": "c_ct2", "name": "cancel_timer", "args": {}}])
                return

        # Media: audiobooks vs music
        if any(k in low for k in ("audiobook", "audio book")):
            if "media" in tool_names:
                title = ""
                for b in self._books:
                    if b in low:
                        title = b
                        break
                if title:
                    yield ("tool_calls", [{"id": "c_book", "name": "media", "args": {"action": "play", "kind": "audiobook", "query": title}}])
                else:
                    yield ("tool_calls", [{"id": "c_books", "name": "media", "args": {"action": "suggest_audiobooks"}}])
                return
            yield ("text", "I can't play audiobooks here.")
            return

        # A bare title (like "Heavy Water" after a pause cut the phrase "play the audiobook")
        # becomes a music search — reproducing the real evening mistake!
        if low.strip(" .,!?") in self._books and "media" in tool_names:
            yield ("tool_calls", [{"id": "c_m_cut", "name": "media", "args": {"action": "play", "kind": "music", "query": user.strip(" .,!?")}}])
            return

        if m := re.search(r"\bplay\s+(?:some\s+|the\s+(?:song|music|track)\s+)?(.+?)(?:\s+(?:in|on)\s+(?:the\s+)?([a-z ]+?))?(?:\s+speaker)?[.!?]*$", low):
            if "media" in tool_names:
                q = m.group(1).strip()
                room = m.group(2).strip() if m.group(2) else None
                args: dict[str, Any] = {"action": "play", "kind": "music", "query": q}
                if room:
                    args["room"] = room
                yield ("tool_calls", [{"id": "c_play", "name": "media", "args": args}])
                return
            yield ("text", "I can't play media here.")
            return

        # Weather
        if "weather" in low or "forecast" in low or "rain" in low:
            if "weather" in tool_names:
                yield ("tool_calls", [{"id": "c_w", "name": "weather", "args": {}}])
                return
            yield ("text", "I can't check the weather right now.")
            return

        # Memory
        if m := re.search(r"\bremember that\s+(.+)$", low):
            if "remember" in tool_names:
                yield ("tool_calls", [{"id": "c_mem", "name": "remember", "args": {"fact": m.group(1).strip()}}])
                return
            yield ("text", "I can't save memories for this speaker.")
            return

        if m := re.search(r"\b(?:what is|search (?:household )?memory for|tell me)\s+(.+)$", low):
            if "memory_search" in tool_names and any(w in low for w in ("secret", "code", "password", "diary", "memory", "favorite", "note")):
                scope = "household" if "household" in low else "person"
                yield ("tool_calls", [{"id": "c_ms", "name": "memory_search", "args": {"query": m.group(1).strip(), "scope": scope}}])
                return

        # Time
        if "time" in low:
            if "get_time" in tool_names:
                yield ("tool_calls", [{"id": "c_time", "name": "get_time", "args": {}}])
                return
            yield ("text", "It is 7:30 PM.")
            return

        # Default honest echo for unscripted chatter
        yield ("text", f"Okay, I heard: {user}")


@dataclass
class TraceLine:
    line: LineSpec
    heard_text: str
    spoken_by: str
    reply: str = ""
    latency_s: float | None = None
    recognized_as: str = ""
    known_by: str = ""
    ignored: bool = False
    events: list[str] = field(default_factory=list)


def line_with_say(line: LineSpec, say: str) -> LineSpec:
    return dataclasses.replace(line, say=say)
