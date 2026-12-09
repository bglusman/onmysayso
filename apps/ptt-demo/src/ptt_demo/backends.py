"""Model and service backends for the PTT demo. Heavy imports are lazy so the pure tests stay light.

Every backend reuses library code by import: Qwen3-ASR + SttFilter (onmysayso_voice.stt /
stt_filter), Kokoro / Qwen3-TTS, Jev via OpenCode Go (librarian_router.hosted),
the llama3.2 3B local router (librarian_router.route), the Go chat client (librarian_providers.opencode_go).
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from librarian_providers.local import studio_key, tcp_reachable  # noqa: F401  (agent and tests use them here)

log = logging.getLogger(__name__)
SR = 16000
STATE_DIR = Path.home() / "onmysayso-data" / "runs" / "ptt"
VENDOR = Path.home() / "onmysayso-data" / "vendor"
OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
# Chosen after a comparison over 61 turns: Qwen 4 on the main model server's
# oMLX + splash-m1 (pinned, keyed on the LAN) is the local LLM and local router. Fallbacks, in order: the second model server's
# oMLX (mlx-vlm) when reachable, then Ollama on this computer (qwen3.8:27b LLM, llama3.2:3b router), dev-only.
# Examples: describe your own machines here.
STUDIO = os.environ.get("STUDIO_LLM_URL", "http://127.0.0.1:18090")
STUDIO_MODEL = "Qwen4-35B-A3B-4bit"
STUDIO_B = os.environ.get("STUDIO_B_LLM_URL", "")
STUDIO_B_MODEL = "Qwen4-35B-A3B-oQ4e-mtp"


SYSTEM = ("You are Librarian, a concise household voice assistant. Reply in one to three short spoken sentences, "
          "plain words, no lists, no markdown, no emoji.")


# ------------------------------------------------------------------------------------------------ STT

def vad_speech_s(x: np.ndarray) -> float:
    """Seconds of speech Silero VAD (sherpa-onnx) finds in a 16 kHz clip."""
    import sherpa_onnx
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(VENDOR / "silero-vad" / "silero_vad.onnx")
    cfg.silero_vad.min_silence_duration = 0.3
    cfg.silero_vad.min_speech_duration = 0.1
    cfg.sample_rate = SR
    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60)
    win = cfg.silero_vad.window_size
    y = np.concatenate([x.astype(np.float32), np.zeros(SR, np.float32)])
    total = 0
    for i in range(0, len(y) - win, win):
        vad.accept_waveform(y[i:i + win])
        while not vad.empty():
            total += len(vad.front.samples)
            vad.pop()
    vad.flush()
    while not vad.empty():
        total += len(vad.front.samples)
        vad.pop()
    return total / SR


class FilteredSTT:
    """Any transcriber behind the hallucination filter in VAD mode."""

    def __init__(self, name: str, transcribe) -> None:
        from librarian_voice.stt_filter import SttFilter
        self.name, self._transcribe, self.filter = name, transcribe, SttFilter()

    def __call__(self, x: np.ndarray) -> tuple[str, dict[str, Any]]:
        from librarian_voice.stt_filter import Utterance
        text, info = self._transcribe(x)
        speech = vad_speech_s(x)
        d = self.filter.decide(Utterance(text=text, backend=self.name, audio=x, sr=SR, vad_speech_s=speech,
                                         no_speech_prob=info.get("no_speech_prob"),
                                         avg_logprob=info.get("avg_logprob")))
        return (text if d.keep else ""), {"raw": text, "filter": d.reason, "vad_speech_s": round(speech, 2)}


def make_local_stt(size: str = "1.7b") -> FilteredSTT:
    from librarian_voice.stt import make_qwen3_asr
    repo = {"1.7b": "mlx-community/Qwen3-ASR-1.7B-8bit", "0.6b": "mlx-community/Qwen3-ASR-0.6B-8bit"}[size]
    b = make_qwen3_asr(repo)
    return FilteredSTT(f"qwen3-asr-{size}", lambda x: b.transcribe(x, ["Librarian"]))


def _wav_bytes(x: np.ndarray, sr: int = SR) -> bytes:
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def make_gemini_stt(model: str = "gemini-3.5-flash-lite") -> FilteredSTT:
    """Hosted STT via Gemini generateContent (GEMINI_API_KEY, free tier). Audio leaves the house."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY not set")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def run(x: np.ndarray) -> tuple[str, dict]:
        body = {"contents": [{"parts": [
            {"text": "Transcribe this English speech verbatim. Output only the words spoken, nothing else. "
                     "If there is no speech, output nothing. The assistant's name is Librarian."},
            {"inline_data": {"mime_type": "audio/wav", "data": base64.b64encode(_wav_bytes(x)).decode()}}]}],
            "generationConfig": {"temperature": 0}}
        req = urllib.request.Request(url, json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "x-goog-api-key": key})
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.load(r)
        parts = d.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts).strip(), {}
    return FilteredSTT(f"gemini:{model}", run)


# --------------------------------------------------------------------------------------------- routers

def make_hosted_router():
    """Jev 1.14 + softmax head via OpenCode Go /systemone (unmetered, billing_source guarded).

    The head is refit deterministically from the dev split; dev answers are cached on disk after the first run
    so later starts make no dev calls.
    """
    from librarian_router.intents import load
    from librarian_router.hosted import DecisionsRouter, GoDecisionsRouter
    r = GoDecisionsRouter("jev-1.14", "head")
    dev = [x for x in load() if x["split"] == "dev"]
    cache = STATE_DIR / "jev_dev_answers.json"
    if cache.exists():
        for t, (ans, ms, usd) in json.loads(cache.read_text()).items():
            DecisionsRouter.cache[(r.model, t)] = (ans, ms, usd)
    r.fit([x["text"] for x in dev], [x["skill"] for x in dev])
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    texts = {x["text"] for x in dev}  # dev answers only, so live turns are never served from cache
    cache.write_text(json.dumps({t: v for (m, t), v in DecisionsRouter.cache.items()
                                 if m == r.model and t in texts}))
    return r


def make_local_router(model: str = "llama3.2:3b", base: str | None = None, fallback_model: str | None = None,
                      backup: tuple[str, str] | None = None):
    """Ollama SmallLLMRouter, or (with ``base``) an OpenAI-compatible router, then the ``(base, model)`` backup
    (the second model server) when reachable, then the Ollama fallback."""
    from librarian_router.route import OpenAISmallLLMRouter, SmallLLMRouter
    if not base:
        return SmallLLMRouter(model)
    chain = SmallLLMRouter(fallback_model) if fallback_model else None
    for b_base, b_model in ([backup] if backup and backup[0] else []) + [(base, model)]:
        r = OpenAISmallLLMRouter(b_model, b_base.rstrip("/") + "/v1", api_key=studio_key())
        chain = r if chain is None else FallbackRouter(r, chain, reachable=lambda u=b_base: tcp_reachable(u))
    return chain


class FallbackRouter:
    """Primary router (the model server) with an automatic fallback (Ollama on this computer) when unreachable or failing."""

    def __init__(self, primary, fallback, reachable=lambda: True) -> None:
        self.primary, self.fallback, self.reachable = primary, fallback, reachable
        self.name = f"{primary.name}|{fallback.name}"

    def route(self, text: str):
        if self.reachable():
            try:
                return self.primary.route(text)
            except Exception as e:  # noqa: BLE001 - fallback stage, error logged
                log.warning("router %s failed, using %s: %s", self.primary.name, self.fallback.name, e)
        else:
            log.warning("router %s unreachable, using %s", self.primary.name, self.fallback.name)
        return self.fallback.route(text)


# ------------------------------------------------------------------------------------------------- LLM

class HostedLLM:
    """OpenCode Go chat (subscription, cost 0; the client raises if billing_source != "go")."""

    def __init__(self, model: str = "claude-haiku-5-5") -> None:
        from librarian_providers.opencode_go import OpenCodeGo
        self.model, self.client, self.name = model, OpenCodeGo(timeout=20, retries=1), f"go:{model}"

    def stream(self, text: str) -> Iterator[str]:
        out, _, _ = self.client.chat(self.model, SYSTEM, text, max_tokens=250)
        yield out  # Go chat is not streamed; first token == whole reply


class LocalLLM:
    """Local OpenAI-compatible server (oMLX) or Ollama native API, streamed, reasoning off."""

    def __init__(self, model: str, base: str = OLLAMA, api_key: str | None = None) -> None:
        self.model, self.base, self.name = model, base.rstrip("/"), f"local:{model}"
        self.ollama = base.rstrip("/").endswith(":11434")
        self._key = api_key

    def headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self._key:
            h["Authorization"] = f"Bearer {self._key}"
        return h

    def stream(self, text: str) -> Iterator[str]:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
        if self.ollama:
            body = {"model": self.model, "messages": msgs, "stream": True, "think": False,
                    "options": {"temperature": 0.3, "num_predict": 200}}
            req = urllib.request.Request(f"{self.base}/api/chat", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                for line in r:
                    if line.strip():
                        d = json.loads(line)
                        if tok := d.get("message", {}).get("content"):
                            yield tok
            return
        body = {"model": self.model, "messages": msgs, "stream": True, "max_tokens": 200, "temperature": 0.3,
                "reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(f"{self.base}/v1/chat/completions", json.dumps(body).encode(), self.headers())
        with urllib.request.urlopen(req, timeout=120) as r:
            for line in r:
                s = line.decode().strip()
                if s.startswith("data:") and s[5:].strip() != "[DONE]":
                    delta = json.loads(s[5:])["choices"][0].get("delta", {})
                    if tok := delta.get("content"):
                        yield tok


class FallbackLLM:
    """Primary local LLM (local Qwen 4) with an automatic fallback (Ollama on this computer qwen3.8:27b).

    Falls back when the primary host is unreachable or fails before its first token; ``name`` reports the one used.
    """

    def __init__(self, primary, fallback, reachable=lambda: True) -> None:
        self.primary, self.fallback, self.reachable = primary, fallback, reachable
        self.name = primary.name

    def stream(self, text: str) -> Iterator[str]:
        if self.reachable():
            started = False
            try:
                for tok in self.primary.stream(text):
                    if not started:
                        self.name, started = self.primary.name, True
                    yield tok
                if started:
                    return
                raise RuntimeError("empty reply")
            except Exception as e:  # noqa: BLE001 - fallback stage, error logged
                if started:
                    raise
                log.warning("LLM %s failed, using %s: %s", self.primary.name, self.fallback.name, e)
        else:
            log.warning("LLM %s unreachable, using %s", self.primary.name, self.fallback.name)
        self.name = self.fallback.name
        yield from self.fallback.stream(text)


def make_local_llm(model: str, base: str, fallback_model: str | None, fallback_base: str = OLLAMA,
                   backup: tuple[str, str] | None = None):
    """``base`` first, then the ``(base, model)`` backup (the second model server) when reachable, then the Ollama fallback."""
    chain = LocalLLM(fallback_model, fallback_base) if fallback_model else None
    for b_base, b_model in ([backup] if backup and backup[0] else []) + [(base, model)]:
        llm = LocalLLM(b_model, b_base, api_key=None if b_base.rstrip("/").endswith(":11434") else studio_key())
        chain = llm if chain is None else FallbackLLM(llm, chain, reachable=lambda u=b_base: tcp_reachable(u))
    return chain


# ------------------------------------------------------------------------------------------------- TTS

WARM_STYLE = "Speak in a warm, friendly, relaxed conversational tone, like chatting with a friend at home."

# name -> (model repo, default voice, supports instruct style, extra generate kwargs, stream)
# Measured 2026-12-08 on a laptop.
# Kokoro is NOT user-facing: it is only the last-resort fallback behind Chatterbox Turbo.
TTS_SPECS: dict[str, tuple[str, str | None, bool, dict[str, Any], bool]] = {
    "kokoro": (str(VENDOR / "kokoro-mlx"), "af_heart", False, {"lang_code": "a", "speed": 1.0}, False),
    "qwen3-tts": ("mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit", "ryan", True, {"lang_code": "en"}, True),
    "qwen3-tts-1.7b": ("mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit", "ryan", True, {"lang_code": "en"}, True),
    "chatterbox-turbo": ("mlx-community/chatterbox-turbo-4bit", None, False, {}, True),
    "chatterbox": ("mlx-community/chatterbox-6bit", None, False, {"exaggeration": 0.5, "cfg_weight": 0.5}, True),
    "ming": ("mlx-community/Ming-omni-tts-0.5B-bf16", None, False, {"lang_code": "en"}, False),
    "breeze-tts-2": ("mlx-community/Breeze-TTS-2-mlx-4bit", None, False, {}, True),  # personal use only
}
# Qwen3-TTS clones from reference audio only with its Base checkpoint (CustomVoice ignores ref_audio).
CLONE_REPOS = {
    "qwen3-tts": "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit",
    "qwen3-tts-1.7b": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-6bit",
}
EMERGENCY_TTS = "chatterbox-turbo"  # stock voice; Kokoro only when the primary IS stock Chatterbox Turbo
REF_CACHE = STATE_DIR / "refcache"
STYLES = {"none": None, "warm": WARM_STYLE}


def tts_kwargs(name: str, voice: str | None = None, style: str | None = None,
               exaggeration: float | None = None, reference: Path | str | None = None,
               reference_text: str | None = None) -> dict[str, Any]:
    """generate() kwargs for a TTS choice. ``style`` is a STYLES key or free instruct text (Qwen3 only).

    ``reference`` is an already prepared clone reference wav; Qwen3 then runs its Base checkpoint, which has no
    preset voices or instruct.
    """
    if name not in TTS_SPECS:
        raise ValueError(f"unknown tts {name!r}; choose from {sorted(TTS_SPECS)}")
    _, default_voice, instructable, extra, stream = TTS_SPECS[name]
    kw: dict[str, Any] = dict(extra)
    if reference is not None:
        if voice:
            raise ValueError("pass either a voice or a reference clip, not both")
        kw["ref_audio"] = str(reference)
        if reference_text:
            kw["ref_text"] = reference_text
        if name in CLONE_REPOS:
            instructable = False  # Base checkpoint
    elif voice or default_voice:
        kw["voice"] = voice or default_voice
    if style and style != "none":
        if not instructable:
            raise ValueError(f"--tts-style is not supported by {name}"
                             f"{' when cloning' if reference is not None else ''} (Qwen3-TTS CustomVoice only)")
        kw["instruct"] = STYLES.get(style, style)
    if exaggeration is not None:
        if "exaggeration" not in extra:  # Turbo ignores it (mlx-audio warns)
            raise ValueError(f"--tts-exaggeration is only for chatterbox, not {name}")
        kw["exaggeration"] = exaggeration
    if stream:
        kw.update(stream=True, streaming_interval=1.0)
    return kw


def tts_repo(name: str, cloning: bool) -> str:
    return CLONE_REPOS[name] if cloning and name in CLONE_REPOS else TTS_SPECS[name][0]


def cached_reference(path: Path, target_sr: int, backend: str) -> Path:
    """Prepare a clone reference (voices.prepare_reference) once and cache it as a wav outside the repo."""
    import hashlib

    import soundfile as sf

    from librarian_voice.voices import prepare_reference
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"voice reference {path} not found")
    h = hashlib.sha1(path.read_bytes() + f"{target_sr}:{backend}".encode()).hexdigest()[:16]
    out = REF_CACHE / f"{h}.wav"
    x, sr = sf.read(path, dtype="float32")
    y, warnings = prepare_reference(x, sr, target_sr, backend)
    for w in warnings:
        log.warning("voice reference: %s", w)
        print(f"WARNING voice reference: {w}", flush=True)
    if not out.exists():
        REF_CACHE.mkdir(parents=True, exist_ok=True)
        sf.write(out, y, target_sr)
    return out


def make_tts(name: str = EMERGENCY_TTS, voice: str | None = None, style: str | None = None,
             exaggeration: float | None = None, model: str | None = None,
             reference: Path | str | None = None, reference_text: str | None = None, fx: str | None = None):
    """(sample_rate, synth(text) -> iterator of float32 chunks)."""
    from librarian_voice.fx import apply_fx
    if name in HOSTED_TTS:
        if reference is not None:
            raise ValueError(f"refusing to send a reference voice to hosted {name}; cloning is local only")
        sr, synth = make_hosted_tts(name, voice, style, model)
        return sr, apply_fx(fx, sr, synth)
    from librarian_voice.voices import NEEDS_REF_TEXT
    if reference is not None and name in NEEDS_REF_TEXT and not reference_text:
        raise ValueError(f"{name} clones only with the exact transcript of the reference (--voice-ref-text)")
    tts_kwargs(name, voice, style, exaggeration)  # validate flags before a slow load
    from mlx_audio.tts.utils import load_model
    m = load_model(tts_repo(name, reference is not None))
    sr = int(getattr(m, "sample_rate", 24000))
    ref = cached_reference(Path(reference), sr, name) if reference is not None else None
    kw = precondition(name, m, tts_kwargs(name, voice, style, exaggeration, ref, reference_text))

    def synth(text: str) -> Iterator:
        for r in m.generate(text=text, verbose=False, **kw):
            yield r.audio
    return sr, apply_fx(fx, sr, synth)


def precondition(name: str, m: Any, kw: dict[str, Any]) -> dict[str, Any]:
    """Encode a Chatterbox clone reference once at load instead of on every clause (~220 ms each on a laptop)."""
    if "ref_audio" not in kw or name not in ("chatterbox", "chatterbox-turbo"):
        return kw
    kw = {k: v for k, v in kw.items() if k != "ref_text"}
    ref = kw.pop("ref_audio")
    if name == "chatterbox-turbo":
        m.prepare_conditionals(ref)  # stored on the model; generate() without ref_audio reuses it
    else:
        kw["conds"] = m.prepare_conditionals(ref, int(m.sample_rate), kw.get("exaggeration", 0.5))
    return kw


def resampled(tts: tuple[int, Any], sr: int) -> tuple[int, Any]:
    """Make a (sr, synth) voice emit at ``sr`` so it can stand in mid-reply for a voice with another rate."""
    src, synth = tts
    if src == sr:
        return tts

    def out(text: str) -> Iterator:
        import soxr
        rs = soxr.ResampleStream(src, sr, 1, dtype="float32")
        for a in synth(text):
            yield rs.resample_chunk(np.asarray(a, dtype=np.float32).reshape(-1))
        yield rs.resample_chunk(np.zeros(0, np.float32), last=True)
    return sr, out


def fallback_name(primary: str, cloning: bool = False) -> str:
    """The hidden emergency voice: stock Chatterbox Turbo, or Kokoro when the primary is stock Turbo itself."""
    return "kokoro" if primary == EMERGENCY_TTS and not cloning else EMERGENCY_TTS


def make_fallback_tts(primary: str, primary_sr: int, cloning: bool = False):
    name = fallback_name(primary, cloning)
    return name, resampled(make_tts(name), primary_sr)


# ------------------------------------------------------------------------------------------ hosted TTS
# Hosted TTS sends the REPLY text (never the user's audio) to the provider. Private turns still use the
# local voice: the pipeline switches to Components.tts_local when the privacy rule fires.

HOSTED_TTS = ("elevenlabs", "openai", "gemini")
NARRATION_STYLE = "Read this like a calm host who knows the subject: kind, sure of the facts, never in a hurry."
STYLES["narration"] = NARRATION_STYLE
# Public ElevenLabs stock voices (IDs are not secrets).
ELEVEN_VOICES = {"rachel": "21m00Tcm4TlvDq8ikWAM", "sarah": "EXAVITQu4vr4xnSDxMaL", "adam": "pNInz6obpgDQGcFmaJgB"}
HOSTED_DEFAULTS = {  # name -> (key env var, default model, default voice)
    "elevenlabs": ("ELEVENLABS_API_KEY", "eleven_flash_v2_5", "rachel"),
    "openai": ("OPENAI_API_KEY", "gpt-4o-mini-tts-2025-12-15", "cedar"),
    "gemini": ("GEMINI_API_KEY", "gemini-3.8-flash-tts", "Kore"),
}


def pcm16_chunks(chunks: Iterator[bytes]) -> Iterator[np.ndarray]:
    """Little-endian 16-bit PCM byte stream -> float32 arrays, carrying a split sample across chunks."""
    carry = b""
    for c in chunks:
        c = carry + c
        n = len(c) - len(c) % 2
        carry = c[n:]
        if n:
            yield np.frombuffer(c[:n], dtype="<i2").astype(np.float32) / 32768.0


def hosted_tts_request(name: str, text: str, voice: str | None, style: str | None, model: str | None,
                       key: str) -> urllib.request.Request:
    """Build the streaming request for a hosted TTS. All three return 24 kHz mono s16le PCM."""
    _, default_model, default_voice = HOSTED_DEFAULTS[name]
    model, voice = model or default_model, voice or default_voice
    instruct = NARRATION_STYLE if style is None else STYLES.get(style, style)
    if name == "elevenlabs":
        vid = ELEVEN_VOICES.get(voice.lower(), voice)
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{vid}/stream?output_format=pcm_24000"
        body: dict[str, Any] = {"text": text, "model_id": model}
        return urllib.request.Request(url, json.dumps(body).encode(),
                                      {"Content-Type": "application/json", "xi-api-key": key})
    if name == "openai":
        body = {"model": model, "input": text, "voice": voice, "response_format": "pcm"}
        if instruct:
            body["instructions"] = instruct
        return urllib.request.Request("https://api.openai.com/v1/audio/speech", json.dumps(body).encode(),
                                      {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    if name == "gemini":
        prompt = f"Say this {instruct.rstrip('.').lower()}: {text}" if instruct else text
        body = {"contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": {
                    "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}}}}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        return urllib.request.Request(url, json.dumps(body).encode(),
                                      {"Content-Type": "application/json", "x-goog-api-key": key})
    raise ValueError(name)


def make_hosted_tts(name: str, voice: str | None = None, style: str | None = None, model: str | None = None,
                    opener=urllib.request.urlopen):
    """(24000, synth) for elevenlabs / openai / gemini. ElevenLabs and OpenAI stream PCM; Gemini is unary."""
    env = HOSTED_DEFAULTS[name][0]
    key = os.environ.get(env)
    if not key:
        raise RuntimeError(f"{env} not set")

    def synth(text: str) -> Iterator:
        req = hosted_tts_request(name, text, voice, style, model, key)
        with opener(req, timeout=30) as r:
            if name == "gemini":
                d = json.load(r)
                part = d["candidates"][0]["content"]["parts"][0]["inlineData"]["data"]
                yield from pcm16_chunks(iter([base64.b64decode(part)]))
            else:
                yield from pcm16_chunks(iter(lambda: r.read(4800), b""))
    return 24000, synth


class WavSink:
    """--dry-audio: write each reply to a wav instead of playing it."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        self._buf: list[np.ndarray] = []
        self.sr = 24000
        self.written: list[Path] = []

    def start(self, sr: int) -> None:
        self._buf, self.sr = [], sr

    def write(self, chunk: np.ndarray) -> None:
        self._buf.append(np.asarray(chunk, dtype=np.float32).reshape(-1))

    def finish(self, tag: str) -> Path | None:
        import soundfile as sf
        if not self._buf:
            return None
        p = self.out_dir / f"{time.strftime('%H%M%S')}_{tag}.wav"
        sf.write(p, np.concatenate(self._buf), self.sr)
        self.written.append(p)
        log.info("dry-audio wrote %s", p)
        return p


class SpeakerSink:
    """Plays on the default output device (this computer's speakers)."""

    def __init__(self) -> None:
        import sounddevice as sd
        self.sd, self.stream = sd, None

    def start(self, sr: int) -> None:
        self.stream = self.sd.OutputStream(samplerate=sr, channels=1, dtype="float32")
        self.stream.start()

    def write(self, chunk: np.ndarray) -> None:
        self.stream.write(np.asarray(chunk, dtype=np.float32).reshape(-1, 1))

    def finish(self, tag: str) -> None:
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
