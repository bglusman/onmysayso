"""Generate clean synthetic utterances (wake phrase + made-up command) from a Wyoming TTS server.

Nothing is written to the repository by default; pass an external ``--out-dir`` and ``--tts host:port``.
Uses only invented commands with no real names. Discovers voices, speakers, and (when advertised in
the server's raw ``info`` payload) speaking rates via Wyoming ``Describe``/``Info``.

Example:
    uv run python -m evals.audio.generate --tts 127.0.0.1:10200 --out-dir /tmp/clean-utts
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from wyoming.client import AsyncTcpClient
from wyoming.error import Error
from wyoming.info import Describe, Info

from evals.audio.mix import write_wav_16k
from onmysayso_client.wyoming_client import WyomingError, WyomingSynthesizer
from onmysayso_voice.transport.types import SAMPLE_RATE

DEFAULT_WAKE_PHRASE = "hey librarian"
MAX_OVERSHOOT = 0.05
RESAMPLE_TARGET_PEAK = 0.99
# Made-up household commands only: no real names or household data.
DEFAULT_COMMANDS: tuple[str, ...] = (
    "what time is it",
    "set a timer for five minutes",
    "turn on the hallway light",
    "what is the weather tomorrow",
    "pause the music",
    "add flour to the shopping list",
    "how many ounces in a cup",
    "cancel the kitchen timer",
)
MANIFEST_NAME = "manifest.jsonl"


@dataclass(frozen=True)
class VoiceChoice:
    """One voice/speaker/rate combination offered by a Wyoming TTS server."""

    voice: str | None
    speaker: str | None = None
    rate: float | None = None


def parse_host_port(value: str, flag: str) -> tuple[str, int]:
    """Parse ``host:port`` or ``[ipv6]:port`` into ``(host, port)``."""
    raw = value.strip()
    if raw.startswith("["):
        end = raw.find("]")
        if end == -1 or end + 2 >= len(raw) or raw[end + 1] != ":":
            raise ValueError(f"{flag} must be host:port (or [ipv6]:port), got {value!r}")
        host, port_s = raw[1:end], raw[end + 2 :]
    else:
        host, sep, port_s = raw.rpartition(":")
        if not sep:
            raise ValueError(f"{flag} must be host:port, got {value!r}")
    host = host.strip()
    if not host:
        raise ValueError(f"{flag} has an empty host")
    try:
        port = int(port_s)
    except ValueError as exc:
        raise ValueError(f"{flag} port must be an integer, got {port_s!r}") from exc
    if not (1 <= port <= 65535):
        raise ValueError(f"{flag} port must be in 1..65535, got {port}")
    return host, port


def _lang_matches(languages: Sequence[str], language: str) -> bool:
    if not language or not languages:
        return True
    want = language.lower().replace("_", "-").split("-")[0]
    return any(lang.lower().replace("_", "-").split("-")[0] == want for lang in languages)


def _extract_rates(raw_data: dict[str, Any]) -> list[float]:
    for key in ("speaking_rates", "rates"):
        val = raw_data.get(key)
        if isinstance(val, list):
            out = [float(r) for r in val if not isinstance(r, bool) and isinstance(r, (int, float)) and float(r) > 0]
            if out:
                return out
    return []


def extract_voice_choices(
    info: Info,
    *,
    raw_tts_data: Sequence[dict[str, Any]] = (),
    language: str = "en",
    max_voices: int | None = None,
) -> list[VoiceChoice]:
    """Build voice/speaker/rate combinations from a Wyoming ``Info`` response."""
    rates_by_program: list[list[float]] = [_extract_rates(d) for d in raw_tts_data]
    choices: list[VoiceChoice] = []
    for prog_idx, prog in enumerate(info.tts):
        prog_rates = rates_by_program[prog_idx] if prog_idx < len(rates_by_program) else []
        raw_voices = raw_tts_data[prog_idx].get("voices", []) if prog_idx < len(raw_tts_data) else []
        for v_idx, voice in enumerate(prog.voices):
            if not _lang_matches(voice.languages, language):
                continue
            v_raw = raw_voices[v_idx] if isinstance(raw_voices, list) and v_idx < len(raw_voices) and isinstance(raw_voices[v_idx], dict) else {}
            rates = _extract_rates(v_raw) or prog_rates
            rate_list: list[float | None] = list(rates) if rates else [None]
            speakers = [s.name for s in (voice.speakers or []) if s.name]
            speaker_list: list[str | None] = list(speakers) if speakers else [None]
            for spk in speaker_list:
                for rate in rate_list:
                    choices.append(VoiceChoice(voice=voice.name, speaker=spk, rate=rate))
    if max_voices is not None:
        if max_voices <= 0:
            raise ValueError("max_voices must be positive")
        choices = choices[:max_voices]
    return choices or [VoiceChoice(voice=None)]


async def describe_tts(
    host: str,
    port: int,
    *,
    language: str = "en",
    max_voices: int | None = None,
    timeout_s: float = 15.0,
    client_factory: Callable[[str, int], Any] = AsyncTcpClient,
) -> list[VoiceChoice]:
    """Query a Wyoming TTS server's offered voices, speakers, and any advertised speaking rates."""
    try:
        async with contextlib.AsyncExitStack() as stack:
            client = await asyncio.wait_for(stack.enter_async_context(client_factory(host, port)), timeout_s)
            await client.write_event(Describe().event())
            while (event := await asyncio.wait_for(client.read_event(), timeout_s)) is not None:
                if Info.is_type(event.type):
                    info = Info.from_event(event)
                    raw_tts = event.data.get("tts", []) if isinstance(event.data, dict) else []
                    raw_list = [d for d in raw_tts if isinstance(d, dict)] if isinstance(raw_tts, list) else []
                    return extract_voice_choices(info, raw_tts_data=raw_list, language=language, max_voices=max_voices)
                if Error.is_type(event.type):
                    raise WyomingError(f"Wyoming TTS describe error: {Error.from_event(event).text}")
    except WyomingError:
        raise
    except (OSError, TimeoutError, EOFError) as exc:
        raise WyomingError(f"Wyoming TTS {host}:{port} describe failed: {type(exc).__name__}") from exc
    return [VoiceChoice(voice=None)]


def scale_minor_overshoot(arr: np.ndarray) -> np.ndarray:
    """Scale a small overshoot (up to 5% above full scale) down to 0.99; larger peaks stay errors."""
    if arr.size == 0:
        return arr
    peak = float(np.max(np.abs(arr)))
    if 1.0 < peak <= 1.0 + MAX_OVERSHOOT:
        return (arr * np.float32(RESAMPLE_TARGET_PEAK / peak)).astype(np.float32)
    return arr


def _pcm_to_float_16k(pcm: bytes, *, rate: int, width: int, channels: int) -> np.ndarray:
    if width != 2:
        raise WyomingError(f"unsupported TTS sample width {width * 8}-bit (expected 16-bit)", retryable=False)
    if channels < 1:
        raise WyomingError(f"unsupported TTS channel count {channels}", retryable=False)
    n = len(pcm) // (width * channels) * (width * channels)
    arr = np.frombuffer(pcm[:n], dtype="<i2").astype(np.float32) / np.float32(32768.0)
    if channels > 1:
        arr = arr.reshape(-1, channels).mean(axis=1, dtype=np.float32)
    if rate != SAMPLE_RATE:
        import soxr

        arr = scale_minor_overshoot(soxr.resample(arr, rate, SAMPLE_RATE).astype(np.float32))
    return arr


async def synthesize_one(
    host: str,
    port: int,
    text: str,
    choice: VoiceChoice,
    *,
    timeout_s: float = 30.0,
    client_factory: Callable[[str, int], Any] = AsyncTcpClient,
) -> np.ndarray:
    """Synthesize ``text`` from a Wyoming TTS server and return 16 kHz mono float32 samples."""
    context = {"speaking_rate": choice.rate} if choice.rate is not None else None
    tts = WyomingSynthesizer(
        host,
        port,
        voice=choice.voice,
        speaker=choice.speaker,
        context=context,
        accept_server_format=True,
        timeout=timeout_s,
        client_factory=client_factory,
    )
    chunks = [chunk async for chunk in tts.synthesize_pcm(text)]
    if tts.audio_format is None:
        raise WyomingError("Wyoming TTS sent AudioStop before AudioStart")
    rate, channels, width = tts.audio_format
    return _pcm_to_float_16k(b"".join(chunks), rate=rate, width=width, channels=channels)


async def generate_corpus(
    host: str,
    port: int,
    out_dir: Path,
    *,
    commands: Sequence[str] = DEFAULT_COMMANDS,
    wake_phrase: str = DEFAULT_WAKE_PHRASE,
    language: str = "en",
    max_voices: int | None = None,
    client_factory: Callable[[str, int], Any] = AsyncTcpClient,
) -> int:
    """Synthesize every command across discovered voices/rates into ``out_dir`` with ``manifest.jsonl``."""
    await asyncio.to_thread(out_dir.mkdir, parents=True, exist_ok=True)
    choices = await describe_tts(host, port, language=language, max_voices=max_voices, client_factory=client_factory)
    manifest_lines: list[str] = []
    idx = 0
    for choice in choices:
        for cmd in commands:
            idx += 1
            text = f"{wake_phrase} {cmd}".strip()
            audio = await synthesize_one(host, port, text, choice, client_factory=client_factory)
            rel = f"utt_{idx:04d}.wav"
            await asyncio.to_thread(write_wav_16k, out_dir / rel, audio)
            entry: dict[str, Any] = {"file": rel, "text": text, "command": cmd}
            if choice.voice is not None:
                entry["voice"] = choice.voice
            if choice.speaker is not None:
                entry["speaker"] = choice.speaker
            if choice.rate is not None:
                entry["rate"] = choice.rate
            manifest_lines.append(json.dumps(entry))
    manifest_path = out_dir / MANIFEST_NAME
    await asyncio.to_thread(manifest_path.write_text, "\n".join(manifest_lines) + "\n", encoding="utf-8")
    return idx


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m evals.audio.generate",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--tts", required=True, help="Wyoming TTS server as host:port")
    ap.add_argument("--out-dir", required=True, type=Path, help="output folder for WAV files and manifest.jsonl (never commit)")
    ap.add_argument("--wake-phrase", default=DEFAULT_WAKE_PHRASE, help=f"wake phrase prefix (default: {DEFAULT_WAKE_PHRASE!r})")
    ap.add_argument("--language", default="en", help="language filter for discovered voices (default: en)")
    ap.add_argument("--max-voices", type=int, default=None, help="limit number of discovered voice/rate combinations")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        host, port = parse_host_port(args.tts, "--tts")
        count = asyncio.run(
            generate_corpus(
                host,
                port,
                args.out_dir.expanduser(),
                wake_phrase=args.wake_phrase,
                language=args.language,
                max_voices=args.max_voices,
            )
        )
    except (ValueError, OSError, WyomingError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"generated {count} clean utterances in {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
