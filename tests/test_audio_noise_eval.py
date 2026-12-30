"""Tests for evals/audio/ (background-noise evaluation harness and TTS generator)."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.info import Attribution, Describe, Info, TtsProgram, TtsVoice, TtsVoiceSpeaker
from wyoming.tts import Synthesize

from evals.audio import generate, harness, mix
from local_satellite import session as sat_session
from local_satellite.mic_gate import MicGate
from onmysayso_client.wyoming_client import WyomingError, WyomingSynthesizer
from onmysayso_voice.transport.segment import FRAME_BYTES, FRAME_MS, EnergyVad, Segmenter
from onmysayso_voice.transport.types import SAMPLE_RATE
from onmysayso_voice.turn_detector import TurnSignal


def _tone(duration_s: float, *, amp: float = 0.2, hz: float = 440.0) -> np.ndarray:
    t = np.arange(int(round(duration_s * SAMPLE_RATE)), dtype=np.float32) / SAMPLE_RATE
    return (amp * np.sin(2.0 * np.pi * hz * t)).astype(np.float32)


def _noise(duration_s: float, *, amp: float = 0.05, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(-amp, amp, int(round(duration_s * SAMPLE_RATE))).astype(np.float32)


class _EnergySpotter:
    """Stand-in at the KWS model boundary: fires when a frame RMS exceeds ``threshold``."""

    def __init__(self, threshold: float = 0.35) -> None:
        self._threshold = threshold
        self._cooldown_frames = 0
        self.heard = "HEY_LIBRARIAN"

    def feed(self, x: np.ndarray) -> bool:
        if self._cooldown_frames > 0:
            self._cooldown_frames -= 1
            return False
        if float(np.sqrt(np.mean(x * x))) >= self._threshold:
            self._cooldown_frames = 10
            return True
        return False

    def reset(self) -> None:
        self._cooldown_frames = 0


def _fake_models(*, wake_threshold: float = 0.35, vad_rms: float = 1500.0, hang_ms: int = 600) -> harness.Models:
    return harness.Models(
        spotter_factory=lambda: _EnergySpotter(threshold=wake_threshold),
        vad_factory=lambda: EnergyVad(rms=vad_rms),
        segmenter_factory=lambda vad: Segmenter(vad, hang_ms=hang_ms, min_ms=240, max_s=30.0),
    )


class _FakeTranscriber:
    """Stand-in STT client that maps utterance duration buckets to distinct text (never constant)."""

    def __init__(self, reply_for_calls: dict[int, str] | None = None) -> None:
        self.calls: list[bytes] = []
        self._replies = reply_for_calls or {}

    async def transcribe(self, pcm: bytes, language: str | None = None) -> str:
        idx = len(self.calls)
        self.calls.append(pcm)
        if idx in self._replies:
            return self._replies[idx]
        return "hey librarian what time is it" if len(pcm) > SAMPLE_RATE else "wrong words"


class _FakeWyomingClient:
    """In-memory Wyoming TTS client (no sockets needed in sandbox)."""

    def __init__(self, events_fn: Any, recorded: list[Any]) -> None:
        self._events_fn = events_fn
        self._recorded = recorded
        self._queue: list[Any] = []

    async def __aenter__(self) -> _FakeWyomingClient:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def write_event(self, event: Any) -> None:
        self._recorded.append(event)
        self._queue.extend(self._events_fn(event))

    async def read_event(self) -> Any:
        return self._queue.pop(0) if self._queue else None


# -- 1. Ratio arithmetic, level drop, and non-silent clipping ------------------------------------------------------


@pytest.mark.parametrize("target_snr", [20.0, 10.0, 5.0, 0.0, -5.0])
def test_snr_is_measured_on_speech_active_parts_only(target_snr: float) -> None:
    # Lots of silence around the speech burst would shift whole-clip SNR by ~6 dB if not masked.
    speech = np.concatenate([np.zeros(SAMPLE_RATE * 2, dtype=np.float32), _tone(1.0, amp=0.2), np.zeros(SAMPLE_RATE * 2, dtype=np.float32)])
    bg = _noise(5.0, amp=0.1, seed=7)
    res = mix.mix_at_snr(speech, bg, snr_db=target_snr, seed=42)
    assert res.measured_snr_db is not None
    assert res.measured_snr_db == pytest.approx(target_snr, abs=0.05)
    assert mix.measure_snr_db(res.speech, res.noise, res.active_mask) == pytest.approx(target_snr, abs=0.05)
    # Whole-clip RMS ratio is far lower than speech-active SNR because of the 4s of silence.
    whole_clip_snr = 20.0 * np.log10(mix.rms(res.speech) / mix.rms(res.noise))
    assert whole_clip_snr < target_snr - 4.0
    assert not res.scaled


def test_level_drop_attenuates_speech_and_preserves_target_snr() -> None:
    speech = _tone(1.0, amp=0.4)
    bg = _noise(2.0, amp=0.1, seed=3)
    base = mix.mix_at_snr(speech, bg, snr_db=10.0, seed=1, level_drop_db=0.0)
    dropped = mix.mix_at_snr(speech, bg, snr_db=10.0, seed=1, level_drop_db=12.0)
    assert mix.rms(dropped.speech) == pytest.approx(mix.rms(base.speech) * 10 ** (-12.0 / 20.0), rel=1e-4)
    assert dropped.measured_snr_db == pytest.approx(10.0, abs=0.05)


def test_clipping_raises_by_default_and_scale_mode_preserves_snr() -> None:
    loud_speech = _tone(0.5, amp=0.9)
    bg = _noise(1.0, amp=0.2, seed=9)
    with pytest.raises(mix.ClippingError):
        mix.mix_at_snr(loud_speech, bg, snr_db=0.0, seed=5, on_clip="error")

    scaled = mix.mix_at_snr(loud_speech, bg, snr_db=0.0, seed=5, on_clip="scale")
    assert scaled.scaled is True
    assert scaled.scale_factor < 1.0
    assert scaled.peak <= mix.HEADROOM + 1e-5
    assert scaled.measured_snr_db == pytest.approx(0.0, abs=0.05)
    assert mix.measure_snr_db(scaled.speech, scaled.noise, scaled.active_mask) == pytest.approx(0.0, abs=0.05)

    # write/pcm conversion also refuses to clip silently.
    with pytest.raises(mix.ClippingError):
        mix.float_to_pcm16(np.array([0.0, 1.2], dtype=np.float32))


def test_silent_speech_or_noise_is_rejected() -> None:
    zeros = np.zeros(SAMPLE_RATE, dtype=np.float32)
    speech = _tone(0.5, amp=0.2)
    with pytest.raises(ValueError, match="active frames"):
        mix.mix_at_snr(zeros, _noise(1.0), snr_db=10.0, seed=1)
    with pytest.raises(ValueError, match="silent"):
        mix.mix_at_snr(speech, zeros, snr_db=10.0, seed=1)


# -- 2. Determinism ------------------------------------------------------------------------------------------------


def test_mixing_is_deterministic_for_a_given_seed() -> None:
    speech = _tone(0.8, amp=0.2)
    bg = _noise(5.0, amp=0.1, seed=99)
    a = mix.mix_at_snr(speech, bg, snr_db=5.0, seed=2026)
    b = mix.mix_at_snr(speech, bg, snr_db=5.0, seed=2026)
    c = mix.mix_at_snr(speech, bg, snr_db=5.0, seed=2027)
    assert np.array_equal(a.mixed, b.mixed)
    assert not np.array_equal(a.mixed, c.mixed)


# -- 3. False-wake count -------------------------------------------------------------------------------------------


def test_false_wakes_per_hour_math_and_real_mic_gate() -> None:
    assert harness.false_wakes_per_hour(0, 1800.0) == pytest.approx(0.0)
    assert harness.false_wakes_per_hour(3, 1800.0) == pytest.approx(6.0)
    assert harness.false_wakes_per_hour(2, 0.0) is None
    with pytest.raises(ValueError):
        harness.false_wakes_per_hour(-1, 10.0)

    # Two spikes above threshold separated by > GRACE_S + QUIET_S (6.2s) trigger exactly 2 wakes through real MicGate.
    quiet = np.zeros(SAMPLE_RATE * 10, dtype=np.float32)
    spike = _tone(0.12, amp=0.7)
    recording = np.concatenate([_tone(0.5, amp=0.02), spike, quiet, spike, quiet])
    stats = harness.count_false_wakes([recording], _fake_models(wake_threshold=0.35, vad_rms=1000.0))
    assert stats.files == 1
    assert stats.wakes == 2
    expected_per_hr = (2 / stats.duration_s) * 3600.0
    assert stats.wakes_per_hour == pytest.approx(expected_per_hr, rel=1e-6)


# -- 4. Turn-cut classification (unit + through real MicGate & Segmenter) -----------------------------------------


def test_turn_cut_classification_boundaries() -> None:
    # Default tolerances: early_tol_ms=150, late_tol_ms=300.
    assert harness.classify_turn_cut(None, 2000.0) == "never"
    assert harness.classify_turn_cut(1849.0, 2000.0) == "early"
    assert harness.classify_turn_cut(1850.0, 2000.0) == "on_time"
    assert harness.classify_turn_cut(2000.0, 2000.0) == "on_time"
    assert harness.classify_turn_cut(2300.0, 2000.0) == "on_time"
    assert harness.classify_turn_cut(2301.0, 2000.0) == "late"


def test_turn_cuts_through_real_mic_gate_and_segmenter() -> None:
    models = _fake_models(wake_threshold=0.35, vad_rms=1500.0, hang_ms=600)
    lead = np.zeros(SAMPLE_RATE * harness.LEAD_PAD_MS // 1000, dtype=np.float32)
    tail = np.zeros(SAMPLE_RATE * harness.TAIL_PAD_MS // 1000, dtype=np.float32)

    def run_case(body: np.ndarray, *, extra_after_clean: np.ndarray | None = None) -> tuple[bool, harness.TurnCut]:
        clean = np.concatenate([lead, body, tail])
        true_end_ms = mix.active_end_ms(mix.speech_active_mask(clean))
        audio = clean if extra_after_clean is None else clean + extra_after_clean
        woke, cut, _, _ = harness._run_one_utterance(
            mix.float_to_pcm16(audio), true_end_ms, models, early_tol_ms=150.0, late_tol_ms=300.0
        )
        return woke, cut

    # Normal wake + command -> on_time.
    normal = np.concatenate([_tone(0.15, amp=0.6), _tone(0.5, amp=0.2)])
    assert run_case(normal) == (True, "on_time")

    # Long internal pause (> hang_ms = 600ms) -> Segmenter cuts early before the second phrase finishes.
    paused = np.concatenate([_tone(0.15, amp=0.6), _tone(0.3, amp=0.2), np.zeros(int(SAMPLE_RATE * 0.9), dtype=np.float32), _tone(0.4, amp=0.2)])
    assert run_case(paused) == (True, "early")

    # Speech-level hum continuing 700ms past true end -> late cut.
    late_hum = np.zeros_like(np.concatenate([lead, normal, tail]))
    start = lead.size + normal.size
    late_hum[start : start + int(SAMPLE_RATE * 0.7)] = _tone(0.7, amp=0.18)
    assert run_case(normal, extra_after_clean=late_hum) == (True, "late")

    # Continuous speech-level noise through the whole tail -> Segmenter never cuts before stream ends.
    always_on = np.zeros_like(np.concatenate([lead, normal, tail]))
    always_on[start:] = _tone(tail.size / SAMPLE_RATE, amp=0.18)
    assert run_case(normal, extra_after_clean=always_on) == (True, "never")

    # Quiet audio below wake threshold -> no wake detected.
    quiet_only = _tone(0.6, amp=0.1)
    assert run_case(quiet_only) == (False, "never")


# -- 5. Aggregates-only rule & room recordings never transcribed ---------------------------------------------------


def test_outputs_are_aggregates_only_and_room_recordings_never_reach_stt(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    clean_dir = tmp_path / "clean"
    noise_dir = tmp_path / "noise"
    room_dir = tmp_path / "room"
    secret_clean = "canary_clean_file"
    secret_noise = "canary_noise_file"
    secret_room = "canary_room_file"
    secret_expected = "secretcommandphrase"
    secret_transcript = "canary_transcript_words"

    utt_audio = np.concatenate([_tone(0.15, amp=0.6), _tone(0.5, amp=0.2)])
    mix.write_wav_16k(clean_dir / f"{secret_clean}.wav", utt_audio)
    (clean_dir / generate.MANIFEST_NAME).write_text(
        json.dumps({"file": f"{secret_clean}.wav", "text": f"hey librarian {secret_expected}", "command": secret_expected}) + "\n",
        encoding="utf-8",
    )
    mix.write_wav_16k(noise_dir / f"{secret_noise}.wav", _noise(4.0, amp=0.05, seed=1))
    # Room recording contains a spike loud enough to trigger a false wake; it must STILL never be sent to STT.
    room_audio = np.concatenate([_tone(0.15, amp=0.7), np.zeros(SAMPLE_RATE * 2, dtype=np.float32)])
    mix.write_wav_16k(room_dir / f"{secret_room}.wav", room_audio)

    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"
    fake_stt = _FakeTranscriber({0: f"hey librarian {secret_expected}", 1: secret_transcript})

    rc = harness.main(
        [
            "--clean-dir", str(clean_dir),
            "--noise-dir", str(noise_dir),
            "--room-dir", str(room_dir),
            "--snr", "clean", "20",
            "--output-json", str(out_json),
            "--output-md", str(out_md),
        ],
        models=_fake_models(),
        transcriber=fake_stt,
    )
    assert rc == 0
    captured = capsys.readouterr()
    json_text = out_json.read_text(encoding="utf-8")
    md_text = out_md.read_text(encoding="utf-8")

    # Only the 2 utterance conditions hit STT (1 clean + 1 at 10 dB); room recording is never transcribed.
    assert len(fake_stt.calls) == 2

    data = json.loads(json_text)
    assert data["false_wakes_room"]["wakes"] == 1
    assert data["conditions"][0]["words_matched"] == 1
    assert data["conditions"][1]["words_matched"] == 0

    for blob in (captured.out, captured.err, json_text, md_text):
        for secret in (secret_clean, secret_noise, secret_room, secret_expected, secret_transcript, str(clean_dir), str(room_dir)):
            assert secret not in blob, f"leaked {secret!r}"


def test_without_stt_no_word_columns_or_counts() -> None:
    models = _fake_models()
    utt = harness.CleanUtterance(id="utt_00001", samples=np.concatenate([_tone(0.15, amp=0.6), _tone(0.4, amp=0.2)]), expected_text="hey librarian what time is it")
    res = asyncio.run(harness.evaluate_conditions([utt], [_noise(2.0, amp=0.05)], models, snrs=(None,)))
    assert res.stt_enabled is False
    assert res.conditions[0].words_checked is None
    assert "Words" not in harness.format_markdown(res)
    assert asdict(res)["conditions"][0]["word_match_rate"] is None


def test_words_match_strips_wake_phrase_via_real_detector() -> None:
    assert harness.words_match("Hey Librarian, what time is it?", "hey librarian what time is it", expected_command="what time is it")
    assert not harness.words_match("Hey Librarian, turn off the lamp", "hey librarian what time is it", expected_command="what time is it")


# -- 6. Missing models exit non-zero clearly -----------------------------------------------------------------------


def test_missing_models_exits_nonzero_with_clear_message(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    clean_dir = tmp_path / "clean"
    noise_dir = tmp_path / "noise"
    mix.write_wav_16k(clean_dir / "a.wav", _tone(0.5, amp=0.2))
    (clean_dir / generate.MANIFEST_NAME).write_text(json.dumps({"file": "a.wav", "text": "hey librarian hi"}) + "\n", encoding="utf-8")
    mix.write_wav_16k(noise_dir / "n.wav", _noise(1.0))

    empty_models = tmp_path / "no-models"
    empty_models.mkdir()
    rc = harness.main(
        ["--clean-dir", str(clean_dir), "--noise-dir", str(noise_dir), "--models-dir", str(empty_models)]
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "missing" in err.lower()
    assert "no downloads" in err.lower()


def test_manifest_path_traversal_is_rejected(tmp_path: Path) -> None:
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    (clean_dir / generate.MANIFEST_NAME).write_text(
        json.dumps({"file": "../escape.wav", "text": "hey librarian hi"}) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="escapes clean_dir"):
        harness.load_clean_utterances(clean_dir)


# -- 7. TTS generator script ---------------------------------------------------------------------------------------


def test_generate_corpus_discovers_voices_speakers_and_rates(tmp_path: Path) -> None:
    assert generate.parse_host_port("127.0.0.1:10200", "--tts") == ("127.0.0.1", 10200)
    assert generate.parse_host_port("[::1]:10200", "--tts") == ("::1", 10200)
    with pytest.raises(ValueError):
        generate.parse_host_port("badhost", "--tts")

    sent: list[Any] = []
    tone_pcm = mix.float_to_pcm16(_tone(0.3, amp=0.2))

    def respond(event: Any) -> list[Any]:
        if Describe.is_type(event.type):
            info_ev = Info(
                tts=[
                    TtsProgram(
                        name="test-tts",
                        description="fake",
                        attribution=Attribution(name="t", url=""),
                        installed=True,
                        version="1",
                        voices=[
                            TtsVoice(
                                name="voice-a",
                                description="a",
                                attribution=Attribution(name="t", url=""),
                                installed=True,
                                version="1",
                                languages=["en_US"],
                                speakers=[TtsVoiceSpeaker(name="s1"), TtsVoiceSpeaker(name="s2")],
                            ),
                            TtsVoice(
                                name="voice-fr",
                                description="fr",
                                attribution=Attribution(name="t", url=""),
                                installed=True,
                                version="1",
                                languages=["fr_FR"],
                            ),
                        ],
                    )
                ]
            ).event()
            info_ev.data["tts"][0]["voices"][0]["speaking_rates"] = [0.9, 1.1]
            return [info_ev]
        if Synthesize.is_type(event.type):
            return [
                AudioStart(rate=SAMPLE_RATE, width=2, channels=1).event(),
                AudioChunk(rate=SAMPLE_RATE, width=2, channels=1, audio=tone_pcm).event(),
                AudioStop().event(),
            ]
        return []

    out_dir = tmp_path / "generated"
    count = asyncio.run(
        generate.generate_corpus(
            "127.0.0.1",
            10200,
            out_dir,
            commands=("what time is it",),
            client_factory=lambda _h, _p: _FakeWyomingClient(respond, sent),
        )
    )
    # 1 English voice * 2 speakers * 2 rates * 1 command = 4 WAV files (French voice filtered out).
    assert count == 4
    rows = [json.loads(line) for line in (out_dir / generate.MANIFEST_NAME).read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 4
    assert {(r["voice"], r["speaker"], r["rate"]) for r in rows} == {
        ("voice-a", "s1", 0.9),
        ("voice-a", "s1", 1.1),
        ("voice-a", "s2", 0.9),
        ("voice-a", "s2", 1.1),
    }
    assert all((out_dir / r["file"]).is_file() for r in rows)
    # Verify Synthesize events carried voice, speaker, and speaking_rate context.
    synth_events = [Synthesize.from_event(e) for e in sent if Synthesize.is_type(e.type)]
    assert {e.context["speaking_rate"] for e in synth_events if e.context} == {0.9, 1.1}
    assert all(e.voice is not None and e.voice.name == "voice-a" for e in synth_events)
    assert FRAME_MS == 30


# -- 8. Regression tests ---------------------------------------------------------------------


def test_snr_rows_share_same_noise_clip_and_segment_and_standalone_matches_full_run(monkeypatch: pytest.MonkeyPatch) -> None:
    models = _fake_models(wake_threshold=0.25, vad_rms=1500.0)
    noise_clips = [_noise(4.0, amp=0.05, seed=100 + i) for i in range(5)]
    utts = [
        harness.CleanUtterance(
            id=f"utt_{i + 1:05d}",
            samples=np.concatenate([_tone(0.15, amp=0.45), _tone(0.4 + 0.05 * i, amp=0.15)]),
            expected_text="hey librarian what time is it",
        )
        for i in range(3)
    ]

    recorded: list[tuple[float | None, int, int | None, np.ndarray | None]] = []
    real_mix = harness.mix_at_snr

    def spy_mix(speech: np.ndarray, noise: np.ndarray | None, **kwargs: Any) -> mix.MixResult:
        res = real_mix(speech, noise, **kwargs)
        noise_idx = next((idx for idx, n in enumerate(noise_clips) if n is noise), None)
        recorded.append((kwargs["snr_db"], kwargs["seed"], noise_idx, res.noise.copy() if noise is not None else None))
        return res

    monkeypatch.setattr(harness, "mix_at_snr", spy_mix)

    full = asyncio.run(harness.evaluate_conditions(utts, noise_clips, models, snrs=(None, 20.0, 10.0, 5.0, 0.0), seed=7))
    # Group non-clean calls by utterance index (3 utterances per SNR condition).
    by_snr: dict[float, list[tuple[int, int | None, np.ndarray | None]]] = {}
    for snr_db, item_seed, noise_idx, noise_wave in recorded:
        if snr_db is not None:
            by_snr.setdefault(snr_db, []).append((item_seed, noise_idx, noise_wave))

    for utt_idx in range(len(utts)):
        ref_seed, ref_idx, ref_noise = by_snr[20.0][utt_idx]
        assert ref_idx is not None and ref_noise is not None
        ref_unit = ref_noise / float(np.linalg.norm(ref_noise))
        for snr_db in (10.0, 5.0, 0.0):
            s, idx, wave = by_snr[snr_db][utt_idx]
            assert (s, idx) == (ref_seed, ref_idx)
            assert wave is not None
            unit = wave / float(np.linalg.norm(wave))
            assert np.allclose(unit, ref_unit, atol=1e-5)

    recorded.clear()
    solo = asyncio.run(harness.evaluate_conditions(utts, noise_clips, models, snrs=(0.0,), seed=7))
    assert solo.conditions[0] == full.conditions[4]
    assert [(s, i) for _, s, i, _ in recorded] == [(s, i) for s, i, _ in by_snr[0.0]]

    reversed_run = asyncio.run(harness.evaluate_conditions(utts, noise_clips, models, snrs=(0.0, 5.0, 10.0, 20.0, None), seed=7))
    assert reversed_run.conditions[3] == full.conditions[1]


def test_output_table_reports_clips_and_scaled_mixes() -> None:
    models = _fake_models(wake_threshold=0.35, vad_rms=1500.0)
    quiet = harness.CleanUtterance(
        id="utt_00001",
        samples=np.concatenate([_tone(0.15, amp=0.4), _tone(0.3, amp=0.15)]),
        expected_text="hey librarian one",
    )
    loud = harness.CleanUtterance(
        id="utt_00002",
        samples=np.concatenate([_tone(0.15, amp=0.95), _tone(0.3, amp=0.4)]),
        expected_text="hey librarian two",
    )
    res = asyncio.run(
        harness.evaluate_conditions([quiet, loud], [_noise(2.0, amp=0.2, seed=5)], models, snrs=(None, 20.0, 0.0), on_clip="scale")
    )
    assert [c.clips for c in res.conditions] == [2, 2, 2]
    assert res.conditions[0].scaled_mixes == 0
    assert res.conditions[2].scaled_mixes >= 1

    table_lines = [line for line in harness.format_markdown(res).splitlines() if line.startswith("| ")]
    headers = [cell.strip() for cell in table_lines[0].strip("|").split("|")]
    clips_col = headers.index("Clips")
    scaled_col = headers.index("Scaled")
    for cond, line in zip(res.conditions, table_lines[2:], strict=True):
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        assert cells[clips_col] == str(cond.clips)
        assert cells[scaled_col] == str(cond.scaled_mixes)


class _SlowFakeDetector:
    """Fake ``is_slow`` detector that answers end_of_turn=1.0 once silence reaches ``trigger_ms``."""

    name = "fake_slow"
    capabilities = frozenset({"end_of_turn"})
    needs_utterance = False
    is_slow = True

    def __init__(self, *, trigger_ms: int = 180, work_s: float = 0.002) -> None:
        self._trigger_ms = trigger_ms
        self._work_s = work_s

    def reset(self) -> None:
        return None

    def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal:
        del frame, utterance
        if self._work_s > 0:
            time.sleep(self._work_s)
        if is_speech or silence_ms < self._trigger_ms:
            return TurnSignal(end_of_turn=0.0, undecided=True)
        return TurnSignal(end_of_turn=1.0)


def _live_paced_end_silence_ms(mixed_pcm: bytes, *, trigger_ms: int) -> int:
    now = 0.0
    step_s = FRAME_MS / 1000.0
    gate = MicGate(_EnergySpotter(threshold=0.25), EnergyVad(rms=1500.0).is_speech, engaged=lambda: False, clock=lambda: now)
    seg = Segmenter(
        EnergyVad(rms=1500.0),
        hang_ms=600,
        min_ms=240,
        max_s=30.0,
        turn_detector_factory=lambda: _SlowFakeDetector(trigger_ms=trigger_ms, work_s=0.002),
    )
    worker_thread = seg._slow._thread if seg._slow is not None else None
    try:
        for frame_idx in range(len(mixed_pcm) // FRAME_BYTES):
            now = (frame_idx + 1) * step_s
            out = gate.push(mixed_pcm[frame_idx * FRAME_BYTES : (frame_idx + 1) * FRAME_BYTES])
            for gated_frame in out:
                utts = seg.push(gated_frame)
                if utts:
                    return seg.end_silence_ms[0]
                time.sleep(step_s)
        raise AssertionError("live-paced Segmenter never emitted an utterance")
    finally:
        seg.close()
        if worker_thread is not None:
            worker_thread.join(timeout=2.0)


def _slow_worker_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("turn-detector-")]


def test_slow_turn_detector_matches_live_paced_and_leaves_no_worker_threads() -> None:
    recorded_end_sil: list[int] = []

    class _SpySegmenter(Segmenter):
        def push(self, pcm: bytes) -> list[bytes]:
            utts = super().push(pcm)
            if utts:
                recorded_end_sil.extend(self.end_silence_ms)
            return utts

    models = harness.Models(
        spotter_factory=lambda: _EnergySpotter(threshold=0.25),
        vad_factory=lambda: EnergyVad(rms=1500.0),
        segmenter_factory=lambda vad: _SpySegmenter(
            vad,
            hang_ms=600,
            min_ms=240,
            max_s=30.0,
            turn_detector_factory=lambda: _SlowFakeDetector(trigger_ms=180, work_s=0.002),
        ),
    )

    body = np.concatenate([_tone(0.15, amp=0.45), _tone(0.5, amp=0.15)])
    lead = np.zeros(SAMPLE_RATE * harness.LEAD_PAD_MS // 1000, dtype=np.float32)
    tail = np.zeros(SAMPLE_RATE * harness.TAIL_PAD_MS // 1000, dtype=np.float32)
    clean = np.concatenate([lead, body, tail])
    true_end_ms = mix.active_end_ms(mix.speech_active_mask(clean))
    pcm = mix.float_to_pcm16(clean)

    live_sil = _live_paced_end_silence_ms(pcm, trigger_ms=180)
    assert live_sil == 210  # answered at 180 ms, polled on next 30 ms frame (not 600 ms hang)
    assert _slow_worker_threads() == []

    woke, cut, _, _ = harness._run_one_utterance(pcm, true_end_ms, models, early_tol_ms=150.0, late_tol_ms=300.0)
    assert (woke, cut) == (True, "on_time")
    assert recorded_end_sil == [live_sil]
    assert _slow_worker_threads() == []

    # Multiple conditions + a no-wake clip must also leave zero worker threads alive.
    utt = harness.CleanUtterance(id="utt_00001", samples=body, expected_text="hey librarian hi")
    quiet = harness.CleanUtterance(id="utt_00002", samples=_tone(0.5, amp=0.05), expected_text="hey librarian quiet")
    asyncio.run(harness.evaluate_conditions([utt, quiet], [_noise(3.0, amp=0.02)], models, snrs=(None, 20.0, 10.0, 5.0, 0.0)))
    assert _slow_worker_threads() == []


def test_load_models_wires_real_spotter_vad_and_segmenter_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    silero_path = tmp_path / "silero-vad" / "silero_vad.onnx"
    silero_path.parent.mkdir(parents=True)
    silero_path.write_bytes(b"fake-onnx")

    kws_calls: list[dict[str, Any]] = []
    vad_calls: list[dict[str, Any]] = []
    vad_inputs: list[np.ndarray] = []

    class _FakeKwsWake:
        def __init__(self, *, score: float, threshold: float, phrases: tuple[str, ...], model_dir: Path) -> None:
            self.heard = "LIBRARIAN"
            self.score = score
            self.threshold = threshold
            self.phrases = phrases
            self.model_dir = model_dir
            kws_calls.append({"score": score, "threshold": threshold, "phrases": phrases, "model_dir": model_dir})

        def feed(self, x: np.ndarray) -> bool:
            del x
            return False

        def reset(self) -> None:
            return None

    class _FakeStreamVad:
        def __init__(self, *, model: Path) -> None:
            self.model = model
            vad_calls.append({"model": model})

        def feed(self, samples: np.ndarray) -> bool:
            vad_inputs.append(samples)
            return float(np.sqrt(np.mean(samples * samples))) >= 0.1

    monkeypatch.setattr(sat_session, "KwsWake", _FakeKwsWake)
    monkeypatch.setattr(sat_session, "StreamVad", _FakeStreamVad)

    models = harness.load_models(
        models_dir=tmp_path,
        phrases=("librarian", "hey librarian"),
        wake_score=3.5,
        wake_threshold=0.25,
        hang_ms=900,
        min_ms=360,
        max_s=12.0,
    )

    expected_model_dir = tmp_path / "kws" / "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
    spotter = models.spotter_factory()
    assert isinstance(spotter, _FakeKwsWake)
    assert len(kws_calls) == 2  # probe + factory call
    assert kws_calls[1] == {
        "score": 3.5,
        "threshold": 0.25,
        "phrases": ("LIBRARIAN", "HEY LIBRARIAN", "LIBRARIANS"),
        "model_dir": expected_model_dir,
    }

    vad = models.vad_factory()
    assert isinstance(vad, sat_session.SileroFrames)
    assert vad_calls == [{"model": silero_path}]
    loud_frame = mix.float_to_pcm16(_tone(FRAME_MS / 1000.0, amp=0.5))
    silent_frame = bytes(FRAME_BYTES)
    assert vad.is_speech(loud_frame) is True
    assert vad.is_speech(silent_frame) is False
    assert np.max(np.abs(vad_inputs[0])) <= 1.0

    # Verify hang_ms=900, min_ms=360, and max_s=12.0 behaviorally on the real Segmenter.
    seg = models.segmenter_factory(vad)
    assert isinstance(seg, Segmenter)
    assert seg._vad is vad
    # Speech shorter than min_ms=360 (10 frames = 300 ms) is dropped after hang_ms=900 (30 frames).
    for _ in range(10):
        assert seg.push(loud_frame) == []
    for _ in range(30):
        assert seg.push(silent_frame) == []
    # Speech >= min_ms (14 frames = 420 ms) stays open at 870 ms silence (29 frames) and cuts on frame 30 (900 ms).
    for _ in range(14):
        assert seg.push(loud_frame) == []
    for _ in range(29):
        assert seg.push(silent_frame) == []
    emitted = seg.push(silent_frame)
    assert len(emitted) == 1
    assert seg.end_silence_ms == [900]
    # Continuous speech cuts at max_s=12.0 (400 frames).
    for _ in range(399):
        assert seg.push(loud_frame) == []
    assert len(seg.push(loud_frame)) == 1


def test_generate_synthesize_one_uses_shared_wyoming_client(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[WyomingSynthesizer] = []
    real_cls = WyomingSynthesizer

    def spy_cls(*args: Any, **kwargs: Any) -> WyomingSynthesizer:
        inst = real_cls(*args, **kwargs)
        created.append(inst)
        return inst

    monkeypatch.setattr(generate, "WyomingSynthesizer", spy_cls)

    # Stereo 22.05 kHz 16-bit audio should be accepted by generate, downmixed, and resampled to 16 kHz mono.
    t = np.arange(2205, dtype=np.float32) / 22050.0
    mono = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    stereo = np.stack([mono, mono], axis=1).reshape(-1)
    stereo_pcm = np.rint(stereo * np.float32(32767.0)).astype("<i2").tobytes()
    sent: list[Any] = []

    def respond_stereo(event: Any) -> list[Any]:
        if Synthesize.is_type(event.type):
            return [
                AudioStart(rate=22050, width=2, channels=2).event(),
                AudioChunk(rate=22050, width=2, channels=2, audio=stereo_pcm).event(),
                AudioStop().event(),
            ]
        return []

    audio = asyncio.run(
        generate.synthesize_one(
            "127.0.0.1",
            10200,
            "hey librarian hello",
            generate.VoiceChoice(voice="v1", speaker="s1", rate=1.1),
            client_factory=lambda _h, _p: _FakeWyomingClient(respond_stereo, sent),
        )
    )
    assert len(created) == 1
    assert audio.dtype == np.float32 and audio.ndim == 1
    assert abs(audio.size - 1600) <= 5
    synth = Synthesize.from_event(sent[0])
    assert synth.voice is not None and synth.voice.name == "v1" and synth.voice.speaker == "s1"
    assert synth.context == {"speaking_rate": 1.1}

    # Protocol/format error paths run through WyomingSynthesizer.
    bad_cases: list[tuple[list[Any], str]] = [
        ([AudioStop().event()], "AudioStart"),
        ([AudioStart(rate=24000, width=1, channels=1).event(), AudioStop().event()], "8-bit"),
        ([Error(text="boom").event()], "boom"),
    ]
    for replies, pattern in bad_cases:
        with pytest.raises(WyomingError, match=pattern):
            asyncio.run(
                generate.synthesize_one(
                    "127.0.0.1",
                    10200,
                    "hi",
                    generate.VoiceChoice(voice=None),
                    client_factory=lambda _h, _p, r=replies: _FakeWyomingClient(lambda _e: list(r), []),
                )
            )

    # EOFError is converted to WyomingError by WyomingSynthesizer.
    class _EofClient:
        async def __aenter__(self) -> _EofClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def write_event(self, event: Any) -> None:
            return None

        async def read_event(self) -> Any:
            raise EOFError("eof")

    with pytest.raises(WyomingError, match="EOFError"):
        asyncio.run(
            generate.synthesize_one(
                "127.0.0.1", 10200, "hi", generate.VoiceChoice(voice=None), client_factory=lambda _h, _p: _EofClient()
            )
        )

    # Direct WyomingSynthesizer checks: AudioStop before AudioStart is rejected, and default mode enforces format.
    with pytest.raises(WyomingError, match="AudioStart"):
        async def _stop_first() -> None:
            tts = WyomingSynthesizer(
                "127.0.0.1",
                10200,
                client_factory=lambda _h, _p: _FakeWyomingClient(lambda _e: [AudioStop().event()], []),
            )
            async for _ in tts.synthesize_pcm("hi"):
                pass

        asyncio.run(_stop_first())

    # Default WyomingSynthesizer still enforces exact sample_rate/mono/16-bit format.
    with pytest.raises(WyomingError, match="22050 Hz"):
        async def _consume() -> None:
            tts = WyomingSynthesizer(
                "127.0.0.1",
                10200,
                sample_rate=24000,
                client_factory=lambda _h, _p: _FakeWyomingClient(respond_stereo, []),
            )
            async for _ in tts.synthesize_pcm("hi"):
                pass

        asyncio.run(_consume())


class _BrokenDetector(_SlowFakeDetector):
    def push_frame(self, frame: bytes, *, is_speech: bool, silence_ms: int, utterance: bytes = b"") -> TurnSignal:
        raise RuntimeError("no model")


def test_a_detector_that_drops_out_stops_the_run() -> None:
    models = harness.Models(
        spotter_factory=lambda: _EnergySpotter(threshold=0.25),
        vad_factory=lambda: EnergyVad(rms=1500.0),
        segmenter_factory=lambda vad: Segmenter(vad, hang_ms=600, min_ms=240, max_s=30.0,
                                                turn_detector_factory=lambda: _BrokenDetector(trigger_ms=180, work_s=0.002)),
    )
    body = np.concatenate([_tone(0.15, amp=0.45), _tone(0.5, amp=0.15)])
    tail = np.zeros(SAMPLE_RATE * harness.TAIL_PAD_MS // 1000, dtype=np.float32)
    pcm = mix.float_to_pcm16(np.concatenate([body, tail]))
    with pytest.raises(harness.DetectorFailedError):
        harness._run_one_utterance(pcm, 650.0, models, early_tol_ms=150.0, late_tol_ms=300.0)


def test_a_detector_slower_than_the_live_limit_stops_the_run() -> None:
    models = harness.Models(
        spotter_factory=lambda: _EnergySpotter(threshold=0.25),
        vad_factory=lambda: EnergyVad(rms=1500.0),
        segmenter_factory=lambda vad: Segmenter(vad, hang_ms=600, min_ms=240, max_s=30.0,
                                                turn_detector_factory=lambda: _SlowFakeDetector(trigger_ms=180, work_s=1.2)),
    )
    body = np.concatenate([_tone(0.15, amp=0.45), _tone(0.5, amp=0.15)])
    tail = np.zeros(SAMPLE_RATE * harness.TAIL_PAD_MS // 1000, dtype=np.float32)
    pcm = mix.float_to_pcm16(np.concatenate([body, tail]))
    with pytest.raises(harness.DetectorFailedError):
        harness._run_one_utterance(pcm, 650.0, models, early_tol_ms=150.0, late_tol_ms=300.0)


# -- 9. Resampling overshoot scaling & TV noise mixing -------------------------------------------------------------


def test_generate_scales_minor_overshoot_and_rejects_over_five_percent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # 1.0003 overshoot scales down to 0.99 and writes cleanly.
    small = np.array([0.0, 1.0003, -0.5], dtype=np.float32)
    scaled_small = generate.scale_minor_overshoot(small)
    assert float(np.max(np.abs(scaled_small))) == pytest.approx(0.99, rel=1e-5)
    mix.write_wav_16k(tmp_path / "small.wav", scaled_small)

    # Just under 5% limit (1.049) also scales down to 0.99.
    under = np.array([0.0, -1.049, 0.2], dtype=np.float32)
    scaled_under = generate.scale_minor_overshoot(under)
    assert float(np.max(np.abs(scaled_under))) == pytest.approx(0.99, rel=1e-5)

    # Just past 5% limit (1.051) stays unscaled and raises ClippingError on write.
    over = np.array([0.0, 1.051, -0.2], dtype=np.float32)
    unchanged = generate.scale_minor_overshoot(over)
    assert float(np.max(np.abs(unchanged))) == pytest.approx(1.051, rel=1e-5)
    with pytest.raises(mix.ClippingError):
        mix.float_to_pcm16(unchanged)

    # End-to-end through _pcm_to_float_16k resampling path.
    import soxr

    monkeypatch.setattr(soxr, "resample", lambda _a, _sr_in, _sr_out: np.array([0.0, 1.0003, -0.3], dtype=np.float32))
    pcm = mix.float_to_pcm16(_tone(0.1, amp=0.5))
    out = generate._pcm_to_float_16k(pcm, rate=22050, width=2, channels=1)
    assert float(np.max(np.abs(out))) == pytest.approx(0.99, rel=1e-5)


def test_tv_mix_overlays_speech_6db_above_music_and_reports_noise_kind(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Orthogonal sine waves let us measure each component's exact RMS inside the mixed clip.
    speech_bg = _tone(2.0, amp=0.3, hz=400.0)
    music_bg = _tone(2.0, amp=0.4, hz=1000.0)
    tv = harness.mix_tv_clip(speech_bg, music_bg, seed=3)

    t = np.arange(tv.size, dtype=np.float64) / SAMPLE_RATE
    # Phase-independent quadrature magnitude (slice_noise starts at a random offset).
    sp_amp = float(np.hypot(np.mean(tv * np.sin(2.0 * np.pi * 400.0 * t)), np.mean(tv * np.cos(2.0 * np.pi * 400.0 * t))))
    mu_amp = float(np.hypot(np.mean(tv * np.sin(2.0 * np.pi * 1000.0 * t)), np.mean(tv * np.cos(2.0 * np.pi * 1000.0 * t))))
    diff_db = 20.0 * np.log10(sp_amp / mu_amp)
    assert diff_db == pytest.approx(6.0, abs=0.05)

    # CLI with --mix tv and labeled --noise-dir twice.
    clean_dir = tmp_path / "clean"
    sp_dir = tmp_path / "bg_speech"
    mu_dir = tmp_path / "bg_music"
    mix.write_wav_16k(clean_dir / "u1.wav", np.concatenate([_tone(0.15, amp=0.5), _tone(0.4, amp=0.2)]))
    (clean_dir / generate.MANIFEST_NAME).write_text(
        json.dumps({"file": "u1.wav", "text": "hey librarian hi"}) + "\n", encoding="utf-8"
    )
    mix.write_wav_16k(sp_dir / "sp.wav", speech_bg)
    mix.write_wav_16k(mu_dir / "mu.wav", music_bg)
    out_json = tmp_path / "tv.json"

    rc_tv = harness.main(
        [
            "--clean-dir", str(clean_dir),
            "--noise-dir", f"speech={sp_dir}",
            "--noise-dir", f"music={mu_dir}",
            "--mix", "tv",
            "--snr", "clean", "10",
            "--output-json", str(out_json),
        ],
        models=_fake_models(),
    )
    assert rc_tv == 0
    md_tv = capsys.readouterr().out
    data_tv = json.loads(out_json.read_text(encoding="utf-8"))
    assert "tv (speech +6 dB over music)" in md_tv
    assert data_tv["noise_kind"] == "tv (speech +6 dB over music)"
    assert str(sp_dir) not in md_tv and str(mu_dir) not in md_tv

    # Existing single-folder --noise-dir still works and names the noise kind.
    rc_single = harness.main(
        ["--clean-dir", str(clean_dir), "--noise-dir", str(sp_dir), "--snr", "clean"],
        models=_fake_models(),
    )
    assert rc_single == 0
    assert "Noise: single" in capsys.readouterr().out

    # Invalid combinations are rejected clearly.
    rc_bad = harness.main(
        ["--clean-dir", str(clean_dir), "--noise-dir", str(sp_dir), "--mix", "tv"],
        models=_fake_models(),
    )
    assert rc_bad == 1
    assert "--mix tv" in capsys.readouterr().err


# -- 10. --tail-s background tail and median late delay ------------------------------------------------------------


def test_tail_s_extends_background_and_reports_late_median_and_header(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_dir = tmp_path / "clean"
    noise_dir = tmp_path / "noise"
    utt_audio = np.concatenate([_tone(0.15, amp=0.5), _tone(0.4, amp=0.2)])
    mix.write_wav_16k(clean_dir / "u1.wav", utt_audio)
    (clean_dir / generate.MANIFEST_NAME).write_text(
        json.dumps({"file": "u1.wav", "text": "hey librarian hi"}) + "\n", encoding="utf-8"
    )
    mix.write_wav_16k(noise_dir / "n.wav", _noise(2.0, amp=0.05, seed=11))

    # Default --tail-s is 10; header names N explicitly.
    out_json = tmp_path / "tail.json"
    rc_default = harness.main(
        [
            "--clean-dir", str(clean_dir),
            "--noise-dir", str(noise_dir),
            "--snr", "clean",
            "--output-json", str(out_json),
        ],
        models=_fake_models(),
    )
    assert rc_default == 0
    md_default = capsys.readouterr().out
    assert "Not within 10 s" in md_default
    assert "On time" in md_default
    assert "Late" in md_default
    assert json.loads(out_json.read_text(encoding="utf-8"))["tail_s"] == 10.0

    # Custom --tail-s 5 with a VAD that stays active for 3.0 s after speech end (past old 2 s tail):
    # "late" (NOT "not within 5 s"); the person waits those 3.0 s and the 0.6 s of silence.
    class _LateVad:
        def __init__(self, hold_frames: int) -> None:
            self._energy = EnergyVad(rms=1500.0)
            self._started = False
            self._hold_left = hold_frames

        def is_speech(self, pcm: bytes) -> bool:
            if self._energy.is_speech(pcm):
                self._started = True
                return True
            if self._started and self._hold_left > 0:
                self._hold_left -= 1
                return True
            return False

    late_models = harness.Models(
        spotter_factory=lambda: _EnergySpotter(threshold=0.35),
        vad_factory=lambda: _LateVad(hold_frames=100),  # 100 * 30 ms = 3.0 s extra speech-like noise
        segmenter_factory=lambda vad: Segmenter(vad, hang_ms=600, min_ms=240, max_s=30.0),
    )

    res_late = asyncio.run(
        harness.evaluate_conditions(
            [harness.CleanUtterance(id="utt_00001", samples=utt_audio, expected_text="hey librarian hi")],
            [_noise(2.0, amp=0.05, seed=11)],
            late_models,
            snrs=(None,),
            tail_s=5.0,
        )
    )
    cond = res_late.conditions[0]
    assert cond.late_cuts == 1
    assert cond.never_cuts == 0
    assert cond.late_median_delay_s is not None
    assert cond.late_median_delay_s == pytest.approx(3.6, abs=0.1)
    md_late = harness.format_markdown(res_late)
    assert "Not within 5 s" in md_late
    assert f"{cond.late_median_delay_s:.2f} s" in md_late

    # With tail_s=2.0 and 3.0 s of extra noise, it cannot finish within 2 s -> "not within 2 s" = 1.
    res_short = asyncio.run(
        harness.evaluate_conditions(
            [harness.CleanUtterance(id="utt_00001", samples=utt_audio, expected_text="hey librarian hi")],
            [_noise(2.0, amp=0.05, seed=11)],
            late_models,
            snrs=(None,),
            tail_s=2.0,
        )
    )
    assert res_short.conditions[0].never_cuts == 1
    assert res_short.conditions[0].late_cuts == 0
    assert "Not within 2 s" in harness.format_markdown(res_short)

    # Invalid --tail-s is rejected clearly.
    rc_bad_tail = harness.main(
        ["--clean-dir", str(clean_dir), "--noise-dir", str(noise_dir), "--tail-s", "0"],
        models=_fake_models(),
    )
    assert rc_bad_tail == 1
    assert "--tail-s" in capsys.readouterr().err


# -- 11. SmartTurn v3 (optional Pipecat dep), min_volume, split, and sweep -----------------------------------------


class _FakeSmartTurnState:
    COMPLETE = "complete"
    INCOMPLETE = "incomplete"


class _FakeSmartTurnAnalyzer:
    """Fake Pipecat LocalSmartTurnAnalyzerV3 whose decision depends on audio history and pause count."""

    def __init__(self, *, complete_on_call: int = 1, max_silence_ms: int = 3000, fail: bool = False) -> None:
        self._complete_on_call = complete_on_call
        self._max_silence_ms = max_silence_ms
        self._fail = fail
        self.sample_rate: int | None = None
        self.calls = 0
        self.clears = 0
        self._silence_ms = 0
        self._saw_speech = False

    def set_sample_rate(self, sample_rate: int) -> None:
        self.sample_rate = sample_rate

    def append_audio(self, buffer: bytes, is_speech: bool) -> str:
        if self._fail:
            raise RuntimeError("boom")
        frame_ms = (len(buffer) // 2) * 1000 // SAMPLE_RATE
        if is_speech:
            self._saw_speech = True
            self._silence_ms = 0
            return _FakeSmartTurnState.INCOMPLETE
        if self._saw_speech:
            self._silence_ms += frame_ms
            if self._silence_ms >= self._max_silence_ms:
                return _FakeSmartTurnState.COMPLETE
        return _FakeSmartTurnState.INCOMPLETE

    def analyze_end_of_turn(self) -> tuple[str, dict[str, float]]:
        self.calls += 1
        state = _FakeSmartTurnState.COMPLETE if self.calls >= self._complete_on_call else _FakeSmartTurnState.INCOMPLETE
        return state, {"latency_ms": 1.0}

    def clear(self) -> None:
        self.clears += 1
        self.calls = 0
        self._silence_ms = 0
        self._saw_speech = False


def test_smart_turn_missing_optional_dep_gives_clear_message(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def block_pipecat(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pipecat" or name.startswith("pipecat."):
            raise ImportError("No module named 'pipecat'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_pipecat)
    with pytest.raises(harness.ModelMissingError, match="pipecat-ai"):
        harness.load_smart_turn_analyzer(stop_secs=0.2)

    # Through CLI: exits 2 and reports the missing optional dependency clearly.
    silero_path = tmp_path / "models" / "silero-vad" / "silero_vad.onnx"
    silero_path.parent.mkdir(parents=True)
    silero_path.write_bytes(b"fake")
    clean_dir = tmp_path / "clean"
    noise_dir = tmp_path / "noise"
    mix.write_wav_16k(clean_dir / "u1.wav", np.concatenate([_tone(0.15, amp=0.5), _tone(0.4, amp=0.2)]))
    (clean_dir / generate.MANIFEST_NAME).write_text(json.dumps({"file": "u1.wav", "text": "hey librarian hi"}) + "\n", encoding="utf-8")
    mix.write_wav_16k(noise_dir / "n.wav", _noise(2.0, amp=0.05))
    monkeypatch.setattr(sat_session, "KwsWake", lambda **_kw: _EnergySpotter())
    monkeypatch.setattr(sat_session, "StreamVad", lambda **_kw: object())

    rc = harness.main(
        ["--clean-dir", str(clean_dir), "--noise-dir", str(noise_dir), "--models-dir", str(tmp_path / "models"), "--turn-detector", "smart_turn"]
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "pipecat-ai" in err
    assert "BSD-2-Clause" in err
    assert "no downloads" in err.lower()


def test_smart_turn_stop_secs_hold_and_validation() -> None:
    for bad_stop in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="--stop-secs"):
            harness._validate_smart_turn_options(bad_stop, 0.0)
    for bad_vol in (-0.01, 1.01, float("nan"), float("inf"), False):
        with pytest.raises(ValueError, match="--min-volume"):
            harness._validate_smart_turn_options(0.2, bad_vol)

    def make_models(stop_secs: float, *, complete_on_call: int = 1, max_silence_ms: int = 3000, fail: bool = False) -> harness.Models:
        return harness.Models(
            spotter_factory=lambda: _EnergySpotter(threshold=0.35),
            vad_factory=lambda: EnergyVad(rms=1500.0),
            segmenter_factory=lambda vad: Segmenter(
                vad,
                hang_ms=max(600, round(stop_secs * 1000.0)),
                min_ms=240,
                max_s=30.0,
                turn_detector_factory=lambda: harness.SmartTurnDetector(
                    _FakeSmartTurnAnalyzer(complete_on_call=complete_on_call, max_silence_ms=max_silence_ms, fail=fail),
                    complete_state=_FakeSmartTurnState.COMPLETE,
                    stop_secs=stop_secs,
                ),
            ),
        )

    lead = np.zeros(SAMPLE_RATE * harness.LEAD_PAD_MS // 1000, dtype=np.float32)
    tail = np.zeros(SAMPLE_RATE * 5, dtype=np.float32)
    # Internal 650 ms pause: stop_secs=0.2 cuts early; stop_secs=0.8 holds and finishes on time.
    paused = np.concatenate([_tone(0.15, amp=0.6), _tone(0.3, amp=0.2), np.zeros(int(SAMPLE_RATE * 0.65), dtype=np.float32), _tone(0.4, amp=0.2)])
    clean_paused = np.concatenate([lead, paused, tail])
    end_paused = mix.active_end_ms(mix.speech_active_mask(clean_paused))
    pcm_paused = mix.float_to_pcm16(clean_paused)

    assert harness._run_one_utterance(pcm_paused, end_paused, make_models(0.2), early_tol_ms=150.0, late_tol_ms=300.0)[:2] == (True, "early")
    assert harness._run_one_utterance(pcm_paused, end_paused, make_models(0.8), early_tol_ms=150.0, late_tol_ms=300.0)[:2] == (True, "on_time")

    # Analyzer returning INCOMPLETE holds past hang_ms=600 until append_audio hits max_silence_ms (2400 ms).
    normal = np.concatenate([_tone(0.15, amp=0.6), _tone(0.5, amp=0.2)])
    clean_norm = np.concatenate([lead, normal, tail])
    end_norm = mix.active_end_ms(mix.speech_active_mask(clean_norm))
    pcm_norm = mix.float_to_pcm16(clean_norm)
    woke, cut, delay_s, _ = harness._run_one_utterance(
        pcm_norm, end_norm, make_models(0.2, complete_on_call=999, max_silence_ms=2400), early_tol_ms=150.0, late_tol_ms=300.0
    )
    assert (woke, cut) == (True, "late")  # the person has waited 2.4 s, whatever the detector was waiting for
    assert delay_s == pytest.approx(2.4, abs=0.1)
    _, cut, delay_s, _ = harness._run_one_utterance(
        pcm_norm, end_norm, make_models(0.2, complete_on_call=2, max_silence_ms=9000), early_tol_ms=150.0, late_tol_ms=300.0
    )
    assert cut == "on_time" and delay_s == pytest.approx(0.45, abs=0.1)  # asked at 0.2 s, and once more 0.25 s later

    # Broken analyzer fails fast with DetectorFailedError instead of silently falling back to silence.
    with pytest.raises(harness.DetectorFailedError):
        harness._run_one_utterance(pcm_norm, end_norm, make_models(0.2, fail=True), early_tol_ms=150.0, late_tol_ms=300.0)
    assert _slow_worker_threads() == []


def test_min_volume_vad_filters_just_under_and_passes_above_limit() -> None:
    class _AlwaysSpeech:
        def is_speech(self, frame: bytes) -> bool:
            del frame
            return True

    gated = harness._MinVolumeVad(_AlwaysSpeech(), 0.1)
    # Sine wave RMS = amp / sqrt(2): amp=0.139 -> rms~0.098 (< 0.1); amp=0.143 -> rms~0.101 (>= 0.1).
    assert gated.is_speech(mix.float_to_pcm16(_tone(0.03, amp=0.139))) is False
    assert gated.is_speech(mix.float_to_pcm16(_tone(0.03, amp=0.143))) is True


def test_the_loudness_floor_holds_for_every_detector(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _AlwaysSpeech:
        def is_speech(self, frame: bytes) -> bool:
            del frame
            return True

    monkeypatch.setattr(harness, "silero_model", lambda _cfg: tmp_path / "vad.onnx")
    monkeypatch.setattr(harness, "build_spotter", lambda _cfg: object())
    monkeypatch.setattr(harness, "build_segmenter_factory", lambda *_a, **_k: lambda vad, **kw: Segmenter(vad, **kw))
    quiet, loud = (mix.float_to_pcm16(_tone(FRAME_MS / 1000.0, amp=a)) for a in (0.005, 0.5))

    class _NeverDone:
        def append_audio(self, _frame: bytes, *, is_speech: bool) -> str:
            del is_speech
            return "incomplete"

        def analyze_end_of_turn(self) -> str:
            return "incomplete"

        def clear(self) -> None:
            return None

    for detector in ("silence", "voxturn", "smart_turn"):
        for floor, ends in ((0.0, 0), (0.01, 1)):
            models = harness.load_models(
                models_dir=tmp_path, phrases=("okay say so",), wake_score=1.0, wake_threshold=0.2, turn_detector=detector,
                min_volume=floor, voxturn_model_dir=tmp_path, smart_turn_factory=lambda: (_NeverDone(), "complete"),
            )
            seg = models.segmenter_factory(_AlwaysSpeech())
            cuts = [c for f in (*[loud] * 20, *[quiet] * 200) for c in seg.push(f)]
            assert len(cuts) == ends, (detector, floor)


def test_late_is_what_the_person_waits_and_not_what_the_detector_waited() -> None:
    kw: dict[str, float] = {"early_tol_ms": 150.0, "late_tol_ms": 300.0}
    # The last speech was heard 500 ms too late. After 0.24 s of silence that is a wait of 740 ms, after 0.6 s one of 1100 ms.
    assert harness.classify_turn_cut(5500.0, 5000.0, waited_ms=740.0, **kw) == "on_time"
    assert harness.classify_turn_cut(5500.0, 5000.0, waited_ms=1100.0, **kw) == "late"
    assert harness.classify_turn_cut(5000.0, 5000.0, waited_ms=900.0, **kw) == "on_time"
    assert harness.classify_turn_cut(5000.0, 5000.0, waited_ms=901.0, **kw) == "late"
    assert harness.classify_turn_cut(4800.0, 5000.0, waited_ms=100.0, **kw) == "early"


def test_the_sweep_chooses_on_one_half_and_reports_on_the_other(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[set[str]] = []

    def point(utts: Any, *_a: Any, **_k: Any) -> Any:
        seen.append({u.id for u in utts})
        return {(None, u.id): ("on_time", 0.5) for u in utts}, len(utts)

    monkeypatch.setattr(harness, "_eval_sweep_point", point)
    utts = [harness.CleanUtterance(id=f"u{i}", samples=_tone(0.1, amp=0.1), expected_text="x") for i in range(6)]
    harness.run_smart_turn_sweep(utts, [_noise(1.0, amp=0.1, seed=1)], lambda _s, _v: _fake_models(), stop_secs_values=(0.2, 0.4), min_volume_values=(0.0,), snrs=(None,))
    assert seen[0] == seen[1] and len(seen) == 3
    assert not seen[0] & seen[2] and seen[0] | seen[2] == {u.id for u in utts}


def test_the_command_line_hands_on_its_settings_and_the_report_names_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    mix.write_wav_16k(tmp_path / "c" / "u1.wav", np.concatenate([_tone(0.15, amp=0.5), _tone(0.4, amp=0.2)]))
    (tmp_path / "c" / generate.MANIFEST_NAME).write_text(json.dumps({"file": "u1.wav", "text": "hey librarian hi"}) + "\n", encoding="utf-8")
    mix.write_wav_16k(tmp_path / "n" / "n.wav", _noise(2.0, amp=0.05, seed=3))
    got: dict[str, Any] = {}
    monkeypatch.setattr(harness, "load_models", lambda **kw: got.update(kw) or _fake_models())
    base = ["--clean-dir", str(tmp_path / "c"), "--noise-dir", str(tmp_path / "n"), "--snr", "clean", "--turn-detector", "smart_turn"]
    out = tmp_path / "r.json"
    assert harness.main([*base, "--stop-secs", "0.4", "--min-volume", "0.02", "--output-json", str(out)]) == 0
    assert (got["stop_secs"], got["min_volume"]) == (0.4, 0.02)
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert (rep["stop_secs"], rep["min_volume"]) == (0.4, 0.02)
    capsys.readouterr()
    assert harness.main([*base, "--sweep", "--min-volume", "0.02"]) == 1
    assert "--sweep-min-volume" in capsys.readouterr().err


def test_a_missing_smart_turn_model_file_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    for name, attrs in {
        "pipecat": {}, "pipecat.audio": {}, "pipecat.audio.turn": {}, "pipecat.audio.turn.smart_turn": {},
        "pipecat.audio.turn.base_turn_analyzer": {"EndOfTurnState": _FakeSmartTurnState},
        "pipecat.audio.turn.smart_turn.base_smart_turn": {"SmartTurnParams": lambda **kw: kw},
        "pipecat.audio.turn.smart_turn.local_smart_turn_v3": {"LocalSmartTurnAnalyzerV3": lambda **_kw: _FakeSmartTurnAnalyzer()},
    }.items():
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
    with pytest.raises(harness.ModelMissingError, match="nowhere.onnx"):
        harness.load_smart_turn_analyzer(stop_secs=0.2, model_path=tmp_path / "nowhere.onnx")


def test_split_utterances_is_disjoint_complete_and_deterministic() -> None:
    utts = [harness.CleanUtterance(id=f"utt_{i:05d}", samples=_tone(0.2, amp=0.2), expected_text="hey librarian hi") for i in range(1, 8)]
    c1, r1 = harness.split_utterances(utts, seed=42)
    c2, r2 = harness.split_utterances(utts, seed=42)
    c3, r3 = harness.split_utterances(utts, seed=99)

    assert [u.id for u in c1] == [u.id for u in c2]
    assert [u.id for u in r1] == [u.id for u in r2]
    assert {u.id for u in c1}.isdisjoint({u.id for u in r1})
    assert {u.id for u in c1} | {u.id for u in r1} == {u.id for u in utts}
    assert abs(len(c1) - len(r1)) <= 1
    assert ([u.id for u in c1], [u.id for u in r1]) != ([u.id for u in c3], [u.id for u in r3])

    with pytest.raises(ValueError, match="at least 2"):
        harness.split_utterances(utts[:1], seed=0)


def test_sweep_counts_pooled_median_honest_split_and_comparability(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 4 utterances: 2 have a 650 ms internal pause (favour stop_secs=0.8), 2 are normal.
    normal_body = np.concatenate([_tone(0.15, amp=0.6), _tone(0.4, amp=0.2)])
    paused_body = np.concatenate([_tone(0.15, amp=0.6), _tone(0.3, amp=0.2), np.zeros(int(SAMPLE_RATE * 0.65), dtype=np.float32), _tone(0.4, amp=0.2)])
    utts = [
        harness.CleanUtterance(id="utt_00001", samples=paused_body, expected_text="hey librarian one"),
        harness.CleanUtterance(id="utt_00002", samples=paused_body, expected_text="hey librarian two"),
        harness.CleanUtterance(id="utt_00003", samples=normal_body, expected_text="hey librarian three"),
        harness.CleanUtterance(id="utt_00004", samples=normal_body, expected_text="hey librarian four"),
    ]
    noise = [_noise(2.0, amp=0.02, seed=7)]
    calls: list[tuple[float, float]] = []

    def fake_factory(stop_secs: float, min_volume: float) -> harness.Models:
        calls.append((stop_secs, min_volume))
        return harness.Models(
            spotter_factory=lambda: _EnergySpotter(threshold=0.35),
            vad_factory=lambda: EnergyVad(rms=1500.0),
            segmenter_factory=lambda vad: Segmenter(
                vad,
                hang_ms=max(600, round(stop_secs * 1000.0)),
                min_ms=240,
                max_s=30.0,
                turn_detector_factory=lambda: harness.SmartTurnDetector(
                    _FakeSmartTurnAnalyzer(),
                    complete_state=_FakeSmartTurnState.COMPLETE,
                    stop_secs=stop_secs,
                ),
            ),
        )

    res = harness.run_smart_turn_sweep(
        utts, noise, fake_factory,
        stop_secs_values=(0.2, 0.8), min_volume_values=(0.0,), snrs=(None,), split_seed=3, tail_s=10.0,
    )
    # 2 choose configs + exactly 1 report call for the winner (never peeks at the losing config on report half).
    assert len(calls) == 3
    assert calls[2] == (res.chosen_stop_secs, res.chosen_min_volume)
    choose_rows = [r for r in res.rows if r.split == "choose"]
    report_rows = [r for r in res.rows if r.split == "report"]
    assert len(choose_rows) == 2 and len(report_rows) == 1
    assert all(r.comparable for r in choose_rows)
    assert res.chosen_stop_secs == 0.8
    assert report_rows[0].early_cuts == 0

    # Verify pooled median (not median of medians) and comparability flag when woken sets differ.
    outcomes_a = {(None, "utt_00001"): ("late", 0.5), (None, "utt_00002"): ("late", 0.5), (20.0, "utt_00001"): ("late", 3.0)}
    row_a = harness._build_sweep_row(0.2, 0.0, "choose", outcomes_a, 4, chosen=False, comparable=True)
    assert row_a.late_cuts == 3
    assert row_a.late_median_delay_s == pytest.approx(0.5)

    def diverging_factory(stop_secs: float, min_volume: float) -> harness.Models:
        thr = 0.35 if stop_secs == 0.2 else 0.99  # 0.8 hears zero wakes -> not comparable
        return harness.Models(
            spotter_factory=lambda t=thr: _EnergySpotter(threshold=t),
            vad_factory=lambda: EnergyVad(rms=1500.0),
            segmenter_factory=lambda vad: Segmenter(vad, hang_ms=600, min_ms=240, max_s=30.0),
        )

    div_res = harness.run_smart_turn_sweep(
        utts, noise, diverging_factory,
        stop_secs_values=(0.2, 0.8), min_volume_values=(0.0,), snrs=(None,), split_seed=3, tail_s=10.0,
    )
    div_choose = [r for r in div_res.rows if r.split == "choose"]
    assert all(not r.comparable for r in div_choose)
    assert div_res.common_woken_choose == 0

    # CLI --sweep prints one Markdown table and rejects non-smart_turn detectors.
    clean_dir = tmp_path / "clean"
    noise_dir = tmp_path / "noise"
    manifest_lines = []
    for idx, u in enumerate(utts, start=1):
        fname = f"u{idx}.wav"
        mix.write_wav_16k(clean_dir / fname, u.samples)
        manifest_lines.append(json.dumps({"file": fname, "text": u.expected_text}))
    (clean_dir / generate.MANIFEST_NAME).write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    mix.write_wav_16k(noise_dir / "n.wav", noise[0])
    out_json = tmp_path / "sweep.json"

    rc = harness.main(
        [
            "--clean-dir", str(clean_dir), "--noise-dir", str(noise_dir),
            "--turn-detector", "smart_turn", "--sweep",
            "--sweep-stop-secs", "0.2", "0.8", "--sweep-min-volume", "0.0",
            "--snr", "clean", "--split-seed", "3", "--output-json", str(out_json),
        ],
        sweep_models_factory=fake_factory,
    )
    assert rc == 0
    md = capsys.readouterr().out
    for col in ("Setting", "Split", "Early", "On time", "Late (median wait after the last word)", "Not within 10 s", "Wakes heard", "Comparable"):
        assert col in md
    assert "held-out" in md
    assert json.loads(out_json.read_text(encoding="utf-8"))["chosen_stop_secs"] == 0.8

    rc_bad = harness.main(
        ["--clean-dir", str(clean_dir), "--noise-dir", str(noise_dir), "--turn-detector", "silence", "--sweep"],
        sweep_models_factory=fake_factory,
    )
    assert rc_bad == 1
    assert "--sweep" in capsys.readouterr().err


def test_smart_turn_understands_an_analyzer_that_answers_with_a_coroutine() -> None:
    """Pipecat 1.19 does; taken as it is, a coroutine never equals COMPLETE and every request would look unfinished."""
    class Later(_FakeSmartTurnAnalyzer):
        async def analyze_end_of_turn(self) -> tuple[str, dict[str, float]]:  # type: ignore[override]
            return _FakeSmartTurnState.COMPLETE, {}

    async def inside_a_running_loop() -> float:
        det = harness.SmartTurnDetector(Later(), complete_state=_FakeSmartTurnState.COMPLETE, stop_secs=0.2)
        frame = b"\x00\x00" * 480
        det.push_frame(frame, is_speech=True, silence_ms=0)
        return det.push_frame(frame, is_speech=False, silence_ms=210).end_of_turn

    assert asyncio.run(inside_a_running_loop()) == 1.0
