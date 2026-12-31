import numpy as np
import pytest

from onmysayso_voice.stt_filter import FilterConfig, SttFilter, Utterance, speech_evidence

SR = 16000


def tone(seconds: float, dbfs: float) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    x = np.sin(2 * np.pi * 220 * t)
    return (x / np.sqrt(np.mean(x ** 2)) * 10 ** (dbfs / 20)).astype(np.float32)


@pytest.fixture
def filt() -> SttFilter:
    return SttFilter(FilterConfig(
        known_phrases={"whisper": ["thank you", "thanks for watching"], "*": ["mmhmm", "yeah"]}))


def test_silence_has_no_speech_evidence():
    assert speech_evidence(np.zeros(SR, np.float32), SR) == "none"


def test_loud_sustained_signal_is_strong_evidence():
    assert speech_evidence(tone(1.0, -20), SR) == "strong"


def test_quiet_signal_is_weak_evidence():
    assert speech_evidence(tone(1.0, -42), SR) == "weak"


def test_drops_any_text_when_clip_has_no_speech(filt):
    d = filt.decide(Utterance("Turn on the lights", backend="qwen3", audio=np.zeros(SR, np.float32), sr=SR))
    assert not d.keep
    assert d.reason == "no_speech_energy"


def test_keeps_normal_command_with_strong_evidence(filt):
    d = filt.decide(Utterance("Turn on the lights", backend="qwen3", audio=tone(1.5, -20), sr=SR))
    assert d.keep
    assert d.reason == "ok"


def test_empty_transcript_is_dropped_with_reason(filt):
    d = filt.decide(Utterance("  ", backend="qwen3", audio=tone(1.0, -20), sr=SR))
    assert (d.keep, d.reason) == (False, "empty")


def test_backend_no_speech_prob_drops(filt):
    d = filt.decide(Utterance("Hello there", backend="whisper", audio=tone(1.0, -20), sr=SR, no_speech_prob=0.9))
    assert (d.keep, d.reason) == (False, "backend_no_speech_prob")


def test_low_confidence_drops(filt):
    d = filt.decide(Utterance("Hello there", backend="whisper", audio=tone(1.0, -20), sr=SR, avg_logprob=-1.5))
    assert (d.keep, d.reason) == (False, "backend_low_confidence")


def test_known_phrase_dropped_only_with_weak_evidence(filt):
    weak = filt.decide(Utterance("Thank you.", backend="whisper", audio=tone(1.0, -42), sr=SR))
    strong = filt.decide(Utterance("Thank you.", backend="whisper", audio=tone(1.0, -20), sr=SR))
    assert (weak.keep, weak.reason) == (False, "known_phrase_weak_speech")
    assert strong.keep


def test_known_phrase_list_is_per_backend(filt):
    d = filt.decide(Utterance("Thank you.", backend="parakeet", audio=tone(1.0, -42), sr=SR))
    assert d.keep  # "thank you" is only listed for whisper


def test_wildcard_phrases_apply_to_every_backend(filt):
    d = filt.decide(Utterance("Mmhmm.", backend="parakeet", audio=tone(1.0, -42), sr=SR))
    assert (d.keep, d.reason) == (False, "known_phrase_weak_speech")


def test_phrase_must_be_whole_utterance(filt):
    d = filt.decide(Utterance("Thank you, turn it off", backend="whisper", audio=tone(1.0, -42), sr=SR))
    assert d.keep


def test_yes_no_context_exempts_short_affirmative(filt):
    d = filt.decide(Utterance("Yeah.", backend="parakeet", audio=tone(0.5, -42), sr=SR, expecting_yes_no=True))
    assert (d.keep, d.reason) == (True, "yes_no_context_exempt")


def test_yes_no_context_does_not_rescue_silence(filt):
    d = filt.decide(Utterance("Yeah.", backend="parakeet", audio=np.zeros(SR, np.float32), sr=SR,
                              expecting_yes_no=True))
    assert not d.keep


def test_without_audio_backend_signals_decide(filt):
    d = filt.decide(Utterance("Thank you.", backend="whisper", no_speech_prob=0.5))
    assert (d.keep, d.reason) == (False, "known_phrase_weak_speech")


def test_every_drop_is_logged_without_its_words(filt, caplog):
    with caplog.at_level("INFO", logger="onmysayso_voice.stt_filter"):
        filt.decide(Utterance("private words", backend="b", audio=np.zeros(SR, np.float32), sr=SR))
    assert "no_speech_energy" in caplog.text and "private" not in caplog.text


# ---------------------------------------------------------------- review fixes

@pytest.mark.parametrize("text", ["5", "10", "72", "3.5", "2026"])
def test_numeric_reply_is_not_empty(filt, text):
    d = filt.decide(Utterance(text, backend="qwen3", vad_speech_s=0.5))
    assert (d.keep, d.reason) == (True, "ok")


def test_default_config_copies_phrase_lists():
    FilterConfig().known_phrases["whisper"].append("leak")
    assert "leak" not in FilterConfig().known_phrases["whisper"]


def test_backend_match_is_case_insensitive(filt):
    d = filt.decide(Utterance("Thank you.", backend="Whisper-large-v3-turbo", vad_speech_s=0.1))
    assert (d.keep, d.reason) == (False, "known_phrase_weak_speech")


def test_vad_below_weak_min_is_no_speech(filt):
    d = filt.decide(Utterance("Hello", backend="qwen3", vad_speech_s=0.001))
    assert (d.keep, d.reason) == (False, "no_speech_energy")


def test_int16_pcm_is_normalized_by_dtype_max():
    quiet = np.full(SR, 10, dtype=np.int16)  # about -70 dBFS
    loud = (tone(1.0, -20) * 32767).astype(np.int16)
    assert speech_evidence(quiet, SR) == "none"
    assert speech_evidence(loud, SR) == "strong"


def test_weak_backend_signal_counts_with_strong_energy_when_enabled():
    cfg = FilterConfig(known_phrases={"whisper": ["thank you"]}, backend_weak_overrides_strong=True)
    d = SttFilter(cfg).decide(Utterance("Thank you.", backend="whisper", vad_speech_s=0.5, no_speech_prob=0.55))
    assert (d.keep, d.reason) == (False, "known_phrase_weak_speech")


def test_weak_backend_signal_ignored_with_strong_energy_by_default(filt):
    d = filt.decide(Utterance("Thank you.", backend="whisper", vad_speech_s=0.5, no_speech_prob=0.55))
    assert d.keep


def test_low_logprob_marks_known_phrase_weak_without_audio(filt):
    d = filt.decide(Utterance("Thank you.", backend="whisper", avg_logprob=-0.7))
    assert (d.keep, d.reason) == (False, "known_phrase_weak_speech")


def test_logprob_above_weak_keeps_known_phrase_without_audio(filt):
    d = filt.decide(Utterance("Thank you.", backend="whisper", avg_logprob=-0.3))
    assert d.keep


def test_empty_audio_is_none_without_warnings():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert speech_evidence(np.array([], dtype=np.float32), SR) == "none"


# ---------------------------------------------------------------- review fixes

def test_short_loud_click_is_not_strong():
    assert speech_evidence(tone(0.09, -20), SR) == "weak"


def test_single_quiet_frame_is_not_weak():
    assert speech_evidence(tone(0.03, -42), SR) == "none"


def test_yes_no_context_does_not_exempt_other_known_phrases(filt):
    d = filt.decide(Utterance("Thank you.", backend="whisper", audio=tone(0.5, -42), sr=SR,
                              expecting_yes_no=True))
    assert (d.keep, d.reason) == (False, "known_phrase_weak_speech")


def test_hyphenated_known_phrase_is_normalized():
    f = SttFilter(FilterConfig(known_phrases={"*": ["mm hmm"]}))
    d = f.decide(Utterance("Mm-hmm.", backend="whisper", audio=tone(0.5, -42), sr=SR))
    assert not d.keep


def test_no_speech_prob_at_drop_threshold_drops(filt):
    d = filt.decide(Utterance("Turn on the lights", backend="whisper", audio=tone(1.0, -20), sr=SR,
                              no_speech_prob=0.6))
    assert (d.keep, d.reason) == (False, "backend_no_speech_prob")


def test_curly_apostrophe_known_phrase_is_dropped():
    d = SttFilter().decide(Utterance("I’m.", backend="qwen3", audio=tone(0.5, -42), sr=SR))
    assert (d.keep, d.reason) == (False, "known_phrase_weak_speech")


def test_stereo_audio_is_downmixed_not_doubled():
    loud = tone(0.09, -20)
    assert speech_evidence(np.stack([loud, loud], axis=1), SR) == "weak"
    assert speech_evidence(np.stack([tone(1.0, -20)] * 2, axis=1), SR) == "strong"


def test_more_than_two_dims_is_rejected():
    with pytest.raises(ValueError, match="1-D or 2-D"):
        speech_evidence(np.zeros((10, 2, 2), np.float32), SR)


def test_unsigned_pcm_silence_is_centred():
    assert speech_evidence(np.full(SR, 128, dtype=np.uint8), SR) == "none"
    loud = (tone(1.0, -20) * 127 + 128).astype(np.uint8)
    assert speech_evidence(loud, SR) == "strong"


# ---------------------------------------------------------------- hint-list hallucination filter

HINTS = ("Nori", "Bramble", "Kitchen", "Bramblewood", "Quokka Club", "Pumpernickel")
FULL_LIST = "Nori, Bramble, Kitchen, Bramblewood, Quokka Club, Pumpernickel."


def _noise(seconds: float, dbfs: float, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(int(seconds * SR))
    return (x / np.sqrt(np.mean(x ** 2)) * 10 ** (dbfs / 20)).astype(np.float32)


def _pcm(x: np.ndarray) -> bytes:
    return np.clip(x * 32767.0, -32768, 32767).astype("<i2").tobytes()


def test_hint_list_dropped_on_silence_hum_and_noise(filt):
    silence = np.zeros(SR * 2, np.float32)
    quiet_hum = tone(2.0, -42)
    loud_hum = tone(2.0, -20)
    quiet_noise = _noise(2.0, -42)
    loud_noise = _noise(2.0, -20)

    # Silence drops even a single listed word.
    assert (filt.decide(Utterance("Nori.", "whisper", audio=silence, sr=SR, hint_words=HINTS)).keep,
            filt.decide(Utterance("Nori.", "whisper", audio=silence, sr=SR, hint_words=HINTS)).reason) == (False, "no_speech_energy")

    # Quiet hum or quiet noise drops a single listed word and the full list.
    for clip in (quiet_hum, quiet_noise):
        d_one = filt.decide(Utterance("Pumpernickel.", "whisper", audio=clip, sr=SR, hint_words=HINTS))
        assert (d_one.keep, d_one.reason) == (False, "hint_only_weak_speech")
        d_all = filt.decide(Utterance(FULL_LIST, "whisper", audio=clip, sr=SR, hint_words=HINTS))
        assert not d_all.keep

    # Loud hum or loud noise drops the dumped whole list and repeated list.
    for clip in (loud_hum, loud_noise):
        d_echo = filt.decide(Utterance(FULL_LIST, "whisper", audio=clip, sr=SR, hint_words=HINTS))
        assert (d_echo.keep, d_echo.reason) == (False, "hint_list_echo")
        d_rep = filt.decide(Utterance("Nori, Bramble, Nori, Bramble, Nori, Bramble.", "whisper", audio=clip, sr=SR, hint_words=HINTS))
        assert (d_rep.keep, d_rep.reason) == (False, "hint_list_repeat")
        d_rep_one = filt.decide(Utterance("Pumpernickel, Pumpernickel, Pumpernickel.", "whisper", audio=clip, sr=SR, hint_words=HINTS))
        assert (d_rep_one.keep, d_rep_one.reason) == (False, "hint_list_repeat")

    # Whole list followed by a known hallucination phrase still drops.
    d_tail = filt.decide(Utterance(f"{FULL_LIST} Thank you.", "whisper", audio=loud_noise, sr=SR, hint_words=HINTS))
    assert (d_tail.keep, d_tail.reason) == (False, "hint_list_echo")

    # Repeated list inside a longer utterance still drops.
    d_mid = filt.decide(Utterance("Nori, Bramble, Nori, Bramble. Okay.", "whisper", audio=loud_noise, sr=SR, hint_words=HINTS))
    assert (d_mid.keep, d_mid.reason) == (False, "hint_list_repeat")


def test_clear_single_listed_name_and_real_sentences_are_kept(filt):
    clear = tone(1.0, -20)
    assert filt.decide(Utterance("Nori.", "whisper", audio=clear, sr=SR, hint_words=HINTS)).keep
    assert filt.decide(Utterance("Pumpernickel.", "whisper", audio=clear, sr=SR, hint_words=HINTS)).keep
    assert filt.decide(Utterance("Quokka Club.", "whisper", audio=clear, sr=SR, hint_words=HINTS)).keep
    # Single-word hint list still keeps that word on clear speech.
    assert filt.decide(Utterance("Nori.", "whisper", audio=clear, sr=SR, hint_words=("Nori",))).keep
    # Real sentence using listed words is kept even with weak audio.
    assert filt.decide(Utterance("Feed Pumpernickel in the kitchen.", "whisper", audio=tone(1.0, -42), sr=SR, hint_words=HINTS)).keep


def test_careful_transcriber_reads_inner_hints_and_never_logs_them(caplog):
    import asyncio

    from onmysayso_voice.transport.careful_stt import CarefulTranscriber

    class FakeInner:
        def __init__(self, text: str, hints: tuple[str, ...]) -> None:
            self._text = text
            self.hints = hints

        async def transcribe(self, _pcm: bytes) -> str:
            return self._text

    loud = _pcm(tone(1.5, -20))
    quiet = _pcm(tone(1.5, -42))

    async def run() -> None:
        ct_echo = CarefulTranscriber(FakeInner(FULL_LIST, HINTS))
        assert await ct_echo.transcribe(loud) == ""

        ct_weak = CarefulTranscriber(FakeInner("Pumpernickel.", HINTS))
        assert await ct_weak.transcribe(quiet) == ""
        assert await ct_weak.transcribe(loud) == "Pumpernickel."

        # Clearing inner.hints disables hint-list filtering for subsequent turns.
        inner = FakeInner(FULL_LIST, HINTS)
        ct_clear = CarefulTranscriber(inner)
        assert await ct_clear.transcribe(loud) == ""
        inner.hints = ()
        assert await ct_clear.transcribe(loud) == FULL_LIST

    with caplog.at_level("INFO"):
        asyncio.run(run())

    for word in HINTS:
        assert word not in caplog.text
