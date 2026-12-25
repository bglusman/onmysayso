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
