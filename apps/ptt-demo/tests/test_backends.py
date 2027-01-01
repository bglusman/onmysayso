import base64
import io
import json

import numpy as np
import pytest

from ptt_demo.__main__ import parse
from ptt_demo.backends import (
    CLONE_REPOS,
    NARRATION_STYLE,
    TTS_SPECS,
    WARM_STYLE,
    fallback_name,
    hosted_tts_request,
    make_hosted_tts,
    make_tts,
    pcm16_chunks,
    precondition,
    resampled,
    tts_kwargs,
    tts_repo,
)


def test_kokoro_defaults_match_previous_house_voice() -> None:
    assert tts_kwargs("kokoro") == {"voice": "af_heart", "lang_code": "a", "speed": 1.0}


def test_qwen3_warm_style_maps_to_instruct_and_streams() -> None:
    kw = tts_kwargs("qwen3-tts-1.7b", voice="serena", style="warm")
    assert kw["voice"] == "serena" and kw["instruct"] == WARM_STYLE and kw["stream"] is True


def test_qwen3_free_text_style_passes_through() -> None:
    assert tts_kwargs("qwen3-tts-1.7b", style="whisper softly")["instruct"] == "whisper softly"


def test_style_none_adds_no_instruct() -> None:
    assert "instruct" not in tts_kwargs("qwen3-tts-1.7b", style="none")


def test_style_rejected_for_models_without_instruct() -> None:
    with pytest.raises(ValueError, match="Qwen3-TTS CustomVoice only"):
        tts_kwargs("chatterbox-turbo", style="warm")


def test_chatterbox_exaggeration_override() -> None:
    kw = tts_kwargs("chatterbox", exaggeration=0.8)
    assert kw["exaggeration"] == 0.8 and "voice" not in kw


def test_exaggeration_rejected_elsewhere() -> None:
    with pytest.raises(ValueError, match="only for chatterbox"):
        tts_kwargs("chatterbox-turbo", exaggeration=0.5)


def test_unknown_tts_rejected() -> None:
    with pytest.raises(ValueError, match="unknown tts"):
        tts_kwargs("nope")


def test_cli_choices_cover_every_user_facing_spec_but_not_kokoro() -> None:
    for name in TTS_SPECS:
        if name != "kokoro":
            assert parse(["--tts", name]).tts == name
    with pytest.raises(SystemExit):
        parse(["--tts", "kokoro"])
    a = parse(["--tts", "qwen3-tts-1.7b", "--voice", "aiden", "--tts-style", "warm"])
    assert (a.voice, a.tts_style) == ("aiden", "warm")


def test_pcm16_chunks_carries_split_sample() -> None:
    raw = np.array([0, 16384, -32768], dtype="<i2").tobytes()
    out = np.concatenate(list(pcm16_chunks(iter([raw[:3], raw[3:]]))))
    assert out.tolist() == [0.0, 0.5, -1.0]


def test_elevenlabs_request_uses_stock_voice_and_pcm_stream() -> None:
    r = hosted_tts_request("elevenlabs", "hi", "adam", None, None, "k")
    assert "/pNInz6obpgDQGcFmaJgB/stream?output_format=pcm_24000" in r.full_url
    assert json.loads(r.data)["model_id"] == "eleven_flash_v2_5" and r.get_header("Xi-api-key") == "k"


def test_openai_request_defaults_to_narration_template() -> None:
    b = json.loads(hosted_tts_request("openai", "hi", None, None, None, "k").data)
    assert (b["voice"], b["response_format"], b["instructions"]) == ("cedar", "pcm", NARRATION_STYLE)


def test_openai_style_none_drops_instructions() -> None:
    assert "instructions" not in json.loads(hosted_tts_request("openai", "hi", "marin", "none", None, "k").data)


def test_gemini_request_sets_voice_and_audio_modality() -> None:
    b = json.loads(hosted_tts_request("gemini", "hi", "Puck", "warm", None, "k").data)
    assert b["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Puck"
    assert b["contents"][0]["parts"][0]["text"].endswith(": hi")


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_make_hosted_tts_streams_pcm(monkeypatch) -> None:
    monkeypatch.setenv("ELEVENLABS_API_KEY", "k")
    raw = np.zeros(6000, dtype="<i2").tobytes()
    sr, synth = make_hosted_tts("elevenlabs", opener=lambda req, timeout: _Resp(raw))
    chunks = list(synth("hi"))
    assert sr == 24000 and len(chunks) == 3 and sum(len(c) for c in chunks) == 6000


def test_make_hosted_tts_decodes_gemini_inline_audio(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    body = {"candidates": [{"content": {"parts": [{"inlineData": {
        "data": base64.b64encode(np.ones(4, dtype="<i2").tobytes()).decode()}}]}}]}
    _, synth = make_hosted_tts("gemini", opener=lambda req, timeout: _Resp(json.dumps(body).encode()))
    assert sum(len(c) for c in synth("hi")) == 4


def test_make_hosted_tts_needs_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY not set"):
        make_hosted_tts("openai")


# ----------------------------------------------------------------------------------- cloning, fallback

def test_reference_replaces_preset_voice_and_passes_transcript() -> None:
    kw = tts_kwargs("chatterbox-turbo", reference="/tmp/r.wav", reference_text="hello there")
    assert kw["ref_audio"] == "/tmp/r.wav" and kw["ref_text"] == "hello there" and "voice" not in kw


def test_qwen3_clone_uses_base_checkpoint_and_drops_default_voice() -> None:
    kw = tts_kwargs("qwen3-tts-1.7b", reference="/tmp/r.wav")
    assert "voice" not in kw and kw["stream"] is True
    assert tts_repo("qwen3-tts-1.7b", cloning=True) == CLONE_REPOS["qwen3-tts-1.7b"]
    assert "Base" in CLONE_REPOS["qwen3-tts-1.7b"] and "Base" in CLONE_REPOS["qwen3-tts"]
    assert tts_repo("qwen3-tts-1.7b", cloning=False).endswith("CustomVoice-6bit")


def test_qwen3_clone_rejects_instruct_style() -> None:
    with pytest.raises(ValueError, match="when cloning"):
        tts_kwargs("qwen3-tts-1.7b", style="warm", reference="/tmp/r.wav")


def test_voice_and_reference_together_rejected() -> None:
    with pytest.raises(ValueError, match="not both"):
        tts_kwargs("qwen3-tts-1.7b", voice="ryan", reference="/tmp/r.wav")


def test_hosted_tts_never_gets_a_reference_voice() -> None:
    with pytest.raises(ValueError, match="cloning is local only"):
        make_tts("elevenlabs", reference="/tmp/r.wav")


def test_ming_clone_needs_transcript() -> None:
    with pytest.raises(ValueError, match="exact transcript"):
        make_tts("ming", reference="/tmp/r.wav")


def test_emergency_voice_is_turbo_and_kokoro_only_behind_stock_turbo() -> None:
    assert fallback_name("qwen3-tts-1.7b") == "chatterbox-turbo"
    assert fallback_name("elevenlabs") == "chatterbox-turbo"
    assert fallback_name("chatterbox-turbo", cloning=True) == "chatterbox-turbo"
    assert fallback_name("chatterbox-turbo") == "kokoro"


def test_resampled_fallback_matches_primary_rate() -> None:
    sr, synth = resampled((24000, lambda t: iter([np.ones(2400, np.float32)] * 2)), 44100)
    out = np.concatenate(list(synth("x")))
    assert sr == 44100 and abs(len(out) - 8820) < 50


def test_chatterbox_reference_is_encoded_once_at_load() -> None:
    class Turbo:
        def prepare_conditionals(self, ref):
            self.ref = ref
    m = Turbo()
    kw = precondition("chatterbox-turbo", m, tts_kwargs("chatterbox-turbo", reference="/r.wav", reference_text="x"))
    assert m.ref == "/r.wav" and "ref_audio" not in kw and "ref_text" not in kw

    class Cb:
        sample_rate = 24000

        def prepare_conditionals(self, ref, sr, exaggeration):
            return ("conds", ref, sr, exaggeration)
    kw = precondition("chatterbox", Cb(), tts_kwargs("chatterbox", exaggeration=0.7, reference="/r.wav"))
    assert kw["conds"] == ("conds", "/r.wav", 24000, 0.7) and "ref_audio" not in kw
    assert precondition("qwen3-tts-1.7b", None, {"ref_audio": "/r.wav"}) == {"ref_audio": "/r.wav"}


def test_speaker_sink_write_before_start_raises_runtime_error(monkeypatch) -> None:
    import sys
    import types
    from ptt_demo.backends import SpeakerSink

    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace())
    sink = SpeakerSink()
    with pytest.raises(RuntimeError, match="not started"):
        sink.write(np.zeros(4, dtype=np.float32))
