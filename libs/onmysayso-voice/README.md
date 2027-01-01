# onmysayso-voice

The voice side: filtering STT output, STT backends, wake detection, the hands-free state machine, chunking
LLM text for streaming TTS, per-user voice profiles and built-in voice packs, voice fx, and emphasis cues and
scoring. Depends on onmysayso-providers (DuplexJev questions for turn end and emphasis).

## Public API
- `onmysayso_voice.stt_filter`: `SttFilter`, `FilterConfig`, `Utterance`, `Decision`, `speech_evidence`.
- `onmysayso_voice.stt`: `Backend`, `make_whisper()`, `make_qwen3_asr(repo)` (MLX; `pip install .[mlx]` / `.[mlx-audio]`).
- `onmysayso_voice.wake`: `match_wake`, `wake_exact`, `whisper_hint_prompt` (tolerant text matcher).
- `onmysayso_voice.wakeword`: `KwsWake` (sherpa-onnx KWS), `StreamVad`, `keyword_lines`.
- `onmysayso_voice.handsfree`: `HandsFree`, `RingBuffer`, `EndOfTurn`, `looks_unfinished` (pure).
- `onmysayso_voice.chunking`: `clause_chunks(tokens)`.
- `onmysayso_voice.voices`: `load_book(path)`, `load_pack(name)`, `VoiceProfile`, `VoiceBook`,
  `prepare_reference`, `DEFAULT_PACKS` (`voices/*/profile.toml`; reference audio stays local).
- `onmysayso_voice.fx`: `PRESETS`, `FxChain`, `apply_fx`.
- `onmysayso_voice.emphasis`: `EmphasisScorer`, `UserCalibration`, `score_words`, `organic_label`;
  `onmysayso_voice.emphasis_cues`: `word_feats`, `cue_z`, `zscores`, `norm`, `CUES`.

- `onmysayso_voice.speakerid`: `ProfileStore`, `Policy`, `decide` (fail-closed identity tier), `IdentityLedger` (STT-to-shim side channel),
  `SpeakerIdStep`, `livekit.from_participant`, `evaluation` (rates, calibration), `embedders.load_embedder`, `turn_check.WindowTurnChecker`. Wired into `ha-voice-shim`, `esphome-satellite`, `livekit-agent` and `core-py` (the STT-side `SpeakerIdStep` feeder for `ha-voice-shim` is not yet in a process);
  what it can and cannot do: `SECURITY.md`, measured rates in `apps/esphome-satellite/README.md`.
- `onmysayso_voice.transport`: the call-platform boundary (`Transport`, `Speaker`, `SpeakerStream`), the neutral `VoiceCore`
  (segment, speech to text, access, brain, speech, per speaker), `access_for` (a transport ceiling a voice can only lower),
  `MuteWhilePlaying` echo policy, and `transport.fake` for adapter tests. Adapters (LiveKit, Matrix, Discord) live in apps.

## Standalone
```
git clone --filter=blob:none --sparse https://github.com/bglusman/onmysayso.git && cd onmysayso
git sparse-checkout set libs/onmysayso-voice libs/onmysayso-providers
uv run --package onmysayso-voice pytest libs/onmysayso-voice/tests
```

From a full checkout: `./scripts/check --lib onmysayso-voice`.
