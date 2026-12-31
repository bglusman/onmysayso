# Speech round-trip game evaluation

This runner exercises the Python core through the Matrix agent's CoreBrain and VoiceCore with real Wyoming speech synthesis and recognition. A local model plays the simulated human and the core plays Librarian. Assistant speech is synthesized and transcribed again before the next simulated question. Matrix transport is in memory and Home Assistant is a fixture. This does not verify a live Matrix call, speaker recognition, or physical audio hardware.

Run `uv run python -m evals.voice_games.run --help` for options. Supply a private site TOML with local STT and TTS endpoints and a loopback model URL. A model credential may be supplied by environment variable name. Put reports outside Git with `--output`.

Optional `--owner-audio-root` and `--owner-roster` select a microphone segment of the one person who agreed to it. The roster must contain exactly one person and map their Matrix accounts. Audio and its transcript stay in memory and are omitted from the report. Only use recordings with the speaker's permission. No recording is copied into the repository.

Reports distinguish speech-path completion from game quality. Review the recognized input, generated question, core response and recognized assistant audio for synthetic turns. A completed run can still contain faults or recognition errors. The earlier household runner uses transcript-backed synthetic audio and stub synthesis, so its results do not establish speech quality.

For an explicitly consented, single-adult diagnostic call, the voice agent can capture both sides with `ONMYSAYSO_RAW_AUDIO_DIR` set to a private directory and `ONMYSAYSO_RAW_AUDIO_ACCOUNT` set to that adult's authenticated account. Capture stops when another account or a non-adult audio stream appears. Muted participants and additional people on the same microphone cannot be detected this way. The operator must ensure everyone present consents. Whole-call recording can contain private speech and should remain disabled for private calls. Remove both settings again after the call.
