# onmysayso-client

What every voice app that is a client of the core needs, so no app copies it: the LiveKit and Matrix agent
(`apps/livekit-agent`), the local satellite (`apps/local-satellite`) and the ESPHome satellite (`apps/esphome-satellite`) all build a `VoiceCore` from these parts.

## Public API
- `onmysayso_client.core_brain`: `CoreBrain`, the `Brain` that talks to the core over the client protocol (one
  connection per room and account), `SPOKEN_ERRORS`, `account_tag`.
- `onmysayso_client.settings`: `CoreConfig`, `core_section`, `ConfigError`, `Endpoint`, `secret`, typed setting
  helpers and `on_house_network` (a plain `ws://` core must be on the house network; `wss://` may go anywhere, with normal certificate checks).
- `onmysayso_client.wyoming_client`: `WyomingTranscriber`, `WyomingSynthesizer`, `WyomingError`.
- `onmysayso_client.recording`: `check_recording_env`, the start-up rule for the opt-in raw recorder.
- `onmysayso_client.playback`: `PlaybackMode`, `playback_settings`.
- `onmysayso_client.people`: `[people]` config (`People`, `people_section`, `voice_ceiling`, `people_speakers`,
  `people_who_line`), picker loading (`load_picker`, `introductions`), and CLI helpers (`learn_voice`, `who`).
- `onmysayso_client.hearing`: `CeilingPicker`, `Recorder`, `RecordingPicker`, `make_recorder`.
- `onmysayso_client.verify`: post-deploy smoke check (`python -m onmysayso_client.verify --config SATELLITE.toml`).

It opens connections only in `core_brain` (the configured core) and `wyoming_client` (the configured speech servers).

## Standalone
```
git clone --filter=blob:none --sparse https://github.com/bglusman/onmysayso.git && cd onmysayso
git sparse-checkout set libs/onmysayso-client libs/onmysayso-protocol libs/onmysayso-voice libs/onmysayso-providers
uv run --package onmysayso-client pytest libs/onmysayso-client/tests
```

From a full checkout: `./scripts/check --lib onmysayso-client`.
