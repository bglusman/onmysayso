# deploy/voice-pe-firmware

Overlay on `esphome/home-assistant-voice-pe` (pinned by `upstream_tag` / `esphome_version` in `component.toml`) built by the installer and flashed over OTA.

## What `firmware.yaml` adds

- A **Wake light** template switch (`id: wake_light`, `entity_category: config`, `optimistic: true`, `restore_mode: RESTORE_DEFAULT_ON`), matching the stock **Wake sound** switch.
  - **ON (default):** stock behaviour for every LED phase.
  - **OFF (dark wake):** replaces the `waiting_for_command`, `listening_for_command`, and `thinking` phase scripts so they call `light.turn_off: voice_assistant_leds` instead of starting their animations. The ring stays dark from wake until the assistant replies (including if the ambient `led_ring`, a ticking timer, or a previous reply was on; idle restores `led_ring` when the turn ends), except while **Room recording** is on. Replying, mute, timer ringing/ticking, errors, setup/connection states, dial, audio jack, and center button states are untouched.
  - Toggling the switch takes effect on the next phase transition and is restored across reboots.
- A **Room recording** template switch (`id: room_recording`, `entity_category: config`, `optimistic: false, published by hand`, `restore_mode: ALWAYS_OFF`).
  - Always OFF by default and after every restart.
  - Turning it on checks `master_mute_switch`, `hardware_mute_switch`, and `voice_assistant.is_running` (if muted or a voice run is already active, immediately turns back off). Otherwise it stops `micro_wake_word`, starts `room_recording_timeout` (`mode: restart`, `10min`), and starts `voice_assistant` streaming with no sound played. The ring is lit in waiting/listening/thinking while it records, **also when Wake light is off**. (Checked in the configuration by a test, not yet on a device.)
  - Turning it off (or after 10 minutes, on mute via `master_mute_switch` or `hardware_mute_switch`, or on `voice_assistant.on_client_disconnected`, `on_end`, or `on_error`) stops the timeout script, stops `voice_assistant`, waits up to 5 s for `not voice_assistant.is_running`, and restarts `micro_wake_word`.
  - **Connected client behaviour:** when `esphome-satellite run` holds the voice channel and **Room recording** is turned on, `esphome-satellite run` refuses the voice run, drops any audio arriving while the switch is on, switches **Room recording** back off immediately (so the wake word does not stay off until the timeout), and logs a warning. **Other assistant clients (such as Home Assistant Assist):** the firmware cannot tell which assistant client holds the voice channel. If another assistant client is connected when you turn **Room recording** on, the firmware starts a normal no-wake-word voice run to that client and room audio goes to its speech-to-text pipeline until the run ends, errors, disconnects, or hits the 10-minute timeout. Disable the device in Home Assistant (or stop any other assistant client) before using **Room recording**.

## Wake words

The firmware keeps the stock wake words of the device ("Okay Nabu", "Hey Jarvis" and others). The models for "Okay Say So", "Hey Say So" and
"On My Say So" that the measurements in `docs/eval/2026-12-30-false-wakes.md` speak of are not in this repository: nobody wrote down
what they were trained on, so we cannot say that you may use them.

For another phrase:

1. **Get one** from <https://github.com/esphome/micro-wake-word-models>, or **train one** with
   [microWakeWord](https://github.com/kahrendt/microWakeWord). It needs no recordings of people: a speech generator makes the examples of
   the phrase. Write down which voices, noises and other sounds you used, and their licences.
2. Put `NAME.json` and `NAME.tflite` into `models/` here and name them in `firmware.yaml`, as its first comment shows. The installer builds
   from a commit, so commit them to your own copy, with an entry under `[[binary]]` in `checks/privacy_allowlist.toml`.
3. Measure how often it wakes by mistake before you live with it: `evals/wake/README.md`.

## ESPHome override behaviour relied on

- `packages:` merges `upstream/home-assistant-voice.factory.yaml` (and its nested `home-assistant-voice.yaml`) before `firmware.yaml`.
- `switch:` appends the new `wake_light` and `room_recording` entries to the stock switch list (same behaviour as `micro_wake_word.models`), and uses `- id: !extend master_mute_switch` (plus `- id: !extend hardware_mute_switch` under `binary_sensor:`) to append turning off `room_recording` on mute.
- `voice_assistant.on_client_disconnected`, `on_end`, and `on_error` append turning off `room_recording` to the stock trigger lists.
- `script:` adds `room_recording_timeout` and uses `- id: !remove <script_id>` followed by a replacement `- id: <script_id>` for the three phase scripts, because ESPHome's `!extend` appends list keys such as `then:` (which would run the stock `light.turn_on` first and flash the ring). Run `esphome config firmware.yaml` on the build host to confirm the expanded config before flashing.

## Rollback

- Turn **Room recording** OFF (or restart the device, which always resets it to OFF).
- Turn the **Wake light** switch back **ON** on the device (no reflash needed; persists across reboots).
- To go back further, flash your own USB backup, or the official firmware from the upstream project.
  Reinstalling an earlier `commit` of this component does not work: before the `voice_kit` pin its build fails.
