# local-satellite

On My Say-So on a computer's own microphone and speaker, with no call platform. It is a thin adapter: the devices are a
`Transport`, and the voice loop, wake check, reply limits, interruption and the connection to the core are the shared
`VoiceCore` and `CoreBrain` the call agent uses.

**Who it thinks you are.** A satellite belongs to a room. With `[room] kind = "private"`, whoever speaks is treated as the one
person named there, with that person's memory and permissions. That is only right in a room nobody else uses. For any other
room use `kind = "shared"`: nobody is identified and every speaker gets guest permissions.

With an optional `[people]` section (the same format and rules as `esphome-satellite`), the satellite tells household voices
apart at this microphone in either a private or a shared room. Only the voice decides who is speaking and `[room] account` is not
used. Every enrolled voice must already be in `profiles` (`local-satellite learn NAME --role adult|teen|child FILE...`, checked
with `local-satellite who FILE...` and `local-satellite check`). Unclear or unknown voices use `unknown` and default to
`unknown_ceiling = "restricted"`; `children` stay restricted and need an account of their own. A voice can be imitated or
mistaken: it is not a lock. In a private room (and on a call) a short follow-up during an open voice session keeps the recognized person's
ordinary rights (lights, timers, music, answers), but high-harm actions (locks, purchases, private memory, hosted audio) and saying yes to an open confirmation require a voice recognized from this turn (or a session turn that still sounds like that person; typed text and channels with no saved voice stay unchanged); otherwise it refuses in one short sentence and asks you to say: "yes, please do that." (a household can change this with the `carried_yes` policy rule). In a shared room it keeps rights only when the turn still sounds like that person. Before saving a new adult voice introduced by a known adult, that adult confirms once at the end with their normal certain voice (or a short yes right after their own clear turn in the introduction that does not sound more like somebody else); two yes or no tries from a wrong voice end politely with nothing saved, while other talk is answered as usual until time runs out. `still_learning` is off by default. Locks and covers go by words here: until the voice is recognized, "close everything in the kitchen" or "dim the garage light" is refused as well.
When using `[people]`, list `unknown` and every account in `accounts` and `newcomers` under `attested_accounts` in the core's
config. Without `[people]`, behaviour is unchanged.

**What it hears.** With the default `wake = "acoustic"`, before the wake phrase, audio is held in memory for under two seconds and goes to a small detector on this
machine. It is not written, transcribed or sent. A wake hands over the phrase itself: back to the last pause, or at most 1.7
seconds when you were talking straight into it. The detector is sometimes wrong, and then that much and the sentence after it go to
your speech-to-text server, which drops them when they do not start with the phrase. After a wake, what is said goes to that server until
the conversation window closes (20 seconds after the last answer, and at most five minutes without the phrase). The state line always
says which of the two it is, a quiet tone marks a wake (the talk key, below, opens it too), and mute closes the microphone itself, so the system's microphone
light goes out. After a mute the phrase is needed again. When a timer goes off it listens for ten seconds without the phrase, for "stop".

The two other settings hear more: `"transcript"` sends everything said to the speech-to-text server (and requires `allow_pre_wake_transcription = true` in `[listening]`), and `"off"` also answers it.
Only the config file changes this. Asking it to listen all the time does nothing here, unlike in a call.

## First try

On Linux first: `sudo apt install libportaudio2 bzip2`.

First, from the repository root: `uv sync --locked --extra wake`. The example's wake phrase, "say so", needs the tokenizer this adds;
a later `uv sync` without `--extra wake` removes it again.

1. **Models** (once, about 18 MB, both Apache-2.0 or MIT). The satellite looks in `~/.local/share/onmysayso/models` unless `[listening] models_dir`
   says otherwise:
   ```
   V=~/.local/share/onmysayso/models; mkdir -p "$V/kws" "$V/silero-vad"
   R=https://github.com/k2-fsa/sherpa-onnx/releases/download
   curl -L "$R/kws-models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01.tar.bz2" | tar xj -C "$V/kws"
   curl -L -o "$V/silero-vad/silero_vad.onnx" "$R/asr-models/silero_vad.onnx"
   ```
2. **A token of its own**, kept in the Keychain. The first command asks for the value twice: paste the output of
   `python3 -c 'import secrets; print(secrets.token_urlsafe(32))'`. The second prints its hash for the next step.
   ```
   security add-generic-password -s onmysayso-satellite -a "$USER" -w
   printf %s "$(security find-generic-password -s onmysayso-satellite -w)" | shasum -a 256 | awk '{print $1}'
   ```
   Linux has no Keychain: keep the token in a file that only you can read, and put its hash into the next step.
   ```sh
   mkdir -p ~/.config
   (umask 077; python3 -c 'import secrets; print(secrets.token_urlsafe(32), end="")' > ~/.config/onmysayso-satellite.token)
   sha256sum < ~/.config/onmysayso-satellite.token
   ```
3. **Tell the core about the device.** Add this to `devices` in the core's config file and restart the core. It is a gateway entry
   because that is how a voice client says who is speaking; it lists one account, so this device can never speak for anyone else.
   ```json
   {"device_id": "office-satellite", "token_sha256": "<the hash>", "user": null, "ceiling": "unknown", "gateway": true,
    "attested_accounts": {"office-owner": {"person": "<the person's name in the core>", "ceiling": "adult"}}}
   ```
   For a shared room keep the outer `"ceiling": "unknown"` (required when `"gateway": true`) and set `"ceiling": "guest"` inside `attested_accounts` (and `[room] kind = "shared"` in `satellite.toml`). When the core has memory zones, the account must also be in that person's `matrix` list in the people file.
4. **Your settings**: `mkdir -p ~/.config/onmysayso && cp apps/local-satellite/config.example.toml ~/.config/onmysayso/satellite.toml`,
   then set `[device]` to names from `uv run local-satellite devices`.
5. **The tunnel.** By default the core listens on loopback only. Forward it, and the speech servers, over ssh. (Or let the core listen
   with a certificate, see "Other machines" in `core-py/README.md`, and set `[core] url` to `wss://<name>:<port>/ws`.) For a speech server
   bound to its LAN address, forward to that address as `<host>` sees it; one that the installer set up
   listens on `127.0.0.1` unless you changed it:
   ```
   ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
     -L 18765:127.0.0.1:18765 -L 10300:<stt address>:10300 -L 10210:<tts address>:10210 <user>@<host>
   ```
6. **Check, then talk.** `check` neither listens nor makes a sound.
   On macOS (Apple silicon; Intel Macs are not supported, though one running Linux can be a satellite: not tried by us on Mac
   hardware):
   ```sh
   export ONMYSAYSO_SATELLITE_TOKEN="$(security find-generic-password -s onmysayso-satellite -w)"
   uv run local-satellite check
   uv run local-satellite run
   ```
   On Linux:
   ```sh
   export ONMYSAYSO_SATELLITE_TOKEN="$(cat ~/.config/onmysayso-satellite.token)"
   uv run local-satellite check
   uv run local-satellite run
   ```
   The first `run` makes macOS ask for microphone access **for the terminal app**. Allow it and start `run` again. If it was refused,
   allow the terminal in System Settings, Privacy & Security, Microphone. Without permission macOS delivers silence, and the state
   line says so.

Say "Hey say so, what time is it?". Keys: space talk, `m` mute, `s` stop talking, `q` quit; from another terminal, `kill -USR1 <pid>` toggles mute.
It runs only while you run it: nothing is installed.

**The talk key** does what the button on a room speaker does. Press it and talk: no wake word is needed, a short tone says it
listens, and it stops listening when nothing is said for `idle_s` seconds. Press it again while it listens, thinks or talks to end
that: what you were saying is dropped and an answer still to come is not spoken (what the request already did stays done; a timer
still counts). `s` only stops what is being said and leaves the conversation open. The key says nothing about who you are: the same
room, account, voice check and permissions apply as after the wake word. It never unmutes, and does nothing during a call. Change
it with `[keys] talk`. It is a switch, not hold-to-talk: a terminal does not report a key being let go.

The key works only while the satellite's terminal window has the keyboard. A key that works from any application (not built) would
need a macOS event listener, which asks for the Input Monitoring or Accessibility permission, or a system hot key registered by a
Mac application with its own event loop.

**Calls come first (macOS 14.2 or later).** Apps share a microphone, so this does not take it from a call. While any other app is using
a microphone, the satellite closes its own and stops talking; the state line says `ON A CALL` and names the app. It comes back about five seconds after
that app lets go. A call that was joined without a microphone is not noticed, and a timer still rings during a call.
macOS's own background listener (`historicalaudiod`) does not count. To leave out another app, put the name from the state line in
`[listening] ignore_apps`. `yield_to_calls = false` turns all of this off.

## A hosted voice

Off unless chosen. With a `[hosted_voice]` section, replies are spoken by ElevenLabs, OpenAI or Gemini; the text of the
reply is sent to that provider (never the microphone's sound), and each reply costs what the provider charges. The same
section works in `esphome-satellite` and in `livekit-agent` (with `engine = "core"` and `brain = "core"`).

```toml
[hosted_voice]
provider = "elevenlabs"        # or "openai", "gemini"
# voice = "rachel"             # the provider's voice name or id (default: rachel, cedar, Kore)
# model = "eleven_flash_v2_5"
# style = "warm"               # "warm", "narration", "none" or your own instruction (OpenAI and Gemini only; default narration)
# key_env = "ELEVENLABS_API_KEY"   # the NAME of the variable holding the key (default: the provider's usual one)
# timeout_s = 5.0              # longest wait for audio before the local voice says it instead
```

**With a local `[tts]` voice too**, the hosted voice says everything except what stays home: what you asked to keep at
home ("keep this at home") and the rest of that conversation, replies made from private context, and timers, alarms and
reminders set that way. The local voice says those. It also takes over when the service fails or is slow, for a minute
before the service is tried again; if that happens partway through a sentence, the local voice says that part again from
its start.

**Without `[tts]`** (leave the section out) the hosted voice says everything, and no speech server is needed at home. What
was to stay home is still answered, by the hosted voice, which says once that this reply could not be kept at home. When
the service fails there is then no voice.

**What goes out** is therefore most of what the assistant says, including what it remembers about the household, lists,
reminders, what other people said, and replies on "just for me" and off-the-record turns, for guests and for children.

**The household decides** with the policy `hosted_voice` on the core, which can mark more to stay home. Built in, it
says yes; on the admin page it is "May an online voice say this", where it can be set to never, or to conversation only.

**The speaking style** is `narration` unless set. Change it with `style` in this section, on each program that speaks:
`style = "warm"`, `style = "none"` (no instruction), or your own words, such as `style = "calm and brief"`. ElevenLabs
takes its manner from the `voice` you choose and ignores `style`.

## Echo

| `[echo] mode` | Use it for | Interrupt by voice |
|---|---|---|
| `mute` (default) | anything; it does not listen while it speaks | no, use the `s` key |
| `device` | hardware that cancels its own sound: a USB speakerphone, or a microphone array playing through its own jack | yes |
| `software` | a separate microphone and speaker, or a laptop's own | yes |

Speech over a reply pauses it (`barge_in_pause`) and is transcribed. It cuts the reply when the speech model calls it a voice and it holds two
real words; "stop", "that's all" and the wake phrase cut it alone. Settings: `[echo] barge_in_*`, with the call agent's defaults.

Hardware can only cancel what it plays itself. A USB microphone array without a speaker of its own needs the sound to come out of
**its** headphone jack or speaker connector, so give its name as both `input` and `output`. Some run at 16 kHz only; every rate is
converted.

`software` is WebRTC's canceller. On simulated echo it removed 25 to 50 dB, enough that a reply never heard itself, but speech over a loud
reply got through only part of the time. It has not been measured in a real room, which
is why `mute` is the default.

## Recording for analysis

Off by default. The opt-in recorder of the call agent works here with the same rules (`ONMYSAYSO_RAW_AUDIO_DIR` and
`ONMYSAYSO_RAW_AUDIO_ACCOUNT`, seven days of retention). It holds only what is heard while a conversation is open. A new
recording starts each day, and old ones are deleted while it runs. The satellite refuses to start
when it is half configured, set to another account, without `[recording] consent = true`, for one account in a shared room (without
`[people]`, only `*` records there; with `[people]`, a consenting enrolled voice in `accounts` — never `unknown` — records only
turns recognized by voice as that person), or when the wake word is not acoustic. `[recording]` can also turn it on (`enabled`, `dir`, `account`); the
environment wins. Every start says RAW AUDIO RECORDING ON or OFF.
`ONMYSAYSO_RAW_AUDIO_ACCOUNT=*` means everyone who speaks here. While the core saves requests (`debug.save_requests`), the status line and
the log say so when this device records nothing.

## As a service

For a machine that stays in the room. `apps/local-satellite/deploy/com.example.onmysayso-satellite.plist` is a template: edit the paths, copy it to
`~/Library/LaunchAgents`, and load it with `launchctl bootstrap gui/$(id -u) <plist>`. Run `apps/local-satellite/deploy/run-satellite.sh` once from a terminal
first. macOS asks for the microphone per app, and a program started by launchd may need to be allowed again when its first
microphone use shows the question on that machine's own screen. Do not install it on a laptop.
