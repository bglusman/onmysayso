# On My Say-So

A voice and chat assistant for a household that runs on your own machine, knows who may do what, and works with hosted models or with models at home. A Python core (`core-py`) decides what each turn may do and handles memory, timers and Home Assistant; small client programs connect voice devices, computers and chat rooms to it.

> **Beta status:** parts of this are in daily use in one household; others are unfinished or untested, and nobody outside that household has reported an installation yet. It is English only. See each component's README, [what it does not protect](SECURITY.md) and [how to help](CONTRIBUTING.md).

**Website:** <https://onmysayso.org/>, with every skill, the rules and what leaves the house in plain words. Its pages are in [`site/`](site/).

## What you can try today

Verified by automated tests and live household use (as of 2026-12-28):

- **ESPHome voice satellite (`apps/esphome-satellite`)**: Works with a Home Assistant Voice Preview Edition, with the wake words of its own firmware. The "Say So" wake words named in the measurements are **not in this repository**, because the origin of their training data was not written down; [`deploy/voice-pe-firmware`](deploy/voice-pe-firmware/README.md) says how to add your own. `deploy/voice-pe-firmware/firmware.yaml` adds a **Room recording** switch (off by default and after restart, 10-minute auto-stop) for capturing raw background noise via `esphome-satellite record-room`.
- **Mac computer satellite (`apps/local-satellite`)**: Runs on a Mac's microphone and speaker with local acoustic wake-word detection (`sherpa-onnx` + Silero VAD), optional per-person voice recognition (`[people]`), and macOS call yielding.
- **Home Assistant**: Switching lights and other devices and reading their states (`core-py/household/`), for the whole home only with `"home_tool": true` under `ha`, which is off by default.
- **Music through Music Assistant (`media.music.backend = "music_assistant"`)**: Search and playback on Music Assistant players via Home Assistant (`music_assistant.search` + `music_assistant.play_media`), covered by automated tests (refused on turns without `WEB_EGRESS` or with private context).
- **Scriptable policy engine (`policy` in `household.json`)**: All 21 named decisions (`turn_access`, `hosted_allowed`, `model_route`, `memory_reads`, `memory_visibility`, `memory_start`, `memory_keep`, `ask_first`, `open_question`, `unsure_wake`, `skill_choice`, `alarm_stop`, `announce`, `listening_media`, `media_room`, `remind_others`, `carried_yes`, `stt_hints`, `mistake_capture`, `books`, `list_access`) can be scripted in sandboxed Lua 5.4 (`core-py/household/policy_lua.py`, safe template in `docs/examples/hosted_allowed.lua`); omitting `policy` uses the built-in Python rules. A rule that fails, also by reading a fact that does not exist, gets the most cautious answer. A rule that runs but says the wrong thing is obeyed: it may allow more than the built-in one.
- **Persistent timers**: Setting, querying, listing, and cancelling timers (`timers.sqlite`), announced over WebSocket and/or Home Assistant.
- **Spoken chat & speaker recognition**: Multi-turn spoken conversation, privacy modes (`normal`, `private`, `off_the_record`), and per-person voice recognition (`[people]` on `esphome-satellite` and `local-satellite`).
- **Typed chat over Matrix (`livekit-agent-matrix`)**: Unencrypted 1:1 direct chats with allowlisted accounts (`apps/livekit-agent`).
- **Mock web client (`apps/web-client`)**: Local protocol mock.

## What does not work yet (or is untested)

- **Hosted-only install limits**:
  - Speech-to-text and speech generation still require **Wyoming** servers (there is no hosted STT/TTS client path yet). CPU options exist in `deploy/wyoming-faster-whisper` and `deploy/wyoming-piper`; Apple silicon options are in `apps/mlx-stt-server` and `apps/ha-chatterbox-tts`.
  - Children, guests, and unknown voices (and private or off-the-record turns) are still answered by the main `llm` chat model whatever its host. The optional `hosted` setting is only a *second* model beside a local `llm` for recognized adults' turns, also ones said "just for me" or "off the record" ([which words it does not get](#just-for-me-off-the-record-keep-it-at-home)).
  - A Home Assistant URL is currently required in `household.json` (use `"dry_run": true` if you are not controlling devices).
- **Audiobooks on Sonos**: Playing audiobooks on a Sonos speaker (`Audiobookshelf` + `media` tool) does not work yet in live use.
- **Plex music playback**: Plex music playback is not set up.
- **Matrix end-to-end encrypted calls & chats**: Not implemented yet. Typed chat works in direct chats without encryption, and whoever runs the Matrix server can read it. Calls are joined only in unencrypted rooms with `allow_unencrypted_rooms = true`, a setting for a first test.
- **In-place update rollbacks**: `onmysayso setup rollback` refuses to roll back a run that replaced code on an existing installation and prints how to set the desired `commit` in your site file and re-apply.
- **The old name is still in it**: a computer satellite whose config names no `phrases` still listens for "Librarian", from an earlier name of the project, and some settings and voices are called that too. The example config uses "Say So".
- **Untested ESPHome hardware**: FutureProofHomes Satellite1, `linux-voice-assistant`, ReSpeaker XVF3800, and EchoMuse/echo-dot-assist are untested.

## What you need

- **Hardware**:
  - A Debian/Ubuntu host or container for `core-py` (and optional local CPU `llama-server` or Wyoming services).
  - A Mac (Apple silicon; the default install needs macOS 14 or later) or Linux (x86_64 or 64-bit ARM) machine to run `apps/local-satellite`, `apps/esphome-satellite`, and optionally `apps/mlx-stt-server` / `apps/ha-chatterbox-tts`.
  - **Rust** (rustup) and a C linker, to build from source: the permission rules are compiled (`libs/onmysayso-policy`). The installer for the Debian/Ubuntu core host fetches its own; on a machine where you run `uv sync` yourself, install [rustup](https://rustup.rs) first.
  - **Intel Macs are not supported**: the current `cryptography` releases, which carry security fixes, do not publish for them. There `uv sync` stops with "The current Python platform is not compatible with the lockfile's supported environments". The hardware can still be a satellite if it runs Linux instead of macOS (not tried by us on Mac hardware).
  - Optionally, an ESPHome-class voice device (such as Home Assistant Voice Preview Edition) on your LAN.
- **Accounts & services**:
  - Home Assistant URL and long-lived access token (optional: set `"dry_run": true` in `ha` to test without controlling devices).
  - Matrix homeserver + dedicated bot account + LiveKit SFU (only needed for Matrix/LiveKit calls or Matrix typed chat).
  - Optional `BRAVE_API_KEY` for web search (falls back to DuckDuckGo HTML if unset).
- **Language & speech models (hosted or local)**:
  - **Core LLM (`llm` in `household.json`)**: Any OpenAI-compatible `/v1/chat/completions` endpoint. Local/private-network URLs (or endpoints with `"private_capable": true`) handle private turns and private memories. `deploy/llama-server` can install a small local CPU model (`Qwen3.5-0.8B`) for first tries.
  - **Weather without Home Assistant**: set `"weather": {"place": {"name": "...", "latitude": ..., "longitude": ...}}` in `household.json`; only coordinates rounded to one decimal (~10 km), days and units go to Open-Meteo (never who asked or the words, and never on private turns; ordinary turns of children, guests and unknown voices may still get the weather). Weather data by [Open-Meteo.com](https://open-meteo.com/), CC BY 4.0.
  - **Optional hosted LLM (`hosted` in `household.json`)**: A second OpenAI-compatible endpoint used only for recognized adults' turns. Saying "just for me" or "off the record" does not keep a turn from it; what was saved as private, "keep this at home", and a device or client set to a privacy mode do.
  - **Speech servers (for voice)**: A Wyoming STT server (e.g., `apps/mlx-stt-server` on Apple silicon or `deploy/wyoming-faster-whisper`) and a Wyoming TTS server (e.g., `apps/ha-chatterbox-tts` or `deploy/wyoming-piper`).

## Renting the models

No big computer is needed for the models if you rent them: about 10 dollars a month plus tax for the decision model (OpenCode Go), plus the chat model by use (not tried by us), with hearing and speaking still on your own computer. Rented, more natural voices (ElevenLabs, OpenAI, Gemini) work in the [push-to-talk demo](apps/ptt-demo/README.md), and can be chosen for room satellites and calls (off by default, tried with stand-ins only); what is private stays with the voice at home. [\* Details and cautions](docs/HOSTED-MODELS.md)

> **\* Caution:** the provider's terms may not allow this, and your account could be blocked. What is said leaves your house as text, also after "private" or "off the record".

## Before anything else

On a new Debian or Ubuntu (on a Mac only the last three lines; `git` and the C linker come with the Xcode command line tools):

```sh
sudo apt install git curl gcc libc6-dev bzip2 libportaudio2  # gcc and libc6-dev build the permission rules; the last two are for a satellite here
curl -LsSf https://astral.sh/uv/0.14.0/install.sh | sh       # uv, which also fetches Python 3.12; open a new terminal afterwards
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh   # Rust, for the permission rules; open a new terminal afterwards
git clone https://github.com/bglusman/onmysayso && cd onmysayso
```

## Shortest path to one typed answer

One Linux computer, no microphone, no key, no Home Assistant. The installer sets up the core, speech recognition, a voice and a small
model as services that also start after a reboot. It needs about 3 GB of disk, or 8 with Ollama. (Tried on 2026-12-31 in two empty
virtual machines with a 64-bit ARM processor: Debian 13 with the small model, about four minutes to the first answer, and Debian 12 with
Ollama. Not tried by us on an Intel or AMD processor, nor with sound.)

```sh
uv sync --locked
uv run onmysayso site init          # four questions; Enter takes the answer in brackets
uv run onmysayso setup plan         # changes nothing; its last line is the command that installs, with sudo
```

- **Talking to the web page.** The installer points the core at the speech recognition and voice it installed, so the page's
  microphone works too; `onmysayso-core`'s `endpoint.py --check` says so. What is said goes to those two servers (on this computer).
  (Not tried by us in a browser with sound.)
- **The model.** With no address given, a small model (`Qwen3.5-0.8B`) is installed. It is for a first try only: it says "I'll set a timer" and sets none. On
  a 64-bit ARM processor it needs Debian 13, Ubuntu 24.04 or newer; `site init` says so. There, or for something better, first install
  [Ollama](https://ollama.com/download), run `ollama pull qwen3.5:2b`, and answer the question with `http://127.0.0.1:11434` and then
  `qwen3.5:2b` (tried on 31 December 2026: it is larger and still runs without a graphics card; not yet measured against others).
- **A hosted model.** Give its address. The plan then asks for `llm_remote_ok = true` in `onmysayso.site.toml`, because everything said goes
  there. Add `llm_api_key_env = "LLM_API_KEY"` below it, and put the key into `/etc/onmysayso/secrets.env` as `LLM_API_KEY=...`
  (`sudo install -d /etc/onmysayso`, then `sudo install -m 600 /dev/null /etc/onmysayso/secrets.env`, then edit it).
- **Is it running?** `uv run onmysayso doctor`. In the first minute speech recognition and the voice are still being downloaded. The
  doctor does not ask the model anything; when no answer comes, the page and `journalctl -u onmysayso-core -n 20` say why. After a change in
  `secrets.env`: `sudo systemctl stop onmysayso-core && sudo systemctl start onmysayso-core`.

**Ask something.** Open `http://localhost:8765/` on that computer. From another one, first run `ssh -L 8765:127.0.0.1:8765 <user>@<that computer>`
and leave it open (the page works under the number 8765 only). The device id is `owner-device`. You need its token once to paste into the browser; this prints a secret key, so do not run it on a shared screen or in a logged session:

```sh
sudo grep '^CORE_DEVICE_TOKEN=' /etc/onmysayso/core.env       # what comes after CORE_DEVICE_TOKEN=
```

Until Home Assistant is connected, nothing is switched, but **the answer may still say that it was**: that is `dry_run`.

**Admin page.** Open `http://localhost:8790/` on that computer (from another one, `ssh -L 8790:127.0.0.1:8790 <user>@<that computer>`).
This prints the one-time code to choose a password:

```sh
sudo -u onmysayso-admin /opt/onmysayso-admin-venv/bin/household-admin code --folder /var/lib/onmysayso-admin
```

Changes saved on the page stay drafts until you run `sudo onmysayso-admin-apply`. After editing `/etc/onmysayso/household.json` by hand,
run `sudo onmysayso-admin-apply --refresh-page` so the page sees the file.

**Change, update, remove.** Always `sudo .venv/bin/onmysayso setup plan`, and then the command in its last line.

- Settings are in `onmysayso.site.toml`; every one is described in `deploy/<component>/component.toml`.
- Update: `git pull`, `uv sync --locked` (add `--extra wake` if a local satellite runs from this checkout), and put what `git rev-parse HEAD` prints into `commit` in that file.
- Home Assistant: `ha_url = "http://<address>:8123"` and `ha_token_env = "HA_TOKEN"` under `[components.core.config]`, and the token in
  `secrets.env` as above. From then on it really switches things. By itself that is only one light called `light.office_lamp`: for the
  rest of the home set `"home_tool": true` under `ha` in `/etc/onmysayso/household.json`, then
  `sudo systemctl stop onmysayso-core && sudo systemctl start onmysayso-core`. (Not tried by us from a new installation.)
- Remove: `sudo .venv/bin/onmysayso setup rollback <run>` with the run of the first installation (any other word there lists the runs).
  Left behind are what was said and remembered (`/var/lib/private/onmysayso`), the downloaded voice and speech model
  (`/var/lib/private/wyoming-*`), a small model (`/opt/llama-server`), the admin page's folder (`/var/lib/onmysayso-admin`), your
  `secrets.env`, and the list of runs (`/root/.local/state/onmysayso`).

**A microphone and a speaker** for this core: do step 5 of the next section, with `ws://127.0.0.1:8765/ws` as `[core] url`. The device needs
an entry of its own in `/etc/onmysayso/household.json`, as steps 2 and 3 of
[`apps/local-satellite/README.md`](apps/local-satellite/README.md#first-try) show; `owner-device` cannot be used for it.

**Look around first?** `uv run household-admin --demo` shows the admin page with a made-up household
([more](apps/household-admin/README.md)).

## Shortest path to one spoken answer

This is the path by hand, with a microphone and a speaker, and without services. It is separate from the contributor check gate in the next section. Example files live in [`docs/examples/household.example.json`](docs/examples/household.example.json) (explained field by field in [`core-py/README.md`](core-py/README.md)) and [`docs/examples/hosted_allowed.lua`](docs/examples/hosted_allowed.lua).

1. **Install Python dependencies** (Python 3.12 and `uv` 0.14.0):
   ```sh
   unset UV_ENV_FILE
   uv sync --locked --extra wake      # `wake` is what the local satellite example's wake phrase needs
   ```
   *How to tell it worked:* exits 0 and creates `.venv` (1 to 2 GB; 1.8 GB on an Apple silicon Mac).
2. **Prepare a household config and device token** (do not commit your copy):
   ```sh
   cp docs/examples/household.example.json household.json
   python3 -c 'import hashlib, secrets; t = secrets.token_urlsafe(32); print("token:", t); print("sha256:", hashlib.sha256(t.encode()).hexdigest())'
   ```
   Edit `household.json`: replace `token_sha256` with the printed hash, `state_dir` with a writable directory outside this checkout (memory is kept there), and `llm.url` / `llm.model` with your OpenAI-compatible chat endpoint. If that model is on your own network, also delete `"private_capable": false`, or private turns are warned about and private memories withheld. Keep `ha.dry_run: true` if you are not connecting Home Assistant yet (and remove `ha.token_env` if you have no `HA_TOKEN`). Save the printed `<token>` for terminal 2 in step 5, and export the core's keys in terminal 1:
   ```sh
   export LLM_API_KEY="<your-llm-key>"
   export OPENCODE_GO_API_KEY="<your-key>"     # the decision model; for one at home see `decisions` in core-py/README.md
   export HA_TOKEN="<your-ha-token>"           # optional if ha.token_env is removed while dry_run is true
   uv run python core-py/endpoint.py --config household.json --check
   ```
   *How to tell it worked:* prints `configuration valid` and exits 0. It sends one short test request to your chat model: a wrong key or model is a `PROBLEM`, but if the server cannot be reached it only says `could not be checked`. It does not contact Home Assistant while `dry_run` is `true` and `media.music.backend` is `"none"`, and it does not test the key of the decision model.
3. **Start the core** (in terminal 1):
   ```sh
   uv run python core-py/endpoint.py --port 18765 --config household.json --log-level info
   ```
   *How to tell it worked:* stays running and logs the active `decision router:` and `addressed check:` lines without `PROBLEM`. With the example it also logs an `ERROR` that music is not set up; that is expected. (Subprocess startup is tested with fakes; running against a real hosted LLM from a fresh install is **not tested by us**.)
4. **Start a Wyoming speech-to-text and a text-to-speech server** (required for voice), each in its own terminal. Both run on the CPU and download a small English model on the first start:
   ```sh
   mkdir -p ~/.cache/onmysayso/whisper ~/.cache/onmysayso/piper
   uvx --python 3.12 --from wyoming-faster-whisper==3.13.0 python -m wyoming_faster_whisper --model tiny.en --device cpu --compute-type int8 \
     --uri tcp://127.0.0.1:10300 --data-dir ~/.cache/onmysayso/whisper --download-dir ~/.cache/onmysayso/whisper
   uvx --python 3.12 --from wyoming-piper==2.5.7 --with piper-tts==1.9.2 python -m wyoming_piper --voice en_US-lessac-low \
     --uri tcp://127.0.0.1:10200 --data-dir ~/.cache/onmysayso/piper --download-dir ~/.cache/onmysayso/piper
   ```
   *How to tell it worked:* each prints `Ready`. (Tried on 2026-12-29 on one Apple silicon Mac: a sentence spoken by the second was understood by the first.) For a Linux host that should keep them running, `deploy/wyoming-faster-whisper` and `deploy/wyoming-piper` are components that the installer (`onmysayso setup`) turns into services; see "Shortest path to one typed answer" above. Note: `wyoming-faster-whisper` 3.13.0 ignores per-request word hints (it reads only `language` from each request; its prompt comes from its own start option), and `apps/mlx-stt-server` with its default Cohere 2 model (`mlx-audio` 0.6.13) also ignores them; Qwen3-ASR and Whisper through `mlx-stt-server` accept them as `hotwords`.
5. **Run a satellite** (in terminal 2, Mac microphone and speaker — or see [`apps/esphome-satellite/README.md`](apps/esphome-satellite/README.md) for an ESPHome device):
   - Download the wake-word and VAD models (~18 MB) as shown in [`apps/local-satellite/README.md`](apps/local-satellite/README.md#first-try) step 1.
   - Copy `apps/local-satellite/config.example.toml` to `~/.config/onmysayso/satellite.toml`. Set `[device]` from `uv run local-satellite devices`, `[core] device_id = "kitchen-satellite"`, and `[core] url = "ws://127.0.0.1:18765/ws"` (use an SSH tunnel or TLS if core runs on another host).
   - **Room identity warning:** `config.example.toml` defaults to `kind = "private"`, which treats **every** speaker at that microphone as `[room] account` (with that person's permissions and memory). For a **shared room**, set `kind = "shared"` and `account = "kitchen-unknown"` (it may do less than a `guest` account, the other choice for a shared room) — or add `[people]` with enrolled voices. Only set `kind = "private"` and `account = "kitchen-adult-one"` in a room only Adult One uses.
   - **Speech server settings:** `config.example.toml` defaults `[tts]` to `ha-chatterbox-tts` (`port = 10210`, `voice = "sayso"`, `sample_rate = 24000`). If you started `deploy/wyoming-piper` in step 4, set `[tts]` `port = 10200`, `voice = "en_US-lessac-low"` (or the voice configured in its `component.toml`), and `sample_rate = 16000` (`22050` for `medium` Piper voices; `local-satellite check` prints the server's rate on a mismatch). Set `[stt]` `host` and `port` (default `10300`) to match your STT server.
   - Export the device token from step 2 in terminal 2, then check and run:
   ```sh
   export ONMYSAYSO_SATELLITE_TOKEN="<token>"  # the token printed in step 2
   uv run local-satellite check
   uv run local-satellite run
   ```
   *How to tell it worked:* `check` prints `ok` for audio devices, wake word, voice activity model, core connection, TTS, and STT understanding TTS. In `run`, grant microphone access if macOS asks, then say `"Hey say so, what time is it?"`. (Live first-run on an outside machine with this exact hosted example is **not tested by us**.)
6. **Optional extras** (skip for a first spoken answer):
   - Home Assistant control: set `ha.url`, `ha.token_env`, `ha.dry_run: false` and `ha.home_tool: true`. Without `home_tool` the only light it can switch is `light.office_lamp`.
   - Music via Music Assistant: set `media.music.backend` to `"music_assistant"` and your `media.speakers` entity.
   - Custom Lua policy: copy `docs/examples/hosted_allowed.lua` into a directory and configure `policy` in `household.json`.
   - Voice recognition (`[people]`): enroll voices with `local-satellite learn` (see [`apps/local-satellite/README.md`](apps/local-satellite/README.md)).

## Contributor install and check

The repository uses Python 3.12 (`>=3.12,<3.13`) and `uv` pinned to `0.14.0` (`scripts/uv-pin.env`).

1. **Install dependencies**:
   ```sh
   unset UV_ENV_FILE
   uv sync --locked
   ```
2. **Run the repository gate**:
   ```sh
   ./scripts/check
   ```
   The gate syncs without extras, so run `uv sync --locked --extra wake` again before starting a local satellite from the same checkout.
   Use `./scripts/check --fast` to skip the `gitleaks` commit-history scan locally. (`spec/check` Dafny proofs run when `dafny` is installed.)
3. **Check your site and components** (after creating your uncommitted config files):
   - Infrastructure health & config check: `uv run onmysayso doctor --site <site.toml>`
   - Household core service check: `uv run python core-py/endpoint.py --config <household.json> --check`
   - Local Mac satellite check: `uv run local-satellite check`
   - ESPHome satellite check: `uv run esphome-satellite check`
   - Matrix voice/chat bridge check: `uv run livekit-agent-matrix check`
   - Post-deploy satellite smoke test: `uv run onmysayso verify --satellite <satellite.toml>` (for a satellite's gateway device; its `web_voice` line says whether the web page's microphone is on and its speech servers answer. Without a satellite, use `endpoint.py --config <household.json> --check`)

## Privacy facts before you speak to it

### Just for me, off the record, keep it at home

"Private" can mean private from the others at home or from the companies that run models. These are three separate things:

| Term | You say | What it controls |
|---|---|---|
| **Just for me** ("private" means this) | "just for me", "keep this private" | Who in the household may hear it. The hosted models your settings allow still get the words, never what was already saved as private. |
| **Off the record** | "off the record" | Whether anything is saved: memory, the request log and the sound recording of that request. Companies whose services hear the words still get them, and it says so once. |
| **Keep it at home** | "keep this at home" | Whether any outside service may have the words: no hosted chat or decision model, judge, web search, outside MCP server or memory kept by a company. It is also just for you. |

**The settings do more than the spoken words.** `"default_mode": "private"` or `"off_the_record"` on a device in `household.json` ("Privacy here" on the admin page), or a client switched to either (the web page's "Ask for"), treats everything said there that way **and also keeps the words from the extra online models**: the `hosted` chat model and the online decision model. Said aloud, "private" means only just for me, and "off the record" only that nothing is saved; the hosted models your settings allow still get the words. Neither the setting nor the words change which main model answers: a company's `llm` still gets them, and your `[stt]` server still hears them. For that, see "keep this at home".

"Keep this at home" works only with both a local decision model (`decisions.local`) and a local chat model (a private-capable `llm`), both at an address on your own network (`private_capable = true` on a company's model does not count); without them it answers that it cannot, and asks no model. Once something is kept at home, the rest of that conversation is answered at home too. It works in `core-py` only, not in the older programs below. It cannot hold back what already happened or what a device does: your `[stt]` server has heard the request before the core does (it says so when that server is known to be outside the house), a satellite's text-to-speech server speaks the reply (the core holds back only the web page's voice, and writes the answer, when its own voice server is outside the house), and a chat network keeps its own copy of a message. Planned: saying what "private" means the first time, setup telling you when "keep this at home" is not available, and standing rules for a person, a device or a subject such as health.

- **What is recorded and logged**:
  - **Raw audio recording** (`ONMYSAYSO_RAW_AUDIO_DIR` + `ONMYSAYSO_RAW_AUDIO_ACCOUNT`, or `[recording]` in satellite config) is **off by default**. When enabled, it saves WAV files and `events.jsonl` locally for 7 days. Setting the account to `*` records **everyone in the room or call, including children and guests**. **Saying "off the record" takes that request and its reply out of the recording again** (silence is written over them, once the words are known); "private" and "keep this at home" do not. A device with `"default_mode": "off_the_record"` records no sound at all, and no device records any until the core has told it how it is set. The words do not reach clips of a child's practice session: to be sure, turn recording off first.
  - **Core debug request log** (`"debug": {"save_requests": true}` in `household.json`) is **off by default**. When on, it writes exact model prompts and raw replies to `<state_dir>/request-log/requests-YYYY-MM-DD.jsonl` (mode `0600`) for `keep_days` (default 7). **"Private" turns are written too, marked as private.** Guest and off-the-record turns are excluded (unless `"save_everyone": true`, which still never saves off-the-record turns). Asking the assistant to `"forget that"` hides items from memory queries, **not** from `request-log` files.
  - **"That was wrong"** saves the last few turns, with the words of an adult or a teen, to `<state_dir>/marked-moments/` for 30 days, **also when the request log is off**. Private and off-the-record turns are left out, and a child's moment is saved without the words.
  - **Persistent memory & timers**: Non-guest, non-off-the-record turns are saved locally in `<state_dir>/memory.sqlite` (a child's only when `people.<name>.memory` is `true`; it is off by default) and timers in `<state_dir>/timers.sqlite`. Service logs are meant to record turn metadata (lengths, timings, access tier) and not spoken words, but the error text of a tool that failed is logged as it is and can hold a piece of what was said.
  - **Pre-wake audio**: On `esphome-satellite`, wake words are detected on the device. On `local-satellite`, `wake = "acoustic"` (default) keeps under 2 seconds of audio in memory until the wake phrase; `wake = "transcript"` (requires `allow_pre_wake_transcription = true`) or `wake = "off"` streams everything heard to your STT server.
  - **Device link encryption**: On `esphome-satellite`, audio from the ESPHome device crosses the LAN unencrypted unless `[device] key_env` is configured.
- **Older programs are not covered here.** `apps/ptt-demo` and `apps/ha-voice-shim` have their own settings and send normal turns to hosted models by default. Do not speak real household matters to them without reading their own documentation.
- **What goes to a hosted model. Read this one first:**
  - **The main `llm` setting is where most turns go.** If it points at a hosted service, what everyone says goes there, including children, guests, voices it does not recognize, and private or off-the-record turns. Off the record means it is not saved here; it does not keep it in the house. To keep speech in the house, point `llm` at a model on your own network.
  - The optional `hosted` model (used when `hosted.prefer = true`) receives only a recognized adult's turns. That includes ones said "just for me" or "off the record": their words, never the memories saved as private. It gets nothing kept at home, and nothing from a device or client set to a privacy mode.
  - **The decision router is on by default** (`decisions.router = "auto"`). With an OpenCode key set, a recognized adult's normal requests also go to a hosted decision model (Gemini Decision), with the names of the lights it may pick from, and, when the core checks whether they were speaking to it (`decisions.addressed`, `"log"` by default), with the start of the assistant's previous reply (up to 300 characters). "Just for me" and "off the record", when said, do not stop this, also for the later questions inside a skill; a device or client set to either mode does. A request made while something private from the household is in the conversation goes there too, to ask only whether it was meant for the assistant and which skill it is for: the words of that request, never the memories and never an earlier reply. Guest and children's requests, ones kept at home, and what follows one kept at home in the same conversation, go only to `decisions.local`, if you set one. After a request kept at home, nothing later in that conversation goes to any hosted model, for deciding or for answering. Set `decisions.router` to `"local"` to keep everything off the hosted one.
  - `questions_judge` set to `gemini-decision-2` (default `local`) also sends game text to the hosted decision model.
  - `core-py` treats `[llm]` as private-capable **only** when `llm.url` is on the house network (loopback, private IP, `.local`, single-label name) or `"private_capable": true` is set. Otherwise private memories are withheld and private turns speak a warning.
  - Configured `people.<name>.style` instructions, non-private `web_search`/`fetch_url` queries, and MCP tool outputs on hosted turns are sent to the active model; keep private facts out of `style`.
  - Voice audio goes only to your configured `[stt]` endpoint (local by default).
- **How to turn recording, logging, and hosted calls off**:
  - **Turn off raw audio recording**: Unset `ONMYSAYSO_RAW_AUDIO_DIR`, `ONMYSAYSO_RAW_AUDIO_ACCOUNT`, and `ONMYSAYSO_DEBUG_AUDIO`, and remove `[recording]` (or set `enabled = false`).
  - **Turn off core request logging**: Omit `"debug"` or set `"save_requests": false` in `household.json`.
  - **Keep speech off hosted models**: point `llm` at a model on your own network, leave `hosted` out, set `decisions.router` to `"local"` or `"off"`, and keep `questions_judge` `"local"`. Saying `"private"` or `"off the record"` does not change which `llm` answers; `"keep this at home"` is refused unless the model that would answer is at home.
  - **Private words are English.** The core recognises "private", "just for me", "off the record" and "keep this at home" (and "keep this private", "privately", "keep that at home", "keep it at home") **in English only**, and has no setting for other words. Said in another language, the turn is an ordinary one: it is remembered and sent like any other. For a microphone where that matters, set `"default_mode": "private"` (or `"off_the_record"`) on its device in `household.json`.
  - **A setting stays a promise.** A device with `"default_mode": "private"` or `"off_the_record"`, and a client set to either mode, keeps its words off companies' models: the model at home answers (`llm`, if that is a company's too, still gets them). To let that device use the hosted models, remove `default_mode` from it in `household.json` (or switch the client's setting off) and say "just for me" when you want it: saying it does not choose the model, except that a request about something already saved as private is answered at home, or, with no model at home, told that it cannot be read.

## Reporting a problem safely

A security problem does not belong in a public issue: see [`SECURITY.md`](SECURITY.md).

`uv run onmysayso report` writes one report in a fixed format to `onmysayso-report.md` and shows it to you. **It sends nothing.** Read it, then paste the same text into a [problem report](https://github.com/bglusman/onmysayso/issues/new?template=problem-report.yml) (public) or an email to hello@onmysayso.org. Run it on the machine the core runs on to include the service log; elsewhere give a saved log with `--log-file`.

- `--level minimal` (the default): versions, hardware, the shape of the configuration with rounded counts, health checks, and log lines as their fixed text in the source. Lines it does not recognize are left out.
- `--level detailed`: exact counts, timings, HTTP statuses, numbers from log lines, how long ago.
- `--level household-words`: also your names for people, rooms, devices and hosts. Only at this level, `--moment last --include-spoken-words` adds what was said in one saved "that was wrong" moment, and only an adult's moment that may leave the house. Some keys, numbers and addresses in it are masked by pattern; do not rely on that, read it.

No level reads audio or takes a private or off-the-record turn's words. It cannot promise that your setup is not recognizable: the hardware and counts together may be rare, and your account or email address says who sent it.

Never paste household names, home addresses, real Matrix user/room IDs, LAN IPs or `.local`/`.ts.net` hostnames, API keys/tokens, `household.json` / `site.toml` / `.env` files, `request-log` entries, or voice clips/transcripts.

Instead, share:
- The commit hash (`git rev-parse HEAD`), OS/hardware, and which component you were running.
- Output of `onmysayso doctor`, `onmysayso verify`, or the app's `check` subcommand, **after reading it through**: it is not redacted and can show room names and IDs, host names, network addresses, account names and announced text.
- Error types/tracebacks and non-text counts from logs.

Before committing anything, run `./scripts/check`, and know what it does not catch: without your own `.privacy-names` file it skips the household-name check, and private addresses and host names are only reported. Add that file, run `python3 -m checks.infra_literals --strict FILE ...` on the files you added (without file names it always fails: the tests hold made-up addresses), and read your diff.

## Detailed documentation

- [Which chat model answers spoken requests best](docs/eval/2026-12-29-chat-models.md) (2026-12-29)
- [Repository structure](docs/STRUCTURE.md)
- [Household core (`core-py`)](core-py/README.md)
- [ESPHome voice satellite](apps/esphome-satellite/README.md)
- [Local computer satellite (Mac)](apps/local-satellite/README.md)
- [Matrix & Element Call voice agent](docs/matrix-voice-operations.md)
- [LiveKit Docker deployment](deploy/livekit/README.md)
- [Infrastructure CLI (`onmysayso`)](libs/onmysayso-infra/README.md)
- [Why things are as they are, and the permission model](docs/DECISIONS.md)
- [What comes next, and how it is measured](docs/ROADMAP.md)
- [QA strategy](docs/QA_STRATEGY.md) and [Shortcuts register](docs/SHORTCUTS.md)
- [Contributing](CONTRIBUTING.md), [Security](SECURITY.md), [Other people's work and licences](THIRD_PARTY.md)
