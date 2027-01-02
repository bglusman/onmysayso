# On My Say-So Matrix Voice Agent: Operator's Guide

This guide covers deploying and operating `livekit-agent-matrix` (from `apps/livekit-agent`) on a self-hosted Matrix homeserver. All addresses and domains below are RFC 5737 / documentation placeholders (`192.0.2.x`, `example.org`). Never store real secrets in configuration files or version control.

## 1. What It Is and What It Is Not

`livekit-agent-matrix` is an Element Call (MatrixRTC) adapter for the On My Say-So voice core. It watches allowlisted Matrix rooms, detects when a MatrixRTC call starts, joins the backing LiveKit room as a normal participant, announces its call membership in Matrix, and leaves when no other callers remain. When `[agent] brain = "core"` (the default), it also answers typed `m.text` messages in unencrypted two-member chats with listed `[participants]`.

What it is **not**:

- It does **not** answer legacy 1:1 VoIP calls (`m.call.invite`). Element Desktop and Element mobile may place legacy 1:1 calls in two-person rooms. To reach the agent, use a group room (three or more members) or start the call explicitly as an Element Call. That holds for direct chats too (section 4), which are two-person rooms.
- It does **not** currently detect calls announced only with sticky events (Element Call mode 2.0 / `m.rtc.member`). Element Call must announce calls with the legacy `org.matrix.msc3401.call.member` state events (its legacy and compatibility modes).

## 2. Prerequisites

- **Matrix homeserver with MatrixRTC support**: RTC transport discovery (`/_matrix/client/v1/rtc/transports` or `/.well-known/matrix/client` `org.matrix.msc4143.rtc_foci`), and MSC4140 (delayed events; optional at runtime, recommended for clean crash recovery).
- **LiveKit SFU**: reachable by both the agent and all callers (signalling over `ws://` on LAN or `wss://` off the house network, plus media UDP/TCP).
- **Token service**: either `lk-jwt-service` (registered as a Matrix application service with the homeserver, or the legacy direct `/get_token` service) or a homeserver with native `POST /_matrix/client/v1/rtc/livekit/get_token` support. Its LiveKit API key and secret must match the LiveKit SFU.
- **Element Call clients**: they must write the legacy `org.matrix.msc3401.call.member` events (legacy or compatibility mode), not only the newer sticky `m.rtc.member` events.
- **Voice pipeline services** (configured in the same site TOML):
  - Wyoming STT endpoint (`[stt]`, e.g., Whisper).
  - Wyoming TTS endpoint (`[tts]`, e.g., Chatterbox).
  - OpenAI-compatible LLM endpoint (`[llm]`, e.g., `apps/ha-voice-shim` serving `/v1/chat/completions`), hosted on the house network unless `allow_hosted_llm = true`.
- **Environment secrets**: `MATRIX_ACCESS_TOKEN` (or the variable named by `access_token_env`). `livekit-agent-matrix run` also needs the LiveKit worker credentials: the variables named by `api_key_env` and `api_secret_env` in `[livekit]` (by default `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET`), and it refuses to start without them. `check` does not read them. They must match the key and secret of your LiveKit server, as the call's SFU token comes from the homeserver or `lk-jwt-service`, which hold the same pair.

## 3. Bot Account Setup

1. Create a dedicated Matrix account on your homeserver for the agent (for example, `@librarian:example.org`).
2. Log in once as that account to obtain an access token and record its device ID (for example, `LIBRARIAN`).
3. Store the access token only in an environment variable (such as `MATRIX_ACCESS_TOKEN` in a `0600` env file). Never put the token in the site TOML or a repository; the agent never logs it.
4. Grant the bot account permission to send `org.matrix.msc3401.call.member` state events in each target room. Either promote it to moderator (power level 50, the default state level) or set the required power level for `org.matrix.msc3401.call.member` to `0`. The agent verifies this power level before joining.

## 4. Room Allowlist and Invites

- List every room the agent may serve in `[matrix] rooms`. The agent ignores calls and events in any other room, except the direct chats described below.
- Invite the bot account to an allowlisted room. While running, `livekit-agent-matrix run` automatically accepts invites for allowlisted rooms and ignores (and logs) other invites, except direct-chat invites it was told to accept (below).
- Alternatively, log in as the bot account once and join the room manually. Until the bot has joined, `livekit-agent-matrix check` reports that it is not joined yet.
- **Direct chats** are off unless `accept_dm_from` lists accounts. A call in a direct chat is answered only while a listed account is in it, so taking an account off the list ends its access at the next start. There are two ways to get such a chat: `livekit-agent-matrix dm @you:example.org` opens an unencrypted one, or, with `dm_auto_allow = true`, the agent accepts a direct-chat invite from a listed account. An encrypted direct chat is refused, with one explanation posted in it (no explanation if the chat could not be read just after joining; its calls are still refused). Unencrypted calls still need `allow_unencrypted_rooms = true`. The chats are remembered in `matrix-dm-rooms.json` beside the site config.

## 5. Encryption

Typed direct chats work without encryption and need no switch: whoever runs the Matrix server can read them. Encrypted messages cannot be read, and the agent says so. The rest of this section is about calls.

Matrix end-to-end encryption key exchange for calls is NOT implemented yet. Today the agent can only join calls in rooms that are NOT end-to-end encrypted, and only when you set the first-test switch below:

- With `allow_unencrypted_rooms = false` (the default), the agent refuses unencrypted rooms.
- Encrypted rooms are always refused ("no Matrix key provider is configured"), whatever `allow_unencrypted_rooms` says.
- `allow_unencrypted_rooms = true` is a **FIRST-TEST ONLY** switch for validating the setup in a dedicated unencrypted room. When set to `true`, `livekit-agent-matrix check` flags it with a warning and the agent logs a warning on startup and on every join. Never leave it enabled in normal operation.
- If a room enables encryption during an active call, the agent detects the change on the next wake-up and leaves the call.

## 6. Configuration Keys

The site configuration file is the same one the rest of the agent uses, and `livekit-agent-matrix` loads all of it, so the other tables must be valid too: `[livekit] url`, `[rooms] names` (at least one room), `[stt]` and `[tts]` (host and port), and `[llm]` (`base_url` and `model`). With the default `[e2ee] default = true`, any room in `[rooms] names` that is not in `[e2ee] plaintext_rooms` also needs the shared key in the environment variable named by `[e2ee] key_env` (default `LIVEKIT_E2EE_KEY`); set it, or list the rooms as plaintext, or the config is rejected. See `apps/livekit-agent/config.example.toml`.

Add a `[matrix]` table to that file. The `[matrix]` table is read only by `livekit-agent-matrix`; the plain `livekit-agent` worker ignores it. `livekit-agent-matrix` itself exits with a config error if the table is missing.

Room IDs come in two forms: the classic `!opaque:example.org` form and the newer server-less room-version-12 `!hash` form. Both are valid in `rooms`.

| Key | Meaning | Default |
| --- | --- | --- |
| `homeserver_url` | Base URL of your Matrix homeserver (`https://` required off the house network; `http://` allowed only on the house network). | Required |
| `user_id` | Matrix user ID of the bot account (e.g., `@librarian:example.org`). | Required |
| `device_id` | Stable Matrix device ID for the bot account. | Required |
| `access_token_env` | Name of the environment variable holding the Matrix access token. | `"MATRIX_ACCESS_TOKEN"` |
| `rooms` | Allowlist of Matrix room IDs (`!opaque:server` or `!hash`). | Required |
| `accept_dm_from` | Accounts (`@name:server`) whose direct-chat calls are answered. | None |
| `dm_auto_allow` | Accept a direct-chat invite from an account in `accept_dm_from`. | `false` |
| `display_name` | The bot account's display name, set at start when it differs. | Unset |
| `allow_unencrypted_rooms` | First-test switch permitting joins in unencrypted rooms. Keep `false`. | `false` |
| `membership` | Membership event shape: `"legacy"` (`org.matrix.msc3401.call.member`) or `"sticky"` (`m.rtc.member`, unverified). | `"legacy"` |
| `fallback_expires_ms` | Membership lifetime (ms) when the homeserver does not support MSC4140 delayed events. | `120000` |
| `jwt_mode` | `"homeserver"` (`get_token` via homeserver) or `"service"` (direct `lk-jwt-service`; requires `jwt_service_url`). | `"homeserver"` |
| `jwt_service_url` | Direct `lk-jwt-service` URL when `jwt_mode = "service"` (`https://` required off the house network). | Unset |
| `sfu_url` | Explicit LiveKit SFU signalling URL override; skips homeserver transport discovery (`wss://` required off the house network). | Unset |
| `membership_expires_ms` | Lifetime of a legacy membership write. | `14400000` |
| `delayed_leave_ms` | With delayed events, the homeserver removes the agent's membership this long after the agent dies. | `18000` |
| `restart_ms` | How often the delayed leave is pushed back; must be at most half of `delayed_leave_ms`. | `4000` |
| `sync_timeout_ms` | Matrix sync long-poll timeout. | `30000` |
| `resolve_wait_s` | How long a new participant may wait for its membership event to identify it. | `5.0` |

`fallback_expires_ms` must be at least `20000`.

Example snippet (for an initial unencrypted test only):

```toml
[participants]
adults = ["@alice:example.org"]

[matrix]
homeserver_url = "https://matrix.example.org"
user_id = "@librarian:example.org"
device_id = "LIBRARIAN"
access_token_env = "MATRIX_ACCESS_TOKEN"
rooms = ["!exampleRoomId:example.org"]
allow_unencrypted_rooms = true
membership = "legacy"
fallback_expires_ms = 120000
jwt_mode = "homeserver"
```

## 7. Running

Point the agent at your site configuration file via `LIVEKIT_AGENT_CONFIG` or `--config`.

First, validate the configuration without joining any call:

```sh
LIVEKIT_AGENT_CONFIG=/path/to/site.toml livekit-agent-matrix check
```

Or pass the config path directly:

```sh
livekit-agent-matrix --config /path/to/site.toml check
```

Any line starting with `FAIL` means the agent cannot work as configured. Fix every `FAIL` item before starting the service.

Once `check` passes with no `FAIL` lines, start the agent:

```sh
LIVEKIT_AGENT_CONFIG=/path/to/site.toml livekit-agent-matrix run
```

## 8. What You Should See

- **During `check`**: Reports what the agent would do for each allowlisted room without joining: whether the bot is joined to the room, whether it can send `org.matrix.msc3401.call.member` events, whether it would join unencrypted calls, warnings if `allow_unencrypted_rooms` is enabled or if delayed events are unsupported, and no `FAIL` lines.
- **On `run` startup**: logs the configuration warnings that apply (for example that `allow_unencrypted_rooms` is enabled, or that `membership = sticky` is unverified) and starts syncing only the allowlisted rooms (every room the account is in or invited to when `accept_dm_from` is set, since an invite is not visible otherwise). The delayed-events fallback warning is not logged here: it is logged when a call is joined.
- **When a call starts**: for an unencrypted room (the only kind joined today) a warning `joining the call in <room> UNENCRYPTED (matrix.allow_unencrypted_rooms = true, first-test setting)`, then `joined the call in <room>`. If the homeserver has no usable delayed events, a `WARNING ... no usable delayed events (MSC4140)` line is logged at join time. Encrypted rooms are refused instead (see below), so no joining line appears for them.
- **During the call**: the voice core logs `speaker <account> joined (ceiling <tier>)` and `speaker <account> left` as people join and leave, and one line per turn: `turn from <account> at <profile> (<n> chars)`. The words spoken are never logged. A failed turn is logged as `turn from <account> failed: <ErrorType>`. A participant in the call but in no membership event is logged with a warning and treated as unknown and restricted.
- **Wake word (on by default)**: in the agent config, `[agent] wake_word = "required"` (the default) makes a turn count only when it starts with a wake phrase (`wake_phrases`, default `librarian` and `hey librarian`; leading fillers such as "um" and STT variants such as "librarians" are tolerated, and the phrase is removed before the core sees the text; a phrase may be in any script, but in one written without spaces, such as Japanese, it counts only when the speech-to-text puts a space or punctuation after it). Setting `"off"` answers every utterance, and only an exact leading phrase (including two neighbouring words of a configured phrase joined, e.g. `SaySo`, but no plural, possessive, filler, or comma inside) is stripped. **What `"off"` risks**: television, side conversations, and background speech on a caller's microphone can trigger actions unless the core's addressed check is set to `"on"` with a real decision model, and even then an ambiguous line can still slip through (the check alone cannot be sure without a decision model). `[agent.wake_word_rooms]` overrides it per Matrix room id. A bare "Librarian" answers "Yes?" (unless more words follow at once) and opens a conversation: follow-ups need no phrase until `wake_idle_s` (default 20) of silence, or "stop" or "that's all" (the agent says "Okay."). Each speaker has their own window, and talking over a reply still cuts it. An identified, listed adult can switch the mode for the current call only by voice: "switch to always listening" or "use wake word mode". Nothing is saved: the next call starts from the config. Both modes send `turn_source` (`wake` or `followup`) so the core's addressed check runs. The start log prints which setting is in force and how to change it. The wake log carries counts only (`wake_gate event=wake wakes=N ignored=N ...`), never what was said, so false wakes can be counted afterwards.
- **Short spoken replies and "go on"** (core engine, on by default): a reply aims for `[agent] reply_target_max_words` (default 40) and is never longer than `reply_absolute_max_words` (default target + 8). A longer answer is cut at a sentence boundary with "Want me to go on?"; "go on", "yes" or "continue" speaks the next part without asking the model again, and anything else (or "stop") drops it. The rest is only spoken for the same account, at no higher access than the turn it came from, and only when a voice check, if the site runs one, passes (`reidentify_min_score`). Asking for detail, everything or a story raises the target to `reply_detail_max_words` (default 75). Both limits must be 5 to 2000 words. A game ruling is always spoken whole.
- **Timers are spoken into the call**: when a timer is due the core sends a `notify` and the agent says it in the call, then opens a short follow-up window in wake word mode. If anyone in the room who is not an adult is present (judged from the room's participant list, so a listener with no microphone counts, and an unknown participant counts as not an adult), the label is left out: "A timer is done."
- **What cuts a reply**: with `[agent] barge_in = true`, someone talking over a reply is only a candidate. The Silero speech model must call `barge_in_voice_ms` (240) of it a voice; the reply then falls silent (`barge_in_pause`, on by default, at most once per reply), and goes on where it was when no words come of it within 3 s; from `barge_in_verify_ms` (700) of speech on, it is transcribed, and the reply is cut only if it holds `barge_in_min_words` (2) real words. Fillers ("um"), sound tags, what the speech-to-text invents from noise ("Thank you.") and the reply's own echo do not count. A closing phrase ("stop", "stop listening", "that's all", "that's it", "all done"), also when repeated ("stop, stop!"), and a wake phrase cut a reply whatever the minimum is, in any `wake_word` mode. Words that are a run of the reply's own words never cut it, because they could be its echo: repeating part of the reply back over it ("the kitchen", over a question that offers the kitchen) does not interrupt, nor does "stop" while the reply itself says "stop". Other one-word answers over a reply ("yes", "seven") are ignored with the default of 2; "no, no" and "wait, wait" are two words and cut. What cut the reply is then handled as a turn, even if another reply starts before the speaker has finished. In wake word mode it still needs the wake phrase or an open conversation window: from anyone else it cuts the reply and is then dropped. A "stop" that cuts is then handled like any "stop", also when repeated: in `always` mode it reaches the core, where it ends a running game; in wake word mode it closes the conversation window ("Okay.") and leaves a game running. `barge_in_min_words = 0` cuts on energy alone. An answer begun as the reply ends needs only one real word, also when another reply starts right after it; two or more words that only repeat a part of a reply that asked nothing are taken for its echo.
- **Overlap and echo**: with barge-in on, speech that began and ended under a playing reply without cutting it (a murmur, the reply's own echo) is dropped, not answered later; an utterance that began before the reply started is kept. Speech that is almost entirely the reply's own words, heard over it, is treated as echo, in any script and also when it is transcribed after the next reply has started; an answer that picks one of the options a reply offered is not. Markdown a model writes is read as plain sentences ("1969. That was..." keeps its number; a real list loses its numbers).
- **Name in prompts**: a private-capable local model is told who is asking (the household member's name); a prompt sent to a hosted model or a non-private local model never contains it.
- **When everyone leaves**: `everyone has left the call in <room>`, then the voice core stops, the call membership is cleared, and `left the call in <room>` is logged.
- **When refusing a call**: Logs the specific reason, such as the room being end-to-end encrypted without key support or the bot lacking the required power level.

## 9. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| No `call.member` events seen | Bot is not joined to the room, the room ID is not in `matrix.rooms`, or clients are using Element Call mode 2.0 (sticky events only). | Verify the room ID in `matrix.rooms`, invite the bot (or join manually), and run `livekit-agent-matrix check`. Pin Element Call to compatibility/legacy mode (`org.matrix.msc3401.call.member`). |
| Legacy 1:1 call placed instead of an Element Call | Element Desktop/mobile defaults to `m.call.invite` in two-person rooms, which the agent ignores. | Use a group room (three or more members) or start the call explicitly as an Element Call; in a direct chat with the agent, only the latter works. |
| SFU transport discovery finds nothing (or returns a jwt-service URL in `homeserver` mode) | Homeserver does not serve `/_matrix/client/v1/rtc/transports` (which returns a list under `transports` with a `url` per entry) or `org.matrix.msc4143.rtc_foci`, or the deployment uses the legacy direct jwt-service layout. | Set `matrix.sfu_url` as an explicit SFU URL override (skips discovery), or set `jwt_mode = "service"` with `jwt_service_url` for the direct service layout. |
| Delayed events (MSC4140) unsupported | Homeserver `/versions` does not advertise `org.matrix.msc4140` (or `/versions` failed). | The agent automatically falls back to plain state events with a short `fallback_expires_ms` lifetime (default 120000 ms, refreshed while running) and logs a warning. Enable MSC4140 on the homeserver for crash-safe leave, or keep `fallback_expires_ms` short. |
| Call joins signalling but audio fails (especially remotely) | LiveKit media UDP/TCP port forwards are missing or blocked, or the advertised IP (`node_ip` in `[deploy]`) is not reachable by callers. | Forward the configured LiveKit UDP range (`udp_start`-`udp_end` in `[deploy]`, e.g., `50000`-`50200`) and TCP `7881` (the LiveKit `rtc.tcp_port` in the shipped `deploy/livekit/livekit.yaml.tmpl`), plus signalling on `7880` behind your TLS proxy. TURN is disabled in that template (`turn.enabled: false`); forward TURN ports only if you enable it. Set `node_ip` in `[deploy]` to the reachable host IP (e.g., `192.0.2.10` on LAN). |
| Signalling or homeserver connection rejected off the house network | Off the house network, `wss://` is required for the SFU signalling URL and `https://` is required for `homeserver_url` and `jwt_service_url`. | Terminate TLS at your reverse proxy and use `https://` and `wss://` URLs (`[remote] enabled = true` with a `public_url` is for remote clients, but it requires every room to be end-to-end encrypted, so it cannot be combined with the unencrypted first test). |

## 10. Rollback

1. Stop `livekit-agent-matrix` cleanly (SIGTERM or SIGINT). On shutdown, the agent stops the voice core and clears its call membership. After an ungraceful crash, the homeserver removes the membership via the delayed leave (default 18 s) or when `fallback_expires_ms` / event expiry elapses.
2. Stop and disable the `livekit-agent-matrix` service so it does not restart. Removing the `[matrix]` table alone makes it exit with a config error on every start. (To keep it running but refuse unencrypted joins, set `allow_unencrypted_rooms = false`.)
3. Optionally delete any unencrypted test room and revoke the bot account's access token. No other host state is modified.

## 11. Identity and Privacy Model

- **Account ceiling**: `[participants]` (`adults`, `teens`, `children`, `shared`) maps Matrix user IDs to the highest permission level that account may use. Voice recognition can only lower that ceiling, never raise it.
- **Restricted guests and shared devices**: Any participant not listed in `[participants]`, or whose LiveKit identity cannot be matched unambiguously to a single joined room member, is treated as a restricted guest. Accounts listed in `shared` (such as a room speaker or kiosk) must also be listed in `adults`, `teens` or `children` (config validation rejects them otherwise) and stay restricted regardless of that tier.
- **Unrecognized voices in a call**: In a call, somebody who says the wake phrase and is not recognised counts as the person whose account it is; what follows without the wake phrase and does not sound like that person gets the lowest rights of the account and the household's rule for unknown voices, and no private memory. Between two people who sound alike, during an introduction and for status questions the rules of `tests/test_joined_seams.py` hold unchanged. With the wake word `"off"` the account counts as before, behind the addressed check. When nobody's voice is saved for calls a caller uses their own account as-is; missing or unreadable profiles fail closed.
- **Calls with several people**: With `engine = "core"` and `brain = "core"`, when any account besides the speaker's is in the call (a microphone is not needed), the call is treated as a shared speaker: memories private to the speaker are not read out, also not by "forget". Alone with the assistant they are, for whoever may hear them. What the speaker says about such a matter is kept for them alone, and if they talked over something they had asked for alone, the next answer says only that it did not work, or that there is a result, and to ask again when alone. This goes by the call's list of accounts when a turn is answered. It cannot know who sits beside a caller or hears a speakerphone, who is there is asked again just before each part of a reply is spoken (somebody who joined gets to hear only that the answer is waiting), but what is already being played cannot be taken back, and it only holds back what is stored as private: a reminder, a timer's name or something the speaker says aloud is not.
- **Verified identity mapping**: `lk-jwt-service` assigns each LiveKit participant an identity, and the agent accepts all three forms it may have used: the current hash of (user ID, member ID), the legacy hash of (user ID, device ID, member ID) (both SHA-256 over a compact JSON array, unpadded base64), and the older plain `user:device` form. An identity that maps to more than one sender is treated as unknown and restricted. The agent resolves accounts strictly from homeserver-authenticated `sender` fields on room call membership events, never from display names or content claims. The account's room power level does not grant a ceiling.
- **Privacy**: Spoken transcripts are never written to logs (a turn is logged as the account, access profile and character count only). The Matrix access token is read only from its environment variable and never logged. Outbound Matrix HTTP calls are restricted to the configured homeserver and JWT service with redirects disabled, and `[llm] base_url` must remain on the house network unless `allow_hosted_llm = true` is explicitly set.

## Call recording (opt-in, one adult account)

Recording is off unless `ONMYSAYSO_RAW_AUDIO_DIR` and `ONMYSAYSO_RAW_AUDIO_ACCOUNT` are set. It stays on this machine, in a
directory only its owner can read.

- **Private and off-the-record modes do not stop it**. Those modes limit what the assistant
  remembers and sends elsewhere; the local recording still holds the audio, the transcript and the replies. To keep something
  out of it, leave the call or turn recording off first.
- It stops for the rest of the call when another account or a non-adult joins.
- `ONMYSAYSO_RAW_AUDIO_ACCOUNT=*` instead records **everyone in the call, children and guests too**, one file each, for a household
  that debugs together. Tell them. While the core saves requests (`debug.save_requests`), the log warns when this is not set.
- Child voice-training attempts are part of the same recording.
- Both settings are needed: a directory without an account, or an account without a directory, records nothing, and the agent
  says so at start (a directory without an account refuses to start). The start-up line says `call recording ON for 1 account`
  only when audio will be written: that needs `engine = "core"` with `brain = "core"`; with the shim brain or the session
  engine it says OFF. `livekit-agent-matrix run --require-recording` refuses to start, and `check --require-recording` fails,
  unless recording is on.
- Recordings older than 7 days are deleted when the agent starts, and when a recording starts or ends. Nothing deletes them
  while the agent is not running. If training on a call is not finished, create an empty file named `keep` in that call's
  directory; it is then never deleted until you remove the file. Nothing deletes a recording early after training.

With `brain = "core"`, an account that `[participants]` gives less than full adult access sends that ceiling to the core
with each turn: a teen gets the teen level, and a shared, child or unlisted account gets local answers and timers only (no lights, memory or web), with
a child's protections. The core never grants more than its own `attested_accounts` ceiling.

## Speech-to-text on Apple silicon

`apps/mlx-stt-server` serves an MLX transcription model to every client that speaks Wyoming. It has its own environment:

```sh
uv venv --python 3.12 ~/mlx-stt
uv pip install --python ~/mlx-stt/bin/python mlx-audio==0.6.13 ./apps/mlx-stt-server
~/mlx-stt/bin/mlx-stt-server --uri tcp://192.0.2.10:10301
```

Then set `host` and `port` under `[stt]` in each client's file to that address, and set them back to undo this. In Home
Assistant, add it as a Wyoming service and choose it in the voice assistant. The first start downloads the model (2.6 GB).

| `--model` | `--language` | Word hints | |
| --- | --- | --- | --- |
| `mlx-community/cohere-transcribe-2.0-8bit` (default) | `en` | Ignored (server logs it) | Fastest, and the only one we tried that stays silent on noise. |
| `mlx-community/Qwen3-ASR-1.7B-8bit` | `English` | Accepted as `hotwords` (read in source; not run offline through `mlx-audio`) | Fewest errors on children in our larger test; makes short words out of noise. |

Whisper models loaded through `mlx-stt-server` also accept hints as `hotwords` (read in `mlx-audio` 0.6.13 source; not run offline), and direct `mlx-whisper` accepts them as `initial_prompt` (run). The CPU server we install (`wyoming-faster-whisper` 3.13.0) ignores per-request word hints and reads only `language` from each request; its prompt comes from its own start option. With the default servers shipped today, household and personal word lists have no effect on recognition.

The language is fixed at the server; a client's own `[stt] language` changes nothing. There is no password: listen on one
address of the house network, not on all of them. The log has times and lengths, never words.

## Language, and how each person is talked to

These are in the core's own configuration (its JSON file), so they hold on every device:

```json
"language": "English",
"people": {
  "alex": { "style": "Answer in one short sentence, and only when an answer is needed." },
  "sam":  { "style": "A child. Use simple words and very short sentences.", "ask_first": true }
}
```

- `language` is the language of the model's replies, by name (not a code), English by default. The few fixed lines are English. A misheard foreign word is then answered in that language too.
  `null` answers in the language of the question. Speech-to-text has its own setting, which must match: `--language` of `mlx-stt-server`, `[stt] language` for a server that
  listens to its clients.
- `people` uses the `person` names of the devices and attested accounts. A name that nothing uses stops the start.
- `style` is added to the model's instructions as it is, also when the model is a hosted one: leave out what must stay in the house.
- `ask_first` asks what the person thinks before telling them something. Timers, devices, stories, and someone who is hurt are
  helped directly. "Stop learning mode" turns it off for half an hour; a plain "stop" does not.
- `memory` gives a child, who has none otherwise, a memory: what they say is stored for them alone. They cannot find what anybody
  else said, and nobody else is told what they said. It also puts their turns in the debug request log, when that is on. It changes nothing for a teen or an adult.
  Off the record, nothing is stored, but what was stored before can still be found, as for everybody. A fact about them that a seed file attributes to them is theirs too. With a Honcho memory zone, what they ask is
  sent there as a search, but their words stay in the local log; an Azure zone keeps none of their words. A people file with `store_children = false` keeps nothing of
  those it lists with `profile = "child"`. When the people file gives the device to somebody else than the core's settings do, the child gets no memory. It works on a room
  device that does not lower the child itself; a child listed in `[participants] children` of the Matrix bridge is sent as `restricted` and gets no memory there yet.
- `style` and `ask_first` are preferences. They never change what a person may do. A voice that is not recognized, or does not match
  the adult or teen account it speaks for, gets none of them. A child's account keeps its style: it has the least permissions anyway.

## Upgrading: the core is now the default brain

`[agent] engine` and `brain` now default to `"core"` (the old `engine` default was `"session"`), and the core brain requires a
`[core]` section. A configuration with only `[llm]` stops loading with "brain = 'core' requires the [core] section". Either
add `[core]` (url, device_id, token_env), or keep the old behaviour under `[agent]`: `engine = "session"` with
`brain = "shim"` for the `livekit-agent` worker; `livekit-agent-matrix` always runs the core engine and needs only
`brain = "shim"`.
