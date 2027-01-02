# core-py

The Python household core (`endpoint.py --config PATH` runs `core-py/household/` in-process over `apps/web-client`). Why Python: [`docs/DECISIONS.md`](../docs/DECISIONS.md).

| File | What |
|---|---|
| `endpoint.py` | the client-protocol endpoint over `apps/web-client` (`uvicorn`, `websockets`, `onmysayso_protocol`, `onmysayso_memory`). With `--config PATH` it runs household mode; without `--config` (or with `--fixture-devices`) it serves the canned fixture-device replies |
| `household/` | in-process household runtime for `endpoint.py --config`: config-file devices and constant-time SHA-256 token auth, `TurnAccess` ceiling enforcement, `Agent` over abortable `OpenAIToolChat` (local + optional hosted), `HaClient`, `LogMemory` + bounded 8-turn per-connection history, and SQLite-persisted timers |
| `tests/` | unit, gateway, policy, spec-vector, seeded-defect, and household-turn tests for `household/` |

Run (repo root, `unset UV_ENV_FILE` first; `PY` is the repo venv's python):

```
PY=$PWD/.venv/bin/python3
uv run pytest tests/conformance/client_protocol --server-cmd "$PY $PWD/core-py/endpoint.py --port {port} --log-level info" [--clean-path --slow]
uv run pytest tests/conformance/household       --server-cmd "$PY $PWD/core-py/endpoint.py --port {port} --config {config}"
uv run pytest core-py/tests -o addopts=--import-mode=importlib
```

## Other machines

By default the core listens on 127.0.0.1. To let clients on other machines connect, wherever the core runs, choose one:

- **A certificate of its own**: `endpoint.py --config household.json --host 0.0.0.0 --tls-cert cert.pem --tls-key key.pem`. The core
  does not listen beyond its own machine without one. It reads the files at start, so restart it after a renewal. The port then
  speaks TLS only, so clients on the core's own machine need `wss://<name on the certificate>` as well. With one address of its own
  instead of `0.0.0.0`, the installer's health check (which asks 127.0.0.1) reports the core as down.
- **A TLS proxy on the same machine** (Caddy, for example) in front of the default address. It must pass `X-Forwarded-Proto` and
  `X-Forwarded-For`; only a proxy on the same machine is believed. Without `X-Forwarded-For` every client counts as this machine, and
  wrong tokens are not slowed down. For a core that the whole internet can reach, choose this: a proxy also limits idle connections.

Clients then use `url = "wss://<name>:<port>/ws"`, with the name that is on the certificate. For a private certificate authority, start
the client with `SSL_CERT_FILE`. A web page reached by another name needs `--allow-origin https://<name>:<port>` (without the port when it is 443, as behind a proxy). An address that keeps sending
wrong tokens for a device is slowed down for that device. A device token opens the core to whoever holds it: use a long random one (`openssl rand -hex 32`) per
device. The speech and language model servers have their own addresses and are not covered by this.

## Household mode

Passing `--config PATH` to `endpoint.py` switches from the canned fixture-device mock (explicitly selectable with
`--fixture-devices`) to the in-process household brain (`core-py/household/`):

- Secrets: `llm.api_key_env`, `hosted.api_key_env` and `ha.token_env` name environment variables (an unset or empty one stops startup; never put a key in the config). Literal `api_key`/`token` still work for fakes; setting both is an error. `ha.via_curl: true` sends HA requests through `/usr/bin/curl` (a launchd Python may be refused the LAN by macOS).
- Loads paired devices (constant-time SHA-256 token verification), local/hosted OpenAI-compatible endpoints, HA REST
  config, `turn_deadline_s`, `time_scale`, and `state_dir` from the household JSON config.
- `llm` is any server that speaks the OpenAI chat format, in the house or outside. Turns not allowed to `hosted` go to `llm`
  whether or not `hosted` is configured (without private memories unless `llm` is private-capable); speech recognition is separate.
  (`hosted`, a second model beside `llm`, is only for turns the access rules allow outside.)
- `llm.private_capable` (optional boolean, omitted = inferred via `onmysayso_client.settings.on_house_network` on `llm.base_url`):
  when `false` (or when `llm` is on a public host / full domain without `private_capable = true`), private memories are withheld from
  prompts **and** `memory_search` tool results on every turn (including normal turns), follow-ups inside teen or private conversations
  lose earlier turns. So do ordinary adult turns once the speaker has any private memory, so "turn it off" or "what did I
  just say?" may not resolve; that is a known price. The system prompt omits the speaker's identity line, and private / off-the-record turns speak an explicit warning
  that the turn goes to a model that is not marked private. On non-hosted turns, core-internal forget finds and removes the
  person's own private records only when that person may read them: a teen, a child with a memory, or an adult with `read_private_memory`,
  and only in a voice that is not just assumed. It then marks the exchange private. With an assumed voice it says that the voice is the reason.
  Hosted turns never search private records in forget. An assumed voice also gets none of the earlier turns of the conversation that were
  kept for one person alone, so a teen's short "and tomorrow?" may not be understood; that is a known price.
  Set `private_capable = true` explicitly for a private endpoint on a full domain name or `.ts.net` host.
- `headers` and `body`, in `llm` and `hosted`, hold what one server wants besides the usual, so that no provider needs code of its own: a
  field in `body` is added to each request, and `null` leaves a usual one (`reasoning_effort`, `chat_template_kwargs`, `thinking`,
  `temperature`, `max_tokens`) out. By default thinking is turned off with `reasoning_effort: "none"` (plus
  `chat_template_kwargs: {"enable_thinking": false}` for private-capable servers (including servers on the house network), or
  `thinking: {"type": "disabled"}` for DeepSeek on OpenCode); if a server answers 400/422 rejecting those default fields as unknown or
  invalid, the request is retried once without them, and they are remembered as dropped for that endpoint only after the retry succeeds. Nothing secret belongs
  here: the model's key goes in `api_key_env`, and with `debug.save_requests` the body, and whatever the server repeats, is saved as it is.
  OpenCode Go: the decision model works with a Go key; Go's chat models do not work as `llm` or `hosted`, because Go refuses chat requests
  without a session ID and the core sends none of its own (see [renting the models](../docs/HOSTED-MODELS.md), with its cautions about the terms).
  A gateway such as LiteLLM can stand behind either address; the core does not need one.
- `stt` and `tts` (optional): the speech servers for the web page's microphone, written as in a satellite's file, for example
  `"stt": {"host": "127.0.0.1", "port": 10300, "language": "en"}` and `"tts": {"host": "127.0.0.1", "port": 10200, "voice": "en_US-lessac-low"}`.
  They are Wyoming servers. What is said to the page goes to `stt` on every turn, private ones too, and what it is answered goes to
  `tts`. Without `stt` the page is told it cannot be heard (typing works); without `tts` the answer is only written. A web page's
  voice is not told apart from any other: it has the rights of the device entry it connects with, the same as typing. A satellite
  does not use these (it hears and speaks by itself).
  **The installer writes both** from the speech servers your site file places (the core's `stt_server` and `tts_server`, `auto` by
  default), so web voice is on after a normal install. Sound goes to exactly the addresses configured, as it does from a
  satellite: nothing checks that they are in your house. Set `stt_server = "none"` and `tts_server = "none"` to turn it off, or
  `"HOST:PORT"` to use another server. A server you wrote into `household.json` by hand is kept. A speech server that listens on
  its own machine only (`bind` 127.0.0.1) is left out when the core runs on another machine. `endpoint.py --check` says whether web
  voice is on and whether each server answers. `onmysayso verify` has a `web_voice` line too, but it runs as a satellite, so it
  needs a gateway device and its config; with only the web page, use `--check`. The rate of the spoken reply is the one the
  server sends; `sample_rate` in `tts` is not used here.
- `timezone`: name such as `America/New_York`, for alarms and reminders (default: the name of this computer's zone; `endpoint.py --check` says which is used).
- `books` (optional; off when omitted): the owner's ebooks, found by name and read aloud on the device that asks (a call, a computer satellite). Keys: `owner`, `other_adults`, the sources below, and `tts`/`voice`.
  - **Booklore (its REST API):** `url` (`http://<host>:8083`), `user`, `password_env` (all three; an account that signs in only by a shared sign-on has no password here: use `opds`; the variable named holds the password). Plain http only to this machine or a private address. Places are Booklore's (web reader and KOReader).
  - **Calibre:** `calibre`, the library folder (the one with `metadata.db`). Opened read-only; only books with an EPUB.
  - **An OPDS catalog:** `opds` = `{"url", "user", "password_env"}` (`user` and `password_env` left out for an open catalog). For Booklore: `http://<host>:8083/api/v1/opds` with one of Booklore's OPDS users; Calibre-Web and the Calibre server serve OPDS too. Over HTTP Basic: the EPUB of a book, else its MOBI or AZW3 (a book with neither is found and said to be unreadable); links to another server are not followed; feeds (5 MB, 200 pages) and files (50 MB) are bounded. The catalog's search is used when it offers one, else the section ending in `/catalog` (or everything) is walked and kept for ten minutes. OPDS keeps no reading places and cannot say what is being read: SaySo lists those it has opened or found a KOReader place for.
  - **KOReader sync (the reading place):** `koreader` = `{"url", "user", "password_env"}`, for Booklore `http://<host>:8083/api/koreader` with the login the KOReader device uses, which may be the same as the OPDS one or another. Each book is matched by a hash of its file, so the source must hand out the same bytes the device has. **This login's place goes before every source's own** and is read for all sources and written for EPUB files. For MOBI, AZW3 and converted copies it is only read, by percentage (starting a few sentences early), and reading starts at the later of it and SaySo's own place: there is no position to give the device. It is never moved back (positions in the text are compared; a position of the device that cannot be found in the file, or one it counts as more than 15 percent further on, is left as it is, and the place is then not said to be saved): a book read again from the start leaves it alone until the reading passes it. The source's own place (Booklore's web reader under the `url` login, or SaySo's file) is still saved as well. The sync protocol cannot list books, so one read only on the device is known once it has been asked for by name.
  - **MOBI and AZW3** are read as they are. One that cannot be unpacked here (Huffman-compressed, unusual) is converted into a private EPUB copy by Calibre's `ebook-convert` when that is installed on this computer (GPL-3.0, run as its own program, not bundled; 60 s and 50 MB at most; the last 5 copies are kept in `state_dir/books-converted`). The original is not changed, a protected (DRM) book is refused, and without the converter the answer says so. The place of a converted book is kept by SaySo. Calibre libraries and the ebook folder still list EPUB only.
  - **A book that is also an audiobook:** "read me X" is the book, "play the audiobook of X" the audiobook. Anything else ("play X") says where you are in each and offers the one used last (a KOReader sync today beats an older listening place); with neither started, it asks which. A plain "play X" is music first: the owner's books are looked at only when no music (or, for an audiobook of that name, no music of exactly that name) is found, then asked about and nothing downloaded. The owner's books come into this only on an owner's turn, for the device that asks, and a reply that tells of them is kept private.
  - When Booklore cannot say where you are in a book, it is not started, and you are told.
  - Each login has its own secret; put only the variable's name in the file. Plain `http` is accepted only for this machine or a private address.
  - **A folder of EPUB files:** nothing to add here: it is `media.ebooks.folder` (see `media`) of the place.
  - Sources can be combined; a book held twice (same title and authors) is offered once, the copy being read first. Calibre and folder places are kept by SaySo in `state_dir`. Links that lead out of a folder are ignored.
  - Reading aloud needs a `media` section, and a Wyoming voice server: `tts` (`{"host", "port"}`, optional `voice`), else that of `media.ebooks`. Without either, only "where am I in my book" and the like are answered. Book text goes only to that server. Booklore files are downloaded to `state_dir/books-cache` (private, 50 MB each, the last 5).
  - `owner` is the person (of a device or attested account) whose books these are, and only they are answered. `other_adults` (default `false`) lets every identified grown-up hear them. With neither set, nobody is answered and the startup log says so. Teens, children, guests, unknown voices, private turns and turns that may be the television are never answered. **A satellite takes the owner only when voice recognition knows the voice**; in a call or chat the account is enough. A `books` policy script can decide otherwise.
  - What happens: one book of that name that is being read starts at once. One never started, or only resembling the name, is asked about first; several are listed, those in progress first. A finished book is read again only after a yes, which says the saved place moves back; otherwise a saved place never goes back. With a source not answering, nothing is started unasked. The place is saved as heard: on pause and stop, about every three minutes, and when the device goes away.
- `weather` (default `{"source": "auto"}`, no place): `source` is `"auto"`, `"home_assistant"`, `"open_meteo"`, or `"off"`; `place` is `{"name": "...", "latitude": ..., "longitude": ...}`; `units` is `"metric"` (default) or `"imperial"` (Fahrenheit and miles) and is for Open-Meteo, because Home Assistant answers in its own units. With `"auto"`, Home Assistant is used when configured and answering with usable weather, otherwise Open-Meteo if `place` is set (without a place, nothing leaves the house and the assistant says what to set). Only coordinates rounded to one decimal (~10 km), forecast days and units are sent to `https://api.open-meteo.com/v1/forecast` (fixed host, no redirects, 200 KB and 2.5 s overall deadline including body reads, cached 10 minutes) — never who asked or the words, and never on private ("off the record") turns (which use Home Assistant when it has the weather, and otherwise say in one sentence that Open-Meteo needs the internet). Ordinary turns of children, guests and unknown voices may still get the weather. Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0).
- `decisions` (default `{"router": "auto", "routes": every built-in group, "target_picker": "model"}`):
  - `router`: `"auto"` (default — uses hosted `gemini-decision-2` via OpenCode Go when `OPENCODE_GO_API_KEY` or `OPENCODE_API_KEY` is set, else `decisions.local` when configured, else none with a startup `WARNING`), `"gemini-decision-2"` (explicit hosted; missing key fails startup), `"local"` (explicit local; missing `decisions.local` fails startup), or `"off"`.
  - `routes`: built-in skill route groups (default: every one, `BUILTIN_ROUTE_NAMES` in `onmysayso_tools/builtin_routes.py`; `[]` for none).
  - Free words (a note, a search query, a dish name): code offers trimmed versions of what was said and the decision model picks one or none; it never writes text. By default a web search is still searched and summed up by the chat model; `skills.web_lookup.read_first_result: true` has a request that asks for a search answered by reading out the first result, with no chat model. A saved note is spoken by the route only when the request plainly asks for a note; anything else, or no note found, goes to the chat model, which also searches past conversation. A note is saved as said only when it stands on its own (no "it", "my", "there" or "tomorrow"); otherwise the chat model words it. Questions about what was done and refusals ("did you…", "no need to…") are never acted on by a route.
  - `target_picker`: `"model"` (default; sends eligible light and device names to the active decision backend) or `"exact"`.
  - `addressed_run`: `"parallel"` (default; when `addressed` is `"on"`, overlaps the addressed-check model call with the first skill-route model call, holding the route result and acting on nothing until the verdict returns; an ignored verdict cancels the route call and discards its result) or `"serial"` (check first, route only if answered; saves one call on ignored turns). No effect when `addressed` is `"off"` or `"log"`.
  - `skill_order`, `skill_words`, `offer_timeout_s`: plain settings for overlapping skills — tie-break order of skill names (`[]`), household words mapping a phrase to a skill name (`{}`), and shared dry-run deadline in seconds (default `0.8`). `endpoint.py --check` prints an overlap report whenever registered skills clash and is silent otherwise.
  - `unsure_wake` (policy decision, configured under `policy.decisions`): applies when `addressed` is `"on"` and a wake-word turn falls below `addressed_wake_threshold` inside the band `[max(0.15, threshold - 0.15), threshold)` (empty when `threshold <= 0.15`, so the default `0.05` stays silent for everything below it). Its three answers are `"ask"` (built-in default inside the band: replies `"Was that for me?"` and, if the same speaker answers `"yes"` on the next turn within 60 seconds, answers the original sentence), `"silent"` (ignore; also the fail-closed fallback if a policy script errors), and `"answer"` (answer directly).
  - `local`: optional `{"url": "...", "model": "...", "api_key_env": "..."}` OpenAI-compatible choice endpoint (must be on the house network unless `private_capable = true`). When configured (and `router != "off"`), turns that must not go to a hosted model (kept at home, from a device or client set to private or off the record, guest, child, teen or unknown) are routed here and never sent to the hosted decision model. Saying "just for me" or "off the record", and private memories in the conversation, do not make a turn one of these.
  - **Privacy:** the hosted decision model (`gemini-decision-2`) receives a recognized adult's requests, also ones said "just for me" or "off the record" (the words only, never the memories saved as private). It gets nothing kept at home or from a device or client set to a privacy mode, and nothing from guests, children, teens or unknown voices. Startup logs one line stating which backend routes what and where words are sent.
- `wait_line_after_s` (default 1.0, 0 = never): in a voice call, a tool still running after this long with nothing said yet in
  the turn gets one short general line ("One moment, please."); a program that starts a sleep that long gets it at once.
- `programs` (absent: the model has no `run_program`): `max_tool_calls` and `max_instructions` limit every program. One that is
  asked for by an identified person on a normal turn is waited for while it is busy. It goes on after the turn when it starts a sleep
  that would end later than `foreground_s` (default 4, never more than half of what is left of the turn; twice this while it has only
  looked something up), or when the turn has to end. All of it, the part in the turn included, may take `background_s` (default 600,
  also when `max_runtime_s` is longer; 0 = it ends with the turn), and at most `background_per_person` (default 2) go on at once. One
  that may not go on stays in the turn if its sleep fits there. The core itself says that it has started, and from then on an error
  or the deadline of that turn does not end it; interrupting that answer does, and is told. "Stop", "stop that" and "cancel that" end
  it, after a game being played or the learning mode had its turn, also when music is playing: the core does not know that. "Stop the
  music" is for the model, which is told what runs and can end it (`stop` of `run_program`). Things stay as the last step left them.
  Every later step is decided anew: a demoted speaker does not go on acting, and locks and covers are refused. A step that fails or
  is refused ends the program, and the person is told. A normal end is silent if anything was changed; otherwise they are told what
  the program printed, or, when it may be private, only that it is done. All this is said on a connection of that person, now or
  within an hour, and never on the house speaker, whatever `announce` says. Programs are in memory only: a restart ends them without
  a word, and closing the connection they were asked on (hanging up) ends them too, which is told on the next one. For guests, and
  with `background_s` 0, a program ends with its turn, and `max_runtime_s` and `max_sleep_s` are its limits.
- `questions_stop` (`pause` by default, or `end`): what "stop", "that's all" or "stop the game" does to a game of questions
  being played. Paused, the score is kept and nothing said is a move until "continue the game"; "end the game" ends it, and so
  does hanging up or an idle hour. A bare "continue" is the game's for three minutes if nothing else was asked for; after that
  the model works out what it is about, and asks when it is not clear.
- `places` (optional; see `docs/examples/household.places.example.json`): maps place names (`[a-z][a-z0-9_-]*`, up to 32 characters) to `{"ha": {...} | null, "media": {...} | null, "weather": {...}, "timezone": "IANA/Name", "until": "YYYY-MM-DD"}`. Each device may set `"place": "<name>"` (defaults to `"home"`). Do not set top-level `ha`, `media`, `weather`, or `timezone` alongside `places`. Without `places`, top-level `ha`, `media`, `weather`, and `timezone` form the single `"home"` place and every device belongs to it. Startup fails with a plain message if a device names an unknown place, if a place has no devices, or if `media` is set without `ha`.
  - People (names, rights, memory, style, models) are shared across places; each place has its own Home Assistant client, home tool, media tool, speaker quieter (with its own `quiet-players-<name>.json` and `ebook-places-<name>.json` state files; `"home"` uses `quiet-players.json` and `ebook-places.json`), weather settings, and timezone (used by `get_time`, alarms, reminders, announcements quiet hours, and `until` checks).
  - A place with `"ha": null` has no global fallback: no home, light, media, lock, or `ha_state` tool is offered (to the model, in code, or to the skill router), and asking to control devices, lights, locks, or music there replies `"I can't control anything here."`. Weather is still offered there when the place configures Open-Meteo (`weather.source` `"auto"` or `"open_meteo"` with `weather.place`).
  - Policies for `turn_access` receive a required `place` fact with the device's place name; by default rights are the same across places, and locks/covers of another place are never reachable.
  - When multiple places (or a non-`"home"` place) are configured, the system prompt names the current place so memories about the home itself are not stated as if they apply there.
  - After a place's `until` date (inclusive; refused starting the next calendar day in the place's timezone, or host local date if unset), devices of that place are refused at WebSocket connection with a plain reason and a warning log line; no data is deleted.
  - Follow-up device state (last devices, open forms, room questions, stored offers, recipe cursors, and timers), room announcements, and reminder delivery targets are scoped to the caller's place so they do not cross places. With `announce.mode` other than `"ws_only"`, Home Assistant announcements require a `"home"` place with `ha` and only announce timers, alarms, and reminders for `"home"` devices.
- `ha` (used when `places` is absent) and `media` (absent: the model has no `media` tool): maps lowercase room names in `media.speakers` to Home Assistant
  `media_player` entities, with `default_room`, `max_volume` (default 70), `volume_step` (default 10), optional `aliases`,
  optional `audiobookshelf`, optional `ebooks`, optional `tv`, and `music.backend` (`"none"`, `"plex"`, `"spotify"`, or `"music_assistant"`). With
  `tv`, each entry maps a room of `media.speakers` to `{"player": "media_player.x", "input_sensor": "sensor.y"}` (both optional,
  at least one) so a speaker that doubles as a TV's sound is treated as in use only while the TV is active: with `player`, only
  `"playing"` or `"buffering"` (or `"on"`, where `input_sensor` decides if given, else in use) count as in use, `"paused"`,
  `"idle"`, `"standby"` and `"off"` mean free (unless `input_sensor` is also given and reports a compressed format, such as
  Dolby Digital from a console on the same TV; plain PCM does not count, a paused box can keep it going), and unreadable or
  unavailable means in use; without `player`, `input_sensor`
  replaces the guessed `sensor.<speaker>_audio_input_format`; without either, a missing (404) sensor is reported as the missing
  `media.tv` setting rather than as a TV playing. A non-TV line input stays refused. With
  `"music_assistant"`, playback looks up the room's speaker via Home Assistant's template API to confirm it belongs to the
  `music_assistant` integration and get its `config_entry_id`, calls `music_assistant.search` (`?return_response`) for the
  requested artist, album, track, playlist, or radio item, then calls `music_assistant.play_media` with the matched URI and
  `media_type` (`enqueue: "replace"`). Pause, resume, stop, next, previous, volume (clamped to `max_volume`), and
  now-playing use the same `media_player` actions and speaker checks as the other backends. Because a search may reach an
  external streaming provider linked in Music Assistant, it is refused on turns without `WEB_EGRESS` or with private
  conversation context; child, unknown-voice, and private/off-the-record turns cannot use `media` at all, and guests
  cannot play or resume audiobooks. When starting playback from a room without a speaker (or when an unknown place is
  named), the core asks before playing on the default speaker (policy decision `media_room`) and runs the stored play
  call on a whole-sentence yes within a minute; a follow-up yes uses the asking turn's rights only when it is lowered,
  a follow-up, not private, and `voice.nearest` is empty or `voice.how` is `"session"` (on the same account, where the
  picker only sets `nearest` for that account's own voice) — otherwise it keeps only its own rights (for the same
  reason as `hearing.py`: a child's "yes" right after an adult must not run as the adult).
  Books play on the device that asked: a call, a computer satellite, an ESPHome device with a media player, and in a room of the
  house without a speaker. The core fetches an audiobook itself and hands the device a short-lived address of its own, from the saved
  place on; the place is saved from what the device says was heard. `ebooks` is `{"folder": "/books", "tts": {"host": "tts.lan",
  "port": 10200}}`, with an optional `voice` and `sample_rate` (24000): the `*.epub` files below `folder` (a link that leads out of `folder` is no longer followed, for this and for the owner's books: put the file itself there) are read aloud with that Wyoming
  speech server, which gets the text of the book, on those devices only. An ebook is offered ("Shall I read it to you?") when there
  is no audiobook of that title, and a copy-protected one is refused. Music plays on the house speakers only; asked for on such a device, or
  from a call without naming a room, the answer says so.
- `policy` (absent: every policy decision uses `"builtin"`): optional `"dir"` (policy directory, relative to the config file or absolute) and `"decisions"` mapping a decision name (`turn_access`, `hosted_allowed`, `hosted_voice`, `model_route`, `memory_reads`, `memory_visibility`, `memory_start`, `memory_keep`, `ask_first`, `open_question`, `unsure_wake`, `skill_choice`, `alarm_stop`, `announce`, `listening_media`, `media_room`, `remind_others`, `carried_yes`, `stt_hints`, `mistake_capture`, `books`, `list_access`, `calendar_access`) to `{"engine": ..., "file": ..., "delegates": [...]}`. Built-in engines are `"builtin"` and `"lua"` (sandboxed Lua 5.4, example in `docs/examples/hosted_allowed.lua`); unknown keys or decisions, duplicate JSON keys inside `policy` (or a repeated top-level `policy` key), unavailable engines, missing/unreadable files, paths leaving `policy.dir` (including through symlinks), unknown delegates, and delegation cycles stop startup (and `endpoint.py --check`) before listening. In Lua, "none" is written two ways. In the facts passed to `decide(facts)` a missing value is `nil` (for `turn_access`, test `facts.turn_source == nil`). Reading a name that is not a fact of that decision, such as a misspelled one, is an error and falls back closed; so is reading an unknown field of what `delegate(...)` returned. In a result, from `delegate(...)` or from the script, it is the host's `null` value (for `turn_access`, test `r.person == null`; `null` is truthy, so `if r.person then` is not a presence test). A script's result must state every outcome field, with `null` for none; a field left out or set to `nil` falls back closed. Facts passed back into `delegate(...)` may leave an optional field out, which keeps its current value; pass `null` to clear it. Validation failures in any `delegate(...)` path fall back closed instead of raising out of `PolicyDispatcher.decide`. For `turn_access`, gateway voice turns also pass `place` (the device's configured place name, `"home"` by default) and three facts: `playing` (boolean: whether a watched `[while_playing]` source is playing or lingering), `turn_source` (`"wake"`, `"followup"`, or `nil` for a button press or non-voice turn), and `voice_recognized` (boolean: whether this turn's voice matched an enrolled profile). When `playing` is true, `turn_source` is `"wake"` or `"followup"`, and `voice_recognized` is false, the built-in `turn_access` drops all capabilities that change anything (devices, memory, timers, programs) and clears speaker identity so only questions may be answered and open questions or confirmations are not answered; a household script can choose otherwise.
- Open question handover (`open_question` policy, narrowing only, facts carry no words): **what was just said aloud at this microphone may be repeated to whoever answers there; nothing else, ever.** Only the last sentence of the assistant's reply ending in `?` (never the prior user utterance, earlier sentences, or who was asked) is repeated, and only on a `followup` turn whose `turn.start.spoken_question` (at most 200 chars, sent by voice satellites only when really spoken to the end — never after truncation/`"Want me to go on?"` or barge-in, never by Matrix or web chat) matches it ignoring case and punctuation. Hosted models get the question only if that same endpoint wrote it or every text it was made from was allowed there; a local, private-capable model may get it. Ordinary memory reads on the first turn do not block it; private/off-the-record turns, private records in context, core-made private readouts, guests, pending forget/change confirmations, and active games still block it. Cleared by wake/button `listen.start`, `listen.end`, disconnect, a cancelled turn, forgetting, another turn in between, or 60 s.
- `mcp` (absent: none): tools of MCP servers, see "Tools of MCP servers" below.
- `debug` (`{"save_requests": true, "keep_days": 7}`, off by default): saves the exact request of every chat model call and its raw
  answer in `<state_dir>/request-log/`, one line per turn, so that an odd turn can be replayed. **It holds what people say.** A
  turn that memory may not keep (off the record, a guest) is not saved, nor are the turns after it while it is still in the
  recent conversation (8 turns). The hosted questions judge is not saved. Files are readable by this user only and are deleted
  after `keep_days`, checked every hour; "forget that" does not remove anything from them. Each line says whether the turn was private (`mode`, `private`), so that a viewer can leave it out; so is every turn that memory keeps for one person alone, as a teen's. `"save_everyone": true`
  also keeps the turns of guests, of voices that are not recognized and of speakers without the permission to write memory, for a
  household that is debugging and has told the people who can be heard. Off-the-record turns are never kept, nor what was said
  where a memory zone keeps nothing of the kind.
- `tool_shadow` (absent: off; `{"url": "http://127.0.0.1:18080/v1", "model": "qwen3.5-4b"}`, optional `api_key_env` and
  `timeout_s`, default 10): a **log-only** trial of a small model that picks tools, to see on a household's own turns whether it
  could take some of them from the chat model. The `url` must be an address on the house network; no setting makes another count.
  After the chat model has finished a turn that neither code nor the decision model answered, the command and the tools the chat
  model was offered (their descriptions name devices) go to it under a short fixed instruction. Nothing it says is run or
  spoken. One `core_tool_shadow` line in the service log records the tool names it picked, `abstain`, `ms`, the tools the chat
  model ran and whether the two sets are the same (`agree`): never what was said, and no arguments. One question at a time; a
  turn that finds it busy logs `busy`. It never sees an off-the-record turn, a turn that did not finish, or the recent
  conversation, so "make it ten" will disagree. "Private" and "keep it at home" turns are shown to it: it is at home, and the
  line holds no words. It is asked after the chat model and not beside it, because on one GPU they slow each other; a
  follow-up that comes at once can still overlap.
  - **Server**: any OpenAI-compatible one with tool calls and thinking off. Measured with Qwen3.5-4B 4-bit (Apache-2.0) and
    `mlx_lm.server` 0.32.2 on an M1 Ultra: about 4.4 GB of memory. With 21 tools already seen by the server, a call took p50
    0.57 s, p90 1.35 s and leaving a turn alone p50 0.28 s; with another model busy on the same machine, 0.76 / 1.73 s and
    0.38 s. A set of tools it has not seen takes 3 to 4 s. On unguarded made-up requests it also acted on 5 of 20 that asked
    for nothing, so its picks are for reading, not for running.
- "Forget what I said about ..." changes nothing at once. The core reads out the closest things that this person said and asks, and
  only a plain yes in the very next turn, within a minute, forgets those texts, and past talk that says one of them word for word. Neither the
  question nor the yes is the model's. More than five at once are refused, and so is a search that could not reach every store. In
  the local log they are hidden for good, not erased from the file; in Honcho a conclusion is deleted and a message is marked.
- Resolves each device's ceiling into a `TurnAccess` (`onmysayso_voice.speakerid.access`) in one place and enforces it
  for hosted routing, memory visibility, offered tools, and call-time tool dispatch.
- Runs `onmysayso_tools.agent.Agent` in a worker thread with abortable HTTP connections (so `turn.cancel` completes
  within 200 ms and `turn_deadline_s` ends hung turns with `reply.done{error}` without closing the socket).
- Persists memory in `state_dir/memory.sqlite` (`LogMemory`) with bounded 8-turn per-connection history and timers in
  `state_dir/timers.sqlite` (marked fired in SQLite before delivery; `off_the_record` persists nothing under `state_dir`).

### Example configuration (`docs/examples/household.example.json`)

JSON cannot hold comments, so each field in [`docs/examples/household.example.json`](../docs/examples/household.example.json) is explained here. It configures one all-hosted chat model, one room/speaker (`kitchen`), two made-up adults (`Adult One`, `Adult Two`), one child (`Child One`), and one `unknown` slot for unrecognized voices. It contains no real addresses, names, or keys (environment variable names only).

Before running `endpoint.py --config household.json --check`, copy the example, replace the placeholder values (including a writable `state_dir`, because `--check` initializes `state_dir`), and export every variable named by `*_env`:

```sh
cp docs/examples/household.example.json household.json
python3 -c 'import hashlib, secrets; t = secrets.token_urlsafe(32); print("token:", t); print("sha256:", hashlib.sha256(t.encode()).hexdigest())'
export LLM_API_KEY="replace-with-your-key"
export OPENCODE_GO_API_KEY="replace-with-your-key"   # the decision model; not needed with a local one
export HA_TOKEN="replace-with-your-ha-token"   # optional only if you remove ha.token_env while ha.dry_run is true
uv run python core-py/endpoint.py --config household.json --check
```

`endpoint.py --check` validates the JSON schema, checks that every named `*_env` variable is set and non-empty, and performs read-only checks on any configured `mcp` servers and any non-`"none"` `media.music` / `media.audiobookshelf` backend. It also sends one short test request to `llm`: a refusal (a wrong key or model) is a `PROBLEM`, a server that cannot be reached is only reported as `could not be checked`. With `media.music.backend: "none"` and `ha.dry_run: true` it does not contact `ha`, and it never tests the key of the hosted decision model.

| Key | In the example | What it does (and default when omitted) |
|---|---|---|
| `version`, `state_dir` | `1`, `"/var/lib/onmysayso"` | Required schema version (`1`) and directory for `memory.sqlite`, `timers.sqlite`, `gateway-demotions.sqlite`, and optional `request-log/`. |
| `turn_deadline_s`, `time_scale`, `language`, `wait_line_after_s` | `20`, `1`, `"English"`, `1.0` | Turn timeout in seconds (default `3.0`), clock multiplier for tests (default `1.0`), reply language (`null` answers in the question's language). "private" and "off the record" are recognised in English only, whatever this says, and there is no setting for other words (see `SECURITY.md`); with a named answer language other than English, voice clients speak replies as written instead of spelling out times, money and units in English words (with `null` they still spell them out, as with English), and wait-line delay (`0` disables it). |
| `devices` | 1 gateway (`kitchen-satellite`) | Paired clients. Replace the all-zero `token_sha256` with the SHA-256 hex digest of your generated device token (never commit the token or your real config). `gateway: true` requires `user: null`, `ceiling: "unknown"`, and a non-empty `attested_accounts` map. Include an `unknown` account (`ceiling: "unknown"`) when using satellite `[people]` voice recognition. `default_mode` (`normal`, `private`, `off_the_record`) is a standing setting and does more than the spoken words: everything from the device is treated that way **and** kept from the extra online models (`hosted`, the online decision model). Spoken "private" means only "just for me", spoken "off the record" only "save nothing". The main `llm` gets the words either way. |
| `gateway` | `attested_adult_caps: "all_but_high_harm"`, `demote_below: 0.15`, `demote_after_consecutive: 2`, `identify_min_score: 0.0` | Matches defaults. Keeps locks, purchases, private-memory reads, and hosted audio off gateway-attested adults. |
| `people` | `Adult One`, `Adult Two`, `Child One` | Optional per-person preferences. `Child One` keeps `ask_first: false` and `memory: false` (default). Keep private facts out of `style`: it is sent to the active model. |
| `llm` | `https://api.example.invalid/v1`, `example-chat-model`, `api_key_env: "LLM_API_KEY"`, `private_capable: false` | The **main** OpenAI-compatible chat model. Because it points at a hosted service, **every turn goes there — including children, guests, unknown voices, and private or off-the-record turns**. `private_capable: false` withholds private memories and speaks a warning on private/off-the-record turns; it does not keep those turns off `llm`. Omit `hosted` in an all-hosted install (`hosted` is only a second model beside a local `llm`). |
| `ha` | `http://192.0.2.10:8123`, `token_env: "HA_TOKEN"`, `dry_run: true`, `via_curl: false`, `home_tool: false`, `home_refresh_s: 600` | Home Assistant settings (currently required even when unused). `dry_run: true` avoids controlling real devices; omit `token_env` if you do not have a token yet during dry-run testing. |
| `announce` | `mode: "ws_only"`, `late_after_s: 30` | Timer announcements over WebSocket only. Omitting the top-level `announce` section also defaults to `ws_only` (no Home Assistant announcer); including `announce` without a `mode` key defaults `announce.mode` to `ws_then_ha`. Use `ws_then_ha` or `ha_only` with `tts_engine`/`media_player` or `notify` to announce through Home Assistant. |
| `media` | `kitchen: "media_player.kitchen"`, `default_room: "kitchen"`, `music.backend: "none"`, `max_volume: 70`, `volume_step: 10` | One room and speaker. Set `music.backend` to `"music_assistant"` (or `"spotify"` / `"plex"`) to enable music; `"none"` keeps `endpoint.py --check` offline. |
| `decisions` | `router: "gemini-decision-2"`, `routes: ["announce", "timers", "lights", "calendar", "weather", "alarms", "reminders", "calculator", "media", "clock", "memory", "web", "devices", "recipes", "listening", "learning", "game"]`, `target_picker: "exact"`, `addressed: "log"`, `addressed_wake_threshold: 0.05`, `addressed_followup_threshold: 0.3`, `addressed_run: "parallel"` | The decision model that picks the skill; every install should have one. The example uses the hosted one: what a recognized adult says, also "just for me" or "off the record", goes to `opencode.ai`, also with the assistant's previous reply when the core checks whether they were speaking to it (`addressed`; `"off"` skips that check). The list of your devices is not sent (`target_picker: "exact"`). Starting without `OPENCODE_GO_API_KEY` or `OPENCODE_API_KEY` is refused. To keep everything at home use `"router": "local"` with `"local": {"url": "...", "model": "..."}`, an OpenAI-compatible choice endpoint on your network. Private, guest and children's requests are only ever routed by such a local one. **Default when `decisions` is omitted:** `router: "auto"` (uses hosted `gemini-decision-2` if `OPENCODE_GO_API_KEY` or `OPENCODE_API_KEY` is set) and `target_picker: "model"`. |
| `skills.music` | (optional) | Settings for music and audiobooks picked by the decision model. Key: `without_chat_model` (true or false, default false). By default two requests go on to the chat model: a song named without an artist (Music Assistant only; the chat model adds the best-known artist) and a name nothing was found for (the chat model can correct a misheard one). `true` answers both without the chat model: the song is searched as said, and "nothing by that name" is said. |
| `skills.lists` | (optional) | Settings for the shopping and to-do lists skill (validated at startup; unknown keys and non-string/empty list entries are rejected). Keys: `default` (string, default `""` — list name or `todo.*` entity ID used when no list is named and multiple lists exist); `private` (list of strings, default `[]` — list names or `todo.*` entity IDs hidden, refused, and never named or read in shared rooms; accessing a private list on a personal device marks the turn private so its contents stay out of hosted models, household/ordinary chat history, and unredacted marked moments); `keep_together` (list of strings, default `[]` — compound item phrases containing `"and"`, such as `"biscuits and tea"`, kept as one item without asking the decision model). Who may act is decided by the `list_access` policy decision (built-in default: adults and teens all actions; children read, add, and undo; unknown, guest, lowered/reduced-trust, and possible-TV turns refused; Lua overrides fail closed). |
| `skills.calendar` | (optional) | The read-only calendar skill ("what's on today", "tomorrow", "this week"), off until a calendar is listed. `calendars` is a list of `{"entity": "calendar.family"}` (the household's) or `{"entity": "calendar.maya", "person": "Maya", "private": false}` (a person's, by the name used for them in devices and accounts). Nothing else is read. Who hears what is decided by the `calendar_access` policy decision (built-in default: household calendars to adults, teens and children; a person's only to that person when this turn's own voice or device shows it is them; a `private` one not in a shared room; nothing to guests, unknown or lowered voices, or possible TV). A person's calendar without `private` is read aloud to its owner in a shared room, so others there hear it. Group chats and calls count as a shared room, as does anything through a gateway: a `private` calendar is not read there, and one without `private` is said where everybody in the chat or call can see or hear it. A private calendar is only mentioned when it has something on the days asked for. If you set `decisions.routes` yourself, it must include `"calendar"`, or the calendars you list stay off (startup warns). "What's going on today" and "what's happening today" are answered only when the decision model picks the calendar, as they may mean the news. Answers use no chat model and are marked private. Anybody can send an invitation, so event titles are treated like text from the web: while recent talk on your own device still repeats them, the chat model gets no tool that changes anything or goes out, and memory keeps only a note that the calendar was read. This week ends with Sunday. |
| `questions_judge`, `questions_stop`, `questions_allow_children` | `"local"`, `"pause"`, `false` | Matches defaults. Keeps game text off the hosted decision model and keeps the questions game off for children unless enabled. |
| `debug` | `save_requests: false`, `keep_days: 7`, `save_everyone: false` | Matches defaults: no raw prompt/reply logging on disk. |

Omitted optional sections (see the bullets above for details): `hosted` (second model for recognized adults' turns, also ones said "just for me" or "off the record"), `memory` (`zones_path` + `people_path`), `policy` (defaults to `"builtin"` for every decision), `programs`, `recipes`, `mcp`, and `tool_shadow`.

### Example Lua policy (`docs/examples/hosted_allowed.lua`)

[`docs/examples/hosted_allowed.lua`](../docs/examples/hosted_allowed.lua) is a safe starting template for the `hosted_allowed` decision: it denies hosted models when `facts.guest` or `facts.holds_private` is `true`, requires `"hosted_models"` in `facts.caps`, and delegates the remaining cases to `"builtin"`. It does **not** allow `facts.guest` on hosted models because `TurnDecision.guest` (`core-py/household/policy.py`, `is_guest` in `core-py/household/decisions.py`) is `true` whenever `profile` is `"guest"` or `person` is `None` (guests, child devices with no named user, and unattested, demoted, or guest-hinted `unknown` turns), and `hosted_allowed` receives only `{caps, guest, holds_private}`. For a gateway-attested `unknown` account with a non-empty `person` (such as `kitchen-unknown` in `household.example.json`), `facts.guest` is `false`; the template refuses it via the `has_cap(facts.caps, "hosted_models")` check, so keep both checks.

### Tools of MCP servers

A home can give the assistant the tools of any [Model Context Protocol](https://modelcontextprotocol.io) server with config alone:

```json
"mcp": {
  "servers": [
    {
      "name": "calendar",
      "url": "http://calendar.example:8080/mcp",
      "token_env": "CALENDAR_TOKEN",
      "outside": false,
      "tools": {
        "list_events": {"changes": false},
        "create_event": {"who": ["Alex", "Robin"]}
      }
    },
    {
      "name": "world_clock",
      "command": ["/opt/mcp/time/bin/mcp-server-time"],
      "timeout_s": 3,
      "who": "family",
      "outside": false,
      "tools": {"convert_time": {"changes": false}}
    }
  ]
}
```

| Key | Default | What |
|---|---|---|
| `name` | required | what the assistant calls it aloud; lowercase words joined by `_` |
| `url` or `command` | one of them | streamable HTTP address, or the program and its arguments. A program runs with the core's rights: install an exact version of something you trust, and do not let `npx` or `uvx` fetch the newest one at each start |
| `token_env` | none | for a `url`: name of the variable with the bearer token |
| `env`, `env_from` | none | for a `command`: plain variables, and variables whose value comes from the named variable of the core. It gets these, `PATH`, `HOME`, the language and the time zone, and no other key of the core |
| `outside` | `true` | the server, or what it asks, is outside the house. A `url` must then be https |
| `timeout_s` | 5 | the longest a reply waits for one call, and never more than 60% of what is left of the turn |
| `who` | `"adults"` | `"adults"`, `"family"` (recognized adults, teens and children) or a list of people; for the server or for one tool |
| `tools` | required | the allowed tools by the server's own names. `changes` (default true): it changes something. `ask_first` (default true): ask before it does. `description`: say it better than the server does |
| `mcp.max_tools` | 8 | more allowed tools than this stop the start |

To add one: start with `"tools": {}`, run `endpoint.py --config household.json --check --log-level info`, which lists what the server has, and then
allow the few that are needed. **Few**: every tool is in every request, and small models choose worse and answer later with many. How much
worse was not measured here.

- Only listed tools are offered. What the model is told about a tool is what was first seen (`<state_dir>/mcp-tools.json`). When the server
  changes a description or a list of choices, that is logged and the first one stays in use; when it changes the arguments, the tool is
  withheld. To accept what the server says now, delete that file and restart.
- A private or off-the-record turn, a guest and a voice that is not recognized use none. A server outside is also never used for a child or a
  teen, nor while the conversation holds something private. A child cannot use a tool that changes something.
- For a change the core reads the whole call out and asks; only a plain yes of the same person in the next turn, within a minute, does
  exactly that. "Forget it", "delete it" and "never mind" are a no, and whatever is not clear does nothing. A change too long to read out is
  refused. When a turn is cut short after a change was sent, the next one knows that it
  was made, or may have been. With `"ask_first": false` a tool changes things without a question, unless a server's answer came before it:
  an assumed voice (one not recognized from this turn's voice, such as a short follow-up, a spoken name under `still_learning`, or an
  unrecognized voice on a call wake) may still use that tool. Leaving `"ask_first": true` (the default) closes that, because the yes
  requires a voice recognized from this turn (or a session turn that still sounds alike).
- What a server answers is cut at 4000 characters and marked as data. After it, the rest of that reply can use only that server, `get_time` and
  `weather`, and any change asks first; once two servers have answered, neither can be used again. So "what is next on my calendar, and set
  a timer for it" takes two requests, and the second has to say the time.
- That answer, and the reply made from it, is in no later prompt and not in memory: the recent conversation only holds that the server was asked. The
  next turn is therefore an ordinary one with all tools, and "and tomorrow?" or "when was the second one?" asks the server again. (The request
  log of `debug`, if it is on, does hold the answers.) Programs (`run_program`) cannot use these tools.
- With a `hosted` model, that model reads the answers of the server, also of one inside the house.
- A server that is slow, broken or away is told to the person ("I can't reach calendar right now") and does not stop the core from starting. It is
  tried again after 1 second, then more and more slowly up to a minute. The log says when it is connected, when it is lost and why, never what was asked or answered.
  What a program prints as its own log is not kept: run its command by hand to see it.
- Not supported: signing in with OAuth, the old HTTP+SSE transport, servers that ask questions back, tools that want arguments in HTTP headers.
