# esphome-satellite

On My Say-So on an ESPHome voice device, such as the Home Assistant Voice Preview Edition, with its stock firmware and no Home Assistant
in between. This program runs next to the core and speaks the device's own network protocol; the voice loop, wake rules, reply limits
and the core connection are the shared `VoiceCore` and `CoreBrain`.

## Which devices

| Device | State |
| --- | --- |
| Home Assistant Voice Preview Edition | one device in daily use, with wake words of our own that are not in this repository; the stock ones speak the same protocol |
| M5Stack Atom voice devices | **best effort, untested** in live use (passes simulated tests) |
| [Satellite1](firmware/satellite1/README.md) speaker | **best effort, untested**: passes tests against a simulated one |
| Any Linux computer or Raspberry Pi with [linux-voice-assistant](https://github.com/OHF-Voice/linux-voice-assistant) | **best effort, untested** |
| ReSpeaker XVF3800 with an ESP32-S3, on ESPHome firmware | **best effort, untested**; needs a speaker connected |
| Old Amazon Echos with [EchoMuse](https://github.com/wilbowes/EchoMuse) or [echo-dot-assist](https://github.com/Gamer92000/echo-dot-assist) | **best effort, untested**; unlocking an Echo can break it for good |

The untested ones say they speak the same protocol as the tested ones, so they may simply work. Please tell us either way.

**One client at a time.** The device gives its voice channel to one client. While Home Assistant holds it, the state line says so and this
program keeps asking. Disable the device's ESPHome entry in Home Assistant to free it; enable it again to go back.

**What it hears.** The wake word is found on the device. Its microphone streams after a wake, a button press, or an answer that leaves
the conversation open, and stops after `listen_s` with nobody speaking. It is closed while the device speaks: cut an answer with
"stop", the wake word or the button, or see below.

**Talking over an answer.** With `[listening] barge_in = true` the microphone stays open from the wake until the conversation ends, and an
answer stops when somebody says two words over it (`barge_in_min_words`), or "stop" alone. What was said is then answered. It needs a
device that cancels its own echo:

| Device | Cancels its own echo | Talking over an answer | What always stops one |
| --- | --- | --- | --- |
| Voice Preview Edition | yes | can be turned on; **new, not yet tried in a room** | wake word, "stop", button |
| M5Stack Atom | no | **not possible**: its microphone is off while it plays; the setting is refused | button |
| all others | not known to us | untested | what its firmware offers |

What it costs, and its limits:

- The answer plays on until the words are understood, about a second. The firmware cannot pause an answer, so it cannot fall silent
  first and go on after a cough; after a cough it simply never stopped.
- A television that talks over an answer can stop it, and what it said is then answered. Raise `barge_in_min_words`, or turn this off
  there. With `0`, any voice stops it at once, the device's own echo included.
- It is refused together with `[reply] speaker`: a device cancels only the echo of its own loudspeaker.
- `conversation_max_s` still ends a conversation. A sentence that had begun by then is heard to its end and answered, one only, so a
  television cannot hold the microphone open.
- While it thinks, the light goes on showing that it listens, which it does: what is said then is answered next.
- The first half second of an answer cannot be interrupted, nor can a timer that rings while the device sleeps, except with the wake word
  or the button.

The log says for each thing heard over an answer whether it stops and why ("it stops: 3 words", "it goes on: its own echo").

**Who it thinks you are.** `[room] kind = "private"` treats whoever speaks as the one person named there. Use `"shared"` anywhere else.
With `[people]`, a private or a shared room can be several people: the voice decides, turn by turn, whose account a request runs as. An
unclear or unknown voice is restricted unless `[people] unknown_ceiling` says otherwise; a child (by `children` or by the role their
voice was learnt with) is restricted and needs an account of their own. Because of that, a timer or reminder in such a room is
announced without its label while anybody set up there counts as less than an adult before a turn is heard: the unknown voice,
a name in `children`, a newcomer. A role learnt with a voice does not count for this. The
button and the wake words then stand for nobody: until a voice is recognized, and for any other voice, it is the `unknown` account. A voice can be imitated or mistaken, so it is not a lock: what each account may do is set in
the core's config.

**How easily a voice is accepted.** `sensitivity` in `[people]` is a choice for each device: accept more and recognize people sooner, or be
careful and ask more often. What is unclear in one sentence is judged together with the one or two before it.
For somebody who has not been recognized yet it comes down to how much speech there is:

- Under a second ("Yes, please") is never enough by itself, at any level. The second sentence often is.
- From about one second on ("Who am I?") the easier levels recognize most people at once; `strict` often needs a second sentence.
- **The easier the level, the more often a stranger is taken for one of you**, and that is not rare. Being taken for another member of the
  household is much rarer.

Rates are not given here: ours were measured partly on people of one household. The limits in seconds count the whole recording of a
sentence, with its pauses and the half second or so before the first word.

- `relaxed`: a private home with few visitors, where being asked again is worse than a visitor being taken for one of you.
- `balanced`: when unsure.
- `strict`: a device outside, in a shared place or with many visitors, or one that reaches locks, private memory or purchases. Longer sentences
  help there.

**Once recognized, you stay recognized.** After one match the next turns are yours, also a short "yes" that could be anybody's. That ends when
a turn reaches the normal limit (`threshold`) for another saved voice and sounds at least as much like that one as like you; when a turn is clearly not your voice; or when no turn sounded clearly most like you for a while (`keep_s`: 5 minutes at `relaxed`, 3 at `balanced`, 1 at
`strict`). **The cost, in a private room: a short remark that somebody else makes right after you counts as yours for ordinary things** (lights, timers, music, answers); high-harm actions (locks, purchases, private memory, hosted audio) and saying yes to an open confirmation still need a turn that sounds like you. At `relaxed` and `balanced`
only a turn with about two seconds of speech or more can be found to be clearly not your voice; at `strict` every turn can.

**When it could be you or somebody else in the house.** Sometimes a turn fits you best and another saved voice, say your child's, almost as well (within `margin`), whether both are high or both are low. At `relaxed` and
`balanced` it stays yours: what is asked is answered with your account's rights. At `strict` it ends the session if the other person has fewer rights than you
(`close_call_ends`), also when that person fits a little better. At every level the assistant treats such a turn as unsure: it is not written to your memory, it cannot confirm that something is forgotten, it saves
and deletes nothing lasting, and it cannot cancel all timers at once. It does not make the session last longer either. You are asked for a full sentence instead when it matters.

**People who sound alike.** Two saved voices that are easily confused are noticed by themselves, and one of them must then be ahead of the other by twice `margin`.
Voices learned only in a quiet place can hide that they will be confused across a room. If you know that two people sound alike, name them: `sounds_alike = [["alex", "sam"]]`.
They are then held to twice the margin, too: a turn of one who is not clearly ahead of the other reaches the assistant as an unknown voice, with no more rights than the lower of the two has,
and no more than it would have without this setting, in a call too. So one is less often taken for the other, and both are more often nobody in particular. It is only about what the
assistant does with a turn: introducing somebody, learning voices and who spoke last go on as without it. It is empty by default, and takes names from `accounts` and `newcomers`.
It needs an `unknown` account that is nobody's: the device does not start with both `sounds_alike` and a person's account as `unknown`.
An unsure "no" may not cancel an offer ("Shall I play it in the kitchen?") either: it counts as an unknown voice's, and the offer stays open for up to a minute, so that a later clear "yes" still does it.
Say a full sentence to be sure. Learn such voices in the room where they will be used as well as up close ("Meet Alex" adds to what is known; `learn` on the command line replaces it).

In a **shared room**, a remark that only goes on from your last one has your rights only if it also sounds like you. A very
short "yes" or "stop" may not: then it runs with `unknown_ceiling`, and you are asked for a full sentence when it matters.
In a **private room** (and on a call), it keeps ordinary rights (lights, timers, music, answers), but high-harm actions (locks, purchases, private memory, hosted audio) and saying yes to an open confirmation require a voice recognized from this turn (or a session turn that still sounds like you; typed text and channels with no saved voice stay unchanged); otherwise it refuses in one short sentence and asks you to say: "yes, please do that." A household can change this with the `carried_yes` policy rule. Locks and covers go by words here: until the voice is recognized, "close everything in the kitchen" or "dim the garage light" is refused as well.

So right after a match a stranger, and sometimes another member of the household, is easily taken for you at `relaxed` and `balanced`; at
`strict` much less often. Set `keep_s = 0` where nobody may ever be taken for the one before: then every turn is judged by itself, and unclear
ones are not judged together either. The same goes while the core is too old to know such turns.

At every level a voice is a signal and not security: a recording or a similar voice can pass. What limits the damage of a wrong match is what each
account may do, which is set in the core. To confirm that something is forgotten, or to be remembered as something you said, a turn must also sound clearly more like you than like any other saved voice; if not, you
are asked for a few more words when it matters. Whatever saves or deletes a voice needs a turn that is recognized by itself. The limits (`threshold` and the others in `config.example.toml`) can be set one by one; those count before the level.

**Somebody new.** An adult whose voice is known (a person introduced by voice may not introduce others, change anybody's kind or forget anybody unless `gateway.voice_newcomers_can_manage = true` on the admin page) can say "Meet Robin" even without adding Robin to `newcomers` first (unless `max_new_per_day = 0`; only names using A to Z without accents are accepted, and the core is asked first before greeting). Robin is asked, answers a few questions, and for every kind other than a child the adult who introduced them confirms once ("I'm about to remember this voice as Robin. Kael, was that Robin speaking?") with their normal certain voice (or a short yes right after their own clear turn in the introduction that does not sound more like somebody else); two yes or no tries from a wrong voice end politely with nothing saved, while other talk is answered as usual until time runs out (if no known adult introduced them, it saves without that extra step). A brand-new person starts as `default_kind` (`"adult"` by default, without sensitive rights like locks, purchases, private memory or hosted audio; `ask_kind = true` asks instead of assuming) and the assistant says so once; for `change_kind_s` seconds (default `30`), only the introducer can change it by voice ("change that to a child", "make Robin a teen"). Later or by anyone else it needs the admin page or an adult recognized from that very sentence confirming once. Each introduction gets its own unique `voice-<name>-<hex>` account and is never given a configured account of the same name. On `speaker.identify`, the satellite attests that saved role to the core, which accepts it only on a gateway connection with `gateway.allow_voice_newcomers = true`, grants no more than the household's settings allow for that role, never treats them as more than `gateway.voice_newcomer_default_kind` on the admin page, whatever the satellite says (the core tells the satellite this limit, which it follows too in what it lets them do and what it says; until the core has first answered, a satellite counts a person introduced by voice as a child; who consents to an introduction still goes by the kind they were introduced as) (and grants no sensitive rights like locks, purchases, private memory or hosted audio), leaves any unattested `voice-<name>-<hex>` account as `unknown`, and drops rights immediately on the open connection when the attested role is lowered or omitted. Robin is
known from then on, on every device that shares the same voice file and does not configure that name (surviving restarts, shown on the admin page). "Forget Robin" deletes Robin's voice print right away after the adult who asked confirms, and asks the core (which requires an identified adult on that same connection; voice-introduced adults only when `gateway.voice_newcomers_can_manage = true`) to hide Robin's memories from use (they are not erased from the memory file) and delete any marked moments, alarms, reminders, and open-connection histories across all connections. If the core cannot be reached, refuses, or uses a store that cannot clear (such as `[memory]` zones), the reply says plainly what stays and why, and only the account name is kept in a still-to-clear file beside the voice file to retry when the core is reachable again and show on the admin page until cleared. The admin page can delete the voice print the same way. For a newcomer configured in `newcomers`, "Forget Robin" removes only the voice once the adult who said it confirms;
somebody in `accounts` is removed by learning the file anew. Names must be heard as they are written. For a child the adult says yes.
"Meet Alex", for somebody known who is not recognized here, or Alex's own "Learn my voice", adds how they sound at this microphone. With `still_learning`, "Hi, it's Alex"
is believed when the voice is nearer to Alex's than to anybody else's, and voices go on being learned: easier, and easier to fool.
What the new person answers does not reach the core; what others ask meanwhile, and what is said to be private, does. Speech that is said to be private is not learned from: "private", "off the record", and what `private_phrases` lists. These words only stop the learning here: the core knows
only the English ones and has no setting for more. Speech that is private only by the core's `default_mode` is learned from. The voices saved are numbers, not sound.

**Where it speaks.** On the device, or with `[reply] speaker` on a loudspeaker of the computer this runs on, for a device whose own is
too quiet. The device then plays silence (or noise far too faint to hear) of the same length, so its lights, its button and follow-ups work the same. If that output
cannot be opened, the device speaks.

**Network.** The device fetches each reply from this machine over plain HTTP: one address per reply, unguessable, for this device only,
once. Without an encryption key on the device (`key_env`), its microphone audio crosses the house network unencrypted and anyone there
can connect to it. Set a key before using it for anything private.

## Recording for analysis

Off by default, with the rules of the call agent's recorder (`ONMYSAYSO_RAW_AUDIO_DIR`, `ONMYSAYSO_RAW_AUDIO_ACCOUNT`, seven days of
retention). It needs `consent = true` under `[recording]` in any kind of room, and every start says RAW AUDIO RECORDING ON or OFF.
`[recording]` can also turn it on (`enabled`, `dir`, `account`); the environment wins. For one account it holds what the device sent
after that account's wake word, never another person's. Where the voice decides who is speaking (`[people]`), it holds only the requests that were each recognized by themselves as that account's voice, not those
that count as theirs because they were recognized a moment ago; a mistaken voice is recorded with them. Without `[people]`, whoever uses that account's wake word or button is recorded.

`ONMYSAYSO_RAW_AUDIO_ACCOUNT=*` records **everyone who speaks to it, children and guests too**, for a household that debugs together.
Tell them. `esphome-satellite replay CALL_DIR --requests <state_dir>/request-log` plays such a recording to the code as it is now and prints what
it hears and would ask, next to what was asked then; it changes nothing at home.
With `barge_in`, what is heard while an answer plays is recorded too, with that answer and what was decided; `replay` then says the answer
again, silently and at the same place, and judges anew. (An answer that came in two parts is replayed as its first, and a timer that
rang meanwhile is left out.) A recording of one account leaves out what is said for another, and what the microphone heard meanwhile. Of one recognized voice (`[people]`) only its requests are kept, so such a
recording cannot be replayed that way.
It starts a new recording every day. What the core never saves (a child, a guest, off the record) shows as "not in the request log".
While the core saves requests (`debug.save_requests`), the status line and the log say so when not everyone is recorded.

## Recording room background noise

To capture raw background noise from a Voice PE without saying a wake word (for wake-word or noise testing), flash
`deploy/voice-pe-firmware/firmware.yaml`, which adds a **Room recording** switch (off by default and after every restart, auto-stops
after 10 minutes, stops when muted or when a voice run ends/errors/disconnects, refuses to start while muted or while a voice run is
already active, plays no sound, and lights the ring also when **Wake light** is off).

**Tell the household before recording.** Stop `esphome-satellite run` (or disable the device in Home Assistant) first, because the
device gives its voice channel to only one client. If `esphome-satellite run` holds the device when someone turns **Room recording**
on, it refuses the voice run, drops any audio while the switch is on, switches **Room recording** back off immediately so the wake
word is not left off until the timeout, and logs a warning. **Other assistant clients (such as Home Assistant Assist):** the
firmware cannot tell which assistant client holds the voice channel. If another assistant client holds the device when you turn
**Room recording** on, the firmware starts a normal no-wake-word voice run to that client and room audio goes to its speech-to-text
pipeline until the run ends, errors, disconnects, or hits the 10-minute timeout.

```sh
esphome-satellite record-room --minutes 5 --out /path/to/dir
```

`--minutes` must be greater than 0 and at most 10. It writes a 16 kHz mono 16-bit WAV file created with mode `0600` (readable only by
the owner), sends nothing to speech-to-text, the core or text-to-speech, plays nothing, and turns the switch off on every exit path,
including errors and Ctrl-C. A device that sends no audio fails with an error (instead of saving an empty 0.0 s file), a failed or
short write exits non-zero and names the incomplete file, and an interruption mid-recording reports any WAV left on disk (or removes
it if empty).

A recording that ends more than 5 s short of `--minutes` (a wake word, the mute button or a lost connection ends it) is kept, but the
command says how much is missing and exits non-zero. Ending it yourself with Ctrl-C is not an error.

## Set up

1. Copy `apps/esphome-satellite/config.example.toml` to `~/.config/onmysayso/esphome-satellite.toml`, and ensure `silero-vad/silero_vad.onnx` is under `~/onmysayso-data/vendor` or `[listening] models_dir`. The device's name is `<name>.local`.
2. Give it a token (`ONMYSAYSO_ESPHOME_TOKEN` in `config.example.toml`) and an entry of its own in the core's `devices`, as in steps 2 and 3 of `apps/local-satellite/README.md`.
3. `uv run esphome-satellite check`, then `uv run esphome-satellite run`.

## After a deploy

`onmysayso verify --satellite satellite.toml --env-file satellite.env` takes under a minute and prints one `PASS`, `SKIP`, or `FAIL` line each for:
every configured account connecting, the assistant naming the room, raw audio recording ON or OFF, the turn detector's headroom (`SKIP` when unset), and a
delayed task (`SKIP` if `announce.mode = "ha_only"` or the core lacks `smoke_check`). It connects with `hello.smoke = true`, so the delayed `"pineapple"` notice arrives only on the `verify` session itself and is not spoken aloud on a running satellite or via Home Assistant.

## Playback mode

A TV wakes a voice device with its own dialogue. `[while_playing]` in the config names what this device can hear: media players, and a soundbar's "audio input format" sensor, which
also covers other sources and the short stops an Apple TV reports between scenes. An `..._audio_input_format` sensor that keeps one constant PCM value is weak evidence that a TV is on; when every readable `media_player.*` source says `paused`, `idle`, `standby` or `off`, a PCM value alone does not turn playback mode on, while a player reporting `on`, other formats (such as Dolby Digital or Atmos) and an unavailable player still count. For any other signal, make a binary sensor in Home
Assistant whose name ends `_playing` (from a plug's power draw, say) and list it. While any of them
plays (and for `linger_s` after), the device changes how it behaves. Several devices may name the same player, and a device may name
none. The core reads the players and tells the device only "playing" or "not", so the device needs no Home Assistant token.

- `behavior = "careful"` (the default with `[people]`): it never listens again without the wake word or the button, and only a voice recognized from
  that very request is answered. The microphone is not left open over a reply, so `barge_in` does nothing then. While a source plays, an unrecognized voice gets no answer after a wake word or in a follow-up; a button press is always answered (still at the rights of an unrecognized voice), and a stop or pause of what the assistant itself plays still works for anybody. A room without `[people]` (private or shared) cannot tell a person from a television, so with `sources` set it must use `behavior = "button"` (`"careful"` and `"off"` are refused by `check` and at startup). Follow-ups after a reply are ordinary again once playback ends.
- `behavior = "button"`: the wake words are switched off on the device, so nothing that plays can even light it up; its button works. When wake words are off, the state line, `check` and the log say so in plain words and name the source reason; when a button press is answered while they are off, the reply itself is unchanged and the log records the reason. Mode transitions are logged once with the source.

It does not yet change how easily the wake word triggers: that is set in the device's firmware.
