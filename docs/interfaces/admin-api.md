# Admin API (version 1)

One way to look at and change a household: the page, a wizard, an app and an MCP client all use it. Code:
`apps/household-admin`. Every operation with its input and output: [`admin-api.openapi.json`](admin-api.openapi.json), made from the
code with `household-admin openapi` and held equal to it by `apps/household-admin/tests/test_one_registry.py`.

## One registry

An operation is declared once, in `household_admin/operations/`, with a name (`satellites.set_room`), one sentence, typed input and
output, the right it needs, whether it can be undone and what has to be restarted. The routes, the OpenAPI file and the MCP tools
are made from that list. Rights, checking of the input, asking first, writing, undo and the history happen in one place,
`Engine.call`; a route or a tool only carries a call there. To add something, declare an operation. Nothing else.

| Kind | What | HTTP |
|---|---|---|
| read | gives settings or state | `GET /api/v1/<group>/<verb>?input`, or `POST` when the input is long |
| edit | changes settings: shown first, checked by the real core, written in one step, can be undone | `POST` |
| act | does one other thing, such as a backup or deleting the record of requests | `POST` |

An answer is `{"status": "done", "result": …}` or `{"status": "ask", "question": …}`. A refusal is
`{"error": {"code", "message", "hint"}}` with a status of 400 or more; `code` is for programs, the rest for people.

## Asking first

A change that lets somebody do more, or lets more be heard, be kept, be said aloud or leave the house, is never made at once. The first call answers `ask`
with what would change (`changes`), what it lets happen (`widens`), what needs a restart, and a `number`. The same call with
`"confirm": number` does it. A number works once, for five minutes, for the same caller, the same input and unchanged settings.
`"look": true` asks for the same answer for any edit; the page always does that. Asking the same thing again gives a new number and another five
minutes, and the old number is void. That is how the page gives somebody more time, as often as they need: it warns a minute before the end.
The page takes no yes that began in the first second after the words of a question appeared or changed: the second of two fast taps is no answer. Every caller has
room for 50 open questions of its own: with more of them the oldest of that caller is void, and never one of somebody else.

Which change is which stands in one list, `household_admin/classes.py`: every setting of the household and of the satellites is there as
*more*, *less private* or *neutral*, and `tests/test_classes.py` holds the list against the parsers. A setting that is missing counts as
*more* and is the owner's. What somebody may do is not read from the settings: the core is asked, with the household's own scripts
(`access.py`). Where a script decides by the moment, the answer is `depends`.

**A question protects against a mistake, not against an app.** The number goes to whoever asked, and an app can send it back by itself.
Give a group only to an app that may do everything in the table below.

What the core would refuse to start with is never written: each edit is tried by starting the real core once on a scratch copy.

Several files are one change: a journal in `admin/` lets the next start finish it or take it back when the program was killed in between.
A journal, or another file of this app, that cannot be used is put aside as `<name>.damaged-1` and named by `settings.checks`; it never keeps the page
from opening. A damaged `keys.json` counts as "nothing was agreed".
A restore and a document taken over replace everything; what was there is kept as a backup first, and undo brings back exactly that, scripts
included. A script is never written over: a different text gets a name of its own, and the household points to it.

## Keys

A key belongs to one service and to an address. `admin/keys.json` holds which key the owner let go where (names and addresses, no key).

- `models.set_key` says which service the key opens. It may go to where that service is then.
- Moving a service names the key and the new address in its question. The yes is the agreement.
- A key of one service is never paired with another (`other_key`).
- When an address was changed by hand in the file, this program does not send the key there until the owner agrees with
  `models.confirm_key` or types it again. **The core does not look at this list**: it sends the key to where its settings say.
- Only `devices.look` uses a key from here, and only the owner can call it. The other reads ask services whether they are there, without one.

Secrets are hidden by place (literal keys, headers, variables and arguments of add-ons, the query and the name in an address) and, below that,
by look and by value. An address loses its password and what follows the `?` in every answer. A new address with a name or password in it is refused.
A text is saved back only when every hidden value still stands where it was.

## Getting in

- **The page:** `POST /api/v1/session/sign-in` sets a cookie (`HttpOnly`, `SameSite=Strict`, over TLS also `Secure`). Every `POST`
  needs `X-CSRF-Token` from `GET /api/v1/session` and the page's own `Origin`.
- **The first start** has no password. Nothing answers until one is set, with the one-time code from the terminal.
- **An app:** `Authorization: Bearer sayso_…`. The owner makes the token on the page, under Settings; it is shown once and can be
  taken back. It may read; to read what people said, or to change a group of things, it has to be given that.
- **A satellite's key opens nothing here** and is refused by name. A voice, a spoken turn and the core have no way in at all.
- **Access that is taken away ends at once**, also in a running stdio program and an open stream: the file is looked at for every call. So does
  everything else when the password is reset.
- **Wrong tries** are slowed down for each address and for all together. Passwords, tokens and codes are counted apart, and whoever is signed in or has a
  good token is never held up, also not when changing the password. A browser that was signed in before has tries of its own (cookie `sayso_known`, which opens nothing), so
  strangers with many addresses do not keep the owner out. A visitor's address is taken from a proxy only when it is named with `--proxy`; without that all its visitors count as one.
- The server answers only to the names it was started with (`Host`), and listens on this machine unless given a certificate.

Open to everybody: `GET /api/v1/session`, the set-up and sign-in doors, `POST /api/v1/satellites/redeem` (the one-time code of a new
satellite is the right; five wrong ones end all codes), and the empty page itself.

## What changes, as it happens

`GET /api/v1/events` (server-sent events): `change` with `id`, `by`, `title` and `action` for a change by any road, also by another
program; `beat` when only the live state moved; `bye` when the access ended. The page has a stream open only while it is looked at: over plain http a browser opens six connections to one address, for all its tabs together. Read again what you show; the events carry no values.

## MCP

The operations as tools, for an assistant that helps with the settings. A dot becomes an underscore: `satellites_set_room`.

- **stdio:** `household-admin mcp --folder ~/my-household`. It may read. To let it change something, make a token on the page and
  put it in `ONMYSAYSO_ADMIN_TOKEN`.
- **HTTP:** `POST /api/v1/mcp` with a token.

A question comes as text with its number, so a model cannot widen a right in one step: show it to the person first. Passwords,
tokens, keys, models and services, whole files and new satellites are only on the page; the description of each says why.

What a token can do beyond what the names say: [the table](#what-an-operation-can-do-that-its-name-does-not-say).

**Never add this server to the `mcp` section of `household.json`.** The voice assistant would hold the keys to its own rules, and
a sentence said in the room, or read from a web page, could reach them.

## For an app that shows the page

A phone app can show this page in a web view and add what only it can do. Every screen has an address: `/`, `/rooms`, `/rooms/<id>`,
`/rooms/new`, `/people`, `/people/<name>`, `/people/new`, `/activity`, `/skills`, `/skills/<name>`, `/behaviour`,
`/behaviour/<decision>`, `/devices`, `/privacy`, `/models`, `/history`, `/settings`, `/settings/file`, `/settings/file/<id>`, `/pair`.

Before the page loads, the app may set `window.SaySoShell`; the page works the same without it (`static/shell.js`):

| Part | Effect |
|---|---|
| any object | the page leaves out its top bar |
| `openSettings()` | the page offers a button that calls it, for the app's own settings |
| `talk()` | the page offers a button that calls it, for the app's own microphone |
| `went(address)` | is told about every screen |

The page has two densities, *Roomy* and *Compact*: other values of the size tokens in `static/tokens.css`, never other screens. The browser
keeps the choice (`localStorage`, one word); without one, compact is the default.

The app opens a screen with `window.SaySoPage.go("/people/Maya")`. The page can also be installed from the browser: its worker keeps
the shell for offline and never an answer of this API.

## What an operation can do that its name does not say

For each operation that a token may call: what an app can do with it, or learn from it, that the name does not tell. Reading comes with every token;
the others need their group. "Asks" means that the first call only gives a question, which the app can answer itself (above).

| Operation | Beyond its name |
|---|---|
| `overview.show` | Tells which services do not answer. Makes this program knock at the services in the settings, without a key. |
| `satellites.list` | Tells who can speak where, what plays there now, and which microphones are closed. When somebody last spoke is told only with "what people said". |
| `satellites.waiting` | Tells that a new satellite is being added, and until when. Not its code. |
| `satellites.rename` | The name stands in every later question: an app could call the hall "Kitchen" and let you agree to the wrong one. Undo it under History. |
| `satellites.set_place` | Nothing: a label. |
| `satellites.set_room` | A private room makes whoever speaks there one person, with that person's memory and rights. Asks. The name of the room decides which lights are meant by "here". |
| `satellites.set_unknown` | Gives strangers, and the television, lights and the household's memory. Asks. |
| `satellites.set_listening` | Can make it answer without its name, listen longer, or drop the tone. Asks for each. Can also make it nearly deaf, without asking. |
| `satellites.set_privacy` | Can end "off the record". Asks. Can also stop everything from being kept there, without asking. |
| `satellites.remove` | Locks a room out until the owner undoes it: an app cannot, because that lets a key in again. Asks. |
| `satellites.mute` | Opening asks. Closing does not: an app can make a room silent. |
| `satellites.cancel_code` | Ends a code that the owner is about to use. |
| `people.list` | Shows how the owner wrote that each person should be talked to, and whose voice is saved. A person's private speech words are shown only with "what people said". |
| `people.compare` | Nothing: the rules, as `people.list` has them. |
| `people.add` | With a role, a new name gets the rights of that role at each room, once a voice is tied to it there. Asks when that is more. |
| `people.change` | The style is an instruction to the chat model in every turn of that person. Asks. A role brings all its rights. Asks. Private speech words are recognition hints only, sent only on a device or room microphone with one non-guest known account (even if the room is shared), never read aloud, never sent online without choosing that host for hearing, and hidden in previews, answers and history. |
| `people.set_right` | Can open locks and doors by voice for somebody. Asks. Can take every right from everybody, without asking. |
| `people.remove` | They count as unknown from then on, and lose their preferences. Asks. |
| `people.forget_voice` | Cannot be undone; they have to be introduced again. Asks. |
| `people.set_voice_kind` | Changes what somebody met by voice may do. Asks, unless the new role is child. |
| `skills.list` | Tells which services and rooms play music. |
| `skills.switch` | Switching on home control lets everybody with the right switch devices, and recipes and music send words outside. Asks. |
| `skills.set_order` | Decides what an unclear sentence does. |
| `skills.set_word` | A word of everyday speech can be tied to a skill, so that it does something else than meant. It gives nobody a right. |
| `skills.set_music` | Decides through which speaker sound comes, and how loud. A service that sends names of songs outside asks. |
| `privacy.show` | Tells which rooms are off the record and which record sound. |
| `privacy.set_record` | On, longer, or with guests: what people say is written down. Asks. Off: mistakes leave no trace any more, without asking. |
| `privacy.delete_record` | Destroys the only trace of what was said and done. Cannot be undone. Asks. |
| `models.list` | Shows addresses in your network and names of keys, never a key. |
| `models.test` | Makes this program knock at a service, without a key. |
| `behaviour.list` | Shows the text of your scripts. Whatever you wrote into them can be read. |
| `behaviour.try` | Runs a script of the caller in the sandbox of the core, with its limits of time and memory. It changes nothing. |
| `behaviour.set_script` | Scripts for everyday decisions only: it can make the assistant answer what was not meant for it, or nothing at all. Always asks. Scripts for rights, privacy, memory and models are the owner's. |
| `behaviour.use_builtin` | Drops a script that was perhaps stricter. Asks. For rights, privacy, memory and models it is the owner's. |
| `activity.list` | Needs "what people said". Shows heard words and answers of everybody, never of private turns; and so who was at home when. |
| `activity.mark_wrong` | The note is shown to the owner as if it came from the app. Without "what people said" it tells only whether a request exists. |
| `activity.unmark` | Removes a note of the owner too. Not in the history. |
| `devices.list` | Tells which locks, doors, alarms and cameras there are. |
| `devices.show` | Offering a device lets everybody with the right switch it. Asks. Hiding does not. |
| `settings.show` | Tells the folder on the computer, the household's speech recognition words, and what is waiting. |
| `settings.set_words` | Changes the household's shared words for speech recognition. Asks when adding words. Recognition hints only; never sent online without choosing that host for hearing. The default servers (`wyoming-faster-whisper` 3.13.0 and `mlx-stt-server` with Cohere 2) ignore per-request hints today. |
| `settings.checks` | As `overview.show`; and whether other users of the computer can read the files. |
| `settings.set_basics` | A wait of one second makes most answers fail. Children in the question game: asks. |
| `settings.restarted` | Clears "waiting for a restart", although nothing was restarted. |
| `settings.backups` | Nothing: names and times. |
| `settings.make_backup` | Fills the disk up to 200 copies, and then the owner has to delete some. |
| `history.list` | Shows old and new values, with the styles written about people; and who changed what when. Private speech words (`people.*.words`) are hidden. |
| `history.undo` | Can bring back what was more. It needs the group of what it undoes, also through an undoing of an undoing, and asks when it lets more happen. |

The others are only on the page: `satellites.add`, `models.set_chat`, `models.set_second`, `models.set_decision`, `models.set_home_assistant`,
`models.set_speech`, `models.set_key`, `models.confirm_key`, `models.remove_key`, `devices.look`, `settings.text`, `settings.write_text`, `settings.restore`,
`settings.export`, `settings.import`, `admin.apps`, `admin.let_in`, `admin.shut_out`, `admin.change_password`. `satellites.redeem` is open to whoever has a one-time code.
