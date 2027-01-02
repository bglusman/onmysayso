# Decisions, and why

The short record of what was decided and what it rests on. The rows are numbered as they were made; `tests/promises.toml` names the
rows a promise comes from, and `tests/test_promises_list.py` checks that no row is forgotten. The design papers and measurements behind
them belong to one household and are not part of this repository.

## Why the core is Python

The core was first planned in Elixir, and a first slice of it was written in the language March (young, and typed) after comparing
several languages on the same tasks. In December 2026 that slice was retired and the Python core stayed, for plain reasons:

- Everything a household uses already ran on it: turns, permissions, memory, timers, tools, MCP, the Lua policy scripts, the satellites.
- The libraries it needs are Python libraries: `livekit-agents`, `sherpa-onnx`, `onnxruntime`, `wyoming`, `lupa`, `uvicorn`, `sqlite3`.
- A second core meant a second toolchain, C glue and its own checks, and replaced nothing.

Speed was not the reason to look further: the audio loop is late by a few milliseconds under normal load, and most of the waiting is
speech recognition and the model. What Python does not give for free is made up for in three ways: strict type checking of the files that
decide who may do what (`[tool.pyright]`), rules about the source itself (`tests/test_architecture.py`), and a formal model of the
permission rules with proofs and test vectors (`spec/`).

What was lost with the other core and has no equivalent here: two devices with the same token hash are not refused, `turn_deadline_s`
and `time_scale` have no upper bound, a JSON key given twice is refused only inside `policy`, and there is no load test with many
sessions at once.

## The permission model

One question is answered for every turn, in one place, before anything else happens: **what may this turn do?** The answer is a
`TurnAccess` (`onmysayso_voice.speakerid.access`): a tier and a set of capabilities.

1. **The device sets the ceiling.** Each device has its own token and its own entry in the core's configuration. A device paired to one
   adult can be that adult; a shared one is a guest until something says otherwise. A satellite or a call agent (a "gateway") may name
   accounts, each with a ceiling set in the core.
2. **A voice moves a turn only within that ceiling.** It can lower a turn at any time (a child speaking through an adult's phone), and
   raise it only as far as the device allows. A voice is a signal and not a lock: see [SECURITY.md](../SECURITY.md).
3. **When in doubt, less.** An unknown voice, an unknown request shape, a policy script that fails, a missing value: each gets the most
   restricted answer. Locks, purchases and other people's private memories need more than a recognized voice.
4. **Then the household's policy.** Decisions such as "may this go to a hosted model" or "which memories may be read" are named, have a
   careful built-in answer in `core-py/household/policy.py`, and can be replaced by a small sandboxed Lua script. A failing script falls back
   to the cautious side.
5. **Every way out asks again.** The tool list offered to a model, each tool call, each hosted request, what is read from and written to
   memory: all check the same `TurnAccess`. A gate counts as done only with a caller in production and a test that is refused through
   the real entrance.

Privacy modes are separate from tiers: `normal`, `private` ("just for me": kept for that person, no web) and
`off_the_record` (nothing is stored). Neither keeps the words from a hosted model that the settings allow; private records
already saved are never sent to one, and a request about something saved that way is answered at home. A mode set on a device or client, rather than
said, keeps the words at home as before. "Keep this at home"
blocks every outside service, for the rest of the conversation too. The strictest of the device's default, the person's
default and what was said wins.

`core-py/README.md` explains the settings, `spec/README.md` what is proved, `docs/interfaces/client-protocol.md` what a client may ask for.

## The rows

| Row | Question | Decision |
|---|---|---|
| D1 | Core language | Python; see above |
| D2 | Other languages | None in the core. Lua for scripts of the household, Dafny for the model of the rules |
| D3 | What runs in its own process | Speech and language models run as servers of their own, reached over the network; the core calls them and can give up on them |
| D4 | What "available" means | The core answers while its own machine is up, also when a model server is down: a skill still works, and a second model takes over when one is set |
| D5 | Packaging | A Python environment from a locked file, installed by `onmysayso setup` |
| D6 | Emphasis ("set a *timer*") | Scored after the reply and written down only; it never decides anything |
| D7 | Repository | One repository with small libraries that can be used alone; the client protocol is versioned |
| D8 | Licences | What ships by default is under a permissive licence; models with other terms are optional and named in `THIRD_PARTY.md` |
| D9 | Ways in | Push-to-talk and hands-free on a web page first; satellites, chat and calls after that |
| D10 | Router | Skills are a fast path chosen by a decision model, hosted or local; whatever is not confidently a skill goes to the chat model |
| D11 | Where the core runs | On a machine that is always on, never on somebody's laptop |
| D12 | A fully hosted voice model | Only by choice, per device, never on a child's device; while it is on, privacy modes do not apply there |
| D13 | Children and uncertain voices | A child's turn gets no hosted second model, no device control and no memory by default; an uncertain voice counts as unknown and is restricted |
| D14 | Partial transcripts | Only the final transcript may go to a hosted service |
| D15 | Comparing core languages | Finished; see D1 |
| D16 | What a hosted decision service keeps | Open: read your provider's terms. Everything can be kept off it with `decisions.router = "local"` or `"off"` |
| D17 | Time for the hosted router | One budget for the whole chain; a slow answer is not waited for |
| D18 | Who may connect | A token for each device, stored as a hash; a device without one is refused |
| D19 | Reaching workers on other machines | Over the servers' own protocols (Wyoming, OpenAI-compatible HTTP) |
| D20 | Which chat model | Any OpenAI-compatible one, hosted or local; with two set, a failing one is replaced by the other where the turn allows it |
| D21 | Speech to text | Any Wyoming server; `apps/mlx-stt-server` for Apple silicon, `deploy/wyoming-faster-whisper` for a processor |
| D22 | Wake word | Found on the device or on the satellite's own machine, with a phrase the household picks |
| D23 | Voices | Each person may have a reply voice; a cloned one only from a recording that person agreed to |
| D24 | Everything that is not a skill | Goes to a chat model with the tools this turn may use, a limited number of steps, and a short sentence when it takes long |
| D25 | Memory | Behind one interface, SQLite on the core's own disk by default; forgetting asks first |
| D26 | Privacy modes and guests | `normal`, `private`, `off_the_record`, with phrases a household can set; a guest is told that nothing is remembered |
| D27 | Recognizing voices | First put off, built since: enrolment by talking, not by reading a script |
| D28 | Picking models | A dated look at what is current before each pick, and tidying up afterwards |
| **D29** | Who is speaking when no voice is recognized | A personal device means its person; a shared device means a guest |
| D30 | The bare word "private" | Makes the turn private: a false alarm costs little, a missed one a lot |
| D31 | Web search and reading pages | Not on private, off-the-record or children's turns; guests may, only the query leaves. Addresses inside the house are refused at every redirect |
| D32 | Database layer | Plain `sqlite3` |
