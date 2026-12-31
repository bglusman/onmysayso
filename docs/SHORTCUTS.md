# Shortcuts register

Shortcuts taken on purpose, so that nobody mistakes them for the design. "Cost" is what it would take to do it properly.

| Shortcut | Where | Why | Cost |
|---|---|---|---|
| Synthetic voices and public recordings instead of many real people | `evals/` | Recordings of a household do not belong in a repository | Medium: consented recordings of more people, and running the evaluations again |
| Licences read by us, not by a lawyer | `THIRD_PARTY.md` | No legal review | Must be checked before anybody ships this as a product |
| English only | the skills, the wake phrases, the fixed lines | One household's language | High: other languages, and an evaluation for each |
| Devices are entries in a file, with hashed tokens | `core-py/household/config.py` | Enough for one household; the admin page can add them | Low |
| The brain runs in a worker thread of the core | `core-py/household/brain.py` | The shortest way to use the Python libraries | Medium: a supervised process |
| No conversation history beyond 8 turns for each connection, in memory | `core-py/household/memory_view.py` | A small context, no history API | Low |
| The agent loop exists twice | `HouseholdAgent.run_turn` in `core-py/household/brain.py` and `Agent.run` in `libs/onmysayso-tools/src/onmysayso_tools/agent.py` | The core was built apart from the demo. They differ: the core checks for a cancel before each step and offers tools through `TurnAccess` | Medium: hooks in `Agent.run` |
| Two persistent timer schedulers | `core-py/household/timers.py` and `apps/ha-voice-shim/src/ha_voice_shim/timers.py` | The same; a fix has to be made twice | Medium: one scheduler in `onmysayso_tools` |
| The table from tool to capability is written by hand twice | `TOOL_CAP` in `core-py/household/authority.py` and in `apps/ha-voice-shim/src/ha_voice_shim/identity.py` | The same; a test compares the set of names | Medium: put it on the tool itself |
| `AbortableOpenAIToolChat.chat` copies `OpenAIToolChat.chat` | `core-py/household/llm.py` | An immediate stop needs the connection, which the library does not hand out | Low |
| A light or other Home Assistant call that is under way when a turn is cancelled still happens | `core-py/household/brain.py` | An HTTP call cannot be called back; it takes at most 5 s | Medium: undo, or check inside the client |
| Off-the-record and guests' timers are lost at a restart | `core-py/household/brain.py` | Nothing about them may reach the disk | Low, if a household wants it otherwise |
| A timer that is due at the very moment the process is killed may not ring | `core-py/household/timers.py` (`_claim`, `_try_fire`) | Marking it first keeps it from ringing twice | Medium: note the delivery too |
