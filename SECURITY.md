# Security

This is a beta. Most of it was written by AI models, directed by one person who decides what is built, tries it at home and answers for it. It listens in a home, switches things, and remembers what was said, so please
read what it does and does not protect before you rely on it.

## A voice is a signal, not a lock

The assistant can tell the people of a household apart by voice. That is a convenience. A recording, a similar voice, a sibling or a
cloned voice can pass for you. At the easier
settings a stranger is not rarely taken for somebody of the household; [`apps/esphome-satellite/README.md`](apps/esphome-satellite/README.md)
says what each setting costs.

So a voice only moves a request **within** what its device may do, and only the device's token is checked like a key. Do not give an
account, a room device or a voice the right to open doors, buy things, or read out private memories if it would matter that somebody
else did it. By default a recognized voice does not get those rights.

## What is protected

- **Who may connect:** each device has its own token, kept as a hash. Clients on other machines need TLS.
- **What a turn may do:** decided once for each turn, and checked again at each tool call, hosted request and memory access. In doubt it
  is the most restricted answer. The rules are modelled and proved in [`spec/`](spec/README.md); the model is not the program, and tests
  compare the two.
- **What leaves the house:** private, off-the-record, guests' and children's turns do not go to the *second*, hosted model or to a hosted
  decision model. **The main chat model answers everybody:** if that one is hosted, everything said goes there.
- **Reading web pages:** addresses inside your network are refused, also after a redirect.
- **Scripts:** policy scripts and small programs run in a Lua sandbox with limits on steps and memory. A policy script that fails gets the
  most cautious answer. One that runs but is wrong is obeyed, also when it allows more than the built-in rule.
- **Logs** are meant to hold times, lengths and tiers, not words. Two exceptions: a web address that was refused is logged with its host name,
  and the error text of a tool that failed can hold a piece of what was said. Recording and request logs are off until you turn them on. The
  request log, when on, also holds "private" turns, marked as private. "That was wrong" saves the last few turns with their words for 30 days,
  also when the request log is off; private and off-the-record turns are left out.

## What is not protected

- **Sound on your network.** Many voice devices send it unencrypted; the Wyoming speech servers have neither a password nor encryption.
  Keep them on a network you trust.
- **Scenes and scripts.** Locks, covers, valves and the alarm need their own right, which is checked on the words of a request and on
  what Home Assistant says it changed. A scene, script, automation or custom sentence that opens or disarms something under another
  name passes both checks, also for a guest or a child. So does a plain switch wired to a door or gate. Do not expose these to the
  voice assistant of Home Assistant. The first check knows a device by its friendly name only: an alias that you give a lock, cover,
  valve or alarm in Home Assistant is not recognised there. The second check only reports: what it finds has already happened.
- **Sensors about a person.** With `ha.home_tool` on, guests, children and unknown voices are not told a sensor whose name contains the name
  of a person that Home Assistant knows ("Maya phone battery"). One with any other name ("blue tablet battery") is answered like the
  temperature of a room. Name such sensors after the person, or do not expose them to the voice assistant of Home Assistant.
- **The machine itself.** Whoever can read the state directory can read memories, timers and, when turned on, request logs and recordings.
  They are not encrypted.
- **Recording does not stop** when somebody says "private" or "off the record". Those words change what is remembered and where it is sent.
- **Private words are English.** The core recognises "private" and "off the record" (and "keep this private", "privately") **in English only**, and has no setting for other words. Said in another language, the turn is an ordinary one: it is remembered and sent like any other. For a microphone where that matters, set `"default_mode": "private"` (or `"off_the_record"`) on its device in `household.json`.
- **What a model says or wants.** A web page can contain text meant to mislead the model. The limits on tools hold; the words of the answer
  may still be wrong.
- **`apps/ptt-demo` and `apps/ha-voice-shim`** are older programs with their own rules. The shim does not check who sends the `user` field:
  keep it reachable from the voice agent only.
- **Hosted services** you choose have their own terms about what they keep.

## Reporting a problem

Please do not open a public issue for something that could harm a household. Use GitHub's private form: **Security → Advisories → Report a
vulnerability** in [this repository](https://github.com/bglusman/onmysayso/security/advisories/new).

Say what you did, what happened and which commit it was. Leave out names, addresses, keys, recordings and transcripts of real people; a
made-up example is best. An answer can take a week or two. There is no bounty. Only the newest state of `main` gets fixes.
