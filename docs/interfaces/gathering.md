# Gathering: shared sessions across rooms and households

Common base for intercom, calls, and shared turn-based play across rooms and homes.
Implementation: `core-py/household/gathering.py`. Status: groundwork, off by default (`gathering.enabled = false`).
`brain.py` currently only creates the service with an empty `ContactList` when enabled; no spoken skill or transport is
wired yet.

> **Naming note:** `tests/test_core_names_no_skill.py` forbids skill words such as `game` and `questions` in new files
> under `core-py/household/`. The core library uses `play` (`GatheringKind.PLAY`, `ContactRight.PLAY`), and the Game of
> Questions proof adapter lives at `core-py/tests/gathering_questions.py`. The ratchet was not weakened.

## Core model

- **Ref and gathering**: every public method, callback, `GatheringView`, and `AuditEntry` uses `Ref(peer, id)`, never a
  bare id. Ids are 128-bit random strings (`secrets.token_hex(16)`, injectable `id_source` for tests). No counters are
  exposed in ids or acks.
- **Seat**: each peer in a gathering has a single `Seat` record in one of four states — `invited`, `ringing`, `joined`,
  or `gone` — carrying its `household_id`, deadline, last heard time, pause time, member, outgoing queue, and receive
  stream. One transition function moves a seat forward and performs everything that belongs to that step.
- **Ending rule**: at the host, a gathering ends when no seat is `invited`, `ringing`, or `joined`, or — once someone
  has joined — when the last `joined` seat has gone (and any seats still `ringing` are told `close`). A guest's `close`,
  `leave`, `decline`, or `stop` at the host only ever moves that seat: `stop` for all is only valid from a `joined`
  member in `play`; in a `call` everyone leaves for themselves; a ringing seat can only decline.
- **Kinds**: `play` (has `idle_s`, refuses `sound`) and `call` (no idle limit because sound never passes through here;
  first room to answer wins and withdraws all other open invitations at once).
- **Member**: `household_id`, `place` (room chosen by that household), `label`, and `untrusted` (`True` when parsed
  from the wire). Extra wire keys (accounts, approvals, other rooms) are stripped. Within a home, a contact entry may
  pin `room` and a room cannot claim the host's own `place`. Outside a home, any remote member carrying our own
  `household_id` (other than our own local member) is refused.
- **Limits** (per-household settings, no shared upper ceilings):

| Setting | Default | Meaning |
| --- | --- | --- |
| `ring_s` | `45.0` s | Maximum ring duration; sent as shrinking `remaining_s` on every invite retry |
| `idle_s` | `300.0` s | Idle timeout for `play` only (`call` has no idle limit) |
| `max_s` | `3600.0` s | Maximum session duration; negotiated to `min(host, guest)` at `accept` |
| `host_pause_s` | `30.0` s | Silence or link-down grace before pause; `2 * host_pause_s` closes either side; negotiated to `max(host, guest)` at `accept`, at most `longest_pause_s` (300 s) (along with heartbeat interval) |
| `retry_s` | `1.0` s | Reliable retransmission interval while peer is `up` |
| `max_turn_chars` | `500` | Maximum turn text length (turns longer than the receiver's limit are acked and dropped) |
| `max_label_chars` | `64` | Maximum length for labels, places, and household ids |
| `max_sound_chars` | `256` | Maximum length for opaque single-line printable `sound` descriptors |
| `max_frame_bytes` | `16384` | Iterative pre-parse frame size limit (estimated UTF-8/container bytes) |
| `max_frame_depth` | `8` | Iterative pre-parse nesting depth limit (no recursion on wire data) |
| `max_state_bytes` | `4096` | Maximum cleaned `public_state` size |
| `max_seq_gap` | `32` | Maximum out-of-order buffer depth and sequence gap (beyond it: dropped without ack) |
| `max_seen_ids` | `256` | Bounded dedupe cache per stream and per record |
| `max_members` | `32` | Maximum members in one gathering |
| `max_open_records` | `128` | Maximum concurrent non-closed gatherings |
| `max_closed_records` | `256` | Maximum retained closed records (oldest evicted first) |
| `closed_retention_s` | `120.0` s | Retention time for closed records (dedupe + late-event wakeups) |
| `max_rings_per_window` | `3` | Maximum rings per contact per window (plus at most 1 ringing invite at a time) |
| `ring_window_s` | `600.0` s | Rate-limit window for rings per contact (10 minutes) |
| `decline_cooldown_s` | `60.0` s | Pause after a decline before the same contact may ring again |
| `max_audit_entries` | `1000` | Bounded in-memory audit deque length (use `audit_sink` for persistence) |

## What the other home learns and when

| Stage | Caller learns about receiver | Receiver learns about caller |
| --- | --- | --- |
| **Before ringing** (denied/unknown/rate-limited/out of hours/unapproved child) | Nothing: zero replies, no ack, no error, no decline | Nothing: silent drop, no record, no ring, no audit |
| **While ringing** (authorized invite accepted to ring) | Ack only (random `event_id`, no counters); `close` with neutral `ended` if cancelled or rights revoked | Only `kind`, cleaned `label` (untrusted), and `remaining_s` — **no `sound`, no room, no members, no state** |
| **After answering** (`accept` confirmed by `member_joined`) | Chosen `label`, chosen `place` (`room` of the answering service), `max_s`, `pause_s`, `hb_s`, `turn` text (if sent), heartbeats, `leave`/`stop` | Host member (`household_id`, `place`, `label`), current member list (filtered against own `household_id`), negotiated `max_s`/`pause_s`/`hb_s`, `public_state` (wrapped `RemoteState`), `sound` descriptor (calls only, wrapped `RemoteSound`), heartbeats, `member_left`, `close` |

## Messages

Every frame is checked iteratively for type, size, and depth before anything else. Versioned `Event` (`PROTOCOL_VERSION = 1`)
carries `version`, `event_id` (128-bit random), `sender` (`household_id`), `seq`, `gathering_id` (128-bit random),
`kind`, and `payload`:

- `invite`: `kind`, `label`, `remaining_s` (no `sound`, no `host_member`, no `members`).
- `accept`: `member`, `max_s`, `pause_s`, `hb_s`. Valid only while that peer's seat is `invited` or `ringing` and before
  its deadline. Any `accept` for a dead, expired, closed, or unknown gathering (from a contact with rights) gets `close`.
- `decline`: `{}`. Moves only the declining seat to `gone`; host stays open if other seats remain.
- `member_joined`: `member`, `members`, `max_s`, `pause_s`, `hb_s` (confirms accept before any `sound` is sent).
- `member_left`: `member`, `members` (broadcast to remaining `joined` seats when a peer leaves or is dropped).
- `turn`: `text` (host ignores any wire member identity and uses the canonical member fixed at `accept`).
- `state`: `state_version`, `state` (host-only public view; delivered as `RemoteState(..., untrusted=True)`).
- `sound`: `sound` (calls only, never `play`; sent only after `accept` is confirmed; delivered as `RemoteSound`).
- `leave` / `stop`: `{}` (close locally first, then send; while ringing, guests always send `decline`; in `call`, guests
  always send `leave` and host treats `stop` as `leave`).
- `close`: `reason` (neutral `ended` on any revocation/hours/`until`/glare so the reason is never leaked).
- `heartbeat`: `{}` (unreliable, both directions every negotiated `hb_s = max(0.25, host_pause_s / 5)` while `open`).
- `ack`: `ack_id`, `ack_seq` (random `event_id`; only to authenticated contacts with a seat in that gathering).

**Expiry, retries, and ordering:**
- `invite` expires at `created_at + ring_s`; `remaining_s` is recomputed on every retry. If the link supplies `age_s`, the receiver subtracts `age_s` from `remaining_s` and drops already-expired
  invitations (a log line, no reply); an age just below zero counts as 0; if `age_s` is `None`, the invitation is capped at `ring_s` from the receiver's own first sight.
- All other reliable messages expire after `host_pause_s` (never resent forever). On close, non-terminal items are
  dropped from each seat's outbox; terminal `close`/`leave`/`stop`/`decline` retry until `host_pause_s` (or the seat's
  deadline while `invited`).
- A hang-up or timeout sends `close` to every invited home, also to one that has not confirmed the invitation: its `ack` may have been
  lost while it rings. An answer to a gathering that is over gets a `close`, but only for a contact that could call at that moment, and
  not more often than twice in `retry_s`. Everybody else gets nothing.
- Out-of-order events within `max_seq_gap` are buffered; events beyond `max_seq_gap` are dropped without ack.
  Terminal `close` (from host) and `close`/`leave`/`stop`/`decline` (from `invited`/`ringing` peer) apply immediately
  even across a gap.
- `stream.next_seq` advances before invoking callbacks, so a callback exception never stalls later `leave`/`stop`.
- Closed records never reopen; late `heartbeat`/`state`/`sound`/`turn`/`accept` trigger one neutral `close("ended")`
  (for `accept`, only when the contact has rights).
- Simultaneous calls (`glare`) resolve only when both invitations are genuinely open (`ringing`, acked, and unexpired)
  at that moment; dropped, declined, or expired invitations do not count. The smaller `(household_id, peer_id)` hosts.
- Incoming invitations from a peer we are currently calling are counted in the ring limit before glare creates any record.

## Operational contract (`tick`, threading, `send`, restarts)

- **Call `tick()` regularly**: recommended every `0.5`–`1.0` s. Without `tick()`, ring timeouts, `max_s`, `idle_s`,
  hours/`until` enforcement, `on_ending_soon`, heartbeats, `host_lost`, retries, and memory pruning do not run.
- **Single thread**: `GatheringService` has no locks. Call all methods (`invite`, `answer`, `tick`, `on_message`,
  `set_contacts`, `leave`, `stop`, etc.) from one thread or event loop.
- **`send` may raise or fail**: every `link.send` call and every callback (`on_incoming`, `on_turn`, `on_state`,
  `on_sound`, `on_closed`, `on_pause`, `on_ending_soon`, `on_member_joined`, `on_member_left`, `audit_sink`) is wrapped
  and logged without message contents. `leave()`, `stop()`, and `decline()` always close locally first, then send.
  `send` should still be non-blocking.
- **Restarts**: all state and in-memory audit entries are lost on restart. There is no recovery of open calls.
  Because heartbeats run both ways while `open`, the surviving home pauses after negotiated `pause_s` of silence and
  closes with `host_lost` after `2 * pause_s` **even when the link reports `up`**. Random 128-bit ids guarantee the next
  call after restart is not mistaken for an old closed record. Persist child audit records via `audit_sink`.

## Link contract (Matrix, mTLS, etc.)

`Link` defines `send(peer, message)`, `on_message(peer, message, age_s=None)`, and `peer_state(peer) -> PeerState`.
Built-ins: `LocalLink` (in-process queued FIFO) and `LossyLink` (seeded drop/dup/delay/reorder/partition test link).
A link that stores messages (such as Matrix) must pass `age_s` to `on_message(peer, message, age_s)`, so that old invitations never
ring: how long **this** message has been under way, counted from when it was sent (each repeat is a message of its own), best by one
clock, for example the server's own age. If it cannot know, pass `age_s=None`; never pass 0 for a message that was stored.
Any real transport (Matrix, mTLS, Noise) placed behind `Link` MUST provide:

1. **Authenticated peer identity**: `peer` passed to `on_message` is cryptographically verified; peers cannot spoof
   another peer id.
2. **Confidentiality and integrity**: encrypted and tamper-protected frames.
3. **No downgrade or cross-session replay across distinct keys/identities**.
4. **Honest `peer_state` — plus liveness**: report `down` when known unreachable, *without* assuming `up` means the
   remote process still remembers the gathering (heartbeats handle silent restarts).
5. **Bounded wire frame sizes and nesting depth** before JSON decoding, matching `max_frame_bytes` and `max_frame_depth`.
6. **Non-blocking `send`** invoked on the single service thread (exceptions are tolerated and logged without payload).

## Rights, children, and untrusted input

- **One predicate (`may`)**: `may(contact, kind, room, now, is_child=..., household_id=...)` checks contact presence,
  child approval, matching `household_id` (when a seat already exists), right, `until`, `hours`, and allowed `rooms`. It
  is evaluated on `invite()`, incoming `invite`, `answer()`, `accept`, `set_contacts()`, before `send_turn`/
  `publish_state`/`set_sound`, on incoming events, and on every `tick()`.
- **`set_contacts(contacts)`**: immediately removes anyone who lost rights or whose `household_id` changed, closing both
  sides right away with one neutral `close("ended")` / `leave` / `decline`.
- **Hours and `until`**: equal hours like `(8, 8)` raise `ValueError`; `until=date.max` is handled without overflow.
  Five minutes (`300` s) and one minute (`60` s) before hours or `until` end, `on_ending_soon(ref, seconds_left)` fires.
  At the boundary, the gathering closes with `ended`.
- **Children**: configure `is_child=True`, `child_rooms`, and/or `child_labels` on `GatheringService`. Any contact with
  `for_child=True` **or** any invitation to/from a child room or child label requires a named adult in
  `Contact.approved_by` (non-empty printable string), or it does not ring anywhere. Duplicate `Contact` entries for one
  peer raise `ValueError`.
- **Wall-clock audit**: `AuditEntry` uses `Ref` and injected `wall_clock()` (`datetime`), records who, when, how it
  ended, and `approved_by` — never turn text, state, or sound descriptors — and emits to `audit_sink` on start and end.
- **Untrusted data**: all remote labels, places, turn texts (`RemoteTurn`), state objects (`RemoteState`), sound
  descriptors (`RemoteSound`), and wire members (`Member.untrusted=True`) are cleaned of control characters, line
  breaks, and bidi overrides; malformed sound descriptors are rejected outright.

## What is not solved here

- **Host migration**: if the host disappears permanently, the gathering closes rather than migrating.
- **Clock skew**: `hours` and `until` use each household's own local wall clock.
- **Media transport**: audio negotiation, codecs, TURN/SFU, and microphone gating live outside this module.
- **Spoken skill & wiring**: `gathering.enabled` defaults to `false`; `brain.py` does not yet bind a transport, call
  `tick()`, or load contacts/limits from config.
