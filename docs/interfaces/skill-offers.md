# Skills that overlap: the contract for skill authors

Register a skill as a frozen `Skill` (`onmysayso_tools.skill_spec`) with a unique lowercase `name`,
one-line `description`, `examples`, deterministic `read_args` (or `form` / `choice`), either `run` or a
built-in `tool` target, `speak(SkillResult) -> str`, and explicit rights (`cap`, `egress`, `allow_private`,
`allow_guest`, `allow_child`). Skills that do not overlap need nothing else.

For skills whose requests may overlap (for example `"listen to {x}"` or `"play {x}"`):

- **Declare kinds, clashes, and privacy**: set `kinds` to spoken kind words (such as `("ebook", "e-book")`),
  optional `title_words` (default `frozenset({"book", "song", "music", "story", "tale"})`, for which `"X of Y"` and
  `"X for Y"` are treated as titles rather than kind phrases), optional `clashes_with` for explicit links,
  optional `undo_start(args, ctx, result)` to stop what the skill started if the speaker corrects to another
  skill, and `may_be_private=True` (default `False`) if the skill can hold private titles. A tool that only asks (which
  room to play in) has started nothing: its question is spoken as it is, `undo_start` is not called, and for a
  private title in a shared room the question is dropped and the person is told to name a room. Any skill that plays
  or switches something MUST set `changes=True` so a turn that may be the television (`decision.perhaps_the_tv`)
  cannot invoke it, whatever right it names. At start, skills
  sharing a whole-example shape (braced/quoted slots keep
  trailing words, so `"add {x} to the shopping list"` and `"add {x} to the calendar"` do not clash;
  unbraced examples use the leading verb phrase and any trailing prepositional clause, so `"play some jazz"`
  and `"play the hobbit"` clash; implicit groups never form over `stop`, `cancel`, `pause`, `resume`,
  `next`, `undo`, `what`, `when`, or `how`) or `clashes_with` form a clash group. When only one permitted
  skill exists on a turn, no dry run runs and no group option is added to the router.
- **Implement optional `consider(sentence, ctx) -> Offer | None`**: a read-only dry run that checks whether
  this skill can handle `sentence`. Return `None` if it has no match, or an `Offer`:
  - `summary`: one plain line describing what the skill would do.
  - `reason`: closed `OfferReason` (no numeric score), strongest first:
    `NAMED` (kind or household word), `IN_PROGRESS`, `OWN` (exact match in the household's collection),
    `CATALOGUE` (exact match in a large catalogue), `SIMILAR` (never carried out automatically; at most offered).
  - `args`: mapping passed to the real `run`/`tool` call if chosen.
  - `missing`: tuple of open field names still needing values (handed to `form` when present).
  - `private`: `True` if the title must never be spoken aloud in a shared room (carried into any form
    question and final reply).
- **Keep `consider` read-only**: the `DryRunContext` cannot act (it has no dispatcher, no writing memory,
  and no speaker; attempts to call or mutate them raise `DryRunViolation` and yield no offer), but a
  skill's own code still can, so authors must keep `consider` strictly read-only. `ctx` carries `deadline`
  (monotonic timestamp), `remaining_s()`, and a read-only `cancel` signal (`ctx.cancel.is_set()`,
  `ctx.cancel.wait(...)`, `ctx.is_cancelled()`) so `consider` can stop early on timeout or cancel.
- **Timing, privacy, and follow-ups**: group options go into the first router call alongside individual
  skills so ordinary chat makes at most one route call. Permitted skills in a clash group are asked in
  parallel through one fixed-size process worker pool under a shared timeout capped by the time left in the
  turn (default `0.8` s; a second request while a skill is still busy waits for it within its own limit;
  late or failing skills are logged without spoken words). A skill that returns `None` is out; a silent
  skill (no `consider`, late, or failed) stays in, weaker than `OWN` and stronger than `CATALOGUE` only
  when the router picked it by name, else equal to `CATALOGUE`. Kind words of skills in the group are matched
  as whole words anywhere in the sentence without regard to case, using one function whether the router named
  the group or any member; curly apostrophes (`’`, U+2019) are replaced by `'` once before the refusal, kind,
  and answer checks. A refusal word anywhere in the sentence (`not`, `no`, `don't`/`dont`, `do not`,
  `didn't`/`didnt`, `did not`, `without`, `never`, `nothing`, `anything but`, `but not`, `instead of`,
  `rather than`, `no more`) stops code from choosing or excluding any skill: on a new request inside a group
  that also mentions any group member's kind word, no skill of the group runs, no question is stored, any
  open entry is cleared (except on a `perhaps_the_tv` turn), and `run_routed_skill` returns `None` so the
  chat model gets the turn with its usual tools; if no kind word is present (or the router picked a skill
  outside any group), the turn proceeds as without a refusal. Without a refusal, when the router named one
  skill, its own pick stands when its kind word (title word or not, any case) is in the sentence and no other
  group member's non-title-word kind (or household word) is, and another group member's kind overrules the
  router's pick only if that kind is not in `title_words` (or is a household word); when the router named
  the group, `title_words` count only when lowercase, directly after `the`/`a`/`an`/`my`, and not followed by
  `of` or `for` (capitals matter for `title_words` only when the group was named, never for other kinds).
  When exactly one skill's kind remains, that skill stands; none or two decide nothing and the ordinary
  comparison goes on.
  A uniquely named skill is asked alone under the same limit so its `private` mark is known. When any
  silent skill with `may_be_private=True` wins in a shared room, the reply names only the kind. Ties use
  `decisions.skill_order`, overrideable via `policy.decisions.skill_choice` (receives reasons only, never
  spoken words); if still tied, one short question names at most three kinds (silent ones included). Stored
  choice prompts and runner-ups live until the next turn of that person on that device (at most 60 s):
  answers (`yes`, `okay`, and strict whole-sentence choice/correction shapes such as a kind, `no, the <kind>`
  with or without comma, `not the <kind>`, `no, not the <kind>`, `the other one`, or an entry-only refusal
  naming one kind of that entry with nothing left after removing refusal words, kind words, articles,
  pronouns, and the verbs known by the answer shapes—which keeps the entry's original sentence and offers and
  asks the choice question again without the refused kind, while `"not the <kind>"` on a two-choice question
  or single runner-up still runs the sole remaining offer) stay under `addressed`;
  anything longer is treated as a new request (the stored entry is cleared and the sentence is routed), while
  stop, cancel, and ringing keep their usual `addressed` exemption and clear any stored offer without
  starting it. On a turn that may be the television (`decision.perhaps_the_tv`), pending offers and runner-ups
  are never started whatever `changes` declares, and no new offer or question is stored (a known voice's
  stored offer stays open for that voice). A runner-up correction calls the previous skill's optional `undo_start(args, ctx, result)`
  only when the first start succeeded (`SkillStatus.OK`), passing the `SkillResult` returned by `run` or the
  tool; it is limited to the time left in the turn, any error is caught and logged without spoken words, and
  a skill must check itself that it still plays what it started before stopping it. Switching back is allowed
  once more within the original 60 s window.

**Checking a household:** the core's `--check` lists each clash group in plain words, the requests that clash, the order that will be
used and how to change it (silent when nothing clashes), and flags unknown skill names in `decisions.skill_order` as problems.
