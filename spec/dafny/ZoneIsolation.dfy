// Formal reference model for memory-zone routing and isolation.
//
// Abstracts Python source:
//   libs/librarian-memory/src/librarian_memory/zones.py
//   - ZoneRouter.select (6-tier precedence, phrase override TTL, exit/default clearing)
//   - ZoneConfig.allows_reader (guest/unknown denial, wildcard vs explicit reader allowlist)
//   - ZoneToolStore read paths (single-zone reads, cross_zone_read forbidden by parse_zones_config)
//
// Deliberate abstractions / omissions:
//   - Regex phrase matching, exit phrase matching, time-window evaluation, and
//     room/device/account string matching are abstracted into precomputed booleans
//     per rule in the turn context (*Hit flags). Each *Hit flag already incorporates
//     the rule's time-window condition and whether the rule has that trigger kind;
//     windowOnlyHit indicates a pure time-window rule whose window matches now.
//   - Zone names are represented as nat IDs ("z<id>"). The Python tie-breaker sorts
//     by (reader_rank, zone_name); for IDs 0..9 lexicographic name order equals
//     numeric order.
//   - Session IDs are represented as nat, where 0 stands for the empty session ID. zones.py guards every read, write and
//     pop of its override table with `if skey:`, so a turn with an empty session id neither stores, reads nor clears an
//     override (there is no shared "_default" slot).
//   - Guests and unidentified/unknown people are both modeled as None (no person ID). A person must also be on the roster
//     (roster.known) before any zone lets them read.
//   - Timestamps and TTLs are modeled in integer minutes (nat).
//   - Precedence, tie-breaking, override bookkeeping, config validation, and
//     per-zone read isolation are modeled faithfully.

include "Json.dfy"

module ZoneIsolation {
  import J = Json

  // ---------------------------------------------------------------------------
  // Core domain types
  // ---------------------------------------------------------------------------

  type ZoneId = nat

  datatype Option<T> = None | Some(value: T)

  datatype Rule = Rule(
    zone: ZoneId,
    ttlMin: nat,
    phraseHit: bool,
    exitHit: bool,
    accountHit: bool,
    deviceHit: bool,
    roomHit: bool,
    windowOnlyHit: bool
  )

  datatype Zone = Zone(
    id: ZoneId,
    wildcard: bool,
    readerCount: nat,
    crossZoneRead: set<ZoneId>,
    readerAllowed: set<nat>
  )

  datatype ZonesConfig = ZonesConfig(
    defaultZone: ZoneId,
    zones: map<ZoneId, Zone>,
    rules: seq<Rule>
  )

  datatype Override = Override(
    zone: ZoneId,
    expiresMin: nat
  )

  datatype Ctx = Ctx(
    session: nat,
    hasUtterance: bool,
    nowMin: nat
  )

  type Events = map<ZoneId, set<nat>>

  // ---------------------------------------------------------------------------
  // Configuration and state validity
  // ---------------------------------------------------------------------------

  // Matches parse_zones_config validation in zones.py:
  // - default_zone must exist in zones
  // - every rule's target zone must exist in zones
  // - every rule's ttl_minutes must be > 0 (zones.py:265 rejects 0 at load time)
  // - every zone is keyed by its own id and has cross_zone_read empty
  ghost predicate ValidConfig(cfg: ZonesConfig) {
    cfg.defaultZone in cfg.zones &&
    (forall i :: 0 <= i < |cfg.rules| ==> cfg.rules[i].zone in cfg.zones && cfg.rules[i].ttlMin > 0) &&
    (forall z :: z in cfg.zones ==>
      cfg.zones[z].id == z && cfg.zones[z].crossZoneRead == {})
  }

  // Router state invariant: all stored overrides point to configured zones
  // (maintained inductively by Select from an initially empty map).
  ghost predicate ValidState(cfg: ZonesConfig, st: map<nat, Override>) {
    forall k :: k in st ==> st[k].zone in cfg.zones
  }

  // Storage invariant: each event is appended to at most one zone's storage,
  // so distinct zones hold pairwise disjoint event-ID sets.
  ghost predicate DisjointEvents(events: Events) {
    forall z1, z2 :: z1 in events && z2 in events && z1 != z2 ==>
      events[z1] !! events[z2]
  }

  // ---------------------------------------------------------------------------
  // Routing helpers and Select
  // ---------------------------------------------------------------------------

  // Session 0 stands for the empty session id: no override is stored, read or cleared for it (`if skey:` in zones.py).
  predicate Keyed(session: nat) { session != 0 }

  // Wildcard zones are least specific (rank 1000000); otherwise rank by readerCount.
  function ZoneRank(z: Zone): nat {
    if z.wildcard then 1000000 else z.readerCount
  }

  predicate BetterZone(cfg: ZonesConfig, a: ZoneId, b: ZoneId)
    requires a in cfg.zones && b in cfg.zones
  {
    var ra := ZoneRank(cfg.zones[a]);
    var rb := ZoneRank(cfg.zones[b]);
    ra < rb || (ra == rb && a < b)
  }

  function Pick(cfg: ZonesConfig, candidates: seq<ZoneId>): (winner: ZoneId)
    requires |candidates| > 0
    requires forall i :: 0 <= i < |candidates| ==> candidates[i] in cfg.zones
    ensures winner in cfg.zones
    ensures winner in candidates
    decreases |candidates|
  {
    if |candidates| == 1 then
      candidates[0]
    else
      var rest := Pick(cfg, candidates[1..]);
      if BetterZone(cfg, candidates[0], rest) then candidates[0] else rest
  }

  // Tier 1 scan in rule order: first rule with exitHit or (zone == defaultZone && phraseHit) wins.
  function HasExitOrDefaultPhrase(rules: seq<Rule>, defaultZone: ZoneId): bool
    decreases |rules|
  {
    if |rules| == 0 then
      false
    else if rules[0].exitHit || (rules[0].zone == defaultZone && rules[0].phraseHit) then
      true
    else
      HasExitOrDefaultPhrase(rules[1..], defaultZone)
  }

  function FilterPhraseNonDefault(rules: seq<Rule>, defaultZone: ZoneId): (res: seq<Rule>)
    ensures forall r :: r in res ==> r in rules
    decreases |rules|
  {
    if |rules| == 0 then []
    else
      var tail := FilterPhraseNonDefault(rules[1..], defaultZone);
      if rules[0].phraseHit && rules[0].zone != defaultZone then [rules[0]] + tail else tail
  }

  function FilterAccount(rules: seq<Rule>): (res: seq<Rule>)
    ensures forall r :: r in res ==> r in rules
    decreases |rules|
  {
    if |rules| == 0 then []
    else
      var tail := FilterAccount(rules[1..]);
      if rules[0].accountHit then [rules[0]] + tail else tail
  }

  function FilterDevice(rules: seq<Rule>): (res: seq<Rule>)
    ensures forall r :: r in res ==> r in rules
    decreases |rules|
  {
    if |rules| == 0 then []
    else
      var tail := FilterDevice(rules[1..]);
      if rules[0].deviceHit then [rules[0]] + tail else tail
  }

  function FilterRoom(rules: seq<Rule>): (res: seq<Rule>)
    ensures forall r :: r in res ==> r in rules
    decreases |rules|
  {
    if |rules| == 0 then []
    else
      var tail := FilterRoom(rules[1..]);
      if rules[0].roomHit then [rules[0]] + tail else tail
  }

  function FilterWindowOnly(rules: seq<Rule>): (res: seq<Rule>)
    ensures forall r :: r in res ==> r in rules
    decreases |rules|
  {
    if |rules| == 0 then []
    else
      var tail := FilterWindowOnly(rules[1..]);
      if rules[0].windowOnlyHit then [rules[0]] + tail else tail
  }

  function RuleZones(rules: seq<Rule>): (res: seq<ZoneId>)
    ensures |res| == |rules|
    ensures forall i :: 0 <= i < |rules| ==> res[i] == rules[i].zone
    decreases |rules|
  {
    if |rules| == 0 then []
    else [rules[0].zone] + RuleZones(rules[1..])
  }

  function MaxTtlForZone(rules: seq<Rule>, z: ZoneId): nat
    decreases |rules|
  {
    if |rules| == 0 then 0
    else
      var rest := MaxTtlForZone(rules[1..], z);
      if rules[0].zone == z && rules[0].ttlMin > rest then rules[0].ttlMin else rest
  }

  // Every rule picked out of a valid config targets a configured zone, so its zone list is a legal Pick argument.
  lemma RuleZonesInZones(cfg: ZonesConfig, rules: seq<Rule>)
    requires forall i :: 0 <= i < |rules| ==> rules[i].zone in cfg.zones
    ensures forall i :: 0 <= i < |RuleZones(rules)| ==> RuleZones(rules)[i] in cfg.zones
  {
  }

  lemma SubRulesInZones(cfg: ZonesConfig, sub: seq<Rule>)
    requires ValidConfig(cfg)
    requires forall r :: r in sub ==> r in cfg.rules
    ensures forall i :: 0 <= i < |sub| ==> sub[i].zone in cfg.zones
  {
    forall i | 0 <= i < |sub| ensures sub[i].zone in cfg.zones {
      assert sub[i] in sub;
      assert sub[i] in cfg.rules;
      var j :| 0 <= j < |cfg.rules| && cfg.rules[j] == sub[i];
    }
  }

  // The zone chosen from the non-empty rule list `sub` (a filtered sub-list of the config's rules).
  function PickRules(cfg: ZonesConfig, sub: seq<Rule>): (z: ZoneId)
    requires ValidConfig(cfg)
    requires |sub| > 0
    requires forall r :: r in sub ==> r in cfg.rules
    ensures z in cfg.zones
  {
    SubRulesInZones(cfg, sub);
    RuleZonesInZones(cfg, sub);
    Pick(cfg, RuleZones(sub))
  }

  function SelectTier2To6Zone(cfg: ZonesConfig): (z: ZoneId)
    requires ValidConfig(cfg)
    ensures z in cfg.zones
  {
    var acc := FilterAccount(cfg.rules);
    if |acc| > 0 then
      PickRules(cfg, acc)
    else
      var dev := FilterDevice(cfg.rules);
      if |dev| > 0 then
        PickRules(cfg, dev)
      else
        var rm := FilterRoom(cfg.rules);
        if |rm| > 0 then
          PickRules(cfg, rm)
        else
          var win := FilterWindowOnly(cfg.rules);
          if |win| > 0 then
            PickRules(cfg, win)
          else
            cfg.defaultZone
  }

  // Exact ZoneRouter.select semantics:
  //   1. Tier 1 (if hasUtterance):
  //        - exitHit or (zone == defaultZone && phraseHit) -> clear override, return defaultZone
  //        - else non-default phraseHits -> Pick winner, set override with max ttl for winner
  //   2. Active override check:
  //        - if skey in st && nowMin < expiresMin -> return override zone
  //        - if skey in st && nowMin >= expiresMin -> remove expired override, continue
  //      (every override access above is skipped when the session id is empty, session 0)
  //   3. Tiers 2..6: account -> device -> room -> windowOnly -> defaultZone.
  function Select(cfg: ZonesConfig, st: map<nat, Override>, ctx: Ctx): (res: (ZoneId, map<nat, Override>))
    requires ValidConfig(cfg)
    requires ValidState(cfg, st)
    ensures res.0 in cfg.zones
    ensures ValidState(cfg, res.1)
  {
    var k := ctx.session;
    var keyed := Keyed(k);
    if ctx.hasUtterance && HasExitOrDefaultPhrase(cfg.rules, cfg.defaultZone) then
      (cfg.defaultZone, if keyed then st - {k} else st)
    else
      var phraseHits := if ctx.hasUtterance then FilterPhraseNonDefault(cfg.rules, cfg.defaultZone) else [];
      if |phraseHits| > 0 then
        var winner := PickRules(cfg, phraseHits);
        var ttl := MaxTtlForZone(phraseHits, winner);
        (winner, if keyed then st[k := Override(winner, ctx.nowMin + ttl)] else st)
      else if keyed && k in st && ctx.nowMin < st[k].expiresMin then
        (st[k].zone, st)
      else
        var stAfter := if keyed && k in st then st - {k} else st;
        (SelectTier2To6Zone(cfg), stAfter)
  }

  // ---------------------------------------------------------------------------
  // Memory read and reader authorization model
  // ---------------------------------------------------------------------------

  // Matches ZoneConfig.allows_reader: guests and unknown people (None) are never allowed, a person the roster does not
  // know (roster.known) is never allowed, and a known person needs a wildcard zone or to be listed as a reader.
  predicate AllowsReader(z: Zone, person: Option<nat>, roster: set<nat>) {
    match person
    case None => false
    case Some(p) => p in roster && (z.wildcard || p in z.readerAllowed)
  }

  // Set of zones a read path would consult for a turn routed to `routed`.
  function ReadZones(cfg: ZonesConfig, routed: ZoneId): set<ZoneId>
    requires routed in cfg.zones
  {
    {routed} + cfg.zones[routed].crossZoneRead
  }

  // Matches ZoneToolStore read path: reads the zones of ReadZones (the routed zone and whatever it may cross-read, which
  // a valid config makes empty) if AllowsReader holds.
  function ReadFor(
    cfg: ZonesConfig,
    roster: set<nat>,
    events: Events,
    routed: ZoneId,
    person: Option<nat>
  ): set<nat>
    requires ValidConfig(cfg)
    requires routed in cfg.zones
  {
    if AllowsReader(cfg.zones[routed], person, roster) then
      UnionOver(events, ReadZones(cfg, routed))
    else
      {}
  }

  // Every event stored in any of the zones `zs`.
  function UnionOver(events: Events, zs: set<ZoneId>): set<nat> {
    set z, e | z in zs && z in events && e in events[z] :: e
  }

  lemma UnionOverSingleton(events: Events, z: ZoneId)
    ensures UnionOver(events, {z}) == (if z in events then events[z] else {})
  {
    if z in events {
      forall e ensures e in UnionOver(events, {z}) <==> e in events[z] {
        if e in events[z] { assert z in {z} && z in events && e in events[z]; }
      }
    }
  }

  // The read set for a person who may read the routed zone of a valid config is exactly that zone's events.
  lemma ReadForAllowed(cfg: ZonesConfig, roster: set<nat>, events: Events, routed: ZoneId, person: Option<nat>)
    requires ValidConfig(cfg) && routed in cfg.zones
    ensures ReadFor(cfg, roster, events, routed, person) ==
            (if AllowsReader(cfg.zones[routed], person, roster) && routed in events then events[routed] else {})
  {
    if AllowsReader(cfg.zones[routed], person, roster) {
      P4c_ConfigForbidsCrossZoneRead(cfg, routed);
      UnionOverSingleton(events, routed);
    }
  }

  // ---------------------------------------------------------------------------
  // Formal properties P4a - P4e
  // ---------------------------------------------------------------------------

  // (P4a) No read from zone B in a turn routed to zone A:
  // the returned event set is a subset of events[routed] and disjoint from events[otherZone].
  lemma P4a_NoCrossZoneRead(
    cfg: ZonesConfig,
    roster: set<nat>,
    events: Events,
    routed: ZoneId,
    person: Option<nat>,
    otherZone: ZoneId
  )
    requires ValidConfig(cfg)
    requires DisjointEvents(events)
    requires routed in cfg.zones
    requires routed in events
    requires otherZone in events && otherZone != routed
    ensures ReadFor(cfg, roster, events, routed, person) <= events[routed]
    ensures ReadFor(cfg, roster, events, routed, person) !! events[otherZone]
  {
    P4c_ConfigForbidsCrossZoneRead(cfg, routed);
    var read := ReadFor(cfg, roster, events, routed, person);
    forall e | e in read ensures e in events[routed] && e !in events[otherZone] {
      assert ReadZones(cfg, routed) == {routed};
    }
  }

  lemma P4a_NoCrossZoneReadAfterSelect(
    cfg: ZonesConfig,
    roster: set<nat>,
    st: map<nat, Override>,
    ctx: Ctx,
    events: Events,
    person: Option<nat>,
    otherZone: ZoneId
  )
    requires ValidConfig(cfg)
    requires ValidState(cfg, st)
    requires DisjointEvents(events)
    requires forall z :: z in cfg.zones ==> z in events
    requires otherZone in events
    ensures var res := Select(cfg, st, ctx);
            res.0 in cfg.zones &&
            ReadFor(cfg, roster, events, res.0, person) <= events[res.0] &&
            (otherZone != res.0 ==> ReadFor(cfg, roster, events, res.0, person) !! events[otherZone])
  {
    var res := Select(cfg, st, ctx);
    P4c_ConfigForbidsCrossZoneRead(cfg, res.0);
    assert res.0 in events;
    if otherZone != res.0 {
      P4a_NoCrossZoneRead(cfg, roster, events, res.0, person, otherZone);
    }
    forall e | e in ReadFor(cfg, roster, events, res.0, person) ensures e in events[res.0] {
      assert ReadZones(cfg, res.0) == {res.0};
    }
  }

  // (P4b) Phrase overrides never cross speakers (session keys):
  ghost predicate AgreeAt(st1: map<nat, Override>, st2: map<nat, Override>, k: nat) {
    (k in st1 <==> k in st2) && (k in st1 ==> st1[k] == st2[k])
  }

  // P4b(1): Select modifies overrides ONLY at the key ctx.session, and not at all for the empty session id (session 0).
  lemma P4b_OverrideFrame(
    cfg: ZonesConfig,
    st: map<nat, Override>,
    ctx: Ctx,
    otherKey: nat
  )
    requires ValidConfig(cfg)
    requires ValidState(cfg, st)
    requires !Keyed(ctx.session) || otherKey != ctx.session
    ensures var res := Select(cfg, st, ctx);
            AgreeAt(st, res.1, otherKey)
  {
  }

  // P4b(0): a turn with an empty session id never stores, reads or clears an override, so it cannot leak a phrase
  // override to (or inherit one from) any other turn.
  lemma P4b_EmptySessionNeverStores(cfg: ZonesConfig, st: map<nat, Override>, ctx: Ctx)
    requires ValidConfig(cfg)
    requires ValidState(cfg, st)
    requires !Keyed(ctx.session)
    ensures Select(cfg, st, ctx).1 == st
  {
  }

  // P4b(2): Select's returned zone and resulting override at ctx.session
  // depend only on the input override at ctx.session (and not at all on the table for the empty session id).
  lemma P4b_OverrideIsolation(
    cfg: ZonesConfig,
    st1: map<nat, Override>,
    st2: map<nat, Override>,
    ctx: Ctx
  )
    requires ValidConfig(cfg)
    requires ValidState(cfg, st1)
    requires ValidState(cfg, st2)
    requires !Keyed(ctx.session) || AgreeAt(st1, st2, ctx.session)
    ensures var res1 := Select(cfg, st1, ctx);
            var res2 := Select(cfg, st2, ctx);
            res1.0 == res2.0 && (!Keyed(ctx.session) || AgreeAt(res1.1, res2.1, ctx.session))
  {
  }

  // (P4c) Valid configs forbid cross-zone reads: crossZoneRead is empty for every zone,
  // and the read zone set for any routed zone is exactly {routed}.
  lemma P4c_ConfigForbidsCrossZoneRead(cfg: ZonesConfig, routed: ZoneId)
    requires ValidConfig(cfg)
    requires routed in cfg.zones
    ensures forall z :: z in cfg.zones ==> cfg.zones[z].crossZoneRead == {}
    ensures ReadZones(cfg, routed) == {routed}
  {
  }

  // (P4d) Guests and unknown people (None) are never allowed to read and get {}.
  lemma P4d_GuestAndUnknownReadNothing(
    cfg: ZonesConfig,
    roster: set<nat>,
    events: Events,
    routed: ZoneId
  )
    requires ValidConfig(cfg)
    requires routed in cfg.zones
    ensures !AllowsReader(cfg.zones[routed], None, roster)
    ensures ReadFor(cfg, roster, events, routed, None) == {}
  {
  }

  lemma P4d_UnauthorizedPersonReadsNothing(
    cfg: ZonesConfig,
    roster: set<nat>,
    events: Events,
    routed: ZoneId,
    personId: nat
  )
    requires ValidConfig(cfg)
    requires routed in cfg.zones
    requires !cfg.zones[routed].wildcard
    requires personId !in cfg.zones[routed].readerAllowed
    ensures !AllowsReader(cfg.zones[routed], Some(personId), roster)
    ensures ReadFor(cfg, roster, events, routed, Some(personId)) == {}
  {
  }

  // A person the roster does not know reads nothing, even on a wildcard zone or when listed as a reader.
  lemma P4d_PersonOffTheRosterReadsNothing(
    cfg: ZonesConfig,
    roster: set<nat>,
    events: Events,
    routed: ZoneId,
    personId: nat
  )
    requires ValidConfig(cfg)
    requires routed in cfg.zones
    requires personId !in roster
    ensures !AllowsReader(cfg.zones[routed], Some(personId), roster)
    ensures ReadFor(cfg, roster, events, routed, Some(personId)) == {}
  {
  }

  // (P4e) Select is total on valid config/state, always returns a configured zone,
  // and preserves ValidState.
  lemma P4e_SelectTotalAndConfigured(
    cfg: ZonesConfig,
    st: map<nat, Override>,
    ctx: Ctx
  )
    requires ValidConfig(cfg)
    requires ValidState(cfg, st)
    ensures var res := Select(cfg, st, ctx);
            res.0 in cfg.zones && ValidState(cfg, res.1)
  {
  }

  // ---------------------------------------------------------------------------
  // Non-vacuity witnesses
  // ---------------------------------------------------------------------------

  // Helper to provide base-case unfoldings for concrete witness lemmas.
  lemma UnfoldEmpty(dz: ZoneId, z: ZoneId)
    ensures !HasExitOrDefaultPhrase([], dz)
    ensures FilterPhraseNonDefault([], dz) == []
    ensures FilterAccount([]) == []
    ensures FilterDevice([]) == []
    ensures FilterRoom([]) == []
    ensures FilterWindowOnly([]) == []
    ensures RuleZones([]) == []
    ensures MaxTtlForZone([], z) == 0
  {
  }

  // Unfolding aid for the concrete witnesses: the router helpers on a one-rule list.
  lemma SingleRule(r: Rule, dz: ZoneId, z: ZoneId)
    ensures [r][1..] == []
    ensures HasExitOrDefaultPhrase([r], dz) == (r.exitHit || (r.zone == dz && r.phraseHit))
    ensures FilterPhraseNonDefault([r], dz) == (if r.phraseHit && r.zone != dz then [r] else [])
    ensures FilterAccount([r]) == (if r.accountHit then [r] else [])
    ensures FilterDevice([r]) == (if r.deviceHit then [r] else [])
    ensures FilterRoom([r]) == (if r.roomHit then [r] else [])
    ensures FilterWindowOnly([r]) == (if r.windowOnlyHit then [r] else [])
    ensures RuleZones([r]) == [r.zone]
    ensures MaxTtlForZone([r], z) == (if r.zone == z && r.ttlMin > 0 then r.ttlMin else 0)
  {
    UnfoldEmpty(dz, z);
  }

  function WitnessZones(): map<ZoneId, Zone> {
    map[
      0 := Zone(0, true, 0, {}, {}),
      1 := Zone(1, false, 2, {}, {10, 11}),
      2 := Zone(2, false, 1, {}, {10})
    ]
  }

  lemma Witness_P4a_NoCrossZoneRead()
  {
    UnfoldEmpty(0, 1);
    var zones := WitnessZones();
    var rPhrase := Rule(1, 60, true, false, false, false, false, false);
    SingleRule(rPhrase, 0, 1);
    SingleRule(rPhrase, 0, 2);
    var cfg := ZonesConfig(0, zones, [rPhrase]);
    var events: Events := map[0 := {100, 101}, 1 := {200, 201}, 2 := {300}];
    assert ValidConfig(cfg);
    assert ValidState(cfg, map[]);
    assert DisjointEvents(events);

    var res := Select(cfg, map[], Ctx(1, true, 10));
    assert res.0 == 1;
    var roster: set<nat> := {10, 11, 99};
    ReadForAllowed(cfg, roster, events, res.0, Some(10));
    var read := ReadFor(cfg, roster, events, res.0, Some(10));
    assert read == {200, 201};
    assert read != {};
    assert read <= events[1];
    assert read !! events[0];
    assert read !! events[2];
  }

  lemma Witness_P4b_TwoSessionsIndependent()
  {
    UnfoldEmpty(0, 1);
    UnfoldEmpty(0, 2);
    var zones := WitnessZones();
    var rNone := Rule(1, 60, false, false, false, false, false, false);
    var rPhrase1 := Rule(1, 60, true, false, false, false, false, false);
    var rPhrase2 := Rule(2, 60, true, false, false, false, false, false);
    SingleRule(rNone, 0, 1);
    SingleRule(rNone, 0, 2);
    SingleRule(rPhrase1, 0, 1);
    SingleRule(rPhrase1, 0, 2);
    SingleRule(rPhrase2, 0, 1);
    SingleRule(rPhrase2, 0, 2);

    // Turn 1 (session 1): phrase triggers override to zone 1 until t = 70.
    var cfg1 := ZonesConfig(0, zones, [rPhrase1]);
    var res1 := Select(cfg1, map[], Ctx(1, true, 10));
    assert res1.0 == 1;
    assert 1 in res1.1 && res1.1[1] == Override(1, 70);

    // Turn 2 (session 2): no hits -> routed to default zone 0; session 1 override untouched.
    var cfgNone := ZonesConfig(0, zones, [rNone]);
    var res2 := Select(cfgNone, res1.1, Ctx(2, true, 15));
    assert res2.0 == 0;
    assert 1 in res2.1 && res2.1[1] == Override(1, 70);
    assert 2 !in res2.1;

    // Turn 3 (session 2): phrase triggers override to zone 2; session 1 override still zone 1.
    var cfg2 := ZonesConfig(0, zones, [rPhrase2]);
    var res3 := Select(cfg2, res2.1, Ctx(2, true, 20));
    assert res3.0 == 2;
    assert 1 in res3.1 && res3.1[1] == Override(1, 70);
    assert 2 in res3.1 && res3.1[2] == Override(2, 80);

    // Turn 4 (session 1): no hits -> still stays in zone 1.
    var res4 := Select(cfgNone, res3.1, Ctx(1, true, 25));
    assert res4.0 == 1;
  }

  // An empty session id never shares an override: speaker A (session 0) says the phrase and is routed to zone 1, but
  // nothing is stored, so speaker B (also session 0, no phrase) is routed by the ordinary tiers to the default zone.
  // (An earlier draft of this model invented a shared "_default" slot; zones.py guards every access with `if skey:`.)
  lemma Witness_EmptySessionSharesNothing()
  {
    UnfoldEmpty(0, 1);
    var zones := WitnessZones();
    var rPhrase1 := Rule(1, 60, true, false, false, false, false, false);
    var rNone := Rule(1, 60, false, false, false, false, false, false);
    SingleRule(rPhrase1, 0, 1);
    SingleRule(rPhrase1, 0, 2);
    SingleRule(rNone, 0, 1);
    SingleRule(rNone, 0, 2);

    var cfg1 := ZonesConfig(0, zones, [rPhrase1]);
    var res1 := Select(cfg1, map[], Ctx(0, true, 10));
    assert res1.0 == 1;
    assert res1.1 == map[];

    var cfg2 := ZonesConfig(0, zones, [rNone]);
    var res2 := Select(cfg2, res1.1, Ctx(0, true, 20));
    assert res2.0 == 0;
  }

  lemma Witness_P4c_ConfigForbidsCrossZoneRead()
  {
    var zones := WitnessZones();
    var cfg := ZonesConfig(0, zones, []);
    assert ValidConfig(cfg);
    assert ReadZones(cfg, 0) == {0};
    assert ReadZones(cfg, 1) == {1};
    assert ReadZones(cfg, 2) == {2};
  }

  lemma Witness_P4d_GuestAndUnknownReadNothing()
  {
    var zones := WitnessZones();
    var cfg := ZonesConfig(0, zones, []);
    var events: Events := map[0 := {100}, 1 := {200}, 2 := {300}];
    assert ValidConfig(cfg);

    var roster: set<nat> := {10, 11, 99};

    // Guest / unknown (None) reads nothing even on wildcard zone 0.
    assert !AllowsReader(cfg.zones[0], None, roster);
    assert ReadFor(cfg, roster, events, 0, None) == {};
    assert !AllowsReader(cfg.zones[1], None, roster);
    assert ReadFor(cfg, roster, events, 1, None) == {};

    // Authorized readers do read non-empty results.
    ReadForAllowed(cfg, roster, events, 0, Some(99));
    ReadForAllowed(cfg, roster, events, 1, Some(10));
    assert ReadFor(cfg, roster, events, 0, Some(99)) == {100};
    assert ReadFor(cfg, roster, events, 1, Some(10)) == {200};
    // Unauthorized known person on non-wildcard zone 1 reads nothing.
    assert ReadFor(cfg, roster, events, 1, Some(99)) == {};
    // A person off the roster reads nothing, even on the wildcard zone 0 and even when listed as a reader of zone 1.
    assert ReadFor(cfg, {10}, events, 0, Some(99)) == {};
    assert ReadFor(cfg, {10}, events, 1, Some(11)) == {};
  }

  lemma Witness_P4e_OverrideLifecycleAndExpiry()
  {
    UnfoldEmpty(0, 1);
    var zones := WitnessZones();
    var rPhrase1 := Rule(1, 60, true, false, false, false, false, false);
    var rNone := Rule(1, 60, false, false, false, false, false, false);
    SingleRule(rPhrase1, 0, 1);
    SingleRule(rPhrase1, 0, 2);
    SingleRule(rNone, 0, 1);
    SingleRule(rNone, 0, 2);

    // Turn 1 at t = 10: phrase sets override to zone 1 (expires at 70).
    var cfgPhrase := ZonesConfig(0, zones, [rPhrase1]);
    var res1 := Select(cfgPhrase, map[], Ctx(1, true, 10));
    assert res1.0 == 1;
    assert 1 in res1.1 && res1.1[1] == Override(1, 70);

    // Turn 2 at t = 69: no phrase, override still active -> stays in zone 1.
    var cfgNone := ZonesConfig(0, zones, [rNone]);
    var res2 := Select(cfgNone, res1.1, Ctx(1, true, 69));
    assert res2.0 == 1;
    assert 1 in res2.1;

    // Turn 3 at t = 70: override expired -> cleared and falls back to default zone 0.
    var res3 := Select(cfgNone, res2.1, Ctx(1, true, 70));
    assert res3.0 == 0;
    assert 1 !in res3.1;
  }

  lemma Witness_ExitPhraseClearsOverride()
  {
    UnfoldEmpty(0, 1);
    var zones := WitnessZones();
    var rPhrase1 := Rule(1, 60, true, false, false, false, false, false);
    var rExit := Rule(1, 60, false, true, false, false, false, false);
    var rNone := Rule(1, 60, false, false, false, false, false, false);
    SingleRule(rPhrase1, 0, 1);
    SingleRule(rPhrase1, 0, 2);
    SingleRule(rExit, 0, 1);
    SingleRule(rExit, 0, 2);
    SingleRule(rNone, 0, 1);
    SingleRule(rNone, 0, 2);

    // Turn 1 at t = 10: phrase sets override to zone 1 (expires at 70).
    var res1 := Select(ZonesConfig(0, zones, [rPhrase1]), map[], Ctx(1, true, 10));
    assert res1.0 == 1;
    assert 1 in res1.1;

    // Turn 2 at t = 20: exit phrase clears override and returns default zone 0.
    var res2 := Select(ZonesConfig(0, zones, [rExit]), res1.1, Ctx(1, true, 20));
    assert res2.0 == 0;
    assert 1 !in res2.1;

    // Turn 3 at t = 25: no hits -> remains in default zone 0.
    var res3 := Select(ZonesConfig(0, zones, [rNone]), res2.1, Ctx(1, true, 25));
    assert res3.0 == 0;
  }

  // ---------------------------------------------------------------------------
  // Test vector generation (kind: "zone_route")
  // ---------------------------------------------------------------------------

  datatype RuleSpec = RuleSpec(
    zone: ZoneId,
    ttlMin: nat,
    hasPhrase: bool,
    hasExit: bool,
    hasAccount: bool,
    hasDevice: bool,
    hasRoom: bool,
    hasWindowOnly: bool
  )

  datatype TurnHits = TurnHits(
    phrase: bool,
    exit: bool,
    account: bool,
    device: bool,
    room: bool,
    windowOnly: bool
  )

  datatype TurnInput = TurnInput(
    session: nat,
    nowMin: nat,
    hasUtterance: bool,
    hits: seq<TurnHits>
  )

  function BuildTurnRules(specs: seq<RuleSpec>, hits: seq<TurnHits>): (res: seq<Rule>)
    requires |specs| == |hits|
    ensures |res| == |specs|
    ensures forall i :: 0 <= i < |res| ==> res[i].zone == specs[i].zone && res[i].ttlMin == specs[i].ttlMin
    decreases |specs|
  {
    if |specs| == 0 then []
    else
      [Rule(
        specs[0].zone,
        specs[0].ttlMin,
        specs[0].hasPhrase && hits[0].phrase,
        specs[0].hasExit && hits[0].exit,
        specs[0].hasAccount && hits[0].account,
        specs[0].hasDevice && hits[0].device,
        specs[0].hasRoom && hits[0].room,
        specs[0].hasWindowOnly && hits[0].windowOnly
      )] + BuildTurnRules(specs[1..], hits[1..])
  }

  function RunTurns(
    defaultZone: ZoneId,
    zones: map<ZoneId, Zone>,
    specs: seq<RuleSpec>,
    st: map<nat, Override>,
    turns: seq<TurnInput>
  ): seq<ZoneId>
    requires defaultZone in zones
    requires forall z :: z in zones ==> zones[z].id == z && zones[z].crossZoneRead == {}
    requires forall i :: 0 <= i < |specs| ==> specs[i].zone in zones && specs[i].ttlMin > 0
    requires forall k :: k in st ==> st[k].zone in zones
    requires forall i :: 0 <= i < |turns| ==> |turns[i].hits| == |specs|
    decreases |turns|
  {
    if |turns| == 0 then []
    else
      var rules := BuildTurnRules(specs, turns[0].hits);
      var cfg := ZonesConfig(defaultZone, zones, rules);
      var ctx := Ctx(turns[0].session, turns[0].hasUtterance, turns[0].nowMin);
      var res := Select(cfg, st, ctx);
      [res.0] + RunTurns(defaultZone, zones, specs, res.1, turns[1..])
  }

  function ZoneToJson(z: Zone): string {
    J.Obj([
      J.Field("id", J.NatToString(z.id)),
      J.Field("wildcard", J.Bool(z.wildcard)),
      J.Field("reader_count", J.NatToString(z.readerCount))
    ])
  }

  function MapZonesToJson(zs: seq<Zone>): seq<string>
    decreases |zs|
  {
    if |zs| == 0 then []
    else [ZoneToJson(zs[0])] + MapZonesToJson(zs[1..])
  }

  function RuleSpecToJson(r: RuleSpec): string {
    J.Obj([
      J.Field("zone", J.NatToString(r.zone)),
      J.Field("ttl_min", J.NatToString(r.ttlMin)),
      J.Field("phrase", J.Bool(r.hasPhrase)),
      J.Field("exit", J.Bool(r.hasExit)),
      J.Field("account", J.Bool(r.hasAccount)),
      J.Field("device", J.Bool(r.hasDevice)),
      J.Field("room", J.Bool(r.hasRoom)),
      J.Field("window_only", J.Bool(r.hasWindowOnly))
    ])
  }

  function MapRuleSpecsToJson(rs: seq<RuleSpec>): seq<string>
    decreases |rs|
  {
    if |rs| == 0 then []
    else [RuleSpecToJson(rs[0])] + MapRuleSpecsToJson(rs[1..])
  }

  function TurnHitsToJson(h: TurnHits): string {
    J.Obj([
      J.Field("phrase", J.Bool(h.phrase)),
      J.Field("exit", J.Bool(h.exit)),
      J.Field("account", J.Bool(h.account)),
      J.Field("device", J.Bool(h.device)),
      J.Field("room", J.Bool(h.room)),
      J.Field("window_only", J.Bool(h.windowOnly))
    ])
  }

  function MapTurnHitsToJson(hs: seq<TurnHits>): seq<string>
    decreases |hs|
  {
    if |hs| == 0 then []
    else [TurnHitsToJson(hs[0])] + MapTurnHitsToJson(hs[1..])
  }

  function TurnInputToJson(t: TurnInput): string {
    J.Obj([
      J.Field("session", J.NatToString(t.session)),
      J.Field("now_min", J.NatToString(t.nowMin)),
      J.Field("has_utterance", J.Bool(t.hasUtterance)),
      J.Field("hits", J.Arr(MapTurnHitsToJson(t.hits)))
    ])
  }

  function MapTurnsToJson(ts: seq<TurnInput>): seq<string>
    decreases |ts|
  {
    if |ts| == 0 then []
    else [TurnInputToJson(ts[0])] + MapTurnsToJson(ts[1..])
  }

  function MapNatsToJson(ns: seq<nat>): seq<string>
    decreases |ns|
  {
    if |ns| == 0 then []
    else [J.NatToString(ns[0])] + MapNatsToJson(ns[1..])
  }

  function VectorToJson(
    id: string,
    defaultZone: ZoneId,
    zoneList: seq<Zone>,
    zones: map<ZoneId, Zone>,
    specs: seq<RuleSpec>,
    turns: seq<TurnInput>
  ): string
    requires defaultZone in zones
    requires forall z :: z in zones ==> zones[z].id == z && zones[z].crossZoneRead == {}
    requires forall i :: 0 <= i < |specs| ==> specs[i].zone in zones && specs[i].ttlMin > 0
    requires forall i :: 0 <= i < |turns| ==> |turns[i].hits| == |specs|
  {
    var expectedZones := RunTurns(defaultZone, zones, specs, map[], turns);
    J.Obj([
      J.Field("kind", J.Quote("zone_route")),
      J.Field("id", J.Quote(id)),
      J.Field("input", J.Obj([
        J.Field("config", J.Obj([
          J.Field("default_zone", J.NatToString(defaultZone)),
          J.Field("zones", J.Arr(MapZonesToJson(zoneList))),
          J.Field("rules", J.Arr(MapRuleSpecsToJson(specs)))
        ])),
        J.Field("turns", J.Arr(MapTurnsToJson(turns)))
      ])),
      J.Field("expected", J.Obj([
        J.Field("zones", J.Arr(MapNatsToJson(expectedZones)))
      ]))
    ])
  }

  // Standard 3-zone setup:
  //   zone 0: default, wildcard, reader_count 0
  //   zone 1: non-wildcard, reader_count 2
  //   zone 2: non-wildcard, reader_count 1 (more specific than zone 1)
  function VecZoneList(): seq<Zone> {
    [
      Zone(0, true, 0, {}, {}),
      Zone(1, false, 2, {}, {10, 11}),
      Zone(2, false, 1, {}, {10})
    ]
  }

  function VecZoneMap(): (m: map<ZoneId, Zone>)
    ensures 0 in m && 1 in m && 2 in m
    ensures forall z :: z in m ==> m[z].id == z && m[z].crossZoneRead == {}
  {
    map[
      0 := Zone(0, true, 0, {}, {}),
      1 := Zone(1, false, 2, {}, {10, 11}),
      2 := Zone(2, false, 1, {}, {10})
    ]
  }

  // 3-rule config (rules for zones 1, 2, 1):
  //   rule 0: zone 1, ttl 60, phrase + device
  //   rule 1: zone 2, ttl 30, phrase + account
  //   rule 2: zone 1, ttl 90, exit + room
  function Specs3(): (s: seq<RuleSpec>)
    ensures |s| == 3
    ensures forall i :: 0 <= i < |s| ==> s[i].zone in VecZoneMap() && s[i].ttlMin > 0
  {
    [
      RuleSpec(1, 60, true, false, false, true, false, false),
      RuleSpec(2, 30, true, false, true, false, false, false),
      RuleSpec(1, 90, false, true, false, false, true, false)
    ]
  }

  // 4-rule config extending Specs3 with a pure window_only rule on zone 2.
  function Specs4(): (s: seq<RuleSpec>)
    ensures |s| == 4
    ensures forall i :: 0 <= i < |s| ==> s[i].zone in VecZoneMap() && s[i].ttlMin > 0
  {
    // ttl_min is irrelevant to a pure window rule (it never sets an override) but a real config needs it > 0.
    Specs3() + [RuleSpec(2, 1, false, false, false, false, false, true)]
  }

  function NoHit(): TurnHits {
    TurnHits(false, false, false, false, false, false)
  }

  // 7-element hit pattern alphabet over the 3-rule config:
  //   0: none
  //   1: phrase on rule 0
  //   2: phrase on rule 1
  //   3: exit on rule 2
  //   4: account on rule 1
  //   5: device on rule 0
  //   6: room on rule 2
  function HitPattern3(idx: nat): (hs: seq<TurnHits>)
    requires idx < 7
    ensures |hs| == 3
  {
    if idx == 0 then
      [NoHit(), NoHit(), NoHit()]
    else if idx == 1 then
      [TurnHits(true, false, false, false, false, false), NoHit(), NoHit()]
    else if idx == 2 then
      [NoHit(), TurnHits(true, false, false, false, false, false), NoHit()]
    else if idx == 3 then
      [NoHit(), NoHit(), TurnHits(false, true, false, false, false, false)]
    else if idx == 4 then
      [NoHit(), TurnHits(false, false, true, false, false, false), NoHit()]
    else if idx == 5 then
      [TurnHits(false, false, false, true, false, false), NoHit(), NoHit()]
    else
      [NoHit(), NoHit(), TurnHits(false, false, false, false, true, false)]
  }

  // Exhaustive length-1 turns for session 1 (7 vectors).
  function GenEx1(i: nat): seq<string>
    requires i <= 7
    decreases 7 - i
  {
    if i == 7 then []
    else
      var turns := [TurnInput(1, 0, true, HitPattern3(i))];
      [VectorToJson(J.Id("zr_ex1_", i), 0, VecZoneList(), VecZoneMap(), Specs3(), turns)]
      + GenEx1(i + 1)
  }

  // Exhaustive length-2 turns for session 1 at t=0, t=10 (49 vectors).
  function GenEx2(i: nat, j: nat): seq<string>
    requires i <= 7 && j <= 7
    decreases 7 - i, 7 - j
  {
    if i == 7 then []
    else if j == 7 then GenEx2(i + 1, 0)
    else
      var idx := i * 7 + j;
      var turns := [
        TurnInput(1, 0, true, HitPattern3(i)),
        TurnInput(1, 10, true, HitPattern3(j))
      ];
      [VectorToJson(J.Id("zr_ex2_", idx), 0, VecZoneList(), VecZoneMap(), Specs3(), turns)]
      + GenEx2(i, j + 1)
  }

  // Expiry sub-batch: phrase override on rule 0 or rule 1 at t=0, then pattern j at t=70 (14 vectors).
  function GenExExpiry(p: nat, j: nat): seq<string>
    requires p <= 2 && j <= 7
    decreases 2 - p, 7 - j
  {
    if p == 2 then []
    else if j == 7 then GenExExpiry(p + 1, 0)
    else
      var idx := p * 7 + j;
      var pat0 := if p == 0 then 1 else 2;
      var turns := [
        TurnInput(1, 0, true, HitPattern3(pat0)),
        TurnInput(1, 70, true, HitPattern3(j))
      ];
      [VectorToJson(J.Id("zr_exp_", idx), 0, VecZoneList(), VecZoneMap(), Specs3(), turns)]
      + GenExExpiry(p, j + 1)
  }

  // Expiry boundary sub-batch (28 vectors): the override of rule 0 (ttl 60) or rule 1 (ttl 30) set at t=0, then pattern j at
  // the last minute before expiry (k = 0) and at the expiry minute itself (k = 1). An override is live while now < expiry.
  function GenExBoundary(p: nat, k: nat, j: nat): seq<string>
    requires p <= 2 && k <= 2 && j <= 7
    decreases 2 - p, 2 - k, 7 - j
  {
    if p == 2 then []
    else if k == 2 then GenExBoundary(p + 1, 0, 0)
    else if j == 7 then GenExBoundary(p, k + 1, 0)
    else
      var idx := (p * 2 + k) * 7 + j;
      var pat0 := if p == 0 then 1 else 2;
      var t := (if p == 0 then 59 else 29) + k;
      var turns := [
        TurnInput(1, 0, true, HitPattern3(pat0)),
        TurnInput(1, t, true, HitPattern3(j))
      ];
      [VectorToJson(J.Id("zr_bnd_", idx), 0, VecZoneList(), VecZoneMap(), Specs3(), turns)]
      + GenExBoundary(p, k, j + 1)
  }

  // Empty-utterance sub-batch: phrase override at t=0, then has_utterance=false at t=10 (4 vectors).
  function GenExNoUtterance(): seq<string> {
    var t0 := [TurnInput(1, 0, true, HitPattern3(1)), TurnInput(1, 10, false, HitPattern3(3))];
    var t1 := [TurnInput(1, 0, true, HitPattern3(1)), TurnInput(1, 10, false, HitPattern3(2))];
    var t2 := [TurnInput(1, 0, true, HitPattern3(2)), TurnInput(1, 10, false, HitPattern3(3))];
    var t3 := [TurnInput(1, 0, true, HitPattern3(0)), TurnInput(1, 10, false, HitPattern3(1))];
    [
      VectorToJson("zr_noutt_0", 0, VecZoneList(), VecZoneMap(), Specs3(), t0),
      VectorToJson("zr_noutt_1", 0, VecZoneList(), VecZoneMap(), Specs3(), t1),
      VectorToJson("zr_noutt_2", 0, VecZoneList(), VecZoneMap(), Specs3(), t2),
      VectorToJson("zr_noutt_3", 0, VecZoneList(), VecZoneMap(), Specs3(), t3)
    ]
  }

  // Two-session interleaving batch: session 1 -> session 2 -> session 1 (16 vectors).
  function InterPattern1(i: nat): nat
    requires i < 4
  {
    if i == 0 then 1 else if i == 1 then 2 else if i == 2 then 3 else 4
  }

  function InterPattern2(j: nat): nat
    requires j < 4
  {
    if j == 0 then 0 else if j == 1 then 2 else if j == 2 then 3 else 5
  }

  function GenInterleaved(i: nat, j: nat): seq<string>
    requires i <= 4 && j <= 4
    decreases 4 - i, 4 - j
  {
    if i == 4 then []
    else if j == 4 then GenInterleaved(i + 1, 0)
    else
      var idx := i * 4 + j;
      var turns := [
        TurnInput(1, 0, true, HitPattern3(InterPattern1(i))),
        TurnInput(2, 5, true, HitPattern3(InterPattern2(j))),
        TurnInput(1, 10, true, HitPattern3(0))
      ];
      [VectorToJson(J.Id("zr_inter_", idx), 0, VecZoneList(), VecZoneMap(), Specs3(), turns)]
      + GenInterleaved(i, j + 1)
  }

  // Deterministic LCG for pseudo-random multi-turn 2-session vectors.
  function LcgNext(seed: nat): nat {
    (75 * seed + 74) % 65537
  }

  function GenHitsForSpecs(specs: seq<RuleSpec>, seed: nat): (res: (seq<TurnHits>, nat))
    ensures |res.0| == |specs|
    decreases |specs|
  {
    if |specs| == 0 then ([], seed)
    else
      var s1 := LcgNext(seed);
      var s2 := LcgNext(s1);
      var sp := specs[0];
      var h := TurnHits(
        sp.hasPhrase && (s1 % 5 == 0),
        sp.hasExit && ((s1 / 5) % 6 == 0),
        sp.hasAccount && ((s1 / 30) % 4 == 0),
        sp.hasDevice && (s2 % 4 == 0),
        sp.hasRoom && ((s2 / 4) % 4 == 0),
        sp.hasWindowOnly && ((s2 / 16) % 3 == 0)
      );
      var tail := GenHitsForSpecs(specs[1..], s2);
      ([h] + tail.0, tail.1)
  }

  function GenRandomTurns(
    specs: seq<RuleSpec>,
    count: nat,
    nowMin: nat,
    seed: nat
  ): (res: (seq<TurnInput>, nat))
    ensures forall i :: 0 <= i < |res.0| ==> |res.0[i].hits| == |specs|
    decreases count
  {
    if count == 0 then ([], seed)
    else
      var s1 := LcgNext(seed);
      var session := s1 % 3; // 0 is the empty session id (no override is ever stored for it)
      var hasUtt := (s1 / 2) % 5 != 0;
      var step := 5 + ((s1 / 10) % 35);
      var hitsRes := GenHitsForSpecs(specs, s1);
      var turn := TurnInput(session, nowMin, hasUtt, hitsRes.0);
      var tail := GenRandomTurns(specs, count - 1, nowMin + step, hitsRes.1);
      ([turn] + tail.0, tail.1)
  }

  function GenRandomBatch(
    prefix: string,
    specs: seq<RuleSpec>,
    idx: nat,
    total: nat,
    seed: nat
  ): seq<string>
    requires forall i :: 0 <= i < |specs| ==> specs[i].zone in VecZoneMap() && specs[i].ttlMin > 0
    requires idx <= total
    decreases total - idx
  {
    if idx == total then []
    else
      var s1 := LcgNext(seed);
      var len := 4 + (s1 % 3); // length 4..6
      var turnsRes := GenRandomTurns(specs, len, 0, s1);
      var vec := VectorToJson(
        J.Id(prefix, idx),
        0,
        VecZoneList(),
        VecZoneMap(),
        specs,
        turnsRes.0
      );
      [vec] + GenRandomBatch(prefix, specs, idx + 1, total, turnsRes.1)
  }

  // Empty-session-id batch (49 vectors): both turns carry session 0, so no phrase override is ever stored or inherited
  // (zones.py guards every override access with `if skey:`).
  function GenEmptySession(i: nat, j: nat): seq<string>
    requires i <= 7 && j <= 7
    decreases 7 - i, 7 - j
  {
    if i == 7 then []
    else if j == 7 then GenEmptySession(i + 1, 0)
    else
      var turns := [
        TurnInput(0, 0, true, HitPattern3(i)),
        TurnInput(0, 10, true, HitPattern3(j))
      ];
      [VectorToJson(J.Id("zr_s0_", i * 7 + j), 0, VecZoneList(), VecZoneMap(), Specs3(), turns)]
      + GenEmptySession(i, j + 1)
  }

  // Tie-break batch. Zones 1 and 3 both have two readers (a tie on reader count, broken by the lower id); zone 2 has one
  // reader (fewest readers wins over both). Every rule carries every trigger kind, and a tier's trigger value is shared by
  // the rules that have it (a router sees one account, device and room per turn), so a turn hits a subset of the rules
  // only for phrases and the whole set for account, device and room.
  function VecZoneList4(): seq<Zone> {
    [Zone(0, true, 0, {}, {}), Zone(1, false, 2, {}, {10, 11}), Zone(2, false, 1, {}, {10}), Zone(3, false, 2, {}, {10, 11})]
  }

  function VecZoneMap4(): (m: map<ZoneId, Zone>)
    ensures 0 in m && 1 in m && 2 in m && 3 in m
    ensures forall z :: z in m ==> m[z].id == z && m[z].crossZoneRead == {}
  {
    map[0 := Zone(0, true, 0, {}, {}), 1 := Zone(1, false, 2, {}, {10, 11}), 2 := Zone(2, false, 1, {}, {10}),
        3 := Zone(3, false, 2, {}, {10, 11})]
  }

  function SpecsTie(): (s: seq<RuleSpec>)
    ensures |s| == 3
    ensures forall i :: 0 <= i < |s| ==> s[i].zone in VecZoneMap4() && s[i].ttlMin > 0
  {
    [
      RuleSpec(3, 10, true, false, true, true, true, false),
      RuleSpec(1, 20, true, false, true, true, true, false),
      RuleSpec(2, 30, true, false, true, true, true, false)
    ]
  }

  // 0..6: phrase on the non-empty subset (k + 1) of the three rules; 7: account on all; 8: device on all; 9: room on all.
  function TieHits(k: nat): (hs: seq<TurnHits>)
    requires k < 10
    ensures |hs| == 3
  {
    if k < 7 then
      var m := k + 1;
      [TurnHits(m % 2 == 1, false, false, false, false, false),
       TurnHits((m / 2) % 2 == 1, false, false, false, false, false),
       TurnHits((m / 4) % 2 == 1, false, false, false, false, false)]
    else if k == 7 then seq(3, i => TurnHits(false, false, true, false, false, false))
    else if k == 8 then seq(3, i => TurnHits(false, false, false, true, false, false))
    else seq(3, i => TurnHits(false, false, false, false, true, false))
  }

  function GenTies(k: nat): seq<string>
    requires k <= 10
    decreases 10 - k
  {
    if k == 10 then []
    else
      var one := [TurnInput(1, 0, true, TieHits(k))];
      var two := one + [TurnInput(1, 10, true, seq(3, i => NoHit()))];
      [VectorToJson(J.Id("zr_tie1_", k), 0, VecZoneList4(), VecZoneMap4(), SpecsTie(), one),
       VectorToJson(J.Id("zr_tie2_", k), 0, VecZoneList4(), VecZoneMap4(), SpecsTie(), two)]
      + GenTies(k + 1)
  }

  // ---------------------------------------------------------------------------
  // Read-isolation vectors (kind: "zone_read"): which events a person reads in a turn routed to a zone.
  // Zones are those of VecZoneList (0 wildcard, 1 readers {10, 11}, 2 readers {10}); events 100,101 live in zone 0,
  // 200 in zone 1, 300,301 in zone 2. The roster is the set of people the household knows (roster.known).
  // ---------------------------------------------------------------------------
  const ReadCands: seq<nat> := [100, 101, 200, 300, 301]
  const Rosters: seq<seq<nat>> := [[10, 11, 12], [10]]
  const ReadPersons: seq<Option<nat>> := [None, Some(10), Some(11), Some(12), Some(99)]

  function ReadEvents(): Events {
    map[0 := {100, 101}, 1 := {200}, 2 := {300, 301}]
  }

  function NatsJson(ns: seq<nat>): string { J.Arr(MapNatsToJson(ns)) }

  function InSet(cands: seq<nat>, s: set<nat>): seq<nat>
    decreases |cands|
  {
    if |cands| == 0 then [] else (if cands[0] in s then [cands[0]] else []) + InSet(cands[1..], s)
  }

  function ReadZonesJson(): string {
    var zs := VecZoneList();
    J.Arr(seq(|zs|, i requires 0 <= i < |zs| =>
      J.Obj([J.Field("id", J.NatToString(zs[i].id)), J.Field("wildcard", J.Bool(zs[i].wildcard)),
             J.Field("readers", NatsJson(if zs[i].wildcard then [] else if zs[i].id == 1 then [10, 11] else [10]))])))
  }

  function ReadEventsJson(): string {
    J.Arr([J.Obj([J.Field("zone", "0"), J.Field("ids", NatsJson([100, 101]))]),
           J.Obj([J.Field("zone", "1"), J.Field("ids", NatsJson([200]))]),
           J.Obj([J.Field("zone", "2"), J.Field("ids", NatsJson([300, 301]))])])
  }

  function ReadVectorAt(idx: nat): string
    requires idx < 2 * 5 * 3
  {
    var r := idx % 2;
    var p := (idx / 2) % 5;
    var routed := idx / 10;
    var roster := set x | x in Rosters[r];
    var person := ReadPersons[p];
    var cfg := ZonesConfig(0, VecZoneMap(), []);
    assert ValidConfig(cfg);
    var allowed := AllowsReader(cfg.zones[routed], person, roster);
    var read := ReadFor(cfg, roster, ReadEvents(), routed, person);
    J.Obj([
      J.Field("kind", J.Quote("zone_read")),
      J.Field("id", J.Quote(J.Id("zrd_", idx))),
      J.Field("input", J.Obj([
        J.Field("zones", ReadZonesJson()),
        J.Field("roster", NatsJson(Rosters[r])),
        J.Field("events", ReadEventsJson()),
        J.Field("routed", J.NatToString(routed)),
        J.Field("person", match person case None => J.Null() case Some(n) => J.NatToString(n))])),
      J.Field("expected", J.Obj([
        J.Field("allowed", J.Bool(allowed)),
        J.Field("read", NatsJson(InSet(ReadCands, read)))]))])
  }

  function ReadVectors(i: nat): seq<string> requires i <= 30 decreases 30 - i {
    if i == 30 then [] else [ReadVectorAt(i)] + ReadVectors(i + 1)
  }

  // Total vectors: 7 + 49 + 14 + 28 + 4 + 16 + 49 (empty session) + 20 (ties) + 60 + 60 (random) = 307 zone_route,
  // and 30 zone_read.
  function Vectors(): seq<string> {
    GenEx1(0)
    + GenEx2(0, 0)
    + GenExExpiry(0, 0)
    + GenExBoundary(0, 0, 0)
    + GenExNoUtterance()
    + GenInterleaved(0, 0)
    + GenEmptySession(0, 0)
    + GenTies(0)
    + ReadVectors(0)
    + GenRandomBatch("zr_rand3_", Specs3(), 0, 60, 4242)
    + GenRandomBatch("zr_rand4_", Specs4(), 0, 60, 9187)
  }
}
