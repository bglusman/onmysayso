//! Memory zones (ZoneIsolation.dfy). `ValidConfig`, `ValidState` and `DisjointEvents` are ghost predicates, so nothing
//! of them is generated: this file restates them, and is the only place where a rule is written a second time.
use std::collections::HashSet;
use std::rc::Rc;

use dafny_runtime::{DafnyInt, Map, Sequence, Set};
use policy_gen::ZoneIsolation as G;

use crate::{ensure, nat, small, Invalid};

/// There is no way to state a cross-zone read: a valid config has none.
#[derive(Clone, Debug)]
pub struct Zone {
    pub id: u64,
    pub wildcard: bool,
    /// The model ranks zones by how many readers they have; the count is taken from this list.
    pub readers: Vec<u64>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Triggers {
    pub phrase: bool,
    pub exit: bool,
    pub account: bool,
    pub device: bool,
    pub room: bool,
    pub window_only: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Rule {
    pub zone: u64,
    pub ttl_min: u64,
    /// Which triggers the rule has.
    pub has: Triggers,
}

#[derive(Clone)]
pub struct ZonesConfig {
    default_zone: DafnyInt,
    zones: Map<DafnyInt, Rc<G::Zone>>,
    specs: Sequence<Rc<G::RuleSpec>>,
    rules: usize,
}

fn set(ids: &[u64]) -> Set<DafnyInt> {
    Set::from_array(&ids.iter().map(|&i| nat(i)).collect())
}

impl ZonesConfig {
    pub fn new(default_zone: u64, zones: &[Zone], rules: &[Rule]) -> Result<ZonesConfig, Invalid> {
        let mut ids = HashSet::new();
        for z in zones {
            ensure(ids.insert(z.id), "duplicate zone id")?;
        }
        ensure(ids.contains(&default_zone), "default zone is not configured")?;
        for r in rules {
            ensure(ids.contains(&r.zone), "rule targets a zone that is not configured")?;
            ensure(r.ttl_min > 0, "rule ttl must be positive")?;
        }
        let zones = Map::from_array(
            &zones
                .iter()
                .map(|z| {
                    let readers: HashSet<u64> = z.readers.iter().copied().collect();
                    let zone = Rc::new(G::Zone::Zone {
                        id: nat(z.id),
                        wildcard: z.wildcard,
                        readerCount: nat(readers.len() as u64),
                        crossZoneRead: Set::new_empty(),
                        readerAllowed: set(&readers.into_iter().collect::<Vec<_>>()),
                    });
                    (nat(z.id), zone)
                })
                .collect(),
        );
        let specs = rules
            .iter()
            .map(|r| {
                Rc::new(G::RuleSpec::RuleSpec {
                    zone: nat(r.zone),
                    ttlMin: nat(r.ttl_min),
                    hasPhrase: r.has.phrase,
                    hasExit: r.has.exit,
                    hasAccount: r.has.account,
                    hasDevice: r.has.device,
                    hasRoom: r.has.room,
                    hasWindowOnly: r.has.window_only,
                })
            })
            .collect();
        Ok(ZonesConfig {
            default_zone: nat(default_zone),
            zones,
            specs,
            rules: rules.len(),
        })
    }

    fn gen(&self, rules: Sequence<Rc<G::Rule>>) -> Rc<G::ZonesConfig> {
        Rc::new(G::ZonesConfig::ZonesConfig {
            defaultZone: self.default_zone.clone(),
            zones: self.zones.clone(),
            rules,
        })
    }

    /// Whether `person` may read in a turn routed to `routed`, and the event ids they get. `None` is a guest or an
    /// unidentified voice.
    pub fn read(
        &self,
        roster: &[u64],
        events: &Events,
        routed: u64,
        person: Option<u64>,
    ) -> Result<(bool, Vec<u64>), Invalid> {
        let routed = nat(routed);
        ensure(self.zones.contains(&routed), "routed zone is not configured")?;
        let person = Rc::new(match person {
            None => G::Option::None {},
            Some(p) => G::Option::Some { value: nat(p) },
        });
        let cfg = self.gen(std::iter::empty().collect());
        let roster = set(roster);
        let allowed = G::_default::AllowsReader(&self.zones.get(&routed), &person, &roster);
        let read = G::_default::ReadFor(&cfg, &roster, &events.map, &routed, &person);
        let mut ids: Vec<u64> = read.iter().map(small).collect();
        ids.sort_unstable();
        Ok((allowed, ids))
    }
}

/// Stored event ids by zone, each id in at most one zone (`DisjointEvents`).
#[derive(Clone)]
pub struct Events {
    map: Map<DafnyInt, Set<DafnyInt>>,
}

impl Events {
    pub fn new(by_zone: &[(u64, Vec<u64>)]) -> Result<Events, Invalid> {
        let mut zones = HashSet::new();
        let mut seen = HashSet::new();
        for (zone, ids) in by_zone {
            ensure(zones.insert(*zone), "a zone is listed twice")?;
            let own: HashSet<u64> = ids.iter().copied().collect();
            for id in own {
                ensure(seen.insert(id), "an event is stored in two zones")?;
            }
        }
        Ok(Events {
            map: Map::from_array(&by_zone.iter().map(|(z, ids)| (nat(*z), set(ids))).collect()),
        })
    }
}

/// Routing state for one config. The overrides start empty and only `select` changes them (`ValidState`).
#[derive(Clone)]
pub struct ZoneRouter {
    config: ZonesConfig,
    overrides: Map<DafnyInt, Rc<G::Override>>,
}

impl ZoneRouter {
    pub fn new(config: ZonesConfig) -> ZoneRouter {
        ZoneRouter {
            config,
            overrides: Map::new_empty(),
        }
    }

    /// `session` 0 means no session id. `hits` says, per rule and in rule order, which triggers fired on this turn.
    pub fn select(
        &mut self,
        session: u64,
        now_min: u64,
        has_utterance: bool,
        hits: &[Triggers],
    ) -> Result<u64, Invalid> {
        ensure(hits.len() == self.config.rules, "one set of hits per rule is required")?;
        let hits = hits
            .iter()
            .map(|h| {
                Rc::new(G::TurnHits::TurnHits {
                    phrase: h.phrase,
                    exit: h.exit,
                    account: h.account,
                    device: h.device,
                    room: h.room,
                    windowOnly: h.window_only,
                })
            })
            .collect();
        let cfg = self.config.gen(G::_default::BuildTurnRules(&self.config.specs, &hits));
        let ctx = Rc::new(G::Ctx::Ctx {
            session: nat(session),
            hasUtterance: has_utterance,
            nowMin: nat(now_min),
        });
        let (zone, overrides) = G::_default::Select(&cfg, &self.overrides, &ctx);
        self.overrides = overrides;
        Ok(small(&zone)) // always a configured zone id
    }
}
