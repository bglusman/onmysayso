//! Memory zones (ZoneIsolation.dfy), through the checked entry points of Boundary.dfy.
use std::collections::HashSet;
use std::sync::Arc;

use dafny_runtime::{DafnyInt, Map, Sequence, Set};
use policy_gen::{Boundary, ZoneIsolation as G};

use crate::{checked, ensure, nat, small, Invalid};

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
    zones: Map<DafnyInt, Arc<G::Zone>>,
    specs: Sequence<Arc<G::RuleSpec>>,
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
        let zones = Map::from_array(
            &zones
                .iter()
                .map(|z| {
                    let readers: HashSet<u64> = z.readers.iter().copied().collect();
                    let zone = Arc::new(G::Zone::Zone {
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
                Arc::new(G::RuleSpec::RuleSpec {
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
        let config = ZonesConfig {
            default_zone: nat(default_zone),
            zones,
            specs,
            rules: rules.len(),
        };
        // Every rule, hit or not, is judged: ValidConfig reads only its zone and ttl.
        let quiet = Arc::new(G::TurnHits::TurnHits {
            phrase: false,
            exit: false,
            account: false,
            device: false,
            room: false,
            windowOnly: false,
        });
        let all = config.specs.iter().map(|_| quiet.clone()).collect();
        let whole = config.gen(G::_default::BuildTurnRules(&config.specs, &all));
        ensure(G::_default::ValidConfig(&whole), "invalid zones config")?;
        Ok(config)
    }

    fn gen(&self, rules: Sequence<Arc<G::Rule>>) -> Arc<G::ZonesConfig> {
        Arc::new(G::ZonesConfig::ZonesConfig {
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
        let person = Arc::new(match person {
            None => G::Option::None {},
            Some(p) => G::Option::Some { value: nat(p) },
        });
        let cfg = self.gen(std::iter::empty().collect());
        let roster = set(roster);
        let answer = Boundary::_default::ZoneRead(&cfg, &roster, &events.map, &routed, &person);
        let read = checked(&answer, "routed zone is not configured")?;
        let allowed = G::_default::AllowsReader(&self.zones.get(&routed), &person, &roster);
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
    overrides: Map<DafnyInt, Arc<G::Override>>,
}

impl ZoneRouter {
    pub fn new(config: ZonesConfig) -> ZoneRouter {
        ZoneRouter {
            config,
            overrides: Map::new_empty(),
        }
    }

    /// Take up an override this router's config gave earlier, kept by the caller. One that names a zone that is not
    /// configured is refused by the next `select` (`ValidState`).
    pub fn resume(&mut self, session: u64, zone: u64, expires_min: u64) {
        let held = Arc::new(G::Override::Override {
            zone: nat(zone),
            expiresMin: nat(expires_min),
        });
        self.overrides = self.overrides.update_index(&nat(session), &held);
    }

    /// The session's override as (zone, expiry).
    pub fn held(&self, session: u64) -> Option<(u64, u64)> {
        let session = nat(session);
        self.overrides.contains(&session).then(|| {
            let held = self.overrides.get(&session);
            (small(held.zone()), small(held.expiresMin()))
        })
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
                Arc::new(G::TurnHits::TurnHits {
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
        let ctx = Arc::new(G::Ctx::Ctx {
            session: nat(session),
            hasUtterance: has_utterance,
            nowMin: nat(now_min),
        });
        let answer = Boundary::_default::ZoneSelect(&cfg, &self.overrides, &ctx);
        let (zone, overrides) = checked(&answer, "invalid zones config")?;
        self.overrides = overrides;
        Ok(small(&zone)) // always a configured zone id
    }
}

/// `ZoneConfig.allows_reader`: nobody and people the household does not know read nothing.
pub fn allows_reader(wildcard: bool, readers: &[u64], person: Option<u64>, roster: &[u64]) -> bool {
    let zone = Arc::new(G::Zone::Zone {
        id: nat(0),
        wildcard,
        readerCount: nat(readers.len() as u64),
        crossZoneRead: Set::new_empty(),
        readerAllowed: set(readers),
    });
    let person = Arc::new(match person {
        None => G::Option::None {},
        Some(p) => G::Option::Some { value: nat(p) },
    });
    G::_default::AllowsReader(&zone, &person, &set(roster))
}
