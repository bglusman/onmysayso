//! Demotion (Demotion.dfy) and reauthentication (Reauth.dfy).
use std::rc::Rc;

use policy_gen::{Demotion, Reauth};

use crate::{ensure, nat, Invalid};

fn opt(score: Option<u64>) -> Rc<Demotion::OptNat> {
    Rc::new(match score {
        None => Demotion::OptNat::NoNat {},
        Some(v) => Demotion::OptNat::SomeNat { v: nat(v) },
    })
}

/// Scores are per mille.
#[derive(Clone, Copy, Debug)]
pub struct DemotionConfig {
    pub demote_below: u64,
    pub demote_after_consecutive: u64,
    pub demote_hard_below: Option<u64>,
    pub identify_min_score: u64,
}

#[derive(Clone, Copy, Debug)]
pub enum Event {
    Identify { score: Option<u64> },
    Turn { score: Option<u64>, mixed: bool },
    Check { turn: u64, score: Option<u64>, mixed: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotState {
    None,
    Identified,
    Demoted,
}

/// One account's slot, bound for life to one validated configuration. The slot starts empty and only `apply` changes
/// it, so it always satisfies the model's `SlotInv`.
#[derive(Clone)]
pub struct DemotionMachine {
    config: Rc<Demotion::Config>,
    slot: Rc<Demotion::Slot>,
}

impl DemotionMachine {
    pub fn new(c: DemotionConfig) -> Result<DemotionMachine, Invalid> {
        let config = Rc::new(Demotion::Config::Config {
            demoteBelow: nat(c.demote_below),
            after: nat(c.demote_after_consecutive),
            hardBelow: opt(c.demote_hard_below),
            identifyMinScore: nat(c.identify_min_score),
        });
        // ValidConfig is a compiled predicate, so the model's own text is what is checked.
        ensure(Demotion::_default::ValidConfig(&config), "invalid demotion config")?;
        Ok(DemotionMachine {
            config,
            slot: Demotion::_default::EmptySlot(),
        })
    }

    pub fn apply(&mut self, e: Event) -> SlotState {
        let e = Rc::new(match e {
            Event::Identify { score } => Demotion::Ev::Identify { score: opt(score) },
            Event::Turn { score, mixed } => Demotion::Ev::Turn {
                score: opt(score),
                mixed,
            },
            Event::Check { turn, score, mixed } => Demotion::Ev::Check {
                turn: nat(turn),
                score: opt(score),
                mixed,
            },
        });
        self.slot = Demotion::_default::Apply(&self.config, &self.slot, &e);
        self.state()
    }

    pub fn state(&self) -> SlotState {
        match self.slot.state().as_ref() {
            Demotion::St::None {} => SlotState::None,
            Demotion::St::Identified {} => SlotState::Identified,
            Demotion::St::Demoted {} => SlotState::Demoted,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Account,
    Voice,
    Both,
}

impl Method {
    fn gen(self) -> Rc<Reauth::Method> {
        Rc::new(match self {
            Method::Account => Reauth::Method::Account {},
            Method::Voice => Reauth::Method::Voice {},
            Method::Both => Reauth::Method::Both {},
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Evidence {
    pub method: Method,
    pub score: Option<u64>,
    pub minimum: u64,
    pub demote_below: u64,
}

pub fn reauth_accepted(current_generation: u64, e: Evidence) -> bool {
    Reauth::_default::Accepted(
        &nat(current_generation),
        &e.method.gen(),
        &opt(e.score),
        &nat(e.minimum),
        &nat(e.demote_below),
    )
}

/// A connection's reauthentication slot. It starts unidentified and only accepted evidence changes it.
#[derive(Clone)]
pub struct ReauthSlot {
    slot: Rc<Reauth::Slot>,
}

impl ReauthSlot {
    pub fn unidentified() -> ReauthSlot {
        ReauthSlot {
            slot: Rc::new(Reauth::Slot::Slot {
                identified: false,
                generation: nat(0),
            }),
        }
    }

    /// Refuses a `current_generation` older than the slot's: the lemmas require `slot.generation <= current`.
    pub fn identify(&mut self, current_generation: u64, e: Evidence) -> Result<(), Invalid> {
        let current = nat(current_generation);
        ensure(*self.slot.generation() <= current, "generation went backwards")?;
        self.slot = Reauth::_default::Identify(
            &self.slot,
            &current,
            &e.method.gen(),
            &opt(e.score),
            &nat(e.minimum),
            &nat(e.demote_below),
        );
        Ok(())
    }

    pub fn effective(&self, current_generation: u64) -> bool {
        Reauth::_default::Effective(&self.slot, &nat(current_generation))
    }
}
