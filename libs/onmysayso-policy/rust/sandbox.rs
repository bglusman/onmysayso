//! Sandbox budgets (SandboxBudget.dfy). The model assumes the host's wait really advances its clock; nothing here can
//! check that.
use std::sync::Arc;

use policy_gen::{Boundary, SandboxBudget as G};

use crate::{checked, nat, small, Invalid};

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_calls: u64,
    pub max_sleep_ms: u64,
    pub max_runtime_ms: u64,
}

#[derive(Clone, Copy, Debug)]
pub enum Op {
    Call { dur_ms: u64 },
    Sleep { ms: u64 },
    Tick { ms: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbortCode {
    ToolCallLimit,
    SleepLimit,
    RuntimeLimit,
}

/// One program run. It starts at `Init` and only `step` changes it, so the model's `Inv` holds throughout.
#[derive(Clone)]
pub struct Budget {
    limits: Arc<G::Limits>,
    state: Arc<G::State>,
}

impl Budget {
    pub fn new(l: Limits) -> Result<Budget, Invalid> {
        let limits = Arc::new(G::Limits::Limits {
            maxCalls: nat(l.max_calls),
            maxSleepMs: nat(l.max_sleep_ms),
            maxRuntimeMs: nat(l.max_runtime_ms),
        });
        let state = checked(&Boundary::_default::NewBudget(&limits), "invalid sandbox limits")?;
        Ok(Budget { limits, state })
    }

    pub fn step(&mut self, op: Op) -> bool {
        let op = Arc::new(match op {
            Op::Call { dur_ms } => G::Op::Call { durMs: nat(dur_ms) },
            Op::Sleep { ms } => G::Op::Sleep { ms: nat(ms) },
            Op::Tick { ms } => G::Op::Tick { ms: nat(ms) },
        });
        let (state, ok) = G::_default::Step(&self.limits, &self.state, &op);
        self.state = state;
        ok
    }

    pub fn calls(&self) -> u64 {
        small(self.state.calls()) // Inv: calls <= maxCalls
    }

    pub fn sleep_ms(&self) -> u64 {
        small(self.state.sleepMs()) // Inv: sleepMs <= maxRuntimeMs
    }

    pub fn aborted(&self) -> Option<AbortCode> {
        match self.state.abort().as_ref() {
            G::Abort::NoAbort {} => None,
            G::Abort::Aborted { code } => Some(match code.as_ref() {
                G::Code::ToolCallLimit {} => AbortCode::ToolCallLimit,
                G::Code::SleepLimit {} => AbortCode::SleepLimit,
                G::Code::RuntimeLimit {} => AbortCode::RuntimeLimit,
            }),
        }
    }
}
