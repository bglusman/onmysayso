//! A checked front for the Rust translation of `spec/dafny`.
//!
//! `dafny translate rs` drops `requires` clauses and `ghost` predicates, so the generated functions accept input the
//! proofs say nothing about. This crate checks those conditions where a value enters, or makes the bad value
//! impossible to build. It adds no rules of its own except where an item says so.
//!
//! State that a proof only covers when reached from its initial value (a demotion slot, a budget, a zone router's
//! overrides) is private and starts at that value:
//!
//! ```compile_fail
//! let slot = sayso_policy::DemotionMachine { config: todo!(), slot: todo!() };
//! ```
//! ```compile_fail
//! let budget = sayso_policy::Budget { limits: todo!(), state: todo!() };
//! ```
//! ```compile_fail
//! let router = sayso_policy::ZoneRouter { config: todo!(), overrides: todo!() };
//! ```
//!
//! The generated code is not reachable through this crate:
//!
//! ```compile_fail
//! use sayso_policy::policy_gen;
//! ```

mod delegation;
mod demotion;
mod room;
mod sandbox;
mod turn;
mod voice;
mod zones;

pub use delegation::*;
pub use demotion::*;
pub use room::*;
pub use sandbox::*;
pub use turn::*;
pub use voice::*;
pub use zones::*;

use dafny_runtime::{DafnyChar, DafnyInt, Sequence, ToPrimitive};

/// Input refused at the boundary: the generated code was not called.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Invalid(pub &'static str);

impl std::fmt::Display for Invalid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for Invalid {}

fn ensure(ok: bool, why: &'static str) -> Result<(), Invalid> {
    if ok {
        Ok(())
    } else {
        Err(Invalid(why))
    }
}

// Every `nat` enters as an unsigned Rust integer, so a negative one cannot be passed.
fn nat(n: u64) -> DafnyInt {
    DafnyInt::from(n)
}

fn small(n: &DafnyInt) -> u64 {
    // Only called on values the proofs bound by a u64 that the caller passed in.
    n.clone().to_u64().expect("value within a caller-supplied u64 bound")
}

fn text(s: &Sequence<DafnyChar>) -> String {
    s.iter().map(|c| c.0).collect()
}

fn chars(s: &str) -> Sequence<DafnyChar> {
    dafny_runtime::string_of(s)
}
