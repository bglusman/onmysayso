//! Policy delegation (PolicyDelegation.dfy). The functions are total; the `requires` clauses there only state the case
//! each lemma is about.
use std::sync::Arc;

use dafny_runtime::Set;
use policy_gen::PolicyDelegation as G;

use crate::{chars, nat, text};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyDecision {
    TurnAccess,
    HostedAllowed,
    ModelRoute,
    MemoryReads,
    MemoryVisibility,
    MemoryStart,
    MemoryKeep,
    AskFirst,
    OpenQuestion,
    UnsureWake,
    SkillChoice,
}

impl PolicyDecision {
    pub const ALL: [PolicyDecision; 11] = [
        Self::TurnAccess,
        Self::HostedAllowed,
        Self::ModelRoute,
        Self::MemoryReads,
        Self::MemoryVisibility,
        Self::MemoryStart,
        Self::MemoryKeep,
        Self::AskFirst,
        Self::OpenQuestion,
        Self::UnsureWake,
        Self::SkillChoice,
    ];

    fn gen(self) -> Arc<G::Decision> {
        use G::Decision as D;
        Arc::new(match self {
            Self::TurnAccess => D::TurnAccess {},
            Self::HostedAllowed => D::HostedAllowed {},
            Self::ModelRoute => D::ModelRoute {},
            Self::MemoryReads => D::MemoryReads {},
            Self::MemoryVisibility => D::MemoryVisibility {},
            Self::MemoryStart => D::MemoryStart {},
            Self::MemoryKeep => D::MemoryKeep {},
            Self::AskFirst => D::AskFirst {},
            Self::OpenQuestion => D::OpenQuestion {},
            Self::UnsureWake => D::UnsureWake {},
            Self::SkillChoice => D::SkillChoice {},
        })
    }

    pub fn name(self) -> String {
        text(&G::_default::DecisionName(&self.gen()))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    Decided { tag: String, most_restrictive: bool },
    NeedsConfirmation,
    PropagatedBuiltinError,
}

impl Outcome {
    fn gen(&self) -> Arc<G::Outcome> {
        Arc::new(match self {
            Outcome::Decided { tag, most_restrictive } => G::Outcome::Decided {
                valueTag: chars(tag),
                isMostRestrictive: *most_restrictive,
            },
            Outcome::NeedsConfirmation => G::Outcome::NeedsConfirmation {},
            Outcome::PropagatedBuiltinError => G::Outcome::PropagatedBuiltinError {},
        })
    }

    /// The tag the vectors use.
    pub fn tag(&self) -> String {
        text(&G::_default::OutcomeTag(&self.gen()))
    }
}

#[derive(Clone, Debug)]
pub enum ScriptAction {
    ReturnValid {
        tag: String,
        restrictive: bool,
    },
    ReturnNeedsConfirmation,
    Timeout,
    Error,
    InvalidShape,
    CaughtGuardViolation {
        tag: String,
    },
    DelegateBuiltin {
        builtin_allowed: bool,
        has_override: bool,
        override_invalid: bool,
        builtin_failed: bool,
        nested_propagated: bool,
        cause_is_value_or_type_error: bool,
        tag: String,
        restrictive: bool,
    },
    DelegateTarget {
        target: PolicyDecision,
        child_result: Outcome,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct Guard<'a> {
    pub current: PolicyDecision,
    pub allowed: &'a [PolicyDecision],
    pub depth: u64,
    pub max_depth: u64,
    pub active: &'a [PolicyDecision],
}

pub fn eval_script(g: Guard, action: &ScriptAction) -> Outcome {
    use G::ScriptAction as A;
    let action = Arc::new(match action {
        ScriptAction::ReturnValid { tag, restrictive } => A::ReturnValid {
            valueTag: chars(tag),
            restrictive: *restrictive,
        },
        ScriptAction::ReturnNeedsConfirmation => A::ReturnNeedsConfirmation {},
        ScriptAction::Timeout => A::ScriptTimeout {},
        ScriptAction::Error => A::ScriptError {},
        ScriptAction::InvalidShape => A::InvalidShape {},
        ScriptAction::CaughtGuardViolation { tag } => A::CaughtGuardViolation { valueTag: chars(tag) },
        ScriptAction::DelegateBuiltin {
            builtin_allowed,
            has_override,
            override_invalid,
            builtin_failed,
            nested_propagated,
            cause_is_value_or_type_error,
            tag,
            restrictive,
        } => A::DelegateBuiltin {
            builtinAllowed: *builtin_allowed,
            hasOverride: *has_override,
            overrideInvalid: *override_invalid,
            builtinFailed: *builtin_failed,
            nestedPropagated: *nested_propagated,
            causeIsValueOrTypeError: *cause_is_value_or_type_error,
            valueTag: chars(tag),
            restrictive: *restrictive,
        },
        ScriptAction::DelegateTarget { target, child_result } => A::DelegateTarget {
            target: target.gen(),
            childResult: child_result.gen(),
        },
    });
    let set = |ds: &[PolicyDecision]| Set::from_array(&ds.iter().map(|d| d.gen()).collect());
    let r = G::_default::EvalScript(
        &g.current.gen(),
        &set(g.allowed),
        &nat(g.depth),
        &nat(g.max_depth),
        &set(g.active),
        &action,
    );
    match r.as_ref() {
        G::Outcome::Decided {
            valueTag,
            isMostRestrictive,
        } => Outcome::Decided {
            tag: text(valueTag),
            most_restrictive: *isMostRestrictive,
        },
        G::Outcome::NeedsConfirmation {} => Outcome::NeedsConfirmation,
        G::Outcome::PropagatedBuiltinError {} => Outcome::PropagatedBuiltinError,
    }
}
