//! The Python module `onmysayso_policy._native`. It converts values and holds no rule of its own.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::*;

fn value_error(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn one<T: Copy>(name: &str, all: &[T], named: impl Fn(T) -> String) -> PyResult<T> {
    all.iter()
        .copied()
        .find(|&x| named(x) == name)
        .ok_or_else(|| value_error(format!("unknown value {name:?}")))
}

fn cap(name: &str) -> PyResult<Cap> {
    // The model names capabilities as Python does.
    one(name, &Cap::ALL, Cap::name)
}

fn caps(names: &[String]) -> PyResult<Vec<Cap>> {
    names.iter().map(|n| cap(n)).collect()
}

fn names(caps: &[Cap]) -> Vec<String> {
    caps.iter().map(|c| c.name()).collect()
}

fn limit(name: Option<&str>) -> PyResult<Limit> {
    match name {
        None => Ok(Limit::None),
        Some("teen") => Ok(Limit::Teen),
        Some("restricted") => Ok(Limit::Restricted),
        Some(other) => Err(value_error(format!("unknown limit {other:?}"))),
    }
}

/// (profile, device profile, basis, capability names, an adult lowered to teen, whether the turn is somebody's)
type Access = (String, String, String, Vec<String>, bool, bool);

fn access(d: &Decision) -> Access {
    (
        d.profile().name(),
        d.device_profile(),
        d.basis(),
        names(&d.caps()),
        d.lowered_adult(),
        d.person().is_some(),
    )
}

// A turn's rules never look at a person's name, only at whether there is one.
const SOMEBODY: &str = "somebody";

#[pyfunction]
#[pyo3(name = "parse_profile")]
fn py_parse_profile(ceiling: &str) -> String {
    parse_profile(ceiling).name()
}

#[pyfunction]
fn device_access(ceiling: &str, has_user: bool, guest_hint: bool) -> PyResult<Access> {
    let user = has_user
        .then(|| Person::new(SOMEBODY))
        .transpose()
        .map_err(value_error)?;
    Ok(access(&decide_device_turn(
        ceiling,
        user.as_ref(),
        Mode::Normal,
        guest_hint,
        Limit::None,
    )))
}

/// `standing` is "identified", "demoted" or "none". `granted` is what the account's slot grants.
#[pyfunction]
fn gateway_access(
    standing: &str,
    ceiling: &str,
    granted: Vec<String>,
    guest_hint: bool,
    speaker_limit: Option<&str>,
) -> PyResult<Access> {
    let standing = match standing {
        "none" => Standing::NoSlot,
        "identified" => Standing::Identified,
        "demoted" => Standing::Demoted,
        other => return Err(value_error(format!("unknown standing {other:?}"))),
    };
    let grant = Grant::Explicit(caps(&granted)?);
    let account = Account {
        person: Person::new(SOMEBODY).map_err(value_error)?,
        ceiling: parse_profile(ceiling),
        caps: Some(grant.clone()),
    };
    Ok(access(&decide_gateway_turn(
        &grant,
        Some((&account, standing)),
        Mode::Normal,
        guest_hint,
        limit(speaker_limit)?,
    )))
}

/// `preset` is "all", "all_but_high_harm" or None for the explicit list.
#[pyfunction]
#[pyo3(name = "attested_caps")]
fn py_attested_caps(preset: Option<&str>, explicit: Vec<String>, ceiling: &str) -> PyResult<Vec<String>> {
    let grant = match preset {
        Some("all") => Grant::All,
        Some("all_but_high_harm") => Grant::AllButHighHarm,
        Some(other) => return Err(value_error(format!("unknown caps grant {other:?}"))),
        None => Grant::Explicit(caps(&explicit)?),
    };
    let account = Account {
        person: Person::new(SOMEBODY).map_err(value_error)?,
        ceiling: parse_profile(ceiling),
        caps: None,
    };
    Ok(names(&attested_caps(&grant, &account)))
}

#[pyfunction]
#[pyo3(name = "tool_caps")]
fn py_tool_caps() -> Vec<(String, String)> {
    tool_caps().into_iter().map(|(tool, cap)| (tool, cap.name())).collect()
}

/// A decided turn, asked about tools and hosted models.
#[pyclass(frozen)]
struct Turn(Decision);

#[pymethods]
impl Turn {
    /// `mode` is "normal", "private" or "off_the_record".
    #[new]
    fn new(
        profile: &str,
        caps_held: Vec<String>,
        child_device: bool,
        mode: &str,
        has_person: bool,
        context_private: bool,
    ) -> PyResult<Turn> {
        let mode = match mode {
            "normal" => Mode::Normal,
            "private" => Mode::Private,
            "off_the_record" => Mode::OffTheRecord,
            other => return Err(value_error(format!("unknown mode {other:?}"))),
        };
        Ok(Turn(turn_from_parts(
            parse_profile(profile),
            &caps(&caps_held)?,
            child_device,
            mode,
            has_person,
            context_private,
        )))
    }

    /// The model's `DispatchName`: "allowed", or why not.
    fn dispatch(&self, tool: &str, identity_still_valid: bool) -> &'static str {
        match self.0.dispatch(tool, identity_still_valid) {
            Dispatch::UnknownTool => "unknown_tool",
            Dispatch::RefusedCaps => "refused_caps",
            Dispatch::RefusedPrivate => "refused_private",
            Dispatch::RefusedChild => "refused_child",
            Dispatch::RefusedGame => "refused_game",
            Dispatch::RefusedListening => "refused_listening",
            Dispatch::RefusedWithdrawn => "refused_withdrawn",
            Dispatch::Allowed => "allowed",
        }
    }

    fn may_set_listening(&self) -> bool {
        self.0.may_set_listening()
    }

    fn hosted_allowed(&self) -> bool {
        self.0.hosted_allowed()
    }
}

/// One account's slot: sticky identification that evidence can revoke.
#[pyclass]
struct Slot {
    scale: Scale,
    machine: DemotionMachine,
}

fn state(s: SlotState) -> &'static str {
    match s {
        SlotState::None => "none",
        SlotState::Identified => "identified",
        SlotState::Demoted => "demoted",
    }
}

impl Slot {
    fn code(&self, score: Option<f64>) -> PyResult<Option<u64>> {
        score
            .map(|s| {
                self.scale
                    .code(s)
                    .ok_or_else(|| value_error("a score is a number in 0..1"))
            })
            .transpose()
    }
}

#[pymethods]
impl Slot {
    #[new]
    fn new(
        demote_below: f64,
        demote_after_consecutive: u64,
        demote_hard_below: Option<f64>,
        identify_min_score: f64,
    ) -> PyResult<Slot> {
        let mut thresholds = vec![demote_below, identify_min_score];
        thresholds.extend(demote_hard_below);
        let scale = Scale::new(&thresholds).ok_or_else(|| value_error("thresholds are numbers in 0..1"))?;
        let code = |x| scale.code(x).expect("checked by Scale::new");
        let machine = DemotionMachine::new(DemotionConfig {
            demote_below: code(demote_below),
            demote_after_consecutive,
            demote_hard_below: demote_hard_below.map(code),
            identify_min_score: code(identify_min_score),
        })
        .map_err(value_error)?;
        Ok(Slot { scale, machine })
    }

    #[getter]
    fn state(&self) -> &'static str {
        state(self.machine.state())
    }

    /// Whether the identification was taken. A refused one changes nothing.
    fn identify(&mut self, score: Option<f64>) -> PyResult<bool> {
        let score = self.code(score)?;
        let accepted = self.machine.accepts_identify(score);
        self.machine.apply(Event::Identify { score });
        Ok(accepted)
    }

    /// A new turn. Turns are numbered from 1 in the order they are given here.
    fn turn(&mut self, score: Option<f64>, mixed: bool) -> PyResult<&'static str> {
        let score = self.code(score)?;
        Ok(state(self.machine.apply(Event::Turn { score, mixed })))
    }

    /// A later check of turn number `turn`.
    fn check(&mut self, turn: u64, score: Option<f64>, mixed: bool) -> PyResult<&'static str> {
        let score = self.code(score)?;
        Ok(state(self.machine.apply(Event::Check { turn, score, mixed })))
    }

    fn regrant(&mut self) {
        self.machine.apply(Event::Regrant);
    }
}

/// Whether evidence identifies an account whose demotions number `generation`.
#[pyfunction]
#[pyo3(name = "reauth_accepted")]
fn py_reauth_accepted(
    generation: u64,
    method: &str,
    score: Option<f64>,
    minimum: f64,
    demote_below: f64,
) -> PyResult<bool> {
    let method = match method {
        "account" => Method::Account,
        "voice" => Method::Voice,
        "both" => Method::Both,
        _ => return Ok(false),
    };
    let scale = Scale::new(&[minimum, demote_below]).ok_or_else(|| value_error("thresholds are numbers in 0..1"))?;
    let score = match score {
        None => None,
        Some(s) => match scale.code(s) {
            Some(code) => Some(code),
            None => return Ok(false),
        },
    };
    let code = |x| scale.code(x).expect("checked by Scale::new");
    Ok(reauth_accepted(
        generation,
        Evidence {
            method,
            score,
            minimum: code(minimum),
            demote_below: code(demote_below),
        },
    ))
}

/// The zone a turn goes to. `zones`: (wildcard, number of readers), the index being the id, in the order that breaks a
/// tie. `rules`: (zone, ttl, phrase hit, exit hit, account hit, device hit, room hit, time-window hit). Times are whole
/// numbers of any one unit. `held`: the session's phrase override (zone, expiry); the answer has what it is now.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn select_zone(
    default_zone: u64,
    zones: Vec<(bool, u64)>,
    rules: Vec<(u64, u64, bool, bool, bool, bool, bool, bool)>,
    keyed: bool,
    held: Option<(u64, u64)>,
    now: u64,
    has_utterance: bool,
) -> PyResult<(u64, Option<(u64, u64)>)> {
    let zones: Vec<Zone> = (0..)
        .zip(zones)
        .map(|(id, (wildcard, readers))| Zone {
            id,
            wildcard,
            readers: (0..readers).collect(),
        })
        .collect();
    let all = Triggers {
        phrase: true,
        exit: true,
        account: true,
        device: true,
        room: true,
        window_only: true,
    };
    let specs: Vec<Rule> = rules
        .iter()
        .map(|r| Rule {
            zone: r.0,
            ttl_min: r.1,
            has: all,
        })
        .collect();
    let hits: Vec<Triggers> = rules
        .iter()
        .map(|r| Triggers {
            phrase: r.2,
            exit: r.3,
            account: r.4,
            device: r.5,
            room: r.6,
            window_only: r.7,
        })
        .collect();
    let session = u64::from(keyed);
    let mut router = ZoneRouter::new(ZonesConfig::new(default_zone, &zones, &specs).map_err(value_error)?);
    if let (true, Some((zone, expires))) = (keyed, held) {
        router.resume(session, zone, expires);
    }
    let zone = router.select(session, now, has_utterance, &hits).map_err(value_error)?;
    Ok((zone, router.held(session)))
}

/// Whether `person` (None: nobody) may read a zone, given the people the household knows.
#[pyfunction]
#[pyo3(name = "allows_reader")]
fn py_allows_reader(wildcard: bool, readers: Vec<u64>, person: Option<u64>, roster: Vec<u64>) -> bool {
    allows_reader(wildcard, &readers, person, &roster)
}

/// The checksums of what this module was compiled from: (rust/, generated/).
#[pyfunction]
fn sources() -> (&'static str, &'static str) {
    (env!("POLICY_SOURCES"), policy_gen::SOURCES)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sources, m)?)?;
    m.add_class::<Slot>()?;
    m.add_class::<Turn>()?;
    m.add_function(wrap_pyfunction!(py_tool_caps, m)?)?;
    m.add_function(wrap_pyfunction!(py_parse_profile, m)?)?;
    m.add_function(wrap_pyfunction!(device_access, m)?)?;
    m.add_function(wrap_pyfunction!(gateway_access, m)?)?;
    m.add_function(wrap_pyfunction!(py_attested_caps, m)?)?;
    m.add_function(wrap_pyfunction!(py_reauth_accepted, m)?)?;
    m.add_function(wrap_pyfunction!(select_zone, m)?)?;
    m.add_function(wrap_pyfunction!(py_allows_reader, m)?)?;
    Ok(())
}
