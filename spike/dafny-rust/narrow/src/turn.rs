//! Turn decisions (Policy.dfy) and gateway resolution (Gateway.dfy). Neither has preconditions: the functions are
//! total. The one refusal here, an empty person name, is this crate's own rule.
use std::rc::Rc;

use dafny_runtime::Set;
use policy_gen::{Caps, Gateway, Policy};

use crate::{chars, ensure, text, Invalid};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cap {
    LocalAnswer,
    Timers,
    DeviceControl,
    MemoryRead,
    MemoryWrite,
    WebEgress,
    HostedModels,
    PrivacyOverride,
    Locks,
    Purchases,
    ReadPrivateMemory,
    HostedAudio,
}

impl Cap {
    /// The model's canonical order.
    pub const ALL: [Cap; 12] = [
        Cap::LocalAnswer,
        Cap::Timers,
        Cap::DeviceControl,
        Cap::MemoryRead,
        Cap::MemoryWrite,
        Cap::WebEgress,
        Cap::HostedModels,
        Cap::PrivacyOverride,
        Cap::Locks,
        Cap::Purchases,
        Cap::ReadPrivateMemory,
        Cap::HostedAudio,
    ];

    fn gen(self) -> Rc<Caps::Cap> {
        use Caps::Cap as G;
        Rc::new(match self {
            Cap::LocalAnswer => G::LocalAnswer {},
            Cap::Timers => G::Timers {},
            Cap::DeviceControl => G::DeviceControl {},
            Cap::MemoryRead => G::MemoryRead {},
            Cap::MemoryWrite => G::MemoryWrite {},
            Cap::WebEgress => G::WebEgress {},
            Cap::HostedModels => G::HostedModels {},
            Cap::PrivacyOverride => G::PrivacyOverride {},
            Cap::Locks => G::Locks {},
            Cap::Purchases => G::Purchases {},
            Cap::ReadPrivateMemory => G::ReadPrivateMemory {},
            Cap::HostedAudio => G::HostedAudio {},
        })
    }

    /// The name the vectors use.
    pub fn name(self) -> String {
        text(&Caps::_default::CapName(&self.gen()))
    }
}

pub(crate) fn caps_out(set: &Set<Rc<Caps::Cap>>) -> Vec<Cap> {
    Cap::ALL.into_iter().filter(|c| set.contains(&c.gen())).collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Adult,
    Teen,
    Household,
    Guest,
    Child,
    Unknown,
}

impl Profile {
    const ALL: [Profile; 6] = [
        Profile::Adult,
        Profile::Teen,
        Profile::Household,
        Profile::Guest,
        Profile::Child,
        Profile::Unknown,
    ];

    pub(crate) fn gen(self) -> Rc<Caps::Profile> {
        use Caps::Profile as G;
        Rc::new(match self {
            Profile::Adult => G::Adult {},
            Profile::Teen => G::Teen {},
            Profile::Household => G::Household {},
            Profile::Guest => G::Guest {},
            Profile::Child => G::Child {},
            Profile::Unknown => G::Unknown {},
        })
    }

    pub(crate) fn from_gen(p: &Rc<Caps::Profile>) -> Profile {
        Profile::ALL
            .into_iter()
            .find(|x| x.gen() == *p)
            .expect("every generated profile is listed")
    }

    pub fn name(self) -> String {
        text(&Caps::_default::ProfileName(&self.gen()))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Normal,
    Private,
    OffTheRecord,
}

impl Mode {
    fn gen(self) -> Rc<Policy::Mode> {
        Rc::new(match self {
            Mode::Normal => Policy::Mode::Normal {},
            Mode::Private => Policy::Mode::Private {},
            Mode::OffTheRecord => Policy::Mode::OffTheRecord {},
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Limit {
    None,
    Teen,
    Restricted,
}

impl Limit {
    fn gen(self) -> Rc<Policy::Limit> {
        Rc::new(match self {
            Limit::None => Policy::Limit::NoLimit {},
            Limit::Teen => Policy::Limit::LimitTeen {},
            Limit::Restricted => Policy::Limit::LimitRestricted {},
        })
    }
}

/// A named person. Empty names are refused: the model would count `Some("")` as somebody.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Person(String);

impl Person {
    pub fn new(name: &str) -> Result<Person, Invalid> {
        ensure(!name.trim().is_empty(), "empty person name")?;
        Ok(Person(name.to_string()))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Grant {
    AllButHighHarm,
    All,
    Explicit(Vec<Cap>),
}

impl Grant {
    fn gen(&self) -> Rc<Gateway::Grant> {
        Rc::new(match self {
            Grant::AllButHighHarm => Gateway::Grant::AllButHighHarm {},
            Grant::All => Gateway::Grant::AllGrant {},
            Grant::Explicit(caps) => Gateway::Grant::Explicit {
                caps: Set::from_array(&caps.iter().map(|c| c.gen()).collect()),
            },
        })
    }
}

#[derive(Clone, Debug)]
pub struct Account {
    pub person: Person,
    pub ceiling: Profile,
    pub caps: Option<Grant>,
}

impl Account {
    fn gen(&self) -> Rc<Gateway::Account> {
        Rc::new(Gateway::Account::Account {
            person: chars(&self.person.0),
            ceiling: self.ceiling.gen(),
            caps: Rc::new(match &self.caps {
                None => Policy::Option::None {},
                Some(g) => Policy::Option::Some { v: g.gen() },
            }),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Standing {
    NoSlot,
    Identified,
    Demoted,
}

pub fn attested_caps(gateway: &Grant, account: &Account) -> Vec<Cap> {
    caps_out(&Gateway::_default::AttestedCaps(&gateway.gen(), &account.gen()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dispatch {
    UnknownTool,
    RefusedCaps,
    RefusedPrivate,
    RefusedChild,
    RefusedGame,
    RefusedListening,
    RefusedWithdrawn,
    Allowed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HomeRequest {
    Device,
    Person,
    PersonSensor,
    Lock,
}

/// What a tool body may do. `None` when that tool does not run at all on this turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Permissions {
    pub home_locks: Option<bool>,
    pub home_people: Option<bool>,
    pub audiobooks: Option<bool>,
    pub media_send_out: Option<bool>,
    pub timer_label: Option<bool>,
}

/// A decision about one turn. It can only be made by the model's functions, never assembled by a caller.
#[derive(Clone)]
pub struct Decision(Rc<Policy::Decision>);

/// A turn on a device that is not a gateway. `ceiling` is parsed by the model: anything it does not know is `unknown`.
pub fn decide_device_turn(
    ceiling: &str,
    user: Option<&Person>,
    mode: Mode,
    guest_hint: bool,
    limit: Limit,
) -> Decision {
    let user = Rc::new(match user {
        None => Policy::Option::None {},
        Some(p) => Policy::Option::Some { v: chars(&p.0) },
    });
    Decision(Policy::_default::DecideDeviceTurn(
        &chars(ceiling),
        &user,
        &mode.gen(),
        guest_hint,
        &limit.gen(),
    ))
}

/// A turn through a gateway. `speaker` is `None` for an unlisted one, who has no slot.
pub fn decide_gateway_turn(
    gateway: &Grant,
    speaker: Option<(&Account, Standing)>,
    mode: Mode,
    guest_hint: bool,
    limit: Limit,
) -> Decision {
    let speaker = Rc::new(match speaker {
        None => Gateway::Speaker::Unlisted {},
        Some((account, standing)) => Gateway::Speaker::Listed {
            acct: account.gen(),
            standing: Rc::new(match standing {
                Standing::NoSlot => Gateway::Standing::NoSlot {},
                Standing::Identified => Gateway::Standing::IdentifiedSlot {},
                Standing::Demoted => Gateway::Standing::DemotedSlot {},
            }),
        },
    });
    Decision(Gateway::_default::DecideGatewayTurn(
        &gateway.gen(),
        &speaker,
        &mode.gen(),
        guest_hint,
        &limit.gen(),
    ))
}

impl Decision {
    /// Private content is already in the prompt. There is no way back.
    pub fn with_private_context(&self) -> Decision {
        Decision(Policy::_default::WithPrivateContext(&self.0))
    }

    pub fn profile(&self) -> Profile {
        Profile::from_gen(self.0.access().profile())
    }

    pub fn device_profile(&self) -> String {
        text(&Caps::_default::DevProfileName(self.0.access().dev()))
    }

    pub fn basis(&self) -> String {
        text(&Policy::_default::BasisName(self.0.access().basis()))
    }

    pub fn person(&self) -> Option<String> {
        match self.0.person().as_ref() {
            Policy::Option::Some { v } => Some(text(v)),
            _ => None,
        }
    }

    pub fn caps(&self) -> Vec<Cap> {
        caps_out(self.0.access().caps())
    }

    pub fn private_turn(&self) -> bool {
        Policy::_default::PrivateTurn(&self.0)
    }
    pub fn holds_private(&self) -> bool {
        Policy::_default::HoldsPrivate(&self.0)
    }
    pub fn no_store(&self) -> bool {
        Policy::_default::NoStore(&self.0)
    }
    pub fn child(&self) -> bool {
        Policy::_default::ChildTurn(&self.0)
    }
    pub fn guest(&self) -> bool {
        Policy::_default::GuestTurn(&self.0)
    }
    pub fn hosted_allowed(&self) -> bool {
        Policy::_default::HostedAllowed(&self.0)
    }
    pub fn may_use_hosted(&self, prefer_hosted: bool) -> bool {
        Policy::_default::MayUseHosted(&self.0, prefer_hosted)
    }
    pub fn logs_text(&self) -> bool {
        Policy::_default::LogsText(&self.0)
    }
    pub fn own_private_reader(&self) -> bool {
        Policy::_default::OwnPrivateReader(&self.0)
    }

    pub fn offered_tools(&self) -> Vec<String> {
        Policy::_default::Offered(&self.0).iter().map(|s| text(&s)).collect()
    }

    /// `identity_still_valid` is false once the speaker's identity was withdrawn mid-turn.
    pub fn dispatch(&self, tool: &str, identity_still_valid: bool) -> Dispatch {
        use Policy::Dispatch as G;
        match Policy::_default::DispatchTool(&self.0, &chars(tool), identity_still_valid).as_ref() {
            G::UnknownTool {} => Dispatch::UnknownTool,
            G::RefusedCaps {} => Dispatch::RefusedCaps,
            G::RefusedPrivate {} => Dispatch::RefusedPrivate,
            G::RefusedChild {} => Dispatch::RefusedChild,
            G::RefusedGame {} => Dispatch::RefusedGame,
            G::RefusedListening {} => Dispatch::RefusedListening,
            G::RefusedWithdrawn {} => Dispatch::RefusedWithdrawn,
            G::Allowed {} => Dispatch::Allowed,
        }
    }

    pub fn permissions(&self) -> Permissions {
        let when = |tool: &str, may: bool| (self.dispatch(tool, true) == Dispatch::Allowed).then_some(may);
        Permissions {
            home_locks: when("home_assistant", Policy::_default::HomeLocks(&self.0)),
            home_people: when("home_assistant", Policy::_default::HomePeople(&self.0)),
            audiobooks: when("media", Policy::_default::Audiobooks(&self.0)),
            media_send_out: when("media", Policy::_default::MediaSendOut(&self.0)),
            timer_label: when("set_timer", Policy::_default::KeepsTimerLabel(&self.0)),
        }
    }

    pub fn home_answers(&self, about: HomeRequest) -> bool {
        use Policy::HomeRequest as G;
        let about = Rc::new(match about {
            HomeRequest::Device => G::AboutDevice {},
            HomeRequest::Person => G::AboutPerson {},
            HomeRequest::PersonSensor => G::AboutPersonSensor {},
            HomeRequest::Lock => G::AboutLock {},
        });
        Policy::_default::HomeAnswers(&self.0, &about)
    }
}
