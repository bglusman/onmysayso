#![allow(warnings, unconditional_panic)]
#![allow(nonstandard_style)]
#![cfg_attr(any(), rustfmt::skip)]

pub mod _module {
    
}
/// Boundary.dfy(14,1)
pub mod Boundary {
    pub use ::dafny_runtime::Sequence;
    pub use ::dafny_runtime::DafnyChar;
    pub use ::dafny_runtime::integer_range;
    pub use ::dafny_runtime::int;
    pub use ::std::sync::Arc;
    pub use ::dafny_runtime::DafnyInt;
    pub use ::std::primitive::char;
    pub use ::std::marker::Sync;
    pub use ::std::marker::Send;
    pub use crate::Policy::Mode;
    pub use crate::Policy::Limit;
    pub use crate::Policy::Decision;
    pub use ::dafny_runtime::string_of;
    pub use crate::Gateway::Grant;
    pub use crate::Gateway::Speaker;
    pub use crate::Gateway::Speaker::Listed;
    pub use crate::Voice::Facts;
    pub use crate::Caps::Profile;
    pub use crate::Voice::Cfg;
    pub use crate::Voice::Applied;
    pub use crate::Demotion::Config;
    pub use crate::Demotion::Ev;
    pub use ::dafny_runtime::_System::nat;
    pub use crate::Reauth::Method;
    pub use crate::Demotion::OptNat;
    pub use crate::SandboxBudget::Limits;
    pub use crate::SandboxBudget::State;
    pub use crate::ZoneIsolation::ZonesConfig;
    pub use ::dafny_runtime::Map;
    pub use crate::ZoneIsolation::Override;
    pub use crate::ZoneIsolation::Ctx;
    pub use ::dafny_runtime::Set;
    pub use ::dafny_runtime::DafnyType;
    pub use ::std::fmt::Debug;
    pub use ::std::fmt::Formatter;
    pub use ::std::fmt::Result;
    pub use ::dafny_runtime::DafnyPrint;
    pub use ::std::cmp::Eq;
    pub use ::std::hash::Hash;
    pub use ::std::cmp::PartialEq;
    pub use ::std::hash::Hasher;
    pub use ::std::convert::AsRef;

    pub struct _default {}

    impl _default {
        /// Boundary.dfy(27,3)
        pub fn NamesSomebody(name: &Sequence<DafnyChar>) -> bool {
            integer_range(int!(0), name.cardinality()).any(({
                    let mut name = name.clone();
                    Arc::new(move |__exists_var_0: DafnyInt| -> bool{
            let mut i: DafnyInt = __exists_var_0.clone();
            int!(0) <= i.clone() && i.clone() < name.cardinality() && name.get(&i) != DafnyChar(char::from_u32(32).unwrap())
        }) as Arc<dyn ::std::ops::Fn(_) -> _ + Sync + Send>
                }).as_ref())
        }
        /// Boundary.dfy(29,3)
        pub fn DeviceTurn(ceiling: &Sequence<DafnyChar>, user: &Arc<crate::Policy::Option<Sequence<DafnyChar>>>, mode: &Arc<Mode>, guestHint: bool, lim: &Arc<Limit>) -> Arc<Checked<Arc<Decision>>> {
            if matches!(user.as_ref(), crate::Policy::Option::Some{ .. }) && !_default::NamesSomebody(user.v()) {
                Arc::new(Checked::Refused::<Arc<Decision>> {
                        why: string_of("empty person name")
                    })
            } else {
                Arc::new(Checked::Ok::<Arc<Decision>> {
                        value: crate::Policy::_default::DecideDeviceTurn(ceiling, user, mode, guestHint, lim)
                    })
            }
        }
        /// Boundary.dfy(34,3)
        pub fn GatewayTurn(gateway: &Arc<Grant>, sp: &Arc<Speaker>, mode: &Arc<Mode>, hint: bool, lim: &Arc<Limit>) -> Arc<Checked<Arc<Decision>>> {
            if matches!(sp.as_ref(), Listed{ .. }) && !_default::NamesSomebody(sp.acct().person()) {
                Arc::new(Checked::Refused::<Arc<Decision>> {
                        why: string_of("empty person name")
                    })
            } else {
                Arc::new(Checked::Ok::<Arc<Decision>> {
                        value: crate::Gateway::_default::DecideGatewayTurn(gateway, sp, mode, hint, lim)
                    })
            }
        }
        /// Boundary.dfy(40,3)
        pub fn WellFormedFacts(f: &Arc<Facts>) -> bool {
            (!f.adultPure().clone() || f.hasLabel().clone()) && (!f.otherAdult().clone() || f.adultPure().clone()) && (!matches!(f.nonAdult().as_ref(), crate::Voice::Option::Some{ .. }) || (f.nonAdult().v().clone() == Arc::new(Profile::Child {}) || f.nonAdult().v().clone() == Arc::new(Profile::Teen {})))
        }
        /// Boundary.dfy(46,3)
        pub fn VoiceAccess(c: &Arc<Cfg>, f: &Arc<Facts>) -> Arc<Checked<Arc<Applied>>> {
            if !_default::WellFormedFacts(f) {
                Arc::new(Checked::Refused::<Arc<Applied>> {
                        why: string_of("facts that no voice result gives")
                    })
            } else {
                Arc::new(Checked::Ok::<Arc<Applied>> {
                        value: crate::Voice::_default::ResolveAccess(c, f)
                    })
            }
        }
        /// Boundary.dfy(51,3)
        pub fn UsableDemotion(c: &Arc<Config>) -> bool {
            crate::Demotion::_default::ValidConfig(c) && c.after().clone() <= crate::Demotion::_default::WindowSize()
        }
        /// Boundary.dfy(53,3)
        pub fn DemotionStep(c: &Arc<Config>, s: &Arc<crate::Demotion::Slot>, e: &Arc<Ev>) -> Arc<Checked<Arc<crate::Demotion::Slot>>> {
            if !_default::UsableDemotion(c) {
                Arc::new(Checked::Refused::<Arc<crate::Demotion::Slot>> {
                        why: string_of("invalid demotion config")
                    })
            } else {
                Arc::new(Checked::Ok::<Arc<crate::Demotion::Slot>> {
                        value: crate::Demotion::_default::Apply(c, s, e)
                    })
            }
        }
        /// Boundary.dfy(57,3)
        pub fn ReauthIdentify(prior: &Arc<crate::Reauth::Slot>, current: &nat, how: &Arc<Method>, score: &Arc<OptNat>, minimum: &nat, demoteBelow: &nat) -> Arc<Checked<Arc<crate::Reauth::Slot>>> {
            if current.clone() < prior.generation().clone() {
                Arc::new(Checked::Refused::<Arc<crate::Reauth::Slot>> {
                        why: string_of("generation went backwards")
                    })
            } else {
                Arc::new(Checked::Ok::<Arc<crate::Reauth::Slot>> {
                        value: crate::Reauth::_default::Identify(prior, current, how, score, minimum, demoteBelow)
                    })
            }
        }
        /// Boundary.dfy(63,3)
        pub fn NewBudget(lim: &Arc<Limits>) -> Arc<Checked<Arc<State>>> {
            if !crate::SandboxBudget::_default::ValidLimits(lim) {
                Arc::new(Checked::Refused::<Arc<State>> {
                        why: string_of("invalid sandbox limits")
                    })
            } else {
                Arc::new(Checked::Ok::<Arc<State>> {
                        value: crate::SandboxBudget::_default::Init()
                    })
            }
        }
        /// Boundary.dfy(67,3)
        pub fn ZoneSelect(cfg: &Arc<ZonesConfig>, st: &Map<nat, Arc<Override>>, ctx: &Arc<Ctx>) -> Arc<Checked<(nat, Map<nat, Arc<Override>>)>> {
            if !crate::ZoneIsolation::_default::ValidConfig(cfg) {
                Arc::new(Checked::Refused::<(nat, Map<nat, Arc<Override>>)> {
                        why: string_of("invalid zones config")
                    })
            } else {
                if !crate::ZoneIsolation::_default::ValidState(cfg, st) {
                    Arc::new(Checked::Refused::<(nat, Map<nat, Arc<Override>>)> {
                            why: string_of("an override names a zone that is not configured")
                        })
                } else {
                    Arc::new(Checked::Ok::<(nat, Map<nat, Arc<Override>>)> {
                            value: crate::ZoneIsolation::_default::Select(cfg, st, ctx)
                        })
                }
            }
        }
        /// Boundary.dfy(73,3)
        pub fn ZoneRead(cfg: &Arc<ZonesConfig>, roster: &Set<nat>, events: &Map<nat, Set<nat>>, routed: &nat, person: &Arc<crate::ZoneIsolation::Option<nat>>) -> Arc<Checked<Set<nat>>> {
            if !crate::ZoneIsolation::_default::ValidConfig(cfg) {
                Arc::new(Checked::Refused::<Set<nat>> {
                        why: string_of("invalid zones config")
                    })
            } else {
                if !cfg.zones().contains(routed) {
                    Arc::new(Checked::Refused::<Set<nat>> {
                            why: string_of("routed zone is not configured")
                        })
                } else {
                    if !crate::ZoneIsolation::_default::DisjointEvents(events) {
                        Arc::new(Checked::Refused::<Set<nat>> {
                                why: string_of("an event is stored in two zones")
                            })
                    } else {
                        Arc::new(Checked::Ok::<Set<nat>> {
                                value: crate::ZoneIsolation::_default::ReadFor(cfg, roster, events, routed, person)
                            })
                    }
                }
            }
        }
    }

    /// Boundary.dfy(24,3)
    #[derive(Clone)]
    pub enum Checked<T: DafnyType> {
        Refused {
            why: Sequence<DafnyChar>
        },
        Ok {
            value: T
        }
    }

    impl<T: DafnyType> Checked<T> {
        /// Gets the field why for all enum members which have it
        pub fn why(&self) -> &Sequence<DafnyChar> {
            match self {
                Checked::Refused{why, } => why,
                Checked::Ok{value, } => panic!("field does not exist on this variant"),
            }
        }
        /// Gets the field value for all enum members which have it
        pub fn value(&self) -> &T {
            match self {
                Checked::Refused{why, } => panic!("field does not exist on this variant"),
                Checked::Ok{value, } => value,
            }
        }
    }

    impl<T: DafnyType> Debug
        for Checked<T> {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl<T: DafnyType> DafnyPrint
        for Checked<T> {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Checked::Refused{why, } => {
                    write!(_formatter, "Boundary.Checked.Refused(")?;
                    DafnyPrint::fmt_print(why, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
                Checked::Ok{value, } => {
                    write!(_formatter, "Boundary.Checked.Ok(")?;
                    DafnyPrint::fmt_print(value, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl<T: DafnyType + Eq + Hash> PartialEq
        for Checked<T> {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Checked::Refused{why, }, Checked::Refused{why: _2_why, }) => {
                    why == _2_why
                },
                (Checked::Ok{value, }, Checked::Ok{value: _2_value, }) => {
                    value == _2_value
                },
                _ => {
                    false
                },
            }
        }
    }

    impl<T: DafnyType + Eq + Hash> Eq
        for Checked<T> {}

    impl<T: DafnyType + Hash> Hash
        for Checked<T> {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Checked::Refused{why, } => {
                    Hash::hash(why, _state)
                },
                Checked::Ok{value, } => {
                    Hash::hash(value, _state)
                },
            }
        }
    }

    impl<T: DafnyType> AsRef<Checked<T>>
        for Checked<T> {
        fn as_ref(&self) -> &Self {
            self
        }
    }
}
/// Caps.dfy(7,1)
pub mod Caps {
    pub use ::std::sync::Arc;
    pub use ::dafny_runtime::Set;
    pub use crate::Caps::Profile::Adult;
    pub use crate::Caps::Profile::Teen;
    pub use crate::Caps::Profile::Household;
    pub use crate::Caps::Profile::Guest;
    pub use crate::Caps::Profile::Child;
    pub use ::dafny_runtime::Sequence;
    pub use ::dafny_runtime::DafnyChar;
    pub use ::dafny_runtime::string_of;
    pub use crate::Caps::Cap::LocalAnswer;
    pub use crate::Caps::Cap::Timers;
    pub use crate::Caps::Cap::DeviceControl;
    pub use crate::Caps::Cap::MemoryRead;
    pub use crate::Caps::Cap::MemoryWrite;
    pub use crate::Caps::Cap::WebEgress;
    pub use crate::Caps::Cap::HostedModels;
    pub use crate::Caps::Cap::PrivacyOverride;
    pub use crate::Caps::Cap::Locks;
    pub use crate::Caps::Cap::Purchases;
    pub use crate::Caps::Cap::ReadPrivateMemory;
    pub use ::dafny_runtime::seq;
    pub use ::dafny_runtime::int;
    pub use crate::Caps::DevProfile::Personal;
    pub use crate::Caps::DevProfile::Shared;
    pub use ::dafny_runtime::set;
    pub use ::std::fmt::Debug;
    pub use ::std::fmt::Formatter;
    pub use ::std::fmt::Result;
    pub use ::dafny_runtime::DafnyPrint;
    pub use ::dafny_runtime::SequenceIter;
    pub use ::std::cmp::PartialEq;
    pub use ::std::cmp::Eq;
    pub use ::std::hash::Hash;
    pub use ::std::hash::Hasher;
    pub use ::std::convert::AsRef;

    pub struct _default {}

    impl _default {
        /// Caps.dfy(55,3)
        pub fn ProfileCaps(p: &Arc<Profile>) -> Set<Arc<Cap>> {
            let mut _source0: Arc<Profile> = p.clone();
            if matches!((&_source0).as_ref(), Adult{ .. }) {
                _default::All()
            } else {
                if matches!((&_source0).as_ref(), Teen{ .. }) {
                    _default::TeenCaps()
                } else {
                    if matches!((&_source0).as_ref(), Household{ .. }) {
                        _default::HouseholdCaps()
                    } else {
                        if matches!((&_source0).as_ref(), Guest{ .. }) {
                            _default::GuestCaps()
                        } else {
                            if matches!((&_source0).as_ref(), Child{ .. }) {
                                _default::ChildCaps()
                            } else {
                                _default::ChildCaps().intersect(&_default::GuestCaps())
                            }
                        }
                    }
                }
            }
        }
        /// Caps.dfy(65,3)
        pub fn ProfileName(p: &Arc<Profile>) -> Sequence<DafnyChar> {
            let mut _source0: Arc<Profile> = p.clone();
            if matches!((&_source0).as_ref(), Adult{ .. }) {
                string_of("adult")
            } else {
                if matches!((&_source0).as_ref(), Teen{ .. }) {
                    string_of("teen")
                } else {
                    if matches!((&_source0).as_ref(), Household{ .. }) {
                        string_of("household")
                    } else {
                        if matches!((&_source0).as_ref(), Guest{ .. }) {
                            string_of("guest")
                        } else {
                            if matches!((&_source0).as_ref(), Child{ .. }) {
                                string_of("child")
                            } else {
                                string_of("unknown")
                            }
                        }
                    }
                }
            }
        }
        /// Caps.dfy(75,3)
        pub fn CapName(c: &Arc<Cap>) -> Sequence<DafnyChar> {
            let mut _source0: Arc<Cap> = c.clone();
            if matches!((&_source0).as_ref(), LocalAnswer{ .. }) {
                string_of("LOCAL_ANSWER")
            } else {
                if matches!((&_source0).as_ref(), Timers{ .. }) {
                    string_of("TIMERS")
                } else {
                    if matches!((&_source0).as_ref(), DeviceControl{ .. }) {
                        string_of("DEVICE_CONTROL")
                    } else {
                        if matches!((&_source0).as_ref(), MemoryRead{ .. }) {
                            string_of("MEMORY_READ")
                        } else {
                            if matches!((&_source0).as_ref(), MemoryWrite{ .. }) {
                                string_of("MEMORY_WRITE")
                            } else {
                                if matches!((&_source0).as_ref(), WebEgress{ .. }) {
                                    string_of("WEB_EGRESS")
                                } else {
                                    if matches!((&_source0).as_ref(), HostedModels{ .. }) {
                                        string_of("HOSTED_MODELS")
                                    } else {
                                        if matches!((&_source0).as_ref(), PrivacyOverride{ .. }) {
                                            string_of("PRIVACY_OVERRIDE")
                                        } else {
                                            if matches!((&_source0).as_ref(), Locks{ .. }) {
                                                string_of("LOCKS")
                                            } else {
                                                if matches!((&_source0).as_ref(), Purchases{ .. }) {
                                                    string_of("PURCHASES")
                                                } else {
                                                    if matches!((&_source0).as_ref(), ReadPrivateMemory{ .. }) {
                                                        string_of("READ_PRIVATE_MEMORY")
                                                    } else {
                                                        string_of("HOSTED_AUDIO")
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        /// Caps.dfy(92,3)
        pub fn CapNames(s: &Set<Arc<Cap>>) -> Sequence<Sequence<DafnyChar>> {
            _default::CapNamesFrom(&_default::Order(), s)
        }
        /// Caps.dfy(96,3)
        pub fn CapNamesFrom(order: &Sequence<Arc<Cap>>, s: &Set<Arc<Cap>>) -> Sequence<Sequence<DafnyChar>> {
            let mut _accumulator: Sequence<Sequence<DafnyChar>> = seq![] as Sequence<Sequence<DafnyChar>>;
            let mut _r0 = order.clone();
            let mut _r1 = s.clone();
            'TAIL_CALL_START: loop {
                let order = _r0;
                let s = _r1;
                if order.cardinality() == int!(0) {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<DafnyChar>>));
                } else {
                    _accumulator = _accumulator.concat(&(if s.contains(&order.get(&int!(0))) {
                                seq![_default::CapName(&order.get(&int!(0)))]
                            } else {
                                seq![] as Sequence<Sequence<DafnyChar>>
                            }));
                    let mut _in0: Sequence<Arc<Cap>> = order.drop(&int!(1));
                    let mut _in1: Set<Arc<Cap>> = s.clone();
                    _r0 = _in0.clone();
                    _r1 = _in1.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// Caps.dfy(105,3)
        pub fn DevProfileName(d: &Arc<DevProfile>) -> Sequence<DafnyChar> {
            let mut _source0: Arc<DevProfile> = d.clone();
            if matches!((&_source0).as_ref(), Personal{ .. }) {
                string_of("personal")
            } else {
                if matches!((&_source0).as_ref(), Shared{ .. }) {
                    string_of("shared")
                } else {
                    string_of("child")
                }
            }
        }
        /// Caps.dfy(113,3)
        pub fn DeviceCeiling(d: &Arc<DevProfile>) -> Set<Arc<Cap>> {
            let mut _source0: Arc<DevProfile> = d.clone();
            if matches!((&_source0).as_ref(), Personal{ .. }) {
                _default::All()
            } else {
                if matches!((&_source0).as_ref(), Shared{ .. }) {
                    _default::All().subtract(&_default::HighHarm())
                } else {
                    _default::ProfileCaps(&Arc::new(Profile::Child {}))
                }
            }
        }
        /// Caps.dfy(121,3)
        pub fn DeviceBase(d: &Arc<DevProfile>) -> Arc<Profile> {
            let mut _source0: Arc<DevProfile> = d.clone();
            if matches!((&_source0).as_ref(), Personal{ .. }) {
                Arc::new(Profile::Adult {})
            } else {
                if matches!((&_source0).as_ref(), Shared{ .. }) {
                    Arc::new(Profile::Household {})
                } else {
                    Arc::new(Profile::Child {})
                }
            }
        }
        /// Caps.dfy(15,3)
        pub fn Order() -> Sequence<Arc<Cap>> {
            seq![Arc::new(Cap::LocalAnswer {}), Arc::new(Cap::Timers {}), Arc::new(Cap::DeviceControl {}), Arc::new(Cap::MemoryRead {}), Arc::new(Cap::MemoryWrite {}), Arc::new(Cap::WebEgress {}), Arc::new(Cap::HostedModels {}), Arc::new(Cap::PrivacyOverride {}), Arc::new(Cap::Locks {}), Arc::new(Cap::Purchases {}), Arc::new(Cap::ReadPrivateMemory {}), Arc::new(Cap::HostedAudio {})]
        }
        /// Caps.dfy(18,3)
        pub fn All() -> Set<Arc<Cap>> {
            set!{Arc::new(Cap::LocalAnswer {}), Arc::new(Cap::Timers {}), Arc::new(Cap::DeviceControl {}), Arc::new(Cap::MemoryRead {}), Arc::new(Cap::MemoryWrite {}), Arc::new(Cap::WebEgress {}), Arc::new(Cap::HostedModels {}), Arc::new(Cap::PrivacyOverride {}), Arc::new(Cap::Locks {}), Arc::new(Cap::Purchases {}), Arc::new(Cap::ReadPrivateMemory {}), Arc::new(Cap::HostedAudio {})}
        }
        /// Caps.dfy(21,3)
        pub fn HighHarm() -> Set<Arc<Cap>> {
            set!{Arc::new(Cap::Locks {}), Arc::new(Cap::Purchases {}), Arc::new(Cap::ReadPrivateMemory {}), Arc::new(Cap::HostedAudio {})}
        }
        /// Caps.dfy(49,3)
        pub fn ChildCaps() -> Set<Arc<Cap>> {
            set!{Arc::new(Cap::LocalAnswer {}), Arc::new(Cap::Timers {})}
        }
        /// Caps.dfy(50,3)
        pub fn GuestCaps() -> Set<Arc<Cap>> {
            set!{Arc::new(Cap::LocalAnswer {}), Arc::new(Cap::Timers {}), Arc::new(Cap::DeviceControl {}), Arc::new(Cap::WebEgress {})}
        }
        /// Caps.dfy(51,3)
        pub fn TeenCaps() -> Set<Arc<Cap>> {
            _default::ChildCaps().merge(&set!{Arc::new(Cap::DeviceControl {}), Arc::new(Cap::MemoryRead {}), Arc::new(Cap::MemoryWrite {}), Arc::new(Cap::WebEgress {})})
        }
        /// Caps.dfy(52,3)
        pub fn HouseholdCaps() -> Set<Arc<Cap>> {
            set!{Arc::new(Cap::LocalAnswer {}), Arc::new(Cap::Timers {}), Arc::new(Cap::DeviceControl {}), Arc::new(Cap::MemoryRead {}), Arc::new(Cap::MemoryWrite {})}
        }
    }

    /// Caps.dfy(8,3)
    #[derive(Clone)]
    pub enum Cap {
        LocalAnswer {},
        Timers {},
        DeviceControl {},
        MemoryRead {},
        MemoryWrite {},
        WebEgress {},
        HostedModels {},
        PrivacyOverride {},
        Locks {},
        Purchases {},
        ReadPrivateMemory {},
        HostedAudio {}
    }

    impl Cap {}

    impl Debug
        for Cap {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Cap {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Cap::LocalAnswer{} => {
                    write!(_formatter, "Caps.Cap.LocalAnswer")?;
                    Ok(())
                },
                Cap::Timers{} => {
                    write!(_formatter, "Caps.Cap.Timers")?;
                    Ok(())
                },
                Cap::DeviceControl{} => {
                    write!(_formatter, "Caps.Cap.DeviceControl")?;
                    Ok(())
                },
                Cap::MemoryRead{} => {
                    write!(_formatter, "Caps.Cap.MemoryRead")?;
                    Ok(())
                },
                Cap::MemoryWrite{} => {
                    write!(_formatter, "Caps.Cap.MemoryWrite")?;
                    Ok(())
                },
                Cap::WebEgress{} => {
                    write!(_formatter, "Caps.Cap.WebEgress")?;
                    Ok(())
                },
                Cap::HostedModels{} => {
                    write!(_formatter, "Caps.Cap.HostedModels")?;
                    Ok(())
                },
                Cap::PrivacyOverride{} => {
                    write!(_formatter, "Caps.Cap.PrivacyOverride")?;
                    Ok(())
                },
                Cap::Locks{} => {
                    write!(_formatter, "Caps.Cap.Locks")?;
                    Ok(())
                },
                Cap::Purchases{} => {
                    write!(_formatter, "Caps.Cap.Purchases")?;
                    Ok(())
                },
                Cap::ReadPrivateMemory{} => {
                    write!(_formatter, "Caps.Cap.ReadPrivateMemory")?;
                    Ok(())
                },
                Cap::HostedAudio{} => {
                    write!(_formatter, "Caps.Cap.HostedAudio")?;
                    Ok(())
                },
            }
        }
    }

    impl Cap {
        /// Enumerates all possible values of Cap
        pub fn _AllSingletonConstructors() -> SequenceIter<Arc<Cap>> {
            seq![Arc::new(Cap::LocalAnswer {}), Arc::new(Cap::Timers {}), Arc::new(Cap::DeviceControl {}), Arc::new(Cap::MemoryRead {}), Arc::new(Cap::MemoryWrite {}), Arc::new(Cap::WebEgress {}), Arc::new(Cap::HostedModels {}), Arc::new(Cap::PrivacyOverride {}), Arc::new(Cap::Locks {}), Arc::new(Cap::Purchases {}), Arc::new(Cap::ReadPrivateMemory {}), Arc::new(Cap::HostedAudio {})].iter()
        }
    }

    impl PartialEq
        for Cap {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Cap::LocalAnswer{}, Cap::LocalAnswer{}) => {
                    true
                },
                (Cap::Timers{}, Cap::Timers{}) => {
                    true
                },
                (Cap::DeviceControl{}, Cap::DeviceControl{}) => {
                    true
                },
                (Cap::MemoryRead{}, Cap::MemoryRead{}) => {
                    true
                },
                (Cap::MemoryWrite{}, Cap::MemoryWrite{}) => {
                    true
                },
                (Cap::WebEgress{}, Cap::WebEgress{}) => {
                    true
                },
                (Cap::HostedModels{}, Cap::HostedModels{}) => {
                    true
                },
                (Cap::PrivacyOverride{}, Cap::PrivacyOverride{}) => {
                    true
                },
                (Cap::Locks{}, Cap::Locks{}) => {
                    true
                },
                (Cap::Purchases{}, Cap::Purchases{}) => {
                    true
                },
                (Cap::ReadPrivateMemory{}, Cap::ReadPrivateMemory{}) => {
                    true
                },
                (Cap::HostedAudio{}, Cap::HostedAudio{}) => {
                    true
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Cap {}

    impl Hash
        for Cap {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Cap::LocalAnswer{} => {
                    
                },
                Cap::Timers{} => {
                    
                },
                Cap::DeviceControl{} => {
                    
                },
                Cap::MemoryRead{} => {
                    
                },
                Cap::MemoryWrite{} => {
                    
                },
                Cap::WebEgress{} => {
                    
                },
                Cap::HostedModels{} => {
                    
                },
                Cap::PrivacyOverride{} => {
                    
                },
                Cap::Locks{} => {
                    
                },
                Cap::Purchases{} => {
                    
                },
                Cap::ReadPrivateMemory{} => {
                    
                },
                Cap::HostedAudio{} => {
                    
                },
            }
        }
    }

    impl AsRef<Cap>
        for Cap {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Caps.dfy(47,3)
    #[derive(Clone)]
    pub enum Profile {
        Adult {},
        Teen {},
        Household {},
        Guest {},
        Child {},
        Unknown {}
    }

    impl Profile {}

    impl Debug
        for Profile {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Profile {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Profile::Adult{} => {
                    write!(_formatter, "Caps.Profile.Adult")?;
                    Ok(())
                },
                Profile::Teen{} => {
                    write!(_formatter, "Caps.Profile.Teen")?;
                    Ok(())
                },
                Profile::Household{} => {
                    write!(_formatter, "Caps.Profile.Household")?;
                    Ok(())
                },
                Profile::Guest{} => {
                    write!(_formatter, "Caps.Profile.Guest")?;
                    Ok(())
                },
                Profile::Child{} => {
                    write!(_formatter, "Caps.Profile.Child")?;
                    Ok(())
                },
                Profile::Unknown{} => {
                    write!(_formatter, "Caps.Profile.Unknown")?;
                    Ok(())
                },
            }
        }
    }

    impl Profile {
        /// Enumerates all possible values of Profile
        pub fn _AllSingletonConstructors() -> SequenceIter<Arc<Profile>> {
            seq![Arc::new(Profile::Adult {}), Arc::new(Profile::Teen {}), Arc::new(Profile::Household {}), Arc::new(Profile::Guest {}), Arc::new(Profile::Child {}), Arc::new(Profile::Unknown {})].iter()
        }
    }

    impl PartialEq
        for Profile {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Profile::Adult{}, Profile::Adult{}) => {
                    true
                },
                (Profile::Teen{}, Profile::Teen{}) => {
                    true
                },
                (Profile::Household{}, Profile::Household{}) => {
                    true
                },
                (Profile::Guest{}, Profile::Guest{}) => {
                    true
                },
                (Profile::Child{}, Profile::Child{}) => {
                    true
                },
                (Profile::Unknown{}, Profile::Unknown{}) => {
                    true
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Profile {}

    impl Hash
        for Profile {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Profile::Adult{} => {
                    
                },
                Profile::Teen{} => {
                    
                },
                Profile::Household{} => {
                    
                },
                Profile::Guest{} => {
                    
                },
                Profile::Child{} => {
                    
                },
                Profile::Unknown{} => {
                    
                },
            }
        }
    }

    impl AsRef<Profile>
        for Profile {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Caps.dfy(103,3)
    #[derive(Clone)]
    pub enum DevProfile {
        Personal {},
        Shared {},
        ChildDevice {}
    }

    impl DevProfile {}

    impl Debug
        for DevProfile {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for DevProfile {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                DevProfile::Personal{} => {
                    write!(_formatter, "Caps.DevProfile.Personal")?;
                    Ok(())
                },
                DevProfile::Shared{} => {
                    write!(_formatter, "Caps.DevProfile.Shared")?;
                    Ok(())
                },
                DevProfile::ChildDevice{} => {
                    write!(_formatter, "Caps.DevProfile.ChildDevice")?;
                    Ok(())
                },
            }
        }
    }

    impl DevProfile {
        /// Enumerates all possible values of DevProfile
        pub fn _AllSingletonConstructors() -> SequenceIter<Arc<DevProfile>> {
            seq![Arc::new(DevProfile::Personal {}), Arc::new(DevProfile::Shared {}), Arc::new(DevProfile::ChildDevice {})].iter()
        }
    }

    impl PartialEq
        for DevProfile {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (DevProfile::Personal{}, DevProfile::Personal{}) => {
                    true
                },
                (DevProfile::Shared{}, DevProfile::Shared{}) => {
                    true
                },
                (DevProfile::ChildDevice{}, DevProfile::ChildDevice{}) => {
                    true
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for DevProfile {}

    impl Hash
        for DevProfile {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                DevProfile::Personal{} => {
                    
                },
                DevProfile::Shared{} => {
                    
                },
                DevProfile::ChildDevice{} => {
                    
                },
            }
        }
    }

    impl AsRef<DevProfile>
        for DevProfile {
        fn as_ref(&self) -> &Self {
            self
        }
    }
}
/// Demotion.dfy(16,1)
pub mod Demotion {
    pub use ::std::sync::Arc;
    pub use ::dafny_runtime::int;
    pub use crate::Demotion::OptNat::SomeNat;
    pub use ::dafny_runtime::seq;
    pub use ::dafny_runtime::Sequence;
    pub use crate::Demotion::St::None;
    pub use crate::Demotion::St::Identified;
    pub use crate::Demotion::OptNat::NoNat;
    pub use ::dafny_runtime::_System::nat;
    pub use crate::Demotion::Ev::Identify;
    pub use crate::Demotion::Ev::Turn;
    pub use crate::Demotion::Ev::Check;
    pub use ::dafny_runtime::Map;
    pub use ::dafny_runtime::DafnyChar;
    pub use ::dafny_runtime::string_of;
    pub use ::dafny_runtime::DafnyInt;
    pub use ::std::marker::Sync;
    pub use ::std::marker::Send;
    pub use ::dafny_runtime::integer_range;
    pub use ::dafny_runtime::Zero;
    pub use ::dafny_runtime::euclidian_modulo;
    pub use ::dafny_runtime::euclidian_division;
    pub use ::std::fmt::Debug;
    pub use ::std::fmt::Formatter;
    pub use ::std::fmt::Result;
    pub use ::dafny_runtime::DafnyPrint;
    pub use ::std::cmp::PartialEq;
    pub use ::std::cmp::Eq;
    pub use ::std::hash::Hash;
    pub use ::std::hash::Hasher;
    pub use ::std::convert::AsRef;
    pub use ::dafny_runtime::SequenceIter;

    pub struct _default {}

    impl _default {
        /// Demotion.dfy(31,3)
        pub fn ValidConfig(c: &Arc<Config>) -> bool {
            c.demoteBelow().clone() <= int!(1000) && c.after().clone() >= int!(1) && (!matches!(c.hardBelow().as_ref(), SomeNat{ .. }) || c.hardBelow().v().clone() < c.demoteBelow().clone()) && c.identifyMinScore().clone() <= int!(1000)
        }
        /// Demotion.dfy(54,3)
        pub fn EmptySlot() -> Arc<Slot> {
            Arc::new(Slot::Slot {
                    state: Arc::new(St::None {}),
                    hist: seq![] as Sequence<Arc<Rec>>,
                    nextTurn: int!(1)
                })
        }
        /// Demotion.dfy(58,3)
        pub fn ResolvedProfile(st: &Arc<St>) -> Arc<Profile> {
            let mut _source0: Arc<St> = st.clone();
            if matches!((&_source0).as_ref(), None{ .. }) {
                Arc::new(Profile::UnknownBaseline {})
            } else {
                if matches!((&_source0).as_ref(), Identified{ .. }) {
                    Arc::new(Profile::Attested {})
                } else {
                    Arc::new(Profile::UnknownBaseline {})
                }
            }
        }
        /// Demotion.dfy(65,3)
        pub fn IdentifyAccepted(c: &Arc<Config>, score: &Arc<OptNat>) -> bool {
            matches!(score.as_ref(), NoNat{ .. }) || c.identifyMinScore().clone() == int!(0) || score.v().clone() >= c.identifyMinScore().clone()
        }
        /// Demotion.dfy(69,3)
        pub fn OutcomeOf(c: &Arc<Config>, score: &Arc<OptNat>, mixed: bool) -> Arc<Outcome> {
            if mixed || matches!(score.as_ref(), NoNat{ .. }) {
                Arc::new(Outcome::Neutral {})
            } else {
                if score.v().clone() < c.demoteBelow().clone() {
                    Arc::new(Outcome::Bad {})
                } else {
                    Arc::new(Outcome::Good {})
                }
            }
        }
        /// Demotion.dfy(75,3)
        pub fn HardTrip(c: &Arc<Config>, score: &Arc<OptNat>, mixed: bool) -> bool {
            matches!(c.hardBelow().as_ref(), SomeNat{ .. }) && !mixed && matches!(score.as_ref(), SomeNat{ .. }) && score.v().clone() < c.hardBelow().v().clone()
        }
        /// Demotion.dfy(79,3)
        pub fn TrimHist(hist: &Sequence<Arc<Rec>>) -> Sequence<Arc<Rec>> {
            if _default::WindowSize() < hist.cardinality() {
                hist.drop(&(hist.cardinality() - _default::WindowSize()))
            } else {
                hist.clone()
            }
        }
        /// Demotion.dfy(83,3)
        pub fn HasTurn(hist: &Sequence<Arc<Rec>>, turn: &nat) -> bool {
            if hist.cardinality() == int!(0) {
                false
            } else {
                hist.get(&(hist.cardinality() - int!(1))).turn().clone() == turn.clone() || _default::HasTurn(&hist.take(&(hist.cardinality() - int!(1))), turn)
            }
        }
        /// Demotion.dfy(90,3)
        pub fn HasBadTurn(hist: &Sequence<Arc<Rec>>, turn: &nat) -> bool {
            let mut _r0 = hist.clone();
            let mut _r1 = turn.clone();
            'TAIL_CALL_START: loop {
                let hist = _r0;
                let turn = _r1;
                if hist.cardinality() == int!(0) {
                    return false;
                } else {
                    let mut last: Arc<Rec> = hist.get(&(hist.cardinality() - int!(1)));
                    if last.turn().clone() == turn.clone() {
                        return last.out().clone() == Arc::new(Outcome::Bad {});
                    } else {
                        let mut _in0: Sequence<Arc<Rec>> = hist.take(&(hist.cardinality() - int!(1)));
                        let mut _in1: nat = turn.clone();
                        _r0 = _in0.clone();
                        _r1 = _in1.clone();
                        continue 'TAIL_CALL_START;
                    }
                }
            }
        }
        /// Demotion.dfy(100,3)
        pub fn ReplaceTurn(hist: &Sequence<Arc<Rec>>, turn: &nat, out: &Arc<Outcome>) -> Sequence<Arc<Rec>> {
            let mut _accumulator: Sequence<Arc<Rec>> = seq![] as Sequence<Arc<Rec>>;
            let mut _r0 = hist.clone();
            let mut _r1 = turn.clone();
            let mut _r2 = out.clone();
            'TAIL_CALL_START: loop {
                let hist = _r0;
                let turn = _r1;
                let out = _r2;
                if hist.cardinality() == int!(0) {
                    return (seq![] as Sequence<Arc<Rec>>).concat(&_accumulator);
                } else {
                    let mut last: Arc<Rec> = hist.get(&(hist.cardinality() - int!(1)));
                    _accumulator = seq![if last.turn().clone() == turn.clone() {
                                Arc::new(Rec::Rec {
                                        turn: turn.clone(),
                                        out: out.clone()
                                    })
                            } else {
                                last.clone()
                            }].concat(&_accumulator);
                    let mut _in0: Sequence<Arc<Rec>> = hist.take(&(hist.cardinality() - int!(1)));
                    let mut _in1: nat = turn.clone();
                    let mut _in2: Arc<Outcome> = out.clone();
                    _r0 = _in0.clone();
                    _r1 = _in1.clone();
                    _r2 = _in2.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// Demotion.dfy(111,3)
        pub fn ConsecutiveBad(hist: &Sequence<Arc<Rec>>, nextTurn: &nat, after: &nat) -> bool {
            if after.clone() == int!(0) {
                true
            } else {
                if nextTurn.clone() == int!(0) {
                    false
                } else {
                    _default::HasBadTurn(hist, &(nextTurn.clone() - int!(1))) && _default::ConsecutiveBad(hist, &(nextTurn.clone() - int!(1)), &(after.clone() - int!(1)))
                }
            }
        }
        /// Demotion.dfy(119,3)
        pub fn Evaluate(c: &Arc<Config>, hist: &Sequence<Arc<Rec>>, nextTurn: &nat, hard: bool) -> Arc<Slot> {
            if hard || _default::ConsecutiveBad(hist, nextTurn, c.after()) {
                Arc::new(Slot::Slot {
                        state: Arc::new(St::Demoted {}),
                        hist: hist.clone(),
                        nextTurn: nextTurn.clone()
                    })
            } else {
                Arc::new(Slot::Slot {
                        state: Arc::new(St::Identified {}),
                        hist: hist.clone(),
                        nextTurn: nextTurn.clone()
                    })
            }
        }
        /// Demotion.dfy(128,3)
        pub fn Apply(c: &Arc<Config>, s: &Arc<Slot>, e: &Arc<Ev>) -> Arc<Slot> {
            let mut _source0: Arc<Ev> = e.clone();
            if matches!((&_source0).as_ref(), Identify{ .. }) {
                let mut ___mcc_h0: Arc<OptNat> = _source0.score().clone();
                let mut score: Arc<OptNat> = ___mcc_h0.clone();
                if _default::IdentifyAccepted(c, &score) {
                    Arc::new(Slot::Slot {
                            state: Arc::new(St::Identified {}),
                            hist: seq![] as Sequence<Arc<Rec>>,
                            nextTurn: s.nextTurn().clone()
                        })
                } else {
                    s.clone()
                }
            } else {
                if matches!((&_source0).as_ref(), Turn{ .. }) {
                    let mut ___mcc_h1: Arc<OptNat> = _source0.score().clone();
                    let mut ___mcc_h2: bool = _source0.mixed().clone();
                    let mut mixed: bool = ___mcc_h2;
                    let mut score: Arc<OptNat> = ___mcc_h1.clone();
                    if s.state().clone() != Arc::new(St::Identified {}) {
                        Arc::new(Slot::Slot {
                                state: s.state().clone(),
                                hist: s.hist().clone(),
                                nextTurn: s.nextTurn().clone() + int!(1)
                            })
                    } else {
                        let mut t: nat = s.nextTurn().clone();
                        let mut newHist: Sequence<Arc<Rec>> = _default::TrimHist(&s.hist().concat(&seq![Arc::new(Rec::Rec {
                                                turn: t.clone(),
                                                out: _default::OutcomeOf(c, &score, mixed)
                                            })]));
                        _default::Evaluate(c, &newHist, &(t.clone() + int!(1)), _default::HardTrip(c, &score, mixed))
                    }
                } else {
                    if matches!((&_source0).as_ref(), Check{ .. }) {
                        let mut ___mcc_h3: nat = _source0.turn().clone();
                        let mut ___mcc_h4: Arc<OptNat> = _source0.score().clone();
                        let mut ___mcc_h5: bool = _source0.mixed().clone();
                        let mut mixed: bool = ___mcc_h5;
                        let mut score: Arc<OptNat> = ___mcc_h4.clone();
                        let mut turn: nat = ___mcc_h3.clone();
                        if s.state().clone() != Arc::new(St::Identified {}) || !_default::HasTurn(s.hist(), &turn) {
                            s.clone()
                        } else {
                            let mut newHist: Sequence<Arc<Rec>> = _default::ReplaceTurn(s.hist(), &turn, &_default::OutcomeOf(c, &score, mixed));
                            _default::Evaluate(c, &newHist, s.nextTurn(), _default::HardTrip(c, &score, mixed))
                        }
                    } else {
                        Arc::new(Slot::Slot {
                                state: s.state().clone(),
                                hist: seq![] as Sequence<Arc<Rec>>,
                                nextTurn: s.nextTurn().clone()
                            })
                    }
                }
            }
        }
        /// Demotion.dfy(153,3)
        pub fn Run(c: &Arc<Config>, s: &Arc<Slot>, es: &Sequence<Arc<Ev>>) -> Arc<Slot> {
            let mut _r0 = c.clone();
            let mut _r1 = s.clone();
            let mut _r2 = es.clone();
            'TAIL_CALL_START: loop {
                let c = _r0;
                let s = _r1;
                let es = _r2;
                if es.cardinality() == int!(0) {
                    return s.clone();
                } else {
                    let mut _in0: Arc<Config> = c.clone();
                    let mut _in1: Arc<Slot> = _default::Apply(&c, &s, &es.get(&int!(0)));
                    let mut _in2: Sequence<Arc<Ev>> = es.drop(&int!(1));
                    _r0 = _in0.clone();
                    _r1 = _in1.clone();
                    _r2 = _in2.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// Demotion.dfy(161,3)
        pub fn States(c: &Arc<Config>, s: &Arc<Slot>, es: &Sequence<Arc<Ev>>) -> Sequence<Arc<St>> {
            let mut _accumulator: Sequence<Arc<St>> = seq![] as Sequence<Arc<St>>;
            let mut _r0 = c.clone();
            let mut _r1 = s.clone();
            let mut _r2 = es.clone();
            'TAIL_CALL_START: loop {
                let c = _r0;
                let s = _r1;
                let es = _r2;
                if es.cardinality() == int!(0) {
                    return _accumulator.concat(&(seq![] as Sequence<Arc<St>>));
                } else {
                    let mut s1: Arc<Slot> = _default::Apply(&c, &s, &es.get(&int!(0)));
                    _accumulator = _accumulator.concat(&seq![s1.state().clone()]);
                    let mut _in0: Arc<Config> = c.clone();
                    let mut _in1: Arc<Slot> = s1.clone();
                    let mut _in2: Sequence<Arc<Ev>> = es.drop(&int!(1));
                    _r0 = _in0.clone();
                    _r1 = _in1.clone();
                    _r2 = _in2.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// Demotion.dfy(173,3)
        pub fn SlotOf(slots: &Map<nat, Arc<Slot>>, acct: &nat) -> Arc<Slot> {
            if slots.contains(acct) {
                slots.get(acct)
            } else {
                _default::EmptySlot()
            }
        }
        /// Demotion.dfy(177,3)
        pub fn ApplyTo(c: &Arc<Config>, slots: &Map<nat, Arc<Slot>>, acct: &nat, e: &Arc<Ev>) -> Map<nat, Arc<Slot>> {
            slots.update_index(acct, &_default::Apply(c, &_default::SlotOf(slots, acct), e))
        }
        /// Demotion.dfy(188,3)
        pub fn SlotInv(c: &Arc<Config>, s: &Arc<Slot>) -> bool {
            !(s.state().clone() == Arc::new(St::Identified {})) || !_default::ConsecutiveBad(s.hist(), s.nextTurn(), c.after())
        }
        /// Demotion.dfy(280,3)
        pub fn CountBad(hist: &Sequence<Arc<Rec>>) -> nat {
            let mut _accumulator: nat = int!(0);
            let mut _r0 = hist.clone();
            'TAIL_CALL_START: loop {
                let hist = _r0;
                if hist.cardinality() == int!(0) {
                    return int!(0) + _accumulator.clone();
                } else {
                    _accumulator = (if hist.get(&(hist.cardinality() - int!(1))).out().clone() == Arc::new(Outcome::Bad {}) {
                                int!(1)
                            } else {
                                int!(0)
                            }) + _accumulator.clone();
                    let mut _in0: Sequence<Arc<Rec>> = hist.take(&(hist.cardinality() - int!(1)));
                    _r0 = _in0.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// Demotion.dfy(287,3)
        pub fn FilterOutTurn(hist: &Sequence<Arc<Rec>>, turn: &nat) -> Sequence<Arc<Rec>> {
            if hist.cardinality() == int!(0) {
                seq![] as Sequence<Arc<Rec>>
            } else {
                let mut prefix: Sequence<Arc<Rec>> = _default::FilterOutTurn(&hist.take(&(hist.cardinality() - int!(1))), turn);
                let mut last: Arc<Rec> = hist.get(&(hist.cardinality() - int!(1)));
                if last.turn().clone() == turn.clone() {
                    prefix.clone()
                } else {
                    prefix.concat(&seq![last.clone()])
                }
            }
        }
        /// Demotion.dfy(496,3)
        pub fn SafeEvent(c: &Arc<Config>, e: &Arc<Ev>) -> bool {
            let mut _source0: Arc<Ev> = e.clone();
            if matches!((&_source0).as_ref(), Identify{ .. }) {
                let mut ___mcc_h0: Arc<OptNat> = _source0.score().clone();
                true
            } else {
                if matches!((&_source0).as_ref(), Turn{ .. }) {
                    let mut ___mcc_h1: Arc<OptNat> = _source0.score().clone();
                    let mut ___mcc_h2: bool = _source0.mixed().clone();
                    let mut mixed: bool = ___mcc_h2;
                    let mut score: Arc<OptNat> = ___mcc_h1.clone();
                    mixed || matches!((&score).as_ref(), NoNat{ .. }) || score.v().clone() >= c.demoteBelow().clone()
                } else {
                    if matches!((&_source0).as_ref(), Check{ .. }) {
                        let mut ___mcc_h3: nat = _source0.turn().clone();
                        let mut ___mcc_h4: Arc<OptNat> = _source0.score().clone();
                        let mut ___mcc_h5: bool = _source0.mixed().clone();
                        let mut mixed: bool = ___mcc_h5;
                        let mut score: Arc<OptNat> = ___mcc_h4.clone();
                        mixed || matches!((&score).as_ref(), NoNat{ .. }) || score.v().clone() >= c.demoteBelow().clone()
                    } else {
                        true
                    }
                }
            }
        }
        /// Demotion.dfy(645,3)
        pub fn W() -> Arc<Config> {
            Arc::new(Config::Config {
                    demoteBelow: int!(150),
                    after: int!(2),
                    hardBelow: Arc::new(OptNat::NoNat {}),
                    identifyMinScore: int!(0)
                })
        }
        /// Demotion.dfy(921,3)
        pub fn MakeId1(prefix: &Sequence<DafnyChar>, n: &nat) -> Sequence<DafnyChar> {
            crate::Json::_default::Id(prefix, n)
        }
        /// Demotion.dfy(923,3)
        pub fn MakeId2(prefix: &Sequence<DafnyChar>, n1: &nat, mid: &Sequence<DafnyChar>, n2: &nat) -> Sequence<DafnyChar> {
            prefix.concat(&crate::Json::_default::NatToString(n1)).concat(mid).concat(&crate::Json::_default::NatToString(n2))
        }
        /// Demotion.dfy(927,3)
        pub fn OptNatToJson(o: &Arc<OptNat>) -> Sequence<DafnyChar> {
            let mut _source0: Arc<OptNat> = o.clone();
            if matches!((&_source0).as_ref(), NoNat{ .. }) {
                crate::Json::_default::Null()
            } else {
                let mut ___mcc_h0: nat = _source0.v().clone();
                let mut v: nat = ___mcc_h0.clone();
                crate::Json::_default::NatToString(&v)
            }
        }
        /// Demotion.dfy(933,3)
        pub fn StToJson(st: &Arc<St>) -> Sequence<DafnyChar> {
            let mut _source0: Arc<St> = st.clone();
            if matches!((&_source0).as_ref(), None{ .. }) {
                crate::Json::_default::Quote(&string_of("none"))
            } else {
                if matches!((&_source0).as_ref(), Identified{ .. }) {
                    crate::Json::_default::Quote(&string_of("identified"))
                } else {
                    crate::Json::_default::Quote(&string_of("demoted"))
                }
            }
        }
        /// Demotion.dfy(940,3)
        pub fn ConfigToJson(c: &Arc<Config>) -> Sequence<DafnyChar> {
            crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("demote_below"), &crate::Json::_default::NatToString(c.demoteBelow())), crate::Json::_default::Field(&string_of("demote_after_consecutive"), &crate::Json::_default::NatToString(c.after())), crate::Json::_default::Field(&string_of("demote_hard_below"), &_default::OptNatToJson(c.hardBelow())), crate::Json::_default::Field(&string_of("identify_min_score"), &crate::Json::_default::NatToString(c.identifyMinScore()))])
        }
        /// Demotion.dfy(949,3)
        pub fn EvToJson(e: &Arc<Ev>) -> Sequence<DafnyChar> {
            let mut _source0: Arc<Ev> = e.clone();
            if matches!((&_source0).as_ref(), Identify{ .. }) {
                let mut ___mcc_h0: Arc<OptNat> = _source0.score().clone();
                let mut score: Arc<OptNat> = ___mcc_h0.clone();
                crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("ev"), &crate::Json::_default::Quote(&string_of("identify"))), crate::Json::_default::Field(&string_of("score"), &_default::OptNatToJson(&score))])
            } else {
                if matches!((&_source0).as_ref(), Turn{ .. }) {
                    let mut ___mcc_h1: Arc<OptNat> = _source0.score().clone();
                    let mut ___mcc_h2: bool = _source0.mixed().clone();
                    let mut mixed: bool = ___mcc_h2;
                    let mut score: Arc<OptNat> = ___mcc_h1.clone();
                    crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("ev"), &crate::Json::_default::Quote(&string_of("turn"))), crate::Json::_default::Field(&string_of("score"), &_default::OptNatToJson(&score)), crate::Json::_default::Field(&string_of("mixed"), &crate::Json::_default::Bool(mixed))])
                } else {
                    if matches!((&_source0).as_ref(), Check{ .. }) {
                        let mut ___mcc_h3: nat = _source0.turn().clone();
                        let mut ___mcc_h4: Arc<OptNat> = _source0.score().clone();
                        let mut ___mcc_h5: bool = _source0.mixed().clone();
                        let mut mixed: bool = ___mcc_h5;
                        let mut score: Arc<OptNat> = ___mcc_h4.clone();
                        let mut turn: nat = ___mcc_h3.clone();
                        crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("ev"), &crate::Json::_default::Quote(&string_of("check"))), crate::Json::_default::Field(&string_of("turn"), &crate::Json::_default::NatToString(&turn)), crate::Json::_default::Field(&string_of("score"), &_default::OptNatToJson(&score)), crate::Json::_default::Field(&string_of("mixed"), &crate::Json::_default::Bool(mixed))])
                    } else {
                        crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("ev"), &crate::Json::_default::Quote(&string_of("regrant")))])
                    }
                }
            }
        }
        /// Demotion.dfy(972,3)
        pub fn VectorToJson(id: &Sequence<DafnyChar>, c: &Arc<Config>, es: &Sequence<Arc<Ev>>) -> Sequence<DafnyChar> {
            let mut evsJson: Sequence<Sequence<DafnyChar>> = {
                    let _initializer = {
                            let es: Sequence<Arc<Ev>> = es.clone();
                            {
                                let mut es = es.clone();
                                Arc::new(move |i: &DafnyInt| -> Sequence<DafnyChar>{
            _default::EvToJson(&es.get(i))
        }) as Arc<dyn ::std::ops::Fn(&_) -> _ + Sync + Send>
                            }
                        };
                    integer_range(Zero::zero(), es.cardinality()).map(move |i| _initializer(&i)).collect::<Sequence<_>>()
                };
            let mut sts: Sequence<Arc<St>> = _default::States(c, &_default::EmptySlot(), es);
            let mut stsJson: Sequence<Sequence<DafnyChar>> = {
                    let _initializer = {
                            let sts: Sequence<Arc<St>> = sts.clone();
                            {
                                let mut sts = sts.clone();
                                Arc::new(move |i: &DafnyInt| -> Sequence<DafnyChar>{
            _default::StToJson(&sts.get(i))
        }) as Arc<dyn ::std::ops::Fn(&_) -> _ + Sync + Send>
                            }
                        };
                    integer_range(Zero::zero(), sts.cardinality()).map(move |i| _initializer(&i)).collect::<Sequence<_>>()
                };
            crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("kind"), &crate::Json::_default::Quote(&string_of("demotion"))), crate::Json::_default::Field(&string_of("id"), &crate::Json::_default::Quote(id)), crate::Json::_default::Field(&string_of("input"), &crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("config"), &_default::ConfigToJson(c)), crate::Json::_default::Field(&string_of("events"), &crate::Json::_default::Arr(&evsJson))])), crate::Json::_default::Field(&string_of("expected"), &crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("states"), &crate::Json::_default::Arr(&stsJson))]))])
        }
        /// Demotion.dfy(991,3)
        pub fn AllConfigs() -> Sequence<Arc<Config>> {
            seq![Arc::new(Config::Config {
                        demoteBelow: int!(150),
                        after: int!(2),
                        hardBelow: Arc::new(OptNat::NoNat {}),
                        identifyMinScore: int!(0)
                    }), Arc::new(Config::Config {
                        demoteBelow: int!(150),
                        after: int!(1),
                        hardBelow: Arc::new(OptNat::NoNat {}),
                        identifyMinScore: int!(0)
                    }), Arc::new(Config::Config {
                        demoteBelow: int!(150),
                        after: int!(3),
                        hardBelow: Arc::new(OptNat::NoNat {}),
                        identifyMinScore: int!(0)
                    }), Arc::new(Config::Config {
                        demoteBelow: int!(150),
                        after: int!(2),
                        hardBelow: Arc::new(OptNat::SomeNat {
                                    v: int!(50)
                                }),
                        identifyMinScore: int!(0)
                    }), Arc::new(Config::Config {
                        demoteBelow: int!(150),
                        after: int!(2),
                        hardBelow: Arc::new(OptNat::NoNat {}),
                        identifyMinScore: int!(300)
                    })]
        }
        /// Demotion.dfy(1004,3)
        pub fn PrependAll(alpha: &Sequence<Arc<Ev>>, tailSeqs: &Sequence<Sequence<Arc<Ev>>>) -> Sequence<Sequence<Arc<Ev>>> {
            let mut _accumulator: Sequence<Sequence<Arc<Ev>>> = seq![] as Sequence<Sequence<Arc<Ev>>>;
            let mut _r0 = alpha.clone();
            let mut _r1 = tailSeqs.clone();
            'TAIL_CALL_START: loop {
                let alpha = _r0;
                let tailSeqs = _r1;
                if alpha.cardinality() == int!(0) {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<Arc<Ev>>>));
                } else {
                    _accumulator = _accumulator.concat(&({
                                let _initializer = {
                                        let alpha: Sequence<Arc<Ev>> = alpha.clone();
                                        let tailSeqs: Sequence<Sequence<Arc<Ev>>> = tailSeqs.clone();
                                        {
                                            let mut alpha = alpha.clone();
                                            let mut tailSeqs = tailSeqs.clone();
                                            Arc::new(move |i: &DafnyInt| -> Sequence<Arc<Ev>>{
            seq![alpha.get(&int!(0))].concat(&tailSeqs.get(i))
        }) as Arc<dyn ::std::ops::Fn(&_) -> _ + Sync + Send>
                                        }
                                    };
                                integer_range(Zero::zero(), tailSeqs.cardinality()).map(move |i| _initializer(&i)).collect::<Sequence<_>>()
                            }));
                    let mut _in0: Sequence<Arc<Ev>> = alpha.drop(&int!(1));
                    let mut _in1: Sequence<Sequence<Arc<Ev>>> = tailSeqs.clone();
                    _r0 = _in0.clone();
                    _r1 = _in1.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// Demotion.dfy(1013,3)
        pub fn SeqsOfLen(alpha: &Sequence<Arc<Ev>>, len: &nat) -> Sequence<Sequence<Arc<Ev>>> {
            if len.clone() == int!(0) {
                seq![seq![] as Sequence<Arc<Ev>>]
            } else {
                _default::PrependAll(alpha, &_default::SeqsOfLen(alpha, &(len.clone() - int!(1))))
            }
        }
        /// Demotion.dfy(1020,3)
        pub fn PrependEvent(first: &Arc<Ev>, seqs: &Sequence<Sequence<Arc<Ev>>>) -> Sequence<Sequence<Arc<Ev>>> {
            {
                let _initializer = {
                        let first: Arc<Ev> = first.clone();
                        let seqs: Sequence<Sequence<Arc<Ev>>> = seqs.clone();
                        {
                            let mut seqs = seqs.clone();
                            let mut first = first.clone();
                            Arc::new(move |i: &DafnyInt| -> Sequence<Arc<Ev>>{
            seq![first.clone()].concat(&seqs.get(i))
        }) as Arc<dyn ::std::ops::Fn(&_) -> _ + Sync + Send>
                        }
                    };
                integer_range(Zero::zero(), seqs.cardinality()).map(move |i| _initializer(&i)).collect::<Sequence<_>>()
            }
        }
        /// Demotion.dfy(1024,3)
        pub fn VectorsForConfig(prefix: &Sequence<DafnyChar>, ci: &nat, c: &Arc<Config>, ess: &Sequence<Sequence<Arc<Ev>>>) -> Sequence<Sequence<DafnyChar>> {
            {
                let _initializer = {
                        let prefix: Sequence<DafnyChar> = prefix.clone();
                        let ci: nat = ci.clone();
                        let c: Arc<Config> = c.clone();
                        let ess: Sequence<Sequence<Arc<Ev>>> = ess.clone();
                        {
                            let mut c = c.clone();
                            let mut ci = ci.clone();
                            let mut ess = ess.clone();
                            let mut prefix = prefix.clone();
                            Arc::new(move |si: &DafnyInt| -> Sequence<DafnyChar>{
            _default::VectorToJson(&_default::MakeId2(&prefix, &ci, &string_of("-s"), si), &c, &ess.get(si))
        }) as Arc<dyn ::std::ops::Fn(&_) -> _ + Sync + Send>
                        }
                    };
                integer_range(Zero::zero(), ess.cardinality()).map(move |i| _initializer(&i)).collect::<Sequence<_>>()
            }
        }
        /// Demotion.dfy(1031,3)
        pub fn VectorsOverConfigs(prefix: &Sequence<DafnyChar>, cs: &Sequence<Arc<Config>>, idx: &nat, ess: &Sequence<Sequence<Arc<Ev>>>) -> Sequence<Sequence<DafnyChar>> {
            let mut _accumulator: Sequence<Sequence<DafnyChar>> = seq![] as Sequence<Sequence<DafnyChar>>;
            let mut _r0 = prefix.clone();
            let mut _r1 = cs.clone();
            let mut _r2 = idx.clone();
            let mut _r3 = ess.clone();
            'TAIL_CALL_START: loop {
                let prefix = _r0;
                let cs = _r1;
                let idx = _r2;
                let ess = _r3;
                if cs.cardinality() == int!(0) {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<DafnyChar>>));
                } else {
                    _accumulator = _accumulator.concat(&_default::VectorsForConfig(&prefix, &idx, &cs.get(&int!(0)), &ess));
                    let mut _in0: Sequence<DafnyChar> = prefix.clone();
                    let mut _in1: Sequence<Arc<Config>> = cs.drop(&int!(1));
                    let mut _in2: DafnyInt = idx.clone() + int!(1);
                    let mut _in3: Sequence<Sequence<Arc<Ev>>> = ess.clone();
                    _r0 = _in0.clone();
                    _r1 = _in1.clone();
                    _r2 = _in2.clone();
                    _r3 = _in3.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// Demotion.dfy(1041,3)
        pub fn LcgNext(seed: &nat) -> nat {
            euclidian_modulo(int!(b"1103515245") * seed.clone() + int!(b"12345"), int!(b"2147483648"))
        }
        /// Demotion.dfy(1049,3)
        pub fn ScoreAt(seed: &nat) -> Arc<OptNat> {
            Arc::new(OptNat::SomeNat {
                    v: _default::ScoreList().get(&euclidian_modulo(euclidian_division(seed.clone(), int!(1024)), int!(16)))
                })
        }
        /// Demotion.dfy(1051,3)
        pub fn RandEvent(seed: &nat, turnCount: &nat) -> Arc<Ev> {
            let mut pick: DafnyInt = euclidian_modulo(euclidian_division(seed.clone(), int!(b"65536")), int!(10));
            let mut t: DafnyInt = if turnCount.clone() == int!(0) {
                    int!(1)
                } else {
                    euclidian_modulo(euclidian_division(seed.clone(), int!(256)), turnCount.clone()) + int!(1)
                };
            if pick.clone() == int!(0) {
                Arc::new(Ev::Identify {
                        score: Arc::new(OptNat::NoNat {})
                    })
            } else {
                if pick.clone() == int!(1) {
                    Arc::new(Ev::Identify {
                            score: _default::ScoreAt(seed)
                        })
                } else {
                    if pick.clone() == int!(2) || pick.clone() == int!(3) || pick.clone() == int!(4) {
                        Arc::new(Ev::Turn {
                                score: _default::ScoreAt(seed),
                                mixed: false
                            })
                    } else {
                        if pick.clone() == int!(5) {
                            Arc::new(Ev::Turn {
                                    score: Arc::new(OptNat::NoNat {}),
                                    mixed: false
                                })
                        } else {
                            if pick.clone() == int!(6) {
                                Arc::new(Ev::Turn {
                                        score: _default::ScoreAt(seed),
                                        mixed: true
                                    })
                            } else {
                                if pick.clone() == int!(7) {
                                    Arc::new(Ev::Check {
                                            turn: t.clone(),
                                            score: Arc::new(OptNat::NoNat {}),
                                            mixed: false
                                        })
                                } else {
                                    if pick.clone() == int!(8) {
                                        Arc::new(Ev::Check {
                                                turn: t.clone(),
                                                score: _default::ScoreAt(seed),
                                                mixed: false
                                            })
                                    } else {
                                        Arc::new(Ev::Check {
                                                turn: t.clone(),
                                                score: _default::ScoreAt(seed),
                                                mixed: euclidian_modulo(seed.clone(), int!(2)) == int!(0)
                                            })
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        /// Demotion.dfy(1064,3)
        pub fn RandSeq(seed: &nat, len: &nat, turnCount: &nat) -> Sequence<Arc<Ev>> {
            let mut _accumulator: Sequence<Arc<Ev>> = seq![] as Sequence<Arc<Ev>>;
            let mut _r0 = seed.clone();
            let mut _r1 = len.clone();
            let mut _r2 = turnCount.clone();
            'TAIL_CALL_START: loop {
                let seed = _r0;
                let len = _r1;
                let turnCount = _r2;
                if len.clone() == int!(0) {
                    return _accumulator.concat(&(seq![] as Sequence<Arc<Ev>>));
                } else {
                    let mut s1: nat = _default::LcgNext(&seed);
                    let mut ev: Arc<Ev> = _default::RandEvent(&s1, &turnCount);
                    let mut nextTurns: DafnyInt = if matches!((&ev).as_ref(), Turn{ .. }) {
                            turnCount.clone() + int!(1)
                        } else {
                            turnCount.clone()
                        };
                    _accumulator = _accumulator.concat(&seq![ev.clone()]);
                    let mut _in0: nat = s1.clone();
                    let mut _in1: DafnyInt = len.clone() - int!(1);
                    let mut _in2: DafnyInt = nextTurns.clone();
                    _r0 = _in0.clone();
                    _r1 = _in1.clone();
                    _r2 = _in2.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// Demotion.dfy(1076,3)
        pub fn RandConfigs() -> Sequence<Arc<Config>> {
            seq![Arc::new(Config::Config {
                        demoteBelow: int!(150),
                        after: int!(2),
                        hardBelow: Arc::new(OptNat::NoNat {}),
                        identifyMinScore: int!(0)
                    }), Arc::new(Config::Config {
                        demoteBelow: int!(150),
                        after: int!(1),
                        hardBelow: Arc::new(OptNat::NoNat {}),
                        identifyMinScore: int!(0)
                    }), Arc::new(Config::Config {
                        demoteBelow: int!(150),
                        after: int!(3),
                        hardBelow: Arc::new(OptNat::SomeNat {
                                    v: int!(50)
                                }),
                        identifyMinScore: int!(0)
                    }), Arc::new(Config::Config {
                        demoteBelow: int!(300),
                        after: int!(2),
                        hardBelow: Arc::new(OptNat::SomeNat {
                                    v: int!(100)
                                }),
                        identifyMinScore: int!(300)
                    }), Arc::new(Config::Config {
                        demoteBelow: int!(100),
                        after: int!(2),
                        hardBelow: Arc::new(OptNat::NoNat {}),
                        identifyMinScore: int!(150)
                    }), Arc::new(Config::Config {
                        demoteBelow: int!(1),
                        after: int!(2),
                        hardBelow: Arc::new(OptNat::NoNat {}),
                        identifyMinScore: int!(0)
                    }), Arc::new(Config::Config {
                        demoteBelow: int!(1000),
                        after: int!(2),
                        hardBelow: Arc::new(OptNat::SomeNat {
                                    v: int!(999)
                                }),
                        identifyMinScore: int!(1)
                    }), Arc::new(Config::Config {
                        demoteBelow: int!(0),
                        after: int!(2),
                        hardBelow: Arc::new(OptNat::NoNat {}),
                        identifyMinScore: int!(0)
                    })]
        }
        /// Demotion.dfy(1092,3)
        pub fn RandVectors(cs: &Sequence<Arc<Config>>, count: &nat, idx: &nat, seed: &nat) -> Sequence<Sequence<DafnyChar>> {
            let mut _accumulator: Sequence<Sequence<DafnyChar>> = seq![] as Sequence<Sequence<DafnyChar>>;
            let mut _r0 = cs.clone();
            let mut _r1 = count.clone();
            let mut _r2 = idx.clone();
            let mut _r3 = seed.clone();
            'TAIL_CALL_START: loop {
                let cs = _r0;
                let count = _r1;
                let idx = _r2;
                let seed = _r3;
                if count.clone() == int!(0) {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<DafnyChar>>));
                } else {
                    let mut s1: nat = _default::LcgNext(&seed);
                    let mut ci: DafnyInt = euclidian_modulo(idx.clone(), cs.cardinality());
                    let mut seqLen: DafnyInt = int!(10) + euclidian_modulo(idx.clone(), int!(5));
                    let mut firstEv: Arc<Ev> = if euclidian_modulo(idx.clone(), int!(3)) == int!(0) {
                            Arc::new(Ev::Identify {
                                    score: Arc::new(OptNat::SomeNat {
                                                v: int!(350)
                                            })
                                })
                        } else {
                            Arc::new(Ev::Identify {
                                    score: Arc::new(OptNat::NoNat {})
                                })
                        };
                    let mut evs: Sequence<Arc<Ev>> = seq![firstEv.clone()].concat(&_default::RandSeq(&s1, &(seqLen.clone() - int!(1)), &int!(0)));
                    _accumulator = _accumulator.concat(&seq![_default::VectorToJson(&_default::MakeId1(&string_of("rand-"), &idx), &cs.get(&ci), &evs)]);
                    let mut _in0: Sequence<Arc<Config>> = cs.clone();
                    let mut _in1: DafnyInt = count.clone() - int!(1);
                    let mut _in2: DafnyInt = idx.clone() + int!(1);
                    let mut _in3: nat = _default::LcgNext(&s1);
                    _r0 = _in0.clone();
                    _r1 = _in1.clone();
                    _r2 = _in2.clone();
                    _r3 = _in3.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// Demotion.dfy(1112,3)
        pub fn BndScores(center: &nat) -> Sequence<nat> {
            (if center.clone() >= int!(1) {
                seq![center.clone() - int!(1)]
            } else {
                seq![] as Sequence<DafnyInt>
            }).concat(&seq![center.clone()]).concat(&(if center.clone() < int!(1000) {
                    seq![center.clone() + int!(1)]
                } else {
                    seq![] as Sequence<DafnyInt>
                }))
        }
        /// Demotion.dfy(1118,3)
        pub fn BndEvents(kind: &nat, sc: &nat) -> Sequence<Arc<Ev>> {
            if kind.clone() == int!(0) {
                seq![Arc::new(Ev::Identify {
                            score: Arc::new(OptNat::NoNat {})
                        }), Arc::new(Ev::Turn {
                            score: Arc::new(OptNat::SomeNat {
                                        v: sc.clone()
                                    }),
                            mixed: false
                        })]
            } else {
                if kind.clone() == int!(1) {
                    seq![Arc::new(Ev::Identify {
                                score: Arc::new(OptNat::NoNat {})
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::NoNat {}),
                                mixed: false
                            }), Arc::new(Ev::Check {
                                turn: int!(1),
                                score: Arc::new(OptNat::SomeNat {
                                            v: sc.clone()
                                        }),
                                mixed: false
                            })]
                } else {
                    if kind.clone() == int!(2) {
                        seq![Arc::new(Ev::Identify {
                                    score: Arc::new(OptNat::SomeNat {
                                                v: sc.clone()
                                            })
                                }), Arc::new(Ev::Turn {
                                    score: Arc::new(OptNat::SomeNat {
                                                v: int!(1000)
                                            }),
                                    mixed: false
                                })]
                    } else {
                        if kind.clone() == int!(3) {
                            seq![Arc::new(Ev::Identify {
                                        score: Arc::new(OptNat::NoNat {})
                                    }), Arc::new(Ev::Turn {
                                        score: Arc::new(OptNat::NoNat {}),
                                        mixed: false
                                    }), Arc::new(Ev::Check {
                                        turn: int!(1),
                                        score: Arc::new(OptNat::SomeNat {
                                                    v: sc.clone()
                                                }),
                                        mixed: true
                                    })]
                        } else {
                            seq![Arc::new(Ev::Identify {
                                        score: Arc::new(OptNat::NoNat {})
                                    }), Arc::new(Ev::Turn {
                                        score: Arc::new(OptNat::SomeNat {
                                                    v: sc.clone()
                                                }),
                                        mixed: true
                                    })]
                        }
                    }
                }
            }
        }
        /// Demotion.dfy(1126,3)
        pub fn BndFor(tag: &Sequence<DafnyChar>, c: &Arc<Config>, kind: &nat, center: &nat) -> Sequence<Sequence<DafnyChar>> {
            let mut scs: Sequence<nat> = _default::BndScores(center);
            {
                let _initializer = {
                        let tag: Sequence<DafnyChar> = tag.clone();
                        let kind: nat = kind.clone();
                        let scs: Sequence<nat> = scs.clone();
                        let c: Arc<Config> = c.clone();
                        {
                            let mut c = c.clone();
                            let mut tag = tag.clone();
                            let mut scs = scs.clone();
                            let mut kind = kind.clone();
                            Arc::new(move |i: &DafnyInt| -> Sequence<DafnyChar>{
            _default::VectorToJson(&tag.concat(&string_of("_k")).concat(&crate::Json::_default::NatToString(&kind)).concat(&string_of("_s")).concat(&crate::Json::_default::NatToString(&scs.get(i))), &c, &_default::BndEvents(&kind, &scs.get(i)))
        }) as Arc<dyn ::std::ops::Fn(&_) -> _ + Sync + Send>
                        }
                    };
                integer_range(Zero::zero(), scs.cardinality()).map(move |i| _initializer(&i)).collect::<Sequence<_>>()
            }
        }
        /// Demotion.dfy(1133,3)
        pub fn BndDemote(i: &nat) -> Sequence<Sequence<DafnyChar>> {
            let mut _accumulator: Sequence<Sequence<DafnyChar>> = seq![] as Sequence<Sequence<DafnyChar>>;
            let mut _r0 = i.clone();
            'TAIL_CALL_START: loop {
                let i = _r0;
                let mut cs: Sequence<Arc<Config>> = seq![Arc::new(Config::Config {
                                demoteBelow: int!(150),
                                after: int!(1),
                                hardBelow: Arc::new(OptNat::NoNat {}),
                                identifyMinScore: int!(0)
                            }), Arc::new(Config::Config {
                                demoteBelow: int!(1),
                                after: int!(1),
                                hardBelow: Arc::new(OptNat::NoNat {}),
                                identifyMinScore: int!(0)
                            }), Arc::new(Config::Config {
                                demoteBelow: int!(0),
                                after: int!(1),
                                hardBelow: Arc::new(OptNat::NoNat {}),
                                identifyMinScore: int!(0)
                            }), Arc::new(Config::Config {
                                demoteBelow: int!(1000),
                                after: int!(1),
                                hardBelow: Arc::new(OptNat::NoNat {}),
                                identifyMinScore: int!(0)
                            })];
                if i.clone() == int!(4) {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<DafnyChar>>));
                } else {
                    _accumulator = _accumulator.concat(&_default::BndFor(&crate::Json::_default::Id(&string_of("bnd-dem"), &i), &cs.get(&i), &int!(0), cs.get(&i).demoteBelow()).concat(&_default::BndFor(&crate::Json::_default::Id(&string_of("bnd-dem"), &i), &cs.get(&i), &int!(1), cs.get(&i).demoteBelow())).concat(&_default::BndFor(&crate::Json::_default::Id(&string_of("bnd-dem"), &i), &cs.get(&i), &int!(3), cs.get(&i).demoteBelow())).concat(&_default::BndFor(&crate::Json::_default::Id(&string_of("bnd-dem"), &i), &cs.get(&i), &int!(4), cs.get(&i).demoteBelow())));
                    let mut _in0: DafnyInt = i.clone() + int!(1);
                    _r0 = _in0.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// Demotion.dfy(1141,3)
        pub fn BndHard(i: &nat) -> Sequence<Sequence<DafnyChar>> {
            let mut _accumulator: Sequence<Sequence<DafnyChar>> = seq![] as Sequence<Sequence<DafnyChar>>;
            let mut _r0 = i.clone();
            'TAIL_CALL_START: loop {
                let i = _r0;
                let mut cs: Sequence<Arc<Config>> = seq![Arc::new(Config::Config {
                                demoteBelow: int!(150),
                                after: int!(2),
                                hardBelow: Arc::new(OptNat::SomeNat {
                                            v: int!(50)
                                        }),
                                identifyMinScore: int!(0)
                            }), Arc::new(Config::Config {
                                demoteBelow: int!(200),
                                after: int!(3),
                                hardBelow: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                identifyMinScore: int!(0)
                            }), Arc::new(Config::Config {
                                demoteBelow: int!(1000),
                                after: int!(2),
                                hardBelow: Arc::new(OptNat::SomeNat {
                                            v: int!(999)
                                        }),
                                identifyMinScore: int!(0)
                            }), Arc::new(Config::Config {
                                demoteBelow: int!(1),
                                after: int!(2),
                                hardBelow: Arc::new(OptNat::SomeNat {
                                            v: int!(0)
                                        }),
                                identifyMinScore: int!(0)
                            })];
                if i.clone() == int!(4) {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<DafnyChar>>));
                } else {
                    _accumulator = _accumulator.concat(&_default::BndFor(&crate::Json::_default::Id(&string_of("bnd-hard"), &i), &cs.get(&i), &int!(0), cs.get(&i).hardBelow().v()).concat(&_default::BndFor(&crate::Json::_default::Id(&string_of("bnd-hard"), &i), &cs.get(&i), &int!(1), cs.get(&i).hardBelow().v())).concat(&_default::BndFor(&crate::Json::_default::Id(&string_of("bnd-hard"), &i), &cs.get(&i), &int!(3), cs.get(&i).hardBelow().v())).concat(&_default::BndFor(&crate::Json::_default::Id(&string_of("bnd-hard"), &i), &cs.get(&i), &int!(4), cs.get(&i).hardBelow().v())));
                    let mut _in0: DafnyInt = i.clone() + int!(1);
                    _r0 = _in0.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// Demotion.dfy(1149,3)
        pub fn BndIdentify(i: &nat) -> Sequence<Sequence<DafnyChar>> {
            let mut _accumulator: Sequence<Sequence<DafnyChar>> = seq![] as Sequence<Sequence<DafnyChar>>;
            let mut _r0 = i.clone();
            'TAIL_CALL_START: loop {
                let i = _r0;
                let mut cs: Sequence<Arc<Config>> = seq![Arc::new(Config::Config {
                                demoteBelow: int!(150),
                                after: int!(2),
                                hardBelow: Arc::new(OptNat::NoNat {}),
                                identifyMinScore: int!(300)
                            }), Arc::new(Config::Config {
                                demoteBelow: int!(150),
                                after: int!(2),
                                hardBelow: Arc::new(OptNat::NoNat {}),
                                identifyMinScore: int!(1000)
                            }), Arc::new(Config::Config {
                                demoteBelow: int!(150),
                                after: int!(2),
                                hardBelow: Arc::new(OptNat::NoNat {}),
                                identifyMinScore: int!(1)
                            })];
                if i.clone() == int!(3) {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<DafnyChar>>));
                } else {
                    _accumulator = _accumulator.concat(&_default::BndFor(&crate::Json::_default::Id(&string_of("bnd-id"), &i), &cs.get(&i), &int!(2), cs.get(&i).identifyMinScore()));
                    let mut _in0: DafnyInt = i.clone() + int!(1);
                    _r0 = _in0.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// Demotion.dfy(1157,3)
        pub fn OrdinalSeqs() -> Sequence<Sequence<Arc<Ev>>> {
            seq![seq![Arc::new(Ev::Turn {
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(100)
                                    }),
                            mixed: false
                        }), Arc::new(Ev::Identify {
                            score: Arc::new(OptNat::NoNat {})
                        }), Arc::new(Ev::Turn {
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(100)
                                    }),
                            mixed: false
                        }), Arc::new(Ev::Check {
                            turn: int!(2),
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(900)
                                    }),
                            mixed: false
                        }), Arc::new(Ev::Turn {
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(100)
                                    }),
                            mixed: false
                        })], seq![Arc::new(Ev::Turn {
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(100)
                                    }),
                            mixed: false
                        }), Arc::new(Ev::Identify {
                            score: Arc::new(OptNat::NoNat {})
                        }), Arc::new(Ev::Check {
                            turn: int!(1),
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(100)
                                    }),
                            mixed: false
                        }), Arc::new(Ev::Turn {
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(100)
                                    }),
                            mixed: false
                        })], seq![Arc::new(Ev::Turn {
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(100)
                                    }),
                            mixed: false
                        }), Arc::new(Ev::Turn {
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(100)
                                    }),
                            mixed: false
                        }), Arc::new(Ev::Identify {
                            score: Arc::new(OptNat::NoNat {})
                        }), Arc::new(Ev::Turn {
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(100)
                                    }),
                            mixed: false
                        }), Arc::new(Ev::Check {
                            turn: int!(3),
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(100)
                                    }),
                            mixed: false
                        })], seq![Arc::new(Ev::Identify {
                            score: Arc::new(OptNat::NoNat {})
                        }), Arc::new(Ev::Turn {
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(100)
                                    }),
                            mixed: false
                        }), Arc::new(Ev::Turn {
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(100)
                                    }),
                            mixed: false
                        }), Arc::new(Ev::Turn {
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(900)
                                    }),
                            mixed: false
                        }), Arc::new(Ev::Check {
                            turn: int!(2),
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(900)
                                    }),
                            mixed: false
                        }), Arc::new(Ev::Check {
                            turn: int!(3),
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(100)
                                    }),
                            mixed: false
                        })]]
        }
        /// Demotion.dfy(1174,3)
        pub fn Vectors() -> Sequence<Sequence<DafnyChar>> {
            let mut cs: Sequence<Arc<Config>> = _default::AllConfigs();
            let mut alpha5: Sequence<Arc<Ev>> = seq![Arc::new(Ev::Turn {
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(100)
                                    }),
                            mixed: false
                        }), Arc::new(Ev::Turn {
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(900)
                                    }),
                            mixed: false
                        }), Arc::new(Ev::Turn {
                            score: Arc::new(OptNat::NoNat {}),
                            mixed: false
                        }), Arc::new(Ev::Turn {
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(100)
                                    }),
                            mixed: true
                        }), Arc::new(Ev::Turn {
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(40)
                                    }),
                            mixed: false
                        })];
            let mut exh2: Sequence<Sequence<Arc<Ev>>> = _default::PrependEvent(&Arc::new(Ev::Identify {
                            score: Arc::new(OptNat::NoNat {})
                        }), &_default::SeqsOfLen(&alpha5, &int!(1)).concat(&_default::SeqsOfLen(&alpha5, &int!(2))));
            let mut vExh2: Sequence<Sequence<DafnyChar>> = _default::VectorsOverConfigs(&string_of("exh2-c"), &cs, &int!(0), &exh2);
            let mut alpha3: Sequence<Arc<Ev>> = seq![Arc::new(Ev::Turn {
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(100)
                                    }),
                            mixed: false
                        }), Arc::new(Ev::Turn {
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(900)
                                    }),
                            mixed: false
                        }), Arc::new(Ev::Check {
                            turn: int!(1),
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(100)
                                    }),
                            mixed: false
                        })];
            let mut exh3: Sequence<Sequence<Arc<Ev>>> = _default::PrependEvent(&Arc::new(Ev::Identify {
                            score: Arc::new(OptNat::NoNat {})
                        }), &_default::SeqsOfLen(&alpha3, &int!(3)));
            let mut vExh3: Sequence<Sequence<DafnyChar>> = _default::VectorsForConfig(&string_of("exh3-c"), &int!(0), &cs.get(&int!(0)), &exh3).concat(&_default::VectorsForConfig(&string_of("exh3-c"), &int!(2), &cs.get(&int!(2)), &exh3)).concat(&_default::VectorsForConfig(&string_of("exh3-c"), &int!(3), &cs.get(&int!(3)), &exh3));
            let mut alphaId200: Sequence<Arc<Ev>> = seq![Arc::new(Ev::Turn {
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(100)
                                    }),
                            mixed: false
                        }), Arc::new(Ev::Turn {
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(900)
                                    }),
                            mixed: false
                        }), Arc::new(Ev::Check {
                            turn: int!(1),
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(900)
                                    }),
                            mixed: false
                        })];
            let mut exhId200: Sequence<Sequence<Arc<Ev>>> = _default::PrependEvent(&Arc::new(Ev::Identify {
                            score: Arc::new(OptNat::SomeNat {
                                        v: int!(200)
                                    })
                        }), &_default::SeqsOfLen(&alphaId200, &int!(1)).concat(&_default::SeqsOfLen(&alphaId200, &int!(2))));
            let mut vId200: Sequence<Sequence<DafnyChar>> = _default::VectorsForConfig(&string_of("id200-c"), &int!(0), &cs.get(&int!(0)), &exhId200).concat(&_default::VectorsForConfig(&string_of("id200-c"), &int!(4), &cs.get(&int!(4)), &exhId200));
            let mut noneStart: Sequence<Sequence<Arc<Ev>>> = seq![seq![Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            })], seq![Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(40)
                                        }),
                                mixed: false
                            })], seq![Arc::new(Ev::Check {
                                turn: int!(1),
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            })], seq![Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            }), Arc::new(Ev::Identify {
                                score: Arc::new(OptNat::NoNat {})
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            })], seq![Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(40)
                                        }),
                                mixed: false
                            }), Arc::new(Ev::Identify {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(200)
                                        })
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            })]];
            let mut vNone: Sequence<Sequence<DafnyChar>> = _default::VectorsOverConfigs(&string_of("none-c"), &cs, &int!(0), &noneStart);
            let mut edgeSeqs: Sequence<Sequence<Arc<Ev>>> = seq![seq![Arc::new(Ev::Identify {
                                score: Arc::new(OptNat::NoNat {})
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(900)
                                        }),
                                mixed: false
                            }), Arc::new(Ev::Check {
                                turn: int!(2),
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            })], seq![Arc::new(Ev::Identify {
                                score: Arc::new(OptNat::NoNat {})
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            }), Arc::new(Ev::Identify {
                                score: Arc::new(OptNat::NoNat {})
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            })], seq![Arc::new(Ev::Identify {
                                score: Arc::new(OptNat::NoNat {})
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            }), Arc::new(Ev::Check {
                                turn: int!(1),
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(900)
                                        }),
                                mixed: false
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            })], seq![Arc::new(Ev::Identify {
                                score: Arc::new(OptNat::NoNat {})
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: true
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            })], seq![Arc::new(Ev::Identify {
                                score: Arc::new(OptNat::NoNat {})
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::NoNat {}),
                                mixed: false
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            })], seq![Arc::new(Ev::Identify {
                                score: Arc::new(OptNat::NoNat {})
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            }), Arc::new(Ev::Check {
                                turn: int!(1),
                                score: Arc::new(OptNat::NoNat {}),
                                mixed: false
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            })]];
            let mut vEdge: Sequence<Sequence<DafnyChar>> = _default::VectorsOverConfigs(&string_of("edge-c"), &cs, &int!(0), &edgeSeqs);
            let mut vOrd: Sequence<Sequence<DafnyChar>> = _default::VectorsOverConfigs(&string_of("ord-c"), &cs, &int!(0), &_default::OrdinalSeqs());
            let mut vBnd: Sequence<Sequence<DafnyChar>> = _default::BndDemote(&int!(0)).concat(&_default::BndHard(&int!(0))).concat(&_default::BndIdentify(&int!(0)));
            let mut vRand: Sequence<Sequence<DafnyChar>> = _default::RandVectors(&_default::RandConfigs(), &int!(200), &int!(0), &int!(b"424242"));
            let mut regrantSeqs: Sequence<Sequence<Arc<Ev>>> = seq![seq![Arc::new(Ev::Identify {
                                score: Arc::new(OptNat::NoNat {})
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            }), Arc::new(Ev::Regrant {}), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            })], seq![Arc::new(Ev::Identify {
                                score: Arc::new(OptNat::NoNat {})
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            }), Arc::new(Ev::Regrant {}), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            })], seq![Arc::new(Ev::Identify {
                                score: Arc::new(OptNat::NoNat {})
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(900)
                                        }),
                                mixed: false
                            }), Arc::new(Ev::Regrant {}), Arc::new(Ev::Check {
                                turn: int!(1),
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(40)
                                        }),
                                mixed: false
                            })], seq![Arc::new(Ev::Identify {
                                score: Arc::new(OptNat::NoNat {})
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(40)
                                        }),
                                mixed: false
                            }), Arc::new(Ev::Regrant {}), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(900)
                                        }),
                                mixed: false
                            })], seq![Arc::new(Ev::Regrant {}), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            }), Arc::new(Ev::Identify {
                                score: Arc::new(OptNat::NoNat {})
                            }), Arc::new(Ev::Turn {
                                score: Arc::new(OptNat::SomeNat {
                                            v: int!(100)
                                        }),
                                mixed: false
                            })]];
            let mut vRegrant: Sequence<Sequence<DafnyChar>> = _default::VectorsOverConfigs(&string_of("regrant-c"), &cs, &int!(0), &regrantSeqs);
            vExh2.concat(&vExh3).concat(&vId200).concat(&vNone).concat(&vEdge).concat(&vOrd).concat(&vBnd).concat(&vRand).concat(&vRegrant)
        }
        /// Demotion.dfy(19,3)
        pub fn WindowSize() -> nat {
            int!(32)
        }
        /// Demotion.dfy(1047,3)
        pub fn ScoreList() -> Sequence<nat> {
            seq![int!(0), int!(1), int!(49), int!(50), int!(51), int!(99), int!(100), int!(101), int!(149), int!(150), int!(151), int!(299), int!(300), int!(301), int!(999), int!(1000)]
        }
    }

    /// Demotion.dfy(21,3)
    #[derive(Clone)]
    pub enum OptNat {
        NoNat {},
        SomeNat {
            v: nat
        }
    }

    impl OptNat {
        /// Gets the field v for all enum members which have it
        pub fn v(&self) -> &nat {
            match self {
                OptNat::NoNat{} => panic!("field does not exist on this variant"),
                OptNat::SomeNat{v, } => v,
            }
        }
    }

    impl Debug
        for OptNat {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for OptNat {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                OptNat::NoNat{} => {
                    write!(_formatter, "Demotion.OptNat.NoNat")?;
                    Ok(())
                },
                OptNat::SomeNat{v, } => {
                    write!(_formatter, "Demotion.OptNat.SomeNat(")?;
                    DafnyPrint::fmt_print(v, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for OptNat {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (OptNat::NoNat{}, OptNat::NoNat{}) => {
                    true
                },
                (OptNat::SomeNat{v, }, OptNat::SomeNat{v: _2_v, }) => {
                    v == _2_v
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for OptNat {}

    impl Hash
        for OptNat {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                OptNat::NoNat{} => {
                    
                },
                OptNat::SomeNat{v, } => {
                    Hash::hash(v, _state)
                },
            }
        }
    }

    impl AsRef<OptNat>
        for OptNat {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Demotion.dfy(23,3)
    #[derive(Clone)]
    pub enum Config {
        Config {
            demoteBelow: nat,
            after: nat,
            hardBelow: Arc<OptNat>,
            identifyMinScore: nat
        }
    }

    impl Config {
        /// Returns a borrow of the field demoteBelow
        pub fn demoteBelow(&self) -> &nat {
            match self {
                Config::Config{demoteBelow, after, hardBelow, identifyMinScore, } => demoteBelow,
            }
        }
        /// Returns a borrow of the field after
        pub fn after(&self) -> &nat {
            match self {
                Config::Config{demoteBelow, after, hardBelow, identifyMinScore, } => after,
            }
        }
        /// Returns a borrow of the field hardBelow
        pub fn hardBelow(&self) -> &Arc<OptNat> {
            match self {
                Config::Config{demoteBelow, after, hardBelow, identifyMinScore, } => hardBelow,
            }
        }
        /// Returns a borrow of the field identifyMinScore
        pub fn identifyMinScore(&self) -> &nat {
            match self {
                Config::Config{demoteBelow, after, hardBelow, identifyMinScore, } => identifyMinScore,
            }
        }
    }

    impl Debug
        for Config {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Config {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Config::Config{demoteBelow, after, hardBelow, identifyMinScore, } => {
                    write!(_formatter, "Demotion.Config.Config(")?;
                    DafnyPrint::fmt_print(demoteBelow, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(after, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(hardBelow, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(identifyMinScore, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for Config {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Config::Config{demoteBelow, after, hardBelow, identifyMinScore, }, Config::Config{demoteBelow: _2_demoteBelow, after: _2_after, hardBelow: _2_hardBelow, identifyMinScore: _2_identifyMinScore, }) => {
                    demoteBelow == _2_demoteBelow && after == _2_after && hardBelow == _2_hardBelow && identifyMinScore == _2_identifyMinScore
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Config {}

    impl Hash
        for Config {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Config::Config{demoteBelow, after, hardBelow, identifyMinScore, } => {
                    Hash::hash(demoteBelow, _state);
                    Hash::hash(after, _state);
                    Hash::hash(hardBelow, _state);
                    Hash::hash(identifyMinScore, _state)
                },
            }
        }
    }

    impl AsRef<Config>
        for Config {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Demotion.dfy(38,3)
    #[derive(Clone)]
    pub enum St {
        None {},
        Identified {},
        Demoted {}
    }

    impl St {}

    impl Debug
        for St {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for St {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                St::None{} => {
                    write!(_formatter, "Demotion.St.None")?;
                    Ok(())
                },
                St::Identified{} => {
                    write!(_formatter, "Demotion.St.Identified")?;
                    Ok(())
                },
                St::Demoted{} => {
                    write!(_formatter, "Demotion.St.Demoted")?;
                    Ok(())
                },
            }
        }
    }

    impl St {
        /// Enumerates all possible values of St
        pub fn _AllSingletonConstructors() -> SequenceIter<Arc<St>> {
            seq![Arc::new(St::None {}), Arc::new(St::Identified {}), Arc::new(St::Demoted {})].iter()
        }
    }

    impl PartialEq
        for St {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (St::None{}, St::None{}) => {
                    true
                },
                (St::Identified{}, St::Identified{}) => {
                    true
                },
                (St::Demoted{}, St::Demoted{}) => {
                    true
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for St {}

    impl Hash
        for St {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                St::None{} => {
                    
                },
                St::Identified{} => {
                    
                },
                St::Demoted{} => {
                    
                },
            }
        }
    }

    impl AsRef<St>
        for St {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Demotion.dfy(40,3)
    #[derive(Clone)]
    pub enum Outcome {
        Good {},
        Bad {},
        Neutral {}
    }

    impl Outcome {}

    impl Debug
        for Outcome {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Outcome {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Outcome::Good{} => {
                    write!(_formatter, "Demotion.Outcome.Good")?;
                    Ok(())
                },
                Outcome::Bad{} => {
                    write!(_formatter, "Demotion.Outcome.Bad")?;
                    Ok(())
                },
                Outcome::Neutral{} => {
                    write!(_formatter, "Demotion.Outcome.Neutral")?;
                    Ok(())
                },
            }
        }
    }

    impl Outcome {
        /// Enumerates all possible values of Outcome
        pub fn _AllSingletonConstructors() -> SequenceIter<Arc<Outcome>> {
            seq![Arc::new(Outcome::Good {}), Arc::new(Outcome::Bad {}), Arc::new(Outcome::Neutral {})].iter()
        }
    }

    impl PartialEq
        for Outcome {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Outcome::Good{}, Outcome::Good{}) => {
                    true
                },
                (Outcome::Bad{}, Outcome::Bad{}) => {
                    true
                },
                (Outcome::Neutral{}, Outcome::Neutral{}) => {
                    true
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Outcome {}

    impl Hash
        for Outcome {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Outcome::Good{} => {
                    
                },
                Outcome::Bad{} => {
                    
                },
                Outcome::Neutral{} => {
                    
                },
            }
        }
    }

    impl AsRef<Outcome>
        for Outcome {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Demotion.dfy(42,3)
    #[derive(Clone)]
    pub enum Rec {
        Rec {
            turn: nat,
            out: Arc<Outcome>
        }
    }

    impl Rec {
        /// Returns a borrow of the field turn
        pub fn turn(&self) -> &nat {
            match self {
                Rec::Rec{turn, out, } => turn,
            }
        }
        /// Returns a borrow of the field out
        pub fn out(&self) -> &Arc<Outcome> {
            match self {
                Rec::Rec{turn, out, } => out,
            }
        }
    }

    impl Debug
        for Rec {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Rec {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Rec::Rec{turn, out, } => {
                    write!(_formatter, "Demotion.Rec.Rec(")?;
                    DafnyPrint::fmt_print(turn, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(out, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for Rec {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Rec::Rec{turn, out, }, Rec::Rec{turn: _2_turn, out: _2_out, }) => {
                    turn == _2_turn && out == _2_out
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Rec {}

    impl Hash
        for Rec {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Rec::Rec{turn, out, } => {
                    Hash::hash(turn, _state);
                    Hash::hash(out, _state)
                },
            }
        }
    }

    impl AsRef<Rec>
        for Rec {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Demotion.dfy(44,3)
    #[derive(Clone)]
    pub enum Slot {
        Slot {
            state: Arc<St>,
            hist: Sequence<Arc<Rec>>,
            nextTurn: nat
        }
    }

    impl Slot {
        /// Returns a borrow of the field state
        pub fn state(&self) -> &Arc<St> {
            match self {
                Slot::Slot{state, hist, nextTurn, } => state,
            }
        }
        /// Returns a borrow of the field hist
        pub fn hist(&self) -> &Sequence<Arc<Rec>> {
            match self {
                Slot::Slot{state, hist, nextTurn, } => hist,
            }
        }
        /// Returns a borrow of the field nextTurn
        pub fn nextTurn(&self) -> &nat {
            match self {
                Slot::Slot{state, hist, nextTurn, } => nextTurn,
            }
        }
    }

    impl Debug
        for Slot {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Slot {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Slot::Slot{state, hist, nextTurn, } => {
                    write!(_formatter, "Demotion.Slot.Slot(")?;
                    DafnyPrint::fmt_print(state, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(hist, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(nextTurn, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for Slot {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Slot::Slot{state, hist, nextTurn, }, Slot::Slot{state: _2_state, hist: _2_hist, nextTurn: _2_nextTurn, }) => {
                    state == _2_state && hist == _2_hist && nextTurn == _2_nextTurn
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Slot {}

    impl Hash
        for Slot {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Slot::Slot{state, hist, nextTurn, } => {
                    Hash::hash(state, _state);
                    Hash::hash(hist, _state);
                    Hash::hash(nextTurn, _state)
                },
            }
        }
    }

    impl AsRef<Slot>
        for Slot {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Demotion.dfy(46,3)
    #[derive(Clone)]
    pub enum Profile {
        Attested {},
        UnknownBaseline {}
    }

    impl Profile {}

    impl Debug
        for Profile {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Profile {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Profile::Attested{} => {
                    write!(_formatter, "Demotion.Profile.Attested")?;
                    Ok(())
                },
                Profile::UnknownBaseline{} => {
                    write!(_formatter, "Demotion.Profile.UnknownBaseline")?;
                    Ok(())
                },
            }
        }
    }

    impl Profile {
        /// Enumerates all possible values of Profile
        pub fn _AllSingletonConstructors() -> SequenceIter<Arc<Profile>> {
            seq![Arc::new(Profile::Attested {}), Arc::new(Profile::UnknownBaseline {})].iter()
        }
    }

    impl PartialEq
        for Profile {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Profile::Attested{}, Profile::Attested{}) => {
                    true
                },
                (Profile::UnknownBaseline{}, Profile::UnknownBaseline{}) => {
                    true
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Profile {}

    impl Hash
        for Profile {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Profile::Attested{} => {
                    
                },
                Profile::UnknownBaseline{} => {
                    
                },
            }
        }
    }

    impl AsRef<Profile>
        for Profile {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Demotion.dfy(48,3)
    #[derive(Clone)]
    pub enum Ev {
        Identify {
            score: Arc<OptNat>
        },
        Turn {
            score: Arc<OptNat>,
            mixed: bool
        },
        Check {
            turn: nat,
            score: Arc<OptNat>,
            mixed: bool
        },
        /// the account's grant changed: what was heard under the old one counts no longer, the state stays
        Regrant {}
    }

    impl Ev {
        /// Gets the field score for all enum members which have it
        pub fn score(&self) -> &Arc<OptNat> {
            match self {
                Ev::Identify{score, } => score,
                Ev::Turn{score, mixed, } => score,
                Ev::Check{turn, score, mixed, } => score,
                Ev::Regrant{} => panic!("field does not exist on this variant"),
            }
        }
        /// Gets the field mixed for all enum members which have it
        pub fn mixed(&self) -> &bool {
            match self {
                Ev::Identify{score, } => panic!("field does not exist on this variant"),
                Ev::Turn{score, mixed, } => mixed,
                Ev::Check{turn, score, mixed, } => mixed,
                Ev::Regrant{} => panic!("field does not exist on this variant"),
            }
        }
        /// Gets the field turn for all enum members which have it
        pub fn turn(&self) -> &nat {
            match self {
                Ev::Identify{score, } => panic!("field does not exist on this variant"),
                Ev::Turn{score, mixed, } => panic!("field does not exist on this variant"),
                Ev::Check{turn, score, mixed, } => turn,
                Ev::Regrant{} => panic!("field does not exist on this variant"),
            }
        }
    }

    impl Debug
        for Ev {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Ev {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Ev::Identify{score, } => {
                    write!(_formatter, "Demotion.Ev.Identify(")?;
                    DafnyPrint::fmt_print(score, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
                Ev::Turn{score, mixed, } => {
                    write!(_formatter, "Demotion.Ev.Turn(")?;
                    DafnyPrint::fmt_print(score, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(mixed, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
                Ev::Check{turn, score, mixed, } => {
                    write!(_formatter, "Demotion.Ev.Check(")?;
                    DafnyPrint::fmt_print(turn, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(score, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(mixed, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
                Ev::Regrant{} => {
                    write!(_formatter, "Demotion.Ev.Regrant")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for Ev {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Ev::Identify{score, }, Ev::Identify{score: _2_score, }) => {
                    score == _2_score
                },
                (Ev::Turn{score, mixed, }, Ev::Turn{score: _2_score, mixed: _2_mixed, }) => {
                    score == _2_score && mixed == _2_mixed
                },
                (Ev::Check{turn, score, mixed, }, Ev::Check{turn: _2_turn, score: _2_score, mixed: _2_mixed, }) => {
                    turn == _2_turn && score == _2_score && mixed == _2_mixed
                },
                (Ev::Regrant{}, Ev::Regrant{}) => {
                    true
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Ev {}

    impl Hash
        for Ev {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Ev::Identify{score, } => {
                    Hash::hash(score, _state)
                },
                Ev::Turn{score, mixed, } => {
                    Hash::hash(score, _state);
                    Hash::hash(mixed, _state)
                },
                Ev::Check{turn, score, mixed, } => {
                    Hash::hash(turn, _state);
                    Hash::hash(score, _state);
                    Hash::hash(mixed, _state)
                },
                Ev::Regrant{} => {
                    
                },
            }
        }
    }

    impl AsRef<Ev>
        for Ev {
        fn as_ref(&self) -> &Self {
            self
        }
    }
}
/// Gateway.dfy(12,1)
pub mod Gateway {
    pub use ::std::sync::Arc;
    pub use crate::Caps::Profile;
    pub use ::dafny_runtime::Set;
    pub use crate::Caps::Cap;
    pub use crate::Gateway::Grant::AllButHighHarm;
    pub use crate::Gateway::Grant::AllGrant;
    pub use crate::Policy::Option::Some;
    pub use crate::Policy::Limit;
    pub use crate::Policy::Limit::NoLimit;
    pub use crate::Policy::Limit::LimitTeen;
    pub use crate::Caps::DevProfile;
    pub use ::dafny_runtime::set;
    pub use crate::Policy::Access;
    pub use crate::Gateway::Speaker::Listed;
    pub use crate::Policy::Basis;
    pub use crate::Policy::Option;
    pub use ::dafny_runtime::Sequence;
    pub use ::dafny_runtime::DafnyChar;
    pub use crate::Policy::Mode;
    pub use crate::Policy::Decision;
    pub use ::std::fmt::Debug;
    pub use ::std::fmt::Formatter;
    pub use ::std::fmt::Result;
    pub use ::dafny_runtime::DafnyPrint;
    pub use ::std::cmp::PartialEq;
    pub use ::std::cmp::Eq;
    pub use ::std::hash::Hash;
    pub use ::std::hash::Hasher;
    pub use ::std::convert::AsRef;
    pub use ::dafny_runtime::SequenceIter;
    pub use ::dafny_runtime::seq;

    pub struct _default {}

    impl _default {
        /// Gateway.dfy(19,3)
        pub fn GrantCaps(g: &Arc<Grant>, ceiling: &Arc<Profile>) -> Set<Arc<Cap>> {
            let mut _source0: Arc<Grant> = g.clone();
            if matches!((&_source0).as_ref(), AllButHighHarm{ .. }) {
                crate::Caps::_default::ProfileCaps(ceiling).subtract(&crate::Caps::_default::HighHarm())
            } else {
                if matches!((&_source0).as_ref(), AllGrant{ .. }) {
                    crate::Caps::_default::ProfileCaps(ceiling)
                } else {
                    let mut ___mcc_h0: Set<Arc<Cap>> = _source0.caps().clone();
                    let mut caps: Set<Arc<Cap>> = ___mcc_h0.clone();
                    crate::Caps::_default::ProfileCaps(ceiling).intersect(&caps)
                }
            }
        }
        /// Gateway.dfy(29,3)
        pub fn EffectiveGrant(gateway: &Arc<Grant>, a: &Arc<Account>) -> Arc<Grant> {
            if matches!(a.caps().as_ref(), Some{ .. }) {
                a.caps().v().clone()
            } else {
                gateway.clone()
            }
        }
        /// Gateway.dfy(33,3)
        pub fn AttestedCaps(gateway: &Arc<Grant>, a: &Arc<Account>) -> Set<Arc<Cap>> {
            _default::GrantCaps(&_default::EffectiveGrant(gateway, a), a.ceiling())
        }
        /// Gateway.dfy(47,3)
        pub fn LimitedProfile(ceiling: &Arc<Profile>, lim: &Arc<Limit>) -> Arc<Profile> {
            let mut _source0: Arc<Limit> = lim.clone();
            if matches!((&_source0).as_ref(), NoLimit{ .. }) {
                ceiling.clone()
            } else {
                if matches!((&_source0).as_ref(), LimitTeen{ .. }) {
                    if ceiling.clone() == Arc::new(Profile::Adult {}) {
                        Arc::new(Profile::Teen {})
                    } else {
                        ceiling.clone()
                    }
                } else {
                    if ceiling.clone() == Arc::new(Profile::Guest {}) || ceiling.clone() == Arc::new(Profile::Unknown {}) {
                        ceiling.clone()
                    } else {
                        Arc::new(Profile::Child {})
                    }
                }
            }
        }
        /// Gateway.dfy(54,3)
        pub fn LimitCaps(lim: &Arc<Limit>) -> Set<Arc<Cap>> {
            let mut _source0: Arc<Limit> = lim.clone();
            if matches!((&_source0).as_ref(), NoLimit{ .. }) {
                crate::Caps::_default::All()
            } else {
                if matches!((&_source0).as_ref(), LimitTeen{ .. }) {
                    crate::Caps::_default::ProfileCaps(&Arc::new(Profile::Teen {}))
                } else {
                    crate::Caps::_default::ProfileCaps(&Arc::new(Profile::Unknown {}))
                }
            }
        }
        /// Gateway.dfy(64,3)
        pub fn AttestedDevice(ceiling: &Arc<Profile>, lim: &Arc<Limit>) -> Arc<DevProfile> {
            let mut prof: Arc<Profile> = _default::LimitedProfile(ceiling, lim);
            if prof.clone() == Arc::new(Profile::Child {}) || prof.clone() == Arc::new(Profile::Unknown {}) || lim.clone() == Arc::new(Limit::LimitRestricted {}) {
                Arc::new(DevProfile::ChildDevice {})
            } else {
                Arc::new(DevProfile::Shared {})
            }
        }
        /// Gateway.dfy(70,3)
        pub fn LimitedTurnCaps(gateway: &Arc<Grant>, a: &Arc<Account>, lim: &Arc<Limit>) -> Set<Arc<Cap>> {
            let mut caps: Set<Arc<Cap>> = _default::AttestedCaps(gateway, a).intersect(&_default::LimitCaps(lim));
            if _default::LimitedProfile(a.ceiling(), lim) == Arc::new(Profile::Teen {}) {
                caps.subtract(&set!{Arc::new(Cap::WebEgress {})})
            } else {
                caps.clone()
            }
        }
        /// Gateway.dfy(75,3)
        pub fn TurnCaps(gateway: &Arc<Grant>, a: &Arc<Account>) -> Set<Arc<Cap>> {
            _default::LimitedTurnCaps(gateway, a, &Arc::new(Limit::NoLimit {}))
        }
        /// Gateway.dfy(78,3)
        pub fn ResolveTurn(gateway: &Arc<Grant>, sp: &Arc<Speaker>, hint: bool, lim: &Arc<Limit>) -> Arc<Access> {
            if matches!(sp.as_ref(), Listed{ .. }) && sp.standing().clone() == Arc::new(Standing::IdentifiedSlot {}) {
                let mut prof: Arc<Profile> = _default::LimitedProfile(sp.acct().ceiling(), lim);
                let mut caps: Set<Arc<Cap>> = _default::LimitedTurnCaps(gateway, sp.acct(), lim);
                let mut dev: Arc<DevProfile> = _default::AttestedDevice(sp.acct().ceiling(), lim);
                if hint && prof.clone() == Arc::new(Profile::Unknown {}) {
                    Arc::new(Access::Access {
                            profile: Arc::new(Profile::Unknown {}),
                            caps: caps.intersect(&crate::Caps::_default::ProfileCaps(&Arc::new(Profile::Unknown {}))),
                            dev: Arc::new(DevProfile::ChildDevice {}),
                            basis: Arc::new(Basis::GatewayUnattested {}),
                            person: Arc::new(Option::None::<Sequence<DafnyChar>> {}),
                            loweredAdult: false
                        })
                } else {
                    if hint {
                        Arc::new(Access::Access {
                                profile: Arc::new(Profile::Guest {}),
                                caps: caps.intersect(&crate::Caps::_default::ProfileCaps(&Arc::new(Profile::Guest {}))),
                                dev: dev.clone(),
                                basis: Arc::new(Basis::GuestHintBasis {}),
                                person: Arc::new(Option::None::<Sequence<DafnyChar>> {}),
                                loweredAdult: false
                            })
                    } else {
                        Arc::new(Access::Access {
                                profile: prof.clone(),
                                caps: caps.clone(),
                                dev: dev.clone(),
                                basis: Arc::new(Basis::GatewayAttestation {}),
                                person: Arc::new(Option::Some::<Sequence<DafnyChar>> {
                                            v: sp.acct().person().clone()
                                        }),
                                loweredAdult: lim.clone() == Arc::new(Limit::LimitTeen {}) && sp.acct().ceiling().clone() == Arc::new(Profile::Adult {})
                            })
                    }
                }
            } else {
                Arc::new(Access::Access {
                        profile: Arc::new(Profile::Unknown {}),
                        caps: crate::Caps::_default::ProfileCaps(&Arc::new(Profile::Unknown {})),
                        dev: Arc::new(DevProfile::ChildDevice {}),
                        basis: if matches!(sp.as_ref(), Listed{ .. }) && sp.standing().clone() == Arc::new(Standing::DemotedSlot {}) {
                                Arc::new(Basis::GatewayDemoted {})
                            } else {
                                Arc::new(Basis::GatewayUnattested {})
                            },
                        person: Arc::new(Option::None::<Sequence<DafnyChar>> {}),
                        loweredAdult: false
                    })
            }
        }
        /// Gateway.dfy(94,3)
        pub fn Resolve(gateway: &Arc<Grant>, sp: &Arc<Speaker>) -> Arc<Access> {
            _default::ResolveTurn(gateway, sp, false, &Arc::new(Limit::NoLimit {}))
        }
        /// Gateway.dfy(96,3)
        pub fn DecideGatewayTurn(gateway: &Arc<Grant>, sp: &Arc<Speaker>, mode: &Arc<Mode>, hint: bool, lim: &Arc<Limit>) -> Arc<Decision> {
            let mut a: Arc<Access> = _default::ResolveTurn(gateway, sp, hint, lim);
            Arc::new(Decision::Decision {
                    access: a.clone(),
                    mode: mode.clone(),
                    person: a.person().clone(),
                    contextPrivate: false
                })
        }
        /// Gateway.dfy(102,3)
        pub fn ResolveDecision(gateway: &Arc<Grant>, sp: &Arc<Speaker>) -> Arc<Decision> {
            _default::DecideGatewayTurn(gateway, sp, &Arc::new(Mode::Normal {}), false, &Arc::new(Limit::NoLimit {}))
        }
    }

    /// Gateway.dfy(16,3)
    #[derive(Clone)]
    pub enum Grant {
        AllButHighHarm {},
        AllGrant {},
        Explicit {
            caps: Set<Arc<Cap>>
        }
    }

    impl Grant {
        /// Gets the field caps for all enum members which have it
        pub fn caps(&self) -> &Set<Arc<Cap>> {
            match self {
                Grant::AllButHighHarm{} => panic!("field does not exist on this variant"),
                Grant::AllGrant{} => panic!("field does not exist on this variant"),
                Grant::Explicit{caps, } => caps,
            }
        }
    }

    impl Debug
        for Grant {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Grant {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Grant::AllButHighHarm{} => {
                    write!(_formatter, "Gateway.Grant.AllButHighHarm")?;
                    Ok(())
                },
                Grant::AllGrant{} => {
                    write!(_formatter, "Gateway.Grant.AllGrant")?;
                    Ok(())
                },
                Grant::Explicit{caps, } => {
                    write!(_formatter, "Gateway.Grant.Explicit(")?;
                    DafnyPrint::fmt_print(caps, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for Grant {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Grant::AllButHighHarm{}, Grant::AllButHighHarm{}) => {
                    true
                },
                (Grant::AllGrant{}, Grant::AllGrant{}) => {
                    true
                },
                (Grant::Explicit{caps, }, Grant::Explicit{caps: _2_caps, }) => {
                    caps == _2_caps
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Grant {}

    impl Hash
        for Grant {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Grant::AllButHighHarm{} => {
                    
                },
                Grant::AllGrant{} => {
                    
                },
                Grant::Explicit{caps, } => {
                    Hash::hash(caps, _state)
                },
            }
        }
    }

    impl AsRef<Grant>
        for Grant {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Gateway.dfy(26,3)
    #[derive(Clone)]
    pub enum Account {
        Account {
            person: Sequence<DafnyChar>,
            ceiling: Arc<Profile>,
            caps: Arc<Option<Arc<Grant>>>
        }
    }

    impl Account {
        /// Returns a borrow of the field person
        pub fn person(&self) -> &Sequence<DafnyChar> {
            match self {
                Account::Account{person, ceiling, caps, } => person,
            }
        }
        /// Returns a borrow of the field ceiling
        pub fn ceiling(&self) -> &Arc<Profile> {
            match self {
                Account::Account{person, ceiling, caps, } => ceiling,
            }
        }
        /// Returns a borrow of the field caps
        pub fn caps(&self) -> &Arc<Option<Arc<Grant>>> {
            match self {
                Account::Account{person, ceiling, caps, } => caps,
            }
        }
    }

    impl Debug
        for Account {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Account {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Account::Account{person, ceiling, caps, } => {
                    write!(_formatter, "Gateway.Account.Account(")?;
                    DafnyPrint::fmt_print(person, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(ceiling, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(caps, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for Account {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Account::Account{person, ceiling, caps, }, Account::Account{person: _2_person, ceiling: _2_ceiling, caps: _2_caps, }) => {
                    person == _2_person && ceiling == _2_ceiling && caps == _2_caps
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Account {}

    impl Hash
        for Account {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Account::Account{person, ceiling, caps, } => {
                    Hash::hash(person, _state);
                    Hash::hash(ceiling, _state);
                    Hash::hash(caps, _state)
                },
            }
        }
    }

    impl AsRef<Account>
        for Account {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Gateway.dfy(37,3)
    #[derive(Clone)]
    pub enum Standing {
        NoSlot {},
        IdentifiedSlot {},
        DemotedSlot {}
    }

    impl Standing {}

    impl Debug
        for Standing {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Standing {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Standing::NoSlot{} => {
                    write!(_formatter, "Gateway.Standing.NoSlot")?;
                    Ok(())
                },
                Standing::IdentifiedSlot{} => {
                    write!(_formatter, "Gateway.Standing.IdentifiedSlot")?;
                    Ok(())
                },
                Standing::DemotedSlot{} => {
                    write!(_formatter, "Gateway.Standing.DemotedSlot")?;
                    Ok(())
                },
            }
        }
    }

    impl Standing {
        /// Enumerates all possible values of Standing
        pub fn _AllSingletonConstructors() -> SequenceIter<Arc<Standing>> {
            seq![Arc::new(Standing::NoSlot {}), Arc::new(Standing::IdentifiedSlot {}), Arc::new(Standing::DemotedSlot {})].iter()
        }
    }

    impl PartialEq
        for Standing {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Standing::NoSlot{}, Standing::NoSlot{}) => {
                    true
                },
                (Standing::IdentifiedSlot{}, Standing::IdentifiedSlot{}) => {
                    true
                },
                (Standing::DemotedSlot{}, Standing::DemotedSlot{}) => {
                    true
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Standing {}

    impl Hash
        for Standing {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Standing::NoSlot{} => {
                    
                },
                Standing::IdentifiedSlot{} => {
                    
                },
                Standing::DemotedSlot{} => {
                    
                },
            }
        }
    }

    impl AsRef<Standing>
        for Standing {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Gateway.dfy(43,3)
    #[derive(Clone)]
    pub enum Speaker {
        Unlisted {},
        Listed {
            acct: Arc<Account>,
            standing: Arc<Standing>
        }
    }

    impl Speaker {
        /// Gets the field acct for all enum members which have it
        pub fn acct(&self) -> &Arc<Account> {
            match self {
                Speaker::Unlisted{} => panic!("field does not exist on this variant"),
                Speaker::Listed{acct, standing, } => acct,
            }
        }
        /// Gets the field standing for all enum members which have it
        pub fn standing(&self) -> &Arc<Standing> {
            match self {
                Speaker::Unlisted{} => panic!("field does not exist on this variant"),
                Speaker::Listed{acct, standing, } => standing,
            }
        }
    }

    impl Debug
        for Speaker {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Speaker {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Speaker::Unlisted{} => {
                    write!(_formatter, "Gateway.Speaker.Unlisted")?;
                    Ok(())
                },
                Speaker::Listed{acct, standing, } => {
                    write!(_formatter, "Gateway.Speaker.Listed(")?;
                    DafnyPrint::fmt_print(acct, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(standing, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for Speaker {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Speaker::Unlisted{}, Speaker::Unlisted{}) => {
                    true
                },
                (Speaker::Listed{acct, standing, }, Speaker::Listed{acct: _2_acct, standing: _2_standing, }) => {
                    acct == _2_acct && standing == _2_standing
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Speaker {}

    impl Hash
        for Speaker {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Speaker::Unlisted{} => {
                    
                },
                Speaker::Listed{acct, standing, } => {
                    Hash::hash(acct, _state);
                    Hash::hash(standing, _state)
                },
            }
        }
    }

    impl AsRef<Speaker>
        for Speaker {
        fn as_ref(&self) -> &Self {
            self
        }
    }
}
/// Json.dfy(4,1)
pub mod Json {
    pub use ::dafny_runtime::_System::nat;
    pub use ::dafny_runtime::DafnyChar;
    pub use ::dafny_runtime::NumCast;
    pub use ::dafny_runtime::int;
    pub use ::std::primitive::char;
    pub use ::dafny_runtime::Sequence;
    pub use ::dafny_runtime::seq;
    pub use ::dafny_runtime::euclidian_modulo;
    pub use ::dafny_runtime::DafnyInt;
    pub use ::dafny_runtime::euclidian_division;
    pub use ::dafny_runtime::string_of;
    pub use ::dafny_runtime::integer_range;
    pub use ::std::sync::Arc;
    pub use ::std::marker::Sync;
    pub use ::std::marker::Send;
    pub use ::dafny_runtime::Zero;

    pub struct _default {}

    impl _default {
        /// Json.dfy(5,3)
        pub fn Digit(d: &nat) -> DafnyChar {
            DafnyChar(char::from_u32(<u32 as NumCast>::from(int!(DafnyChar(char::from_u32(48).unwrap()).0) + d.clone()).unwrap()).unwrap())
        }
        /// Json.dfy(8,3)
        pub fn NatToString(n: &nat) -> Sequence<DafnyChar> {
            let mut _accumulator: Sequence<DafnyChar> = seq![] as Sequence<DafnyChar>;
            let mut _r0 = n.clone();
            'TAIL_CALL_START: loop {
                let n = _r0;
                if n.clone() < int!(10) {
                    return seq![_default::Digit(&n)].concat(&_accumulator);
                } else {
                    _accumulator = seq![_default::Digit(&euclidian_modulo(n.clone(), int!(10)))].concat(&_accumulator);
                    let mut _in0: DafnyInt = euclidian_division(n.clone(), int!(10));
                    _r0 = _in0.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// Json.dfy(14,3)
        pub fn IntToString(i: &DafnyInt) -> Sequence<DafnyChar> {
            if i.clone() < int!(0) {
                string_of("-").concat(&_default::NatToString(&(int!(0) - i.clone())))
            } else {
                _default::NatToString(i)
            }
        }
        /// Json.dfy(19,3)
        pub fn PlainChar(c: &DafnyChar) -> bool {
            c.clone() != DafnyChar(char::from_u32(34).unwrap()) && c.clone() != DafnyChar(char::from_u32(92).unwrap()) && (DafnyChar(char::from_u32(32).unwrap()) <= c.clone() && c.clone() <= DafnyChar(char::from_u32(126).unwrap()))
        }
        /// Json.dfy(20,3)
        pub fn Plain(s: &Sequence<DafnyChar>) -> bool {
            integer_range(int!(0), s.cardinality()).all(({
                    let mut s = s.clone();
                    Arc::new(move |__forall_var_0: DafnyInt| -> bool{
            let mut i: DafnyInt = __forall_var_0.clone();
            !(int!(0) <= i.clone() && i.clone() < s.cardinality()) || _default::PlainChar(&s.get(&i))
        }) as Arc<dyn ::std::ops::Fn(_) -> _ + Sync + Send>
                }).as_ref())
        }
        /// Json.dfy(24,3)
        pub fn EscapeChar(c: &DafnyChar) -> Sequence<DafnyChar> {
            if c.clone() == DafnyChar(char::from_u32(34).unwrap()) {
                string_of("\\\"")
            } else {
                if c.clone() == DafnyChar(char::from_u32(92).unwrap()) {
                    string_of("\\\\")
                } else {
                    if _default::PlainChar(c) {
                        seq![c.clone()]
                    } else {
                        string_of("?")
                    }
                }
            }
        }
        /// Json.dfy(28,3)
        pub fn Escape(s: &Sequence<DafnyChar>) -> Sequence<DafnyChar> {
            let mut _accumulator: Sequence<DafnyChar> = seq![] as Sequence<DafnyChar>;
            let mut _r0 = s.clone();
            'TAIL_CALL_START: loop {
                let s = _r0;
                if s.cardinality() == int!(0) {
                    return _accumulator.concat(&string_of(""));
                } else {
                    _accumulator = _accumulator.concat(&_default::EscapeChar(&s.get(&int!(0))));
                    let mut _in0: Sequence<DafnyChar> = s.drop(&int!(1));
                    _r0 = _in0.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// Json.dfy(32,3)
        pub fn Quote(s: &Sequence<DafnyChar>) -> Sequence<DafnyChar> {
            string_of("\"").concat(&_default::Escape(s)).concat(&string_of("\""))
        }
        /// Json.dfy(35,3)
        pub fn Id(prefix: &Sequence<DafnyChar>, n: &nat) -> Sequence<DafnyChar> {
            prefix.concat(&_default::NatToString(n))
        }
        /// Json.dfy(37,3)
        pub fn Bool(b: bool) -> Sequence<DafnyChar> {
            if b {
                string_of("true")
            } else {
                string_of("false")
            }
        }
        /// Json.dfy(39,3)
        pub fn Join(parts: &Sequence<Sequence<DafnyChar>>, sep: &Sequence<DafnyChar>) -> Sequence<DafnyChar> {
            let mut _accumulator: Sequence<DafnyChar> = seq![] as Sequence<DafnyChar>;
            let mut _r0 = parts.clone();
            let mut _r1 = sep.clone();
            'TAIL_CALL_START: loop {
                let parts = _r0;
                let sep = _r1;
                if parts.cardinality() == int!(0) {
                    return _accumulator.concat(&string_of(""));
                } else {
                    if parts.cardinality() == int!(1) {
                        return _accumulator.concat(&parts.get(&int!(0)));
                    } else {
                        _accumulator = _accumulator.concat(&parts.get(&int!(0)).concat(&sep));
                        let mut _in0: Sequence<Sequence<DafnyChar>> = parts.drop(&int!(1));
                        let mut _in1: Sequence<DafnyChar> = sep.clone();
                        _r0 = _in0.clone();
                        _r1 = _in1.clone();
                        continue 'TAIL_CALL_START;
                    }
                }
            }
        }
        /// Json.dfy(47,3)
        pub fn Arr(items: &Sequence<Sequence<DafnyChar>>) -> Sequence<DafnyChar> {
            string_of("[").concat(&_default::Join(items, &string_of(","))).concat(&string_of("]"))
        }
        /// Json.dfy(50,3)
        pub fn Field(key: &Sequence<DafnyChar>, value: &Sequence<DafnyChar>) -> Sequence<DafnyChar> {
            _default::Quote(key).concat(&string_of(":")).concat(value)
        }
        /// Json.dfy(52,3)
        pub fn Obj(fields: &Sequence<Sequence<DafnyChar>>) -> Sequence<DafnyChar> {
            string_of("{").concat(&_default::Join(fields, &string_of(","))).concat(&string_of("}"))
        }
        /// Json.dfy(54,3)
        pub fn QuoteAll(items: &Sequence<Sequence<DafnyChar>>) -> Sequence<Sequence<DafnyChar>> {
            {
                let _initializer = {
                        let items: Sequence<Sequence<DafnyChar>> = items.clone();
                        {
                            let mut items = items.clone();
                            Arc::new(move |i: &DafnyInt| -> Sequence<DafnyChar>{
            _default::Quote(&items.get(i))
        }) as Arc<dyn ::std::ops::Fn(&_) -> _ + Sync + Send>
                        }
                    };
                integer_range(Zero::zero(), items.cardinality()).map(move |i| _initializer(&i)).collect::<Sequence<_>>()
            }
        }
        /// Json.dfy(57,3)
        pub fn Null() -> Sequence<DafnyChar> {
            string_of("null")
        }
    }
}
/// Policy.dfy(17,1)
pub mod Policy {
    pub use ::dafny_runtime::DafnyChar;
    pub use ::std::primitive::char;
    pub use ::dafny_runtime::NumCast;
    pub use ::dafny_runtime::int;
    pub use ::dafny_runtime::Sequence;
    pub use ::std::sync::Arc;
    pub use ::dafny_runtime::DafnyInt;
    pub use ::std::marker::Sync;
    pub use ::std::marker::Send;
    pub use ::dafny_runtime::integer_range;
    pub use ::dafny_runtime::Zero;
    pub use crate::Caps::Profile;
    pub use ::dafny_runtime::string_of;
    pub use crate::Policy::Basis::DeviceBasis;
    pub use crate::Policy::Basis::GuestHintBasis;
    pub use crate::Policy::Basis::GatewayAttestation;
    pub use crate::Policy::Basis::GatewayDemoted;
    pub use crate::Caps::DevProfile;
    pub use crate::Caps::Profile::Adult;
    pub use crate::Caps::Profile::Teen;
    pub use crate::Caps::Profile::Household;
    pub use crate::Caps::Profile::Guest;
    pub use crate::Caps::Profile::Child;
    pub use crate::Policy::Option::None;
    pub use crate::Policy::Option::Some;
    pub use ::dafny_runtime::Set;
    pub use crate::Caps::Cap;
    pub use ::dafny_runtime::set;
    pub use crate::Policy::Mode::Normal;
    pub use crate::Policy::Mode::Private;
    pub use ::dafny_runtime::seq;
    pub use crate::Policy::Dispatch::UnknownTool;
    pub use crate::Policy::Dispatch::RefusedCaps;
    pub use crate::Policy::Dispatch::RefusedPrivate;
    pub use crate::Policy::Dispatch::RefusedChild;
    pub use crate::Policy::Dispatch::RefusedGame;
    pub use crate::Policy::Dispatch::RefusedListening;
    pub use crate::Policy::Dispatch::RefusedWithdrawn;
    pub use ::dafny_runtime::DafnyType;
    pub use ::std::fmt::Debug;
    pub use ::std::fmt::Formatter;
    pub use ::std::fmt::Result;
    pub use ::dafny_runtime::DafnyPrint;
    pub use ::std::cmp::Eq;
    pub use ::std::hash::Hash;
    pub use ::std::cmp::PartialEq;
    pub use ::std::hash::Hasher;
    pub use ::std::convert::AsRef;
    pub use ::dafny_runtime::SequenceIter;

    pub struct _default {}

    impl _default {
        /// Policy.dfy(24,3)
        pub fn IsSpace(c: &DafnyChar) -> bool {
            c.clone() == DafnyChar(char::from_u32(32).unwrap()) || c.clone() == DafnyChar(char::from_u32(9).unwrap()) || c.clone() == DafnyChar(char::from_u32(10).unwrap()) || c.clone() == DafnyChar(char::from_u32(13).unwrap()) || c.clone() == DafnyChar(char::from_u32(<u32 as NumCast>::from(int!(11)).unwrap()).unwrap()) || c.clone() == DafnyChar(char::from_u32(<u32 as NumCast>::from(int!(12)).unwrap()).unwrap())
        }
        /// Policy.dfy(26,3)
        pub fn TrimLeft(s: &Sequence<DafnyChar>) -> Sequence<DafnyChar> {
            let mut _r0 = s.clone();
            'TAIL_CALL_START: loop {
                let s = _r0;
                if int!(0) < s.cardinality() && _default::IsSpace(&s.get(&int!(0))) {
                    let mut _in0: Sequence<DafnyChar> = s.drop(&int!(1));
                    _r0 = _in0.clone();
                    continue 'TAIL_CALL_START;
                } else {
                    return s.clone();
                }
            }
        }
        /// Policy.dfy(30,3)
        pub fn TrimRight(s: &Sequence<DafnyChar>) -> Sequence<DafnyChar> {
            let mut _r0 = s.clone();
            'TAIL_CALL_START: loop {
                let s = _r0;
                if int!(0) < s.cardinality() && _default::IsSpace(&s.get(&(s.cardinality() - int!(1)))) {
                    let mut _in0: Sequence<DafnyChar> = s.take(&(s.cardinality() - int!(1)));
                    _r0 = _in0.clone();
                    continue 'TAIL_CALL_START;
                } else {
                    return s.clone();
                }
            }
        }
        /// Policy.dfy(34,3)
        pub fn LowerChar(c: &DafnyChar) -> DafnyChar {
            if DafnyChar(char::from_u32(65).unwrap()) <= c.clone() && c.clone() <= DafnyChar(char::from_u32(90).unwrap()) {
                DafnyChar(char::from_u32(<u32 as NumCast>::from(int!(c.clone().0) + int!(32)).unwrap()).unwrap())
            } else {
                c.clone()
            }
        }
        /// Policy.dfy(36,3)
        pub fn Lower(s: &Sequence<DafnyChar>) -> Sequence<DafnyChar> {
            {
                let _initializer = {
                        let s: Sequence<DafnyChar> = s.clone();
                        {
                            let mut s = s.clone();
                            Arc::new(move |i: &DafnyInt| -> DafnyChar{
            _default::LowerChar(&s.get(i))
        }) as Arc<dyn ::std::ops::Fn(&_) -> _ + Sync + Send>
                        }
                    };
                integer_range(Zero::zero(), s.cardinality()).map(move |i| _initializer(&i)).collect::<Sequence<_>>()
            }
        }
        /// Policy.dfy(39,3)
        pub fn ParseProfile(name: &Sequence<DafnyChar>) -> Arc<Profile> {
            let mut key: Sequence<DafnyChar> = _default::Lower(&_default::TrimRight(&_default::TrimLeft(name)));
            if key.clone() == string_of("adult") {
                Arc::new(Profile::Adult {})
            } else {
                if key.clone() == string_of("teen") {
                    Arc::new(Profile::Teen {})
                } else {
                    if key.clone() == string_of("household") {
                        Arc::new(Profile::Household {})
                    } else {
                        if key.clone() == string_of("guest") {
                            Arc::new(Profile::Guest {})
                        } else {
                            if key.clone() == string_of("child") {
                                Arc::new(Profile::Child {})
                            } else {
                                Arc::new(Profile::Unknown {})
                            }
                        }
                    }
                }
            }
        }
        /// Policy.dfy(63,3)
        pub fn BasisName(b: &Arc<Basis>) -> Sequence<DafnyChar> {
            let mut _source0: Arc<Basis> = b.clone();
            if matches!((&_source0).as_ref(), DeviceBasis{ .. }) {
                string_of("device")
            } else {
                if matches!((&_source0).as_ref(), GuestHintBasis{ .. }) {
                    string_of("guest_hint")
                } else {
                    if matches!((&_source0).as_ref(), GatewayAttestation{ .. }) {
                        string_of("gateway_attestation")
                    } else {
                        if matches!((&_source0).as_ref(), GatewayDemoted{ .. }) {
                            string_of("gateway_demoted")
                        } else {
                            string_of("gateway_unattested")
                        }
                    }
                }
            }
        }
        /// Policy.dfy(77,3)
        pub fn DevProfileFor(p: &Arc<Profile>, hasUser: bool) -> Arc<DevProfile> {
            let mut _source0: Arc<Profile> = p.clone();
            if matches!((&_source0).as_ref(), Adult{ .. }) {
                Arc::new(DevProfile::Personal {})
            } else {
                if matches!((&_source0).as_ref(), Teen{ .. }) {
                    if hasUser {
                        Arc::new(DevProfile::Personal {})
                    } else {
                        Arc::new(DevProfile::Shared {})
                    }
                } else {
                    if matches!((&_source0).as_ref(), Household{ .. }) {
                        Arc::new(DevProfile::Shared {})
                    } else {
                        if matches!((&_source0).as_ref(), Guest{ .. }) {
                            Arc::new(DevProfile::Shared {})
                        } else {
                            if matches!((&_source0).as_ref(), Child{ .. }) {
                                Arc::new(DevProfile::ChildDevice {})
                            } else {
                                Arc::new(DevProfile::ChildDevice {})
                            }
                        }
                    }
                }
            }
        }
        /// Policy.dfy(88,3)
        pub fn AccessForTurn(ceiling: &Sequence<DafnyChar>, user: &Arc<Option<Sequence<DafnyChar>>>, guestHint: bool) -> Arc<Access> {
            let mut ceilingProfile: Arc<Profile> = _default::ParseProfile(ceiling);
            let mut prof: Arc<Profile> = if ceilingProfile.clone() == Arc::new(Profile::Adult {}) && matches!(user.as_ref(), None{ .. }) {
                    Arc::new(Profile::Household {})
                } else {
                    ceilingProfile.clone()
                };
            let mut dp: Arc<DevProfile> = _default::DevProfileFor(&prof, matches!(user.as_ref(), Some{ .. }));
            let mut person: Arc<Option<Sequence<DafnyChar>>> = if prof.clone() == Arc::new(Profile::Adult {}) || prof.clone() == Arc::new(Profile::Teen {}) || prof.clone() == Arc::new(Profile::Child {}) {
                    user.clone()
                } else {
                    Arc::new(Option::None::<Sequence<DafnyChar>> {})
                };
            let mut ceilingCaps: Set<Arc<Cap>> = if ceilingProfile.clone() == Arc::new(Profile::Teen {}) {
                    crate::Caps::_default::ProfileCaps(&ceilingProfile).subtract(&set!{Arc::new(Cap::WebEgress {})})
                } else {
                    crate::Caps::_default::ProfileCaps(&ceilingProfile)
                };
            let mut baseCaps: Set<Arc<Cap>> = if prof.clone() == Arc::new(Profile::Teen {}) {
                    crate::Caps::_default::ProfileCaps(&prof).subtract(&set!{Arc::new(Cap::WebEgress {})})
                } else {
                    crate::Caps::_default::ProfileCaps(&prof)
                };
            if dp.clone() == Arc::new(DevProfile::Shared {}) && matches!((&person).as_ref(), None{ .. }) {
                Arc::new(Access::Access {
                        profile: Arc::new(Profile::Guest {}),
                        caps: ceilingCaps.intersect(&crate::Caps::_default::ProfileCaps(&Arc::new(Profile::Guest {}))),
                        dev: dp.clone(),
                        basis: if guestHint {
                                Arc::new(Basis::GuestHintBasis {})
                            } else {
                                Arc::new(Basis::DeviceBasis {})
                            },
                        person: Arc::new(Option::None::<Sequence<DafnyChar>> {}),
                        loweredAdult: false
                    })
            } else {
                if guestHint {
                    Arc::new(Access::Access {
                            profile: Arc::new(Profile::Guest {}),
                            caps: baseCaps.intersect(&crate::Caps::_default::ProfileCaps(&Arc::new(Profile::Guest {}))),
                            dev: dp.clone(),
                            basis: Arc::new(Basis::GuestHintBasis {}),
                            person: Arc::new(Option::None::<Sequence<DafnyChar>> {}),
                            loweredAdult: false
                        })
                } else {
                    Arc::new(Access::Access {
                            profile: prof.clone(),
                            caps: baseCaps.clone(),
                            dev: dp.clone(),
                            basis: Arc::new(Basis::DeviceBasis {}),
                            person: person.clone(),
                            loweredAdult: false
                        })
                }
            }
        }
        /// Policy.dfy(103,3)
        pub fn Allows(a: &Arc<Access>, c: &Arc<Cap>) -> bool {
            a.caps().contains(c)
        }
        /// Policy.dfy(107,3)
        pub fn AccessLogsText(a: &Arc<Access>) -> bool {
            a.profile().clone() == Arc::new(Profile::Adult {}) && a.basis().clone() != Arc::new(Basis::GatewayAttestation {})
        }
        /// Policy.dfy(112,3)
        pub fn ModeName(m: &Arc<Mode>) -> Sequence<DafnyChar> {
            let mut _source0: Arc<Mode> = m.clone();
            if matches!((&_source0).as_ref(), Normal{ .. }) {
                string_of("normal")
            } else {
                if matches!((&_source0).as_ref(), Private{ .. }) {
                    string_of("private")
                } else {
                    string_of("off_the_record")
                }
            }
        }
        /// Policy.dfy(123,3)
        pub fn DecideTurn(ceiling: &Sequence<DafnyChar>, user: &Arc<Option<Sequence<DafnyChar>>>, mode: &Arc<Mode>, guestHint: bool) -> Arc<Decision> {
            let mut a: Arc<Access> = _default::AccessForTurn(ceiling, user, guestHint);
            Arc::new(Decision::Decision {
                    access: a.clone(),
                    mode: mode.clone(),
                    person: a.person().clone(),
                    contextPrivate: false
                })
        }
        /// Policy.dfy(132,3)
        pub fn DecideDeviceTurn(ceiling: &Sequence<DafnyChar>, user: &Arc<Option<Sequence<DafnyChar>>>, mode: &Arc<Mode>, guestHint: bool, lim: &Arc<Limit>) -> Arc<Decision> {
            _default::DecideTurn(ceiling, user, mode, guestHint || lim.clone() != Arc::new(Limit::NoLimit {}))
        }
        /// Policy.dfy(136,3)
        pub fn WithPrivateContext(d: &Arc<Decision>) -> Arc<Decision> {
            let mut _dt__update__tmp_h0: Arc<Decision> = d.clone();
            let mut _dt__update_hcontextPrivate_h0: bool = true;
            Arc::new(Decision::Decision {
                    access: _dt__update__tmp_h0.access().clone(),
                    mode: _dt__update__tmp_h0.mode().clone(),
                    person: _dt__update__tmp_h0.person().clone(),
                    contextPrivate: _dt__update_hcontextPrivate_h0
                })
        }
        /// Policy.dfy(139,3)
        pub fn PrivateTurn(d: &Arc<Decision>) -> bool {
            d.mode().clone() != Arc::new(Mode::Normal {})
        }
        /// Policy.dfy(140,3)
        pub fn HoldsPrivate(d: &Arc<Decision>) -> bool {
            _default::PrivateTurn(d) || d.contextPrivate().clone()
        }
        /// Policy.dfy(141,3)
        pub fn NoStore(d: &Arc<Decision>) -> bool {
            d.mode().clone() == Arc::new(Mode::OffTheRecord {})
        }
        /// Policy.dfy(143,3)
        pub fn ChildTurn(d: &Arc<Decision>) -> bool {
            d.access().dev().clone() == Arc::new(DevProfile::ChildDevice {})
        }
        /// Policy.dfy(144,3)
        pub fn GuestTurn(d: &Arc<Decision>) -> bool {
            d.access().profile().clone() == Arc::new(Profile::Guest {}) || matches!(d.person().as_ref(), None{ .. })
        }
        /// Policy.dfy(147,3)
        pub fn HostedAllowed(d: &Arc<Decision>) -> bool {
            !d.contextPrivate().clone() && !_default::GuestTurn(d) && _default::Allows(d.access(), &Arc::new(Cap::HostedModels {}))
        }
        /// Policy.dfy(148,3)
        pub fn LogsText(d: &Arc<Decision>) -> bool {
            _default::AccessLogsText(d.access()) && !_default::HoldsPrivate(d) && !_default::GuestTurn(d)
        }
        /// Policy.dfy(149,3)
        pub fn MayUseHosted(d: &Arc<Decision>, preferHosted: bool) -> bool {
            preferHosted && _default::HostedAllowed(d)
        }
        /// Policy.dfy(151,3)
        pub fn MayUseHostedIfSet(d: &Arc<Decision>, preferHosted: bool) -> bool {
            !_default::PrivateTurn(d) && _default::MayUseHosted(d, preferHosted)
        }
        /// Policy.dfy(153,3)
        pub fn OwnPrivateReader(d: &Arc<Decision>) -> bool {
            d.access().profile().clone() == Arc::new(Profile::Teen {}) && !d.access().loweredAdult().clone()
        }
        /// Policy.dfy(155,3)
        pub fn MaySetListening(d: &Arc<Decision>) -> bool {
            d.access().profile().clone() == Arc::new(Profile::Adult {}) && matches!(d.person().as_ref(), Some{ .. }) && !_default::GuestTurn(d) && !_default::ChildTurn(d) && _default::Allows(d.access(), &Arc::new(Cap::DeviceControl {}))
        }
        /// Policy.dfy(160,3)
        pub fn HomeLocks(d: &Arc<Decision>) -> bool {
            _default::Allows(d.access(), &Arc::new(Cap::Locks {}))
        }
        /// people, cameras, the alarm
        /// Policy.dfy(161,3)
        pub fn HomePeople(d: &Arc<Decision>) -> bool {
            !_default::GuestTurn(d) && !_default::ChildTurn(d)
        }
        /// Policy.dfy(162,3)
        pub fn Audiobooks(d: &Arc<Decision>) -> bool {
            d.access().profile().clone() == Arc::new(Profile::Adult {}) && !_default::GuestTurn(d)
        }
        /// a music search may reach a streaming provider
        /// Policy.dfy(163,3)
        pub fn MediaSendOut(d: &Arc<Decision>) -> bool {
            !_default::HoldsPrivate(d) && _default::Allows(d.access(), &Arc::new(Cap::WebEgress {}))
        }
        /// a timer is announced to the whole room
        /// Policy.dfy(164,3)
        pub fn KeepsTimerLabel(d: &Arc<Decision>) -> bool {
            !_default::HoldsPrivate(d)
        }
        /// Policy.dfy(197,3)
        pub fn Lookup(name: &Sequence<DafnyChar>, tools: &Sequence<Arc<Tool>>) -> Arc<Option<Arc<Tool>>> {
            let mut _r0 = name.clone();
            let mut _r1 = tools.clone();
            'TAIL_CALL_START: loop {
                let name = _r0;
                let tools = _r1;
                if tools.cardinality() == int!(0) {
                    return Arc::new(Option::None::<Arc<Tool>> {});
                } else {
                    if tools.get(&int!(0)).name().clone() == name.clone() {
                        return Arc::new(Option::Some::<Arc<Tool>> {
                                    v: tools.get(&int!(0))
                                });
                    } else {
                        let mut _in0: Sequence<DafnyChar> = name.clone();
                        let mut _in1: Sequence<Arc<Tool>> = tools.drop(&int!(1));
                        _r0 = _in0.clone();
                        _r1 = _in1.clone();
                        continue 'TAIL_CALL_START;
                    }
                }
            }
        }
        /// Policy.dfy(202,3)
        pub fn CapForTool(name: &Sequence<DafnyChar>) -> Arc<Cap> {
            let mut t: Arc<Option<Arc<Tool>>> = _default::Lookup(name, &_default::AllTools());
            if matches!((&t).as_ref(), Some{ .. }) {
                t.v().cap().clone()
            } else {
                Arc::new(Cap::Locks {})
            }
        }
        /// Policy.dfy(207,3)
        pub fn IsNetwork(name: &Sequence<DafnyChar>) -> bool {
            let mut t: Arc<Option<Arc<Tool>>> = _default::Lookup(name, &_default::AllTools());
            matches!((&t).as_ref(), Some{ .. }) && t.v().network().clone()
        }
        /// Policy.dfy(213,3)
        pub fn Permits(d: &Arc<Decision>, t: &Arc<Tool>) -> bool {
            _default::Allows(d.access(), t.cap()) && (!t.network().clone() || !_default::HoldsPrivate(d) && !_default::ChildTurn(d)) && (!(t.rule().clone() == Arc::new(Rule::NotPrivateTurn {}) || t.rule().clone() == Arc::new(Rule::NotPrivateSkill {})) || !_default::PrivateTurn(d)) && (!(t.rule().clone() == Arc::new(Rule::NoGuestSkill {})) || !_default::GuestTurn(d)) && (!(t.rule().clone() == Arc::new(Rule::Game {})) || !_default::PrivateTurn(d) && !_default::GuestTurn(d)) && (!(t.rule().clone() == Arc::new(Rule::Listening {})) || _default::MaySetListening(d))
        }
        /// Policy.dfy(222,3)
        pub fn OfferedFrom(d: &Arc<Decision>, tools: &Sequence<Arc<Tool>>) -> Sequence<Sequence<DafnyChar>> {
            let mut _accumulator: Sequence<Sequence<DafnyChar>> = seq![] as Sequence<Sequence<DafnyChar>>;
            let mut _r0 = d.clone();
            let mut _r1 = tools.clone();
            'TAIL_CALL_START: loop {
                let d = _r0;
                let tools = _r1;
                if tools.cardinality() == int!(0) {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<DafnyChar>>));
                } else {
                    _accumulator = _accumulator.concat(&(if _default::Permits(&d, &tools.get(&int!(0))) {
                                seq![tools.get(&int!(0)).name().clone()]
                            } else {
                                seq![] as Sequence<Sequence<DafnyChar>>
                            }));
                    let mut _in0: Arc<Decision> = d.clone();
                    let mut _in1: Sequence<Arc<Tool>> = tools.drop(&int!(1));
                    _r0 = _in0.clone();
                    _r1 = _in1.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// Policy.dfy(229,3)
        pub fn Offered(d: &Arc<Decision>) -> Sequence<Sequence<DafnyChar>> {
            _default::OfferedFrom(d, &_default::AllTools())
        }
        /// Policy.dfy(234,3)
        pub fn DispatchName(r: &Arc<Dispatch>) -> Sequence<DafnyChar> {
            let mut _source0: Arc<Dispatch> = r.clone();
            if matches!((&_source0).as_ref(), UnknownTool{ .. }) {
                string_of("unknown_tool")
            } else {
                if matches!((&_source0).as_ref(), RefusedCaps{ .. }) {
                    string_of("refused_caps")
                } else {
                    if matches!((&_source0).as_ref(), RefusedPrivate{ .. }) {
                        string_of("refused_private")
                    } else {
                        if matches!((&_source0).as_ref(), RefusedChild{ .. }) {
                            string_of("refused_child")
                        } else {
                            if matches!((&_source0).as_ref(), RefusedGame{ .. }) {
                                string_of("refused_game")
                            } else {
                                if matches!((&_source0).as_ref(), RefusedListening{ .. }) {
                                    string_of("refused_listening")
                                } else {
                                    if matches!((&_source0).as_ref(), RefusedWithdrawn{ .. }) {
                                        string_of("refused_withdrawn")
                                    } else {
                                        string_of("allowed")
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        /// Policy.dfy(248,3)
        pub fn DispatchTool(d: &Arc<Decision>, name: &Sequence<DafnyChar>, valid: bool) -> Arc<Dispatch> {
            let mut t: Arc<Option<Arc<Tool>>> = _default::Lookup(name, &_default::AllTools());
            if matches!((&t).as_ref(), None{ .. }) {
                Arc::new(Dispatch::UnknownTool {})
            } else {
                if t.v().rule().clone() == Arc::new(Rule::Listening {}) && !_default::MaySetListening(d) {
                    Arc::new(Dispatch::RefusedListening {})
                } else {
                    if !_default::Allows(d.access(), t.v().cap()) {
                        Arc::new(Dispatch::RefusedCaps {})
                    } else {
                        if t.v().rule().clone() == Arc::new(Rule::NoGuestSkill {}) && _default::GuestTurn(d) {
                            Arc::new(Dispatch::RefusedCaps {})
                        } else {
                            if t.v().rule().clone() == Arc::new(Rule::Game {}) && (_default::PrivateTurn(d) || _default::GuestTurn(d)) {
                                Arc::new(Dispatch::RefusedGame {})
                            } else {
                                if (t.v().rule().clone() == Arc::new(Rule::NotPrivateTurn {}) || t.v().rule().clone() == Arc::new(Rule::NotPrivateSkill {})) && _default::PrivateTurn(d) {
                                    Arc::new(Dispatch::RefusedPrivate {})
                                } else {
                                    if t.v().network().clone() && _default::HoldsPrivate(d) {
                                        Arc::new(Dispatch::RefusedPrivate {})
                                    } else {
                                        if t.v().network().clone() && _default::ChildTurn(d) {
                                            Arc::new(Dispatch::RefusedChild {})
                                        } else {
                                            if !valid && (t.v().cap().clone() != Arc::new(Cap::LocalAnswer {}) || t.v().rule().clone() == Arc::new(Rule::Game {}) || t.v().rule().clone() == Arc::new(Rule::NotPrivateSkill {}) || t.v().rule().clone() == Arc::new(Rule::NoGuestSkill {})) {
                                                Arc::new(Dispatch::RefusedWithdrawn {})
                                            } else {
                                                Arc::new(Dispatch::Allowed {})
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        /// Policy.dfy(267,3)
        pub fn HomeAnswers(d: &Arc<Decision>, r: &Arc<HomeRequest>) -> bool {
            _default::DispatchTool(d, &string_of("home_assistant"), true) == Arc::new(Dispatch::Allowed {}) && (!(r.clone() == Arc::new(HomeRequest::AboutLock {})) || _default::HomeLocks(d)) && (!(r.clone() == Arc::new(HomeRequest::AboutPerson {}) || r.clone() == Arc::new(HomeRequest::AboutPersonSensor {})) || _default::HomePeople(d))
        }
        /// Policy.dfy(400,3)
        pub fn UniqueNames(tools: &Sequence<Arc<Tool>>) -> bool {
            integer_range(int!(0), tools.cardinality()).all(({
                    let mut tools = tools.clone();
                    Arc::new(move |__forall_var_0: DafnyInt| -> bool{
            let mut i: DafnyInt = __forall_var_0.clone();
            integer_range(i.clone() + int!(1), tools.cardinality()).all(({
                    let mut i = i.clone();
                    let mut tools = tools.clone();
                    Arc::new(move |__forall_var_1: DafnyInt| -> bool{
            let mut j: DafnyInt = __forall_var_1.clone();
            !(int!(0) <= i.clone() && i.clone() < j.clone() && j.clone() < tools.cardinality()) || tools.get(&i).name().clone() != tools.get(&j).name().clone()
        }) as Arc<dyn ::std::ops::Fn(_) -> _ + Sync + Send>
                }).as_ref())
        }) as Arc<dyn ::std::ops::Fn(_) -> _ + Sync + Send>
                }).as_ref())
        }
        /// Policy.dfy(179,3)
        pub fn Tools() -> Sequence<Arc<Tool>> {
            seq![Arc::new(Tool::Tool {
                        name: string_of("set_timer"),
                        cap: Arc::new(Cap::Timers {}),
                        network: false,
                        rule: Arc::new(Rule::NotPrivateTurn {})
                    }), Arc::new(Tool::Tool {
                        name: string_of("query_timer"),
                        cap: Arc::new(Cap::Timers {}),
                        network: false,
                        rule: Arc::new(Rule::NotPrivateTurn {})
                    }), Arc::new(Tool::Tool {
                        name: string_of("list_timers"),
                        cap: Arc::new(Cap::Timers {}),
                        network: false,
                        rule: Arc::new(Rule::NotPrivateTurn {})
                    }), Arc::new(Tool::Tool {
                        name: string_of("cancel_timer"),
                        cap: Arc::new(Cap::Timers {}),
                        network: false,
                        rule: Arc::new(Rule::NotPrivateTurn {})
                    }), Arc::new(Tool::Tool {
                        name: string_of("office_light"),
                        cap: Arc::new(Cap::DeviceControl {}),
                        network: false,
                        rule: Arc::new(Rule::Ordinary {})
                    }), Arc::new(Tool::Tool {
                        name: string_of("weather"),
                        cap: Arc::new(Cap::LocalAnswer {}),
                        network: false,
                        rule: Arc::new(Rule::Ordinary {})
                    }), Arc::new(Tool::Tool {
                        name: string_of("ha_state"),
                        cap: Arc::new(Cap::DeviceControl {}),
                        network: false,
                        rule: Arc::new(Rule::Ordinary {})
                    }), Arc::new(Tool::Tool {
                        name: string_of("web_search"),
                        cap: Arc::new(Cap::WebEgress {}),
                        network: true,
                        rule: Arc::new(Rule::Ordinary {})
                    }), Arc::new(Tool::Tool {
                        name: string_of("fetch_url"),
                        cap: Arc::new(Cap::WebEgress {}),
                        network: true,
                        rule: Arc::new(Rule::Ordinary {})
                    }), Arc::new(Tool::Tool {
                        name: string_of("remember"),
                        cap: Arc::new(Cap::MemoryWrite {}),
                        network: false,
                        rule: Arc::new(Rule::Ordinary {})
                    }), Arc::new(Tool::Tool {
                        name: string_of("memory_search"),
                        cap: Arc::new(Cap::MemoryRead {}),
                        network: false,
                        rule: Arc::new(Rule::Ordinary {})
                    }), Arc::new(Tool::Tool {
                        name: string_of("forget"),
                        cap: Arc::new(Cap::MemoryWrite {}),
                        network: false,
                        rule: Arc::new(Rule::Ordinary {})
                    }), Arc::new(Tool::Tool {
                        name: string_of("get_time"),
                        cap: Arc::new(Cap::LocalAnswer {}),
                        network: false,
                        rule: Arc::new(Rule::Ordinary {})
                    })]
        }
        /// Policy.dfy(188,3)
        pub fn OptionalTools() -> Sequence<Arc<Tool>> {
            seq![Arc::new(Tool::Tool {
                        name: string_of("home_assistant"),
                        cap: Arc::new(Cap::DeviceControl {}),
                        network: false,
                        rule: Arc::new(Rule::Ordinary {})
                    }), Arc::new(Tool::Tool {
                        name: string_of("run_program"),
                        cap: Arc::new(Cap::DeviceControl {}),
                        network: false,
                        rule: Arc::new(Rule::NotPrivateTurn {})
                    }), Arc::new(Tool::Tool {
                        name: string_of("questions_game"),
                        cap: Arc::new(Cap::LocalAnswer {}),
                        network: false,
                        rule: Arc::new(Rule::Game {})
                    }), Arc::new(Tool::Tool {
                        name: string_of("set_listening_mode"),
                        cap: Arc::new(Cap::DeviceControl {}),
                        network: false,
                        rule: Arc::new(Rule::Listening {})
                    }), Arc::new(Tool::Tool {
                        name: string_of("media"),
                        cap: Arc::new(Cap::DeviceControl {}),
                        network: false,
                        rule: Arc::new(Rule::NotPrivateTurn {})
                    }), Arc::new(Tool::Tool {
                        name: string_of("recipe"),
                        cap: Arc::new(Cap::WebEgress {}),
                        network: true,
                        rule: Arc::new(Rule::Ordinary {})
                    }), Arc::new(Tool::Tool {
                        name: string_of("announce"),
                        cap: Arc::new(Cap::LocalAnswer {}),
                        network: false,
                        rule: Arc::new(Rule::NotPrivateSkill {})
                    }), Arc::new(Tool::Tool {
                        name: string_of("alarms"),
                        cap: Arc::new(Cap::Timers {}),
                        network: false,
                        rule: Arc::new(Rule::NotPrivateSkill {})
                    }), Arc::new(Tool::Tool {
                        name: string_of("reminders"),
                        cap: Arc::new(Cap::Timers {}),
                        network: false,
                        rule: Arc::new(Rule::NotPrivateSkill {})
                    }), Arc::new(Tool::Tool {
                        name: string_of("lists"),
                        cap: Arc::new(Cap::LocalAnswer {}),
                        network: false,
                        rule: Arc::new(Rule::NoGuestSkill {})
                    })]
        }
        /// Policy.dfy(195,3)
        pub fn AllTools() -> Sequence<Arc<Tool>> {
            _default::Tools().concat(&_default::OptionalTools())
        }
    }

    /// Policy.dfy(20,3)
    #[derive(Clone)]
    pub enum Option<T: DafnyType> {
        None {},
        Some {
            v: T
        }
    }

    impl<T: DafnyType> Option<T> {
        /// Gets the field v for all enum members which have it
        pub fn v(&self) -> &T {
            match self {
                Option::None{} => panic!("field does not exist on this variant"),
                Option::Some{v, } => v,
            }
        }
    }

    impl<T: DafnyType> Debug
        for Option<T> {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl<T: DafnyType> DafnyPrint
        for Option<T> {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Option::None{} => {
                    write!(_formatter, "Policy.Option.None")?;
                    Ok(())
                },
                Option::Some{v, } => {
                    write!(_formatter, "Policy.Option.Some(")?;
                    DafnyPrint::fmt_print(v, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl<T: DafnyType + Eq + Hash> PartialEq
        for Option<T> {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Option::None{}, Option::None{}) => {
                    true
                },
                (Option::Some{v, }, Option::Some{v: _2_v, }) => {
                    v == _2_v
                },
                _ => {
                    false
                },
            }
        }
    }

    impl<T: DafnyType + Eq + Hash> Eq
        for Option<T> {}

    impl<T: DafnyType + Hash> Hash
        for Option<T> {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Option::None{} => {
                    
                },
                Option::Some{v, } => {
                    Hash::hash(v, _state)
                },
            }
        }
    }

    impl<T: DafnyType> AsRef<Option<T>>
        for Option<T> {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Policy.dfy(61,3)
    #[derive(Clone)]
    pub enum Basis {
        DeviceBasis {},
        GuestHintBasis {},
        GatewayAttestation {},
        GatewayDemoted {},
        GatewayUnattested {}
    }

    impl Basis {}

    impl Debug
        for Basis {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Basis {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Basis::DeviceBasis{} => {
                    write!(_formatter, "Policy.Basis.DeviceBasis")?;
                    Ok(())
                },
                Basis::GuestHintBasis{} => {
                    write!(_formatter, "Policy.Basis.GuestHintBasis")?;
                    Ok(())
                },
                Basis::GatewayAttestation{} => {
                    write!(_formatter, "Policy.Basis.GatewayAttestation")?;
                    Ok(())
                },
                Basis::GatewayDemoted{} => {
                    write!(_formatter, "Policy.Basis.GatewayDemoted")?;
                    Ok(())
                },
                Basis::GatewayUnattested{} => {
                    write!(_formatter, "Policy.Basis.GatewayUnattested")?;
                    Ok(())
                },
            }
        }
    }

    impl Basis {
        /// Enumerates all possible values of Basis
        pub fn _AllSingletonConstructors() -> SequenceIter<Arc<Basis>> {
            seq![Arc::new(Basis::DeviceBasis {}), Arc::new(Basis::GuestHintBasis {}), Arc::new(Basis::GatewayAttestation {}), Arc::new(Basis::GatewayDemoted {}), Arc::new(Basis::GatewayUnattested {})].iter()
        }
    }

    impl PartialEq
        for Basis {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Basis::DeviceBasis{}, Basis::DeviceBasis{}) => {
                    true
                },
                (Basis::GuestHintBasis{}, Basis::GuestHintBasis{}) => {
                    true
                },
                (Basis::GatewayAttestation{}, Basis::GatewayAttestation{}) => {
                    true
                },
                (Basis::GatewayDemoted{}, Basis::GatewayDemoted{}) => {
                    true
                },
                (Basis::GatewayUnattested{}, Basis::GatewayUnattested{}) => {
                    true
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Basis {}

    impl Hash
        for Basis {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Basis::DeviceBasis{} => {
                    
                },
                Basis::GuestHintBasis{} => {
                    
                },
                Basis::GatewayAttestation{} => {
                    
                },
                Basis::GatewayDemoted{} => {
                    
                },
                Basis::GatewayUnattested{} => {
                    
                },
            }
        }
    }

    impl AsRef<Basis>
        for Basis {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Policy.dfy(73,3)
    #[derive(Clone)]
    pub enum Access {
        Access {
            profile: Arc<Profile>,
            caps: Set<Arc<Cap>>,
            dev: Arc<DevProfile>,
            basis: Arc<Basis>,
            person: Arc<Option<Sequence<DafnyChar>>>,
            loweredAdult: bool
        }
    }

    impl Access {
        /// Returns a borrow of the field profile
        pub fn profile(&self) -> &Arc<Profile> {
            match self {
                Access::Access{profile, caps, dev, basis, person, loweredAdult, } => profile,
            }
        }
        /// Returns a borrow of the field caps
        pub fn caps(&self) -> &Set<Arc<Cap>> {
            match self {
                Access::Access{profile, caps, dev, basis, person, loweredAdult, } => caps,
            }
        }
        /// Returns a borrow of the field dev
        pub fn dev(&self) -> &Arc<DevProfile> {
            match self {
                Access::Access{profile, caps, dev, basis, person, loweredAdult, } => dev,
            }
        }
        /// Returns a borrow of the field basis
        pub fn basis(&self) -> &Arc<Basis> {
            match self {
                Access::Access{profile, caps, dev, basis, person, loweredAdult, } => basis,
            }
        }
        /// Returns a borrow of the field person
        pub fn person(&self) -> &Arc<Option<Sequence<DafnyChar>>> {
            match self {
                Access::Access{profile, caps, dev, basis, person, loweredAdult, } => person,
            }
        }
        /// Returns a borrow of the field loweredAdult
        pub fn loweredAdult(&self) -> &bool {
            match self {
                Access::Access{profile, caps, dev, basis, person, loweredAdult, } => loweredAdult,
            }
        }
    }

    impl Debug
        for Access {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Access {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Access::Access{profile, caps, dev, basis, person, loweredAdult, } => {
                    write!(_formatter, "Policy.Access.Access(")?;
                    DafnyPrint::fmt_print(profile, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(caps, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(dev, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(basis, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(person, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(loweredAdult, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for Access {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Access::Access{profile, caps, dev, basis, person, loweredAdult, }, Access::Access{profile: _2_profile, caps: _2_caps, dev: _2_dev, basis: _2_basis, person: _2_person, loweredAdult: _2_loweredAdult, }) => {
                    profile == _2_profile && caps == _2_caps && dev == _2_dev && basis == _2_basis && person == _2_person && loweredAdult == _2_loweredAdult
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Access {}

    impl Hash
        for Access {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Access::Access{profile, caps, dev, basis, person, loweredAdult, } => {
                    Hash::hash(profile, _state);
                    Hash::hash(caps, _state);
                    Hash::hash(dev, _state);
                    Hash::hash(basis, _state);
                    Hash::hash(person, _state);
                    Hash::hash(loweredAdult, _state)
                },
            }
        }
    }

    impl AsRef<Access>
        for Access {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Policy.dfy(110,3)
    #[derive(Clone)]
    pub enum Mode {
        Normal {},
        Private {},
        OffTheRecord {}
    }

    impl Mode {}

    impl Debug
        for Mode {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Mode {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Mode::Normal{} => {
                    write!(_formatter, "Policy.Mode.Normal")?;
                    Ok(())
                },
                Mode::Private{} => {
                    write!(_formatter, "Policy.Mode.Private")?;
                    Ok(())
                },
                Mode::OffTheRecord{} => {
                    write!(_formatter, "Policy.Mode.OffTheRecord")?;
                    Ok(())
                },
            }
        }
    }

    impl Mode {
        /// Enumerates all possible values of Mode
        pub fn _AllSingletonConstructors() -> SequenceIter<Arc<Mode>> {
            seq![Arc::new(Mode::Normal {}), Arc::new(Mode::Private {}), Arc::new(Mode::OffTheRecord {})].iter()
        }
    }

    impl PartialEq
        for Mode {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Mode::Normal{}, Mode::Normal{}) => {
                    true
                },
                (Mode::Private{}, Mode::Private{}) => {
                    true
                },
                (Mode::OffTheRecord{}, Mode::OffTheRecord{}) => {
                    true
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Mode {}

    impl Hash
        for Mode {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Mode::Normal{} => {
                    
                },
                Mode::Private{} => {
                    
                },
                Mode::OffTheRecord{} => {
                    
                },
            }
        }
    }

    impl AsRef<Mode>
        for Mode {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Policy.dfy(121,3)
    #[derive(Clone)]
    pub enum Decision {
        Decision {
            access: Arc<Access>,
            mode: Arc<Mode>,
            person: Arc<Option<Sequence<DafnyChar>>>,
            contextPrivate: bool
        }
    }

    impl Decision {
        /// Returns a borrow of the field access
        pub fn access(&self) -> &Arc<Access> {
            match self {
                Decision::Decision{access, mode, person, contextPrivate, } => access,
            }
        }
        /// Returns a borrow of the field mode
        pub fn mode(&self) -> &Arc<Mode> {
            match self {
                Decision::Decision{access, mode, person, contextPrivate, } => mode,
            }
        }
        /// Returns a borrow of the field person
        pub fn person(&self) -> &Arc<Option<Sequence<DafnyChar>>> {
            match self {
                Decision::Decision{access, mode, person, contextPrivate, } => person,
            }
        }
        /// Returns a borrow of the field contextPrivate
        pub fn contextPrivate(&self) -> &bool {
            match self {
                Decision::Decision{access, mode, person, contextPrivate, } => contextPrivate,
            }
        }
    }

    impl Debug
        for Decision {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Decision {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Decision::Decision{access, mode, person, contextPrivate, } => {
                    write!(_formatter, "Policy.Decision.Decision(")?;
                    DafnyPrint::fmt_print(access, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(mode, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(person, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(contextPrivate, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for Decision {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Decision::Decision{access, mode, person, contextPrivate, }, Decision::Decision{access: _2_access, mode: _2_mode, person: _2_person, contextPrivate: _2_contextPrivate, }) => {
                    access == _2_access && mode == _2_mode && person == _2_person && contextPrivate == _2_contextPrivate
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Decision {}

    impl Hash
        for Decision {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Decision::Decision{access, mode, person, contextPrivate, } => {
                    Hash::hash(access, _state);
                    Hash::hash(mode, _state);
                    Hash::hash(person, _state);
                    Hash::hash(contextPrivate, _state)
                },
            }
        }
    }

    impl AsRef<Decision>
        for Decision {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Policy.dfy(129,3)
    #[derive(Clone)]
    pub enum Limit {
        NoLimit {},
        LimitTeen {},
        LimitRestricted {}
    }

    impl Limit {}

    impl Debug
        for Limit {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Limit {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Limit::NoLimit{} => {
                    write!(_formatter, "Policy.Limit.NoLimit")?;
                    Ok(())
                },
                Limit::LimitTeen{} => {
                    write!(_formatter, "Policy.Limit.LimitTeen")?;
                    Ok(())
                },
                Limit::LimitRestricted{} => {
                    write!(_formatter, "Policy.Limit.LimitRestricted")?;
                    Ok(())
                },
            }
        }
    }

    impl Limit {
        /// Enumerates all possible values of Limit
        pub fn _AllSingletonConstructors() -> SequenceIter<Arc<Limit>> {
            seq![Arc::new(Limit::NoLimit {}), Arc::new(Limit::LimitTeen {}), Arc::new(Limit::LimitRestricted {})].iter()
        }
    }

    impl PartialEq
        for Limit {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Limit::NoLimit{}, Limit::NoLimit{}) => {
                    true
                },
                (Limit::LimitTeen{}, Limit::LimitTeen{}) => {
                    true
                },
                (Limit::LimitRestricted{}, Limit::LimitRestricted{}) => {
                    true
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Limit {}

    impl Hash
        for Limit {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Limit::NoLimit{} => {
                    
                },
                Limit::LimitTeen{} => {
                    
                },
                Limit::LimitRestricted{} => {
                    
                },
            }
        }
    }

    impl AsRef<Limit>
        for Limit {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Policy.dfy(168,3)
    #[derive(Clone)]
    pub enum Rule {
        Ordinary {},
        /// withheld on a turn the speaker made private; an earlier private turn does not withhold it
        NotPrivateTurn {},
        /// skill-routed entry: withheld on a private turn, and always refused on mid-turn withdrawal
        NotPrivateSkill {},
        /// skill-routed entry: allowed on private/child turns, refused for guests, refused on withdrawal
        NoGuestSkill {},
        /// a verified player on a normal turn
        Game {},
        /// an identified adult only
        Listening {}
    }

    impl Rule {}

    impl Debug
        for Rule {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Rule {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Rule::Ordinary{} => {
                    write!(_formatter, "Policy.Rule.Ordinary")?;
                    Ok(())
                },
                Rule::NotPrivateTurn{} => {
                    write!(_formatter, "Policy.Rule.NotPrivateTurn")?;
                    Ok(())
                },
                Rule::NotPrivateSkill{} => {
                    write!(_formatter, "Policy.Rule.NotPrivateSkill")?;
                    Ok(())
                },
                Rule::NoGuestSkill{} => {
                    write!(_formatter, "Policy.Rule.NoGuestSkill")?;
                    Ok(())
                },
                Rule::Game{} => {
                    write!(_formatter, "Policy.Rule.Game")?;
                    Ok(())
                },
                Rule::Listening{} => {
                    write!(_formatter, "Policy.Rule.Listening")?;
                    Ok(())
                },
            }
        }
    }

    impl Rule {
        /// Enumerates all possible values of Rule
        pub fn _AllSingletonConstructors() -> SequenceIter<Arc<Rule>> {
            seq![Arc::new(Rule::Ordinary {}), Arc::new(Rule::NotPrivateTurn {}), Arc::new(Rule::NotPrivateSkill {}), Arc::new(Rule::NoGuestSkill {}), Arc::new(Rule::Game {}), Arc::new(Rule::Listening {})].iter()
        }
    }

    impl PartialEq
        for Rule {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Rule::Ordinary{}, Rule::Ordinary{}) => {
                    true
                },
                (Rule::NotPrivateTurn{}, Rule::NotPrivateTurn{}) => {
                    true
                },
                (Rule::NotPrivateSkill{}, Rule::NotPrivateSkill{}) => {
                    true
                },
                (Rule::NoGuestSkill{}, Rule::NoGuestSkill{}) => {
                    true
                },
                (Rule::Game{}, Rule::Game{}) => {
                    true
                },
                (Rule::Listening{}, Rule::Listening{}) => {
                    true
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Rule {}

    impl Hash
        for Rule {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Rule::Ordinary{} => {
                    
                },
                Rule::NotPrivateTurn{} => {
                    
                },
                Rule::NotPrivateSkill{} => {
                    
                },
                Rule::NoGuestSkill{} => {
                    
                },
                Rule::Game{} => {
                    
                },
                Rule::Listening{} => {
                    
                },
            }
        }
    }

    impl AsRef<Rule>
        for Rule {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Policy.dfy(176,3)
    #[derive(Clone)]
    pub enum Tool {
        Tool {
            name: Sequence<DafnyChar>,
            cap: Arc<Cap>,
            network: bool,
            rule: Arc<Rule>
        }
    }

    impl Tool {
        /// Returns a borrow of the field name
        pub fn name(&self) -> &Sequence<DafnyChar> {
            match self {
                Tool::Tool{name, cap, network, rule, } => name,
            }
        }
        /// Returns a borrow of the field cap
        pub fn cap(&self) -> &Arc<Cap> {
            match self {
                Tool::Tool{name, cap, network, rule, } => cap,
            }
        }
        /// Returns a borrow of the field network
        pub fn network(&self) -> &bool {
            match self {
                Tool::Tool{name, cap, network, rule, } => network,
            }
        }
        /// Returns a borrow of the field rule
        pub fn rule(&self) -> &Arc<Rule> {
            match self {
                Tool::Tool{name, cap, network, rule, } => rule,
            }
        }
    }

    impl Debug
        for Tool {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Tool {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Tool::Tool{name, cap, network, rule, } => {
                    write!(_formatter, "Policy.Tool.Tool(")?;
                    DafnyPrint::fmt_print(name, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(cap, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(network, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(rule, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for Tool {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Tool::Tool{name, cap, network, rule, }, Tool::Tool{name: _2_name, cap: _2_cap, network: _2_network, rule: _2_rule, }) => {
                    name == _2_name && cap == _2_cap && network == _2_network && rule == _2_rule
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Tool {}

    impl Hash
        for Tool {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Tool::Tool{name, cap, network, rule, } => {
                    Hash::hash(name, _state);
                    Hash::hash(cap, _state);
                    Hash::hash(network, _state);
                    Hash::hash(rule, _state)
                },
            }
        }
    }

    impl AsRef<Tool>
        for Tool {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Policy.dfy(231,3)
    #[derive(Clone)]
    pub enum Dispatch {
        UnknownTool {},
        RefusedCaps {},
        RefusedPrivate {},
        RefusedChild {},
        RefusedGame {},
        RefusedListening {},
        RefusedWithdrawn {},
        Allowed {}
    }

    impl Dispatch {}

    impl Debug
        for Dispatch {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Dispatch {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Dispatch::UnknownTool{} => {
                    write!(_formatter, "Policy.Dispatch.UnknownTool")?;
                    Ok(())
                },
                Dispatch::RefusedCaps{} => {
                    write!(_formatter, "Policy.Dispatch.RefusedCaps")?;
                    Ok(())
                },
                Dispatch::RefusedPrivate{} => {
                    write!(_formatter, "Policy.Dispatch.RefusedPrivate")?;
                    Ok(())
                },
                Dispatch::RefusedChild{} => {
                    write!(_formatter, "Policy.Dispatch.RefusedChild")?;
                    Ok(())
                },
                Dispatch::RefusedGame{} => {
                    write!(_formatter, "Policy.Dispatch.RefusedGame")?;
                    Ok(())
                },
                Dispatch::RefusedListening{} => {
                    write!(_formatter, "Policy.Dispatch.RefusedListening")?;
                    Ok(())
                },
                Dispatch::RefusedWithdrawn{} => {
                    write!(_formatter, "Policy.Dispatch.RefusedWithdrawn")?;
                    Ok(())
                },
                Dispatch::Allowed{} => {
                    write!(_formatter, "Policy.Dispatch.Allowed")?;
                    Ok(())
                },
            }
        }
    }

    impl Dispatch {
        /// Enumerates all possible values of Dispatch
        pub fn _AllSingletonConstructors() -> SequenceIter<Arc<Dispatch>> {
            seq![Arc::new(Dispatch::UnknownTool {}), Arc::new(Dispatch::RefusedCaps {}), Arc::new(Dispatch::RefusedPrivate {}), Arc::new(Dispatch::RefusedChild {}), Arc::new(Dispatch::RefusedGame {}), Arc::new(Dispatch::RefusedListening {}), Arc::new(Dispatch::RefusedWithdrawn {}), Arc::new(Dispatch::Allowed {})].iter()
        }
    }

    impl PartialEq
        for Dispatch {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Dispatch::UnknownTool{}, Dispatch::UnknownTool{}) => {
                    true
                },
                (Dispatch::RefusedCaps{}, Dispatch::RefusedCaps{}) => {
                    true
                },
                (Dispatch::RefusedPrivate{}, Dispatch::RefusedPrivate{}) => {
                    true
                },
                (Dispatch::RefusedChild{}, Dispatch::RefusedChild{}) => {
                    true
                },
                (Dispatch::RefusedGame{}, Dispatch::RefusedGame{}) => {
                    true
                },
                (Dispatch::RefusedListening{}, Dispatch::RefusedListening{}) => {
                    true
                },
                (Dispatch::RefusedWithdrawn{}, Dispatch::RefusedWithdrawn{}) => {
                    true
                },
                (Dispatch::Allowed{}, Dispatch::Allowed{}) => {
                    true
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Dispatch {}

    impl Hash
        for Dispatch {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Dispatch::UnknownTool{} => {
                    
                },
                Dispatch::RefusedCaps{} => {
                    
                },
                Dispatch::RefusedPrivate{} => {
                    
                },
                Dispatch::RefusedChild{} => {
                    
                },
                Dispatch::RefusedGame{} => {
                    
                },
                Dispatch::RefusedListening{} => {
                    
                },
                Dispatch::RefusedWithdrawn{} => {
                    
                },
                Dispatch::Allowed{} => {
                    
                },
            }
        }
    }

    impl AsRef<Dispatch>
        for Dispatch {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Policy.dfy(265,3)
    #[derive(Clone)]
    pub enum HomeRequest {
        AboutDevice {},
        AboutPerson {},
        AboutPersonSensor {},
        AboutLock {}
    }

    impl HomeRequest {}

    impl Debug
        for HomeRequest {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for HomeRequest {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                HomeRequest::AboutDevice{} => {
                    write!(_formatter, "Policy.HomeRequest.AboutDevice")?;
                    Ok(())
                },
                HomeRequest::AboutPerson{} => {
                    write!(_formatter, "Policy.HomeRequest.AboutPerson")?;
                    Ok(())
                },
                HomeRequest::AboutPersonSensor{} => {
                    write!(_formatter, "Policy.HomeRequest.AboutPersonSensor")?;
                    Ok(())
                },
                HomeRequest::AboutLock{} => {
                    write!(_formatter, "Policy.HomeRequest.AboutLock")?;
                    Ok(())
                },
            }
        }
    }

    impl HomeRequest {
        /// Enumerates all possible values of HomeRequest
        pub fn _AllSingletonConstructors() -> SequenceIter<Arc<HomeRequest>> {
            seq![Arc::new(HomeRequest::AboutDevice {}), Arc::new(HomeRequest::AboutPerson {}), Arc::new(HomeRequest::AboutPersonSensor {}), Arc::new(HomeRequest::AboutLock {})].iter()
        }
    }

    impl PartialEq
        for HomeRequest {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (HomeRequest::AboutDevice{}, HomeRequest::AboutDevice{}) => {
                    true
                },
                (HomeRequest::AboutPerson{}, HomeRequest::AboutPerson{}) => {
                    true
                },
                (HomeRequest::AboutPersonSensor{}, HomeRequest::AboutPersonSensor{}) => {
                    true
                },
                (HomeRequest::AboutLock{}, HomeRequest::AboutLock{}) => {
                    true
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for HomeRequest {}

    impl Hash
        for HomeRequest {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                HomeRequest::AboutDevice{} => {
                    
                },
                HomeRequest::AboutPerson{} => {
                    
                },
                HomeRequest::AboutPersonSensor{} => {
                    
                },
                HomeRequest::AboutLock{} => {
                    
                },
            }
        }
    }

    impl AsRef<HomeRequest>
        for HomeRequest {
        fn as_ref(&self) -> &Self {
            self
        }
    }
}
/// PolicyDelegation.dfy(24,1)
pub mod PolicyDelegation {
    pub use ::std::sync::Arc;
    pub use ::dafny_runtime::Sequence;
    pub use ::dafny_runtime::DafnyChar;
    pub use crate::PolicyDelegation::Decision::TurnAccess;
    pub use ::dafny_runtime::string_of;
    pub use crate::PolicyDelegation::Decision::HostedAllowed;
    pub use crate::PolicyDelegation::Decision::ModelRoute;
    pub use crate::PolicyDelegation::Decision::MemoryReads;
    pub use crate::PolicyDelegation::Decision::MemoryVisibility;
    pub use crate::PolicyDelegation::Decision::MemoryStart;
    pub use crate::PolicyDelegation::Decision::MemoryKeep;
    pub use crate::PolicyDelegation::Decision::AskFirst;
    pub use crate::PolicyDelegation::Decision::OpenQuestion;
    pub use crate::PolicyDelegation::Decision::UnsureWake;
    pub use ::dafny_runtime::Set;
    pub use ::dafny_runtime::_System::nat;
    pub use crate::PolicyDelegation::ScriptAction::ReturnValid;
    pub use crate::PolicyDelegation::ScriptAction::ReturnNeedsConfirmation;
    pub use crate::PolicyDelegation::ScriptAction::ScriptTimeout;
    pub use crate::PolicyDelegation::ScriptAction::ScriptError;
    pub use crate::PolicyDelegation::ScriptAction::InvalidShape;
    pub use crate::PolicyDelegation::ScriptAction::CaughtGuardViolation;
    pub use crate::PolicyDelegation::ScriptAction::DelegateBuiltin;
    pub use crate::PolicyDelegation::Outcome::Decided;
    pub use crate::PolicyDelegation::Outcome::NeedsConfirmation;
    pub use ::dafny_runtime::seq;
    pub use ::dafny_runtime::set;
    pub use ::dafny_runtime::int;
    pub use ::std::fmt::Debug;
    pub use ::std::fmt::Formatter;
    pub use ::std::fmt::Result;
    pub use ::dafny_runtime::DafnyPrint;
    pub use ::dafny_runtime::SequenceIter;
    pub use ::std::cmp::PartialEq;
    pub use ::std::cmp::Eq;
    pub use ::std::hash::Hash;
    pub use ::std::hash::Hasher;
    pub use ::std::convert::AsRef;

    pub struct _default {}

    impl _default {
        /// PolicyDelegation.dfy(40,3)
        pub fn DecisionName(d: &Arc<Decision>) -> Sequence<DafnyChar> {
            let mut _source0: Arc<Decision> = d.clone();
            if matches!((&_source0).as_ref(), TurnAccess{ .. }) {
                string_of("turn_access")
            } else {
                if matches!((&_source0).as_ref(), HostedAllowed{ .. }) {
                    string_of("hosted_allowed")
                } else {
                    if matches!((&_source0).as_ref(), ModelRoute{ .. }) {
                        string_of("model_route")
                    } else {
                        if matches!((&_source0).as_ref(), MemoryReads{ .. }) {
                            string_of("memory_reads")
                        } else {
                            if matches!((&_source0).as_ref(), MemoryVisibility{ .. }) {
                                string_of("memory_visibility")
                            } else {
                                if matches!((&_source0).as_ref(), MemoryStart{ .. }) {
                                    string_of("memory_start")
                                } else {
                                    if matches!((&_source0).as_ref(), MemoryKeep{ .. }) {
                                        string_of("memory_keep")
                                    } else {
                                        if matches!((&_source0).as_ref(), AskFirst{ .. }) {
                                            string_of("ask_first")
                                        } else {
                                            if matches!((&_source0).as_ref(), OpenQuestion{ .. }) {
                                                string_of("open_question")
                                            } else {
                                                if matches!((&_source0).as_ref(), UnsureWake{ .. }) {
                                                    string_of("unsure_wake")
                                                } else {
                                                    string_of("skill_choice")
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        /// PolicyDelegation.dfy(62,3)
        pub fn FallbackOf(d: &Arc<Decision>) -> Arc<Outcome> {
            let mut _source0: Arc<Decision> = d.clone();
            if matches!((&_source0).as_ref(), TurnAccess{ .. }) {
                Arc::new(Outcome::Decided {
                        valueTag: string_of("unknown:none:child"),
                        isMostRestrictive: true
                    })
            } else {
                if matches!((&_source0).as_ref(), HostedAllowed{ .. }) {
                    Arc::new(Outcome::Decided {
                            valueTag: string_of("allowed:false"),
                            isMostRestrictive: true
                        })
                } else {
                    if matches!((&_source0).as_ref(), ModelRoute{ .. }) {
                        Arc::new(Outcome::Decided {
                                valueTag: string_of("local_only:not_kept"),
                                isMostRestrictive: true
                            })
                    } else {
                        if matches!((&_source0).as_ref(), MemoryReads{ .. }) {
                            Arc::new(Outcome::Decided {
                                    valueTag: string_of("no_private_lookup:disallow_private"),
                                    isMostRestrictive: true
                                })
                        } else {
                            if matches!((&_source0).as_ref(), MemoryVisibility{ .. }) {
                                Arc::new(Outcome::Decided {
                                        valueTag: string_of("visibility:person"),
                                        isMostRestrictive: true
                                    })
                            } else {
                                if matches!((&_source0).as_ref(), MemoryStart{ .. }) {
                                    Arc::new(Outcome::Decided {
                                            valueTag: string_of("storable:false:keeps_all:false"),
                                            isMostRestrictive: true
                                        })
                                } else {
                                    if matches!((&_source0).as_ref(), MemoryKeep{ .. }) {
                                        Arc::new(Outcome::Decided {
                                                valueTag: string_of("may_log:false:zone_refuses:true"),
                                                isMostRestrictive: true
                                            })
                                    } else {
                                        if matches!((&_source0).as_ref(), AskFirst{ .. }) {
                                            Arc::new(Outcome::Decided {
                                                    valueTag: string_of("mode:none"),
                                                    isMostRestrictive: true
                                                })
                                        } else {
                                            if matches!((&_source0).as_ref(), OpenQuestion{ .. }) {
                                                Arc::new(Outcome::Decided {
                                                        valueTag: string_of("allow:false"),
                                                        isMostRestrictive: true
                                                    })
                                            } else {
                                                if matches!((&_source0).as_ref(), UnsureWake{ .. }) {
                                                    Arc::new(Outcome::Decided {
                                                            valueTag: string_of("mode:silent"),
                                                            isMostRestrictive: true
                                                        })
                                                } else {
                                                    Arc::new(Outcome::Decided {
                                                            valueTag: string_of("choice:ask"),
                                                            isMostRestrictive: true
                                                        })
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        /// PolicyDelegation.dfy(96,3)
        pub fn EvalDelegateTarget(current: &Arc<Decision>, target: &Arc<Decision>, allowed: &Set<Arc<Decision>>, depth: &nat, maxDepth: &nat, active: &Set<Arc<Decision>>, childResult: &Arc<Outcome>) -> Arc<Outcome> {
            if depth.clone() >= maxDepth.clone() {
                _default::FallbackOf(current)
            } else {
                if !allowed.contains(target) {
                    _default::FallbackOf(current)
                } else {
                    if active.contains(target) {
                        _default::FallbackOf(current)
                    } else {
                        childResult.clone()
                    }
                }
            }
        }
        /// PolicyDelegation.dfy(115,3)
        pub fn EvalScript(current: &Arc<Decision>, allowed: &Set<Arc<Decision>>, depth: &nat, maxDepth: &nat, active: &Set<Arc<Decision>>, action: &Arc<ScriptAction>) -> Arc<Outcome> {
            let mut _source0: Arc<ScriptAction> = action.clone();
            if matches!((&_source0).as_ref(), ReturnValid{ .. }) {
                let mut ___mcc_h0: Sequence<DafnyChar> = _source0.valueTag().clone();
                let mut ___mcc_h1: bool = _source0.restrictive().clone();
                let mut restrictive: bool = ___mcc_h1;
                let mut tag: Sequence<DafnyChar> = ___mcc_h0.clone();
                Arc::new(Outcome::Decided {
                        valueTag: tag.clone(),
                        isMostRestrictive: restrictive
                    })
            } else {
                if matches!((&_source0).as_ref(), ReturnNeedsConfirmation{ .. }) {
                    Arc::new(Outcome::NeedsConfirmation {})
                } else {
                    if matches!((&_source0).as_ref(), ScriptTimeout{ .. }) {
                        _default::FallbackOf(current)
                    } else {
                        if matches!((&_source0).as_ref(), ScriptError{ .. }) {
                            _default::FallbackOf(current)
                        } else {
                            if matches!((&_source0).as_ref(), InvalidShape{ .. }) {
                                _default::FallbackOf(current)
                            } else {
                                if matches!((&_source0).as_ref(), CaughtGuardViolation{ .. }) {
                                    let mut ___mcc_h2: Sequence<DafnyChar> = _source0.valueTag().clone();
                                    _default::FallbackOf(current)
                                } else {
                                    if matches!((&_source0).as_ref(), DelegateBuiltin{ .. }) {
                                        let mut ___mcc_h3: bool = _source0.builtinAllowed().clone();
                                        let mut ___mcc_h4: bool = _source0.hasOverride().clone();
                                        let mut ___mcc_h5: bool = _source0.overrideInvalid().clone();
                                        let mut ___mcc_h6: bool = _source0.builtinFailed().clone();
                                        let mut ___mcc_h7: bool = _source0.nestedPropagated().clone();
                                        let mut ___mcc_h8: bool = _source0.causeIsValueOrTypeError().clone();
                                        let mut ___mcc_h9: Sequence<DafnyChar> = _source0.valueTag().clone();
                                        let mut ___mcc_h10: bool = _source0.restrictive().clone();
                                        let mut restrictive: bool = ___mcc_h10;
                                        let mut tag: Sequence<DafnyChar> = ___mcc_h9.clone();
                                        let mut causeIsValueOrTypeError: bool = ___mcc_h8;
                                        let mut nestedPropagated: bool = ___mcc_h7;
                                        let mut builtinFailed: bool = ___mcc_h6;
                                        let mut overrideInvalid: bool = ___mcc_h5;
                                        let mut hasOverride: bool = ___mcc_h4;
                                        let mut builtinAllowed: bool = ___mcc_h3;
                                        if depth.clone() >= maxDepth.clone() {
                                            _default::FallbackOf(current)
                                        } else {
                                            if !builtinAllowed {
                                                _default::FallbackOf(current)
                                            } else {
                                                if overrideInvalid {
                                                    _default::FallbackOf(current)
                                                } else {
                                                    if builtinFailed {
                                                        if !hasOverride || nestedPropagated && !causeIsValueOrTypeError {
                                                            Arc::new(Outcome::PropagatedBuiltinError {})
                                                        } else {
                                                            _default::FallbackOf(current)
                                                        }
                                                    } else {
                                                        Arc::new(Outcome::Decided {
                                                                valueTag: tag.clone(),
                                                                isMostRestrictive: restrictive
                                                            })
                                                    }
                                                }
                                            }
                                        }
                                    } else {
                                        let mut ___mcc_h11: Arc<Decision> = _source0.target().clone();
                                        let mut ___mcc_h12: Arc<Outcome> = _source0.childResult().clone();
                                        let mut childResult: Arc<Outcome> = ___mcc_h12.clone();
                                        let mut target: Arc<Decision> = ___mcc_h11.clone();
                                        _default::EvalDelegateTarget(current, &target, allowed, depth, maxDepth, active, &childResult)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        /// PolicyDelegation.dfy(243,3)
        pub fn OutcomeTag(o: &Arc<Outcome>) -> Sequence<DafnyChar> {
            let mut _source0: Arc<Outcome> = o.clone();
            if matches!((&_source0).as_ref(), Decided{ .. }) {
                let mut ___mcc_h0: Sequence<DafnyChar> = _source0.valueTag().clone();
                let mut ___mcc_h1: bool = _source0.isMostRestrictive().clone();
                let mut tag: Sequence<DafnyChar> = ___mcc_h0.clone();
                tag.clone()
            } else {
                if matches!((&_source0).as_ref(), NeedsConfirmation{ .. }) {
                    string_of("needs_confirmation")
                } else {
                    string_of("builtin_error")
                }
            }
        }
        /// PolicyDelegation.dfy(250,3)
        pub fn Vec(id: &Sequence<DafnyChar>, d: &Arc<Decision>, caseName: &Sequence<DafnyChar>, allowed: &Set<Arc<Decision>>, depth: &nat, maxDepth: &nat, active: &Set<Arc<Decision>>, action: &Arc<ScriptAction>) -> Sequence<DafnyChar> {
            crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("kind"), &crate::Json::_default::Quote(&string_of("policy_delegation"))), crate::Json::_default::Field(&string_of("id"), &crate::Json::_default::Quote(id)), crate::Json::_default::Field(&string_of("input"), &crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("decision"), &crate::Json::_default::Quote(&_default::DecisionName(d))), crate::Json::_default::Field(&string_of("case"), &crate::Json::_default::Quote(caseName))])), crate::Json::_default::Field(&string_of("expected"), &crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("outcome"), &crate::Json::_default::Quote(&_default::OutcomeTag(&_default::EvalScript(d, allowed, depth, maxDepth, active, action))))]))])
        }
        /// PolicyDelegation.dfy(273,3)
        pub fn Vectors() -> Sequence<Sequence<DafnyChar>> {
            let mut ok: Arc<Outcome> = Arc::new(Outcome::Decided {
                        valueTag: string_of("allowed:true"),
                        isMostRestrictive: false
                    });
            seq![_default::Vec(&string_of("pd-01-turn-access-timeout"), &Arc::new(Decision::TurnAccess {}), &string_of("timeout"), &set!{}, &int!(0), &int!(1), &set!{Arc::new(Decision::TurnAccess {})}, &Arc::new(ScriptAction::ScriptTimeout {})), _default::Vec(&string_of("pd-02-hosted-timeout"), &Arc::new(Decision::HostedAllowed {}), &string_of("timeout"), &set!{}, &int!(0), &int!(1), &set!{Arc::new(Decision::HostedAllowed {})}, &Arc::new(ScriptAction::ScriptTimeout {})), _default::Vec(&string_of("pd-03-model-route-error"), &Arc::new(Decision::ModelRoute {}), &string_of("error"), &set!{}, &int!(0), &int!(1), &set!{Arc::new(Decision::ModelRoute {})}, &Arc::new(ScriptAction::ScriptError {})), _default::Vec(&string_of("pd-04-memory-reads-invalid"), &Arc::new(Decision::MemoryReads {}), &string_of("invalid_shape"), &set!{}, &int!(0), &int!(1), &set!{Arc::new(Decision::MemoryReads {})}, &Arc::new(ScriptAction::InvalidShape {})), _default::Vec(&string_of("pd-05-memory-vis-timeout"), &Arc::new(Decision::MemoryVisibility {}), &string_of("timeout"), &set!{}, &int!(0), &int!(1), &set!{Arc::new(Decision::MemoryVisibility {})}, &Arc::new(ScriptAction::ScriptTimeout {})), _default::Vec(&string_of("pd-06-memory-start-error"), &Arc::new(Decision::MemoryStart {}), &string_of("error"), &set!{}, &int!(0), &int!(1), &set!{Arc::new(Decision::MemoryStart {})}, &Arc::new(ScriptAction::ScriptError {})), _default::Vec(&string_of("pd-07-memory-keep-invalid"), &Arc::new(Decision::MemoryKeep {}), &string_of("invalid_shape"), &set!{}, &int!(0), &int!(1), &set!{Arc::new(Decision::MemoryKeep {})}, &Arc::new(ScriptAction::InvalidShape {})), _default::Vec(&string_of("pd-08-ask-first-timeout"), &Arc::new(Decision::AskFirst {}), &string_of("timeout"), &set!{}, &int!(0), &int!(1), &set!{Arc::new(Decision::AskFirst {})}, &Arc::new(ScriptAction::ScriptTimeout {})), _default::Vec(&string_of("pd-09-open-q-error"), &Arc::new(Decision::OpenQuestion {}), &string_of("error"), &set!{}, &int!(0), &int!(1), &set!{Arc::new(Decision::OpenQuestion {})}, &Arc::new(ScriptAction::ScriptError {})), _default::Vec(&string_of("pd-10-unsure-wake-invalid"), &Arc::new(Decision::UnsureWake {}), &string_of("invalid_shape"), &set!{}, &int!(0), &int!(1), &set!{Arc::new(Decision::UnsureWake {})}, &Arc::new(ScriptAction::InvalidShape {})), _default::Vec(&string_of("pd-11-skill-choice-timeout"), &Arc::new(Decision::SkillChoice {}), &string_of("timeout"), &set!{}, &int!(0), &int!(1), &set!{Arc::new(Decision::SkillChoice {})}, &Arc::new(ScriptAction::ScriptTimeout {})), _default::Vec(&string_of("pd-12-undeclared-delegate"), &Arc::new(Decision::HostedAllowed {}), &string_of("undeclared_delegate"), &set!{}, &int!(0), &int!(1), &set!{Arc::new(Decision::HostedAllowed {})}, &Arc::new(ScriptAction::DelegateTarget {
                            target: Arc::new(Decision::TurnAccess {}),
                            childResult: ok.clone()
                        })), _default::Vec(&string_of("pd-13-depth-exceeded"), &Arc::new(Decision::HostedAllowed {}), &string_of("depth_exceeded"), &set!{Arc::new(Decision::OpenQuestion {})}, &int!(0), &int!(0), &set!{Arc::new(Decision::HostedAllowed {})}, &Arc::new(ScriptAction::DelegateTarget {
                            target: Arc::new(Decision::OpenQuestion {}),
                            childResult: ok.clone()
                        })), _default::Vec(&string_of("pd-14-runtime-cycle"), &Arc::new(Decision::HostedAllowed {}), &string_of("runtime_cycle"), &set!{Arc::new(Decision::HostedAllowed {})}, &int!(0), &int!(1), &set!{Arc::new(Decision::HostedAllowed {})}, &Arc::new(ScriptAction::DelegateTarget {
                            target: Arc::new(Decision::HostedAllowed {}),
                            childResult: ok.clone()
                        })), _default::Vec(&string_of("pd-15-builtin-error-propagates"), &Arc::new(Decision::HostedAllowed {}), &string_of("builtin_error_no_override"), &set!{}, &int!(0), &int!(1), &set!{Arc::new(Decision::HostedAllowed {})}, &Arc::new(ScriptAction::DelegateBuiltin {
                            builtinAllowed: true,
                            hasOverride: false,
                            overrideInvalid: false,
                            builtinFailed: true,
                            nestedPropagated: false,
                            causeIsValueOrTypeError: false,
                            valueTag: string_of("allowed:true"),
                            restrictive: false
                        })), _default::Vec(&string_of("pd-16-builtin-bad-override"), &Arc::new(Decision::HostedAllowed {}), &string_of("builtin_bad_override"), &set!{}, &int!(0), &int!(1), &set!{Arc::new(Decision::HostedAllowed {})}, &Arc::new(ScriptAction::DelegateBuiltin {
                            builtinAllowed: true,
                            hasOverride: true,
                            overrideInvalid: true,
                            builtinFailed: false,
                            nestedPropagated: false,
                            causeIsValueOrTypeError: false,
                            valueTag: string_of("allowed:true"),
                            restrictive: false
                        })), _default::Vec(&string_of("pd-17-builtin-error-with-override"), &Arc::new(Decision::HostedAllowed {}), &string_of("builtin_error_with_override"), &set!{}, &int!(0), &int!(1), &set!{Arc::new(Decision::HostedAllowed {})}, &Arc::new(ScriptAction::DelegateBuiltin {
                            builtinAllowed: true,
                            hasOverride: true,
                            overrideInvalid: false,
                            builtinFailed: true,
                            nestedPropagated: false,
                            causeIsValueOrTypeError: false,
                            valueTag: string_of("allowed:true"),
                            restrictive: false
                        })), _default::Vec(&string_of("pd-18-undeclared-builtin"), &Arc::new(Decision::HostedAllowed {}), &string_of("undeclared_builtin"), &set!{}, &int!(0), &int!(1), &set!{Arc::new(Decision::HostedAllowed {})}, &Arc::new(ScriptAction::DelegateBuiltin {
                            builtinAllowed: false,
                            hasOverride: false,
                            overrideInvalid: false,
                            builtinFailed: true,
                            nestedPropagated: false,
                            causeIsValueOrTypeError: false,
                            valueTag: string_of("allowed:true"),
                            restrictive: false
                        })), _default::Vec(&string_of("pd-19-model-route-nested-builtin-error"), &Arc::new(Decision::ModelRoute {}), &string_of("model_route_nested_builtin_error"), &set!{}, &int!(0), &int!(1), &set!{Arc::new(Decision::ModelRoute {})}, &Arc::new(ScriptAction::DelegateBuiltin {
                            builtinAllowed: true,
                            hasOverride: true,
                            overrideInvalid: false,
                            builtinFailed: true,
                            nestedPropagated: true,
                            causeIsValueOrTypeError: false,
                            valueTag: string_of("local_only:not_kept"),
                            restrictive: true
                        })), _default::Vec(&string_of("pd-20-model-route-nested-value-error"), &Arc::new(Decision::ModelRoute {}), &string_of("model_route_nested_value_error"), &set!{}, &int!(0), &int!(1), &set!{Arc::new(Decision::ModelRoute {})}, &Arc::new(ScriptAction::DelegateBuiltin {
                            builtinAllowed: true,
                            hasOverride: true,
                            overrideInvalid: false,
                            builtinFailed: true,
                            nestedPropagated: true,
                            causeIsValueOrTypeError: true,
                            valueTag: string_of("local_only:not_kept"),
                            restrictive: true
                        })), _default::Vec(&string_of("pd-21-builtin-depth-exceeded"), &Arc::new(Decision::HostedAllowed {}), &string_of("builtin_depth_exceeded"), &set!{}, &int!(0), &int!(0), &set!{Arc::new(Decision::HostedAllowed {})}, &Arc::new(ScriptAction::DelegateBuiltin {
                            builtinAllowed: true,
                            hasOverride: false,
                            overrideInvalid: false,
                            builtinFailed: true,
                            nestedPropagated: false,
                            causeIsValueOrTypeError: false,
                            valueTag: string_of("allowed:true"),
                            restrictive: false
                        })), _default::Vec(&string_of("pd-22-caught-guard-violation"), &Arc::new(Decision::HostedAllowed {}), &string_of("caught_guard_violation"), &set!{}, &int!(0), &int!(1), &set!{Arc::new(Decision::HostedAllowed {})}, &Arc::new(ScriptAction::CaughtGuardViolation {
                            valueTag: string_of("allowed:true")
                        }))]
        }
    }

    /// PolicyDelegation.dfy(27,3)
    #[derive(Clone)]
    pub enum Decision {
        TurnAccess {},
        HostedAllowed {},
        ModelRoute {},
        MemoryReads {},
        MemoryVisibility {},
        MemoryStart {},
        MemoryKeep {},
        AskFirst {},
        OpenQuestion {},
        UnsureWake {},
        SkillChoice {}
    }

    impl Decision {}

    impl Debug
        for Decision {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Decision {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Decision::TurnAccess{} => {
                    write!(_formatter, "PolicyDelegation.Decision.TurnAccess")?;
                    Ok(())
                },
                Decision::HostedAllowed{} => {
                    write!(_formatter, "PolicyDelegation.Decision.HostedAllowed")?;
                    Ok(())
                },
                Decision::ModelRoute{} => {
                    write!(_formatter, "PolicyDelegation.Decision.ModelRoute")?;
                    Ok(())
                },
                Decision::MemoryReads{} => {
                    write!(_formatter, "PolicyDelegation.Decision.MemoryReads")?;
                    Ok(())
                },
                Decision::MemoryVisibility{} => {
                    write!(_formatter, "PolicyDelegation.Decision.MemoryVisibility")?;
                    Ok(())
                },
                Decision::MemoryStart{} => {
                    write!(_formatter, "PolicyDelegation.Decision.MemoryStart")?;
                    Ok(())
                },
                Decision::MemoryKeep{} => {
                    write!(_formatter, "PolicyDelegation.Decision.MemoryKeep")?;
                    Ok(())
                },
                Decision::AskFirst{} => {
                    write!(_formatter, "PolicyDelegation.Decision.AskFirst")?;
                    Ok(())
                },
                Decision::OpenQuestion{} => {
                    write!(_formatter, "PolicyDelegation.Decision.OpenQuestion")?;
                    Ok(())
                },
                Decision::UnsureWake{} => {
                    write!(_formatter, "PolicyDelegation.Decision.UnsureWake")?;
                    Ok(())
                },
                Decision::SkillChoice{} => {
                    write!(_formatter, "PolicyDelegation.Decision.SkillChoice")?;
                    Ok(())
                },
            }
        }
    }

    impl Decision {
        /// Enumerates all possible values of Decision
        pub fn _AllSingletonConstructors() -> SequenceIter<Arc<Decision>> {
            seq![Arc::new(Decision::TurnAccess {}), Arc::new(Decision::HostedAllowed {}), Arc::new(Decision::ModelRoute {}), Arc::new(Decision::MemoryReads {}), Arc::new(Decision::MemoryVisibility {}), Arc::new(Decision::MemoryStart {}), Arc::new(Decision::MemoryKeep {}), Arc::new(Decision::AskFirst {}), Arc::new(Decision::OpenQuestion {}), Arc::new(Decision::UnsureWake {}), Arc::new(Decision::SkillChoice {})].iter()
        }
    }

    impl PartialEq
        for Decision {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Decision::TurnAccess{}, Decision::TurnAccess{}) => {
                    true
                },
                (Decision::HostedAllowed{}, Decision::HostedAllowed{}) => {
                    true
                },
                (Decision::ModelRoute{}, Decision::ModelRoute{}) => {
                    true
                },
                (Decision::MemoryReads{}, Decision::MemoryReads{}) => {
                    true
                },
                (Decision::MemoryVisibility{}, Decision::MemoryVisibility{}) => {
                    true
                },
                (Decision::MemoryStart{}, Decision::MemoryStart{}) => {
                    true
                },
                (Decision::MemoryKeep{}, Decision::MemoryKeep{}) => {
                    true
                },
                (Decision::AskFirst{}, Decision::AskFirst{}) => {
                    true
                },
                (Decision::OpenQuestion{}, Decision::OpenQuestion{}) => {
                    true
                },
                (Decision::UnsureWake{}, Decision::UnsureWake{}) => {
                    true
                },
                (Decision::SkillChoice{}, Decision::SkillChoice{}) => {
                    true
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Decision {}

    impl Hash
        for Decision {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Decision::TurnAccess{} => {
                    
                },
                Decision::HostedAllowed{} => {
                    
                },
                Decision::ModelRoute{} => {
                    
                },
                Decision::MemoryReads{} => {
                    
                },
                Decision::MemoryVisibility{} => {
                    
                },
                Decision::MemoryStart{} => {
                    
                },
                Decision::MemoryKeep{} => {
                    
                },
                Decision::AskFirst{} => {
                    
                },
                Decision::OpenQuestion{} => {
                    
                },
                Decision::UnsureWake{} => {
                    
                },
                Decision::SkillChoice{} => {
                    
                },
            }
        }
    }

    impl AsRef<Decision>
        for Decision {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// PolicyDelegation.dfy(55,3)
    #[derive(Clone)]
    pub enum Outcome {
        Decided {
            valueTag: Sequence<DafnyChar>,
            isMostRestrictive: bool
        },
        NeedsConfirmation {},
        PropagatedBuiltinError {}
    }

    impl Outcome {
        /// Gets the field valueTag for all enum members which have it
        pub fn valueTag(&self) -> &Sequence<DafnyChar> {
            match self {
                Outcome::Decided{valueTag, isMostRestrictive, } => valueTag,
                Outcome::NeedsConfirmation{} => panic!("field does not exist on this variant"),
                Outcome::PropagatedBuiltinError{} => panic!("field does not exist on this variant"),
            }
        }
        /// Gets the field isMostRestrictive for all enum members which have it
        pub fn isMostRestrictive(&self) -> &bool {
            match self {
                Outcome::Decided{valueTag, isMostRestrictive, } => isMostRestrictive,
                Outcome::NeedsConfirmation{} => panic!("field does not exist on this variant"),
                Outcome::PropagatedBuiltinError{} => panic!("field does not exist on this variant"),
            }
        }
    }

    impl Debug
        for Outcome {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Outcome {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Outcome::Decided{valueTag, isMostRestrictive, } => {
                    write!(_formatter, "PolicyDelegation.Outcome.Decided(")?;
                    DafnyPrint::fmt_print(valueTag, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(isMostRestrictive, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
                Outcome::NeedsConfirmation{} => {
                    write!(_formatter, "PolicyDelegation.Outcome.NeedsConfirmation")?;
                    Ok(())
                },
                Outcome::PropagatedBuiltinError{} => {
                    write!(_formatter, "PolicyDelegation.Outcome.PropagatedBuiltinError")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for Outcome {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Outcome::Decided{valueTag, isMostRestrictive, }, Outcome::Decided{valueTag: _2_valueTag, isMostRestrictive: _2_isMostRestrictive, }) => {
                    valueTag == _2_valueTag && isMostRestrictive == _2_isMostRestrictive
                },
                (Outcome::NeedsConfirmation{}, Outcome::NeedsConfirmation{}) => {
                    true
                },
                (Outcome::PropagatedBuiltinError{}, Outcome::PropagatedBuiltinError{}) => {
                    true
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Outcome {}

    impl Hash
        for Outcome {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Outcome::Decided{valueTag, isMostRestrictive, } => {
                    Hash::hash(valueTag, _state);
                    Hash::hash(isMostRestrictive, _state)
                },
                Outcome::NeedsConfirmation{} => {
                    
                },
                Outcome::PropagatedBuiltinError{} => {
                    
                },
            }
        }
    }

    impl AsRef<Outcome>
        for Outcome {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// PolicyDelegation.dfy(77,3)
    #[derive(Clone)]
    pub enum ScriptAction {
        ReturnValid {
            valueTag: Sequence<DafnyChar>,
            restrictive: bool
        },
        ReturnNeedsConfirmation {},
        ScriptTimeout {},
        ScriptError {},
        InvalidShape {},
        CaughtGuardViolation {
            valueTag: Sequence<DafnyChar>
        },
        DelegateBuiltin {
            builtinAllowed: bool,
            hasOverride: bool,
            overrideInvalid: bool,
            builtinFailed: bool,
            nestedPropagated: bool,
            causeIsValueOrTypeError: bool,
            valueTag: Sequence<DafnyChar>,
            restrictive: bool
        },
        DelegateTarget {
            target: Arc<Decision>,
            childResult: Arc<Outcome>
        }
    }

    impl ScriptAction {
        /// Gets the field valueTag for all enum members which have it
        pub fn valueTag(&self) -> &Sequence<DafnyChar> {
            match self {
                ScriptAction::ReturnValid{valueTag, restrictive, } => valueTag,
                ScriptAction::ReturnNeedsConfirmation{} => panic!("field does not exist on this variant"),
                ScriptAction::ScriptTimeout{} => panic!("field does not exist on this variant"),
                ScriptAction::ScriptError{} => panic!("field does not exist on this variant"),
                ScriptAction::InvalidShape{} => panic!("field does not exist on this variant"),
                ScriptAction::CaughtGuardViolation{valueTag, } => valueTag,
                ScriptAction::DelegateBuiltin{builtinAllowed, hasOverride, overrideInvalid, builtinFailed, nestedPropagated, causeIsValueOrTypeError, valueTag, restrictive, } => valueTag,
                ScriptAction::DelegateTarget{target, childResult, } => panic!("field does not exist on this variant"),
            }
        }
        /// Gets the field restrictive for all enum members which have it
        pub fn restrictive(&self) -> &bool {
            match self {
                ScriptAction::ReturnValid{valueTag, restrictive, } => restrictive,
                ScriptAction::ReturnNeedsConfirmation{} => panic!("field does not exist on this variant"),
                ScriptAction::ScriptTimeout{} => panic!("field does not exist on this variant"),
                ScriptAction::ScriptError{} => panic!("field does not exist on this variant"),
                ScriptAction::InvalidShape{} => panic!("field does not exist on this variant"),
                ScriptAction::CaughtGuardViolation{valueTag, } => panic!("field does not exist on this variant"),
                ScriptAction::DelegateBuiltin{builtinAllowed, hasOverride, overrideInvalid, builtinFailed, nestedPropagated, causeIsValueOrTypeError, valueTag, restrictive, } => restrictive,
                ScriptAction::DelegateTarget{target, childResult, } => panic!("field does not exist on this variant"),
            }
        }
        /// Gets the field builtinAllowed for all enum members which have it
        pub fn builtinAllowed(&self) -> &bool {
            match self {
                ScriptAction::ReturnValid{valueTag, restrictive, } => panic!("field does not exist on this variant"),
                ScriptAction::ReturnNeedsConfirmation{} => panic!("field does not exist on this variant"),
                ScriptAction::ScriptTimeout{} => panic!("field does not exist on this variant"),
                ScriptAction::ScriptError{} => panic!("field does not exist on this variant"),
                ScriptAction::InvalidShape{} => panic!("field does not exist on this variant"),
                ScriptAction::CaughtGuardViolation{valueTag, } => panic!("field does not exist on this variant"),
                ScriptAction::DelegateBuiltin{builtinAllowed, hasOverride, overrideInvalid, builtinFailed, nestedPropagated, causeIsValueOrTypeError, valueTag, restrictive, } => builtinAllowed,
                ScriptAction::DelegateTarget{target, childResult, } => panic!("field does not exist on this variant"),
            }
        }
        /// Gets the field hasOverride for all enum members which have it
        pub fn hasOverride(&self) -> &bool {
            match self {
                ScriptAction::ReturnValid{valueTag, restrictive, } => panic!("field does not exist on this variant"),
                ScriptAction::ReturnNeedsConfirmation{} => panic!("field does not exist on this variant"),
                ScriptAction::ScriptTimeout{} => panic!("field does not exist on this variant"),
                ScriptAction::ScriptError{} => panic!("field does not exist on this variant"),
                ScriptAction::InvalidShape{} => panic!("field does not exist on this variant"),
                ScriptAction::CaughtGuardViolation{valueTag, } => panic!("field does not exist on this variant"),
                ScriptAction::DelegateBuiltin{builtinAllowed, hasOverride, overrideInvalid, builtinFailed, nestedPropagated, causeIsValueOrTypeError, valueTag, restrictive, } => hasOverride,
                ScriptAction::DelegateTarget{target, childResult, } => panic!("field does not exist on this variant"),
            }
        }
        /// Gets the field overrideInvalid for all enum members which have it
        pub fn overrideInvalid(&self) -> &bool {
            match self {
                ScriptAction::ReturnValid{valueTag, restrictive, } => panic!("field does not exist on this variant"),
                ScriptAction::ReturnNeedsConfirmation{} => panic!("field does not exist on this variant"),
                ScriptAction::ScriptTimeout{} => panic!("field does not exist on this variant"),
                ScriptAction::ScriptError{} => panic!("field does not exist on this variant"),
                ScriptAction::InvalidShape{} => panic!("field does not exist on this variant"),
                ScriptAction::CaughtGuardViolation{valueTag, } => panic!("field does not exist on this variant"),
                ScriptAction::DelegateBuiltin{builtinAllowed, hasOverride, overrideInvalid, builtinFailed, nestedPropagated, causeIsValueOrTypeError, valueTag, restrictive, } => overrideInvalid,
                ScriptAction::DelegateTarget{target, childResult, } => panic!("field does not exist on this variant"),
            }
        }
        /// Gets the field builtinFailed for all enum members which have it
        pub fn builtinFailed(&self) -> &bool {
            match self {
                ScriptAction::ReturnValid{valueTag, restrictive, } => panic!("field does not exist on this variant"),
                ScriptAction::ReturnNeedsConfirmation{} => panic!("field does not exist on this variant"),
                ScriptAction::ScriptTimeout{} => panic!("field does not exist on this variant"),
                ScriptAction::ScriptError{} => panic!("field does not exist on this variant"),
                ScriptAction::InvalidShape{} => panic!("field does not exist on this variant"),
                ScriptAction::CaughtGuardViolation{valueTag, } => panic!("field does not exist on this variant"),
                ScriptAction::DelegateBuiltin{builtinAllowed, hasOverride, overrideInvalid, builtinFailed, nestedPropagated, causeIsValueOrTypeError, valueTag, restrictive, } => builtinFailed,
                ScriptAction::DelegateTarget{target, childResult, } => panic!("field does not exist on this variant"),
            }
        }
        /// Gets the field nestedPropagated for all enum members which have it
        pub fn nestedPropagated(&self) -> &bool {
            match self {
                ScriptAction::ReturnValid{valueTag, restrictive, } => panic!("field does not exist on this variant"),
                ScriptAction::ReturnNeedsConfirmation{} => panic!("field does not exist on this variant"),
                ScriptAction::ScriptTimeout{} => panic!("field does not exist on this variant"),
                ScriptAction::ScriptError{} => panic!("field does not exist on this variant"),
                ScriptAction::InvalidShape{} => panic!("field does not exist on this variant"),
                ScriptAction::CaughtGuardViolation{valueTag, } => panic!("field does not exist on this variant"),
                ScriptAction::DelegateBuiltin{builtinAllowed, hasOverride, overrideInvalid, builtinFailed, nestedPropagated, causeIsValueOrTypeError, valueTag, restrictive, } => nestedPropagated,
                ScriptAction::DelegateTarget{target, childResult, } => panic!("field does not exist on this variant"),
            }
        }
        /// Gets the field causeIsValueOrTypeError for all enum members which have it
        pub fn causeIsValueOrTypeError(&self) -> &bool {
            match self {
                ScriptAction::ReturnValid{valueTag, restrictive, } => panic!("field does not exist on this variant"),
                ScriptAction::ReturnNeedsConfirmation{} => panic!("field does not exist on this variant"),
                ScriptAction::ScriptTimeout{} => panic!("field does not exist on this variant"),
                ScriptAction::ScriptError{} => panic!("field does not exist on this variant"),
                ScriptAction::InvalidShape{} => panic!("field does not exist on this variant"),
                ScriptAction::CaughtGuardViolation{valueTag, } => panic!("field does not exist on this variant"),
                ScriptAction::DelegateBuiltin{builtinAllowed, hasOverride, overrideInvalid, builtinFailed, nestedPropagated, causeIsValueOrTypeError, valueTag, restrictive, } => causeIsValueOrTypeError,
                ScriptAction::DelegateTarget{target, childResult, } => panic!("field does not exist on this variant"),
            }
        }
        /// Gets the field target for all enum members which have it
        pub fn target(&self) -> &Arc<Decision> {
            match self {
                ScriptAction::ReturnValid{valueTag, restrictive, } => panic!("field does not exist on this variant"),
                ScriptAction::ReturnNeedsConfirmation{} => panic!("field does not exist on this variant"),
                ScriptAction::ScriptTimeout{} => panic!("field does not exist on this variant"),
                ScriptAction::ScriptError{} => panic!("field does not exist on this variant"),
                ScriptAction::InvalidShape{} => panic!("field does not exist on this variant"),
                ScriptAction::CaughtGuardViolation{valueTag, } => panic!("field does not exist on this variant"),
                ScriptAction::DelegateBuiltin{builtinAllowed, hasOverride, overrideInvalid, builtinFailed, nestedPropagated, causeIsValueOrTypeError, valueTag, restrictive, } => panic!("field does not exist on this variant"),
                ScriptAction::DelegateTarget{target, childResult, } => target,
            }
        }
        /// Gets the field childResult for all enum members which have it
        pub fn childResult(&self) -> &Arc<Outcome> {
            match self {
                ScriptAction::ReturnValid{valueTag, restrictive, } => panic!("field does not exist on this variant"),
                ScriptAction::ReturnNeedsConfirmation{} => panic!("field does not exist on this variant"),
                ScriptAction::ScriptTimeout{} => panic!("field does not exist on this variant"),
                ScriptAction::ScriptError{} => panic!("field does not exist on this variant"),
                ScriptAction::InvalidShape{} => panic!("field does not exist on this variant"),
                ScriptAction::CaughtGuardViolation{valueTag, } => panic!("field does not exist on this variant"),
                ScriptAction::DelegateBuiltin{builtinAllowed, hasOverride, overrideInvalid, builtinFailed, nestedPropagated, causeIsValueOrTypeError, valueTag, restrictive, } => panic!("field does not exist on this variant"),
                ScriptAction::DelegateTarget{target, childResult, } => childResult,
            }
        }
    }

    impl Debug
        for ScriptAction {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for ScriptAction {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                ScriptAction::ReturnValid{valueTag, restrictive, } => {
                    write!(_formatter, "PolicyDelegation.ScriptAction.ReturnValid(")?;
                    DafnyPrint::fmt_print(valueTag, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(restrictive, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
                ScriptAction::ReturnNeedsConfirmation{} => {
                    write!(_formatter, "PolicyDelegation.ScriptAction.ReturnNeedsConfirmation")?;
                    Ok(())
                },
                ScriptAction::ScriptTimeout{} => {
                    write!(_formatter, "PolicyDelegation.ScriptAction.ScriptTimeout")?;
                    Ok(())
                },
                ScriptAction::ScriptError{} => {
                    write!(_formatter, "PolicyDelegation.ScriptAction.ScriptError")?;
                    Ok(())
                },
                ScriptAction::InvalidShape{} => {
                    write!(_formatter, "PolicyDelegation.ScriptAction.InvalidShape")?;
                    Ok(())
                },
                ScriptAction::CaughtGuardViolation{valueTag, } => {
                    write!(_formatter, "PolicyDelegation.ScriptAction.CaughtGuardViolation(")?;
                    DafnyPrint::fmt_print(valueTag, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
                ScriptAction::DelegateBuiltin{builtinAllowed, hasOverride, overrideInvalid, builtinFailed, nestedPropagated, causeIsValueOrTypeError, valueTag, restrictive, } => {
                    write!(_formatter, "PolicyDelegation.ScriptAction.DelegateBuiltin(")?;
                    DafnyPrint::fmt_print(builtinAllowed, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(hasOverride, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(overrideInvalid, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(builtinFailed, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(nestedPropagated, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(causeIsValueOrTypeError, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(valueTag, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(restrictive, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
                ScriptAction::DelegateTarget{target, childResult, } => {
                    write!(_formatter, "PolicyDelegation.ScriptAction.DelegateTarget(")?;
                    DafnyPrint::fmt_print(target, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(childResult, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for ScriptAction {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (ScriptAction::ReturnValid{valueTag, restrictive, }, ScriptAction::ReturnValid{valueTag: _2_valueTag, restrictive: _2_restrictive, }) => {
                    valueTag == _2_valueTag && restrictive == _2_restrictive
                },
                (ScriptAction::ReturnNeedsConfirmation{}, ScriptAction::ReturnNeedsConfirmation{}) => {
                    true
                },
                (ScriptAction::ScriptTimeout{}, ScriptAction::ScriptTimeout{}) => {
                    true
                },
                (ScriptAction::ScriptError{}, ScriptAction::ScriptError{}) => {
                    true
                },
                (ScriptAction::InvalidShape{}, ScriptAction::InvalidShape{}) => {
                    true
                },
                (ScriptAction::CaughtGuardViolation{valueTag, }, ScriptAction::CaughtGuardViolation{valueTag: _2_valueTag, }) => {
                    valueTag == _2_valueTag
                },
                (ScriptAction::DelegateBuiltin{builtinAllowed, hasOverride, overrideInvalid, builtinFailed, nestedPropagated, causeIsValueOrTypeError, valueTag, restrictive, }, ScriptAction::DelegateBuiltin{builtinAllowed: _2_builtinAllowed, hasOverride: _2_hasOverride, overrideInvalid: _2_overrideInvalid, builtinFailed: _2_builtinFailed, nestedPropagated: _2_nestedPropagated, causeIsValueOrTypeError: _2_causeIsValueOrTypeError, valueTag: _2_valueTag, restrictive: _2_restrictive, }) => {
                    builtinAllowed == _2_builtinAllowed && hasOverride == _2_hasOverride && overrideInvalid == _2_overrideInvalid && builtinFailed == _2_builtinFailed && nestedPropagated == _2_nestedPropagated && causeIsValueOrTypeError == _2_causeIsValueOrTypeError && valueTag == _2_valueTag && restrictive == _2_restrictive
                },
                (ScriptAction::DelegateTarget{target, childResult, }, ScriptAction::DelegateTarget{target: _2_target, childResult: _2_childResult, }) => {
                    target == _2_target && childResult == _2_childResult
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for ScriptAction {}

    impl Hash
        for ScriptAction {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                ScriptAction::ReturnValid{valueTag, restrictive, } => {
                    Hash::hash(valueTag, _state);
                    Hash::hash(restrictive, _state)
                },
                ScriptAction::ReturnNeedsConfirmation{} => {
                    
                },
                ScriptAction::ScriptTimeout{} => {
                    
                },
                ScriptAction::ScriptError{} => {
                    
                },
                ScriptAction::InvalidShape{} => {
                    
                },
                ScriptAction::CaughtGuardViolation{valueTag, } => {
                    Hash::hash(valueTag, _state)
                },
                ScriptAction::DelegateBuiltin{builtinAllowed, hasOverride, overrideInvalid, builtinFailed, nestedPropagated, causeIsValueOrTypeError, valueTag, restrictive, } => {
                    Hash::hash(builtinAllowed, _state);
                    Hash::hash(hasOverride, _state);
                    Hash::hash(overrideInvalid, _state);
                    Hash::hash(builtinFailed, _state);
                    Hash::hash(nestedPropagated, _state);
                    Hash::hash(causeIsValueOrTypeError, _state);
                    Hash::hash(valueTag, _state);
                    Hash::hash(restrictive, _state)
                },
                ScriptAction::DelegateTarget{target, childResult, } => {
                    Hash::hash(target, _state);
                    Hash::hash(childResult, _state)
                },
            }
        }
    }

    impl AsRef<ScriptAction>
        for ScriptAction {
        fn as_ref(&self) -> &Self {
            self
        }
    }
}
/// Reauth.dfy(4,1)
pub mod Reauth {
    pub use ::std::sync::Arc;
    pub use ::dafny_runtime::_System::nat;
    pub use crate::Demotion::OptNat;
    pub use ::dafny_runtime::int;
    pub use crate::Demotion::OptNat::NoNat;
    pub use crate::Demotion::OptNat::SomeNat;
    pub use ::std::fmt::Debug;
    pub use ::std::fmt::Formatter;
    pub use ::std::fmt::Result;
    pub use ::dafny_runtime::DafnyPrint;
    pub use ::dafny_runtime::SequenceIter;
    pub use ::dafny_runtime::seq;
    pub use ::std::cmp::PartialEq;
    pub use ::std::cmp::Eq;
    pub use ::std::hash::Hash;
    pub use ::std::hash::Hasher;
    pub use ::std::convert::AsRef;

    pub struct _default {}

    impl _default {
        /// Reauth.dfy(9,3)
        pub fn Effective(slot: &Arc<Slot>, current: &nat) -> bool {
            slot.identified().clone() && slot.generation().clone() == current.clone()
        }
        /// Reauth.dfy(14,3)
        pub fn Accepted(current: &nat, how: &Arc<Method>, score: &Arc<OptNat>, minimum: &nat, demoteBelow: &nat) -> bool {
            if current.clone() == int!(0) {
                matches!(score.as_ref(), NoNat{ .. }) || score.v().clone() <= int!(1000) && score.v().clone() >= minimum.clone()
            } else {
                (how.clone() == Arc::new(Method::Voice {}) || how.clone() == Arc::new(Method::Both {})) && matches!(score.as_ref(), SomeNat{ .. }) && score.v().clone() <= int!(1000) && score.v().clone() >= _default::RecoveryFloor() && score.v().clone() >= minimum.clone() && score.v().clone() >= demoteBelow.clone()
            }
        }
        /// Reauth.dfy(20,3)
        pub fn Identify(prior: &Arc<Slot>, current: &nat, how: &Arc<Method>, score: &Arc<OptNat>, minimum: &nat, demoteBelow: &nat) -> Arc<Slot> {
            if _default::Accepted(current, how, score, minimum, demoteBelow) {
                Arc::new(Slot::Slot {
                        identified: true,
                        generation: current.clone()
                    })
            } else {
                prior.clone()
            }
        }
        /// Reauth.dfy(13,3)
        pub fn RecoveryFloor() -> nat {
            int!(600)
        }
    }

    /// Reauth.dfy(6,3)
    #[derive(Clone)]
    pub enum Method {
        Account {},
        Voice {},
        Both {}
    }

    impl Method {}

    impl Debug
        for Method {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Method {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Method::Account{} => {
                    write!(_formatter, "Reauth.Method.Account")?;
                    Ok(())
                },
                Method::Voice{} => {
                    write!(_formatter, "Reauth.Method.Voice")?;
                    Ok(())
                },
                Method::Both{} => {
                    write!(_formatter, "Reauth.Method.Both")?;
                    Ok(())
                },
            }
        }
    }

    impl Method {
        /// Enumerates all possible values of Method
        pub fn _AllSingletonConstructors() -> SequenceIter<Arc<Method>> {
            seq![Arc::new(Method::Account {}), Arc::new(Method::Voice {}), Arc::new(Method::Both {})].iter()
        }
    }

    impl PartialEq
        for Method {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Method::Account{}, Method::Account{}) => {
                    true
                },
                (Method::Voice{}, Method::Voice{}) => {
                    true
                },
                (Method::Both{}, Method::Both{}) => {
                    true
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Method {}

    impl Hash
        for Method {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Method::Account{} => {
                    
                },
                Method::Voice{} => {
                    
                },
                Method::Both{} => {
                    
                },
            }
        }
    }

    impl AsRef<Method>
        for Method {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Reauth.dfy(7,3)
    #[derive(Clone)]
    pub enum Slot {
        Slot {
            identified: bool,
            generation: nat
        }
    }

    impl Slot {
        /// Returns a borrow of the field identified
        pub fn identified(&self) -> &bool {
            match self {
                Slot::Slot{identified, generation, } => identified,
            }
        }
        /// Returns a borrow of the field generation
        pub fn generation(&self) -> &nat {
            match self {
                Slot::Slot{identified, generation, } => generation,
            }
        }
    }

    impl Debug
        for Slot {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Slot {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Slot::Slot{identified, generation, } => {
                    write!(_formatter, "Reauth.Slot.Slot(")?;
                    DafnyPrint::fmt_print(identified, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(generation, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for Slot {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Slot::Slot{identified, generation, }, Slot::Slot{identified: _2_identified, generation: _2_generation, }) => {
                    identified == _2_identified && generation == _2_generation
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Slot {}

    impl Hash
        for Slot {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Slot::Slot{identified, generation, } => {
                    Hash::hash(identified, _state);
                    Hash::hash(generation, _state)
                },
            }
        }
    }

    impl AsRef<Slot>
        for Slot {
        fn as_ref(&self) -> &Self {
            self
        }
    }
}
/// SandboxBudget.dfy(25,1)
pub mod SandboxBudget {
    pub use ::std::sync::Arc;
    pub use ::dafny_runtime::int;
    pub use crate::SandboxBudget::Abort::NoAbort;
    pub use crate::SandboxBudget::Op::Call;
    pub use ::dafny_runtime::_System::nat;
    pub use ::dafny_runtime::DafnyInt;
    pub use crate::SandboxBudget::Op::Sleep;
    pub use ::dafny_runtime::Sequence;
    pub use ::dafny_runtime::seq;
    pub use ::dafny_runtime::DafnyChar;
    pub use ::dafny_runtime::string_of;
    pub use ::std::marker::Sync;
    pub use ::std::marker::Send;
    pub use ::dafny_runtime::integer_range;
    pub use ::dafny_runtime::Zero;
    pub use crate::SandboxBudget::Code::ToolCallLimit;
    pub use crate::SandboxBudget::Code::SleepLimit;
    pub use ::dafny_runtime::euclidian_modulo;
    pub use ::dafny_runtime::euclidian_division;
    pub use ::std::fmt::Debug;
    pub use ::std::fmt::Formatter;
    pub use ::std::fmt::Result;
    pub use ::dafny_runtime::DafnyPrint;
    pub use ::std::cmp::PartialEq;
    pub use ::std::cmp::Eq;
    pub use ::std::hash::Hash;
    pub use ::std::hash::Hasher;
    pub use ::std::convert::AsRef;
    pub use ::dafny_runtime::SequenceIter;

    pub struct _default {}

    impl _default {
        /// SandboxBudget.dfy(31,3)
        pub fn ValidLimits(lim: &Arc<Limits>) -> bool {
            int!(0) < lim.maxSleepMs().clone() && int!(0) < lim.maxRuntimeMs().clone()
        }
        /// SandboxBudget.dfy(53,3)
        pub fn CheckAbort(lim: &Arc<Limits>, s: &Arc<State>) -> (Arc<State>, bool) {
            let mut _source0: Arc<Abort> = s.abort().clone();
            if matches!((&_source0).as_ref(), NoAbort{ .. }) {
                if lim.maxRuntimeMs().clone() < s.elapsedMs().clone() {
                    (
                        {
                            let __pat_let0_0: Arc<State> = s.clone();
                            {
                                let _dt__update__tmp_h0: Arc<State> = __pat_let0_0.clone();
                                {
                                    let __pat_let1_0: Arc<Abort> = Arc::new(Abort::Aborted {
                                                code: Arc::new(Code::RuntimeLimit {})
                                            });
                                    {
                                        let _dt__update_habort_h0: Arc<Abort> = __pat_let1_0.clone();
                                        Arc::new(State::State {
                                                calls: _dt__update__tmp_h0.calls().clone(),
                                                sleepMs: _dt__update__tmp_h0.sleepMs().clone(),
                                                elapsedMs: _dt__update__tmp_h0.elapsedMs().clone(),
                                                abort: _dt__update_habort_h0.clone()
                                            })
                                    }
                                }
                            }
                        },
                        false
                    )
                } else {
                    (
                        s.clone(),
                        true
                    )
                }
            } else {
                let mut ___mcc_h0: Arc<Code> = _source0.code().clone();
                (
                    s.clone(),
                    false
                )
            }
        }
        /// SandboxBudget.dfy(63,3)
        pub fn Step(lim: &Arc<Limits>, s: &Arc<State>, op: &Arc<Op>) -> (Arc<State>, bool) {
            let mut _source0: Arc<Op> = op.clone();
            if matches!((&_source0).as_ref(), Call{ .. }) {
                let mut ___mcc_h0: nat = _source0.durMs().clone();
                let mut durMs: nat = ___mcc_h0.clone();
                let mut __let_tmp_rhs0: (Arc<State>, bool) = _default::CheckAbort(lim, s);
                let mut s1: Arc<State> = __let_tmp_rhs0.0.clone();
                let mut ok1: bool = __let_tmp_rhs0.1.clone();
                if !ok1 {
                    (
                        s1.clone(),
                        false
                    )
                } else {
                    if s1.calls().clone() >= lim.maxCalls().clone() {
                        (
                            {
                                let __pat_let2_0: Arc<State> = s1.clone();
                                {
                                    let _dt__update__tmp_h1: Arc<State> = __pat_let2_0.clone();
                                    {
                                        let __pat_let3_0: Arc<Abort> = Arc::new(Abort::Aborted {
                                                    code: Arc::new(Code::ToolCallLimit {})
                                                });
                                        {
                                            let _dt__update_habort_h0: Arc<Abort> = __pat_let3_0.clone();
                                            Arc::new(State::State {
                                                    calls: _dt__update__tmp_h1.calls().clone(),
                                                    sleepMs: _dt__update__tmp_h1.sleepMs().clone(),
                                                    elapsedMs: _dt__update__tmp_h1.elapsedMs().clone(),
                                                    abort: _dt__update_habort_h0.clone()
                                                })
                                        }
                                    }
                                }
                            },
                            false
                        )
                    } else {
                        let mut s2: Arc<State> = {
                                let __pat_let4_0: Arc<State> = s1.clone();
                                {
                                    let _dt__update__tmp_h2: Arc<State> = __pat_let4_0.clone();
                                    {
                                        let __pat_let5_0: DafnyInt = s1.elapsedMs().clone() + durMs.clone();
                                        {
                                            let _dt__update_helapsedMs_h1: nat = __pat_let5_0.clone();
                                            {
                                                let __pat_let6_0: DafnyInt = s1.calls().clone() + int!(1);
                                                {
                                                    let _dt__update_hcalls_h0: nat = __pat_let6_0.clone();
                                                    Arc::new(State::State {
                                                            calls: _dt__update_hcalls_h0.clone(),
                                                            sleepMs: _dt__update__tmp_h2.sleepMs().clone(),
                                                            elapsedMs: _dt__update_helapsedMs_h1.clone(),
                                                            abort: _dt__update__tmp_h2.abort().clone()
                                                        })
                                                }
                                            }
                                        }
                                    }
                                }
                            };
                        _default::CheckAbort(lim, &s2)
                    }
                }
            } else {
                if matches!((&_source0).as_ref(), Sleep{ .. }) {
                    let mut ___mcc_h1: nat = _source0.ms().clone();
                    let mut ms: nat = ___mcc_h1.clone();
                    let mut __let_tmp_rhs1: (Arc<State>, bool) = _default::CheckAbort(lim, s);
                    let mut s1: Arc<State> = __let_tmp_rhs1.0.clone();
                    let mut ok1: bool = __let_tmp_rhs1.1.clone();
                    if !ok1 {
                        (
                            s1.clone(),
                            false
                        )
                    } else {
                        if lim.maxSleepMs().clone() < ms.clone() {
                            (
                                {
                                    let __pat_let7_0: Arc<State> = s1.clone();
                                    {
                                        let _dt__update__tmp_h3: Arc<State> = __pat_let7_0.clone();
                                        {
                                            let __pat_let8_0: Arc<Abort> = Arc::new(Abort::Aborted {
                                                        code: Arc::new(Code::SleepLimit {})
                                                    });
                                            {
                                                let _dt__update_habort_h1: Arc<Abort> = __pat_let8_0.clone();
                                                Arc::new(State::State {
                                                        calls: _dt__update__tmp_h3.calls().clone(),
                                                        sleepMs: _dt__update__tmp_h3.sleepMs().clone(),
                                                        elapsedMs: _dt__update__tmp_h3.elapsedMs().clone(),
                                                        abort: _dt__update_habort_h1.clone()
                                                    })
                                            }
                                        }
                                    }
                                },
                                false
                            )
                        } else {
                            if lim.maxRuntimeMs().clone() < s1.elapsedMs().clone() + ms.clone() {
                                (
                                    {
                                        let __pat_let9_0: Arc<State> = s1.clone();
                                        {
                                            let _dt__update__tmp_h4: Arc<State> = __pat_let9_0.clone();
                                            {
                                                let __pat_let10_0: Arc<Abort> = Arc::new(Abort::Aborted {
                                                            code: Arc::new(Code::RuntimeLimit {})
                                                        });
                                                {
                                                    let _dt__update_habort_h2: Arc<Abort> = __pat_let10_0.clone();
                                                    Arc::new(State::State {
                                                            calls: _dt__update__tmp_h4.calls().clone(),
                                                            sleepMs: _dt__update__tmp_h4.sleepMs().clone(),
                                                            elapsedMs: _dt__update__tmp_h4.elapsedMs().clone(),
                                                            abort: _dt__update_habort_h2.clone()
                                                        })
                                                }
                                            }
                                        }
                                    },
                                    false
                                )
                            } else {
                                let mut s2: Arc<State> = {
                                        let __pat_let11_0: Arc<State> = s1.clone();
                                        {
                                            let _dt__update__tmp_h5: Arc<State> = __pat_let11_0.clone();
                                            {
                                                let __pat_let12_0: DafnyInt = s1.sleepMs().clone() + ms.clone();
                                                {
                                                    let _dt__update_hsleepMs_h0: nat = __pat_let12_0.clone();
                                                    {
                                                        let __pat_let13_0: DafnyInt = s1.elapsedMs().clone() + ms.clone();
                                                        {
                                                            let _dt__update_helapsedMs_h2: nat = __pat_let13_0.clone();
                                                            Arc::new(State::State {
                                                                    calls: _dt__update__tmp_h5.calls().clone(),
                                                                    sleepMs: _dt__update_hsleepMs_h0.clone(),
                                                                    elapsedMs: _dt__update_helapsedMs_h2.clone(),
                                                                    abort: _dt__update__tmp_h5.abort().clone()
                                                                })
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    };
                                _default::CheckAbort(lim, &s2)
                            }
                        }
                    }
                } else {
                    let mut ___mcc_h2: nat = _source0.ms().clone();
                    let mut ms: nat = ___mcc_h2.clone();
                    (
                        {
                            let __pat_let14_0: Arc<State> = s.clone();
                            {
                                let _dt__update__tmp_h0: Arc<State> = __pat_let14_0.clone();
                                {
                                    let __pat_let15_0: DafnyInt = s.elapsedMs().clone() + ms.clone();
                                    {
                                        let _dt__update_helapsedMs_h0: nat = __pat_let15_0.clone();
                                        Arc::new(State::State {
                                                calls: _dt__update__tmp_h0.calls().clone(),
                                                sleepMs: _dt__update__tmp_h0.sleepMs().clone(),
                                                elapsedMs: _dt__update_helapsedMs_h0.clone(),
                                                abort: _dt__update__tmp_h0.abort().clone()
                                            })
                                    }
                                }
                            }
                        },
                        true
                    )
                }
            }
        }
        /// SandboxBudget.dfy(89,3)
        pub fn Run(lim: &Arc<Limits>, s: &Arc<State>, ops: &Sequence<Arc<Op>>) -> Arc<State> {
            let mut _r0 = lim.clone();
            let mut _r1 = s.clone();
            let mut _r2 = ops.clone();
            'TAIL_CALL_START: loop {
                let lim = _r0;
                let s = _r1;
                let ops = _r2;
                if ops.cardinality() == int!(0) {
                    return s.clone();
                } else {
                    let mut __let_tmp_rhs0: (Arc<State>, bool) = _default::Step(&lim, &s, &ops.get(&int!(0)));
                    let mut s1: Arc<State> = __let_tmp_rhs0.0.clone();
                    let mut _v1: bool = __let_tmp_rhs0.1.clone();
                    let mut _in0: Arc<Limits> = lim.clone();
                    let mut _in1: Arc<State> = s1.clone();
                    let mut _in2: Sequence<Arc<Op>> = ops.drop(&int!(1));
                    _r0 = _in0.clone();
                    _r1 = _in1.clone();
                    _r2 = _in2.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// SandboxBudget.dfy(99,3)
        pub fn Outcomes(lim: &Arc<Limits>, s: &Arc<State>, ops: &Sequence<Arc<Op>>) -> Sequence<bool> {
            let mut _accumulator: Sequence<bool> = seq![] as Sequence<bool>;
            let mut _r0 = lim.clone();
            let mut _r1 = s.clone();
            let mut _r2 = ops.clone();
            'TAIL_CALL_START: loop {
                let lim = _r0;
                let s = _r1;
                let ops = _r2;
                if ops.cardinality() == int!(0) {
                    return _accumulator.concat(&(seq![] as Sequence<bool>));
                } else {
                    let mut __let_tmp_rhs0: (Arc<State>, bool) = _default::Step(&lim, &s, &ops.get(&int!(0)));
                    let mut s1: Arc<State> = __let_tmp_rhs0.0.clone();
                    let mut ok: bool = __let_tmp_rhs0.1.clone();
                    _accumulator = _accumulator.concat(&seq![ok]);
                    let mut _in0: Arc<Limits> = lim.clone();
                    let mut _in1: Arc<State> = s1.clone();
                    let mut _in2: Sequence<Arc<Op>> = ops.drop(&int!(1));
                    _r0 = _in0.clone();
                    _r1 = _in1.clone();
                    _r2 = _in2.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// SandboxBudget.dfy(114,3)
        pub fn Inv(lim: &Arc<Limits>, s: &Arc<State>) -> bool {
            s.calls().clone() <= lim.maxCalls().clone() && s.sleepMs().clone() <= s.elapsedMs().clone() && s.sleepMs().clone() <= lim.maxRuntimeMs().clone()
        }
        /// SandboxBudget.dfy(355,3)
        pub fn LimitsToJson(lim: &Arc<Limits>) -> Sequence<DafnyChar> {
            crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("max_calls"), &crate::Json::_default::NatToString(lim.maxCalls())), crate::Json::_default::Field(&string_of("max_sleep_ms"), &crate::Json::_default::NatToString(lim.maxSleepMs())), crate::Json::_default::Field(&string_of("max_runtime_ms"), &crate::Json::_default::NatToString(lim.maxRuntimeMs()))])
        }
        /// SandboxBudget.dfy(363,3)
        pub fn OpToJson(op: &Arc<Op>) -> Sequence<DafnyChar> {
            let mut _source0: Arc<Op> = op.clone();
            if matches!((&_source0).as_ref(), Call{ .. }) {
                let mut ___mcc_h0: nat = _source0.durMs().clone();
                let mut durMs: nat = ___mcc_h0.clone();
                crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("op"), &crate::Json::_default::Quote(&string_of("call"))), crate::Json::_default::Field(&string_of("dur_ms"), &crate::Json::_default::NatToString(&durMs))])
            } else {
                if matches!((&_source0).as_ref(), Sleep{ .. }) {
                    let mut ___mcc_h1: nat = _source0.ms().clone();
                    let mut ms: nat = ___mcc_h1.clone();
                    crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("op"), &crate::Json::_default::Quote(&string_of("sleep"))), crate::Json::_default::Field(&string_of("ms"), &crate::Json::_default::NatToString(&ms))])
                } else {
                    let mut ___mcc_h2: nat = _source0.ms().clone();
                    let mut ms: nat = ___mcc_h2.clone();
                    crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("op"), &crate::Json::_default::Quote(&string_of("tick"))), crate::Json::_default::Field(&string_of("ms"), &crate::Json::_default::NatToString(&ms))])
                }
            }
        }
        /// SandboxBudget.dfy(382,3)
        pub fn OpsToJson(ops: &Sequence<Arc<Op>>) -> Sequence<DafnyChar> {
            crate::Json::_default::Arr(&({
                    let _initializer = {
                            let ops: Sequence<Arc<Op>> = ops.clone();
                            {
                                let mut ops = ops.clone();
                                Arc::new(move |i: &DafnyInt| -> Sequence<DafnyChar>{
            _default::OpToJson(&ops.get(i))
        }) as Arc<dyn ::std::ops::Fn(&_) -> _ + Sync + Send>
                            }
                        };
                    integer_range(Zero::zero(), ops.cardinality()).map(move |i| _initializer(&i)).collect::<Sequence<_>>()
                }))
        }
        /// SandboxBudget.dfy(386,3)
        pub fn BoolsToJson(bs: &Sequence<bool>) -> Sequence<DafnyChar> {
            crate::Json::_default::Arr(&({
                    let _initializer = {
                            let bs: Sequence<bool> = bs.clone();
                            {
                                let mut bs = bs.clone();
                                Arc::new(move |i: &DafnyInt| -> Sequence<DafnyChar>{
            crate::Json::_default::Bool(bs.get(i))
        }) as Arc<dyn ::std::ops::Fn(&_) -> _ + Sync + Send>
                            }
                        };
                    integer_range(Zero::zero(), bs.cardinality()).map(move |i| _initializer(&i)).collect::<Sequence<_>>()
                }))
        }
        /// SandboxBudget.dfy(390,3)
        pub fn AbortToJson(a: &Arc<Abort>) -> Sequence<DafnyChar> {
            let mut _source0: Arc<Abort> = a.clone();
            if matches!((&_source0).as_ref(), NoAbort{ .. }) {
                crate::Json::_default::Null()
            } else {
                let mut ___mcc_h0: Arc<Code> = _source0.code().clone();
                let mut _source1: Arc<Code> = ___mcc_h0.clone();
                if matches!((&_source1).as_ref(), ToolCallLimit{ .. }) {
                    crate::Json::_default::Quote(&string_of("tool_call_limit"))
                } else {
                    if matches!((&_source1).as_ref(), SleepLimit{ .. }) {
                        crate::Json::_default::Quote(&string_of("sleep_limit"))
                    } else {
                        crate::Json::_default::Quote(&string_of("runtime_limit"))
                    }
                }
            }
        }
        /// SandboxBudget.dfy(398,3)
        pub fn MakeVector(id: &Sequence<DafnyChar>, lim: &Arc<Limits>, ops: &Sequence<Arc<Op>>) -> Sequence<DafnyChar> {
            let mut finalState: Arc<State> = _default::Run(lim, &_default::Init(), ops);
            let mut outs: Sequence<bool> = _default::Outcomes(lim, &_default::Init(), ops);
            let mut inp: Sequence<DafnyChar> = crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("limits"), &_default::LimitsToJson(lim)), crate::Json::_default::Field(&string_of("ops"), &_default::OpsToJson(ops))]);
            let mut exp: Sequence<DafnyChar> = crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("outcomes"), &_default::BoolsToJson(&outs)), crate::Json::_default::Field(&string_of("abort"), &_default::AbortToJson(finalState.abort())), crate::Json::_default::Field(&string_of("calls"), &crate::Json::_default::NatToString(finalState.calls())), crate::Json::_default::Field(&string_of("sleep_ms"), &crate::Json::_default::NatToString(finalState.sleepMs()))]);
            crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("kind"), &crate::Json::_default::Quote(&string_of("sandbox_budget"))), crate::Json::_default::Field(&string_of("id"), &crate::Json::_default::Quote(id)), crate::Json::_default::Field(&string_of("input"), &inp), crate::Json::_default::Field(&string_of("expected"), &exp)])
        }
        /// SandboxBudget.dfy(421,3)
        pub fn Alphabet() -> Sequence<Arc<Op>> {
            seq![Arc::new(Op::Call {
                        durMs: int!(0)
                    }), Arc::new(Op::Call {
                        durMs: int!(400)
                    }), Arc::new(Op::Sleep {
                        ms: int!(0)
                    }), Arc::new(Op::Sleep {
                        ms: int!(300)
                    }), Arc::new(Op::Sleep {
                        ms: int!(700)
                    }), Arc::new(Op::Tick {
                        ms: int!(500)
                    })]
        }
        /// SandboxBudget.dfy(425,3)
        pub fn DecodeOps(len: &nat, code: &nat) -> Sequence<Arc<Op>> {
            let mut _accumulator: Sequence<Arc<Op>> = seq![] as Sequence<Arc<Op>>;
            let mut _r0 = len.clone();
            let mut _r1 = code.clone();
            'TAIL_CALL_START: loop {
                let len = _r0;
                let code = _r1;
                if len.clone() == int!(0) {
                    return _accumulator.concat(&(seq![] as Sequence<Arc<Op>>));
                } else {
                    _accumulator = _accumulator.concat(&seq![_default::Alphabet().get(&euclidian_modulo(code.clone(), int!(6)))]);
                    let mut _in0: DafnyInt = len.clone() - int!(1);
                    let mut _in1: DafnyInt = euclidian_division(code.clone(), int!(6));
                    _r0 = _in0.clone();
                    _r1 = _in1.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// SandboxBudget.dfy(434,3)
        pub fn ExId(tag: &Sequence<DafnyChar>, len: &nat, idx: &nat) -> Sequence<DafnyChar> {
            tag.concat(&string_of("_L")).concat(&crate::Json::_default::NatToString(len)).concat(&string_of("_")).concat(&crate::Json::_default::NatToString(idx))
        }
        /// SandboxBudget.dfy(438,3)
        pub fn ExhaustiveForLen(lim: &Arc<Limits>, tag: &Sequence<DafnyChar>, len: &nat, count: &nat) -> Sequence<Sequence<DafnyChar>> {
            {
                let _initializer = {
                        let tag: Sequence<DafnyChar> = tag.clone();
                        let len: nat = len.clone();
                        let lim: Arc<Limits> = lim.clone();
                        let count: nat = count.clone();
                        {
                            let mut lim = lim.clone();
                            let mut len = len.clone();
                            let mut tag = tag.clone();
                            Arc::new(move |i: &DafnyInt| -> Sequence<DafnyChar>{
            _default::MakeVector(&_default::ExId(&tag, &len, i), &lim, &_default::DecodeOps(&len, i))
        }) as Arc<dyn ::std::ops::Fn(&_) -> _ + Sync + Send>
                        }
                    };
                integer_range(Zero::zero(), count.clone()).map(move |i| _initializer(&i)).collect::<Sequence<_>>()
            }
        }
        /// SandboxBudget.dfy(445,3)
        pub fn ExhaustiveForLimits(lim: &Arc<Limits>, tag: &Sequence<DafnyChar>) -> Sequence<Sequence<DafnyChar>> {
            _default::ExhaustiveForLen(lim, tag, &int!(0), &int!(1)).concat(&_default::ExhaustiveForLen(lim, tag, &int!(1), &int!(6))).concat(&_default::ExhaustiveForLen(lim, tag, &int!(2), &int!(36))).concat(&_default::ExhaustiveForLen(lim, tag, &int!(3), &int!(216)))
        }
        /// SandboxBudget.dfy(454,3)
        pub fn LcgNext(seed: &nat) -> nat {
            euclidian_modulo(int!(b"25173") * seed.clone() + int!(b"13849"), int!(b"65536"))
        }
        /// SandboxBudget.dfy(458,3)
        pub fn RandOp(seed: &nat) -> (Arc<Op>, nat) {
            let mut r1: nat = _default::LcgNext(seed);
            let mut r2: nat = _default::LcgNext(&r1);
            let mut kind: DafnyInt = euclidian_modulo(r1.clone(), int!(3));
            if kind.clone() == int!(0) {
                (
                    Arc::new(Op::Call {
                            durMs: euclidian_modulo(r2.clone(), int!(11)) * int!(100)
                        }),
                    r2.clone()
                )
            } else {
                if kind.clone() == int!(1) {
                    (
                        Arc::new(Op::Sleep {
                                ms: euclidian_modulo(r2.clone(), int!(8)) * int!(100)
                            }),
                        r2.clone()
                    )
                } else {
                    (
                        Arc::new(Op::Tick {
                                ms: euclidian_modulo(r2.clone(), int!(6)) * int!(100)
                            }),
                        r2.clone()
                    )
                }
            }
        }
        /// SandboxBudget.dfy(470,3)
        pub fn RandOps(len: &nat, seed: &nat) -> (Sequence<Arc<Op>>, nat) {
            if len.clone() == int!(0) {
                (
                    seq![] as Sequence<Arc<Op>>,
                    seed.clone()
                )
            } else {
                let mut __let_tmp_rhs0: (Arc<Op>, nat) = _default::RandOp(seed);
                let mut op: Arc<Op> = __let_tmp_rhs0.0.clone();
                let mut s1: nat = __let_tmp_rhs0.1.clone();
                let mut __let_tmp_rhs1: (Sequence<Arc<Op>>, nat) = _default::RandOps(&(len.clone() - int!(1)), &s1);
                let mut rest: Sequence<Arc<Op>> = __let_tmp_rhs1.0.clone();
                let mut s2: nat = __let_tmp_rhs1.1.clone();
                (
                    seq![op.clone()].concat(&rest),
                    s2.clone()
                )
            }
        }
        /// SandboxBudget.dfy(481,3)
        pub fn RandVectorsAux(count: &nat, idx: &nat, seed: &nat, lim: &Arc<Limits>) -> Sequence<Sequence<DafnyChar>> {
            let mut _accumulator: Sequence<Sequence<DafnyChar>> = seq![] as Sequence<Sequence<DafnyChar>>;
            let mut _r0 = count.clone();
            let mut _r1 = idx.clone();
            let mut _r2 = seed.clone();
            let mut _r3 = lim.clone();
            'TAIL_CALL_START: loop {
                let count = _r0;
                let idx = _r1;
                let seed = _r2;
                let lim = _r3;
                if count.clone() == int!(0) {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<DafnyChar>>));
                } else {
                    let mut s0: nat = _default::LcgNext(&seed);
                    let mut len: DafnyInt = int!(8) + euclidian_modulo(s0.clone(), int!(5));
                    let mut __let_tmp_rhs0: (Sequence<Arc<Op>>, nat) = _default::RandOps(&len, &s0);
                    let mut ops: Sequence<Arc<Op>> = __let_tmp_rhs0.0.clone();
                    let mut s1: nat = __let_tmp_rhs0.1.clone();
                    let mut id: Sequence<DafnyChar> = crate::Json::_default::Id(&string_of("rand_"), &idx);
                    _accumulator = _accumulator.concat(&seq![_default::MakeVector(&id, &lim, &ops)]);
                    let mut _in0: DafnyInt = count.clone() - int!(1);
                    let mut _in1: DafnyInt = idx.clone() + int!(1);
                    let mut _in2: nat = s1.clone();
                    let mut _in3: Arc<Limits> = lim.clone();
                    _r0 = _in0.clone();
                    _r1 = _in1.clone();
                    _r2 = _in2.clone();
                    _r3 = _in3.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// SandboxBudget.dfy(494,3)
        pub fn Vectors() -> Sequence<Sequence<DafnyChar>> {
            _default::ExhaustiveForLimits(&Arc::new(Limits::Limits {
                        maxCalls: int!(2),
                        maxSleepMs: int!(500),
                        maxRuntimeMs: int!(1000)
                    }), &string_of("ex0")).concat(&_default::ExhaustiveForLimits(&Arc::new(Limits::Limits {
                            maxCalls: int!(0),
                            maxSleepMs: int!(1000),
                            maxRuntimeMs: int!(1000)
                        }), &string_of("ex1"))).concat(&_default::RandVectorsAux(&int!(60), &int!(0), &int!(b"12345"), &Arc::new(Limits::Limits {
                            maxCalls: int!(3),
                            maxSleepMs: int!(500),
                            maxRuntimeMs: int!(2000)
                        })))
        }
        /// SandboxBudget.dfy(51,3)
        pub fn Init() -> Arc<State> {
            Arc::new(State::State {
                    calls: int!(0),
                    sleepMs: int!(0),
                    elapsedMs: int!(0),
                    abort: Arc::new(Abort::NoAbort {})
                })
        }
    }

    /// SandboxBudget.dfy(28,3)
    #[derive(Clone)]
    pub enum Limits {
        Limits {
            maxCalls: nat,
            maxSleepMs: nat,
            maxRuntimeMs: nat
        }
    }

    impl Limits {
        /// Returns a borrow of the field maxCalls
        pub fn maxCalls(&self) -> &nat {
            match self {
                Limits::Limits{maxCalls, maxSleepMs, maxRuntimeMs, } => maxCalls,
            }
        }
        /// Returns a borrow of the field maxSleepMs
        pub fn maxSleepMs(&self) -> &nat {
            match self {
                Limits::Limits{maxCalls, maxSleepMs, maxRuntimeMs, } => maxSleepMs,
            }
        }
        /// Returns a borrow of the field maxRuntimeMs
        pub fn maxRuntimeMs(&self) -> &nat {
            match self {
                Limits::Limits{maxCalls, maxSleepMs, maxRuntimeMs, } => maxRuntimeMs,
            }
        }
    }

    impl Debug
        for Limits {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Limits {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Limits::Limits{maxCalls, maxSleepMs, maxRuntimeMs, } => {
                    write!(_formatter, "SandboxBudget.Limits.Limits(")?;
                    DafnyPrint::fmt_print(maxCalls, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(maxSleepMs, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(maxRuntimeMs, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for Limits {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Limits::Limits{maxCalls, maxSleepMs, maxRuntimeMs, }, Limits::Limits{maxCalls: _2_maxCalls, maxSleepMs: _2_maxSleepMs, maxRuntimeMs: _2_maxRuntimeMs, }) => {
                    maxCalls == _2_maxCalls && maxSleepMs == _2_maxSleepMs && maxRuntimeMs == _2_maxRuntimeMs
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Limits {}

    impl Hash
        for Limits {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Limits::Limits{maxCalls, maxSleepMs, maxRuntimeMs, } => {
                    Hash::hash(maxCalls, _state);
                    Hash::hash(maxSleepMs, _state);
                    Hash::hash(maxRuntimeMs, _state)
                },
            }
        }
    }

    impl AsRef<Limits>
        for Limits {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// SandboxBudget.dfy(35,3)
    #[derive(Clone)]
    pub enum Code {
        ToolCallLimit {},
        SleepLimit {},
        RuntimeLimit {}
    }

    impl Code {}

    impl Debug
        for Code {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Code {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Code::ToolCallLimit{} => {
                    write!(_formatter, "SandboxBudget.Code.ToolCallLimit")?;
                    Ok(())
                },
                Code::SleepLimit{} => {
                    write!(_formatter, "SandboxBudget.Code.SleepLimit")?;
                    Ok(())
                },
                Code::RuntimeLimit{} => {
                    write!(_formatter, "SandboxBudget.Code.RuntimeLimit")?;
                    Ok(())
                },
            }
        }
    }

    impl Code {
        /// Enumerates all possible values of Code
        pub fn _AllSingletonConstructors() -> SequenceIter<Arc<Code>> {
            seq![Arc::new(Code::ToolCallLimit {}), Arc::new(Code::SleepLimit {}), Arc::new(Code::RuntimeLimit {})].iter()
        }
    }

    impl PartialEq
        for Code {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Code::ToolCallLimit{}, Code::ToolCallLimit{}) => {
                    true
                },
                (Code::SleepLimit{}, Code::SleepLimit{}) => {
                    true
                },
                (Code::RuntimeLimit{}, Code::RuntimeLimit{}) => {
                    true
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Code {}

    impl Hash
        for Code {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Code::ToolCallLimit{} => {
                    
                },
                Code::SleepLimit{} => {
                    
                },
                Code::RuntimeLimit{} => {
                    
                },
            }
        }
    }

    impl AsRef<Code>
        for Code {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// SandboxBudget.dfy(37,3)
    #[derive(Clone)]
    pub enum Abort {
        NoAbort {},
        Aborted {
            code: Arc<Code>
        }
    }

    impl Abort {
        /// Gets the field code for all enum members which have it
        pub fn code(&self) -> &Arc<Code> {
            match self {
                Abort::NoAbort{} => panic!("field does not exist on this variant"),
                Abort::Aborted{code, } => code,
            }
        }
    }

    impl Debug
        for Abort {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Abort {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Abort::NoAbort{} => {
                    write!(_formatter, "SandboxBudget.Abort.NoAbort")?;
                    Ok(())
                },
                Abort::Aborted{code, } => {
                    write!(_formatter, "SandboxBudget.Abort.Aborted(")?;
                    DafnyPrint::fmt_print(code, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for Abort {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Abort::NoAbort{}, Abort::NoAbort{}) => {
                    true
                },
                (Abort::Aborted{code, }, Abort::Aborted{code: _2_code, }) => {
                    code == _2_code
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Abort {}

    impl Hash
        for Abort {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Abort::NoAbort{} => {
                    
                },
                Abort::Aborted{code, } => {
                    Hash::hash(code, _state)
                },
            }
        }
    }

    impl AsRef<Abort>
        for Abort {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// SandboxBudget.dfy(39,3)
    #[derive(Clone)]
    pub enum State {
        State {
            calls: nat,
            sleepMs: nat,
            elapsedMs: nat,
            abort: Arc<Abort>
        }
    }

    impl State {
        /// Returns a borrow of the field calls
        pub fn calls(&self) -> &nat {
            match self {
                State::State{calls, sleepMs, elapsedMs, abort, } => calls,
            }
        }
        /// Returns a borrow of the field sleepMs
        pub fn sleepMs(&self) -> &nat {
            match self {
                State::State{calls, sleepMs, elapsedMs, abort, } => sleepMs,
            }
        }
        /// Returns a borrow of the field elapsedMs
        pub fn elapsedMs(&self) -> &nat {
            match self {
                State::State{calls, sleepMs, elapsedMs, abort, } => elapsedMs,
            }
        }
        /// Returns a borrow of the field abort
        pub fn abort(&self) -> &Arc<Abort> {
            match self {
                State::State{calls, sleepMs, elapsedMs, abort, } => abort,
            }
        }
    }

    impl Debug
        for State {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for State {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                State::State{calls, sleepMs, elapsedMs, abort, } => {
                    write!(_formatter, "SandboxBudget.State.State(")?;
                    DafnyPrint::fmt_print(calls, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(sleepMs, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(elapsedMs, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(abort, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for State {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (State::State{calls, sleepMs, elapsedMs, abort, }, State::State{calls: _2_calls, sleepMs: _2_sleepMs, elapsedMs: _2_elapsedMs, abort: _2_abort, }) => {
                    calls == _2_calls && sleepMs == _2_sleepMs && elapsedMs == _2_elapsedMs && abort == _2_abort
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for State {}

    impl Hash
        for State {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                State::State{calls, sleepMs, elapsedMs, abort, } => {
                    Hash::hash(calls, _state);
                    Hash::hash(sleepMs, _state);
                    Hash::hash(elapsedMs, _state);
                    Hash::hash(abort, _state)
                },
            }
        }
    }

    impl AsRef<State>
        for State {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// SandboxBudget.dfy(46,3)
    #[derive(Clone)]
    pub enum Op {
        Call {
            durMs: nat
        },
        Sleep {
            ms: nat
        },
        Tick {
            ms: nat
        }
    }

    impl Op {
        /// Gets the field durMs for all enum members which have it
        pub fn durMs(&self) -> &nat {
            match self {
                Op::Call{durMs, } => durMs,
                Op::Sleep{ms, } => panic!("field does not exist on this variant"),
                Op::Tick{ms, } => panic!("field does not exist on this variant"),
            }
        }
        /// Gets the field ms for all enum members which have it
        pub fn ms(&self) -> &nat {
            match self {
                Op::Call{durMs, } => panic!("field does not exist on this variant"),
                Op::Sleep{ms, } => ms,
                Op::Tick{ms, } => ms,
            }
        }
    }

    impl Debug
        for Op {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Op {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Op::Call{durMs, } => {
                    write!(_formatter, "SandboxBudget.Op.Call(")?;
                    DafnyPrint::fmt_print(durMs, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
                Op::Sleep{ms, } => {
                    write!(_formatter, "SandboxBudget.Op.Sleep(")?;
                    DafnyPrint::fmt_print(ms, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
                Op::Tick{ms, } => {
                    write!(_formatter, "SandboxBudget.Op.Tick(")?;
                    DafnyPrint::fmt_print(ms, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for Op {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Op::Call{durMs, }, Op::Call{durMs: _2_durMs, }) => {
                    durMs == _2_durMs
                },
                (Op::Sleep{ms, }, Op::Sleep{ms: _2_ms, }) => {
                    ms == _2_ms
                },
                (Op::Tick{ms, }, Op::Tick{ms: _2_ms, }) => {
                    ms == _2_ms
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Op {}

    impl Hash
        for Op {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Op::Call{durMs, } => {
                    Hash::hash(durMs, _state)
                },
                Op::Sleep{ms, } => {
                    Hash::hash(ms, _state)
                },
                Op::Tick{ms, } => {
                    Hash::hash(ms, _state)
                },
            }
        }
    }

    impl AsRef<Op>
        for Op {
        fn as_ref(&self) -> &Self {
            self
        }
    }
}
/// Voice.dfy(10,1)
pub mod Voice {
    pub use ::std::sync::Arc;
    pub use crate::Caps::Profile;
    pub use crate::Caps::DevProfile;
    pub use crate::Voice::Option::Some;
    pub use crate::Voice::IdMode::Off;
    pub use crate::Voice::IdMode::Learn;
    pub use ::dafny_runtime::Sequence;
    pub use ::dafny_runtime::DafnyChar;
    pub use crate::Voice::RoomKind::PrivateRoom;
    pub use ::dafny_runtime::string_of;
    pub use crate::Voice::SpeakerTier::AdultTier;
    pub use crate::Voice::SpeakerTier::TeenTier;
    pub use crate::Voice::SpeakerTier::ChildTier;
    pub use ::dafny_runtime::_System::nat;
    pub use ::dafny_runtime::int;
    pub use crate::Voice::Option::None;
    pub use ::dafny_runtime::DafnyType;
    pub use ::std::fmt::Debug;
    pub use ::std::fmt::Formatter;
    pub use ::std::fmt::Result;
    pub use ::dafny_runtime::DafnyPrint;
    pub use ::std::cmp::Eq;
    pub use ::std::hash::Hash;
    pub use ::std::cmp::PartialEq;
    pub use ::std::hash::Hasher;
    pub use ::std::convert::AsRef;
    pub use ::dafny_runtime::SequenceIter;
    pub use ::dafny_runtime::seq;
    pub use ::dafny_runtime::Set;
    pub use crate::Caps::Cap;

    pub struct _default {}

    impl _default {
        /// Voice.dfy(31,3)
        pub fn DeviceAccess(c: &Arc<Cfg>) -> Arc<Applied> {
            let mut p: Arc<Profile> = crate::Caps::_default::DeviceBase(c.dev());
            Arc::new(Applied::Applied {
                    profile: p.clone(),
                    caps: crate::Caps::_default::ProfileCaps(&p),
                    voice: false
                })
        }
        /// Voice.dfy(37,3)
        pub fn LowerTo(base: &Arc<Applied>, p: &Arc<Profile>) -> Arc<Applied> {
            Arc::new(Applied::Applied {
                    profile: p.clone(),
                    caps: base.caps().intersect(&crate::Caps::_default::ProfileCaps(p)),
                    voice: true
                })
        }
        /// Voice.dfy(41,3)
        pub fn EnforceAccess(c: &Arc<Cfg>, f: &Arc<Facts>) -> Arc<Applied> {
            let mut base: Arc<Applied> = _default::DeviceAccess(c);
            if c.dev().clone() == Arc::new(DevProfile::ChildDevice {}) {
                base.clone()
            } else {
                if c.dev().clone() == Arc::new(DevProfile::Shared {}) {
                    if c.raiseOnAdultMatch().clone() && f.adultPure().clone() && f.hasLabel().clone() {
                        Arc::new(Applied::Applied {
                                profile: f.standing().clone(),
                                caps: base.caps().merge(&crate::Caps::_default::ProfileCaps(f.standing()).intersect(&crate::Caps::_default::DeviceCeiling(c.dev()))),
                                voice: true
                            })
                    } else {
                        base.clone()
                    }
                } else {
                    if c.degradeNonOwner().clone() && (f.ownerAbsent().clone() || f.otherAdult().clone()) {
                        _default::LowerTo(&base, &(if f.adultPure().clone() {
                                Arc::new(Profile::Household {})
                            } else {
                                Arc::new(Profile::Unknown {})
                            }))
                    } else {
                        if f.adultPure().clone() {
                            base.clone()
                        } else {
                            if c.degradeNonAdult().clone() && matches!(f.nonAdult().as_ref(), Some{ .. }) {
                                _default::LowerTo(&base, f.nonAdult().v())
                            } else {
                                if (c.degradeNonAdult().clone() || c.degradeNonOwner().clone()) && c.unknownVoiceRestrict().clone() {
                                    _default::LowerTo(&base, &Arc::new(Profile::Unknown {}))
                                } else {
                                    base.clone()
                                }
                            }
                        }
                    }
                }
            }
        }
        /// Voice.dfy(58,3)
        pub fn ResolveAccess(c: &Arc<Cfg>, f: &Arc<Facts>) -> Arc<Applied> {
            let mut _source0: Arc<IdMode> = c.mode().clone();
            if matches!((&_source0).as_ref(), Off{ .. }) {
                _default::DeviceAccess(c)
            } else {
                if matches!((&_source0).as_ref(), Learn{ .. }) {
                    _default::DeviceAccess(c)
                } else {
                    _default::EnforceAccess(c, f)
                }
            }
        }
        /// Voice.dfy(144,3)
        pub fn RoomKindName(k: &Arc<RoomKind>) -> Sequence<DafnyChar> {
            let mut _source0: Arc<RoomKind> = k.clone();
            if matches!((&_source0).as_ref(), PrivateRoom{ .. }) {
                string_of("private")
            } else {
                string_of("shared")
            }
        }
        /// Voice.dfy(148,3)
        pub fn SpeakerTierName(t: &Arc<SpeakerTier>) -> Sequence<DafnyChar> {
            let mut _source0: Arc<SpeakerTier> = t.clone();
            if matches!((&_source0).as_ref(), AdultTier{ .. }) {
                string_of("adult")
            } else {
                if matches!((&_source0).as_ref(), TeenTier{ .. }) {
                    string_of("teen")
                } else {
                    if matches!((&_source0).as_ref(), ChildTier{ .. }) {
                        string_of("restricted")
                    } else {
                        string_of("restricted")
                    }
                }
            }
        }
        /// Voice.dfy(156,3)
        pub fn SpeakerTierRank(t: &Arc<SpeakerTier>) -> nat {
            let mut _source0: Arc<SpeakerTier> = t.clone();
            if matches!((&_source0).as_ref(), AdultTier{ .. }) {
                int!(2)
            } else {
                if matches!((&_source0).as_ref(), TeenTier{ .. }) {
                    int!(1)
                } else {
                    if matches!((&_source0).as_ref(), ChildTier{ .. }) {
                        int!(0)
                    } else {
                        int!(0)
                    }
                }
            }
        }
        /// Voice.dfy(164,3)
        pub fn RoomSpeakerCeiling(rc: &Arc<RoomCfg>, t: &Arc<RoomTurn>) -> Arc<SpeakerTier> {
            if !rc.hasPeople().clone() {
                if rc.kind().clone() == Arc::new(RoomKind::PrivateRoom {}) {
                    Arc::new(SpeakerTier::AdultTier {})
                } else {
                    Arc::new(SpeakerTier::UnknownTier {})
                }
            } else {
                if !t.recognized().clone() || matches!(t.person().as_ref(), None{ .. }) {
                    rc.unknownCeiling().clone()
                } else {
                    let mut p: Arc<PersonEntry> = t.person().v().clone();
                    if p.isChild().clone() {
                        Arc::new(SpeakerTier::ChildTier {})
                    } else {
                        if p.hasRole().clone() {
                            p.role().clone()
                        } else {
                            if p.enrolled().clone() {
                                Arc::new(SpeakerTier::AdultTier {})
                            } else {
                                Arc::new(SpeakerTier::UnknownTier {})
                            }
                        }
                    }
                }
            }
        }
        /// Voice.dfy(177,3)
        pub fn RoomRecordingActive(rc: &Arc<RoomCfg>, t: &Arc<RoomTurn>) -> bool {
            t.recordingRequested().clone() && rc.consent().clone() == Arc::new(RecordingConsent::ConsentOn {}) && (rc.kind().clone() == Arc::new(RoomKind::PrivateRoom {}) || t.recordingEveryone().clone())
        }
    }

    /// Voice.dfy(13,3)
    #[derive(Clone)]
    pub enum Option<T: DafnyType> {
        None {},
        Some {
            v: T
        }
    }

    impl<T: DafnyType> Option<T> {
        /// Gets the field v for all enum members which have it
        pub fn v(&self) -> &T {
            match self {
                Option::None{} => panic!("field does not exist on this variant"),
                Option::Some{v, } => v,
            }
        }
    }

    impl<T: DafnyType> Debug
        for Option<T> {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl<T: DafnyType> DafnyPrint
        for Option<T> {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Option::None{} => {
                    write!(_formatter, "Voice.Option.None")?;
                    Ok(())
                },
                Option::Some{v, } => {
                    write!(_formatter, "Voice.Option.Some(")?;
                    DafnyPrint::fmt_print(v, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl<T: DafnyType + Eq + Hash> PartialEq
        for Option<T> {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Option::None{}, Option::None{}) => {
                    true
                },
                (Option::Some{v, }, Option::Some{v: _2_v, }) => {
                    v == _2_v
                },
                _ => {
                    false
                },
            }
        }
    }

    impl<T: DafnyType + Eq + Hash> Eq
        for Option<T> {}

    impl<T: DafnyType + Hash> Hash
        for Option<T> {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Option::None{} => {
                    
                },
                Option::Some{v, } => {
                    Hash::hash(v, _state)
                },
            }
        }
    }

    impl<T: DafnyType> AsRef<Option<T>>
        for Option<T> {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Voice.dfy(14,3)
    #[derive(Clone)]
    pub enum IdMode {
        Off {},
        Learn {},
        Enforce {}
    }

    impl IdMode {}

    impl Debug
        for IdMode {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for IdMode {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                IdMode::Off{} => {
                    write!(_formatter, "Voice.IdMode.Off")?;
                    Ok(())
                },
                IdMode::Learn{} => {
                    write!(_formatter, "Voice.IdMode.Learn")?;
                    Ok(())
                },
                IdMode::Enforce{} => {
                    write!(_formatter, "Voice.IdMode.Enforce")?;
                    Ok(())
                },
            }
        }
    }

    impl IdMode {
        /// Enumerates all possible values of IdMode
        pub fn _AllSingletonConstructors() -> SequenceIter<Arc<IdMode>> {
            seq![Arc::new(IdMode::Off {}), Arc::new(IdMode::Learn {}), Arc::new(IdMode::Enforce {})].iter()
        }
    }

    impl PartialEq
        for IdMode {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (IdMode::Off{}, IdMode::Off{}) => {
                    true
                },
                (IdMode::Learn{}, IdMode::Learn{}) => {
                    true
                },
                (IdMode::Enforce{}, IdMode::Enforce{}) => {
                    true
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for IdMode {}

    impl Hash
        for IdMode {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                IdMode::Off{} => {
                    
                },
                IdMode::Learn{} => {
                    
                },
                IdMode::Enforce{} => {
                    
                },
            }
        }
    }

    impl AsRef<IdMode>
        for IdMode {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Voice.dfy(16,3)
    #[derive(Clone)]
    pub enum Cfg {
        Cfg {
            mode: Arc<IdMode>,
            dev: Arc<DevProfile>,
            degradeNonAdult: bool,
            degradeNonOwner: bool,
            raiseOnAdultMatch: bool,
            unknownVoiceRestrict: bool
        }
    }

    impl Cfg {
        /// Returns a borrow of the field mode
        pub fn mode(&self) -> &Arc<IdMode> {
            match self {
                Cfg::Cfg{mode, dev, degradeNonAdult, degradeNonOwner, raiseOnAdultMatch, unknownVoiceRestrict, } => mode,
            }
        }
        /// Returns a borrow of the field dev
        pub fn dev(&self) -> &Arc<DevProfile> {
            match self {
                Cfg::Cfg{mode, dev, degradeNonAdult, degradeNonOwner, raiseOnAdultMatch, unknownVoiceRestrict, } => dev,
            }
        }
        /// Returns a borrow of the field degradeNonAdult
        pub fn degradeNonAdult(&self) -> &bool {
            match self {
                Cfg::Cfg{mode, dev, degradeNonAdult, degradeNonOwner, raiseOnAdultMatch, unknownVoiceRestrict, } => degradeNonAdult,
            }
        }
        /// Returns a borrow of the field degradeNonOwner
        pub fn degradeNonOwner(&self) -> &bool {
            match self {
                Cfg::Cfg{mode, dev, degradeNonAdult, degradeNonOwner, raiseOnAdultMatch, unknownVoiceRestrict, } => degradeNonOwner,
            }
        }
        /// Returns a borrow of the field raiseOnAdultMatch
        pub fn raiseOnAdultMatch(&self) -> &bool {
            match self {
                Cfg::Cfg{mode, dev, degradeNonAdult, degradeNonOwner, raiseOnAdultMatch, unknownVoiceRestrict, } => raiseOnAdultMatch,
            }
        }
        /// Returns a borrow of the field unknownVoiceRestrict
        pub fn unknownVoiceRestrict(&self) -> &bool {
            match self {
                Cfg::Cfg{mode, dev, degradeNonAdult, degradeNonOwner, raiseOnAdultMatch, unknownVoiceRestrict, } => unknownVoiceRestrict,
            }
        }
    }

    impl Debug
        for Cfg {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Cfg {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Cfg::Cfg{mode, dev, degradeNonAdult, degradeNonOwner, raiseOnAdultMatch, unknownVoiceRestrict, } => {
                    write!(_formatter, "Voice.Cfg.Cfg(")?;
                    DafnyPrint::fmt_print(mode, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(dev, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(degradeNonAdult, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(degradeNonOwner, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(raiseOnAdultMatch, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(unknownVoiceRestrict, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for Cfg {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Cfg::Cfg{mode, dev, degradeNonAdult, degradeNonOwner, raiseOnAdultMatch, unknownVoiceRestrict, }, Cfg::Cfg{mode: _2_mode, dev: _2_dev, degradeNonAdult: _2_degradeNonAdult, degradeNonOwner: _2_degradeNonOwner, raiseOnAdultMatch: _2_raiseOnAdultMatch, unknownVoiceRestrict: _2_unknownVoiceRestrict, }) => {
                    mode == _2_mode && dev == _2_dev && degradeNonAdult == _2_degradeNonAdult && degradeNonOwner == _2_degradeNonOwner && raiseOnAdultMatch == _2_raiseOnAdultMatch && unknownVoiceRestrict == _2_unknownVoiceRestrict
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Cfg {}

    impl Hash
        for Cfg {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Cfg::Cfg{mode, dev, degradeNonAdult, degradeNonOwner, raiseOnAdultMatch, unknownVoiceRestrict, } => {
                    Hash::hash(mode, _state);
                    Hash::hash(dev, _state);
                    Hash::hash(degradeNonAdult, _state);
                    Hash::hash(degradeNonOwner, _state);
                    Hash::hash(raiseOnAdultMatch, _state);
                    Hash::hash(unknownVoiceRestrict, _state)
                },
            }
        }
    }

    impl AsRef<Cfg>
        for Cfg {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Voice.dfy(26,3)
    #[derive(Clone)]
    pub enum Facts {
        Facts {
            adultPure: bool,
            hasLabel: bool,
            standing: Arc<Profile>,
            ownerAbsent: bool,
            otherAdult: bool,
            nonAdult: Arc<Option<Arc<Profile>>>
        }
    }

    impl Facts {
        /// Returns a borrow of the field adultPure
        pub fn adultPure(&self) -> &bool {
            match self {
                Facts::Facts{adultPure, hasLabel, standing, ownerAbsent, otherAdult, nonAdult, } => adultPure,
            }
        }
        /// Returns a borrow of the field hasLabel
        pub fn hasLabel(&self) -> &bool {
            match self {
                Facts::Facts{adultPure, hasLabel, standing, ownerAbsent, otherAdult, nonAdult, } => hasLabel,
            }
        }
        /// Returns a borrow of the field standing
        pub fn standing(&self) -> &Arc<Profile> {
            match self {
                Facts::Facts{adultPure, hasLabel, standing, ownerAbsent, otherAdult, nonAdult, } => standing,
            }
        }
        /// Returns a borrow of the field ownerAbsent
        pub fn ownerAbsent(&self) -> &bool {
            match self {
                Facts::Facts{adultPure, hasLabel, standing, ownerAbsent, otherAdult, nonAdult, } => ownerAbsent,
            }
        }
        /// Returns a borrow of the field otherAdult
        pub fn otherAdult(&self) -> &bool {
            match self {
                Facts::Facts{adultPure, hasLabel, standing, ownerAbsent, otherAdult, nonAdult, } => otherAdult,
            }
        }
        /// Returns a borrow of the field nonAdult
        pub fn nonAdult(&self) -> &Arc<Option<Arc<Profile>>> {
            match self {
                Facts::Facts{adultPure, hasLabel, standing, ownerAbsent, otherAdult, nonAdult, } => nonAdult,
            }
        }
    }

    impl Debug
        for Facts {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Facts {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Facts::Facts{adultPure, hasLabel, standing, ownerAbsent, otherAdult, nonAdult, } => {
                    write!(_formatter, "Voice.Facts.Facts(")?;
                    DafnyPrint::fmt_print(adultPure, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(hasLabel, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(standing, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(ownerAbsent, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(otherAdult, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(nonAdult, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for Facts {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Facts::Facts{adultPure, hasLabel, standing, ownerAbsent, otherAdult, nonAdult, }, Facts::Facts{adultPure: _2_adultPure, hasLabel: _2_hasLabel, standing: _2_standing, ownerAbsent: _2_ownerAbsent, otherAdult: _2_otherAdult, nonAdult: _2_nonAdult, }) => {
                    adultPure == _2_adultPure && hasLabel == _2_hasLabel && standing == _2_standing && ownerAbsent == _2_ownerAbsent && otherAdult == _2_otherAdult && nonAdult == _2_nonAdult
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Facts {}

    impl Hash
        for Facts {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Facts::Facts{adultPure, hasLabel, standing, ownerAbsent, otherAdult, nonAdult, } => {
                    Hash::hash(adultPure, _state);
                    Hash::hash(hasLabel, _state);
                    Hash::hash(standing, _state);
                    Hash::hash(ownerAbsent, _state);
                    Hash::hash(otherAdult, _state);
                    Hash::hash(nonAdult, _state)
                },
            }
        }
    }

    impl AsRef<Facts>
        for Facts {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Voice.dfy(29,3)
    #[derive(Clone)]
    pub enum Applied {
        Applied {
            profile: Arc<Profile>,
            caps: Set<Arc<Cap>>,
            voice: bool
        }
    }

    impl Applied {
        /// Returns a borrow of the field profile
        pub fn profile(&self) -> &Arc<Profile> {
            match self {
                Applied::Applied{profile, caps, voice, } => profile,
            }
        }
        /// Returns a borrow of the field caps
        pub fn caps(&self) -> &Set<Arc<Cap>> {
            match self {
                Applied::Applied{profile, caps, voice, } => caps,
            }
        }
        /// Returns a borrow of the field voice
        pub fn voice(&self) -> &bool {
            match self {
                Applied::Applied{profile, caps, voice, } => voice,
            }
        }
    }

    impl Debug
        for Applied {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Applied {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Applied::Applied{profile, caps, voice, } => {
                    write!(_formatter, "Voice.Applied.Applied(")?;
                    DafnyPrint::fmt_print(profile, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(caps, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(voice, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for Applied {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Applied::Applied{profile, caps, voice, }, Applied::Applied{profile: _2_profile, caps: _2_caps, voice: _2_voice, }) => {
                    profile == _2_profile && caps == _2_caps && voice == _2_voice
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Applied {}

    impl Hash
        for Applied {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Applied::Applied{profile, caps, voice, } => {
                    Hash::hash(profile, _state);
                    Hash::hash(caps, _state);
                    Hash::hash(voice, _state)
                },
            }
        }
    }

    impl AsRef<Applied>
        for Applied {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Voice.dfy(136,3)
    #[derive(Clone)]
    pub enum RoomKind {
        PrivateRoom {},
        SharedRoom {}
    }

    impl RoomKind {}

    impl Debug
        for RoomKind {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for RoomKind {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                RoomKind::PrivateRoom{} => {
                    write!(_formatter, "Voice.RoomKind.PrivateRoom")?;
                    Ok(())
                },
                RoomKind::SharedRoom{} => {
                    write!(_formatter, "Voice.RoomKind.SharedRoom")?;
                    Ok(())
                },
            }
        }
    }

    impl RoomKind {
        /// Enumerates all possible values of RoomKind
        pub fn _AllSingletonConstructors() -> SequenceIter<Arc<RoomKind>> {
            seq![Arc::new(RoomKind::PrivateRoom {}), Arc::new(RoomKind::SharedRoom {})].iter()
        }
    }

    impl PartialEq
        for RoomKind {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (RoomKind::PrivateRoom{}, RoomKind::PrivateRoom{}) => {
                    true
                },
                (RoomKind::SharedRoom{}, RoomKind::SharedRoom{}) => {
                    true
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for RoomKind {}

    impl Hash
        for RoomKind {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                RoomKind::PrivateRoom{} => {
                    
                },
                RoomKind::SharedRoom{} => {
                    
                },
            }
        }
    }

    impl AsRef<RoomKind>
        for RoomKind {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Voice.dfy(137,3)
    #[derive(Clone)]
    pub enum SpeakerTier {
        AdultTier {},
        TeenTier {},
        ChildTier {},
        UnknownTier {}
    }

    impl SpeakerTier {}

    impl Debug
        for SpeakerTier {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for SpeakerTier {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                SpeakerTier::AdultTier{} => {
                    write!(_formatter, "Voice.SpeakerTier.AdultTier")?;
                    Ok(())
                },
                SpeakerTier::TeenTier{} => {
                    write!(_formatter, "Voice.SpeakerTier.TeenTier")?;
                    Ok(())
                },
                SpeakerTier::ChildTier{} => {
                    write!(_formatter, "Voice.SpeakerTier.ChildTier")?;
                    Ok(())
                },
                SpeakerTier::UnknownTier{} => {
                    write!(_formatter, "Voice.SpeakerTier.UnknownTier")?;
                    Ok(())
                },
            }
        }
    }

    impl SpeakerTier {
        /// Enumerates all possible values of SpeakerTier
        pub fn _AllSingletonConstructors() -> SequenceIter<Arc<SpeakerTier>> {
            seq![Arc::new(SpeakerTier::AdultTier {}), Arc::new(SpeakerTier::TeenTier {}), Arc::new(SpeakerTier::ChildTier {}), Arc::new(SpeakerTier::UnknownTier {})].iter()
        }
    }

    impl PartialEq
        for SpeakerTier {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (SpeakerTier::AdultTier{}, SpeakerTier::AdultTier{}) => {
                    true
                },
                (SpeakerTier::TeenTier{}, SpeakerTier::TeenTier{}) => {
                    true
                },
                (SpeakerTier::ChildTier{}, SpeakerTier::ChildTier{}) => {
                    true
                },
                (SpeakerTier::UnknownTier{}, SpeakerTier::UnknownTier{}) => {
                    true
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for SpeakerTier {}

    impl Hash
        for SpeakerTier {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                SpeakerTier::AdultTier{} => {
                    
                },
                SpeakerTier::TeenTier{} => {
                    
                },
                SpeakerTier::ChildTier{} => {
                    
                },
                SpeakerTier::UnknownTier{} => {
                    
                },
            }
        }
    }

    impl AsRef<SpeakerTier>
        for SpeakerTier {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Voice.dfy(138,3)
    #[derive(Clone)]
    pub enum RecordingConsent {
        ConsentOff {},
        ConsentOn {}
    }

    impl RecordingConsent {}

    impl Debug
        for RecordingConsent {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for RecordingConsent {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                RecordingConsent::ConsentOff{} => {
                    write!(_formatter, "Voice.RecordingConsent.ConsentOff")?;
                    Ok(())
                },
                RecordingConsent::ConsentOn{} => {
                    write!(_formatter, "Voice.RecordingConsent.ConsentOn")?;
                    Ok(())
                },
            }
        }
    }

    impl RecordingConsent {
        /// Enumerates all possible values of RecordingConsent
        pub fn _AllSingletonConstructors() -> SequenceIter<Arc<RecordingConsent>> {
            seq![Arc::new(RecordingConsent::ConsentOff {}), Arc::new(RecordingConsent::ConsentOn {})].iter()
        }
    }

    impl PartialEq
        for RecordingConsent {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (RecordingConsent::ConsentOff{}, RecordingConsent::ConsentOff{}) => {
                    true
                },
                (RecordingConsent::ConsentOn{}, RecordingConsent::ConsentOn{}) => {
                    true
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for RecordingConsent {}

    impl Hash
        for RecordingConsent {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                RecordingConsent::ConsentOff{} => {
                    
                },
                RecordingConsent::ConsentOn{} => {
                    
                },
            }
        }
    }

    impl AsRef<RecordingConsent>
        for RecordingConsent {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Voice.dfy(139,3)
    #[derive(Clone)]
    pub enum PersonEntry {
        PersonEntry {
            enrolled: bool,
            hasRole: bool,
            role: Arc<SpeakerTier>,
            isChild: bool
        }
    }

    impl PersonEntry {
        /// Returns a borrow of the field enrolled
        pub fn enrolled(&self) -> &bool {
            match self {
                PersonEntry::PersonEntry{enrolled, hasRole, role, isChild, } => enrolled,
            }
        }
        /// Returns a borrow of the field hasRole
        pub fn hasRole(&self) -> &bool {
            match self {
                PersonEntry::PersonEntry{enrolled, hasRole, role, isChild, } => hasRole,
            }
        }
        /// Returns a borrow of the field role
        pub fn role(&self) -> &Arc<SpeakerTier> {
            match self {
                PersonEntry::PersonEntry{enrolled, hasRole, role, isChild, } => role,
            }
        }
        /// Returns a borrow of the field isChild
        pub fn isChild(&self) -> &bool {
            match self {
                PersonEntry::PersonEntry{enrolled, hasRole, role, isChild, } => isChild,
            }
        }
    }

    impl Debug
        for PersonEntry {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for PersonEntry {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                PersonEntry::PersonEntry{enrolled, hasRole, role, isChild, } => {
                    write!(_formatter, "Voice.PersonEntry.PersonEntry(")?;
                    DafnyPrint::fmt_print(enrolled, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(hasRole, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(role, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(isChild, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for PersonEntry {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (PersonEntry::PersonEntry{enrolled, hasRole, role, isChild, }, PersonEntry::PersonEntry{enrolled: _2_enrolled, hasRole: _2_hasRole, role: _2_role, isChild: _2_isChild, }) => {
                    enrolled == _2_enrolled && hasRole == _2_hasRole && role == _2_role && isChild == _2_isChild
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for PersonEntry {}

    impl Hash
        for PersonEntry {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                PersonEntry::PersonEntry{enrolled, hasRole, role, isChild, } => {
                    Hash::hash(enrolled, _state);
                    Hash::hash(hasRole, _state);
                    Hash::hash(role, _state);
                    Hash::hash(isChild, _state)
                },
            }
        }
    }

    impl AsRef<PersonEntry>
        for PersonEntry {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Voice.dfy(140,3)
    #[derive(Clone)]
    pub enum RoomCfg {
        RoomCfg {
            kind: Arc<RoomKind>,
            consent: Arc<RecordingConsent>,
            hasPeople: bool,
            unknownCeiling: Arc<SpeakerTier>
        }
    }

    impl RoomCfg {
        /// Returns a borrow of the field kind
        pub fn kind(&self) -> &Arc<RoomKind> {
            match self {
                RoomCfg::RoomCfg{kind, consent, hasPeople, unknownCeiling, } => kind,
            }
        }
        /// Returns a borrow of the field consent
        pub fn consent(&self) -> &Arc<RecordingConsent> {
            match self {
                RoomCfg::RoomCfg{kind, consent, hasPeople, unknownCeiling, } => consent,
            }
        }
        /// Returns a borrow of the field hasPeople
        pub fn hasPeople(&self) -> &bool {
            match self {
                RoomCfg::RoomCfg{kind, consent, hasPeople, unknownCeiling, } => hasPeople,
            }
        }
        /// Returns a borrow of the field unknownCeiling
        pub fn unknownCeiling(&self) -> &Arc<SpeakerTier> {
            match self {
                RoomCfg::RoomCfg{kind, consent, hasPeople, unknownCeiling, } => unknownCeiling,
            }
        }
    }

    impl Debug
        for RoomCfg {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for RoomCfg {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                RoomCfg::RoomCfg{kind, consent, hasPeople, unknownCeiling, } => {
                    write!(_formatter, "Voice.RoomCfg.RoomCfg(")?;
                    DafnyPrint::fmt_print(kind, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(consent, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(hasPeople, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(unknownCeiling, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for RoomCfg {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (RoomCfg::RoomCfg{kind, consent, hasPeople, unknownCeiling, }, RoomCfg::RoomCfg{kind: _2_kind, consent: _2_consent, hasPeople: _2_hasPeople, unknownCeiling: _2_unknownCeiling, }) => {
                    kind == _2_kind && consent == _2_consent && hasPeople == _2_hasPeople && unknownCeiling == _2_unknownCeiling
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for RoomCfg {}

    impl Hash
        for RoomCfg {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                RoomCfg::RoomCfg{kind, consent, hasPeople, unknownCeiling, } => {
                    Hash::hash(kind, _state);
                    Hash::hash(consent, _state);
                    Hash::hash(hasPeople, _state);
                    Hash::hash(unknownCeiling, _state)
                },
            }
        }
    }

    impl AsRef<RoomCfg>
        for RoomCfg {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// Voice.dfy(141,3)
    #[derive(Clone)]
    pub enum RoomTurn {
        RoomTurn {
            recognized: bool,
            person: Arc<Option<Arc<PersonEntry>>>,
            recordingRequested: bool,
            recordingEveryone: bool
        }
    }

    impl RoomTurn {
        /// Returns a borrow of the field recognized
        pub fn recognized(&self) -> &bool {
            match self {
                RoomTurn::RoomTurn{recognized, person, recordingRequested, recordingEveryone, } => recognized,
            }
        }
        /// Returns a borrow of the field person
        pub fn person(&self) -> &Arc<Option<Arc<PersonEntry>>> {
            match self {
                RoomTurn::RoomTurn{recognized, person, recordingRequested, recordingEveryone, } => person,
            }
        }
        /// Returns a borrow of the field recordingRequested
        pub fn recordingRequested(&self) -> &bool {
            match self {
                RoomTurn::RoomTurn{recognized, person, recordingRequested, recordingEveryone, } => recordingRequested,
            }
        }
        /// Returns a borrow of the field recordingEveryone
        pub fn recordingEveryone(&self) -> &bool {
            match self {
                RoomTurn::RoomTurn{recognized, person, recordingRequested, recordingEveryone, } => recordingEveryone,
            }
        }
    }

    impl Debug
        for RoomTurn {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for RoomTurn {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                RoomTurn::RoomTurn{recognized, person, recordingRequested, recordingEveryone, } => {
                    write!(_formatter, "Voice.RoomTurn.RoomTurn(")?;
                    DafnyPrint::fmt_print(recognized, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(person, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(recordingRequested, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(recordingEveryone, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for RoomTurn {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (RoomTurn::RoomTurn{recognized, person, recordingRequested, recordingEveryone, }, RoomTurn::RoomTurn{recognized: _2_recognized, person: _2_person, recordingRequested: _2_recordingRequested, recordingEveryone: _2_recordingEveryone, }) => {
                    recognized == _2_recognized && person == _2_person && recordingRequested == _2_recordingRequested && recordingEveryone == _2_recordingEveryone
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for RoomTurn {}

    impl Hash
        for RoomTurn {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                RoomTurn::RoomTurn{recognized, person, recordingRequested, recordingEveryone, } => {
                    Hash::hash(recognized, _state);
                    Hash::hash(person, _state);
                    Hash::hash(recordingRequested, _state);
                    Hash::hash(recordingEveryone, _state)
                },
            }
        }
    }

    impl AsRef<RoomTurn>
        for RoomTurn {
        fn as_ref(&self) -> &Self {
            self
        }
    }
}
/// ZoneIsolation.dfy(29,1)
pub mod ZoneIsolation {
    pub use ::std::sync::Arc;
    pub use ::dafny_runtime::integer_range;
    pub use ::dafny_runtime::int;
    pub use ::dafny_runtime::DafnyInt;
    pub use ::std::marker::Sync;
    pub use ::std::marker::Send;
    pub use ::dafny_runtime::_System::nat;
    pub use ::dafny_runtime::set;
    pub use ::dafny_runtime::Map;
    pub use ::dafny_runtime::Set;
    pub use ::dafny_runtime::Sequence;
    pub use ::dafny_runtime::seq;
    pub use crate::ZoneIsolation::Option::None;
    pub use ::dafny_runtime::SetBuilder;
    pub use ::dafny_runtime::map;
    pub use ::dafny_runtime::DafnyChar;
    pub use ::dafny_runtime::string_of;
    pub use ::dafny_runtime::euclidian_modulo;
    pub use ::dafny_runtime::euclidian_division;
    pub use ::dafny_runtime::Zero;
    pub use ::dafny_runtime::DafnyType;
    pub use ::std::fmt::Debug;
    pub use ::std::fmt::Formatter;
    pub use ::std::fmt::Result;
    pub use ::dafny_runtime::DafnyPrint;
    pub use ::std::cmp::Eq;
    pub use ::std::hash::Hash;
    pub use ::std::cmp::PartialEq;
    pub use ::std::hash::Hasher;
    pub use ::std::convert::AsRef;

    pub struct _default {}

    impl _default {
        /// ZoneIsolation.dfy(87,3)
        pub fn ValidConfig(cfg: &Arc<ZonesConfig>) -> bool {
            cfg.zones().contains(cfg.defaultZone()) && integer_range(int!(0), cfg.rules().cardinality()).all(({
                    let mut cfg = cfg.clone();
                    Arc::new(move |__forall_var_0: DafnyInt| -> bool{
            let mut i: DafnyInt = __forall_var_0.clone();
            !(int!(0) <= i.clone() && i.clone() < cfg.rules().cardinality()) || cfg.zones().contains(cfg.rules().get(&i).zone()) && int!(0) < cfg.rules().get(&i).ttlMin().clone()
        }) as Arc<dyn ::std::ops::Fn(_) -> _ + Sync + Send>
                }).as_ref()) && cfg.zones().keys().iter().all(({
                    let mut cfg = cfg.clone();
                    Arc::new(move |__forall_var_1: &nat| -> bool{
            let mut z: DafnyInt = __forall_var_1.clone();
            !cfg.zones().contains(&z) || cfg.zones().get(&z).id().clone() == z.clone() && cfg.zones().get(&z).crossZoneRead().clone() == set!{}
        }) as Arc<dyn ::std::ops::Fn(&_) -> _ + Sync + Send>
                }).as_ref())
        }
        /// ZoneIsolation.dfy(96,3)
        pub fn ValidState(cfg: &Arc<ZonesConfig>, st: &Map<nat, Arc<Override>>) -> bool {
            st.keys().iter().all(({
                    let mut st = st.clone();
                    let mut cfg = cfg.clone();
                    Arc::new(move |__forall_var_0: &nat| -> bool{
            let mut k: DafnyInt = __forall_var_0.clone();
            !st.contains(&k) || cfg.zones().contains(st.get(&k).zone())
        }) as Arc<dyn ::std::ops::Fn(&_) -> _ + Sync + Send>
                }).as_ref())
        }
        /// ZoneIsolation.dfy(102,3)
        pub fn DisjointEvents(events: &Map<nat, Set<nat>>) -> bool {
            events.keys().iter().all(({
                    let mut events = events.clone();
                    Arc::new(move |__forall_var_0: &nat| -> bool{
            let mut z1: DafnyInt = __forall_var_0.clone();
            (&events).keys().iter().all(({
                    let mut z1 = z1.clone();
                    let mut events = events.clone();
                    Arc::new(move |__forall_var_1: &nat| -> bool{
            let mut z2: DafnyInt = __forall_var_1.clone();
            !(events.contains(&z1) && events.contains(&z2) && z1.clone() != z2.clone()) || events.get(&z1).disjoint(&events.get(&z2))
        }) as Arc<dyn ::std::ops::Fn(&_) -> _ + Sync + Send>
                }).as_ref())
        }) as Arc<dyn ::std::ops::Fn(&_) -> _ + Sync + Send>
                }).as_ref())
        }
        /// ZoneIsolation.dfy(112,3)
        pub fn Keyed(session: &nat) -> bool {
            session.clone() != int!(0)
        }
        /// ZoneIsolation.dfy(115,3)
        pub fn ZoneRank(z: &Arc<Zone>) -> nat {
            if z.wildcard().clone() {
                int!(b"1000000")
            } else {
                z.readerCount().clone()
            }
        }
        /// ZoneIsolation.dfy(119,3)
        pub fn BetterZone(cfg: &Arc<ZonesConfig>, a: &nat, b: &nat) -> bool {
            let mut ra: nat = _default::ZoneRank(&cfg.zones().get(a));
            let mut rb: nat = _default::ZoneRank(&cfg.zones().get(b));
            ra.clone() < rb.clone() || ra.clone() == rb.clone() && a.clone() < b.clone()
        }
        /// ZoneIsolation.dfy(127,3)
        pub fn Pick(cfg: &Arc<ZonesConfig>, candidates: &Sequence<nat>) -> nat {
            if candidates.cardinality() == int!(1) {
                candidates.get(&int!(0))
            } else {
                let mut rest: nat = _default::Pick(cfg, &candidates.drop(&int!(1)));
                if _default::BetterZone(cfg, &candidates.get(&int!(0)), &rest) {
                    candidates.get(&int!(0))
                } else {
                    rest.clone()
                }
            }
        }
        /// ZoneIsolation.dfy(142,3)
        pub fn HasExitOrDefaultPhrase(rules: &Sequence<Arc<Rule>>, defaultZone: &nat) -> bool {
            let mut _r0 = rules.clone();
            let mut _r1 = defaultZone.clone();
            'TAIL_CALL_START: loop {
                let rules = _r0;
                let defaultZone = _r1;
                if rules.cardinality() == int!(0) {
                    return false;
                } else {
                    if rules.get(&int!(0)).exitHit().clone() || rules.get(&int!(0)).zone().clone() == defaultZone.clone() && rules.get(&int!(0)).phraseHit().clone() {
                        return true;
                    } else {
                        let mut _in0: Sequence<Arc<Rule>> = rules.drop(&int!(1));
                        let mut _in1: nat = defaultZone.clone();
                        _r0 = _in0.clone();
                        _r1 = _in1.clone();
                        continue 'TAIL_CALL_START;
                    }
                }
            }
        }
        /// ZoneIsolation.dfy(153,3)
        pub fn FilterPhraseNonDefault(rules: &Sequence<Arc<Rule>>, defaultZone: &nat) -> Sequence<Arc<Rule>> {
            if rules.cardinality() == int!(0) {
                seq![] as Sequence<Arc<Rule>>
            } else {
                let mut tail: Sequence<Arc<Rule>> = _default::FilterPhraseNonDefault(&rules.drop(&int!(1)), defaultZone);
                if rules.get(&int!(0)).phraseHit().clone() && rules.get(&int!(0)).zone().clone() != defaultZone.clone() {
                    seq![rules.get(&int!(0))].concat(&tail)
                } else {
                    tail.clone()
                }
            }
        }
        /// ZoneIsolation.dfy(163,3)
        pub fn FilterAccount(rules: &Sequence<Arc<Rule>>) -> Sequence<Arc<Rule>> {
            if rules.cardinality() == int!(0) {
                seq![] as Sequence<Arc<Rule>>
            } else {
                let mut tail: Sequence<Arc<Rule>> = _default::FilterAccount(&rules.drop(&int!(1)));
                if rules.get(&int!(0)).accountHit().clone() {
                    seq![rules.get(&int!(0))].concat(&tail)
                } else {
                    tail.clone()
                }
            }
        }
        /// ZoneIsolation.dfy(173,3)
        pub fn FilterDevice(rules: &Sequence<Arc<Rule>>) -> Sequence<Arc<Rule>> {
            if rules.cardinality() == int!(0) {
                seq![] as Sequence<Arc<Rule>>
            } else {
                let mut tail: Sequence<Arc<Rule>> = _default::FilterDevice(&rules.drop(&int!(1)));
                if rules.get(&int!(0)).deviceHit().clone() {
                    seq![rules.get(&int!(0))].concat(&tail)
                } else {
                    tail.clone()
                }
            }
        }
        /// ZoneIsolation.dfy(183,3)
        pub fn FilterRoom(rules: &Sequence<Arc<Rule>>) -> Sequence<Arc<Rule>> {
            if rules.cardinality() == int!(0) {
                seq![] as Sequence<Arc<Rule>>
            } else {
                let mut tail: Sequence<Arc<Rule>> = _default::FilterRoom(&rules.drop(&int!(1)));
                if rules.get(&int!(0)).roomHit().clone() {
                    seq![rules.get(&int!(0))].concat(&tail)
                } else {
                    tail.clone()
                }
            }
        }
        /// ZoneIsolation.dfy(193,3)
        pub fn FilterWindowOnly(rules: &Sequence<Arc<Rule>>) -> Sequence<Arc<Rule>> {
            if rules.cardinality() == int!(0) {
                seq![] as Sequence<Arc<Rule>>
            } else {
                let mut tail: Sequence<Arc<Rule>> = _default::FilterWindowOnly(&rules.drop(&int!(1)));
                if rules.get(&int!(0)).windowOnlyHit().clone() {
                    seq![rules.get(&int!(0))].concat(&tail)
                } else {
                    tail.clone()
                }
            }
        }
        /// ZoneIsolation.dfy(203,3)
        pub fn RuleZones(rules: &Sequence<Arc<Rule>>) -> Sequence<nat> {
            let mut _accumulator: Sequence<nat> = seq![] as Sequence<nat>;
            let mut _r0 = rules.clone();
            'TAIL_CALL_START: loop {
                let rules = _r0;
                if rules.cardinality() == int!(0) {
                    return _accumulator.concat(&(seq![] as Sequence<nat>));
                } else {
                    _accumulator = _accumulator.concat(&seq![rules.get(&int!(0)).zone().clone()]);
                    let mut _in0: Sequence<Arc<Rule>> = rules.drop(&int!(1));
                    _r0 = _in0.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// ZoneIsolation.dfy(212,3)
        pub fn MaxTtlForZone(rules: &Sequence<Arc<Rule>>, z: &nat) -> nat {
            if rules.cardinality() == int!(0) {
                int!(0)
            } else {
                let mut rest: nat = _default::MaxTtlForZone(&rules.drop(&int!(1)), z);
                if rules.get(&int!(0)).zone().clone() == z.clone() && rest.clone() < rules.get(&int!(0)).ttlMin().clone() {
                    rules.get(&int!(0)).ttlMin().clone()
                } else {
                    rest.clone()
                }
            }
        }
        /// ZoneIsolation.dfy(241,3)
        pub fn PickRules(cfg: &Arc<ZonesConfig>, sub: &Sequence<Arc<Rule>>) -> nat {
            _default::Pick(cfg, &_default::RuleZones(sub))
        }
        /// ZoneIsolation.dfy(252,3)
        pub fn SelectTier2To6Zone(cfg: &Arc<ZonesConfig>) -> nat {
            let mut acc: Sequence<Arc<Rule>> = _default::FilterAccount(cfg.rules());
            if int!(0) < acc.cardinality() {
                _default::PickRules(cfg, &acc)
            } else {
                let mut dev: Sequence<Arc<Rule>> = _default::FilterDevice(cfg.rules());
                if int!(0) < dev.cardinality() {
                    _default::PickRules(cfg, &dev)
                } else {
                    let mut rm: Sequence<Arc<Rule>> = _default::FilterRoom(cfg.rules());
                    if int!(0) < rm.cardinality() {
                        _default::PickRules(cfg, &rm)
                    } else {
                        let mut win: Sequence<Arc<Rule>> = _default::FilterWindowOnly(cfg.rules());
                        if int!(0) < win.cardinality() {
                            _default::PickRules(cfg, &win)
                        } else {
                            cfg.defaultZone().clone()
                        }
                    }
                }
            }
        }
        /// ZoneIsolation.dfy(284,3)
        pub fn Select(cfg: &Arc<ZonesConfig>, st: &Map<nat, Arc<Override>>, ctx: &Arc<Ctx>) -> (nat, Map<nat, Arc<Override>>) {
            let mut k: nat = ctx.session().clone();
            let mut keyed: bool = _default::Keyed(&k);
            if ctx.hasUtterance().clone() && _default::HasExitOrDefaultPhrase(cfg.rules(), cfg.defaultZone()) {
                (
                    cfg.defaultZone().clone(),
                    if keyed {
                        st.subtract(&set!{k.clone()})
                    } else {
                        st.clone()
                    }
                )
            } else {
                let mut phraseHits: Sequence<Arc<Rule>> = if ctx.hasUtterance().clone() {
                        _default::FilterPhraseNonDefault(cfg.rules(), cfg.defaultZone())
                    } else {
                        seq![] as Sequence<Arc<Rule>>
                    };
                if int!(0) < phraseHits.cardinality() {
                    let mut winner: nat = _default::PickRules(cfg, &phraseHits);
                    let mut ttl: nat = _default::MaxTtlForZone(&phraseHits, &winner);
                    (
                        winner.clone(),
                        if keyed {
                            st.update_index(&k, &Arc::new(Override::Override {
                                        zone: winner.clone(),
                                        expiresMin: ctx.nowMin().clone() + ttl.clone()
                                    }))
                        } else {
                            st.clone()
                        }
                    )
                } else {
                    if keyed && st.contains(&k) && ctx.nowMin().clone() < st.get(&k).expiresMin().clone() {
                        (
                            st.get(&k).zone().clone(),
                            st.clone()
                        )
                    } else {
                        let mut stAfter: Map<nat, Arc<Override>> = if keyed && st.contains(&k) {
                                st.subtract(&set!{k.clone()})
                            } else {
                                st.clone()
                            };
                        (
                            _default::SelectTier2To6Zone(cfg),
                            stAfter.clone()
                        )
                    }
                }
            }
        }
        /// ZoneIsolation.dfy(313,3)
        pub fn AllowsReader(z: &Arc<Zone>, person: &Arc<Option<nat>>, roster: &Set<nat>) -> bool {
            let mut _source0: Arc<Option<nat>> = person.clone();
            if matches!((&_source0).as_ref(), None{ .. }) {
                false
            } else {
                let mut ___mcc_h0: nat = _source0.value().clone();
                let mut p: nat = ___mcc_h0.clone();
                roster.contains(&p) && (z.wildcard().clone() || z.readerAllowed().contains(&p))
            }
        }
        /// ZoneIsolation.dfy(320,3)
        pub fn ReadZones(cfg: &Arc<ZonesConfig>, routed: &nat) -> Set<nat> {
            set!{routed.clone()}.merge(cfg.zones().get(routed).crossZoneRead())
        }
        /// ZoneIsolation.dfy(328,3)
        pub fn ReadFor(cfg: &Arc<ZonesConfig>, roster: &Set<nat>, events: &Map<nat, Set<nat>>, routed: &nat, person: &Arc<Option<nat>>) -> Set<nat> {
            if _default::AllowsReader(&cfg.zones().get(routed), person, roster) {
                _default::UnionOver(events, &_default::ReadZones(cfg, routed))
            } else {
                set!{}
            }
        }
        /// ZoneIsolation.dfy(345,3)
        pub fn UnionOver(events: &Map<nat, Set<nat>>, zs: &Set<nat>) -> Set<nat> {
            (&({
                let mut zs = zs.clone();
                let mut events = events.clone();
                Arc::new(move || -> Set<nat>{
            let mut _coll0: SetBuilder<nat> = SetBuilder::<nat>::new();
            for __compr_0 in (&zs).iter().cloned() {
                let mut z: DafnyInt = __compr_0.clone();
                if zs.contains(&z) && events.contains(&z) {
                    for __compr_1 in (&events.get(&z)).iter().cloned() {
                        let mut e: nat = __compr_1.clone();
                        if {
                                let x: DafnyInt = e.clone();
                                int!(0) <= x.clone()
                            } {
                            if events.get(&z).contains(&e) {
                                _coll0.add(&e)
                            }
                        }
                    }
                }
            }
            _coll0.build()
        }) as Arc<dyn ::std::ops::Fn() -> _ + Sync + Send>
            }))()
        }
        /// ZoneIsolation.dfy(580,3)
        pub fn WitnessZones() -> Map<nat, Arc<Zone>> {
            map![int!(0) => Arc::new(Zone::Zone {
                        id: int!(0),
                        wildcard: true,
                        readerCount: int!(0),
                        crossZoneRead: set!{},
                        readerAllowed: set!{}
                    }), int!(1) => Arc::new(Zone::Zone {
                        id: int!(1),
                        wildcard: false,
                        readerCount: int!(2),
                        crossZoneRead: set!{},
                        readerAllowed: set!{int!(10), int!(11)}
                    }), int!(2) => Arc::new(Zone::Zone {
                        id: int!(2),
                        wildcard: false,
                        readerCount: int!(1),
                        crossZoneRead: set!{},
                        readerAllowed: set!{int!(10)}
                    })]
        }
        /// ZoneIsolation.dfy(803,3)
        pub fn BuildTurnRules(specs: &Sequence<Arc<RuleSpec>>, hits: &Sequence<Arc<TurnHits>>) -> Sequence<Arc<Rule>> {
            let mut _accumulator: Sequence<Arc<Rule>> = seq![] as Sequence<Arc<Rule>>;
            let mut _r0 = specs.clone();
            let mut _r1 = hits.clone();
            'TAIL_CALL_START: loop {
                let specs = _r0;
                let hits = _r1;
                if specs.cardinality() == int!(0) {
                    return _accumulator.concat(&(seq![] as Sequence<Arc<Rule>>));
                } else {
                    _accumulator = _accumulator.concat(&seq![Arc::new(Rule::Rule {
                                        zone: specs.get(&int!(0)).zone().clone(),
                                        ttlMin: specs.get(&int!(0)).ttlMin().clone(),
                                        phraseHit: specs.get(&int!(0)).hasPhrase().clone() && hits.get(&int!(0)).phrase().clone(),
                                        exitHit: specs.get(&int!(0)).hasExit().clone() && hits.get(&int!(0)).exit().clone(),
                                        accountHit: specs.get(&int!(0)).hasAccount().clone() && hits.get(&int!(0)).account().clone(),
                                        deviceHit: specs.get(&int!(0)).hasDevice().clone() && hits.get(&int!(0)).device().clone(),
                                        roomHit: specs.get(&int!(0)).hasRoom().clone() && hits.get(&int!(0)).room().clone(),
                                        windowOnlyHit: specs.get(&int!(0)).hasWindowOnly().clone() && hits.get(&int!(0)).windowOnly().clone()
                                    })]);
                    let mut _in0: Sequence<Arc<RuleSpec>> = specs.drop(&int!(1));
                    let mut _in1: Sequence<Arc<TurnHits>> = hits.drop(&int!(1));
                    _r0 = _in0.clone();
                    _r1 = _in1.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// ZoneIsolation.dfy(823,3)
        pub fn RunTurns(defaultZone: &nat, zones: &Map<nat, Arc<Zone>>, specs: &Sequence<Arc<RuleSpec>>, st: &Map<nat, Arc<Override>>, turns: &Sequence<Arc<TurnInput>>) -> Sequence<nat> {
            let mut _accumulator: Sequence<nat> = seq![] as Sequence<nat>;
            let mut _r0 = defaultZone.clone();
            let mut _r1 = zones.clone();
            let mut _r2 = specs.clone();
            let mut _r3 = st.clone();
            let mut _r4 = turns.clone();
            'TAIL_CALL_START: loop {
                let defaultZone = _r0;
                let zones = _r1;
                let specs = _r2;
                let st = _r3;
                let turns = _r4;
                if turns.cardinality() == int!(0) {
                    return _accumulator.concat(&(seq![] as Sequence<nat>));
                } else {
                    let mut rules: Sequence<Arc<Rule>> = _default::BuildTurnRules(&specs, turns.get(&int!(0)).hits());
                    let mut cfg: Arc<ZonesConfig> = Arc::new(ZonesConfig::ZonesConfig {
                                defaultZone: defaultZone.clone(),
                                zones: zones.clone(),
                                rules: rules.clone()
                            });
                    let mut ctx: Arc<Ctx> = Arc::new(Ctx::Ctx {
                                session: turns.get(&int!(0)).session().clone(),
                                hasUtterance: turns.get(&int!(0)).hasUtterance().clone(),
                                nowMin: turns.get(&int!(0)).nowMin().clone()
                            });
                    let mut res: (nat, Map<nat, Arc<Override>>) = _default::Select(&cfg, &st, &ctx);
                    _accumulator = _accumulator.concat(&seq![res.0.clone()]);
                    let mut _in0: nat = defaultZone.clone();
                    let mut _in1: Map<nat, Arc<Zone>> = zones.clone();
                    let mut _in2: Sequence<Arc<RuleSpec>> = specs.clone();
                    let mut _in3: Map<nat, Arc<Override>> = res.1.clone();
                    let mut _in4: Sequence<Arc<TurnInput>> = turns.drop(&int!(1));
                    _r0 = _in0.clone();
                    _r1 = _in1.clone();
                    _r2 = _in2.clone();
                    _r3 = _in3.clone();
                    _r4 = _in4.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// ZoneIsolation.dfy(846,3)
        pub fn ZoneToJson(z: &Arc<Zone>) -> Sequence<DafnyChar> {
            crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("id"), &crate::Json::_default::NatToString(z.id())), crate::Json::_default::Field(&string_of("wildcard"), &crate::Json::_default::Bool(z.wildcard().clone())), crate::Json::_default::Field(&string_of("reader_count"), &crate::Json::_default::NatToString(z.readerCount()))])
        }
        /// ZoneIsolation.dfy(854,3)
        pub fn MapZonesToJson(zs: &Sequence<Arc<Zone>>) -> Sequence<Sequence<DafnyChar>> {
            let mut _accumulator: Sequence<Sequence<DafnyChar>> = seq![] as Sequence<Sequence<DafnyChar>>;
            let mut _r0 = zs.clone();
            'TAIL_CALL_START: loop {
                let zs = _r0;
                if zs.cardinality() == int!(0) {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<DafnyChar>>));
                } else {
                    _accumulator = _accumulator.concat(&seq![_default::ZoneToJson(&zs.get(&int!(0)))]);
                    let mut _in0: Sequence<Arc<Zone>> = zs.drop(&int!(1));
                    _r0 = _in0.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// ZoneIsolation.dfy(861,3)
        pub fn RuleSpecToJson(r: &Arc<RuleSpec>) -> Sequence<DafnyChar> {
            crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("zone"), &crate::Json::_default::NatToString(r.zone())), crate::Json::_default::Field(&string_of("ttl_min"), &crate::Json::_default::NatToString(r.ttlMin())), crate::Json::_default::Field(&string_of("phrase"), &crate::Json::_default::Bool(r.hasPhrase().clone())), crate::Json::_default::Field(&string_of("exit"), &crate::Json::_default::Bool(r.hasExit().clone())), crate::Json::_default::Field(&string_of("account"), &crate::Json::_default::Bool(r.hasAccount().clone())), crate::Json::_default::Field(&string_of("device"), &crate::Json::_default::Bool(r.hasDevice().clone())), crate::Json::_default::Field(&string_of("room"), &crate::Json::_default::Bool(r.hasRoom().clone())), crate::Json::_default::Field(&string_of("window_only"), &crate::Json::_default::Bool(r.hasWindowOnly().clone()))])
        }
        /// ZoneIsolation.dfy(874,3)
        pub fn MapRuleSpecsToJson(rs: &Sequence<Arc<RuleSpec>>) -> Sequence<Sequence<DafnyChar>> {
            let mut _accumulator: Sequence<Sequence<DafnyChar>> = seq![] as Sequence<Sequence<DafnyChar>>;
            let mut _r0 = rs.clone();
            'TAIL_CALL_START: loop {
                let rs = _r0;
                if rs.cardinality() == int!(0) {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<DafnyChar>>));
                } else {
                    _accumulator = _accumulator.concat(&seq![_default::RuleSpecToJson(&rs.get(&int!(0)))]);
                    let mut _in0: Sequence<Arc<RuleSpec>> = rs.drop(&int!(1));
                    _r0 = _in0.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// ZoneIsolation.dfy(881,3)
        pub fn TurnHitsToJson(h: &Arc<TurnHits>) -> Sequence<DafnyChar> {
            crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("phrase"), &crate::Json::_default::Bool(h.phrase().clone())), crate::Json::_default::Field(&string_of("exit"), &crate::Json::_default::Bool(h.exit().clone())), crate::Json::_default::Field(&string_of("account"), &crate::Json::_default::Bool(h.account().clone())), crate::Json::_default::Field(&string_of("device"), &crate::Json::_default::Bool(h.device().clone())), crate::Json::_default::Field(&string_of("room"), &crate::Json::_default::Bool(h.room().clone())), crate::Json::_default::Field(&string_of("window_only"), &crate::Json::_default::Bool(h.windowOnly().clone()))])
        }
        /// ZoneIsolation.dfy(892,3)
        pub fn MapTurnHitsToJson(hs: &Sequence<Arc<TurnHits>>) -> Sequence<Sequence<DafnyChar>> {
            let mut _accumulator: Sequence<Sequence<DafnyChar>> = seq![] as Sequence<Sequence<DafnyChar>>;
            let mut _r0 = hs.clone();
            'TAIL_CALL_START: loop {
                let hs = _r0;
                if hs.cardinality() == int!(0) {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<DafnyChar>>));
                } else {
                    _accumulator = _accumulator.concat(&seq![_default::TurnHitsToJson(&hs.get(&int!(0)))]);
                    let mut _in0: Sequence<Arc<TurnHits>> = hs.drop(&int!(1));
                    _r0 = _in0.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// ZoneIsolation.dfy(899,3)
        pub fn TurnInputToJson(t: &Arc<TurnInput>) -> Sequence<DafnyChar> {
            crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("session"), &crate::Json::_default::NatToString(t.session())), crate::Json::_default::Field(&string_of("now_min"), &crate::Json::_default::NatToString(t.nowMin())), crate::Json::_default::Field(&string_of("has_utterance"), &crate::Json::_default::Bool(t.hasUtterance().clone())), crate::Json::_default::Field(&string_of("hits"), &crate::Json::_default::Arr(&_default::MapTurnHitsToJson(t.hits())))])
        }
        /// ZoneIsolation.dfy(908,3)
        pub fn MapTurnsToJson(ts: &Sequence<Arc<TurnInput>>) -> Sequence<Sequence<DafnyChar>> {
            let mut _accumulator: Sequence<Sequence<DafnyChar>> = seq![] as Sequence<Sequence<DafnyChar>>;
            let mut _r0 = ts.clone();
            'TAIL_CALL_START: loop {
                let ts = _r0;
                if ts.cardinality() == int!(0) {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<DafnyChar>>));
                } else {
                    _accumulator = _accumulator.concat(&seq![_default::TurnInputToJson(&ts.get(&int!(0)))]);
                    let mut _in0: Sequence<Arc<TurnInput>> = ts.drop(&int!(1));
                    _r0 = _in0.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// ZoneIsolation.dfy(915,3)
        pub fn MapNatsToJson(ns: &Sequence<nat>) -> Sequence<Sequence<DafnyChar>> {
            let mut _accumulator: Sequence<Sequence<DafnyChar>> = seq![] as Sequence<Sequence<DafnyChar>>;
            let mut _r0 = ns.clone();
            'TAIL_CALL_START: loop {
                let ns = _r0;
                if ns.cardinality() == int!(0) {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<DafnyChar>>));
                } else {
                    _accumulator = _accumulator.concat(&seq![crate::Json::_default::NatToString(&ns.get(&int!(0)))]);
                    let mut _in0: Sequence<nat> = ns.drop(&int!(1));
                    _r0 = _in0.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// ZoneIsolation.dfy(922,3)
        pub fn VectorToJson(id: &Sequence<DafnyChar>, defaultZone: &nat, zoneList: &Sequence<Arc<Zone>>, zones: &Map<nat, Arc<Zone>>, specs: &Sequence<Arc<RuleSpec>>, turns: &Sequence<Arc<TurnInput>>) -> Sequence<DafnyChar> {
            let mut expectedZones: Sequence<nat> = _default::RunTurns(defaultZone, zones, specs, &(map![] as Map<nat, Arc<Override>>), turns);
            crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("kind"), &crate::Json::_default::Quote(&string_of("zone_route"))), crate::Json::_default::Field(&string_of("id"), &crate::Json::_default::Quote(id)), crate::Json::_default::Field(&string_of("input"), &crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("config"), &crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("default_zone"), &crate::Json::_default::NatToString(defaultZone)), crate::Json::_default::Field(&string_of("zones"), &crate::Json::_default::Arr(&_default::MapZonesToJson(zoneList))), crate::Json::_default::Field(&string_of("rules"), &crate::Json::_default::Arr(&_default::MapRuleSpecsToJson(specs)))])), crate::Json::_default::Field(&string_of("turns"), &crate::Json::_default::Arr(&_default::MapTurnsToJson(turns)))])), crate::Json::_default::Field(&string_of("expected"), &crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("zones"), &crate::Json::_default::Arr(&_default::MapNatsToJson(&expectedZones)))]))])
        }
        /// ZoneIsolation.dfy(957,3)
        pub fn VecZoneList() -> Sequence<Arc<Zone>> {
            seq![Arc::new(Zone::Zone {
                        id: int!(0),
                        wildcard: true,
                        readerCount: int!(0),
                        crossZoneRead: set!{},
                        readerAllowed: set!{}
                    }), Arc::new(Zone::Zone {
                        id: int!(1),
                        wildcard: false,
                        readerCount: int!(2),
                        crossZoneRead: set!{},
                        readerAllowed: set!{int!(10), int!(11)}
                    }), Arc::new(Zone::Zone {
                        id: int!(2),
                        wildcard: false,
                        readerCount: int!(1),
                        crossZoneRead: set!{},
                        readerAllowed: set!{int!(10)}
                    })]
        }
        /// ZoneIsolation.dfy(965,3)
        pub fn VecZoneMap() -> Map<nat, Arc<Zone>> {
            map![int!(0) => Arc::new(Zone::Zone {
                        id: int!(0),
                        wildcard: true,
                        readerCount: int!(0),
                        crossZoneRead: set!{},
                        readerAllowed: set!{}
                    }), int!(1) => Arc::new(Zone::Zone {
                        id: int!(1),
                        wildcard: false,
                        readerCount: int!(2),
                        crossZoneRead: set!{},
                        readerAllowed: set!{int!(10), int!(11)}
                    }), int!(2) => Arc::new(Zone::Zone {
                        id: int!(2),
                        wildcard: false,
                        readerCount: int!(1),
                        crossZoneRead: set!{},
                        readerAllowed: set!{int!(10)}
                    })]
        }
        /// ZoneIsolation.dfy(980,3)
        pub fn Specs3() -> Sequence<Arc<RuleSpec>> {
            seq![Arc::new(RuleSpec::RuleSpec {
                        zone: int!(1),
                        ttlMin: int!(60),
                        hasPhrase: true,
                        hasExit: false,
                        hasAccount: false,
                        hasDevice: true,
                        hasRoom: false,
                        hasWindowOnly: false
                    }), Arc::new(RuleSpec::RuleSpec {
                        zone: int!(2),
                        ttlMin: int!(30),
                        hasPhrase: true,
                        hasExit: false,
                        hasAccount: true,
                        hasDevice: false,
                        hasRoom: false,
                        hasWindowOnly: false
                    }), Arc::new(RuleSpec::RuleSpec {
                        zone: int!(1),
                        ttlMin: int!(90),
                        hasPhrase: false,
                        hasExit: true,
                        hasAccount: false,
                        hasDevice: false,
                        hasRoom: true,
                        hasWindowOnly: false
                    })]
        }
        /// ZoneIsolation.dfy(992,3)
        pub fn Specs4() -> Sequence<Arc<RuleSpec>> {
            _default::Specs3().concat(&seq![Arc::new(RuleSpec::RuleSpec {
                            zone: int!(2),
                            ttlMin: int!(1),
                            hasPhrase: false,
                            hasExit: false,
                            hasAccount: false,
                            hasDevice: false,
                            hasRoom: false,
                            hasWindowOnly: true
                        })])
        }
        /// ZoneIsolation.dfy(1000,3)
        pub fn NoHit() -> Arc<TurnHits> {
            Arc::new(TurnHits::TurnHits {
                    phrase: false,
                    exit: false,
                    account: false,
                    device: false,
                    room: false,
                    windowOnly: false
                })
        }
        /// ZoneIsolation.dfy(1012,3)
        pub fn HitPattern3(idx: &nat) -> Sequence<Arc<TurnHits>> {
            if idx.clone() == int!(0) {
                seq![_default::NoHit(), _default::NoHit(), _default::NoHit()]
            } else {
                if idx.clone() == int!(1) {
                    seq![Arc::new(TurnHits::TurnHits {
                                phrase: true,
                                exit: false,
                                account: false,
                                device: false,
                                room: false,
                                windowOnly: false
                            }), _default::NoHit(), _default::NoHit()]
                } else {
                    if idx.clone() == int!(2) {
                        seq![_default::NoHit(), Arc::new(TurnHits::TurnHits {
                                    phrase: true,
                                    exit: false,
                                    account: false,
                                    device: false,
                                    room: false,
                                    windowOnly: false
                                }), _default::NoHit()]
                    } else {
                        if idx.clone() == int!(3) {
                            seq![_default::NoHit(), _default::NoHit(), Arc::new(TurnHits::TurnHits {
                                        phrase: false,
                                        exit: true,
                                        account: false,
                                        device: false,
                                        room: false,
                                        windowOnly: false
                                    })]
                        } else {
                            if idx.clone() == int!(4) {
                                seq![_default::NoHit(), Arc::new(TurnHits::TurnHits {
                                            phrase: false,
                                            exit: false,
                                            account: true,
                                            device: false,
                                            room: false,
                                            windowOnly: false
                                        }), _default::NoHit()]
                            } else {
                                if idx.clone() == int!(5) {
                                    seq![Arc::new(TurnHits::TurnHits {
                                                phrase: false,
                                                exit: false,
                                                account: false,
                                                device: true,
                                                room: false,
                                                windowOnly: false
                                            }), _default::NoHit(), _default::NoHit()]
                                } else {
                                    seq![_default::NoHit(), _default::NoHit(), Arc::new(TurnHits::TurnHits {
                                                phrase: false,
                                                exit: false,
                                                account: false,
                                                device: false,
                                                room: true,
                                                windowOnly: false
                                            })]
                                }
                            }
                        }
                    }
                }
            }
        }
        /// ZoneIsolation.dfy(1033,3)
        pub fn GenEx1(i: &nat) -> Sequence<Sequence<DafnyChar>> {
            let mut _accumulator: Sequence<Sequence<DafnyChar>> = seq![] as Sequence<Sequence<DafnyChar>>;
            let mut _r0 = i.clone();
            'TAIL_CALL_START: loop {
                let i = _r0;
                if i.clone() == int!(7) {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<DafnyChar>>));
                } else {
                    let mut turns: Sequence<Arc<TurnInput>> = seq![Arc::new(TurnInput::TurnInput {
                                    session: int!(1),
                                    nowMin: int!(0),
                                    hasUtterance: true,
                                    hits: _default::HitPattern3(&i)
                                })];
                    _accumulator = _accumulator.concat(&seq![_default::VectorToJson(&crate::Json::_default::Id(&string_of("zr_ex1_"), &i), &int!(0), &_default::VecZoneList(), &_default::VecZoneMap(), &_default::Specs3(), &turns)]);
                    let mut _in0: DafnyInt = i.clone() + int!(1);
                    _r0 = _in0.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// ZoneIsolation.dfy(1045,3)
        pub fn GenEx2(i: &nat, j: &nat) -> Sequence<Sequence<DafnyChar>> {
            let mut _accumulator: Sequence<Sequence<DafnyChar>> = seq![] as Sequence<Sequence<DafnyChar>>;
            let mut _r0 = i.clone();
            let mut _r1 = j.clone();
            'TAIL_CALL_START: loop {
                let i = _r0;
                let j = _r1;
                if i.clone() == int!(7) {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<DafnyChar>>));
                } else {
                    if j.clone() == int!(7) {
                        let mut _in0: DafnyInt = i.clone() + int!(1);
                        let mut _in1: DafnyInt = int!(0);
                        _r0 = _in0.clone();
                        _r1 = _in1.clone();
                        continue 'TAIL_CALL_START;
                    } else {
                        let mut idx: DafnyInt = i.clone() * int!(7) + j.clone();
                        let mut turns: Sequence<Arc<TurnInput>> = seq![Arc::new(TurnInput::TurnInput {
                                        session: int!(1),
                                        nowMin: int!(0),
                                        hasUtterance: true,
                                        hits: _default::HitPattern3(&i)
                                    }), Arc::new(TurnInput::TurnInput {
                                        session: int!(1),
                                        nowMin: int!(10),
                                        hasUtterance: true,
                                        hits: _default::HitPattern3(&j)
                                    })];
                        _accumulator = _accumulator.concat(&seq![_default::VectorToJson(&crate::Json::_default::Id(&string_of("zr_ex2_"), &idx), &int!(0), &_default::VecZoneList(), &_default::VecZoneMap(), &_default::Specs3(), &turns)]);
                        let mut _in2: nat = i.clone();
                        let mut _in3: DafnyInt = j.clone() + int!(1);
                        _r0 = _in2.clone();
                        _r1 = _in3.clone();
                        continue 'TAIL_CALL_START;
                    }
                }
            }
        }
        /// ZoneIsolation.dfy(1062,3)
        pub fn GenExExpiry(p: &nat, j: &nat) -> Sequence<Sequence<DafnyChar>> {
            let mut _accumulator: Sequence<Sequence<DafnyChar>> = seq![] as Sequence<Sequence<DafnyChar>>;
            let mut _r0 = p.clone();
            let mut _r1 = j.clone();
            'TAIL_CALL_START: loop {
                let p = _r0;
                let j = _r1;
                if p.clone() == int!(2) {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<DafnyChar>>));
                } else {
                    if j.clone() == int!(7) {
                        let mut _in0: DafnyInt = p.clone() + int!(1);
                        let mut _in1: DafnyInt = int!(0);
                        _r0 = _in0.clone();
                        _r1 = _in1.clone();
                        continue 'TAIL_CALL_START;
                    } else {
                        let mut idx: DafnyInt = p.clone() * int!(7) + j.clone();
                        let mut pat0: DafnyInt = if p.clone() == int!(0) {
                                int!(1)
                            } else {
                                int!(2)
                            };
                        let mut turns: Sequence<Arc<TurnInput>> = seq![Arc::new(TurnInput::TurnInput {
                                        session: int!(1),
                                        nowMin: int!(0),
                                        hasUtterance: true,
                                        hits: _default::HitPattern3(&pat0)
                                    }), Arc::new(TurnInput::TurnInput {
                                        session: int!(1),
                                        nowMin: int!(70),
                                        hasUtterance: true,
                                        hits: _default::HitPattern3(&j)
                                    })];
                        _accumulator = _accumulator.concat(&seq![_default::VectorToJson(&crate::Json::_default::Id(&string_of("zr_exp_"), &idx), &int!(0), &_default::VecZoneList(), &_default::VecZoneMap(), &_default::Specs3(), &turns)]);
                        let mut _in2: nat = p.clone();
                        let mut _in3: DafnyInt = j.clone() + int!(1);
                        _r0 = _in2.clone();
                        _r1 = _in3.clone();
                        continue 'TAIL_CALL_START;
                    }
                }
            }
        }
        /// ZoneIsolation.dfy(1081,3)
        pub fn GenExBoundary(p: &nat, k: &nat, j: &nat) -> Sequence<Sequence<DafnyChar>> {
            let mut _accumulator: Sequence<Sequence<DafnyChar>> = seq![] as Sequence<Sequence<DafnyChar>>;
            let mut _r0 = p.clone();
            let mut _r1 = k.clone();
            let mut _r2 = j.clone();
            'TAIL_CALL_START: loop {
                let p = _r0;
                let k = _r1;
                let j = _r2;
                if p.clone() == int!(2) {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<DafnyChar>>));
                } else {
                    if k.clone() == int!(2) {
                        let mut _in0: DafnyInt = p.clone() + int!(1);
                        let mut _in1: DafnyInt = int!(0);
                        let mut _in2: DafnyInt = int!(0);
                        _r0 = _in0.clone();
                        _r1 = _in1.clone();
                        _r2 = _in2.clone();
                        continue 'TAIL_CALL_START;
                    } else {
                        if j.clone() == int!(7) {
                            let mut _in3: nat = p.clone();
                            let mut _in4: DafnyInt = k.clone() + int!(1);
                            let mut _in5: DafnyInt = int!(0);
                            _r0 = _in3.clone();
                            _r1 = _in4.clone();
                            _r2 = _in5.clone();
                            continue 'TAIL_CALL_START;
                        } else {
                            let mut idx: DafnyInt = (p.clone() * int!(2) + k.clone()) * int!(7) + j.clone();
                            let mut pat0: DafnyInt = if p.clone() == int!(0) {
                                    int!(1)
                                } else {
                                    int!(2)
                                };
                            let mut t: DafnyInt = (if p.clone() == int!(0) {
                                        int!(59)
                                    } else {
                                        int!(29)
                                    }) + k.clone();
                            let mut turns: Sequence<Arc<TurnInput>> = seq![Arc::new(TurnInput::TurnInput {
                                            session: int!(1),
                                            nowMin: int!(0),
                                            hasUtterance: true,
                                            hits: _default::HitPattern3(&pat0)
                                        }), Arc::new(TurnInput::TurnInput {
                                            session: int!(1),
                                            nowMin: t.clone(),
                                            hasUtterance: true,
                                            hits: _default::HitPattern3(&j)
                                        })];
                            _accumulator = _accumulator.concat(&seq![_default::VectorToJson(&crate::Json::_default::Id(&string_of("zr_bnd_"), &idx), &int!(0), &_default::VecZoneList(), &_default::VecZoneMap(), &_default::Specs3(), &turns)]);
                            let mut _in6: nat = p.clone();
                            let mut _in7: nat = k.clone();
                            let mut _in8: DafnyInt = j.clone() + int!(1);
                            _r0 = _in6.clone();
                            _r1 = _in7.clone();
                            _r2 = _in8.clone();
                            continue 'TAIL_CALL_START;
                        }
                    }
                }
            }
        }
        /// ZoneIsolation.dfy(1101,3)
        pub fn GenExNoUtterance() -> Sequence<Sequence<DafnyChar>> {
            let mut t0: Sequence<Arc<TurnInput>> = seq![Arc::new(TurnInput::TurnInput {
                            session: int!(1),
                            nowMin: int!(0),
                            hasUtterance: true,
                            hits: _default::HitPattern3(&int!(1))
                        }), Arc::new(TurnInput::TurnInput {
                            session: int!(1),
                            nowMin: int!(10),
                            hasUtterance: false,
                            hits: _default::HitPattern3(&int!(3))
                        })];
            let mut t1: Sequence<Arc<TurnInput>> = seq![Arc::new(TurnInput::TurnInput {
                            session: int!(1),
                            nowMin: int!(0),
                            hasUtterance: true,
                            hits: _default::HitPattern3(&int!(1))
                        }), Arc::new(TurnInput::TurnInput {
                            session: int!(1),
                            nowMin: int!(10),
                            hasUtterance: false,
                            hits: _default::HitPattern3(&int!(2))
                        })];
            let mut t2: Sequence<Arc<TurnInput>> = seq![Arc::new(TurnInput::TurnInput {
                            session: int!(1),
                            nowMin: int!(0),
                            hasUtterance: true,
                            hits: _default::HitPattern3(&int!(2))
                        }), Arc::new(TurnInput::TurnInput {
                            session: int!(1),
                            nowMin: int!(10),
                            hasUtterance: false,
                            hits: _default::HitPattern3(&int!(3))
                        })];
            let mut t3: Sequence<Arc<TurnInput>> = seq![Arc::new(TurnInput::TurnInput {
                            session: int!(1),
                            nowMin: int!(0),
                            hasUtterance: true,
                            hits: _default::HitPattern3(&int!(0))
                        }), Arc::new(TurnInput::TurnInput {
                            session: int!(1),
                            nowMin: int!(10),
                            hasUtterance: false,
                            hits: _default::HitPattern3(&int!(1))
                        })];
            seq![_default::VectorToJson(&string_of("zr_noutt_0"), &int!(0), &_default::VecZoneList(), &_default::VecZoneMap(), &_default::Specs3(), &t0), _default::VectorToJson(&string_of("zr_noutt_1"), &int!(0), &_default::VecZoneList(), &_default::VecZoneMap(), &_default::Specs3(), &t1), _default::VectorToJson(&string_of("zr_noutt_2"), &int!(0), &_default::VecZoneList(), &_default::VecZoneMap(), &_default::Specs3(), &t2), _default::VectorToJson(&string_of("zr_noutt_3"), &int!(0), &_default::VecZoneList(), &_default::VecZoneMap(), &_default::Specs3(), &t3)]
        }
        /// ZoneIsolation.dfy(1115,3)
        pub fn InterPattern1(i: &nat) -> nat {
            if i.clone() == int!(0) {
                int!(1)
            } else {
                if i.clone() == int!(1) {
                    int!(2)
                } else {
                    if i.clone() == int!(2) {
                        int!(3)
                    } else {
                        int!(4)
                    }
                }
            }
        }
        /// ZoneIsolation.dfy(1121,3)
        pub fn InterPattern2(j: &nat) -> nat {
            if j.clone() == int!(0) {
                int!(0)
            } else {
                if j.clone() == int!(1) {
                    int!(2)
                } else {
                    if j.clone() == int!(2) {
                        int!(3)
                    } else {
                        int!(5)
                    }
                }
            }
        }
        /// ZoneIsolation.dfy(1127,3)
        pub fn GenInterleaved(i: &nat, j: &nat) -> Sequence<Sequence<DafnyChar>> {
            let mut _accumulator: Sequence<Sequence<DafnyChar>> = seq![] as Sequence<Sequence<DafnyChar>>;
            let mut _r0 = i.clone();
            let mut _r1 = j.clone();
            'TAIL_CALL_START: loop {
                let i = _r0;
                let j = _r1;
                if i.clone() == int!(4) {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<DafnyChar>>));
                } else {
                    if j.clone() == int!(4) {
                        let mut _in0: DafnyInt = i.clone() + int!(1);
                        let mut _in1: DafnyInt = int!(0);
                        _r0 = _in0.clone();
                        _r1 = _in1.clone();
                        continue 'TAIL_CALL_START;
                    } else {
                        let mut idx: DafnyInt = i.clone() * int!(4) + j.clone();
                        let mut turns: Sequence<Arc<TurnInput>> = seq![Arc::new(TurnInput::TurnInput {
                                        session: int!(1),
                                        nowMin: int!(0),
                                        hasUtterance: true,
                                        hits: _default::HitPattern3(&_default::InterPattern1(&i))
                                    }), Arc::new(TurnInput::TurnInput {
                                        session: int!(2),
                                        nowMin: int!(5),
                                        hasUtterance: true,
                                        hits: _default::HitPattern3(&_default::InterPattern2(&j))
                                    }), Arc::new(TurnInput::TurnInput {
                                        session: int!(1),
                                        nowMin: int!(10),
                                        hasUtterance: true,
                                        hits: _default::HitPattern3(&int!(0))
                                    })];
                        _accumulator = _accumulator.concat(&seq![_default::VectorToJson(&crate::Json::_default::Id(&string_of("zr_inter_"), &idx), &int!(0), &_default::VecZoneList(), &_default::VecZoneMap(), &_default::Specs3(), &turns)]);
                        let mut _in2: nat = i.clone();
                        let mut _in3: DafnyInt = j.clone() + int!(1);
                        _r0 = _in2.clone();
                        _r1 = _in3.clone();
                        continue 'TAIL_CALL_START;
                    }
                }
            }
        }
        /// ZoneIsolation.dfy(1145,3)
        pub fn LcgNext(seed: &nat) -> nat {
            euclidian_modulo(int!(75) * seed.clone() + int!(74), int!(b"65537"))
        }
        /// ZoneIsolation.dfy(1149,3)
        pub fn GenHitsForSpecs(specs: &Sequence<Arc<RuleSpec>>, seed: &nat) -> (Sequence<Arc<TurnHits>>, nat) {
            if specs.cardinality() == int!(0) {
                (
                    seq![] as Sequence<Arc<TurnHits>>,
                    seed.clone()
                )
            } else {
                let mut s1: nat = _default::LcgNext(seed);
                let mut s2: nat = _default::LcgNext(&s1);
                let mut sp: Arc<RuleSpec> = specs.get(&int!(0));
                let mut h: Arc<TurnHits> = Arc::new(TurnHits::TurnHits {
                            phrase: sp.hasPhrase().clone() && euclidian_modulo(s1.clone(), int!(5)) == int!(0),
                            exit: sp.hasExit().clone() && euclidian_modulo(euclidian_division(s1.clone(), int!(5)), int!(6)) == int!(0),
                            account: sp.hasAccount().clone() && euclidian_modulo(euclidian_division(s1.clone(), int!(30)), int!(4)) == int!(0),
                            device: sp.hasDevice().clone() && euclidian_modulo(s2.clone(), int!(4)) == int!(0),
                            room: sp.hasRoom().clone() && euclidian_modulo(euclidian_division(s2.clone(), int!(4)), int!(4)) == int!(0),
                            windowOnly: sp.hasWindowOnly().clone() && euclidian_modulo(euclidian_division(s2.clone(), int!(16)), int!(3)) == int!(0)
                        });
                let mut tail: (Sequence<Arc<TurnHits>>, nat) = _default::GenHitsForSpecs(&specs.drop(&int!(1)), &s2);
                (
                    seq![h.clone()].concat(&tail.0.clone()),
                    tail.1.clone()
                )
            }
        }
        /// ZoneIsolation.dfy(1170,3)
        pub fn GenRandomTurns(specs: &Sequence<Arc<RuleSpec>>, count: &nat, nowMin: &nat, seed: &nat) -> (Sequence<Arc<TurnInput>>, nat) {
            if count.clone() == int!(0) {
                (
                    seq![] as Sequence<Arc<TurnInput>>,
                    seed.clone()
                )
            } else {
                let mut s1: nat = _default::LcgNext(seed);
                let mut session: DafnyInt = euclidian_modulo(s1.clone(), int!(3));
                let mut hasUtt: bool = euclidian_modulo(euclidian_division(s1.clone(), int!(2)), int!(5)) != int!(0);
                let mut step: DafnyInt = int!(5) + euclidian_modulo(euclidian_division(s1.clone(), int!(10)), int!(35));
                let mut hitsRes: (Sequence<Arc<TurnHits>>, nat) = _default::GenHitsForSpecs(specs, &s1);
                let mut turn: Arc<TurnInput> = Arc::new(TurnInput::TurnInput {
                            session: session.clone(),
                            nowMin: nowMin.clone(),
                            hasUtterance: hasUtt,
                            hits: hitsRes.0.clone()
                        });
                let mut tail: (Sequence<Arc<TurnInput>>, nat) = _default::GenRandomTurns(specs, &(count.clone() - int!(1)), &(nowMin.clone() + step.clone()), &hitsRes.1.clone());
                (
                    seq![turn.clone()].concat(&tail.0.clone()),
                    tail.1.clone()
                )
            }
        }
        /// ZoneIsolation.dfy(1191,3)
        pub fn GenRandomBatch(prefix: &Sequence<DafnyChar>, specs: &Sequence<Arc<RuleSpec>>, idx: &nat, total: &nat, seed: &nat) -> Sequence<Sequence<DafnyChar>> {
            let mut _accumulator: Sequence<Sequence<DafnyChar>> = seq![] as Sequence<Sequence<DafnyChar>>;
            let mut _r0 = prefix.clone();
            let mut _r1 = specs.clone();
            let mut _r2 = idx.clone();
            let mut _r3 = total.clone();
            let mut _r4 = seed.clone();
            'TAIL_CALL_START: loop {
                let prefix = _r0;
                let specs = _r1;
                let idx = _r2;
                let total = _r3;
                let seed = _r4;
                if idx.clone() == total.clone() {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<DafnyChar>>));
                } else {
                    let mut s1: nat = _default::LcgNext(&seed);
                    let mut len: DafnyInt = int!(4) + euclidian_modulo(s1.clone(), int!(3));
                    let mut turnsRes: (Sequence<Arc<TurnInput>>, nat) = _default::GenRandomTurns(&specs, &len, &int!(0), &s1);
                    let mut vec: Sequence<DafnyChar> = _default::VectorToJson(&crate::Json::_default::Id(&prefix, &idx), &int!(0), &_default::VecZoneList(), &_default::VecZoneMap(), &specs, &turnsRes.0.clone());
                    _accumulator = _accumulator.concat(&seq![vec.clone()]);
                    let mut _in0: Sequence<DafnyChar> = prefix.clone();
                    let mut _in1: Sequence<Arc<RuleSpec>> = specs.clone();
                    let mut _in2: DafnyInt = idx.clone() + int!(1);
                    let mut _in3: nat = total.clone();
                    let mut _in4: nat = turnsRes.1.clone();
                    _r0 = _in0.clone();
                    _r1 = _in1.clone();
                    _r2 = _in2.clone();
                    _r3 = _in3.clone();
                    _r4 = _in4.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// ZoneIsolation.dfy(1220,3)
        pub fn GenEmptySession(i: &nat, j: &nat) -> Sequence<Sequence<DafnyChar>> {
            let mut _accumulator: Sequence<Sequence<DafnyChar>> = seq![] as Sequence<Sequence<DafnyChar>>;
            let mut _r0 = i.clone();
            let mut _r1 = j.clone();
            'TAIL_CALL_START: loop {
                let i = _r0;
                let j = _r1;
                if i.clone() == int!(7) {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<DafnyChar>>));
                } else {
                    if j.clone() == int!(7) {
                        let mut _in0: DafnyInt = i.clone() + int!(1);
                        let mut _in1: DafnyInt = int!(0);
                        _r0 = _in0.clone();
                        _r1 = _in1.clone();
                        continue 'TAIL_CALL_START;
                    } else {
                        let mut turns: Sequence<Arc<TurnInput>> = seq![Arc::new(TurnInput::TurnInput {
                                        session: int!(0),
                                        nowMin: int!(0),
                                        hasUtterance: true,
                                        hits: _default::HitPattern3(&i)
                                    }), Arc::new(TurnInput::TurnInput {
                                        session: int!(0),
                                        nowMin: int!(10),
                                        hasUtterance: true,
                                        hits: _default::HitPattern3(&j)
                                    })];
                        _accumulator = _accumulator.concat(&seq![_default::VectorToJson(&crate::Json::_default::Id(&string_of("zr_s0_"), &(i.clone() * int!(7) + j.clone())), &int!(0), &_default::VecZoneList(), &_default::VecZoneMap(), &_default::Specs3(), &turns)]);
                        let mut _in2: nat = i.clone();
                        let mut _in3: DafnyInt = j.clone() + int!(1);
                        _r0 = _in2.clone();
                        _r1 = _in3.clone();
                        continue 'TAIL_CALL_START;
                    }
                }
            }
        }
        /// ZoneIsolation.dfy(1239,3)
        pub fn VecZoneList4() -> Sequence<Arc<Zone>> {
            seq![Arc::new(Zone::Zone {
                        id: int!(0),
                        wildcard: true,
                        readerCount: int!(0),
                        crossZoneRead: set!{},
                        readerAllowed: set!{}
                    }), Arc::new(Zone::Zone {
                        id: int!(1),
                        wildcard: false,
                        readerCount: int!(2),
                        crossZoneRead: set!{},
                        readerAllowed: set!{int!(10), int!(11)}
                    }), Arc::new(Zone::Zone {
                        id: int!(2),
                        wildcard: false,
                        readerCount: int!(1),
                        crossZoneRead: set!{},
                        readerAllowed: set!{int!(10)}
                    }), Arc::new(Zone::Zone {
                        id: int!(3),
                        wildcard: false,
                        readerCount: int!(2),
                        crossZoneRead: set!{},
                        readerAllowed: set!{int!(10), int!(11)}
                    })]
        }
        /// ZoneIsolation.dfy(1243,3)
        pub fn VecZoneMap4() -> Map<nat, Arc<Zone>> {
            map![int!(0) => Arc::new(Zone::Zone {
                        id: int!(0),
                        wildcard: true,
                        readerCount: int!(0),
                        crossZoneRead: set!{},
                        readerAllowed: set!{}
                    }), int!(1) => Arc::new(Zone::Zone {
                        id: int!(1),
                        wildcard: false,
                        readerCount: int!(2),
                        crossZoneRead: set!{},
                        readerAllowed: set!{int!(10), int!(11)}
                    }), int!(2) => Arc::new(Zone::Zone {
                        id: int!(2),
                        wildcard: false,
                        readerCount: int!(1),
                        crossZoneRead: set!{},
                        readerAllowed: set!{int!(10)}
                    }), int!(3) => Arc::new(Zone::Zone {
                        id: int!(3),
                        wildcard: false,
                        readerCount: int!(2),
                        crossZoneRead: set!{},
                        readerAllowed: set!{int!(10), int!(11)}
                    })]
        }
        /// ZoneIsolation.dfy(1251,3)
        pub fn SpecsTie() -> Sequence<Arc<RuleSpec>> {
            seq![Arc::new(RuleSpec::RuleSpec {
                        zone: int!(3),
                        ttlMin: int!(10),
                        hasPhrase: true,
                        hasExit: false,
                        hasAccount: true,
                        hasDevice: true,
                        hasRoom: true,
                        hasWindowOnly: false
                    }), Arc::new(RuleSpec::RuleSpec {
                        zone: int!(1),
                        ttlMin: int!(20),
                        hasPhrase: true,
                        hasExit: false,
                        hasAccount: true,
                        hasDevice: true,
                        hasRoom: true,
                        hasWindowOnly: false
                    }), Arc::new(RuleSpec::RuleSpec {
                        zone: int!(2),
                        ttlMin: int!(30),
                        hasPhrase: true,
                        hasExit: false,
                        hasAccount: true,
                        hasDevice: true,
                        hasRoom: true,
                        hasWindowOnly: false
                    })]
        }
        /// ZoneIsolation.dfy(1263,3)
        pub fn TieHits(k: &nat) -> Sequence<Arc<TurnHits>> {
            if k.clone() < int!(7) {
                let mut m: DafnyInt = k.clone() + int!(1);
                seq![Arc::new(TurnHits::TurnHits {
                            phrase: euclidian_modulo(m.clone(), int!(2)) == int!(1),
                            exit: false,
                            account: false,
                            device: false,
                            room: false,
                            windowOnly: false
                        }), Arc::new(TurnHits::TurnHits {
                            phrase: euclidian_modulo(euclidian_division(m.clone(), int!(2)), int!(2)) == int!(1),
                            exit: false,
                            account: false,
                            device: false,
                            room: false,
                            windowOnly: false
                        }), Arc::new(TurnHits::TurnHits {
                            phrase: euclidian_modulo(euclidian_division(m.clone(), int!(4)), int!(2)) == int!(1),
                            exit: false,
                            account: false,
                            device: false,
                            room: false,
                            windowOnly: false
                        })]
            } else {
                if k.clone() == int!(7) {
                    {
                        let _initializer = {
                                Arc::new(move |i: &DafnyInt| -> Arc<TurnHits>{
            Arc::new(TurnHits::TurnHits {
                    phrase: false,
                    exit: false,
                    account: true,
                    device: false,
                    room: false,
                    windowOnly: false
                })
        }) as Arc<dyn ::std::ops::Fn(&_) -> _ + Sync + Send>
                            };
                        integer_range(Zero::zero(), int!(3)).map(move |i| _initializer(&i)).collect::<Sequence<_>>()
                    }
                } else {
                    if k.clone() == int!(8) {
                        {
                            let _initializer = {
                                    Arc::new(move |i: &DafnyInt| -> Arc<TurnHits>{
            Arc::new(TurnHits::TurnHits {
                    phrase: false,
                    exit: false,
                    account: false,
                    device: true,
                    room: false,
                    windowOnly: false
                })
        }) as Arc<dyn ::std::ops::Fn(&_) -> _ + Sync + Send>
                                };
                            integer_range(Zero::zero(), int!(3)).map(move |i| _initializer(&i)).collect::<Sequence<_>>()
                        }
                    } else {
                        {
                            let _initializer = {
                                    Arc::new(move |i: &DafnyInt| -> Arc<TurnHits>{
            Arc::new(TurnHits::TurnHits {
                    phrase: false,
                    exit: false,
                    account: false,
                    device: false,
                    room: true,
                    windowOnly: false
                })
        }) as Arc<dyn ::std::ops::Fn(&_) -> _ + Sync + Send>
                                };
                            integer_range(Zero::zero(), int!(3)).map(move |i| _initializer(&i)).collect::<Sequence<_>>()
                        }
                    }
                }
            }
        }
        /// ZoneIsolation.dfy(1277,3)
        pub fn GenTies(k: &nat) -> Sequence<Sequence<DafnyChar>> {
            let mut _accumulator: Sequence<Sequence<DafnyChar>> = seq![] as Sequence<Sequence<DafnyChar>>;
            let mut _r0 = k.clone();
            'TAIL_CALL_START: loop {
                let k = _r0;
                if k.clone() == int!(10) {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<DafnyChar>>));
                } else {
                    let mut one: Sequence<Arc<TurnInput>> = seq![Arc::new(TurnInput::TurnInput {
                                    session: int!(1),
                                    nowMin: int!(0),
                                    hasUtterance: true,
                                    hits: _default::TieHits(&k)
                                })];
                    let mut two: Sequence<Arc<TurnInput>> = one.concat(&seq![Arc::new(TurnInput::TurnInput {
                                        session: int!(1),
                                        nowMin: int!(10),
                                        hasUtterance: true,
                                        hits: {
                                                let _initializer = {
                                                        Arc::new(move |i: &DafnyInt| -> Arc<TurnHits>{
            _default::NoHit()
        }) as Arc<dyn ::std::ops::Fn(&_) -> _ + Sync + Send>
                                                    };
                                                integer_range(Zero::zero(), int!(3)).map(move |i| _initializer(&i)).collect::<Sequence<_>>()
                                            }
                                    })]);
                    _accumulator = _accumulator.concat(&seq![_default::VectorToJson(&crate::Json::_default::Id(&string_of("zr_tie1_"), &k), &int!(0), &_default::VecZoneList4(), &_default::VecZoneMap4(), &_default::SpecsTie(), &one), _default::VectorToJson(&crate::Json::_default::Id(&string_of("zr_tie2_"), &k), &int!(0), &_default::VecZoneList4(), &_default::VecZoneMap4(), &_default::SpecsTie(), &two)]);
                    let mut _in0: DafnyInt = k.clone() + int!(1);
                    _r0 = _in0.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// ZoneIsolation.dfy(1299,3)
        pub fn ReadEvents() -> Map<nat, Set<nat>> {
            map![int!(0) => set!{int!(100), int!(101)}, int!(1) => set!{int!(200)}, int!(2) => set!{int!(300), int!(301)}]
        }
        /// ZoneIsolation.dfy(1303,3)
        pub fn NatsJson(ns: &Sequence<nat>) -> Sequence<DafnyChar> {
            crate::Json::_default::Arr(&_default::MapNatsToJson(ns))
        }
        /// ZoneIsolation.dfy(1305,3)
        pub fn InSet(cands: &Sequence<nat>, s: &Set<nat>) -> Sequence<nat> {
            let mut _accumulator: Sequence<nat> = seq![] as Sequence<nat>;
            let mut _r0 = cands.clone();
            let mut _r1 = s.clone();
            'TAIL_CALL_START: loop {
                let cands = _r0;
                let s = _r1;
                if cands.cardinality() == int!(0) {
                    return _accumulator.concat(&(seq![] as Sequence<nat>));
                } else {
                    _accumulator = _accumulator.concat(&(if s.contains(&cands.get(&int!(0))) {
                                seq![cands.get(&int!(0))]
                            } else {
                                seq![] as Sequence<nat>
                            }));
                    let mut _in0: Sequence<nat> = cands.drop(&int!(1));
                    let mut _in1: Set<nat> = s.clone();
                    _r0 = _in0.clone();
                    _r1 = _in1.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// ZoneIsolation.dfy(1311,3)
        pub fn ReadZonesJson() -> Sequence<DafnyChar> {
            let mut zs: Sequence<Arc<Zone>> = _default::VecZoneList();
            crate::Json::_default::Arr(&({
                    let _initializer = {
                            let zs: Sequence<Arc<Zone>> = zs.clone();
                            {
                                let mut zs = zs.clone();
                                Arc::new(move |i: &DafnyInt| -> Sequence<DafnyChar>{
            crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("id"), &crate::Json::_default::NatToString(zs.get(i).id())), crate::Json::_default::Field(&string_of("wildcard"), &crate::Json::_default::Bool(zs.get(i).wildcard().clone())), crate::Json::_default::Field(&string_of("readers"), &_default::NatsJson(&(if zs.get(i).wildcard().clone() {
                                seq![] as Sequence<nat>
                            } else {
                                if zs.get(i).id().clone() == int!(1) {
                                    seq![int!(10), int!(11)]
                                } else {
                                    seq![int!(10)]
                                }
                            })))])
        }) as Arc<dyn ::std::ops::Fn(&_) -> _ + Sync + Send>
                            }
                        };
                    integer_range(Zero::zero(), zs.cardinality()).map(move |i| _initializer(&i)).collect::<Sequence<_>>()
                }))
        }
        /// ZoneIsolation.dfy(1318,3)
        pub fn ReadEventsJson() -> Sequence<DafnyChar> {
            crate::Json::_default::Arr(&seq![crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("zone"), &string_of("0")), crate::Json::_default::Field(&string_of("ids"), &_default::NatsJson(&seq![int!(100), int!(101)]))]), crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("zone"), &string_of("1")), crate::Json::_default::Field(&string_of("ids"), &_default::NatsJson(&seq![int!(200)]))]), crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("zone"), &string_of("2")), crate::Json::_default::Field(&string_of("ids"), &_default::NatsJson(&seq![int!(300), int!(301)]))])])
        }
        /// ZoneIsolation.dfy(1324,3)
        pub fn ReadVectorAt(idx: &nat) -> Sequence<DafnyChar> {
            let mut r: DafnyInt = euclidian_modulo(idx.clone(), int!(2));
            let mut p: DafnyInt = euclidian_modulo(euclidian_division(idx.clone(), int!(2)), int!(5));
            let mut routed: DafnyInt = euclidian_division(idx.clone(), int!(10));
            let mut roster: Set<nat> = (&({
                    let mut r = r.clone();
                    Arc::new(move || -> Set<nat>{
            let mut _coll0: SetBuilder<nat> = SetBuilder::<nat>::new();
            for __compr_0 in (&_default::Rosters().get(&r)).iter() {
                let mut x: nat = __compr_0.clone();
                if {
                        let x: DafnyInt = x.clone();
                        int!(0) <= x.clone()
                    } {
                    if _default::Rosters().get(&r).contains(&x) {
                        _coll0.add(&x)
                    }
                }
            }
            _coll0.build()
        }) as Arc<dyn ::std::ops::Fn() -> _ + Sync + Send>
                }))();
            let mut person: Arc<Option<nat>> = _default::ReadPersons().get(&p);
            let mut cfg: Arc<ZonesConfig> = Arc::new(ZonesConfig::ZonesConfig {
                        defaultZone: int!(0),
                        zones: _default::VecZoneMap(),
                        rules: seq![] as Sequence<Arc<Rule>>
                    });
            let mut allowed: bool = _default::AllowsReader(&cfg.zones().get(&routed), &person, &roster);
            let mut read: Set<nat> = _default::ReadFor(&cfg, &roster, &_default::ReadEvents(), &routed, &person);
            crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("kind"), &crate::Json::_default::Quote(&string_of("zone_read"))), crate::Json::_default::Field(&string_of("id"), &crate::Json::_default::Quote(&crate::Json::_default::Id(&string_of("zrd_"), idx))), crate::Json::_default::Field(&string_of("input"), &crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("zones"), &_default::ReadZonesJson()), crate::Json::_default::Field(&string_of("roster"), &_default::NatsJson(&_default::Rosters().get(&r))), crate::Json::_default::Field(&string_of("events"), &_default::ReadEventsJson()), crate::Json::_default::Field(&string_of("routed"), &crate::Json::_default::NatToString(&routed)), crate::Json::_default::Field(&string_of("person"), &(&({
                                        Arc::new(move |_source0: &Arc<Option<nat>>| -> Sequence<DafnyChar>{
            if matches!(_source0.as_ref(), None{ .. }) {
                crate::Json::_default::Null()
            } else {
                let mut ___mcc_h0: nat = _source0.value().clone();
                let mut n: nat = ___mcc_h0.clone();
                crate::Json::_default::NatToString(&n)
            }
        }) as Arc<dyn ::std::ops::Fn(&_) -> _ + Sync + Send>
                                    }))(&person))])), crate::Json::_default::Field(&string_of("expected"), &crate::Json::_default::Obj(&seq![crate::Json::_default::Field(&string_of("allowed"), &crate::Json::_default::Bool(allowed)), crate::Json::_default::Field(&string_of("read"), &_default::NatsJson(&_default::InSet(&_default::ReadCands(), &read)))]))])
        }
        /// ZoneIsolation.dfy(1350,3)
        pub fn ReadVectors(i: &nat) -> Sequence<Sequence<DafnyChar>> {
            let mut _accumulator: Sequence<Sequence<DafnyChar>> = seq![] as Sequence<Sequence<DafnyChar>>;
            let mut _r0 = i.clone();
            'TAIL_CALL_START: loop {
                let i = _r0;
                if i.clone() == int!(30) {
                    return _accumulator.concat(&(seq![] as Sequence<Sequence<DafnyChar>>));
                } else {
                    _accumulator = _accumulator.concat(&seq![_default::ReadVectorAt(&i)]);
                    let mut _in0: DafnyInt = i.clone() + int!(1);
                    _r0 = _in0.clone();
                    continue 'TAIL_CALL_START;
                }
            }
        }
        /// ZoneIsolation.dfy(1356,3)
        pub fn Vectors() -> Sequence<Sequence<DafnyChar>> {
            _default::GenEx1(&int!(0)).concat(&_default::GenEx2(&int!(0), &int!(0))).concat(&_default::GenExExpiry(&int!(0), &int!(0))).concat(&_default::GenExBoundary(&int!(0), &int!(0), &int!(0))).concat(&_default::GenExNoUtterance()).concat(&_default::GenInterleaved(&int!(0), &int!(0))).concat(&_default::GenEmptySession(&int!(0), &int!(0))).concat(&_default::GenTies(&int!(0))).concat(&_default::ReadVectors(&int!(0))).concat(&_default::GenRandomBatch(&string_of("zr_rand3_"), &_default::Specs3(), &int!(0), &int!(60), &int!(4242))).concat(&_default::GenRandomBatch(&string_of("zr_rand4_"), &_default::Specs4(), &int!(0), &int!(60), &int!(9187)))
        }
        /// ZoneIsolation.dfy(1297,3)
        pub fn ReadPersons() -> Sequence<Arc<Option<nat>>> {
            seq![Arc::new(Option::None::<nat> {}), Arc::new(Option::Some::<nat> {
                        value: int!(10)
                    }), Arc::new(Option::Some::<nat> {
                        value: int!(11)
                    }), Arc::new(Option::Some::<nat> {
                        value: int!(12)
                    }), Arc::new(Option::Some::<nat> {
                        value: int!(99)
                    })]
        }
        /// ZoneIsolation.dfy(1296,3)
        pub fn Rosters() -> Sequence<Sequence<nat>> {
            seq![seq![int!(10), int!(11), int!(12)], seq![int!(10)]]
        }
        /// ZoneIsolation.dfy(1295,3)
        pub fn ReadCands() -> Sequence<nat> {
            seq![int!(100), int!(101), int!(200), int!(300), int!(301)]
        }
    }

    /// ZoneIsolation.dfy(38,3)
    #[derive(Clone)]
    pub enum Option<T: DafnyType> {
        None {},
        Some {
            value: T
        }
    }

    impl<T: DafnyType> Option<T> {
        /// Gets the field value for all enum members which have it
        pub fn value(&self) -> &T {
            match self {
                Option::None{} => panic!("field does not exist on this variant"),
                Option::Some{value, } => value,
            }
        }
    }

    impl<T: DafnyType> Debug
        for Option<T> {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl<T: DafnyType> DafnyPrint
        for Option<T> {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Option::None{} => {
                    write!(_formatter, "ZoneIsolation.Option.None")?;
                    Ok(())
                },
                Option::Some{value, } => {
                    write!(_formatter, "ZoneIsolation.Option.Some(")?;
                    DafnyPrint::fmt_print(value, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl<T: DafnyType + Eq + Hash> PartialEq
        for Option<T> {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Option::None{}, Option::None{}) => {
                    true
                },
                (Option::Some{value, }, Option::Some{value: _2_value, }) => {
                    value == _2_value
                },
                _ => {
                    false
                },
            }
        }
    }

    impl<T: DafnyType + Eq + Hash> Eq
        for Option<T> {}

    impl<T: DafnyType + Hash> Hash
        for Option<T> {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Option::None{} => {
                    
                },
                Option::Some{value, } => {
                    Hash::hash(value, _state)
                },
            }
        }
    }

    impl<T: DafnyType> AsRef<Option<T>>
        for Option<T> {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// ZoneIsolation.dfy(40,3)
    #[derive(Clone)]
    pub enum Rule {
        Rule {
            zone: nat,
            ttlMin: nat,
            phraseHit: bool,
            exitHit: bool,
            accountHit: bool,
            deviceHit: bool,
            roomHit: bool,
            windowOnlyHit: bool
        }
    }

    impl Rule {
        /// Returns a borrow of the field zone
        pub fn zone(&self) -> &nat {
            match self {
                Rule::Rule{zone, ttlMin, phraseHit, exitHit, accountHit, deviceHit, roomHit, windowOnlyHit, } => zone,
            }
        }
        /// Returns a borrow of the field ttlMin
        pub fn ttlMin(&self) -> &nat {
            match self {
                Rule::Rule{zone, ttlMin, phraseHit, exitHit, accountHit, deviceHit, roomHit, windowOnlyHit, } => ttlMin,
            }
        }
        /// Returns a borrow of the field phraseHit
        pub fn phraseHit(&self) -> &bool {
            match self {
                Rule::Rule{zone, ttlMin, phraseHit, exitHit, accountHit, deviceHit, roomHit, windowOnlyHit, } => phraseHit,
            }
        }
        /// Returns a borrow of the field exitHit
        pub fn exitHit(&self) -> &bool {
            match self {
                Rule::Rule{zone, ttlMin, phraseHit, exitHit, accountHit, deviceHit, roomHit, windowOnlyHit, } => exitHit,
            }
        }
        /// Returns a borrow of the field accountHit
        pub fn accountHit(&self) -> &bool {
            match self {
                Rule::Rule{zone, ttlMin, phraseHit, exitHit, accountHit, deviceHit, roomHit, windowOnlyHit, } => accountHit,
            }
        }
        /// Returns a borrow of the field deviceHit
        pub fn deviceHit(&self) -> &bool {
            match self {
                Rule::Rule{zone, ttlMin, phraseHit, exitHit, accountHit, deviceHit, roomHit, windowOnlyHit, } => deviceHit,
            }
        }
        /// Returns a borrow of the field roomHit
        pub fn roomHit(&self) -> &bool {
            match self {
                Rule::Rule{zone, ttlMin, phraseHit, exitHit, accountHit, deviceHit, roomHit, windowOnlyHit, } => roomHit,
            }
        }
        /// Returns a borrow of the field windowOnlyHit
        pub fn windowOnlyHit(&self) -> &bool {
            match self {
                Rule::Rule{zone, ttlMin, phraseHit, exitHit, accountHit, deviceHit, roomHit, windowOnlyHit, } => windowOnlyHit,
            }
        }
    }

    impl Debug
        for Rule {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Rule {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Rule::Rule{zone, ttlMin, phraseHit, exitHit, accountHit, deviceHit, roomHit, windowOnlyHit, } => {
                    write!(_formatter, "ZoneIsolation.Rule.Rule(")?;
                    DafnyPrint::fmt_print(zone, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(ttlMin, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(phraseHit, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(exitHit, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(accountHit, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(deviceHit, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(roomHit, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(windowOnlyHit, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for Rule {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Rule::Rule{zone, ttlMin, phraseHit, exitHit, accountHit, deviceHit, roomHit, windowOnlyHit, }, Rule::Rule{zone: _2_zone, ttlMin: _2_ttlMin, phraseHit: _2_phraseHit, exitHit: _2_exitHit, accountHit: _2_accountHit, deviceHit: _2_deviceHit, roomHit: _2_roomHit, windowOnlyHit: _2_windowOnlyHit, }) => {
                    zone == _2_zone && ttlMin == _2_ttlMin && phraseHit == _2_phraseHit && exitHit == _2_exitHit && accountHit == _2_accountHit && deviceHit == _2_deviceHit && roomHit == _2_roomHit && windowOnlyHit == _2_windowOnlyHit
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Rule {}

    impl Hash
        for Rule {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Rule::Rule{zone, ttlMin, phraseHit, exitHit, accountHit, deviceHit, roomHit, windowOnlyHit, } => {
                    Hash::hash(zone, _state);
                    Hash::hash(ttlMin, _state);
                    Hash::hash(phraseHit, _state);
                    Hash::hash(exitHit, _state);
                    Hash::hash(accountHit, _state);
                    Hash::hash(deviceHit, _state);
                    Hash::hash(roomHit, _state);
                    Hash::hash(windowOnlyHit, _state)
                },
            }
        }
    }

    impl AsRef<Rule>
        for Rule {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// ZoneIsolation.dfy(51,3)
    #[derive(Clone)]
    pub enum Zone {
        Zone {
            id: nat,
            wildcard: bool,
            readerCount: nat,
            crossZoneRead: Set<nat>,
            readerAllowed: Set<nat>
        }
    }

    impl Zone {
        /// Returns a borrow of the field id
        pub fn id(&self) -> &nat {
            match self {
                Zone::Zone{id, wildcard, readerCount, crossZoneRead, readerAllowed, } => id,
            }
        }
        /// Returns a borrow of the field wildcard
        pub fn wildcard(&self) -> &bool {
            match self {
                Zone::Zone{id, wildcard, readerCount, crossZoneRead, readerAllowed, } => wildcard,
            }
        }
        /// Returns a borrow of the field readerCount
        pub fn readerCount(&self) -> &nat {
            match self {
                Zone::Zone{id, wildcard, readerCount, crossZoneRead, readerAllowed, } => readerCount,
            }
        }
        /// Returns a borrow of the field crossZoneRead
        pub fn crossZoneRead(&self) -> &Set<nat> {
            match self {
                Zone::Zone{id, wildcard, readerCount, crossZoneRead, readerAllowed, } => crossZoneRead,
            }
        }
        /// Returns a borrow of the field readerAllowed
        pub fn readerAllowed(&self) -> &Set<nat> {
            match self {
                Zone::Zone{id, wildcard, readerCount, crossZoneRead, readerAllowed, } => readerAllowed,
            }
        }
    }

    impl Debug
        for Zone {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Zone {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Zone::Zone{id, wildcard, readerCount, crossZoneRead, readerAllowed, } => {
                    write!(_formatter, "ZoneIsolation.Zone.Zone(")?;
                    DafnyPrint::fmt_print(id, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(wildcard, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(readerCount, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(crossZoneRead, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(readerAllowed, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for Zone {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Zone::Zone{id, wildcard, readerCount, crossZoneRead, readerAllowed, }, Zone::Zone{id: _2_id, wildcard: _2_wildcard, readerCount: _2_readerCount, crossZoneRead: _2_crossZoneRead, readerAllowed: _2_readerAllowed, }) => {
                    id == _2_id && wildcard == _2_wildcard && readerCount == _2_readerCount && crossZoneRead == _2_crossZoneRead && readerAllowed == _2_readerAllowed
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Zone {}

    impl Hash
        for Zone {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Zone::Zone{id, wildcard, readerCount, crossZoneRead, readerAllowed, } => {
                    Hash::hash(id, _state);
                    Hash::hash(wildcard, _state);
                    Hash::hash(readerCount, _state);
                    Hash::hash(crossZoneRead, _state);
                    Hash::hash(readerAllowed, _state)
                },
            }
        }
    }

    impl AsRef<Zone>
        for Zone {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// ZoneIsolation.dfy(59,3)
    #[derive(Clone)]
    pub enum ZonesConfig {
        ZonesConfig {
            defaultZone: nat,
            zones: Map<nat, Arc<Zone>>,
            rules: Sequence<Arc<Rule>>
        }
    }

    impl ZonesConfig {
        /// Returns a borrow of the field defaultZone
        pub fn defaultZone(&self) -> &nat {
            match self {
                ZonesConfig::ZonesConfig{defaultZone, zones, rules, } => defaultZone,
            }
        }
        /// Returns a borrow of the field zones
        pub fn zones(&self) -> &Map<nat, Arc<Zone>> {
            match self {
                ZonesConfig::ZonesConfig{defaultZone, zones, rules, } => zones,
            }
        }
        /// Returns a borrow of the field rules
        pub fn rules(&self) -> &Sequence<Arc<Rule>> {
            match self {
                ZonesConfig::ZonesConfig{defaultZone, zones, rules, } => rules,
            }
        }
    }

    impl Debug
        for ZonesConfig {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for ZonesConfig {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                ZonesConfig::ZonesConfig{defaultZone, zones, rules, } => {
                    write!(_formatter, "ZoneIsolation.ZonesConfig.ZonesConfig(")?;
                    DafnyPrint::fmt_print(defaultZone, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(zones, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(rules, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for ZonesConfig {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (ZonesConfig::ZonesConfig{defaultZone, zones, rules, }, ZonesConfig::ZonesConfig{defaultZone: _2_defaultZone, zones: _2_zones, rules: _2_rules, }) => {
                    defaultZone == _2_defaultZone && zones == _2_zones && rules == _2_rules
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for ZonesConfig {}

    impl Hash
        for ZonesConfig {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                ZonesConfig::ZonesConfig{defaultZone, zones, rules, } => {
                    Hash::hash(defaultZone, _state);
                    Hash::hash(zones, _state);
                    Hash::hash(rules, _state)
                },
            }
        }
    }

    impl AsRef<ZonesConfig>
        for ZonesConfig {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// ZoneIsolation.dfy(65,3)
    #[derive(Clone)]
    pub enum Override {
        Override {
            zone: nat,
            expiresMin: nat
        }
    }

    impl Override {
        /// Returns a borrow of the field zone
        pub fn zone(&self) -> &nat {
            match self {
                Override::Override{zone, expiresMin, } => zone,
            }
        }
        /// Returns a borrow of the field expiresMin
        pub fn expiresMin(&self) -> &nat {
            match self {
                Override::Override{zone, expiresMin, } => expiresMin,
            }
        }
    }

    impl Debug
        for Override {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Override {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Override::Override{zone, expiresMin, } => {
                    write!(_formatter, "ZoneIsolation.Override.Override(")?;
                    DafnyPrint::fmt_print(zone, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(expiresMin, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for Override {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Override::Override{zone, expiresMin, }, Override::Override{zone: _2_zone, expiresMin: _2_expiresMin, }) => {
                    zone == _2_zone && expiresMin == _2_expiresMin
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Override {}

    impl Hash
        for Override {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Override::Override{zone, expiresMin, } => {
                    Hash::hash(zone, _state);
                    Hash::hash(expiresMin, _state)
                },
            }
        }
    }

    impl AsRef<Override>
        for Override {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// ZoneIsolation.dfy(70,3)
    #[derive(Clone)]
    pub enum Ctx {
        Ctx {
            session: nat,
            hasUtterance: bool,
            nowMin: nat
        }
    }

    impl Ctx {
        /// Returns a borrow of the field session
        pub fn session(&self) -> &nat {
            match self {
                Ctx::Ctx{session, hasUtterance, nowMin, } => session,
            }
        }
        /// Returns a borrow of the field hasUtterance
        pub fn hasUtterance(&self) -> &bool {
            match self {
                Ctx::Ctx{session, hasUtterance, nowMin, } => hasUtterance,
            }
        }
        /// Returns a borrow of the field nowMin
        pub fn nowMin(&self) -> &nat {
            match self {
                Ctx::Ctx{session, hasUtterance, nowMin, } => nowMin,
            }
        }
    }

    impl Debug
        for Ctx {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for Ctx {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                Ctx::Ctx{session, hasUtterance, nowMin, } => {
                    write!(_formatter, "ZoneIsolation.Ctx.Ctx(")?;
                    DafnyPrint::fmt_print(session, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(hasUtterance, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(nowMin, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for Ctx {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (Ctx::Ctx{session, hasUtterance, nowMin, }, Ctx::Ctx{session: _2_session, hasUtterance: _2_hasUtterance, nowMin: _2_nowMin, }) => {
                    session == _2_session && hasUtterance == _2_hasUtterance && nowMin == _2_nowMin
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for Ctx {}

    impl Hash
        for Ctx {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                Ctx::Ctx{session, hasUtterance, nowMin, } => {
                    Hash::hash(session, _state);
                    Hash::hash(hasUtterance, _state);
                    Hash::hash(nowMin, _state)
                },
            }
        }
    }

    impl AsRef<Ctx>
        for Ctx {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// ZoneIsolation.dfy(776,3)
    #[derive(Clone)]
    pub enum RuleSpec {
        RuleSpec {
            zone: nat,
            ttlMin: nat,
            hasPhrase: bool,
            hasExit: bool,
            hasAccount: bool,
            hasDevice: bool,
            hasRoom: bool,
            hasWindowOnly: bool
        }
    }

    impl RuleSpec {
        /// Returns a borrow of the field zone
        pub fn zone(&self) -> &nat {
            match self {
                RuleSpec::RuleSpec{zone, ttlMin, hasPhrase, hasExit, hasAccount, hasDevice, hasRoom, hasWindowOnly, } => zone,
            }
        }
        /// Returns a borrow of the field ttlMin
        pub fn ttlMin(&self) -> &nat {
            match self {
                RuleSpec::RuleSpec{zone, ttlMin, hasPhrase, hasExit, hasAccount, hasDevice, hasRoom, hasWindowOnly, } => ttlMin,
            }
        }
        /// Returns a borrow of the field hasPhrase
        pub fn hasPhrase(&self) -> &bool {
            match self {
                RuleSpec::RuleSpec{zone, ttlMin, hasPhrase, hasExit, hasAccount, hasDevice, hasRoom, hasWindowOnly, } => hasPhrase,
            }
        }
        /// Returns a borrow of the field hasExit
        pub fn hasExit(&self) -> &bool {
            match self {
                RuleSpec::RuleSpec{zone, ttlMin, hasPhrase, hasExit, hasAccount, hasDevice, hasRoom, hasWindowOnly, } => hasExit,
            }
        }
        /// Returns a borrow of the field hasAccount
        pub fn hasAccount(&self) -> &bool {
            match self {
                RuleSpec::RuleSpec{zone, ttlMin, hasPhrase, hasExit, hasAccount, hasDevice, hasRoom, hasWindowOnly, } => hasAccount,
            }
        }
        /// Returns a borrow of the field hasDevice
        pub fn hasDevice(&self) -> &bool {
            match self {
                RuleSpec::RuleSpec{zone, ttlMin, hasPhrase, hasExit, hasAccount, hasDevice, hasRoom, hasWindowOnly, } => hasDevice,
            }
        }
        /// Returns a borrow of the field hasRoom
        pub fn hasRoom(&self) -> &bool {
            match self {
                RuleSpec::RuleSpec{zone, ttlMin, hasPhrase, hasExit, hasAccount, hasDevice, hasRoom, hasWindowOnly, } => hasRoom,
            }
        }
        /// Returns a borrow of the field hasWindowOnly
        pub fn hasWindowOnly(&self) -> &bool {
            match self {
                RuleSpec::RuleSpec{zone, ttlMin, hasPhrase, hasExit, hasAccount, hasDevice, hasRoom, hasWindowOnly, } => hasWindowOnly,
            }
        }
    }

    impl Debug
        for RuleSpec {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for RuleSpec {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                RuleSpec::RuleSpec{zone, ttlMin, hasPhrase, hasExit, hasAccount, hasDevice, hasRoom, hasWindowOnly, } => {
                    write!(_formatter, "ZoneIsolation.RuleSpec.RuleSpec(")?;
                    DafnyPrint::fmt_print(zone, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(ttlMin, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(hasPhrase, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(hasExit, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(hasAccount, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(hasDevice, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(hasRoom, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(hasWindowOnly, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for RuleSpec {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (RuleSpec::RuleSpec{zone, ttlMin, hasPhrase, hasExit, hasAccount, hasDevice, hasRoom, hasWindowOnly, }, RuleSpec::RuleSpec{zone: _2_zone, ttlMin: _2_ttlMin, hasPhrase: _2_hasPhrase, hasExit: _2_hasExit, hasAccount: _2_hasAccount, hasDevice: _2_hasDevice, hasRoom: _2_hasRoom, hasWindowOnly: _2_hasWindowOnly, }) => {
                    zone == _2_zone && ttlMin == _2_ttlMin && hasPhrase == _2_hasPhrase && hasExit == _2_hasExit && hasAccount == _2_hasAccount && hasDevice == _2_hasDevice && hasRoom == _2_hasRoom && hasWindowOnly == _2_hasWindowOnly
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for RuleSpec {}

    impl Hash
        for RuleSpec {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                RuleSpec::RuleSpec{zone, ttlMin, hasPhrase, hasExit, hasAccount, hasDevice, hasRoom, hasWindowOnly, } => {
                    Hash::hash(zone, _state);
                    Hash::hash(ttlMin, _state);
                    Hash::hash(hasPhrase, _state);
                    Hash::hash(hasExit, _state);
                    Hash::hash(hasAccount, _state);
                    Hash::hash(hasDevice, _state);
                    Hash::hash(hasRoom, _state);
                    Hash::hash(hasWindowOnly, _state)
                },
            }
        }
    }

    impl AsRef<RuleSpec>
        for RuleSpec {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// ZoneIsolation.dfy(787,3)
    #[derive(Clone)]
    pub enum TurnHits {
        TurnHits {
            phrase: bool,
            exit: bool,
            account: bool,
            device: bool,
            room: bool,
            windowOnly: bool
        }
    }

    impl TurnHits {
        /// Returns a borrow of the field phrase
        pub fn phrase(&self) -> &bool {
            match self {
                TurnHits::TurnHits{phrase, exit, account, device, room, windowOnly, } => phrase,
            }
        }
        /// Returns a borrow of the field exit
        pub fn exit(&self) -> &bool {
            match self {
                TurnHits::TurnHits{phrase, exit, account, device, room, windowOnly, } => exit,
            }
        }
        /// Returns a borrow of the field account
        pub fn account(&self) -> &bool {
            match self {
                TurnHits::TurnHits{phrase, exit, account, device, room, windowOnly, } => account,
            }
        }
        /// Returns a borrow of the field device
        pub fn device(&self) -> &bool {
            match self {
                TurnHits::TurnHits{phrase, exit, account, device, room, windowOnly, } => device,
            }
        }
        /// Returns a borrow of the field room
        pub fn room(&self) -> &bool {
            match self {
                TurnHits::TurnHits{phrase, exit, account, device, room, windowOnly, } => room,
            }
        }
        /// Returns a borrow of the field windowOnly
        pub fn windowOnly(&self) -> &bool {
            match self {
                TurnHits::TurnHits{phrase, exit, account, device, room, windowOnly, } => windowOnly,
            }
        }
    }

    impl Debug
        for TurnHits {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for TurnHits {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                TurnHits::TurnHits{phrase, exit, account, device, room, windowOnly, } => {
                    write!(_formatter, "ZoneIsolation.TurnHits.TurnHits(")?;
                    DafnyPrint::fmt_print(phrase, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(exit, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(account, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(device, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(room, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(windowOnly, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for TurnHits {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (TurnHits::TurnHits{phrase, exit, account, device, room, windowOnly, }, TurnHits::TurnHits{phrase: _2_phrase, exit: _2_exit, account: _2_account, device: _2_device, room: _2_room, windowOnly: _2_windowOnly, }) => {
                    phrase == _2_phrase && exit == _2_exit && account == _2_account && device == _2_device && room == _2_room && windowOnly == _2_windowOnly
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for TurnHits {}

    impl Hash
        for TurnHits {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                TurnHits::TurnHits{phrase, exit, account, device, room, windowOnly, } => {
                    Hash::hash(phrase, _state);
                    Hash::hash(exit, _state);
                    Hash::hash(account, _state);
                    Hash::hash(device, _state);
                    Hash::hash(room, _state);
                    Hash::hash(windowOnly, _state)
                },
            }
        }
    }

    impl AsRef<TurnHits>
        for TurnHits {
        fn as_ref(&self) -> &Self {
            self
        }
    }

    /// ZoneIsolation.dfy(796,3)
    #[derive(Clone)]
    pub enum TurnInput {
        TurnInput {
            session: nat,
            nowMin: nat,
            hasUtterance: bool,
            hits: Sequence<Arc<TurnHits>>
        }
    }

    impl TurnInput {
        /// Returns a borrow of the field session
        pub fn session(&self) -> &nat {
            match self {
                TurnInput::TurnInput{session, nowMin, hasUtterance, hits, } => session,
            }
        }
        /// Returns a borrow of the field nowMin
        pub fn nowMin(&self) -> &nat {
            match self {
                TurnInput::TurnInput{session, nowMin, hasUtterance, hits, } => nowMin,
            }
        }
        /// Returns a borrow of the field hasUtterance
        pub fn hasUtterance(&self) -> &bool {
            match self {
                TurnInput::TurnInput{session, nowMin, hasUtterance, hits, } => hasUtterance,
            }
        }
        /// Returns a borrow of the field hits
        pub fn hits(&self) -> &Sequence<Arc<TurnHits>> {
            match self {
                TurnInput::TurnInput{session, nowMin, hasUtterance, hits, } => hits,
            }
        }
    }

    impl Debug
        for TurnInput {
        fn fmt(&self, f: &mut Formatter) -> Result {
            DafnyPrint::fmt_print(self, f, true)
        }
    }

    impl DafnyPrint
        for TurnInput {
        fn fmt_print(&self, _formatter: &mut Formatter, _in_seq: bool) -> std::fmt::Result {
            match self {
                TurnInput::TurnInput{session, nowMin, hasUtterance, hits, } => {
                    write!(_formatter, "ZoneIsolation.TurnInput.TurnInput(")?;
                    DafnyPrint::fmt_print(session, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(nowMin, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(hasUtterance, _formatter, false)?;
                    write!(_formatter, ", ")?;
                    DafnyPrint::fmt_print(hits, _formatter, false)?;
                    write!(_formatter, ")")?;
                    Ok(())
                },
            }
        }
    }

    impl PartialEq
        for TurnInput {
        fn eq(&self, other: &Self) -> bool {
            match (
                    self,
                    other
                ) {
                (TurnInput::TurnInput{session, nowMin, hasUtterance, hits, }, TurnInput::TurnInput{session: _2_session, nowMin: _2_nowMin, hasUtterance: _2_hasUtterance, hits: _2_hits, }) => {
                    session == _2_session && nowMin == _2_nowMin && hasUtterance == _2_hasUtterance && hits == _2_hits
                },
                _ => {
                    false
                },
            }
        }
    }

    impl Eq
        for TurnInput {}

    impl Hash
        for TurnInput {
        fn hash<_H: Hasher>(&self, _state: &mut _H) {
            match self {
                TurnInput::TurnInput{session, nowMin, hasUtterance, hits, } => {
                    Hash::hash(session, _state);
                    Hash::hash(nowMin, _state);
                    Hash::hash(hasUtterance, _state);
                    Hash::hash(hits, _state)
                },
            }
        }
    }

    impl AsRef<TurnInput>
        for TurnInput {
        fn as_ref(&self) -> &Self {
            self
        }
    }
}
/// A checksum of this crate and the runtime as they were compiled (../../sums.rs).
pub const SOURCES: &str = env!("POLICY_SOURCES");
