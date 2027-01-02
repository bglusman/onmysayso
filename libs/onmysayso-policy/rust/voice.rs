//! Voice access (Voice.dfy). Facts no voice result gives are refused (`Boundary.WellFormedFacts`).
use std::sync::Arc;

use policy_gen::{Boundary, Caps, Voice};

use crate::turn::caps_out;
use crate::{checked, Cap, Invalid, Profile};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdMode {
    Off,
    Learn,
    Enforce,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceProfile {
    Personal,
    Shared,
    Child,
}

#[derive(Clone, Copy, Debug)]
pub struct VoiceConfig {
    pub mode: IdMode,
    pub device: DeviceProfile,
    pub degrade_on_non_adult: bool,
    pub degrade_on_non_owner: bool,
    pub raise_on_adult_match: bool,
    pub unknown_voice_restrict: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct VoiceFacts {
    pub adult_pure: bool,
    pub has_label: bool,
    pub standing: Profile,
    pub owner_absent: bool,
    pub other_adult: bool,
    pub non_adult: Option<Profile>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Applied {
    pub profile: Profile,
    pub caps: Vec<Cap>,
    pub voice: bool,
}

pub fn resolve_voice(c: &VoiceConfig, f: &VoiceFacts) -> Result<Applied, Invalid> {
    let cfg = Arc::new(Voice::Cfg::Cfg {
        mode: Arc::new(match c.mode {
            IdMode::Off => Voice::IdMode::Off {},
            IdMode::Learn => Voice::IdMode::Learn {},
            IdMode::Enforce => Voice::IdMode::Enforce {},
        }),
        dev: Arc::new(match c.device {
            DeviceProfile::Personal => Caps::DevProfile::Personal {},
            DeviceProfile::Shared => Caps::DevProfile::Shared {},
            DeviceProfile::Child => Caps::DevProfile::ChildDevice {},
        }),
        degradeNonAdult: c.degrade_on_non_adult,
        degradeNonOwner: c.degrade_on_non_owner,
        raiseOnAdultMatch: c.raise_on_adult_match,
        unknownVoiceRestrict: c.unknown_voice_restrict,
    });
    let facts = Arc::new(Voice::Facts::Facts {
        adultPure: f.adult_pure,
        hasLabel: f.has_label,
        standing: f.standing.gen(),
        ownerAbsent: f.owner_absent,
        otherAdult: f.other_adult,
        nonAdult: Arc::new(match f.non_adult {
            None => Voice::Option::None {},
            Some(p) => Voice::Option::Some { v: p.gen() },
        }),
    });
    let r = checked(
        &Boundary::_default::VoiceAccess(&cfg, &facts),
        "facts that no voice result gives",
    )?;
    Ok(Applied {
        profile: Profile::from_gen(r.profile()),
        caps: caps_out(r.caps()),
        voice: *r.voice(),
    })
}
