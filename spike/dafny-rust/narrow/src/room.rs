//! Room policy (Voice.dfy, second half). The functions are total.
use std::rc::Rc;

use policy_gen::Voice;

use crate::{small, text};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoomKind {
    Private,
    Shared,
}

/// `Restricted` stands for the model's child and unknown tiers, which read and rank the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeakerTier {
    Adult,
    Teen,
    Restricted,
}

impl SpeakerTier {
    fn gen(self) -> Rc<Voice::SpeakerTier> {
        Rc::new(match self {
            SpeakerTier::Adult => Voice::SpeakerTier::AdultTier {},
            SpeakerTier::Teen => Voice::SpeakerTier::TeenTier {},
            SpeakerTier::Restricted => Voice::SpeakerTier::ChildTier {},
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PersonEntry {
    pub enrolled: bool,
    pub has_role: bool,
    pub role: SpeakerTier,
    pub is_child: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Room {
    pub kind: RoomKind,
    pub consent: bool,
    pub has_people: bool,
    pub unknown_ceiling: SpeakerTier,
}

#[derive(Clone, Copy, Debug)]
pub struct RoomTurn {
    pub recognized: bool,
    pub person: Option<PersonEntry>,
    pub recording_requested: bool,
    pub recording_everyone: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoomAnswer {
    pub ceiling: String,
    pub ceiling_rank: u64,
    pub recording_active: bool,
}

pub fn room_policy(room: &Room, turn: &RoomTurn) -> RoomAnswer {
    let room = Rc::new(Voice::RoomCfg::RoomCfg {
        kind: Rc::new(match room.kind {
            RoomKind::Private => Voice::RoomKind::PrivateRoom {},
            RoomKind::Shared => Voice::RoomKind::SharedRoom {},
        }),
        consent: Rc::new(if room.consent {
            Voice::RecordingConsent::ConsentOn {}
        } else {
            Voice::RecordingConsent::ConsentOff {}
        }),
        hasPeople: room.has_people,
        unknownCeiling: room.unknown_ceiling.gen(),
    });
    let turn = Rc::new(Voice::RoomTurn::RoomTurn {
        recognized: turn.recognized,
        person: Rc::new(match turn.person {
            None => Voice::Option::None {},
            Some(p) => Voice::Option::Some {
                v: Rc::new(Voice::PersonEntry::PersonEntry {
                    enrolled: p.enrolled,
                    hasRole: p.has_role,
                    role: p.role.gen(),
                    isChild: p.is_child,
                }),
            },
        }),
        recordingRequested: turn.recording_requested,
        recordingEveryone: turn.recording_everyone,
    });
    let ceiling = Voice::_default::RoomSpeakerCeiling(&room, &turn);
    RoomAnswer {
        ceiling: text(&Voice::_default::SpeakerTierName(&ceiling)),
        ceiling_rank: small(&Voice::_default::SpeakerTierRank(&ceiling)),
        recording_active: Voice::_default::RoomRecordingActive(&room, &turn),
    }
}
