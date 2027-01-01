//! Unverified glue for one vector kind: JSON in, generated functions, compare. Anything unexpected is an error.
use std::rc::Rc;

use policy::Voice::{Option as Opt, PersonEntry, RecordingConsent, RoomCfg, RoomKind, RoomTurn, SpeakerTier, _default as V};
use serde_json::{Map, Value};

fn object<'a>(v: &'a Value, keys: &[&str]) -> Result<&'a Map<String, Value>, String> {
    let map = v.as_object().ok_or_else(|| format!("not an object: {v}"))?;
    if map.len() != keys.len() || !keys.iter().all(|k| map.contains_key(*k)) {
        return Err(format!("expected exactly the keys {keys:?}: {v}"));
    }
    Ok(map)
}

fn flag(map: &Map<String, Value>, key: &str) -> Result<bool, String> {
    map[key].as_bool().ok_or_else(|| format!("{key} is not a bool"))
}

// "restricted" names both ChildTier and UnknownTier in the vectors (Voice.SpeakerTierName), so the input cannot be
// rebuilt exactly; the two behave alike in every output the vectors show.
fn tier(v: &Value) -> Result<Rc<SpeakerTier>, String> {
    Ok(Rc::new(match v.as_str() {
        Some("adult") => SpeakerTier::AdultTier {},
        Some("teen") => SpeakerTier::TeenTier {},
        Some("restricted") => SpeakerTier::ChildTier {},
        _ => return Err(format!("unknown tier {v}")),
    }))
}

fn check(line: &str) -> Result<(), String> {
    let vector: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
    let vector = object(&vector, &["kind", "id", "input", "expected"])?;
    let input = object(&vector["input"], &["room_kind", "consent", "has_people", "unknown_ceiling", "recognized",
                                           "person", "recording_requested", "recording_everyone"])?;
    let kind = match input["room_kind"].as_str() {
        Some("private") => RoomKind::PrivateRoom {},
        Some("shared") => RoomKind::SharedRoom {},
        _ => return Err("unknown room_kind".into()),
    };
    let consent = if flag(input, "consent")? { RecordingConsent::ConsentOn {} } else { RecordingConsent::ConsentOff {} };
    let person = match &input["person"] {
        Value::Null => Opt::None {},
        p => {
            let p = object(p, &["enrolled", "has_role", "role", "is_child"])?;
            Opt::Some {
                v: Rc::new(PersonEntry::PersonEntry {
                    enrolled: flag(p, "enrolled")?,
                    hasRole: flag(p, "has_role")?,
                    role: tier(&p["role"])?,
                    isChild: flag(p, "is_child")?,
                }),
            }
        }
    };
    let room = Rc::new(RoomCfg::RoomCfg {
        kind: Rc::new(kind),
        consent: Rc::new(consent),
        hasPeople: flag(input, "has_people")?,
        unknownCeiling: tier(&input["unknown_ceiling"])?,
    });
    let turn = Rc::new(RoomTurn::RoomTurn {
        recognized: flag(input, "recognized")?,
        person: Rc::new(person),
        recordingRequested: flag(input, "recording_requested")?,
        recordingEveryone: flag(input, "recording_everyone")?,
    });
    let ceiling = V::RoomSpeakerCeiling(&room, &turn);
    let name: String = V::SpeakerTierName(&ceiling).iter().map(|c| c.0).collect();
    let rank: u64 = dafny_runtime::DafnyPrintWrapper(&V::SpeakerTierRank(&ceiling)).to_string().parse().map_err(|_| "rank".to_string())?;
    let got = serde_json::json!({
        "ceiling": name, "ceiling_rank": rank, "recording_active": V::RoomRecordingActive(&room, &turn),
    });
    if got != vector["expected"] {
        return Err(format!("{}: got {got}, expected {}", vector["id"], vector["expected"]));
    }
    Ok(())
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: room_policy <room_policy.jsonl>");
    let text = std::fs::read_to_string(path).expect("read vectors");
    let failures: Vec<String> = text.lines().filter_map(|l| check(l).err()).collect();
    failures.iter().take(5).for_each(|f| eprintln!("{f}"));
    println!("room_policy: {} vectors, {} failed", text.lines().count(), failures.len());
    if !failures.is_empty() || text.is_empty() {
        std::process::exit(1);
    }
}
