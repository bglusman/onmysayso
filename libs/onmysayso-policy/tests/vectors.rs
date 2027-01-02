//! Every line of every file in spec/vectors, through the public API only. An unknown kind, an unknown input key or
//! value, a missing kind, or any difference in `expected` fails.
use std::collections::BTreeMap;

use serde_json::Value;

mod adapter;
use adapter::{answer, obj, string, R};

const KINDS: [&str; 12] = [
    "attested_caps",
    "demotion",
    "gateway_resolve",
    "home_request",
    "policy_delegation",
    "reauth",
    "room_policy",
    "sandbox_budget",
    "turn_decision",
    "voice_access",
    "zone_read",
    "zone_route",
];

fn check(line: &str) -> R<String> {
    let v: Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
    let m = obj(&v, &["kind", "id", "input", "expected"])?;
    let kind = string(&m["kind"])?;
    let got = answer(kind, &m["input"]).map_err(|e| format!("{}: {e}", m["id"]))?;
    if got != m["expected"] {
        return Err(format!("{}: got {got}\n   expected {}", m["id"], m["expected"]));
    }
    Ok(kind.to_string())
}

#[test]
fn all_spec_vectors() {
    let dir = std::env::var("SPEC_VECTORS")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../../spec/vectors").to_string());
    let (mut counts, mut failures) = (BTreeMap::<String, usize>::new(), Vec::new());
    let mut total = 0;
    for entry in std::fs::read_dir(&dir).expect("read vector directory") {
        let path = entry.expect("directory entry").path();
        for line in std::fs::read_to_string(&path).expect("read vector file").lines() {
            total += 1;
            match check(line) {
                Ok(kind) => *counts.entry(kind).or_default() += 1,
                Err(e) => failures.push(e),
            }
        }
    }
    for e in failures.iter().take(5) {
        eprintln!("{e}");
    }
    for (kind, n) in &counts {
        println!("{kind:18} {n}");
    }
    println!("{total} vectors, {} failed", failures.len());
    assert!(failures.is_empty(), "{} of {total} vectors failed", failures.len());
    assert_eq!(
        counts.keys().map(String::as_str).collect::<Vec<_>>(),
        KINDS,
        "a vector kind is missing or new"
    );
}
