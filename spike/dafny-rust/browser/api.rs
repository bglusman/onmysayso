//! Unverified glue over the Rust translation: the same JSON-in, JSON-out function as decide.js, with a bare wasm ABI.
use std::rc::Rc;

use crate::Policy::{Limit, Mode, Option as Opt, _default as P};
use crate::Caps::_default as C;
use dafny_runtime::{string_of, DafnyChar, Sequence};
use serde_json::{json, Value};

fn text(s: Sequence<DafnyChar>) -> String {
    s.iter().map(|c| c.0).collect()
}

pub fn decide(input: &str) -> Result<String, &'static str> {
    let v: Value = serde_json::from_str(input).map_err(|_| "not JSON")?;
    let map = v.as_object().ok_or("not an object")?;
    const KEYS: [&str; 7] = ["ceiling", "context_private", "guest_hint", "limit", "mode", "prefer_hosted", "user"];
    if map.len() != KEYS.len() || !KEYS.iter().all(|k| map.contains_key(*k)) {
        return Err("unexpected keys");
    }
    let flag = |k: &str| map[k].as_bool().ok_or("not a bool");
    let mode = match map["mode"].as_str() {
        Some("normal") => Mode::Normal {},
        Some("private") => Mode::Private {},
        Some("off_the_record") => Mode::OffTheRecord {},
        _ => return Err("unknown mode"),
    };
    let limit = match (&map["limit"], map["limit"].as_str()) {
        (Value::Null, _) => Limit::NoLimit {},
        (_, Some("teen")) => Limit::LimitTeen {},
        (_, Some("restricted")) => Limit::LimitRestricted {},
        _ => return Err("unknown limit"),
    };
    let user = match &map["user"] {
        Value::Null => Opt::None {},
        u => Opt::Some { v: string_of(u.as_str().ok_or("user is not a string")?) },
    };
    let ceiling = string_of(map["ceiling"].as_str().ok_or("ceiling is not a string")?);
    let mut d = P::DecideDeviceTurn(&ceiling, &Rc::new(user), &Rc::new(mode), flag("guest_hint")?, &Rc::new(limit));
    if flag("context_private")? {
        d = P::WithPrivateContext(&d);
    }
    let a = d.access();
    let person = match d.person().as_ref() {
        Opt::Some { v } => Some(text(v.clone())),
        _ => None,
    };
    Ok(json!({
        "profile": text(C::ProfileName(a.profile())), "device_profile": text(C::DevProfileName(a.dev())),
        "basis": text(P::BasisName(a.basis())), "person": person,
        "caps": C::CapNames(a.caps()).iter().map(text).collect::<Vec<_>>(),
        "private_turn": P::PrivateTurn(&d), "holds_private": P::HoldsPrivate(&d), "no_store": P::NoStore(&d),
        "child": P::ChildTurn(&d), "guest": P::GuestTurn(&d), "hosted_allowed": P::HostedAllowed(&d),
        "may_use_hosted": P::MayUseHosted(&d, flag("prefer_hosted")?), "logs_text": P::LogsText(&d),
        "own_private_reader": P::OwnPrivateReader(&d),
        "offered_tools": P::Offered(&d).iter().map(text).collect::<Vec<_>>(),
    })
    .to_string())
}

/// The caller writes `len` bytes of UTF-8 at the returned address, then passes both to `spike_decide`.
#[no_mangle]
pub extern "C" fn spike_alloc(len: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; len].into_boxed_slice()) as *mut u8
}

/// Takes the input buffer back and returns the answer as `address << 32 | length`; 0 means the input was refused.
///
/// # Safety
/// `ptr` and `len` must come from one `spike_alloc` call.
#[no_mangle]
pub unsafe extern "C" fn spike_decide(ptr: *mut u8, len: usize) -> u64 {
    let input = Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len));
    match std::str::from_utf8(&input).ok().and_then(|s| decide(s).ok()) {
        Some(out) => {
            let out = out.into_bytes().into_boxed_slice();
            let len = out.len() as u64;
            (Box::into_raw(out) as *mut u8 as u64) << 32 | len
        }
        None => 0,
    }
}

/// # Safety
/// `ptr` and `len` must describe an answer of `spike_decide` not yet freed.
#[no_mangle]
pub unsafe extern "C" fn spike_free(ptr: *mut u8, len: usize) {
    drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)));
}
