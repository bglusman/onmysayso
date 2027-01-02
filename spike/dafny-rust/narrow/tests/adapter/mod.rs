//! One JSON case, answered through the public API only. Shared by tests/vectors.rs and examples/jsonl.rs.
use sayso_policy::*;
use serde_json::{json, Map, Value};

pub type R<T> = Result<T, String>;

pub fn obj<'a>(v: &'a Value, keys: &[&str]) -> R<&'a Map<String, Value>> {
    let m = v.as_object().ok_or_else(|| format!("not an object: {v}"))?;
    if m.len() != keys.len() || !keys.iter().all(|k| m.contains_key(*k)) {
        return Err(format!("expected exactly the keys {keys:?}: {v}"));
    }
    Ok(m)
}
fn flag(v: &Value) -> R<bool> {
    v.as_bool().ok_or_else(|| format!("not a bool: {v}"))
}
fn num(v: &Value) -> R<u64> {
    v.as_u64().ok_or_else(|| format!("not a natural number: {v}"))
}
pub fn string(v: &Value) -> R<&str> {
    v.as_str().ok_or_else(|| format!("not a string: {v}"))
}
fn list(v: &Value) -> R<&Vec<Value>> {
    v.as_array().ok_or_else(|| format!("not a list: {v}"))
}
fn nums(v: &Value) -> R<Vec<u64>> {
    list(v)?.iter().map(num).collect()
}
fn optional<T>(v: &Value, f: impl FnOnce(&Value) -> R<T>) -> R<Option<T>> {
    if v.is_null() {
        Ok(None)
    } else {
        f(v).map(Some)
    }
}
fn invalid(e: Invalid) -> String {
    format!("refused: {e}")
}
fn one_of<T: Copy>(v: &Value, table: &[(&str, T)]) -> R<T> {
    let s = string(v)?;
    table
        .iter()
        .find(|(n, _)| *n == s)
        .map(|(_, t)| *t)
        .ok_or_else(|| format!("unknown value {s:?}"))
}

fn profile(v: &Value) -> R<Profile> {
    one_of(
        v,
        &[
            ("adult", Profile::Adult),
            ("teen", Profile::Teen),
            ("household", Profile::Household),
            ("guest", Profile::Guest),
            ("child", Profile::Child),
            ("unknown", Profile::Unknown),
        ],
    )
}
fn mode(v: &Value) -> R<Mode> {
    one_of(
        v,
        &[
            ("normal", Mode::Normal),
            ("private", Mode::Private),
            ("off_the_record", Mode::OffTheRecord),
        ],
    )
}
fn limit(v: &Value) -> R<Limit> {
    if v.is_null() {
        return Ok(Limit::None);
    }
    one_of(v, &[("teen", Limit::Teen), ("restricted", Limit::Restricted)])
}
fn person(v: &Value) -> R<Option<Person>> {
    optional(v, |v| Person::new(string(v)?).map_err(invalid))
}
fn grant(v: &Value) -> R<Grant> {
    match v {
        Value::Array(names) => names
            .iter()
            .map(|n| {
                let n = string(n)?;
                Cap::ALL
                    .into_iter()
                    .find(|c| c.name() == n)
                    .ok_or_else(|| format!("unknown cap {n}"))
            })
            .collect::<R<Vec<_>>>()
            .map(Grant::Explicit),
        _ => one_of(v, &[("all_but_high_harm", 0), ("all", 1)]).map(|n| {
            if n == 0 {
                Grant::AllButHighHarm
            } else {
                Grant::All
            }
        }),
    }
}
fn method(v: &Value) -> R<Method> {
    one_of(
        v,
        &[
            ("account", Method::Account),
            ("voice", Method::Voice),
            ("both", Method::Both),
        ],
    )
}
fn decision(v: &Value) -> R<PolicyDecision> {
    let name = string(v)?;
    PolicyDecision::ALL
        .into_iter()
        .find(|d| d.name() == name)
        .ok_or_else(|| format!("unknown decision {name}"))
}
fn script(v: &Value) -> R<ScriptAction> {
    Ok(match string(&v["do"])? {
        "return" => ScriptAction::ReturnValid {
            tag: "script".into(),
            restrictive: false,
        },
        "needs_confirmation" => ScriptAction::ReturnNeedsConfirmation,
        "timeout" => ScriptAction::Timeout,
        "error" => ScriptAction::Error,
        "invalid_shape" => ScriptAction::InvalidShape,
        "caught_guard" => ScriptAction::CaughtGuardViolation { tag: "script".into() },
        "builtin" => ScriptAction::DelegateBuiltin {
            builtin_allowed: flag(&v["builtin_allowed"])?,
            has_override: flag(&v["has_override"])?,
            override_invalid: flag(&v["override_invalid"])?,
            builtin_failed: flag(&v["builtin_failed"])?,
            nested_propagated: flag(&v["nested"])?,
            cause_is_value_or_type_error: flag(&v["value_error"])?,
            tag: "builtin_value".into(),
            restrictive: false,
        },
        "target" => ScriptAction::DelegateTarget {
            target: decision(&v["target"])?,
            child_result: Outcome::Decided {
                tag: "child_value".into(),
                most_restrictive: false,
            },
        },
        other => return Err(format!("unknown action {other}")),
    })
}

fn cap_names(caps: &[Cap]) -> Vec<String> {
    caps.iter().map(|c| c.name()).collect()
}

fn decision_json(d: &Decision, prefer: bool) -> Value {
    let probes = PROBES;
    let group = |want: Dispatch| {
        probes
            .iter()
            .filter(|n| d.dispatch(n, true) == want)
            .collect::<Vec<_>>()
    };
    let p = d.permissions();
    json!({
        "profile": d.profile().name(), "device_profile": d.device_profile(), "basis": d.basis(), "person": d.person(),
        "caps": cap_names(&d.caps()), "private_turn": d.private_turn(), "holds_private": d.holds_private(),
        "no_store": d.no_store(), "child": d.child(), "guest": d.guest(), "hosted_allowed": d.hosted_allowed(),
        "may_use_hosted": d.may_use_hosted(prefer), "logs_text": d.logs_text(),
        "own_private_reader": d.own_private_reader(), "offered_tools": d.offered_tools(),
        "dispatch": {
            "allowed": group(Dispatch::Allowed), "refused_caps": group(Dispatch::RefusedCaps),
            "refused_private": group(Dispatch::RefusedPrivate), "refused_child": group(Dispatch::RefusedChild),
            "refused_game": group(Dispatch::RefusedGame), "refused_listening": group(Dispatch::RefusedListening),
            "unknown_tool": group(Dispatch::UnknownTool),
        },
        "dispatch_after_withdrawal": probes.iter().filter(|n| d.dispatch(n, false) == Dispatch::Allowed).collect::<Vec<_>>(),
        "permissions": {
            "home_locks": p.home_locks, "home_people": p.home_people, "audiobooks": p.audiobooks,
            "media_send_out": p.media_send_out, "timer_label": p.timer_label,
        },
    })
}

// Policy.AllTools in order, then one name that is not a tool (PolicyVectors.ProbeNames).
const PROBES: [&str; 24] = [
    "set_timer",
    "query_timer",
    "list_timers",
    "cancel_timer",
    "office_light",
    "weather",
    "ha_state",
    "web_search",
    "fetch_url",
    "remember",
    "memory_search",
    "forget",
    "get_time",
    "home_assistant",
    "run_program",
    "questions_game",
    "set_listening_mode",
    "media",
    "recipe",
    "announce",
    "alarms",
    "reminders",
    "lists",
    "no_such_tool",
];

fn event(v: &Value) -> R<Event> {
    let ev = string(&v["ev"])?;
    Ok(match ev {
        "identify" => {
            let m = obj(v, &["ev", "score"])?;
            Event::Identify {
                score: optional(&m["score"], num)?,
            }
        }
        "turn" => {
            let m = obj(v, &["ev", "score", "mixed"])?;
            Event::Turn {
                score: optional(&m["score"], num)?,
                mixed: flag(&m["mixed"])?,
            }
        }
        "check" => {
            let m = obj(v, &["ev", "turn", "score", "mixed"])?;
            Event::Check {
                turn: num(&m["turn"])?,
                score: optional(&m["score"], num)?,
                mixed: flag(&m["mixed"])?,
            }
        }
        _ => return Err(format!("unknown event {ev}")),
    })
}

fn triggers(v: &Value, extra: &[&str]) -> R<Triggers> {
    let mut keys = vec!["phrase", "exit", "account", "device", "room", "window_only"];
    keys.extend_from_slice(extra);
    let m = obj(v, &keys)?;
    Ok(Triggers {
        phrase: flag(&m["phrase"])?,
        exit: flag(&m["exit"])?,
        account: flag(&m["account"])?,
        device: flag(&m["device"])?,
        room: flag(&m["room"])?,
        window_only: flag(&m["window_only"])?,
    })
}

// The vectors give only the name of each delegation case; the arguments are those of the matching Vec(...) call in
// PolicyDelegation.Vectors.
fn delegation(decision: PolicyDecision, case: &str) -> R<Outcome> {
    use PolicyDecision as D;
    let me = [decision];
    let ok = Outcome::Decided {
        tag: "allowed:true".into(),
        most_restrictive: false,
    };
    let mut g = Guard {
        current: decision,
        allowed: &[],
        depth: 0,
        max_depth: 1,
        active: &me,
    };
    let open = [D::OpenQuestion];
    let builtin = |allowed, over, bad, failed, nested, value, tag: &str, restrictive| ScriptAction::DelegateBuiltin {
        builtin_allowed: allowed,
        has_override: over,
        override_invalid: bad,
        builtin_failed: failed,
        nested_propagated: nested,
        cause_is_value_or_type_error: value,
        tag: tag.into(),
        restrictive,
    };
    let plain = |over, bad, failed| builtin(true, over, bad, failed, false, false, "allowed:true", false);
    let action = match case {
        "timeout" => ScriptAction::Timeout,
        "error" => ScriptAction::Error,
        "invalid_shape" => ScriptAction::InvalidShape,
        "undeclared_delegate" => ScriptAction::DelegateTarget {
            target: D::TurnAccess,
            child_result: ok,
        },
        "depth_exceeded" => {
            g.allowed = &open;
            g.max_depth = 0;
            ScriptAction::DelegateTarget {
                target: D::OpenQuestion,
                child_result: ok,
            }
        }
        "runtime_cycle" => {
            g.allowed = &me;
            ScriptAction::DelegateTarget {
                target: D::HostedAllowed,
                child_result: ok,
            }
        }
        "builtin_error_no_override" => plain(false, false, true),
        "builtin_bad_override" => plain(true, true, false),
        "builtin_error_with_override" => plain(true, false, true),
        "undeclared_builtin" => builtin(false, false, false, true, false, false, "allowed:true", false),
        "model_route_nested_builtin_error" => {
            builtin(true, true, false, true, true, false, "local_only:not_kept", true)
        }
        "model_route_nested_value_error" => builtin(true, true, false, true, true, true, "local_only:not_kept", true),
        "builtin_depth_exceeded" => {
            g.max_depth = 0;
            plain(false, false, true)
        }
        "caught_guard_violation" => ScriptAction::CaughtGuardViolation {
            tag: "allowed:true".into(),
        },
        _ => return Err(format!("unknown delegation case {case}")),
    };
    Ok(eval_script(g, &action))
}

/// What the crate says `expected` is for this input.
pub fn answer(kind: &str, input: &Value) -> R<Value> {
    Ok(match kind {
        "turn_decision" => {
            let m = obj(
                input,
                &[
                    "ceiling",
                    "user",
                    "mode",
                    "guest_hint",
                    "limit",
                    "context_private",
                    "prefer_hosted",
                ],
            )?;
            let user = person(&m["user"])?;
            let mut d = decide_device_turn(
                string(&m["ceiling"])?,
                user.as_ref(),
                mode(&m["mode"])?,
                flag(&m["guest_hint"])?,
                limit(&m["limit"])?,
            );
            if flag(&m["context_private"])? {
                d = d.with_private_context();
            }
            decision_json(&d, flag(&m["prefer_hosted"])?)
        }
        "gateway_resolve" => {
            let m = obj(
                input,
                &[
                    "attested_adult_caps",
                    "slot",
                    "account",
                    "mode",
                    "guest_hint",
                    "limit",
                    "context_private",
                    "prefer_hosted",
                ],
            )?;
            let account = optional(&m["account"], |a| {
                let a = obj(a, &["person", "ceiling", "caps"])?;
                Ok(Account {
                    person: Person::new(string(&a["person"])?).map_err(invalid)?,
                    ceiling: profile(&a["ceiling"])?,
                    caps: optional(&a["caps"], grant)?,
                })
            })?;
            let standing = one_of(
                &m["slot"],
                &[
                    ("none", Standing::NoSlot),
                    ("identified", Standing::Identified),
                    ("demoted", Standing::Demoted),
                ],
            )?;
            if account.is_none() && standing != Standing::NoSlot {
                return Err("unlisted speaker with a slot".into());
            }
            let speaker = account.as_ref().map(|a| (a, standing));
            let mut d = decide_gateway_turn(
                &grant(&m["attested_adult_caps"])?,
                speaker,
                mode(&m["mode"])?,
                flag(&m["guest_hint"])?,
                limit(&m["limit"])?,
            );
            if flag(&m["context_private"])? {
                d = d.with_private_context();
            }
            decision_json(&d, flag(&m["prefer_hosted"])?)
        }
        "attested_caps" => {
            let m = obj(input, &["attested_adult_caps", "account_ceiling", "account_caps"])?;
            let account = Account {
                person: Person::new("Alice").map_err(invalid)?,
                ceiling: profile(&m["account_ceiling"])?,
                caps: optional(&m["account_caps"], grant)?,
            };
            json!({ "caps": cap_names(&attested_caps(&grant(&m["attested_adult_caps"])?, &account)) })
        }
        "home_request" => {
            let m = obj(input, &["ceiling", "user", "guest_hint", "about"])?;
            let user = person(&m["user"])?;
            let about = one_of(
                &m["about"],
                &[
                    ("device", HomeRequest::Device),
                    ("person", HomeRequest::Person),
                    ("person_sensor", HomeRequest::PersonSensor),
                    ("lock", HomeRequest::Lock),
                ],
            )?;
            let d = decide_device_turn(
                string(&m["ceiling"])?,
                user.as_ref(),
                Mode::Normal,
                flag(&m["guest_hint"])?,
                Limit::None,
            );
            json!({ "answered": d.home_answers(about) })
        }
        "voice_access" => {
            let m = obj(
                input,
                &[
                    "mode",
                    "device_profile",
                    "degrade_on_non_adult",
                    "degrade_on_non_owner",
                    "raise_on_adult_match",
                    "unknown_voice",
                    "facts",
                ],
            )?;
            let f = obj(
                &m["facts"],
                &["adult_pure", "standing", "owner_absent", "other_adult", "non_adult"],
            )?;
            let config = VoiceConfig {
                mode: one_of(
                    &m["mode"],
                    &[
                        ("off", IdMode::Off),
                        ("learn", IdMode::Learn),
                        ("enforce", IdMode::Enforce),
                    ],
                )?,
                device: one_of(
                    &m["device_profile"],
                    &[
                        ("personal", DeviceProfile::Personal),
                        ("shared", DeviceProfile::Shared),
                        ("child", DeviceProfile::Child),
                    ],
                )?,
                degrade_on_non_adult: flag(&m["degrade_on_non_adult"])?,
                degrade_on_non_owner: flag(&m["degrade_on_non_owner"])?,
                raise_on_adult_match: flag(&m["raise_on_adult_match"])?,
                unknown_voice_restrict: one_of(&m["unknown_voice"], &[("restrict", true), ("device_default", false)])?,
            };
            let adult_pure = flag(&f["adult_pure"])?;
            // The vectors have no has_label; PolicyVectors.FactsAt sets it equal to adult_pure.
            let facts = VoiceFacts {
                adult_pure,
                has_label: adult_pure,
                standing: profile(&f["standing"])?,
                owner_absent: flag(&f["owner_absent"])?,
                other_adult: flag(&f["other_adult"])?,
                non_adult: optional(&f["non_adult"], profile)?,
            };
            let r = resolve_voice(&config, &facts).map_err(invalid)?;
            json!({ "profile": r.profile.name(), "caps": cap_names(&r.caps), "voice": r.voice })
        }
        "room_policy" => {
            let m = obj(
                input,
                &[
                    "room_kind",
                    "consent",
                    "has_people",
                    "unknown_ceiling",
                    "recognized",
                    "person",
                    "recording_requested",
                    "recording_everyone",
                ],
            )?;
            let tier = |v: &Value| {
                one_of(
                    v,
                    &[
                        ("adult", SpeakerTier::Adult),
                        ("teen", SpeakerTier::Teen),
                        ("restricted", SpeakerTier::Restricted),
                    ],
                )
            };
            let room = Room {
                kind: one_of(
                    &m["room_kind"],
                    &[("private", RoomKind::Private), ("shared", RoomKind::Shared)],
                )?,
                consent: flag(&m["consent"])?,
                has_people: flag(&m["has_people"])?,
                unknown_ceiling: tier(&m["unknown_ceiling"])?,
            };
            let turn = RoomTurn {
                recognized: flag(&m["recognized"])?,
                person: optional(&m["person"], |p| {
                    let p = obj(p, &["enrolled", "has_role", "role", "is_child"])?;
                    Ok(PersonEntry {
                        enrolled: flag(&p["enrolled"])?,
                        has_role: flag(&p["has_role"])?,
                        role: tier(&p["role"])?,
                        is_child: flag(&p["is_child"])?,
                    })
                })?,
                recording_requested: flag(&m["recording_requested"])?,
                recording_everyone: flag(&m["recording_everyone"])?,
            };
            let a = room_policy(&room, &turn);
            json!({ "ceiling": a.ceiling, "ceiling_rank": a.ceiling_rank, "recording_active": a.recording_active })
        }
        "demotion" => {
            let m = obj(input, &["config", "events"])?;
            let c = obj(
                &m["config"],
                &[
                    "demote_below",
                    "demote_after_consecutive",
                    "demote_hard_below",
                    "identify_min_score",
                ],
            )?;
            let mut machine = DemotionMachine::new(DemotionConfig {
                demote_below: num(&c["demote_below"])?,
                demote_after_consecutive: num(&c["demote_after_consecutive"])?,
                demote_hard_below: optional(&c["demote_hard_below"], num)?,
                identify_min_score: num(&c["identify_min_score"])?,
            })
            .map_err(invalid)?;
            let states = list(&m["events"])?
                .iter()
                .map(|e| {
                    Ok(match machine.apply(event(e)?) {
                        SlotState::None => "none",
                        SlotState::Identified => "identified",
                        SlotState::Demoted => "demoted",
                    })
                })
                .collect::<R<Vec<_>>>()?;
            json!({ "states": states })
        }
        "reauth" => {
            let m = obj(input, &["method", "score_milli", "minimum_milli", "demote_milli"])?;
            let e = Evidence {
                method: method(&m["method"])?,
                score: optional(&m["score_milli"], num)?,
                minimum: num(&m["minimum_milli"])?,
                demote_below: num(&m["demote_milli"])?,
            };
            // ReauthVectors asks about generation 1. The stateful slot must agree with the predicate.
            let accepted = reauth_accepted(1, e);
            let mut slot = ReauthSlot::unidentified();
            slot.identify(1, e).map_err(invalid)?;
            if slot.effective(1) != accepted {
                return Err("slot and predicate disagree".into());
            }
            json!({ "accepted": accepted })
        }
        "sandbox_budget" => {
            let m = obj(input, &["limits", "ops"])?;
            let l = obj(&m["limits"], &["max_calls", "max_sleep_ms", "max_runtime_ms"])?;
            let mut budget = Budget::new(Limits {
                max_calls: num(&l["max_calls"])?,
                max_sleep_ms: num(&l["max_sleep_ms"])?,
                max_runtime_ms: num(&l["max_runtime_ms"])?,
            })
            .map_err(invalid)?;
            let outcomes = list(&m["ops"])?
                .iter()
                .map(|o| {
                    let op = string(&o["op"])?;
                    let op = match op {
                        "call" => Op::Call {
                            dur_ms: num(&obj(o, &["op", "dur_ms"])?["dur_ms"])?,
                        },
                        "sleep" => Op::Sleep {
                            ms: num(&obj(o, &["op", "ms"])?["ms"])?,
                        },
                        "tick" => Op::Tick {
                            ms: num(&obj(o, &["op", "ms"])?["ms"])?,
                        },
                        _ => return Err(format!("unknown op {op}")),
                    };
                    Ok(budget.step(op))
                })
                .collect::<R<Vec<bool>>>()?;
            let abort = budget.aborted().map(|c| match c {
                AbortCode::ToolCallLimit => "tool_call_limit",
                AbortCode::SleepLimit => "sleep_limit",
                AbortCode::RuntimeLimit => "runtime_limit",
            });
            json!({ "outcomes": outcomes, "abort": abort, "calls": budget.calls(), "sleep_ms": budget.sleep_ms() })
        }
        "zone_route" => {
            let m = obj(input, &["config", "turns"])?;
            let c = obj(&m["config"], &["default_zone", "zones", "rules"])?;
            let zones = list(&c["zones"])?
                .iter()
                .map(|z| {
                    let z = obj(z, &["id", "wildcard", "reader_count"])?;
                    // Routing only looks at how many readers there are, so any that many will do.
                    Ok(Zone {
                        id: num(&z["id"])?,
                        wildcard: flag(&z["wildcard"])?,
                        readers: (0..num(&z["reader_count"])?).collect(),
                    })
                })
                .collect::<R<Vec<_>>>()?;
            let rules = list(&c["rules"])?
                .iter()
                .map(|r| {
                    Ok(Rule {
                        has: triggers(r, &["zone", "ttl_min"])?,
                        zone: num(&r["zone"])?,
                        ttl_min: num(&r["ttl_min"])?,
                    })
                })
                .collect::<R<Vec<_>>>()?;
            let mut router =
                ZoneRouter::new(ZonesConfig::new(num(&c["default_zone"])?, &zones, &rules).map_err(invalid)?);
            let routed = list(&m["turns"])?
                .iter()
                .map(|t| {
                    let t = obj(t, &["session", "now_min", "has_utterance", "hits"])?;
                    let hits = list(&t["hits"])?
                        .iter()
                        .map(|h| triggers(h, &[]))
                        .collect::<R<Vec<_>>>()?;
                    router
                        .select(
                            num(&t["session"])?,
                            num(&t["now_min"])?,
                            flag(&t["has_utterance"])?,
                            &hits,
                        )
                        .map_err(invalid)
                })
                .collect::<R<Vec<u64>>>()?;
            json!({ "zones": routed })
        }
        "zone_read" => {
            let m = obj(input, &["zones", "roster", "events", "routed", "person"])?;
            let zones = list(&m["zones"])?
                .iter()
                .map(|z| {
                    let z = obj(z, &["id", "wildcard", "readers"])?;
                    Ok(Zone {
                        id: num(&z["id"])?,
                        wildcard: flag(&z["wildcard"])?,
                        readers: nums(&z["readers"])?,
                    })
                })
                .collect::<R<Vec<_>>>()?;
            let events = list(&m["events"])?
                .iter()
                .map(|e| {
                    let e = obj(e, &["zone", "ids"])?;
                    Ok((num(&e["zone"])?, nums(&e["ids"])?))
                })
                .collect::<R<Vec<_>>>()?;
            let config = ZonesConfig::new(0, &zones, &[]).map_err(invalid)?;
            let (allowed, read) = config
                .read(
                    &nums(&m["roster"])?,
                    &Events::new(&events).map_err(invalid)?,
                    num(&m["routed"])?,
                    optional(&m["person"], num)?,
                )
                .map_err(invalid)?;
            json!({ "allowed": allowed, "read": read })
        }
        "policy_delegation" => {
            let m = obj(input, &["decision", "case"])?;
            json!({ "outcome": delegation(decision(&m["decision"])?, string(&m["case"])?)?.tag() })
        }
        // Not vector kinds: the differential test reaches arguments the vectors fix.
        "reauth_generation" => {
            let m = obj(input, &["generation", "method", "score_milli", "minimum_milli", "demote_milli"])?;
            let e = Evidence {
                method: method(&m["method"])?,
                score: optional(&m["score_milli"], num)?,
                minimum: num(&m["minimum_milli"])?,
                demote_below: num(&m["demote_milli"])?,
            };
            json!({ "accepted": reauth_accepted(num(&m["generation"])?, e) })
        }
        "delegation_guard" => {
            let m = obj(input, &["current", "allowed", "depth", "max_depth", "active", "action"])?;
            let set = |v: &Value| list(v)?.iter().map(decision).collect::<R<Vec<_>>>();
            let (allowed, active) = (set(&m["allowed"])?, set(&m["active"])?);
            let g = Guard {
                current: decision(&m["current"])?,
                allowed: &allowed,
                depth: num(&m["depth"])?,
                max_depth: num(&m["max_depth"])?,
                active: &active,
            };
            json!({ "outcome": eval_script(g, &script(&m["action"])?).tag() })
        }
        _ => return Err(format!("unknown vector kind {kind}")),
    })
}
