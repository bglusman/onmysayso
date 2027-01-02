//! Each refusal, once. Vectors only hold valid input, so nothing else shows that bad input is turned away.
use sayso_policy::*;

#[test]
fn demotion_config() {
    let good = DemotionConfig {
        demote_below: 150,
        demote_after_consecutive: 2,
        demote_hard_below: Some(50),
        identify_min_score: 300,
    };
    assert!(DemotionMachine::new(good).is_ok());
    for bad in [
        DemotionConfig {
            demote_below: 1001,
            ..good
        },
        DemotionConfig {
            demote_after_consecutive: 0,
            ..good
        },
        DemotionConfig {
            demote_after_consecutive: 33,
            ..good
        },
        DemotionConfig {
            demote_hard_below: Some(150),
            ..good
        },
        DemotionConfig {
            identify_min_score: 1001,
            ..good
        },
    ] {
        assert!(DemotionMachine::new(bad).is_err(), "{bad:?}");
    }
}

#[test]
fn reauth_generation_cannot_go_backwards() {
    let voice = Evidence {
        method: Method::Voice,
        score: Some(900),
        minimum: 600,
        demote_below: 150,
    };
    let mut slot = ReauthSlot::unidentified();
    slot.identify(2, voice).unwrap();
    assert!(slot.identify(1, voice).is_err());
    assert!(slot.effective(2) && !slot.effective(3));
}

#[test]
fn sandbox_limits_and_huge_operations() {
    let good = Limits {
        max_calls: 2,
        max_sleep_ms: 500,
        max_runtime_ms: 1000,
    };
    assert!(Budget::new(Limits {
        max_sleep_ms: 0,
        ..good
    })
    .is_err());
    assert!(Budget::new(Limits {
        max_runtime_ms: 0,
        ..good
    })
    .is_err());
    let mut b = Budget::new(good).unwrap();
    b.step(Op::Tick { ms: u64::MAX });
    b.step(Op::Tick { ms: u64::MAX });
    assert!(!b.step(Op::Call { dur_ms: 0 }));
    assert_eq!(b.aborted(), Some(AbortCode::RuntimeLimit));
}

#[test]
fn zones() {
    let zones = [
        Zone {
            id: 0,
            wildcard: true,
            readers: vec![],
        },
        Zone {
            id: 1,
            wildcard: false,
            readers: vec![10],
        },
    ];
    let rule = Rule {
        zone: 1,
        ttl_min: 5,
        has: Triggers {
            phrase: true,
            ..Default::default()
        },
    };
    assert!(ZonesConfig::new(9, &zones, &[]).is_err());
    assert!(ZonesConfig::new(0, &[zones[0].clone(), zones[0].clone()], &[]).is_err());
    assert!(ZonesConfig::new(0, &zones, &[Rule { zone: 9, ..rule }]).is_err());
    assert!(ZonesConfig::new(0, &zones, &[Rule { ttl_min: 0, ..rule }]).is_err());
    let config = ZonesConfig::new(0, &zones, &[rule]).unwrap();
    assert!(Events::new(&[(0, vec![1]), (1, vec![1])]).is_err());
    assert!(Events::new(&[(0, vec![1]), (0, vec![2])]).is_err());
    let events = Events::new(&[(0, vec![1]), (1, vec![2, 2])]).unwrap();
    assert!(config.read(&[10], &events, 9, Some(10)).is_err());
    assert_eq!(config.read(&[10], &events, 1, Some(10)).unwrap(), (true, vec![2]));
    let mut router = ZoneRouter::new(config);
    assert!(router.select(1, 0, true, &[]).is_err());
}

#[test]
fn voice_facts() {
    let config = VoiceConfig {
        mode: IdMode::Enforce,
        device: DeviceProfile::Shared,
        degrade_on_non_adult: true,
        degrade_on_non_owner: true,
        raise_on_adult_match: true,
        unknown_voice_restrict: true,
    };
    let good = VoiceFacts {
        adult_pure: true,
        has_label: true,
        standing: Profile::Adult,
        owner_absent: false,
        other_adult: true,
        non_adult: None,
    };
    assert!(resolve_voice(&config, &good).is_ok());
    for bad in [
        VoiceFacts {
            has_label: false,
            ..good
        },
        VoiceFacts {
            adult_pure: false,
            ..good
        },
        VoiceFacts {
            non_adult: Some(Profile::Adult),
            ..good
        },
    ] {
        assert!(resolve_voice(&config, &bad).is_err(), "{bad:?}");
    }
}

#[test]
fn people_and_ceilings() {
    assert!(Person::new("").is_err() && Person::new("  ").is_err());
    // A very long ceiling string must not overflow the stack in the recursive parser.
    let long = format!("{}adult{}", " ".repeat(5_000), " ".repeat(5_000));
    assert_eq!(
        decide_device_turn(&long, None, Mode::Normal, false, Limit::None).profile(),
        Profile::Guest
    );
}
