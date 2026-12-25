// Capability sets and the profile table of the On My Say-So household core.
//
// Python source modeled: libs/onmysayso-voice/src/onmysayso_voice/speakerid/access.py
//   Cap (enum.Flag), HIGH_HARM, ALL, _CHILD, _GUEST, _TEEN, PROFILES, DeviceProfile.base / .ceiling.
// A Python Cap flag set is a Dafny `set<Cap>`; `&` is `*`, `|` is `+`, `& ~X` is `- X`, "subset" is `<=`.
// Left out: the Flag integer values (only set algebra matters here).
module Caps {
  datatype Cap =
    | LocalAnswer | Timers | DeviceControl | MemoryRead | MemoryWrite | WebEgress | HostedModels | PrivacyOverride
    | Locks | Purchases | ReadPrivateMemory | HostedAudio

  type CapSet = set<Cap>

  // Canonical order (the declaration order in access.py); vectors list capabilities in this order.
  const Order: seq<Cap> := [LocalAnswer, Timers, DeviceControl, MemoryRead, MemoryWrite, WebEgress, HostedModels,
                            PrivacyOverride, Locks, Purchases, ReadPrivateMemory, HostedAudio]

  const All: CapSet := {LocalAnswer, Timers, DeviceControl, MemoryRead, MemoryWrite, WebEgress, HostedModels,
                        PrivacyOverride, Locks, Purchases, ReadPrivateMemory, HostedAudio}

  const HighHarm: CapSet := {Locks, Purchases, ReadPrivateMemory, HostedAudio}

  // `All` really contains every constructor and `Order` lists each exactly once: the model of ALL is not truncated.
  lemma AllIsEverything()
    ensures forall c: Cap :: c in All
    ensures |Order| == 12 && forall c: Cap :: c in Order
    ensures forall i, j :: 0 <= i < j < |Order| ==> Order[i] != Order[j]
  {
    forall c: Cap ensures c in All && c in Order {
      match c {
        case LocalAnswer => assert Order[0] == c;
        case Timers => assert Order[1] == c;
        case DeviceControl => assert Order[2] == c;
        case MemoryRead => assert Order[3] == c;
        case MemoryWrite => assert Order[4] == c;
        case WebEgress => assert Order[5] == c;
        case HostedModels => assert Order[6] == c;
        case PrivacyOverride => assert Order[7] == c;
        case Locks => assert Order[8] == c;
        case Purchases => assert Order[9] == c;
        case ReadPrivateMemory => assert Order[10] == c;
        case HostedAudio => assert Order[11] == c;
      }
    }
  }

  datatype Profile = Adult | Teen | Household | Guest | Child | Unknown

  const ChildCaps: CapSet := {LocalAnswer, Timers}
  const GuestCaps: CapSet := {LocalAnswer, Timers, DeviceControl, WebEgress}
  const TeenCaps: CapSet := ChildCaps + {DeviceControl, MemoryRead, MemoryWrite, WebEgress}
  const HouseholdCaps: CapSet := {LocalAnswer, Timers, DeviceControl, MemoryRead, MemoryWrite}

  // PROFILES in access.py. "unknown" is what BOTH a guest and a child may do.
  function ProfileCaps(p: Profile): CapSet {
    match p
    case Adult => All
    case Teen => TeenCaps
    case Household => HouseholdCaps
    case Guest => GuestCaps
    case Child => ChildCaps
    case Unknown => ChildCaps * GuestCaps
  }

  function ProfileName(p: Profile): string {
    match p
    case Adult => "adult"
    case Teen => "teen"
    case Household => "household"
    case Guest => "guest"
    case Child => "child"
    case Unknown => "unknown"
  }

  function CapName(c: Cap): string {
    match c
    case LocalAnswer => "LOCAL_ANSWER"
    case Timers => "TIMERS"
    case DeviceControl => "DEVICE_CONTROL"
    case MemoryRead => "MEMORY_READ"
    case MemoryWrite => "MEMORY_WRITE"
    case WebEgress => "WEB_EGRESS"
    case HostedModels => "HOSTED_MODELS"
    case PrivacyOverride => "PRIVACY_OVERRIDE"
    case Locks => "LOCKS"
    case Purchases => "PURCHASES"
    case ReadPrivateMemory => "READ_PRIVATE_MEMORY"
    case HostedAudio => "HOSTED_AUDIO"
  }

  // The names of the members of `s`, in canonical order.
  function CapNames(s: CapSet): seq<string> {
    CapNamesFrom(Order, s)
  }

  function CapNamesFrom(order: seq<Cap>, s: CapSet): seq<string>
    decreases |order|
  {
    if |order| == 0 then []
    else (if order[0] in s then [CapName(order[0])] else []) + CapNamesFrom(order[1..], s)
  }

  datatype DevProfile = Personal | Shared | ChildDevice

  function DevProfileName(d: DevProfile): string {
    match d
    case Personal => "personal"
    case Shared => "shared"
    case ChildDevice => "child"
  }

  // DeviceProfile.ceiling: the most a voice may raise this device to; a shared device never reaches high harm.
  function DeviceCeiling(d: DevProfile): CapSet {
    match d
    case Personal => All
    case Shared => All - HighHarm
    case ChildDevice => ProfileCaps(Child)
  }

  // DeviceProfile.base: the profile a device starts at.
  function DeviceBase(d: DevProfile): Profile {
    match d
    case Personal => Adult
    case Shared => Household
    case ChildDevice => Child
  }

  // Table facts that the later proofs and the docs rely on. Each is checked, not assumed.
  lemma ProfileFacts()
    ensures ProfileCaps(Unknown) == {LocalAnswer, Timers}
    ensures ProfileCaps(Unknown) <= ProfileCaps(Child) && ProfileCaps(Unknown) <= ProfileCaps(Guest)
    ensures forall p: Profile :: p != Adult ==> ProfileCaps(p) * HighHarm == {}
    ensures ProfileCaps(Adult) * HighHarm == HighHarm
    ensures ProfileCaps(Guest) <= ProfileCaps(Adult)
    ensures forall d: DevProfile :: ProfileCaps(DeviceBase(d)) <= DeviceCeiling(d)
  {
    forall p: Profile | p != Adult ensures ProfileCaps(p) * HighHarm == {} {
      match p { case Teen => case Household => case Guest => case Child => case Unknown => case Adult => }
    }
  }
}
