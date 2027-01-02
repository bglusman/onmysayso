// The turn decision: ceiling resolution, TurnDecision, tool offer and tool dispatch.
//
// Python source modeled:
//   core-py/household/authority.py : parse_profile, access_for_turn, TOOL_CAP, cap_for_tool, may_set_listening,
//                                    offered_tools, dispatch_tool (with still_valid), may_use_hosted
//   core-py/household/policy.py    : TurnDecision (private_turn, holds_private, no_store, child, guest, hosted_allowed,
//                                    logs_text, lowered_adult, own_private_reader), decide_turn (its device-record half;
//                                    the gateway half is Gateway.dfy)
//   libs/onmysayso-tools/.../tools.py : TOOLS (names, network flag), offered(), dispatch() refusals
//   libs/onmysayso-voice/.../access.py: TurnAccess.logs_text
// Abstracted: ceiling strings are matched after trimming ASCII white space and ASCII-lowercasing (Python's strip() and
// lower() also know other alphabets' space and case, where the model answers Unknown). The tool bodies and their argument checks are out of scope: a
// dispatch that passes the policy is reported as `Allowed`, never executed; what the policy tells a body it may do is
// modeled (HomeLocks, HomePeople, Audiobooks, MediaSendOut, KeepsTimerLabel). `memory_zone` is not modeled here. Every
// optional tool counts as configured. How the brain finds out that the context holds private content is not modeled.
include "Caps.dfy"
module Policy {
  import opened Caps

  datatype Option<T> = None | Some(v: T)

  // ------------------------------------------------------------------------------------------- ceiling parsing
  // The ASCII white space that Python's strip() takes off. Other white space is left on, so such a name is Unknown.
  function IsSpace(c: char): bool { c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == 11 as char || c == 12 as char }

  function TrimLeft(s: string): string
    decreases |s|
  { if |s| > 0 && IsSpace(s[0]) then TrimLeft(s[1..]) else s }

  function TrimRight(s: string): string
    decreases |s|
  { if |s| > 0 && IsSpace(s[|s| - 1]) then TrimRight(s[..|s| - 1]) else s }

  function LowerChar(c: char): char { if 'A' <= c <= 'Z' then ((c as int) + 32) as char else c }

  function Lower(s: string): string { seq(|s|, i requires 0 <= i < |s| => LowerChar(s[i])) }

  // parse_profile: any unknown value fails closed to Unknown.
  function ParseProfile(name: string): Profile {
    var key := Lower(TrimRight(TrimLeft(name)));
    if key == "adult" then Adult
    else if key == "teen" then Teen
    else if key == "household" then Household
    else if key == "guest" then Guest
    else if key == "child" then Child
    else Unknown
  }

  // A lower-case name with no spaces parses to itself: the form every literal in the witnesses has. Stated once, generically,
  // so no witness has to make the solver compute Lower/Trim over a string literal (that was Z3-version dependent).
  lemma ParseLiteral(name: string)
    requires forall i :: 0 <= i < |name| ==> !IsSpace(name[i]) && !('A' <= name[i] <= 'Z')
    ensures Lower(TrimRight(TrimLeft(name))) == name
  {
    assert TrimLeft(name) == name;
    assert TrimRight(name) == name;
    assert Lower(name) == name;
  }

  // ------------------------------------------------------------------------------------------- TurnAccess
  datatype Basis = DeviceBasis | GuestHintBasis | GatewayAttestation | GatewayDemoted | GatewayUnattested

  function BasisName(b: Basis): string {
    match b
    case DeviceBasis => "device"
    case GuestHintBasis => "guest_hint"
    case GatewayAttestation => "gateway_attestation"
    case GatewayDemoted => "gateway_demoted"
    case GatewayUnattested => "gateway_unattested"
  }

  // loweredAdult: an adult account a gateway lowered to teen for this turn (reason "gateway_limit" in policy.py).
  datatype Access = Access(profile: Profile, caps: CapSet, dev: DevProfile, basis: Basis, person: Option<string>,
                           loweredAdult: bool)

  // The device profile of each ceiling profile (a teen device is personal only when a user is bound to it).
  function DevProfileFor(p: Profile, hasUser: bool): DevProfile {
    match p
    case Adult => Personal
    case Teen => if hasUser then Personal else Shared
    case Household => Shared
    case Guest => Shared
    case Child => ChildDevice
    case Unknown => ChildDevice
  }

  // access_for_turn: the single builder. A guest hint only lowers (intersection) and clears the person.
  function AccessForTurn(ceiling: string, user: Option<string>, guestHint: bool): Access {
    var ceilingProfile := ParseProfile(ceiling);
    var prof := if ceilingProfile == Adult && user.None? then Household else ceilingProfile;
    var dp := DevProfileFor(prof, user.Some?);
    var person := if prof == Adult || prof == Teen || prof == Child then user else None;
    var ceilingCaps := if ceilingProfile == Teen then ProfileCaps(ceilingProfile) - {WebEgress} else ProfileCaps(ceilingProfile);
    var baseCaps := if prof == Teen then ProfileCaps(prof) - {WebEgress} else ProfileCaps(prof);
    if dp == Shared && person.None? then
      Access(Guest, ceilingCaps * ProfileCaps(Guest), dp,
             if guestHint then GuestHintBasis else DeviceBasis, None, false)
    else if guestHint then
      Access(Guest, baseCaps * ProfileCaps(Guest), dp, GuestHintBasis, None, false)
    else Access(prof, baseCaps, dp, DeviceBasis, person, false)
  }

  predicate Allows(a: Access, c: Cap) { c in a.caps }

  // TurnAccess.logs_text: only a full adult turn logs text (basis request_profile is not modeled; no code path builds it
  // in decide_turn). Gateway-attested turns never log text (TurnDecision.logs_text).
  predicate AccessLogsText(a: Access) { a.profile == Adult && a.basis != GatewayAttestation }

  // ------------------------------------------------------------------------------------------- TurnDecision
  datatype Mode = Normal | Private | OffTheRecord

  function ModeName(m: Mode): string {
    match m
    case Normal => "normal"
    case Private => "private"
    case OffTheRecord => "off_the_record"
  }

  // contextPrivate: the prompt already holds private content from an earlier turn (the brain finds out after it has decided
  // and sets the flag on the same decision).
  datatype Decision = Decision(access: Access, mode: Mode, person: Option<string>, contextPrivate: bool)

  function DecideTurn(ceiling: string, user: Option<string>, mode: Mode, guestHint: bool): Decision {
    var a := AccessForTurn(ceiling, user, guestHint);
    Decision(a, mode, a.person, false)
  }

  // A ceiling the client asks for on top of the server's own (privacy_hint teen or restricted).
  datatype Limit = NoLimit | LimitTeen | LimitRestricted

  // decide_turn for a device record: it has no speaker to lower, so any limit asked for there is a guest turn.
  function DecideDeviceTurn(ceiling: string, user: Option<string>, mode: Mode, guestHint: bool, lim: Limit): Decision {
    DecideTurn(ceiling, user, mode, guestHint || lim != NoLimit)
  }

  function WithPrivateContext(d: Decision): Decision { d.(contextPrivate := true) }

  // private_turn: the speaker asked for it. holds_private: that, or earlier private content is in the prompt.
  predicate PrivateTurn(d: Decision) { d.mode != Normal }
  predicate HoldsPrivate(d: Decision) { PrivateTurn(d) || d.contextPrivate }
  predicate NoStore(d: Decision) { d.mode == OffTheRecord }
  // The device's own profile survives a guest hint; an unknown ceiling is child-profiled, so it is a child here too.
  predicate ChildTurn(d: Decision) { d.access.dev == ChildDevice }
  predicate GuestTurn(d: Decision) { d.access.profile == Guest || d.person.None? }
  // The speaker's own mode is about the household ("just for me") and about saving ("off the record"), not about who hears the
  // words: only private content already in the prompt keeps them from a hosted model.
  predicate HostedAllowed(d: Decision) { !d.contextPrivate && !GuestTurn(d) && Allows(d.access, HostedModels) }
  predicate LogsText(d: Decision) { AccessLogsText(d.access) && !HoldsPrivate(d) && !GuestTurn(d) }
  predicate MayUseHosted(d: Decision, preferHosted: bool) { preferHosted && HostedAllowed(d) }
  // The same mode, when a device or client is SET to it and nobody said it: that setting was promised to keep words at home.
  predicate MayUseHostedIfSet(d: Decision, preferHosted: bool) { !PrivateTurn(d) && MayUseHosted(d, preferHosted) }
  // A teen reads their own private memory; an adult account lowered to teen for one turn does not.
  predicate OwnPrivateReader(d: Decision) { d.access.profile == Teen && !d.access.loweredAdult }
  // Only an identified adult changes how a call listens.
  predicate MaySetListening(d: Decision) {
    d.access.profile == Adult && d.person.Some? && !GuestTurn(d) && !ChildTurn(d) && Allows(d.access, DeviceControl)
  }

  // What the policy tells a tool body it may do.
  predicate HomeLocks(d: Decision) { Allows(d.access, Locks) }
  predicate HomePeople(d: Decision) { !GuestTurn(d) && !ChildTurn(d) }  // people, cameras, the alarm
  predicate Audiobooks(d: Decision) { d.access.profile == Adult && !GuestTurn(d) }
  predicate MediaSendOut(d: Decision) { !HoldsPrivate(d) && Allows(d.access, WebEgress) }  // a music search may reach a streaming provider
  predicate KeepsTimerLabel(d: Decision) { !HoldsPrivate(d) }  // a timer is announced to the whole room

  // ------------------------------------------------------------------------------------------- tools
  // The rule a tool has besides its cap and the network rule.
  datatype Rule =
    | Ordinary
    | NotPrivateTurn   // withheld on a turn the speaker made private; an earlier private turn does not withhold it
    | NotPrivateSkill  // skill-routed entry: withheld on a private turn, and always refused on mid-turn withdrawal
    | NoGuestSkill     // skill-routed entry: allowed on private/child turns, refused for guests, refused on withdrawal
    | Game             // a verified player on a normal turn
    | Listening        // an identified adult only

  datatype Tool = Tool(name: string, cap: Cap, network: bool, rule: Rule)

  // onmysayso_tools.tools.TOOLS order, with TOOL_CAP from authority.py and the network flag from tools.py.
  const Tools: seq<Tool> := [
    Tool("set_timer", Timers, false, NotPrivateTurn), Tool("query_timer", Timers, false, NotPrivateTurn), Tool("list_timers", Timers, false, NotPrivateTurn),
    Tool("cancel_timer", Timers, false, NotPrivateTurn), Tool("office_light", DeviceControl, false, Ordinary), Tool("weather", LocalAnswer, false, Ordinary),
    Tool("ha_state", DeviceControl, false, Ordinary), Tool("web_search", WebEgress, true, Ordinary), Tool("fetch_url", WebEgress, true, Ordinary),
    Tool("remember", MemoryWrite, false, Ordinary), Tool("memory_search", MemoryRead, false, Ordinary), Tool("forget", MemoryWrite, false, Ordinary),
    Tool("get_time", LocalAnswer, false, Ordinary)]

  // The tools a site configures (authority.py offered_tools, in offer order). A recipe's dish name leaves the house.
  // Built-in skill-routed entries (announce, alarms, reminders, lists) are always registered on a running household.
  const OptionalTools: seq<Tool> := [
    Tool("home_assistant", DeviceControl, false, Ordinary), Tool("run_program", DeviceControl, false, NotPrivateTurn),
    Tool("questions_game", LocalAnswer, false, Game), Tool("set_listening_mode", DeviceControl, false, Listening),
    Tool("media", DeviceControl, false, NotPrivateTurn), Tool("recipe", WebEgress, true, Ordinary),
    Tool("announce", LocalAnswer, false, NotPrivateSkill), Tool("alarms", Timers, false, NotPrivateSkill),
    Tool("reminders", Timers, false, NotPrivateSkill), Tool("lists", LocalAnswer, false, NoGuestSkill)]

  const AllTools: seq<Tool> := Tools + OptionalTools

  function Lookup(name: string, tools: seq<Tool>): Option<Tool>
    decreases |tools|
  { if |tools| == 0 then None else if tools[0].name == name then Some(tools[0]) else Lookup(name, tools[1..]) }

  // cap_for_tool: an unknown tool name maps to the most restrictive cap (Locks).
  function CapForTool(name: string): Cap {
    var t := Lookup(name, AllTools);
    if t.Some? then t.v.cap else Locks
  }

  function IsNetwork(name: string): bool {
    var t := Lookup(name, AllTools);
    t.Some? && t.v.network
  }

  // Everything that decides whether a known tool may be offered under a decision.
  predicate Permits(d: Decision, t: Tool) {
    && Allows(d.access, t.cap)
    && (t.network ==> !HoldsPrivate(d) && !ChildTurn(d))
    && ((t.rule == NotPrivateTurn || t.rule == NotPrivateSkill) ==> !PrivateTurn(d))
    && (t.rule == NoGuestSkill ==> !GuestTurn(d))
    && (t.rule == Game ==> !PrivateTurn(d) && !GuestTurn(d))
    && (t.rule == Listening ==> MaySetListening(d))
  }

  function OfferedFrom(d: Decision, tools: seq<Tool>): seq<string>
    decreases |tools|
  {
    if |tools| == 0 then []
    else (if Permits(d, tools[0]) then [tools[0].name] else []) + OfferedFrom(d, tools[1..])
  }

  function Offered(d: Decision): seq<string> { OfferedFrom(d, AllTools) }

  datatype Dispatch = UnknownTool | RefusedCaps | RefusedPrivate | RefusedChild | RefusedGame | RefusedListening
                    | RefusedWithdrawn | Allowed

  function DispatchName(r: Dispatch): string {
    match r
    case UnknownTool => "unknown_tool"
    case RefusedCaps => "refused_caps"
    case RefusedPrivate => "refused_private"
    case RefusedChild => "refused_child"
    case RefusedGame => "refused_game"
    case RefusedListening => "refused_listening"
    case RefusedWithdrawn => "refused_withdrawn"
    case Allowed => "allowed"
  }

  // dispatch_tool with still_valid() == valid. When several refusals apply, which one is reported is not a contract (the
  // Python order differs per tool); the vectors compare the reason only while the identity is still valid.
  function DispatchTool(d: Decision, name: string, valid: bool): Dispatch {
    var t := Lookup(name, AllTools);
    if t.None? then UnknownTool
    else if t.v.rule == Listening && !MaySetListening(d) then RefusedListening
    else if !Allows(d.access, t.v.cap) then RefusedCaps
    else if t.v.rule == NoGuestSkill && GuestTurn(d) then RefusedCaps
    else if t.v.rule == Game && (PrivateTurn(d) || GuestTurn(d)) then RefusedGame
    else if (t.v.rule == NotPrivateTurn || t.v.rule == NotPrivateSkill) && PrivateTurn(d) then RefusedPrivate
    else if t.v.network && HoldsPrivate(d) then RefusedPrivate
    else if t.v.network && ChildTurn(d) then RefusedChild
    // the identity was withdrawn in the middle of the turn: only local answers go on, and games/skills are not among them
    else if !valid && (t.v.cap != LocalAnswer || t.v.rule == Game || t.v.rule == NotPrivateSkill || t.v.rule == NoGuestSkill) then RefusedWithdrawn
    else Allowed
  }

  // What may be put to home_assistant. AboutPersonSensor: a question that names a person's sensor in full ("Alex Phone
  // Location"); it is about the person, whatever the entity's domain.
  datatype HomeRequest = AboutDevice | AboutPerson | AboutPersonSensor | AboutLock

  predicate HomeAnswers(d: Decision, r: HomeRequest) {
    && DispatchTool(d, "home_assistant", true) == Allowed
    && (r == AboutLock ==> HomeLocks(d))
    && (r == AboutPerson || r == AboutPersonSensor ==> HomePeople(d))
  }

  // ------------------------------------------------------------------------------------------- PROPERTY 1: ceiling
  // The caps of a decision never exceed the profile caps of the configured ceiling, whatever the user, mode or hint.
  lemma CeilingBound(ceiling: string, user: Option<string>, mode: Mode, hint: bool)
    ensures DecideTurn(ceiling, user, mode, hint).access.caps <= ProfileCaps(ParseProfile(ceiling))
  {
  }

  // A client guest hint can only lower: the hinted caps are a subset of the un-hinted caps.
  lemma GuestHintOnlyLowers(ceiling: string, user: Option<string>, mode: Mode)
    ensures DecideTurn(ceiling, user, mode, true).access.caps <= DecideTurn(ceiling, user, mode, false).access.caps
    ensures DecideTurn(ceiling, user, mode, true).access.caps <= ProfileCaps(Guest)
    ensures DecideTurn(ceiling, user, mode, true).person.None?
  {
  }

  // An unknown or malformed ceiling gets no more than the unknown baseline.
  lemma UnknownCeilingFailsClosed(ceiling: string, user: Option<string>, mode: Mode, hint: bool)
    requires ParseProfile(ceiling) == Unknown
    ensures DecideTurn(ceiling, user, mode, hint).access.caps <= ProfileCaps(Unknown)
    ensures ChildTurn(DecideTurn(ceiling, user, mode, hint))
  {
  }

  // Only an adult ceiling can ever hold a high-harm capability.
  lemma HighHarmOnlyForAdultCeiling(ceiling: string, user: Option<string>, mode: Mode, hint: bool)
    requires ParseProfile(ceiling) != Adult
    ensures DecideTurn(ceiling, user, mode, hint).access.caps * HighHarm == {}
  {
    ProfileFacts();
  }

  // Non-vacuity: an adult ceiling does hold every capability, and a hint does lower it.
  lemma Witness_Ceiling()
    ensures DecideTurn("adult", Some("Alice"), Normal, false).access.caps == All
    ensures DecideTurn("adult", Some("Alice"), Normal, true).access.caps == GuestCaps
    ensures DecideTurn("adult", Some("Alice"), Normal, true).access.caps < DecideTurn("adult", Some("Alice"), Normal, false).access.caps
    ensures DecideTurn(" Bogus", None, Normal, false).access.caps == {LocalAnswer, Timers}
    ensures DecideTurn(" TEEN ", Some("Sam"), Normal, false).access.profile == Teen
  {
    ProfileFacts();
    assert ParseProfile("adult") == Adult;
    assert ParseProfile(" Bogus") == Unknown;
    assert ParseProfile(" TEEN ") == Teen;
    assert GuestCaps < All;
  }

  // ------------------------------------------------------------------------------------------- consequences
  lemma DecisionSafety(d: Decision)
    // A hosted model never sees a guest, a turn with private content in its prompt, or a turn without the HOSTED_MODELS cap.
    ensures HostedAllowed(d) ==> !GuestTurn(d) && !d.contextPrivate && HostedModels in d.access.caps
    // Utterance text is logged only for a full adult turn that holds nothing private and is not a guest's.
    ensures LogsText(d) ==> d.access.profile == Adult && !HoldsPrivate(d) && !GuestTurn(d)
    ensures GuestTurn(d) ==> !LogsText(d) && !HostedAllowed(d)
    // A device or client set to private or off the record reaches no hosted model.
    ensures forall prefer :: PrivateTurn(d) ==> !MayUseHostedIfSet(d, prefer)
    ensures PrivateTurn(d) ==> HoldsPrivate(d)
  {
  }

  // A device turn with nobody identified (or a guest hint, or a limit) has at most a guest's caps: no memory, no hosted
  // model, no high harm, whatever the ceiling.
  lemma DeviceGuestHasGuestCaps(ceiling: string, user: Option<string>, mode: Mode, hint: bool, lim: Limit)
    ensures var d := DecideDeviceTurn(ceiling, user, mode, hint, lim);
            GuestTurn(d) ==> d.access.caps <= GuestCaps
    ensures hint || lim != NoLimit ==> GuestTurn(DecideDeviceTurn(ceiling, user, mode, hint, lim))
    ensures user.None? ==> GuestTurn(DecideDeviceTurn(ceiling, user, mode, hint, lim))
  {
  }

  // A limit on a device record only lowers (CeilingBound and GuestHintOnlyLowers cover the hint it turns into).
  lemma DeviceLimitOnlyLowers(ceiling: string, user: Option<string>, mode: Mode, hint: bool, lim: Limit)
    ensures DecideDeviceTurn(ceiling, user, mode, hint, lim).access.caps <= DecideDeviceTurn(ceiling, user, mode, hint, NoLimit).access.caps
  {
  }

  // What a guest may never do, whatever its caps say.
  lemma GuestLimits(d: Decision)
    requires GuestTurn(d)
    ensures !HomePeople(d) && !Audiobooks(d) && !MaySetListening(d) && !HostedAllowed(d) && !LogsText(d)
    ensures "questions_game" !in Offered(d) && "set_listening_mode" !in Offered(d)
    ensures !HomeAnswers(d, AboutPerson) && !HomeAnswers(d, AboutPersonSensor)
  {
    OfferedIsAllowedDispatch(d, "questions_game");
    OfferedIsAllowedDispatch(d, "set_listening_mode");
    OptionalEntries();
  }

  lemma Witness_Decision()
    ensures HostedAllowed(DecideTurn("adult", Some("Alice"), Normal, false))
    ensures LogsText(DecideTurn("adult", Some("Alice"), Normal, false))
    ensures HostedAllowed(DecideTurn("adult", Some("Alice"), Private, false))
    ensures HostedAllowed(DecideTurn("adult", Some("Alice"), OffTheRecord, false))
    ensures MayUseHostedIfSet(DecideTurn("adult", Some("Alice"), Normal, false), true)
    ensures !MayUseHostedIfSet(DecideTurn("adult", Some("Alice"), Private, false), true)
    ensures !HostedAllowed(DecideTurn("adult", Some("Alice"), Normal, true))
    ensures !HostedAllowed(DecideTurn("household", None, Normal, false))
    ensures !LogsText(DecideTurn("adult", Some("Alice"), OffTheRecord, false))
    ensures ChildTurn(DecideTurn("child", Some("Sam"), Normal, false))
    ensures ChildTurn(DecideTurn("adult", Some("Alice"), Normal, true)) == false
    ensures ChildTurn(DecideTurn("child", Some("Sam"), Normal, true))
    // the device guest really has something (DeviceGuestHasGuestCaps is not about empty sets)
    ensures DecideDeviceTurn("adult", Some("Alice"), Normal, false, LimitRestricted).access.caps == GuestCaps
    ensures GuestTurn(DecideTurn("household", None, Normal, false)) && !GuestTurn(DecideTurn("adult", Some("Alice"), Normal, false))
  {
    assert ParseProfile("adult") == Adult;
    assert ParseProfile("household") == Household;
    assert ParseProfile("child") == Child;
  }

  // ------------------------------------------------------------------------------------------- PROPERTY 6: one decision
  // Every offer and every dispatch is a function of the SAME `Decision` value (they take it as their only authority
  // argument and a datatype value cannot change). What is provable about that in a model is that the two agree:
  // a known tool is dispatched (not refused) exactly when it is in the list offered under that decision. A model
  // cannot show that production code calls DecideTurn once; tests/test_architecture.py enforces that, and the core's
  // observable behaviour is what the conformance vectors check.
  lemma LookupIn(name: string, tools: seq<Tool>)
    ensures Lookup(name, tools).Some? ==> exists i :: 0 <= i < |tools| && tools[i].name == name
    ensures Lookup(name, tools).Some? ==> Lookup(name, tools).v in tools && Lookup(name, tools).v.name == name
    ensures Lookup(name, tools).None? ==> forall i :: 0 <= i < |tools| ==> tools[i].name != name
    decreases |tools|
  {
    if |tools| > 0 && tools[0].name != name {
      LookupIn(name, tools[1..]);
    }
  }

  // Tool names are unique, so Lookup finds the one table entry.
  predicate UniqueNames(tools: seq<Tool>) {
    forall i, j :: 0 <= i < j < |tools| ==> tools[i].name != tools[j].name
  }

  lemma ToolsUnique()
    ensures UniqueNames(AllTools)
  {
  }

  lemma OfferedFromSpec(d: Decision, tools: seq<Tool>, name: string)
    requires UniqueNames(tools)
    ensures name in OfferedFrom(d, tools) <==> (exists i :: 0 <= i < |tools| && tools[i].name == name && Permits(d, tools[i]))
    decreases |tools|
  {
    if |tools| > 0 {
      assert UniqueNames(tools[1..]);
      OfferedFromSpec(d, tools[1..], name);
      var t := tools[0];
      if t.name == name {
        // names are unique, so nothing later has this name
        forall i | 1 <= i < |tools| ensures tools[i].name != name {}
      }
    }
  }

  lemma OfferedIsAllowedDispatch(d: Decision, name: string)
    ensures name in Offered(d) <==> DispatchTool(d, name, true) == Allowed
  {
    ToolsUnique();
    OfferedFromSpec(d, AllTools, name);
    LookupIn(name, AllTools);
    var t := Lookup(name, AllTools);
    if t.Some? {
      var i :| 0 <= i < |AllTools| && AllTools[i].name == name;
      assert AllTools[i] == t.v by {
        LookupFindsIndex(name, AllTools, i);
      }
      assert forall j :: 0 <= j < |AllTools| && AllTools[j].name == name ==> j == i;
    }
  }

  lemma LookupFindsIndex(name: string, tools: seq<Tool>, i: nat)
    requires UniqueNames(tools)
    requires i < |tools| && tools[i].name == name
    ensures Lookup(name, tools) == Some(tools[i])
    decreases |tools|
  {
    if i > 0 {
      assert UniqueNames(tools[1..]);
      LookupFindsIndex(name, tools[1..], i - 1);
    }
  }

  // An offered tool never reaches the network while the prompt holds private content or on a child turn, and any offered
  // network tool implies the WEB_EGRESS cap: nothing leaves the house unless the decision allows it.
  lemma OfferedNetworkSafety(d: Decision, name: string)
    requires name in Offered(d)
    ensures IsNetwork(name) ==> !HoldsPrivate(d) && !PrivateTurn(d) && !ChildTurn(d) && WebEgress in d.access.caps
  {
    OfferedIsAllowedDispatch(d, name);
    LookupIn(name, AllTools);
    assert forall j :: 0 <= j < |AllTools| ==> AllTools[j].network ==> AllTools[j].cap == WebEgress;
  }

  // ------------------------------------------------------------------------------------------- PROPERTY 7: private context
  // Private content left in the prompt by an earlier turn takes away exactly the ways out of the house: network tools,
  // the hosted model, text in logs, a streaming search, a timer label read out to a room. Local tools stay.
  lemma PrivateContextStaysHome(d: Decision, name: string)
    ensures var c := WithPrivateContext(d);
            && !HostedAllowed(c) && !LogsText(c) && !MediaSendOut(c) && !KeepsTimerLabel(c)
            && (name in Offered(c) <==> name in Offered(d) && !IsNetwork(name))
            && c.access == d.access && PrivateTurn(c) == PrivateTurn(d)
  {
    OfferedIsAllowedDispatch(d, name);
    OfferedIsAllowedDispatch(WithPrivateContext(d), name);
  }

  // ------------------------------------------------------------------------------------------- PROPERTY 8: withdrawal
  // When the speaker's identity is withdrawn mid-turn, dispatch only loses tools, and what is left is a local answer.
  lemma WithdrawalOnlyLowers(d: Decision, name: string)
    ensures DispatchTool(d, name, false) == Allowed ==> DispatchTool(d, name, true) == Allowed && CapForTool(name) == LocalAnswer
  {
  }

  // The rows of the optional tools the proofs above need by name.
  lemma OptionalEntries()
    ensures Lookup("questions_game", AllTools) == Some(Tool("questions_game", LocalAnswer, false, Game))
    ensures Lookup("set_listening_mode", AllTools) == Some(Tool("set_listening_mode", DeviceControl, false, Listening))
    ensures Lookup("set_timer", AllTools) == Some(Tool("set_timer", Timers, false, NotPrivateTurn))
    ensures Lookup("get_time", AllTools) == Some(Tool("get_time", LocalAnswer, false, Ordinary))
  {
    ToolsUnique();
    assert AllTools[0].name == "set_timer" && AllTools[12].name == "get_time";
    assert AllTools[15].name == "questions_game" && AllTools[16].name == "set_listening_mode";
    LookupFindsIndex("set_timer", AllTools, 0);
    LookupFindsIndex("get_time", AllTools, 12);
    LookupFindsIndex("questions_game", AllTools, 15);
    LookupFindsIndex("set_listening_mode", AllTools, 16);
  }

  // Non-vacuity: private context really costs an adult the web and keeps the timers, an explicitly private turn loses the
  // timers too, and a withdrawal really refuses something and really leaves something.
  lemma Witness_PrivateContextAndWithdrawal()
    ensures var d := DecideTurn("adult", Some("Alice"), Normal, false);
            var c := WithPrivateContext(d);
            && "web_search" in Offered(d) && "web_search" !in Offered(c)
            && "set_timer" in Offered(c) && "questions_game" in Offered(c) && "set_listening_mode" in Offered(c)
    ensures "set_timer" !in Offered(DecideTurn("adult", Some("Alice"), Private, false))
    ensures var d := DecideTurn("adult", Some("Alice"), Normal, false);
            && DispatchTool(d, "set_timer", false) == RefusedWithdrawn && DispatchTool(d, "get_time", false) == Allowed
            && DispatchTool(d, "questions_game", false) == RefusedWithdrawn
  {
    ParseLiteral("adult");
    assert ParseProfile("adult") == Adult;
    var d := DecideTurn("adult", Some("Alice"), Normal, false);
    assert d.access.caps == All;
    WebSearchEntry();
    OptionalEntries();
    OfferedIsAllowedDispatch(d, "web_search");
    PrivateContextStaysHome(d, "web_search");
    PrivateContextStaysHome(d, "set_timer");
    PrivateContextStaysHome(d, "questions_game");
    PrivateContextStaysHome(d, "set_listening_mode");
    OfferedIsAllowedDispatch(d, "set_timer");
    OfferedIsAllowedDispatch(d, "questions_game");
    OfferedIsAllowedDispatch(d, "set_listening_mode");
    var p := DecideTurn("adult", Some("Alice"), Private, false);
    OfferedIsAllowedDispatch(p, "set_timer");
  }

  lemma Witness_OfferDispatch()
    // an adult normal turn is offered everything
    ensures |Offered(DecideTurn("adult", Some("Alice"), Normal, false))| == 23
    // a private turn is offered no network tool and refuses one at dispatch
    ensures "web_search" !in Offered(DecideTurn("adult", Some("Alice"), Private, false))
    ensures DispatchTool(DecideTurn("adult", Some("Alice"), Private, false), "web_search", true) == RefusedPrivate
    // a child gets only timers, local answers, the game, and the child-allowed skills
    ensures Offered(DecideTurn("child", Some("Sam"), Normal, false)) == ["set_timer", "query_timer", "list_timers", "cancel_timer", "weather", "get_time", "questions_game", "announce", "alarms", "reminders", "lists"]
    ensures DispatchTool(DecideTurn("adult", Some("Alice"), Normal, false), "no_such_tool", true) == UnknownTool
  {
    AdultOffer();
    AdultPrivateOffer();
    ChildOffer();
    NoSuchTool();
  }

  // Everything permitted is offered: used for the adult turn.
  lemma AllOffered(d: Decision, tools: seq<Tool>)
    requires forall i :: 0 <= i < |tools| ==> Permits(d, tools[i])
    ensures |OfferedFrom(d, tools)| == |tools|
    decreases |tools|
  {
    if |tools| > 0 { AllOffered(d, tools[1..]); }
  }

  lemma AdultOffer()
    ensures |Offered(DecideTurn("adult", Some("Alice"), Normal, false))| == 23
  {
    ParseLiteral("adult");
    assert ParseProfile("adult") == Adult;
    var d := DecideTurn("adult", Some("Alice"), Normal, false);
    assert d.access.caps == All;
    AllIsEverything();
    AllOffered(d, AllTools);
  }

  // The two concrete offers above, one lemma each, unrolled one tool at a time so every verification condition is tiny
  // (the combined version was solver-dependent: it failed on the Z3 that Dafny 4.11.0 bundles).
  lemma AdultPrivateOffer()
    ensures "web_search" !in Offered(DecideTurn("adult", Some("Alice"), Private, false))
    ensures DispatchTool(DecideTurn("adult", Some("Alice"), Private, false), "web_search", true) == RefusedPrivate
  {
    ParseLiteral("adult");
    assert ParseProfile("adult") == Adult;
    var d := DecideTurn("adult", Some("Alice"), Private, false);
    assert d.access.caps == All;
    assert PrivateTurn(d);
    OfferedIsAllowedDispatch(d, "web_search");
    WebSearchEntry();
    assert DispatchTool(d, "web_search", true) == RefusedPrivate;
  }

  lemma OfferedFromConcat(d: Decision, a: seq<Tool>, b: seq<Tool>)
    ensures OfferedFrom(d, a + b) == OfferedFrom(d, a) + OfferedFrom(d, b)
    decreases |a|
  {
    if |a| == 0 {
      assert a + b == b;
    } else {
      assert (a + b)[1..] == a[1..] + b;
      OfferedFromConcat(d, a[1..], b);
    }
  }

  lemma ChildOfferBuiltIn()
    ensures OfferedFrom(DecideTurn("child", Some("Sam"), Normal, false), Tools) == ["set_timer", "query_timer", "list_timers", "cancel_timer", "weather", "get_time"]
  {
    ParseLiteral("child");
    assert ParseProfile("child") == Child;
    var d := DecideTurn("child", Some("Sam"), Normal, false);
    assert d.access.caps == ChildCaps;
    assert ChildTurn(d) && !PrivateTurn(d) && !GuestTurn(d) && !MaySetListening(d);
    assert Tools[13..] == [] && OfferedFrom(d, Tools[13..]) == [];
    assert Permits(d, Tools[12]);
    assert Tools[12..] == [Tools[12]] + Tools[13..] && OfferedFrom(d, Tools[12..]) == ["get_time"];
    assert !Permits(d, Tools[11]);
    assert Tools[11..] == [Tools[11]] + Tools[12..] && OfferedFrom(d, Tools[11..]) == ["get_time"];
    assert !Permits(d, Tools[10]);
    assert Tools[10..] == [Tools[10]] + Tools[11..] && OfferedFrom(d, Tools[10..]) == ["get_time"];
    assert !Permits(d, Tools[9]);
    assert Tools[9..] == [Tools[9]] + Tools[10..] && OfferedFrom(d, Tools[9..]) == ["get_time"];
    assert !Permits(d, Tools[8]);
    assert Tools[8..] == [Tools[8]] + Tools[9..] && OfferedFrom(d, Tools[8..]) == ["get_time"];
    assert !Permits(d, Tools[7]);
    assert Tools[7..] == [Tools[7]] + Tools[8..] && OfferedFrom(d, Tools[7..]) == ["get_time"];
    assert !Permits(d, Tools[6]);
    assert Tools[6..] == [Tools[6]] + Tools[7..] && OfferedFrom(d, Tools[6..]) == ["get_time"];
    assert Permits(d, Tools[5]);
    assert Tools[5..] == [Tools[5]] + Tools[6..] && OfferedFrom(d, Tools[5..]) == ["weather", "get_time"];
    assert !Permits(d, Tools[4]);
    assert Tools[4..] == [Tools[4]] + Tools[5..] && OfferedFrom(d, Tools[4..]) == ["weather", "get_time"];
    assert Permits(d, Tools[3]);
    assert Tools[3..] == [Tools[3]] + Tools[4..] && OfferedFrom(d, Tools[3..]) == ["cancel_timer", "weather", "get_time"];
    assert Permits(d, Tools[2]);
    assert Tools[2..] == [Tools[2]] + Tools[3..] && OfferedFrom(d, Tools[2..]) == ["list_timers", "cancel_timer", "weather", "get_time"];
    assert Permits(d, Tools[1]);
    assert Tools[1..] == [Tools[1]] + Tools[2..] && OfferedFrom(d, Tools[1..]) == ["query_timer", "list_timers", "cancel_timer", "weather", "get_time"];
    assert Permits(d, Tools[0]);
    assert Tools[0..] == [Tools[0]] + Tools[1..] && OfferedFrom(d, Tools[0..]) == ["set_timer", "query_timer", "list_timers", "cancel_timer", "weather", "get_time"];
    assert Tools[0..] == Tools;
  }

  lemma ChildOfferOptional()
    ensures OfferedFrom(DecideTurn("child", Some("Sam"), Normal, false), OptionalTools) == ["questions_game", "announce", "alarms", "reminders", "lists"]
  {
    ParseLiteral("child");
    assert ParseProfile("child") == Child;
    var d := DecideTurn("child", Some("Sam"), Normal, false);
    assert d.access.caps == ChildCaps;
    assert ChildTurn(d) && !PrivateTurn(d) && !GuestTurn(d) && !MaySetListening(d);
    assert OptionalTools[10..] == [] && OfferedFrom(d, OptionalTools[10..]) == [];
    assert Permits(d, OptionalTools[9]);
    assert OptionalTools[9..] == [OptionalTools[9]] + OptionalTools[10..] && OfferedFrom(d, OptionalTools[9..]) == ["lists"];
    assert Permits(d, OptionalTools[8]);
    assert OptionalTools[8..] == [OptionalTools[8]] + OptionalTools[9..] && OfferedFrom(d, OptionalTools[8..]) == ["reminders", "lists"];
    assert Permits(d, OptionalTools[7]);
    assert OptionalTools[7..] == [OptionalTools[7]] + OptionalTools[8..] && OfferedFrom(d, OptionalTools[7..]) == ["alarms", "reminders", "lists"];
    assert Permits(d, OptionalTools[6]);
    assert OptionalTools[6..] == [OptionalTools[6]] + OptionalTools[7..] && OfferedFrom(d, OptionalTools[6..]) == ["announce", "alarms", "reminders", "lists"];
    assert !Permits(d, OptionalTools[5]);
    assert OptionalTools[5..] == [OptionalTools[5]] + OptionalTools[6..] && OfferedFrom(d, OptionalTools[5..]) == ["announce", "alarms", "reminders", "lists"];
    assert !Permits(d, OptionalTools[4]);
    assert OptionalTools[4..] == [OptionalTools[4]] + OptionalTools[5..] && OfferedFrom(d, OptionalTools[4..]) == ["announce", "alarms", "reminders", "lists"];
    assert !Permits(d, OptionalTools[3]);
    assert OptionalTools[3..] == [OptionalTools[3]] + OptionalTools[4..] && OfferedFrom(d, OptionalTools[3..]) == ["announce", "alarms", "reminders", "lists"];
    assert Permits(d, OptionalTools[2]);
    assert OptionalTools[2..] == [OptionalTools[2]] + OptionalTools[3..] && OfferedFrom(d, OptionalTools[2..]) == ["questions_game", "announce", "alarms", "reminders", "lists"];
    assert !Permits(d, OptionalTools[1]);
    assert OptionalTools[1..] == [OptionalTools[1]] + OptionalTools[2..] && OfferedFrom(d, OptionalTools[1..]) == ["questions_game", "announce", "alarms", "reminders", "lists"];
    assert !Permits(d, OptionalTools[0]);
    assert OptionalTools[0..] == [OptionalTools[0]] + OptionalTools[1..] && OfferedFrom(d, OptionalTools[0..]) == ["questions_game", "announce", "alarms", "reminders", "lists"];
    assert OptionalTools[0..] == OptionalTools;
  }

  lemma ChildOffer()
    ensures Offered(DecideTurn("child", Some("Sam"), Normal, false)) == ["set_timer", "query_timer", "list_timers", "cancel_timer", "weather", "get_time", "questions_game", "announce", "alarms", "reminders", "lists"]
  {
    ChildOfferBuiltIn();
    ChildOfferOptional();
    OfferedFromConcat(DecideTurn("child", Some("Sam"), Normal, false), Tools, OptionalTools);
  }

  // web_search is the 8th entry of the table, a network tool gated by WEB_EGRESS.
  lemma WebSearchEntry()
    ensures Lookup("web_search", AllTools) == Some(Tool("web_search", WebEgress, true, Ordinary))
  {
    ToolsUnique();
    assert AllTools[7] == Tool("web_search", WebEgress, true, Ordinary);
    LookupFindsIndex("web_search", AllTools, 7);
  }

  // A name that is not in the table: no tool name starts with 'n'.
  lemma NoSuchTool()
    ensures Lookup("no_such_tool", AllTools).None?
  {
    LookupIn("no_such_tool", AllTools);
    assert forall i :: 0 <= i < |AllTools| ==> |AllTools[i].name| > 0 && AllTools[i].name[0] != 'n';
    assert "no_such_tool"[0] == 'n';
  }
}
