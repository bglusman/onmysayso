"""Core second-line defence when a watched source is playing."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household.authority import dispatch_skill, offered_tools
from household.brain import HouseholdBrain, _voice_recognized
from household.config import parse_config
from household.decisions import TurnAccessFacts, decide
from household.gateway import SlotState, SlotView
from household.mcp_config import McpConfig, McpServerConfig, McpToolConfig, Users, Who
from household.mcp_tools import Definition, McpHub
from household.policy import decide_turn
from household.policy_engine import PolicyDispatcher, PolicySpec
from household.policy_lua import LuaPolicyEngine
from household.request_log import DIR_NAME
from onmysayso_memory.memory import Event, Viewer
from onmysayso_protocol import messages as m
from onmysayso_tools.ha import OFFICE_LIGHT, Device
from onmysayso_tools.home import HOME_TOOL, HomeTool
from onmysayso_tools.media import MediaConfig, MediaTool
from onmysayso_tools.skill_spec import Skill, SkillRegistry, SkillResult, SkillStatus
from onmysayso_tools.tools import ToolContext
from onmysayso_voice.speakerid.access import PROFILES, Cap, DeviceProfile


class _FakeHa:
    dry_run = False

    def __init__(self) -> None:
        self.converse_calls: list[str] = []
        self.light_calls: list[tuple[str, str]] = []
        self.media_calls: list[tuple[str, str]] = []
        self.states: dict[str, dict[str, Any]] = {
            "media_player.living": {"entity_id": "media_player.living", "state": "idle", "attributes": {"volume_level": 0.4}},
        }

    def exposed_devices(self, limit: int = 150) -> list[Device]:
        return [
            Device("Den Light", "light", "light.den"),
            Device("Bedroom Light", "light", "light.bedroom"),
            Device("Office Spots", "light", OFFICE_LIGHT),
        ][:limit]

    def restricted_names(self) -> list[tuple[str, str]]:
        return []

    def converse(self, request: str) -> dict[str, Any]:
        self.converse_calls.append(request)
        return {"ok": True, "changed": True, "speech": f"Done: {request}", "code": "", "targets": [], "failed": []}

    def office_light_id(self) -> str:
        return OFFICE_LIGHT

    def light(self, entity_id: str, action: str) -> dict[str, Any]:
        self.light_calls.append((entity_id, action))
        return {"ok": True}

    def state(self, entity_id: str) -> dict[str, Any]:
        return self.states.get(entity_id, {"entity_id": entity_id, "state": "off", "attributes": {}})

    def media_call(self, service: str, entity_id: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        self.media_calls.append((service, entity_id))
        if service == "media_player/media_stop":
            self.states[entity_id] = {"entity_id": entity_id, "state": "idle", "attributes": {"volume_level": 0.4}}
        return {"ok": True}


class _FakeConn:
    def __init__(self, room: str = "living room") -> None:
        self.room = room
        self.sent: list[Any] = []

    async def send_msg(self, msg: Any) -> None:
        self.sent.append(msg)


class _ScriptedLlm:
    """Fake LLM that answers based on the user prompt and offered tools."""

    name = "fake-local"
    base_url = "http://127.0.0.1:1"
    model = "fake"

    def __init__(self) -> None:
        self.seen_tools: list[list[str]] = []
        self.seen_messages: list[list[dict[str, Any]]] = []

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None, trace: Any = None):
        tool_names = [t["function"]["name"] for t in tools]
        self.seen_tools.append(tool_names)
        self.seen_messages.append(messages)
        if any(msg.get("role") == "tool" for msg in messages):
            last_tool = next(m["content"] for m in reversed(messages) if m.get("role") == "tool")
            yield ("text", f"Result: {last_tool}")
            return
        user = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        low = user.lower()
        if "forget" in low and "forget" in tool_names:
            yield ("tool_calls", [{"id": "c1", "name": "forget", "args": {"what": "blue umbrella"}}])
        elif "calendar" in low and "cal__add_event" in tool_names:
            yield ("tool_calls", [{"id": "c1", "name": "cal__add_event", "args": {"title": "Dentist"}}])
        elif "turn off" in low and HOME_TOOL in tool_names:
            yield ("tool_calls", [{"id": "c1", "name": HOME_TOOL, "args": {"request": user}}])
        elif "cancel" in low and "cancel_timer" in tool_names:
            yield ("tool_calls", [{"id": "c1", "name": "cancel_timer", "args": {}}])
        elif "remember" in low and "remember" in tool_names:
            yield ("tool_calls", [{"id": "c1", "name": "remember", "args": {"fact": "tv fact"}}])
        elif "program" in low and "run_program" in tool_names:
            yield ("tool_calls", [{"id": "c1", "name": "run_program", "args": {"code": "get_time()"}}])
        elif "what time" in low and "get_time" in tool_names:
            yield ("tool_calls", [{"id": "c1", "name": "get_time", "args": {}}])
        elif "capital of france" in low:
            yield ("text", "Paris.")
        else:
            yield ("text", f"Answered: {user}")


class _FakeMcpServer:
    def __init__(self, cfg: McpServerConfig, tool: McpToolConfig) -> None:
        self.cfg = cfg
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.definitions = {
            tool.name: Definition(
                description="Add a calendar event.",
                schema={"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]},
            )
        }

    def call(self, name: str, args: dict[str, Any], *, timeout_s: float) -> str:
        self.calls.append((name, dict(args)))
        return f"added {args.get('title', '')}"


def _build_brain(tmp_path: Path, *, policy: PolicyDispatcher | None = None) -> tuple[HouseholdBrain, Any, _FakeHa, _ScriptedLlm, _FakeMcpServer]:
    raw: dict[str, Any] = {
        "version": 1,
        "state_dir": str(tmp_path),
        "devices": [{
            "device_id": "living-voice",
            "token_sha256": hashlib.sha256(b"tok").hexdigest(),
            "user": None,
            "ceiling": "unknown",
            "gateway": True,
            "attested_accounts": {
                "living-someone": {"person": "Guest", "ceiling": "adult"},
                "living-pat": {"person": "Pat", "ceiling": "adult"},
            },
        }],
        "llm": {"url": "http://127.0.0.1:9999", "model": "local-m", "private_capable": True},
        "ha": {"url": "http://127.0.0.1:9998", "dry_run": True},
        "programs": {},
        "debug": {"save_requests": True, "save_everyone": True, "keep_days": 1},
    }
    hh = parse_config(raw)
    brain = HouseholdBrain(hh, policy=policy)
    ha = _FakeHa()
    llm = _ScriptedLlm()
    brain._local_llm = llm  # type: ignore[assignment]
    brain._hosted_llm = None
    brain._ha = ha  # type: ignore[assignment]
    brain._home = HomeTool(ha)  # type: ignore[arg-type]
    brain._home.refresh()
    media = MediaTool(ha, MediaConfig(speakers={"living room": "media_player.living"}, default_room="living room"))  # type: ignore[arg-type]
    brain._media = media
    brain._quieter = media
    tool_cfg = McpToolConfig(name="add_event", offered_as="cal__add_event", changes=True, ask_first=True, users=Users(Who.ADULTS))
    srv_cfg = McpServerConfig(name="cal", tools=(tool_cfg,), command=("fake",), outside=False)
    fake_srv = _FakeMcpServer(srv_cfg, tool_cfg)
    hub = McpHub(McpConfig(()), tmp_path)
    hub._tools["cal__add_event"] = (fake_srv, tool_cfg)  # type: ignore[assignment]
    brain._mcp = hub
    return brain, hh.web_devices()["living-voice"], ha, llm, fake_srv


async def _run_turn(
    brain: HouseholdBrain,
    dev: Any,
    conn: _FakeConn,
    turn_id: str,
    text: str,
    *,
    account: str,
    voice: m.SpeakerVoice | None,
    playing: bool | None,
    turn_source: str | None,
    privacy_hint: str | None = None,
) -> str:
    chunks: list[str] = []
    async for piece in brain.reply(
        conn=conn,
        device=dev,
        turn_id=turn_id,
        text=text,
        mode="normal",
        guest=False,
        child=False,
        speaker=m.TurnSpeaker(account=account, voice=voice),
        privacy_hint=privacy_hint,
        turn_source=turn_source,
        playing=playing,
    ):
        chunks.append(str(piece))
    return "".join(chunks)


def test_builtin_turn_access_strips_all_changing_caps_when_playing_unrecognized() -> None:
    for src in ("wake", "followup"):
        out = decide("turn_access", TurnAccessFacts(
            ceiling="unknown", device_user=None, is_gateway=True, mode="normal", guest_hint=False,
            limit=None, speaker_state="identified", speaker_person="Pat",
            speaker_ceiling="adult", speaker_caps=PROFILES["adult"].value, others_listening=False,
            playing=True, turn_source=src, voice_recognized=False, place="home",
        )).value
        assert out is not None
        assert out.profile == "unknown"
        assert out.person is None
        assert out.device_profile == DeviceProfile.CHILD.value
        assert Cap(out.caps) == Cap.LOCAL_ANSWER
        for forbidden in (
            Cap.DEVICE_CONTROL, Cap.TIMERS, Cap.MEMORY_READ, Cap.MEMORY_WRITE,
            Cap.READ_PRIVATE_MEMORY, Cap.LOCKS, Cap.PURCHASES, Cap.PRIVACY_OVERRIDE,
            Cap.WEB_EGRESS, Cap.HOSTED_MODELS, Cap.HOSTED_AUDIO,
        ):
            assert forbidden not in Cap(out.caps)

    # Button press (turn_source=None), recognized voice, or playing=False keeps full access.
    for playing, src, recognized in (
        (True, None, False),
        (True, "wake", True),
        (True, "followup", True),
        (False, "wake", False),
    ):
        out = decide("turn_access", TurnAccessFacts(
            ceiling="unknown", device_user=None, is_gateway=True, mode="normal", guest_hint=False,
            limit=None, speaker_state="identified", speaker_person="Pat",
            speaker_ceiling="adult", speaker_caps=PROFILES["adult"].value, others_listening=False,
            playing=playing, turn_source=src, voice_recognized=recognized, place="home",
        )).value
        assert out is not None
        assert out.profile == "adult" and out.person == "Pat"
        assert Cap.DEVICE_CONTROL in Cap(out.caps)


def test_lua_turn_access_reads_three_facts_and_can_choose_otherwise() -> None:
    lua_src = (
        'function decide(f)\n'
        '  if f.playing and f.turn_source == "wake" and not f.voice_recognized then\n'
        '    return { profile="guest", caps={"local_answer", "device_control"}, '
        'device_profile="shared", basis="custom_tv", reason="custom_tv", person=null }\n'
        '  end\n'
        '  return delegate("builtin")\n'
        'end\n'
    )
    disp = PolicyDispatcher(
        engines={"lua": LuaPolicyEngine()},
        policies={"turn_access": PolicySpec(engine="lua", source=lua_src, delegates=("builtin",))},
    )
    res = disp.decide("turn_access", TurnAccessFacts(
        ceiling="unknown", device_user=None, is_gateway=True, mode="normal", guest_hint=False,
        limit=None, speaker_state="identified", speaker_person="Pat",
        speaker_ceiling="adult", speaker_caps=PROFILES["adult"].value, others_listening=False,
        playing=True, turn_source="wake", voice_recognized=False, place="home",
    )).value
    assert res is not None
    assert res.basis == "custom_tv"
    assert Cap(res.caps) == (Cap.LOCAL_ANSWER | Cap.DEVICE_CONTROL)


def test_voice_recognized_requires_actual_voice_match() -> None:
    adult = SlotView("a", SlotState.IDENTIFIED, "Pat", "adult", PROFILES["adult"])
    teen = SlotView("t", SlotState.IDENTIFIED, "Pip", "teen", PROFILES["teen"])
    household = SlotView("h", SlotState.IDENTIFIED, "Pip", "household", PROFILES["household"])
    child = SlotView("k", SlotState.IDENTIFIED, "Pip", "child", PROFILES["child"])
    unknown = SlotView("u", SlotState.IDENTIFIED, "Guest", "unknown", PROFILES["unknown"])
    demoted = SlotView("a", SlotState.DEMOTED, "Pat", "adult", PROFILES["adult"])

    assert _voice_recognized(adult, m.SpeakerVoice("voice"), guest_hint=False) is True
    for slot in (child, teen, household, adult):
        assert _voice_recognized(slot, m.SpeakerVoice("voice"), guest_hint=False) is True
    # Room without [people] sends voice=None: never recognized by voice.
    assert _voice_recognized(adult, None, guest_hint=False) is False
    assert _voice_recognized(adult, m.SpeakerVoice("session"), guest_hint=False) is False
    assert _voice_recognized(adult, m.SpeakerVoice("name"), guest_hint=False) is False
    assert _voice_recognized(adult, m.SpeakerVoice("none"), guest_hint=False) is False
    assert _voice_recognized(unknown, m.SpeakerVoice("voice"), guest_hint=False) is False
    assert _voice_recognized(demoted, m.SpeakerVoice("voice"), guest_hint=False) is False
    assert _voice_recognized(adult, m.SpeakerVoice("voice"), guest_hint=True) is False


def test_recognized_child_keeps_timers_while_tv_plays_even_when_account_ceiling_is_not_child(tmp_path: Path) -> None:
    async def _run() -> None:
        brain, dev, _ha, llm, _mcp_srv = _build_brain(tmp_path)
        conn = _FakeConn("living room")
        try:
            await brain.on_speaker_message(dev, conn, m.SpeakerIdentify(account="living-pat", score=0.9, method="voice"))  # type: ignore[arg-type]
            await _run_turn(
                brain, dev, conn, "child-tv-1", "what time is it",
                account="living-pat", voice=m.SpeakerVoice("voice"),
                playing=True, turn_source="wake", privacy_hint="restricted",
            )
            offered = llm.seen_tools[-1]
            assert "set_timer" in offered
            for forbidden in (HOME_TOOL, "office_light", "media", "remember", "forget", "memory_search", "run_program"):
                assert forbidden not in offered
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_custom_changing_skill_is_blocked_in_second_line_whatever_cap_it_names() -> None:
    ran: list[str] = []

    def _run(_args: dict[str, Any], _ctx: Any) -> SkillResult:
        ran.append("ran")
        return SkillResult(SkillStatus.OK, value="done")

    changing = [
        Skill(
            name=f"custom_change_{label}",
            description="Changes something.",
            examples=("do thing",),
            read_args=lambda _t: {},
            run=_run,
            speak=lambda _r: "done",
            cap=cap,
            changes=True,
            egress=False,
            allow_private=True,
            allow_guest=True,
            allow_child=True,
        )
        for label, cap in (("none", Cap.NONE), ("local", Cap.LOCAL_ANSWER), ("timers", Cap.TIMERS))
    ]
    readonly = Skill(
        name="custom_read",
        description="Reads something.",
        examples=("read thing",),
        read_args=lambda _t: {},
        run=_run,
        speak=lambda _r: "read",
        cap=Cap.LOCAL_ANSWER,
        changes=False,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    timer_skill = Skill(
        name="custom_timer_alias",
        description="Sets a timer.",
        examples=("timer",),
        read_args=lambda _t: {},
        run=None,
        tool="set_timer",
        speak=lambda _r: "set",
        cap=Cap.TIMERS,
        changes=True,
        egress=False,
        allow_private=True,
        allow_guest=True,
        allow_child=True,
    )
    reg = SkillRegistry((*changing, readonly, timer_skill))
    slot = SlotView("living-pat", SlotState.IDENTIFIED, "Pat", "adult", PROFILES["adult"])
    dec = decide_turn(
        ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=slot,
        playing=True, turn_source="wake", voice_recognized=False,
    )
    offered = {o.name for o in offered_tools(decision=dec, skills=reg)}
    ctx = ToolContext(type("A", (), {"skills": reg, "mcp": None})(), None, "household", "s", True, True, "t", False, False)
    for sk in changing:
        assert sk.name not in offered
        assert dispatch_skill(sk, {}, ctx, decision=dec).status is SkillStatus.REFUSED
    assert ran == []
    assert "custom_read" in offered
    assert dispatch_skill(readonly, {}, ctx, decision=dec).status is SkillStatus.OK
    # Built-in timer tool skill stays allowed for a recognized child.
    child_slot = SlotView("living-child", SlotState.IDENTIFIED, "Pip", "child", PROFILES["child"])
    child_dec = decide_turn(
        ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=child_slot,
        limit="restricted", playing=True, turn_source="wake", voice_recognized=True,
    )
    assert "custom_timer_alias" not in offered  # playing_unrecognized strips TIMERS too
    from household.authority import skill_refusal
    assert skill_refusal(timer_skill, decision=child_dec) is None
    # Skills a child may use stay theirs: with the television on and their voice known, and with nothing playing.
    quiet = decide_turn(ceiling="unknown", user=None, mode="normal", guest_hint=False, speaker=child_slot, limit="restricted")
    for sk in changing:
        assert skill_refusal(sk, decision=child_dec) is None, sk.name
        assert skill_refusal(sk, decision=quiet) is None, sk.name


def test_continuing_program_keeps_playing_fact(tmp_path: Path) -> None:
    seen_facts: list[TurnAccessFacts] = []

    class _RecordingDispatcher(PolicyDispatcher):
        def decide(self, decision_name: str, facts: Any) -> Any:
            if decision_name == "turn_access":
                seen_facts.append(facts)
            return super().decide(decision_name, facts)

    class _ProgramLlm:
        name = "fake-local"
        base_url = "http://127.0.0.1:1"
        model = "fake"

        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, cancel: Any = None, trace: Any = None):
            del tools, cancel, trace
            if any(msg.get("role") == "tool" for msg in messages):
                yield ("text", "Started.")
                return
            code = 'sleep(0.3)\ncall("ha_state", {entity_id = "light.den"})\n'
            yield ("tool_calls", [{"id": "c1", "name": "run_program", "args": {"code": code}}])

    async def _run() -> None:
        disp = _RecordingDispatcher(engines={}, policies={})
        brain, dev, ha, _llm, _mcp = _build_brain(tmp_path, policy=disp)
        brain._local_llm = _ProgramLlm()  # type: ignore[assignment]
        ha.states["light.den"] = {"entity_id": "light.den", "state": "on", "attributes": {}}
        assert brain._background is not None
        from dataclasses import replace

        assert brain._cfg.programs is not None
        brain._cfg = replace(brain._cfg, programs=replace(brain._cfg.programs, foreground_s=0.05))
        conn = _FakeConn("living room")
        try:
            await brain.on_speaker_message(dev, conn, m.SpeakerIdentify(account="living-pat", score=0.9, method="voice"))  # type: ignore[arg-type]
            seen_facts.clear()
            await _run_turn(
                brain, dev, conn, "prog-tv-1", "check the den light later",
                account="living-pat", voice=m.SpeakerVoice("voice"),
                playing=True, turn_source="wake",
            )
            # Wait for the background step to invoke decide_now() after sleep(0.3).
            for _ in range(40):
                if len(seen_facts) >= 2:
                    break
                await asyncio.sleep(0.05)
            assert len(seen_facts) >= 2
            assert seen_facts[0].playing is True
            assert seen_facts[-1].playing is True
            assert seen_facts[-1].turn_source == "wake"
            assert seen_facts[-1].voice_recognized is True
        finally:
            await brain.shutdown()

    asyncio.run(_run())


def test_core_second_line_blocks_changes_and_confirmations_allows_questions_and_own_stop(tmp_path: Path) -> None:
    async def _run() -> None:
        brain, dev, ha, llm, mcp_srv = _build_brain(tmp_path)
        conn = _FakeConn("living room")
        try:
            await brain.on_speaker_message(dev, conn, m.SpeakerIdentify(account="living-pat", score=0.9, method="voice"))  # type: ignore[arg-type]
            await brain.on_speaker_message(dev, conn, m.SpeakerIdentify(account="living-someone", score=0.0, method="account"))  # type: ignore[arg-type]
            # Seed a remembered fact and an adult timer.
            assert brain._memory_policy is not None
            brain._memory_policy.append(Event(
                session_id="s0", said_by="Pat", kind="remember", text="Pat left the blue umbrella in the hall",
                turn_id="t0", visibility="household",
            ))
            brain._memory_policy.flush()
            brain.timers.set_timer("living-voice", 300, "pasta", owner="Pat")

            # 1. TV playing + wake + unrecognized voice: no devices, no memory, no timers, no programs; questions answered.
            for idx, cmd in enumerate((
                "turn off all the lights",
                "cancel my timer",
                "remember tv fact",
                "run a program",
            ), 1):
                await _run_turn(
                    brain, dev, conn, f"tv-{idx}", cmd,
                    account="living-pat", voice=m.SpeakerVoice("none", why="not_alike"),
                    playing=True, turn_source="wake",
                )
            assert ha.converse_calls == []
            assert ha.light_calls == []
            assert len(brain.timers.remaining("living-voice", owner="Pat")) == 1
            for offered in llm.seen_tools:
                for forbidden in (HOME_TOOL, "office_light", "media", "set_timer", "cancel_timer", "remember", "forget", "memory_search", "run_program"):
                    assert forbidden not in offered

            # Ordinary question IS answered.
            q_reply = await _run_turn(
                brain, dev, conn, "tv-q", "what is the capital of France?",
                account="living-pat", voice=m.SpeakerVoice("none", why="not_alike"),
                playing=True, turn_source="wake",
            )
            assert "Paris" in q_reply

            # Request log kept playing=True.
            log_files = list((tmp_path / DIR_NAME).glob("*.jsonl"))
            assert log_files
            entries = [json.loads(line) for f in log_files for line in f.read_text().splitlines() if line.strip()]
            assert any(e.get("turn_id") == "tv-q" and e.get("playing") is True for e in entries)

            # 2. Open forget confirmation: Pat asks -> assistant asks -> unrecognized "yes" while playing does NOT forget.
            ask_forget = await _run_turn(
                brain, dev, conn, "f-ask", "forget my blue umbrella",
                account="living-pat", voice=m.SpeakerVoice("voice"),
                playing=True, turn_source="wake",
            )
            assert "Shall I forget" in ask_forget
            await _run_turn(
                brain, dev, conn, "f-tv-yes", "yes",
                account="living-pat", voice=m.SpeakerVoice("session"),
                playing=True, turn_source="followup",
            )
            # Still stored in memory (not hidden/forgotten).
            remaining_facts = [e.text for e in brain._memory_policy.search("blue umbrella", Viewer("Pat", local=True, guest=False))]
            assert any("blue umbrella" in t for t in remaining_facts)

            # 3. Open MCP confirmation: Pat asks -> assistant asks -> unrecognized "yes" while playing does NOT execute.
            ask_mcp = await _run_turn(
                brain, dev, conn, "m-ask", "add Dentist to my calendar",
                account="living-pat", voice=m.SpeakerVoice("voice"),
                playing=True, turn_source="wake",
            )
            assert "calendar" in ask_mcp.lower() or "shall" in ask_mcp.lower() or "?" in ask_mcp
            await _run_turn(
                brain, dev, conn, "m-tv-yes", "yes",
                account="living-pat", voice=m.SpeakerVoice("session"),
                playing=True, turn_source="followup",
            )
            assert mcp_srv.calls == []

            # 4. Stop AND pause of our own music still work for an unrecognized voice while playing=True.
            assert brain._media is not None
            for idx, word in enumerate(("stop", "pause"), 1):
                ha.media_calls.clear()
                ha.states["media_player.living"]["state"] = "playing"
                with brain._media._lock:
                    brain._media._plays.add("media_player.living")
                await _run_turn(
                    brain, dev, conn, f"own-{idx}", word,
                    account="living-someone", voice=m.SpeakerVoice("none", why="too_short"),
                    playing=True, turn_source="wake",
                )
                assert ha.media_calls == [(f"media_player/media_{word}", "media_player.living")], word

            # 5. Button press (turn_source=None) and recognized voice reach HA even while playing=True.
            await _run_turn(
                brain, dev, conn, "btn-1", "turn off the den light",
                account="living-pat", voice=None,
                playing=True, turn_source=None,
            )
            await _run_turn(
                brain, dev, conn, "rec-1", "turn off the bedroom light",
                account="living-pat", voice=m.SpeakerVoice("voice"),
                playing=True, turn_source="wake",
            )
            assert [c.lower() for c in ha.converse_calls] == ["turn off the den light", "turn off the bedroom light"]
        finally:
            await brain.shutdown()

    asyncio.run(_run())
