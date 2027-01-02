"""Tests for the single ability/skill index, docs/skills.md freshness, and rights-code agreement."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from onmysayso_programs.types import ProgramLimits
from onmysayso_tools.builtin_routes import BUILTIN_ROUTE_NAMES, load_builtin_routes
from onmysayso_tools.calculator_skill import CALCULATOR_SKILL
from onmysayso_tools.home import HOME_TOOL
from onmysayso_tools.skill_index import (
    ABILITY_BY_ID,
    ABILITY_TABLE,
    AbilityDescription,
    CHAT_LLM_NOTE,
    DESCRIBED_TOOLS,
    HOSTED_MODEL_EGRESS_NOTE,
    HOUSEHOLD_PROFILE_NOTE,
    LIVE_USE_DATE,
    index_entries,
    render_markdown,
)
from onmysayso_tools.alarm_skills import REMIND_OTHERS_DECISION, REMINDER_SKILL, RemindOthersFacts
from onmysayso_tools.announce_skill import ANNOUNCE_DECISION, ANNOUNCE_SKILL, AnnounceFacts
from onmysayso_tools.books_skill import BOOKS_DECISION, BooksFacts
from onmysayso_tools.list_skill import LIST_ACCESS_DECISION, LISTS_SKILL, ListAccessFacts
from onmysayso_tools.skill_spec import Skill, SkillLlm, SkillMaturity, SkillResult, SkillStatus, who_may_default
from onmysayso_tools.tools import BY_NAME, tool_decisions
from onmysayso_voice.speakerid.access import Cap

ROOT = Path(__file__).resolve().parents[1]
CORE_PY = ROOT / "core-py"
if str(CORE_PY) not in sys.path:
    sys.path.insert(0, str(CORE_PY))

from household.authority import TOOL_CAP, offered_tools, skill_refusal  # noqa: E402
from household.policy import decide_turn  # noqa: E402
from household.policy_engine import PolicyDispatcher  # noqa: E402
from household.skill_spec import SkillRegistry  # noqa: E402
from household.skills import MAX_SPOKEN_WORDS, skill_listing  # noqa: E402

_ALL_PROFILES: tuple[tuple[str, str, str | None, bool], ...] = (
    ("grown-up", "adult", "AdultOne", False),
    ("teen", "teen", "TeenOne", False),
    ("household", "household", None, False),
    ("guest", "guest", None, True),
    ("child", "child", "KidOne", False),
    ("unknown voice", "unknown", None, False),
)


class _Dummy:
    def __init__(self) -> None:
        self.device_rooms: dict[str, str] = {}

    def schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": "x", "parameters": {"type": "object", "properties": {}}}}

    def target_screening_names(self, **_kw: Any) -> list[tuple[str, str]]:
        return []

    def offered_devices(self, **_kw: Any) -> list[Any]:
        return []


def _decision(ceiling: str, user: str | None, guest_hint: bool, *, private: bool = False) -> Any:
    return decide_turn(ceiling=ceiling, user=user, mode="private" if private else "normal", guest_hint=guest_hint)


def _offered_names(dec: Any, *, skills: SkillRegistry | None = None) -> set[str]:
    dummy: Any = _Dummy()
    return {
        t.name
        for t in offered_tools(
            decision=dec,
            home=dummy,
            programs=ProgramLimits(),
            questions=SimpleNamespace(),
            listening=SimpleNamespace(),
            media=dummy,
            recipes=dummy,
            skills=skills,
        )
    }


def test_every_tool_and_registered_skill_has_a_description() -> None:
    missing = (set(TOOL_CAP) | set(BY_NAME)) - set(DESCRIBED_TOOLS)
    assert missing == set(), f"undescribed tools: {sorted(missing)}"
    for skill in load_builtin_routes(BUILTIN_ROUTE_NAMES):
        desc = skill.describe()
        assert desc["title"] and desc["summary"]
        assert 1 <= len(desc["examples"]) <= 3
        assert desc["who_may"] and desc["leaves_house"]
        assert desc["maturity"] in {m.value for m in SkillMaturity}
        assert desc["llm"] in {m.value for m in SkillLlm}
        assert isinstance(desc["decision_model"], bool)


def test_docs_skills_md_matches_generated_output_and_has_each_ability_once() -> None:
    routes = load_builtin_routes(BUILTIN_ROUTE_NAMES)
    expected = render_markdown(routes)
    actual = (ROOT / "docs" / "skills.md").read_text(encoding="utf-8")
    assert actual == expected
    entries = index_entries(routes)
    titles = [e["title"] for e in entries]
    assert len(titles) == len(set(titles))
    for dup in ("Timer Set", "Timer Query", "Timer List", "Timer Cancel", "Office Light", "Weather Query"):
        assert dup not in titles
    assert "Multi-step Actions" in titles
    assert "How I Listen" in titles
    assert HOSTED_MODEL_EGRESS_NOTE in actual
    assert HOUSEHOLD_PROFILE_NOTE in actual
    assert CHAT_LLM_NOTE in actual
    assert "| Decision model | Chat LLM |" in actual
    assert f"in daily use (as of {LIVE_USE_DATE})" in actual
    assert "## Details" in actual
    for title in titles:
        assert f"### {title}" in actual
    for item in entries:
        dm_label = "yes" if item["decision_model"] else "no"
        section = actual.split(f"### {item['title']}\n", 1)[1].split("\n### ", 1)[0]
        assert f"- **Decision model:** {dm_label}" in section
        assert f"- **Chat LLM:** {item['llm']}" in section
    assert "Nothing leaves the house." not in actual


def test_cli_prints_json_and_markdown() -> None:
    env = {"PYTHONPATH": str(CORE_PY)}
    out_json = subprocess.run(
        [sys.executable, "-m", "household.skill_index", "--format", "json"],
        cwd=ROOT, env=env, capture_output=True, text=True, check=True, timeout=30,
    ).stdout
    parsed = json.loads(out_json)
    assert any(item["id"] == "weather" for item in parsed)
    out_md = subprocess.run(
        [sys.executable, "-m", "household.skill_index", "--format", "md"],
        cwd=ROOT, env=env, capture_output=True, text=True, check=True, timeout=30,
    ).stdout
    assert out_md == (ROOT / "docs" / "skills.md").read_text(encoding="utf-8")


def test_who_may_and_leaves_house_are_derived_from_rights_and_egress() -> None:
    assert "household" in ABILITY_BY_ID["media"].who_may()
    assert "child" not in ABILITY_BY_ID["media"].who_may()
    assert "household" not in ABILITY_BY_ID["web_search"].who_may()
    assert "child" not in ABILITY_BY_ID["recipe"].who_may()
    assert ABILITY_BY_ID["listening_mode"].who_may() == "grown-up"
    assert "unknown voice" in ABILITY_BY_ID["time"].who_may()
    assert who_may_default(Cap.TIMERS, allow_private=False).endswith("(not on private turns)")
    assert ABILITY_BY_ID["time"].leaves_house() == "No extra data sent by this ability."
    assert "TheMealDB" in ABILITY_BY_ID["recipe"].leaves_house()
    assert ABILITY_BY_ID["timers"].tested_label() == f"in daily use (as of {LIVE_USE_DATE})"
    assert ABILITY_BY_ID["lights"].tested_label() == f"in daily use (as of {LIVE_USE_DATE})"
    assert ABILITY_BY_ID["media"].tested_label() == f"in daily use (as of {LIVE_USE_DATE})"
    assert ABILITY_BY_ID["time"].tested_label() == "tests only"


def _may_announce(dec: Any, *, own_room: bool) -> bool:
    """What the default policy itself says, asked as the core asks it."""
    facts = AnnounceFacts(
        speaker_profile=dec.profile.value, speaker_guest=dec.guest, speaker_lowered=dec.lowered, speaker_voice_known=True,
        perhaps_the_tv=dec.perhaps_the_tv, private_turn=dec.private_turn, asking_room="den", target_room="den" if own_room else "attic",
        target_is_asking_room=own_room, target_scope="room", hour=12, minute=0, recent_count=0, text_chars=20)
    return PolicyDispatcher().decide(ANNOUNCE_DECISION, facts).value.allow  # type: ignore[union-attr]


def _may_books(dec: Any) -> bool:
    facts = BooksFacts(
        speaker_profile=dec.profile.value, speaker_guest=dec.guest, speaker_child=dec.child,
        speaker_voice_known=dec.profile.value != "unknown", perhaps_the_tv=dec.perhaps_the_tv,
        private_turn=dec.private_turn, speaker_is_owner=True, owner_set=True, other_adults=False,  # the role alone
    )
    return PolicyDispatcher().decide(BOOKS_DECISION, facts).value.allow  # type: ignore[union-attr]


def _may_lists(dec: Any, *, action: str = "read") -> bool:
    facts = ListAccessFacts(
        profile=dec.profile.value, lowered=dec.lowered, guest=dec.guest,
        perhaps_the_tv=dec.perhaps_the_tv, action=action,  # type: ignore[arg-type]
    )
    return PolicyDispatcher().decide(LIST_ACCESS_DECISION, facts).value.allowed  # type: ignore[union-attr]


def _may_remind_others(dec: Any) -> bool:
    facts = RemindOthersFacts(profile=dec.profile.value, lowered=dec.lowered, guest=dec.guest, child=dec.child,
                              private_turn=dec.private_turn, perhaps_the_tv=dec.perhaps_the_tv)
    return PolicyDispatcher().decide(REMIND_OTHERS_DECISION, facts).value.allowed  # type: ignore[union-attr]


def _narrowed(who_text: str, otherwise: str) -> set[str]:
    """Whom the list allows a part only."""
    return {label for part in who_text.split("; ")[1:] if part.endswith(f": {otherwise}") for label in part.split(": ")[0].split(", ")}


def test_the_list_says_what_the_default_policy_decides_for_every_kind_of_person() -> None:
    announce, remind = ANNOUNCE_SKILL.who_may(), REMINDER_SKILL.who_may()
    for label, ceiling, user, guest_hint in _ALL_PROFILES:
        dec = _decision(ceiling, user, guest_hint)
        listed = label in announce.split(" (")[0].split(", ")
        assert listed is _may_announce(dec, own_room=True), label
        assert (listed and label not in _narrowed(announce, "only to the room they are in")) is _may_announce(dec, own_room=False), label
        assert label in remind.split(" (")[0].split(", ")
        assert (label not in _narrowed(remind, "only for themselves")) is _may_remind_others(dec), label
    lists_who = LISTS_SKILL.who_may()
    for label, ceiling, user, guest_hint in _ALL_PROFILES:
        dec = _decision(ceiling, user, guest_hint)
        listed = label in lists_who.split(" (")[0].split("; ")[0].split(", ")
        assert listed is _may_lists(dec, action="read"), label
        assert (listed and label not in _narrowed(lists_who, "only to read, add, and undo")) is _may_lists(dec, action="remove"), label
    assert "(not on private turns)" in announce
    assert not _may_announce(_decision("adult", "AdultOne", False, private=True), own_room=True)
    assert _narrowed(announce, "only to the room they are in") == {"household", "guest"} and "unknown voice" not in announce


def test_every_ability_row_matches_authority_across_all_profiles() -> None:
    for entry in ABILITY_TABLE:
        if not entry.tools:
            continue
        who_text = entry.who_may()
        for label, ceiling, user, guest_hint in _ALL_PROFILES:
            dec = _decision(ceiling, user, guest_hint, private=False)
            offered = _offered_names(dec, skills=SkillRegistry((CALCULATOR_SKILL,)))
            expected_allowed = label in who_text.split(" (")[0].split(", ")
            for tool_name in entry.tools:
                if tool_name == "run_program":
                    actual_allowed = "run_program" in offered
                elif tool_name == HOME_TOOL:
                    actual_allowed = HOME_TOOL in offered
                else:
                    actual_allowed = tool_name in offered
                assert actual_allowed is expected_allowed, (
                    f"{entry.id}/{tool_name} for {label}: docs says {expected_allowed} ({who_text!r}), "
                    f"authority offered={actual_allowed}"
                )
        if not entry.allow_private or entry.egress:
            priv_dec = _decision("adult", "AdultOne", False, private=True)
            priv_offered = _offered_names(priv_dec)
            for tool_name in entry.tools:
                assert tool_name not in priv_offered, f"{entry.id}/{tool_name} should be withheld on private turns"

    for skill in load_builtin_routes(BUILTIN_ROUTE_NAMES):
        who_text = skill.who_may()
        for label, ceiling, user, guest_hint in _ALL_PROFILES:
            dec = _decision(ceiling, user, guest_hint, private=False)
            expected_allowed = label in who_text.split(" (")[0].split("; ")[0].split(", ")
            actual_allowed = (
                skill_refusal(skill, decision=dec) is None
                and (skill.name != "announce" or _may_announce(dec, own_room=True))
                and (skill.name != "books" or _may_books(dec))
                and (skill.name != "lists" or _may_lists(dec, action="read"))
            )
            assert actual_allowed is expected_allowed, (
                f"route {skill.name} for {label}: docs says {expected_allowed} ({who_text!r}), "
                f"skill_refusal returned {skill_refusal(skill, decision=dec)!r}"
            )


def test_a_skill_with_a_policy_decision_of_its_own_says_whom_it_leaves_out() -> None:
    """Else the list would call a skill everybody's whose decision refuses some."""
    for decision in tool_decisions():
        skills = [s for s in vars(sys.modules[decision.builtin.__module__]).values() if isinstance(s, Skill)]
        assert not skills or any(s.limits for s in skills), f"{decision.name}: no skill of its module declares limits"


def test_what_can_you_do_names_alarms_reminders_announcements_the_game_and_learning() -> None:
    names = _offered_names(_decision("adult", "AdultOne", False)) | {"alarms", "reminders", "announce"}
    said = skill_listing("what can you do", names, socratic_available=True) or ""
    for part in ("set timers, alarms and reminders", "make announcements", "Game of Questions", "say start learning mode"):
        assert part in said, said
    assert len(said.split()) <= MAX_SPOKEN_WORDS
    assert "learning mode" in (skill_listing("what can you do", names | {f"srv{i}__tool" for i in range(3)}, socratic_available=True) or "")
    assert "announcements" not in (skill_listing("what can you do", names - {"announce"}) or "")
    assert "do sums and unit conversions" in (skill_listing("what can you do", {"get_time", "calculator"}) or "")
    assert "conversions" not in (skill_listing("what can you do", {"get_time"}) or "")
    everything = skill_listing("what can you do", set(TOOL_CAP) | {"alarms", "reminders", "announce", "calculator"}, socratic_available=True) or ""
    assert "say start learning mode" in everything and len(everything.split()) <= MAX_SPOKEN_WORDS, everything


def test_spoken_what_can_you_do_is_at_most_45_words_and_per_person() -> None:
    for _label, ceiling, user, guest_hint in _ALL_PROFILES:
        names = _offered_names(_decision(ceiling, user, guest_hint))
        said = skill_listing("what can you do", names, socratic_available=True)
        assert said is not None
        assert len(said.split()) <= MAX_SPOKEN_WORDS, f"{len(said.split())} words: {said}"
        if "web_search" not in names:
            assert "search the web" not in said
        if "media" not in names:
            assert "music" not in said
        if "questions_game" not in names:
            assert "Game of Questions" not in said
    many_mcp = set(TOOL_CAP) | {f"srv{i}__tool" for i in range(15)}
    capped = skill_listing("what can you do", many_mcp, socratic_available=True)
    assert capped is not None and len(capped.split()) <= MAX_SPOKEN_WORDS and capped.endswith("and more.")


def test_skill_validates_new_description_fields() -> None:
    def _noop(_t: str) -> None:
        return None

    def _speak(_r: SkillResult) -> str:
        return "ok"

    with pytest.raises(ValueError, match="title"):
        Skill("demo", "d", ("ex",), _noop, lambda _a, _c: SkillResult(SkillStatus.OK), _speak,
              Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True, title="a\nb")
    with pytest.raises(ValueError, match="maturity"):
        Skill("demo", "d", ("ex",), _noop, lambda _a, _c: SkillResult(SkillStatus.OK), _speak,
              Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
              maturity="beta")  # type: ignore[arg-type]


def test_ability_table_has_unique_ids_and_all_requested_abilities() -> None:
    ids = [a.id for a in ABILITY_TABLE]
    assert len(ids) == len(set(ids))
    required = {"media", "recipe", "weather", "web_search", "time", "memory", "socratic", "questions_game", "other_devices", "forget", "lights"}
    assert required <= set(ids)


def test_ability_and_skill_require_llm_and_decision_model() -> None:
    with pytest.raises(TypeError, match="llm"):
        AbilityDescription(  # type: ignore[call-arg]
            "demo", "Demo", "", "Summary.", ("try this",), (), Cap.LOCAL_ANSWER, False,
            decision_model=False,
        )
    with pytest.raises(TypeError, match="decision_model"):
        AbilityDescription(  # type: ignore[call-arg]
            "demo", "Demo", "", "Summary.", ("try this",), (), Cap.LOCAL_ANSWER, False,
            llm=SkillLlm.NEVER,
        )
    with pytest.raises(ValueError, match="llm"):
        AbilityDescription(
            "demo", "Demo", "", "Summary.", ("try this",), (), Cap.LOCAL_ANSWER, False,
            llm="maybe", decision_model=False,  # type: ignore[arg-type]
        )

    def _noop(_t: str) -> None:
        return None

    def _speak(_r: SkillResult) -> str:
        return "ok"

    missing_llm = Skill(
        "demo", "d", ("ex",), _noop, lambda _a, _c: SkillResult(SkillStatus.OK), _speak,
        Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
        decision_model=True,
    )
    with pytest.raises(ValueError, match="llm"):
        missing_llm.describe()
    with pytest.raises(ValueError, match="llm"):
        index_entries((missing_llm,))

    missing_dm = Skill(
        "demo", "d", ("ex",), _noop, lambda _a, _c: SkillResult(SkillStatus.OK), _speak,
        Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
        llm=SkillLlm.SOMETIMES,
    )
    with pytest.raises(ValueError, match="decision_model"):
        missing_dm.describe()
    with pytest.raises(ValueError, match="decision_model"):
        index_entries((missing_dm,))


def test_ability_table_agrees_with_builtin_routes_on_llm_and_decision_model() -> None:
    routes = load_builtin_routes(BUILTIN_ROUTE_NAMES)
    matched_ids: set[str] = set()
    for skill in routes:
        assert skill.llm is not None and skill.decision_model is True, skill.name
        tool_name = skill.tool if skill.tool is not None else skill.name
        exact = [entry for entry in ABILITY_TABLE if entry.id == skill.name]
        targets = exact or [entry for entry in ABILITY_TABLE if tool_name in entry.tools]
        for entry in targets:
            matched_ids.add(entry.id)
            assert entry.decision_model is True, f"{entry.id} has route {skill.name} but decision_model=False"
            assert entry.llm == skill.llm, f"{entry.id} llm={entry.llm} != route {skill.name} llm={skill.llm}"
    for entry in ABILITY_TABLE:
        if entry.decision_model:
            assert entry.id in matched_ids, f"{entry.id} declares decision_model=True but has no built-in route"
