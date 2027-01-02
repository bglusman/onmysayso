"""Music and audiobooks picked by the decision model, through ``HouseholdBrain.reply`` with fakes: no chat model for plain
requests, the same rights and privacy rules as a model's call, and today's path when unsure."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from onmysayso_tools.audiobookshelf import AbsBook
from onmysayso_tools.builtin_routes import equipped_routes, validate_skill_settings
from onmysayso_tools.media_skill import parse_media_request, speak_media
from onmysayso_tools.outcome import Changed, Untried
from onmysayso_tools.skill_spec import SkillResult, SkillStatus

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from household import brain
from test_media_room_572 import KID, LIVING, SAM, _after_tool, _call, _FakeNoul, _GatewayRig

ROOMS = ("living room", "kitchen", "sonos")
BOOKS = [AbsBook(item_id="b1", title="Dune", author="An Author")]


def _play(query: str, **more: Any) -> dict[str, Any]:
    return {"action": "play", "kind": "music", "query": query, **more}


UNDERSTOOD: tuple[tuple[str, dict[str, Any]], ...] = (
    ("play Blue Horizon", _play("Blue Horizon")),
    ("Play Blue Horizon, please.", _play("Blue Horizon")),
    ("hey can you play Blue Horizon by Drift", _play("Blue Horizon by Drift")),
    ("could you put on Dancing in the Dark in the kitchen", None),
    ("I'd like to hear Heavy Water", _play("Heavy Water")),
    ("listen to Heavy Water on the sonos", _play("Heavy Water", room="sonos")),
    ("start playing Heavy Water in the living room", _play("Heavy Water", room="living room")),
    ("play some jazz", _play("some jazz")),
    ("play some jazz for me", _play("some jazz")),
    ("put some jazz on", _play("some jazz")),
    ("put on some relaxing music in the kitchen", _play("some relaxing music", room="kitchen")),
    ("shuffle Queen", _play("Queen")),
    ("play Queen on shuffle", _play("Queen")),
    ("play some music", _play("music")),
    ("play something", _play("music")),
    ("play jazz in the bathroom", _play("jazz", room="bathroom")),
    ("play jazz on the porch speaker", _play("jazz", room="porch")),
    ("play jazz on the TV", _play("jazz", room="tv")),
    ("play jazz on this device", _play("jazz", room="here")),
    ("play Hall and Oates", _play("Hall and Oates")),
    ("play the song Blue Horizon", _play("Blue Horizon", media_type="track")),
    ("play the album Kind of Blue", _play("Kind of Blue", media_type="album")),
    ("play the playlist called Dinner Party", _play("Dinner Party", media_type="playlist")),
    ("play the audiobook Dune", {"action": "play", "kind": "audiobook", "query": "Dune"}),
    ("play the Dune audiobook in the kitchen", {"action": "play", "kind": "audiobook", "query": "Dune", "room": "kitchen"}),
    ("pause", {"action": "pause"}),
    ("pause the music please", {"action": "pause"}),
    ("pause it in the kitchen", {"action": "pause", "room": "kitchen"}),
    ("pause the audiobook", {"action": "pause"}),
    ("stop", {"action": "stop"}),
    ("stop the music now", {"action": "stop"}),
    ("stop playing", {"action": "stop"}),
    ("turn off the music", {"action": "stop"}),
    ("turn the radio off", {"action": "stop"}),
    ("resume", {"action": "resume"}),
    ("unpause the music", {"action": "resume"}),
    ("continue the audiobook", {"action": "resume"}),
    ("keep playing", {"action": "resume"}),
    ("next", {"action": "next"}),
    ("skip", {"action": "next"}),
    ("skip this song", {"action": "next"}),
    ("next track please", {"action": "next"}),
    ("play the next song", {"action": "next"}),
    ("previous song", {"action": "previous"}),
    ("go back a track", {"action": "previous"}),
    ("turn it up", {"action": "volume", "change": "up"}),
    ("louder", {"action": "volume", "change": "up"}),
    ("turn the volume down in the living room", {"action": "volume", "change": "down", "room": "living room"}),
    ("a bit quieter", {"action": "volume", "change": "down"}),
    ("set the volume to thirty percent", {"action": "volume", "level": 30}),
    ("volume 45", {"action": "volume", "level": 45}),
    ("what's playing", {"action": "now_playing"}),
    ("what song is this", {"action": "now_playing"}),
)


@pytest.mark.parametrize(("said", "call"), [(s, c) for s, c in UNDERSTOOD if c is not None])
def test_parser_reads_plain_requests(said: str, call: dict[str, Any]) -> None:
    assert parse_media_request(said, rooms=ROOMS, audiobooks=True) == call


@pytest.mark.parametrize("said", [
    "play", "play a game", "play the game of questions", "play along", "play twenty questions", "play with me",
    "play it", "play that again", "play it again", "play something else", "play another one", "play the second one",
    "play more", "play my book", "play some more", "play jazz and turn off the lights", "play jazz then set a timer",
    "play jazz for 20 minutes", "play jazz until bedtime", "play jazz when I get home", "play jazz later",
    "play only Queen", "play something like Queen", "play jazz quietly", "play jazz at volume ten", "play jazz everywhere",
    "play jazz on spotify", "play the news", "play a story", "play radio paradise", "play my road trip playlist", "play Skyfall from the film Skyfall", "play Wait for Me",
    "put the kettle on", "put the lights on", "turn off the lights", "stop the timer", "cancel", "next timer",
    "add jazz to my list", "set the volume to eleven hundred", "what is the next step", "read me my book",
    "don't play jazz", "should I play jazz", "I want to play chess tomorrow",
])
def test_parser_leaves_what_it_does_not_fully_read(said: str) -> None:
    assert parse_media_request(said, rooms=ROOMS, audiobooks=True) is None, said


def test_parser_reads_no_audiobook_without_audiobooks() -> None:
    assert parse_media_request("play the audiobook Dune", rooms=ROOMS) is None


def test_spoken_result_is_never_the_text_meant_for_the_model() -> None:
    ask = "There is an audiobook called Dune and music of that name. Ask the user which one, then call again with that kind."
    assert speak_media(SkillResult(SkillStatus.OK, ask)) == "There is an audiobook called Dune and music of that name. Which would you like?"
    untried = Untried("Music Assistant has nothing like x. Nothing was changed. Say so.", "Music Assistant has nothing by that name")
    assert speak_media(SkillResult(SkillStatus.FAILED, untried)) == "Sorry, Music Assistant has nothing by that name."
    assert speak_media(SkillResult(SkillStatus.OK, Changed("Paused in the kitchen."))) == "Paused in the kitchen."


class _Picker(_FakeNoul):
    """Picks ``pick`` whenever it is offered, and records what it was offered."""

    def __init__(self, pick: str = "music") -> None:
        super().__init__(0.9)
        self.pick, self.offered = pick, list[tuple[str, set[str]]]()

    def choose(self, model: str, state: str, instructions: str, options: dict[str, str]) -> tuple[dict[str, float], None, float]:
        self.offered.append((str(json.loads(state)["utterance"]), set(options)))
        chosen = self.pick if self.pick in options else "none"
        return {k: (0.97 if k == chosen else 0.002) for k in options}, None, 1.0


def _no_model(_messages: list[dict[str, Any]]) -> list[tuple[str, Any]]:
    return [("text", "from the chat model")]


def _rig_case(tmp_path: Path, case: Callable[[_GatewayRig], Awaitable[None]], *, picker: _Picker | None,
              local: _Picker | None = None, **kw: Any) -> None:
    """``local``: a decision model in the house, for voices whose words may not go to a hosted one."""
    async def run() -> None:
        rig = _GatewayRig(tmp_path, _no_model, noul=picker, **kw)
        if local is not None:
            assert rig.brain._skill_router is not None
            rig.brain._skill_router.local_client = local
        try:
            await case(rig)
        finally:
            await rig.close()

    asyncio.run(run())


def _services(rig: _GatewayRig) -> list[str]:
    return [path.rsplit("/", 1)[-1] for path, _ in rig.ha.posts]


@pytest.mark.parametrize(("said", "service"), [
    ("play Blue Horizon by Drift", "play_media"),
    ("hey can you put Blue Horizon by Drift on", None),
    ("I'd like to hear Blue Horizon by Drift", "play_media"),
    ("listen to Blue Horizon by Drift on the sonos", "play_media"),
    ("pause the music", "media_pause"),
    ("pause it please", "media_pause"),
    ("stop the music", "media_stop"),
    ("turn off the radio", "media_stop"),
    ("resume", "media_play"),
    ("keep playing", "media_play"),
    ("next", "media_next_track"),
    ("skip this song", "media_next_track"),
    ("previous track", "media_previous_track"),
    ("turn it up", "volume_set"),
    ("set the volume to 30 percent", "volume_set"),
])
def test_a_plain_request_is_done_without_the_chat_model(tmp_path: Path, said: str, service: str | None) -> None:
    picker = _Picker()

    async def case(rig: _GatewayRig) -> None:
        rig.ha.states[LIVING] = {"state": "idle" if service == "play_media" else "playing", "attributes": {"volume_level": 0.4}}
        await rig.identify(room="living room")
        reply = await rig.say(said, room="living room", reply_max_words=None)
        if service is None:  # "put X on" names no kind of music: it may be a kettle, so the chat model has it
            assert reply == "from the chat model" and rig.ha.posts == []
            return
        assert rig.llm.calls == [], reply
        assert _services(rig)[-1] == service and rig.ha.posts[-1][1]["entity_id"] == LIVING, rig.ha.posts
        assert reply and "Sorry" not in reply

    _rig_case(tmp_path, case, picker=picker)
    assert any("music" in options for _, options in picker.offered)


def test_what_is_playing_is_answered_without_the_chat_model(tmp_path: Path) -> None:
    async def case(rig: _GatewayRig) -> None:
        rig.ha.states[LIVING] = {"state": "playing", "attributes": {"media_title": "Blue Horizon", "media_artist": "Drift"}}
        await rig.identify(room="living room")
        reply = await rig.say("what's playing", room="living room")
        assert reply == "The living room speaker is playing: Blue Horizon by Drift." and rig.llm.calls == []

    _rig_case(tmp_path, case, picker=_Picker())


def test_an_audiobook_starts_for_a_grown_up_without_the_chat_model(tmp_path: Path) -> None:
    async def case(rig: _GatewayRig) -> None:
        await rig.identify(room="living room")
        await rig.say("play the audiobook Dune", room="living room")
        assert rig.abs is not None and [item for item, _ in rig.abs.started] == ["b1"]
        assert rig.llm.calls == []

    _rig_case(tmp_path, case, picker=_Picker(), books=list(BOOKS))


def test_several_books_are_asked_about_in_plain_words(tmp_path: Path) -> None:
    books = [AbsBook(item_id="b1", title="Dune Road", author="A"), AbsBook(item_id="b2", title="Dune Sea", author="B")]

    async def case(rig: _GatewayRig) -> None:
        await rig.identify(room="living room")
        reply = await rig.say("play the audiobook Dune", room="living room")
        assert reply == "Several audiobooks match: Dune Road and Dune Sea. Which one?"
        assert rig.llm.calls == [] and rig.abs is not None and rig.abs.started == []

    _rig_case(tmp_path, case, picker=_Picker(), books=books)


def test_an_audiobook_is_refused_to_a_teen_as_the_tool_refuses_it(tmp_path: Path) -> None:
    async def case(rig: _GatewayRig) -> None:
        await rig.identify(SAM, room="living room")
        reply = await rig.say("play the audiobook Dune", acct=SAM, room="living room")
        assert reply == "Sorry, I only play audiobooks for an adult I recognize."
        assert rig.abs is not None and rig.abs.started == [] and rig.ha.posts == []
        assert rig.llm.calls == []

    _rig_case(tmp_path, case, picker=_Picker(), local=_Picker(), books=list(BOOKS))


def test_a_child_who_may_not_use_speakers_is_never_offered_the_skill(tmp_path: Path) -> None:
    local = _Picker()

    async def case(rig: _GatewayRig) -> None:
        await rig.identify(KID, room="living room")
        await rig.say("skip this song", acct=KID, room="living room")
        assert rig.ha.posts == []

    _rig_case(tmp_path, case, picker=_Picker(), local=local)
    assert local.offered and all("music" not in options for _, options in local.offered)


def test_a_child_is_never_sent_to_a_hosted_decision_model(tmp_path: Path) -> None:
    picker = _Picker()

    async def case(rig: _GatewayRig) -> None:
        await rig.identify(KID, room="living room")
        await rig.say("pause the music", acct=KID, room="living room")
        assert rig.llm.calls

    _rig_case(tmp_path, case, picker=picker)
    assert picker.offered == []


def test_a_voice_without_web_rights_gets_no_music_search_but_may_pause(tmp_path: Path) -> None:
    async def case(rig: _GatewayRig) -> None:
        await rig.identify(SAM, room="living room")
        reply = await rig.say("play Blue Horizon by Drift", acct=SAM, room="living room", reply_max_words=None)
        assert reply == "Sorry, no music search may leave the house on this turn."
        assert rig.ha.search_count() == 0 and rig.ha.posts == []
        rig.ha.states[LIVING] = {"state": "playing", "attributes": {}}
        await rig.say("skip this song", acct=SAM, room="living room")
        assert _services(rig) == ["media_next_track"] and rig.llm.calls == []

    _rig_case(tmp_path, case, picker=_Picker(), local=_Picker())


def test_a_private_turn_is_never_offered_the_media_skill(tmp_path: Path) -> None:
    picker, local = _Picker(), _Picker()

    async def case(rig: _GatewayRig) -> None:
        await rig.identify(room="living room")
        await rig.say("play Blue Horizon by Drift", room="living room", mode="private")
        assert rig.ha.posts == [] and rig.ha.search_count() == 0

    _rig_case(tmp_path, case, picker=picker, local=local)
    offered = picker.offered + local.offered  # "just for me" may ask the hosted one
    assert offered and all("music" not in options for _, options in offered)


def test_when_the_decision_model_says_none_the_chat_model_has_the_turn(tmp_path: Path) -> None:
    async def case(rig: _GatewayRig) -> None:
        await rig.identify(room="living room")
        await rig.say("play Blue Horizon by Drift", room="living room")
        assert rig.llm.calls and rig.ha.posts == []

    _rig_case(tmp_path, case, picker=_Picker("none"))


@pytest.mark.parametrize("said", ["play a game", "play that again", "play jazz for 20 minutes"])
def test_when_unsure_the_chat_model_has_the_turn_and_nothing_moves(tmp_path: Path, said: str) -> None:
    async def case(rig: _GatewayRig) -> None:
        await rig.identify(room="living room")
        await rig.say(said, room="living room")
        assert rig.llm.calls and rig.ha.posts == [] and rig.ha.search_count() == 0

    _rig_case(tmp_path, case, picker=_Picker())


def test_a_house_without_speakers_offers_no_music_to_the_decision_model() -> None:
    class _Place:
        media = None

    assert equipped_routes(("timers", "media"), [_Place()]) == ("timers",)


def test_without_a_decision_model_code_alone_does_not_act(tmp_path: Path) -> None:
    async def case(rig: _GatewayRig) -> None:
        await rig.identify(room="living room")
        await rig.say("play Blue Horizon by Drift", room="living room")
        assert rig.llm.calls and rig.ha.posts == []

    _rig_case(tmp_path, case, picker=None)


def test_a_question_about_the_room_is_answered_by_yes_without_the_chat_model(tmp_path: Path) -> None:
    async def case(rig: _GatewayRig) -> None:
        await rig.identify(room="office")
        reply = await rig.say("play Blue Horizon by Drift", room="office")
        assert "Shall I play" in reply and rig.ha.posts == []
        await rig.say("yes", room="office")
        assert _services(rig) == ["play_media"] and rig.llm.calls == []

    _rig_case(tmp_path, case, picker=_Picker())


def test_a_speaker_asked_for_few_words_says_nothing_about_what_is_heard(tmp_path: Path) -> None:
    async def case(rig: _GatewayRig) -> None:
        await rig.identify(room="living room")
        assert await rig.say("play Blue Horizon by Drift", room="living room", reply_max_words=40) == ""
        assert _services(rig) == ["play_media"] and rig.llm.calls == []

    _rig_case(tmp_path, case, picker=_Picker())


ALONE = {"music": {"without_chat_model": True}}


@pytest.mark.parametrize("said", ["play Blue Horizon", "play the song Blue Horizon", "play Blue Horizon in the living room"])
@pytest.mark.parametrize("skills", [None, ALONE], ids=["default", "alone"])
def test_a_song_without_an_artist_has_the_chat_model_unless_the_household_says_not(
        tmp_path: Path, said: str, skills: dict[str, Any] | None) -> None:
    async def case(rig: _GatewayRig) -> None:
        await rig.identify(room="living room")
        await rig.say(said, room="living room")
        if skills is None:
            assert rig.llm.calls and rig.ha.posts == [] and rig.ha.search_count() == 0
        else:
            assert rig.llm.calls == [] and _services(rig) == ["play_media"]

    _rig_case(tmp_path, case, picker=_Picker(), skills=skills)


@pytest.mark.parametrize("skills", [None, ALONE], ids=["default", "alone"])
def test_a_name_nothing_is_found_for_has_the_chat_model_unless_the_household_says_not(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skills: dict[str, Any] | None) -> None:
    logs: list[Any] = []

    class _Kept(brain._TurnLog):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            logs.append(self)

    monkeypatch.setattr(brain, "_TurnLog", _Kept)

    async def case(rig: _GatewayRig) -> None:
        await rig.identify(room="living room")
        reply = await rig.say("play Zyx by Qvw", room="living room", reply_max_words=None)
        assert rig.ha.search_count() and rig.ha.posts == []
        if skills is None:
            assert rig.llm.calls and "nothing by that name" not in reply
            # Nothing of the skill's own try stays with the turn: it is the chat model's from here.
            assert logs[-1].route.get("tools") in (None, []) and not logs[-1].must_hear
        else:
            assert reply == "Sorry, Music Assistant has nothing by that name." and rig.llm.calls == []

    _rig_case(tmp_path, case, picker=_Picker(), skills=skills, catalog={"tracks": []})


def test_the_chat_model_corrects_a_name_and_only_its_result_is_told(tmp_path: Path) -> None:
    def llm(messages: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        if _after_tool(messages):
            return [("text", "Playing it.")]
        return [_call("media", {"action": "play", "kind": "music", "query": "Blue Horizon by Drift"})]

    async def case(rig: _GatewayRig) -> None:
        await rig.identify(room="living room")
        reply = await rig.say("play Zyx by Qvw", room="living room", reply_max_words=None)
        assert _services(rig) == ["play_media"]
        assert "Sorry" not in reply and "nothing by that name" not in reply

    async def run() -> None:
        rig = _GatewayRig(tmp_path, llm, noul=_Picker())
        search = rig.ha._req

        def req(method: str, path: str, body: dict[str, Any] | None = None) -> Any:
            if "music_assistant/search" in path and "zyx" in str((body or {}).get("name")).lower():
                rig.ha.reads.append((path, body or {}))
                return {"changed_states": [], "service_response": {"tracks": []}}
            return search(method, path, body)

        rig.ha._req = req  # type: ignore[method-assign]
        try:
            await case(rig)
        finally:
            await rig.close()

    asyncio.run(run())


@pytest.mark.parametrize("skills", [None, ALONE], ids=["default", "alone"])
def test_an_audiobook_that_is_not_there_has_the_chat_model_unless_the_household_says_not(
        tmp_path: Path, skills: dict[str, Any] | None) -> None:
    async def case(rig: _GatewayRig) -> None:
        await rig.identify(room="living room")
        reply = await rig.say("play the audiobook Zyx", room="living room", reply_max_words=None)
        assert rig.abs is not None and rig.abs.started == []
        if skills is None:
            assert rig.llm.calls
        else:
            assert reply == "Sorry, I didn't find that audiobook." and rig.llm.calls == []

    _rig_case(tmp_path, case, picker=_Picker(), skills=skills, books=list(BOOKS))


def test_the_music_setting_is_off_by_default_and_checked_at_start() -> None:
    assert validate_skill_settings({"music": {}}) == {"music": {"without_chat_model": False}}
    for bad in ({"without_chat_model": "yes"}, {"alone": True}, True):
        with pytest.raises(ValueError, match="skills.music"):
            validate_skill_settings({"music": bad})
