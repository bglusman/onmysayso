"""What a spoken game, the lights and the speakers must get right in one call, through the real websocket. Each test fails without its fix."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from call_rig import ALICE, BAR, HomeAssistant, Library, tool_results, voice_call

from household.home_route import switch_directive
from household.media_route import audiobook_directive
from household.questions import FIRST_REPLIES, is_invitation

GAME_KEY = ("gw", "!room:example.org")


def run(coro: Any) -> None:
    asyncio.run(asyncio.wait_for(coro, 60))


# ------------------------------------------------------------------------------------------ 1. the direct invitation

INVITATIONS = [
    "Would you like to play a game of questions?",
    "Would you like to play a game with questions?",  # a likely mishearing
    "That can wait. For now, would you like to play a game of questions?",
    "that can wait for now would you like to play a game of questions",  # the same, transcribed without punctuation
    "Hey Librarian, would you like to play a game of questions?",
    "Librarian, do you want to play a game of questions with me?",
    "Would you like to play a game of questions, Librarian?",
    "Do you want to play questions?",
    "Wanna play a game of questions?",
    "Do you wanna play a round of questions?",
    "Shall we play a game of questions?",
    "Shall we play questions?",
    "Would you care to play a game of questions?",
    "Care to play a game of questions?",
    "How about a game of questions?",
    "How about we play a game of questions?",
    "Fancy a game of questions?",
    "Fancy playing a game of questions?",
    "Would you like to play a round of the game of questions?",
    "Would you like to play the questions game?",
    "Are you up for a game of questions?",
    "Can you play a game of questions with me?",
    "Tell me, would you like to play a game of questions?",
]
NOT_INVITATIONS = [
    "Let's play a game of questions", "Let's play the game of questions.", "Play questions", "Play a game of questions",
    "Start the game of questions", "Can you explain the game of questions?", "What is the game of questions?",
    "How do you play the game of questions?", "I want to play a game of questions", "I'd like to play a game of questions.",
    "Can we play a game of questions?", "Would you like to play a game of twenty questions?", "Would you like to play a game?",
    "Do you want to ask me some questions?", "Do you have any questions?", "How about some questions?",
    "Would you like to play a game of questions? Actually, no.", "Shall we play a game of questions? No, thanks.",
    "Can you start a game of questions?", "My friend wrote, would you like to play a game of questions?",
    "When I say would you like to play a game of questions, just start.",
    "Would you like to play a game of questions with two people on this phone?", "Would you like to play some music?",
]


@pytest.mark.parametrize("text", INVITATIONS)
def test_an_invitation_phrased_as_a_question_is_recognized(text: str) -> None:
    assert is_invitation(text)


@pytest.mark.parametrize("text", NOT_INVITATIONS)
def test_statements_commands_and_other_questions_are_not_invitations(text: str) -> None:
    assert not is_invitation(text)


def test_every_first_reply_is_one_question_and_gives_nothing_away() -> None:
    for line in FIRST_REPLIES:
        assert line.count("?") == 1 and line.endswith("?") and "." not in line and "!" not in line, line
        assert not {"rules", "players", "seconds", "serve", "score", "ready"} & set(line.lower().rstrip("?").split()), line


def _bad_game_model(body: Any) -> list[tuple[Any, ...]]:
    """A model that would spoil it: were it asked, it would explain the rules or start the guided setup."""
    system = body["messages"][0]["content"]
    if "Classify" in system:
        return [("text", '{"intent": "start_unknown"}')]
    if "umpire" in system:
        return [("text", '{"fault": "none"}')]
    if "witty player" in system:
        return [("text", '{"question": "Where were you last night?"}')]
    return [("text", "Do you know the rules? How many players?")]


@pytest.mark.parametrize("text", [INVITATIONS[0], INVITATIONS[1], INVITATIONS[2], INVITATIONS[4], "Shall we play questions?"])
def test_an_invitation_over_the_websocket_is_answered_with_one_question_and_the_game_is_on(tmp_path: Path, text: str) -> None:
    async def case() -> None:
        kept: list[Any] = []
        async with voice_call(tmp_path, _bad_game_model, before=kept.append) as (call, _, llm):
            said = await call.say(text)
            assert said in FIRST_REPLIES  # exactly one question and nothing else
            assert llm.seen == []  # nothing for a model to get wrong, and no wait for one
            games = kept[0].questions
            assert games.phase(GAME_KEY) == "playing" and games._games[GAME_KEY].solo
            game = games._games[GAME_KEY]
            assert game.turn == game.players[0] != "__librarian_opponent__"  # the person's turn
            assert "seconds to start" not in await call.say("Have you ever lost one of these?")  # nor on a later turn

    run(case())


def test_an_invitation_takes_over_a_guided_start_left_half_way(tmp_path: Path) -> None:
    """A first attempt can fall into the guided setup: the next one is no answer to "Who is playing?"."""
    async def case() -> None:
        async with voice_call(tmp_path, _bad_game_model) as (call, _, _llm):
            assert "Who is playing?" in await call.say("play questions")
            assert await call.say(INVITATIONS[0]) in FIRST_REPLIES

    run(case())


def test_the_guided_start_is_unchanged_and_an_invitation_during_play_is_a_move(tmp_path: Path) -> None:
    async def case() -> None:
        async with voice_call(tmp_path, _bad_game_model) as (call, _, _llm):
            assert "Who is playing?" in await call.say("Let's play a game of questions")
            await call.say("one with librarian")
            await call.say("I know the rules")
            said = await call.say(INVITATIONS[0])  # the serve: the AI answers it (or slips), the game does not start over
            assert said and said not in FIRST_REPLIES

    run(case())


# ------------------------------------------------------------------------------------------ 2. claims without actions

OFF = "turn off the office lights."


def test_turn_off_the_office_lights_reaches_home_assistant_without_the_model(tmp_path: Path) -> None:
    async def case() -> None:
        async with voice_call(tmp_path, lambda body: [("text", "Turning off the office lights.")]) as (call, ha, llm):
            assert await call.say(OFF) == "Turned off the Office Lights."
            assert ha.asked == ["turn off the Office Lights"] and llm.seen == []

    run(case())


def test_a_switch_home_assistant_did_not_make_is_not_reported_as_done(tmp_path: Path) -> None:
    async def case() -> None:
        ha = HomeAssistant()
        ha.fail["conversation"] = (500, "500 Internal Server Error")
        async with voice_call(tmp_path, lambda body: [("text", "Turning off the office lights.")], ha=ha) as (call, _, _llm):
            assert await call.say(OFF) == "The Office Lights didn't change."

    run(case())


def test_a_switch_that_touched_a_lock_stops_there_and_is_never_tried_again(tmp_path: Path) -> None:
    class Bypass(HomeAssistant):
        def _answer(self, method: str, path: str, body: Any) -> Any:
            if "conversation" not in path:
                return super()._answer(method, path, body)
            return {"response": {"response_type": "action_done", "speech": {"plain": {"speech": "Done"}}, "data": {
                "success": [{"name": "Front Door", "type": "entity", "id": "lock.front"}]}}}

    async def case() -> None:
        async with voice_call(tmp_path, _always(("call", "home_assistant", {"request": OFF})),
                              ha=Bypass(), caps=None) as (call, ha, llm):
            assert await call.say(OFF) == "Something I'm not allowed to change may have been affected, so I stopped there."
            assert ha.asked == ["turn off the Office Lights"] and llm.seen == []

    run(case())


@pytest.mark.parametrize("text", [
    "turn on the office lights, then wait five seconds, then turn them off again", "turn it off", "turn off the lights",
    "turn off the lights and the fan", "don't turn off the office lights", "did you turn off the office lights?",
    "turn off the office lights in five minutes", "turn on the garage door", "unlock the front door", "turn off the wake word",
    "turn off the music", "turn on the office lights. Then play jazz", "why are the office lights on",
    "don't leave the office lights on", "never leave the office lights on", "please leave the porch light off",
    "my wife prefers the office lights off", "turn off the office lights tomorrow", "turn off the office lights later",
    "it is nice with the porch light on", "office lights on?"])
def test_anything_but_one_plain_switch_is_left_to_the_model(text: str) -> None:
    assert switch_directive(text, [("Office Lights", "light"), ("Garage Door", "cover"), ("Bedroom Fan", "fan")]) is None


@pytest.mark.parametrize("text", [
    "turn off the office lights.", "Librarian, turn the office lights off please", "turn off the office",
    "office lights on", "turn on the office lamp", "turn off the kitchen light"])
def test_lights_and_light_only_rooms_leave_home_route(text: str) -> None:
    assert switch_directive(text, [("Office Lights", "light"), ("Bedroom Fan", "fan")]) is None


@pytest.mark.parametrize("text,on,target", [
    ("can you turn on the bedroom fan?", True, "bedroom fan"),
    ("turn off the porch plug", False, "porch plug")])
def test_one_plain_switch_is_routed(text: str, on: bool, target: str) -> None:
    ask = switch_directive(text, [("Office Lights", "light"), ("Bedroom Fan", "fan"), ("Porch Plug", "switch")])
    assert ask is not None and (ask.on, ask.target) == (on, target)


COMPOUND = "turn on the office lights, then wait five seconds, then turn them off again"


def test_an_honest_second_thought_after_a_look_is_spoken(tmp_path: Path) -> None:
    """The model only read a state, then admitted it cannot: it is asked once whether it meant to act, and then heard."""
    async def case() -> None:
        def model(body: Any) -> list[tuple[Any, ...]]:
            if tool_results(body):
                return [("call", "no_action", {})] if body.get("tool_choice") else [("text", "Sorry, I can't turn those off.")]
            return [("text", "Turning off the office lights."), ("call", "get_time", {})]
        async with voice_call(tmp_path, model) as (call, _, llm):
            assert await call.say(COMPOUND) == "Turning off the office lights. Sorry, I can't turn those off." and len(llm.seen) == 4

    run(case())


def test_turning_off_a_timer_that_is_not_there_is_taken_back(tmp_path: Path) -> None:
    async def case() -> None:
        def model(body: Any) -> list[tuple[Any, ...]]:
            return [("text", "It is off.")] if tool_results(body) else [("text", "Turning it off."), ("call", "cancel_timer", {})]
        async with voice_call(tmp_path, model) as (call, _, _llm):
            assert await call.say("turn off the timer") == "Turning it off. Oh, whoops, no such timer was running. It is off."

    run(case())


def test_a_late_report_from_a_cancelled_turn_does_not_open_the_next_one(tmp_path: Path) -> None:
    async def case() -> None:
        ha = HomeAssistant()
        ha.slow_s = 0.8
        kept: list[Any] = []
        async with voice_call(tmp_path, _slow_model, ha=ha, before=kept.append) as (call, _, _llm):
            await call._send({"type": "turn.start", "turn_id": "x", "input": "text", "text": COMPOUND, "speaker": {"account": ALICE}})
            await asyncio.sleep(0.4)
            assert kept[0].timers._waiting_on_tool
            await call._send({"type": "turn.cancel", "turn_id": "x"})
            await asyncio.sleep(0.1)
            assert not kept[0].timers._waiting_on_tool
            await asyncio.sleep(0.8)
            assert not kept[0].timers._waiting_on_tool

    run(case())


def test_an_answer_about_an_earlier_turn_is_spoken(tmp_path: Path) -> None:
    async def case() -> None:
        def model(body: Any) -> list[tuple[Any, ...]]:
            return [("call", "no_action", {}) if body.get("tool_choice") else ("text", "Yes, I turned off the office lights.")]
        async with voice_call(tmp_path, model) as (call, _, llm):
            await call.say(OFF)
            assert await call.say("did you turn off the office lights?") == "Yes, I turned off the office lights."
            assert len(llm.seen) == 3  # what was asked, and whether it meant to act

    run(case())


# ------------------------------------------------------------------------------------------ 3. speech before a slow tool


def _slow_model(body: Any) -> list[tuple[Any, ...]]:
    if tool_results(body):
        return [("text", "They are off again.")]
    return [("text", "Turning on the office lights."), ("call", "home_assistant", {"request": "turn on the office lights"})]


def test_the_first_sentence_is_sent_complete_before_the_tool_runs(tmp_path: Path) -> None:
    async def case() -> None:
        ha = HomeAssistant()
        ha.slow_s = 1.0
        async with voice_call(tmp_path, _slow_model, ha=ha) as (call, _, _llm):
            said = await call.say(COMPOUND)
            assert said == "Turning on the office lights. They are off again."
            # the space after the sentence is what lets the voice speak it, so it must not wait for the tool either
            assert call.at("lights. ") < 0.7 < 1.0 < call.at("They are")

    run(case())


def test_a_timer_due_while_a_tool_runs_is_not_held_until_it_ends(tmp_path: Path) -> None:
    async def case() -> None:
        ha = HomeAssistant()
        ha.slow_s = 1.6
        kept: list[Any] = []
        async with voice_call(tmp_path, _slow_model, ha=ha, before=kept.append) as (call, _, _llm):
            await call.say("office lights on")  # an attested turn, so the timer below has its owner in the call
            state = next(iter(kept[0]._sessions.values()))
            kept[0].timers.set_timer("gw", 1, "pasta", owner=state.delivery_owner)
            await asyncio.sleep(0.2)
            await call.say(COMPOUND)
            assert call.at("lights. ") < call.at("pasta") < 1.3 < call.at("They are")

    run(case())


# ------------------------------------------------------------------------------------------ 4. audiobooks


def _always(call: tuple[Any, ...]) -> Any:
    def model(body: Any) -> list[tuple[Any, ...]]:
        out = tool_results(body)
        return [("text", f"tool said: {out[-1]}")] if out else [call]
    return model


HEAVY = ("call", "media", {"action": "play", "kind": "music", "query": "Heavy Water", "room": "Sonos"})


def test_heavy_water_after_talk_of_audiobooks_is_the_audiobook_though_the_model_said_music(tmp_path: Path) -> None:
    async def case() -> None:
        library = Library()
        async with voice_call(tmp_path, _always(HEAVY), library=library) as (call, ha, _llm):
            await call.say("Can you play me an audiobook?")
            said = await call.say("Try playing Heavy Water on the Sonos.")
            assert "Playing Heavy Water on the living room speaker" in said
            assert library.started == ["b1"] and [b["entity_id"] for b in ha.posts("media_player/play_media")] == [BAR]
            assert ha.posts("music_assistant") == []

    run(case())


def test_out_of_the_blue_the_same_title_is_a_question(tmp_path: Path) -> None:
    async def case() -> None:
        library = Library()
        async with voice_call(tmp_path, _always(HEAVY), library=library) as (call, ha, _llm):
            assert "Ask the user which one" in await call.say("Try playing Heavy Water on the Sonos.")
            assert library.started == [] and ha.posts("play_media") == []

    run(case())


def test_play_me_an_audiobook_says_what_there_is_and_pick_one_plays_it(tmp_path: Path) -> None:
    async def case() -> None:
        library = Library()
        async with voice_call(tmp_path, lambda body: [("text", "There are no audiobooks.")], library=library) as (call, _, llm):
            said = await call.say("Can you play me an audiobook?")
            assert said.startswith("You are part way through The Big U and Piranesi.") and "Heavy Water" in said and "149" in said
            assert "D:" not in said
            assert "Playing The Big U" in await call.say("Pick one for me.")
            assert library.started == ["b3"] and llm.seen == []

    run(case())


@pytest.mark.parametrize("command,plays", [("what audiobooks do we have", True), ("what books did Tolkien write?", False)])
def test_surprise_me_means_an_audiobook_only_after_a_list_of_them(tmp_path: Path, command: str, plays: bool) -> None:  # F16
    async def case() -> None:
        library = Library()
        async with voice_call(tmp_path, lambda body: [("text", "He wrote The Hobbit, a book.")], library=library) as (call, _, _llm):
            await call.say(command)
            said = await call.say("surprise me")
            assert (library.started, "Playing" in said) == ((["b3"], True) if plays else ([], False))

    run(case())


def test_a_list_the_model_asked_for_counts_too_and_only_for_the_next_turn(tmp_path: Path) -> None:
    async def case() -> None:
        library = Library()
        def model(body: Any) -> list[tuple[Any, ...]]:
            wants = "listening" in body["messages"][-1]["content"]
            return [("call", "media", {"action": "suggest_audiobooks"})] if wants else [("text", "Which one?")]
        async with voice_call(tmp_path, model, library=library) as (call, _, _llm):
            await call.say("i fancy listening to something long")
            await call.say("hello")
            await call.say("surprise me")
            assert library.started == []
            await call.say("i fancy listening to something long")
            await call.say("surprise me")
            assert library.started == ["b3"]

    run(case())


def test_open_ended_audiobook_requests() -> None:
    for text in ("Can you play me an audiobook?", "what audiobooks do we have", "Do we have any audio books?", "suggest an audiobook"):
        ask = audiobook_directive(text, books_offered=False)
        assert ask is not None and not ask.pick, text
    assert audiobook_directive("pick an audiobook for me", books_offered=False).pick  # type: ignore[union-attr]
    for text in ("pick one for me", "you choose", "surprise me"):
        assert audiobook_directive(text, books_offered=False) is None and audiobook_directive(text, books_offered=True).pick  # type: ignore[union-attr]
    for text, room in (("play me an audiobook on the Sonos please", "sonos"), ("pick one for me on the Sonos now", "sonos"),
                       ("can you play me an audiobook on the living room speaker please", "living room")):
        ask = audiobook_directive(text, books_offered=True)
        assert ask is not None and ask.room == room, text
    for text in ("play the audiobook Dune", "pause the audiobook", "what is an audiobook", "pick a number"):
        assert audiobook_directive(text, books_offered=True) is None, text


def test_a_failure_reaches_the_model_and_the_log_with_its_reason_and_no_secret(tmp_path: Path, caplog: Any) -> None:
    async def case() -> None:
        library, ha = Library(), HomeAssistant()
        ha.fail["play_media"] = (400, '{"message": "Speaker media_player.test_bar is in a group, see '
                                 'http://ha.example/x?token=ha-secret-token"}')
        async with voice_call(tmp_path, _always(HEAVY), library=library, ha=ha) as (call, _, _llm):
            await call.say("Can you play me an audiobook?")
            said = await call.say("Try playing Heavy Water on the Sonos.")
            assert "is in a group" in said and "http 400" in caplog.text and "is in a group" not in caplog.text  # F14
            for text in (said, caplog.text):
                assert "secret" not in text and "ha.example" not in text and "/public/session" not in text

    run(case())


# ------------------------------------------------------------------------------------------ 5. music

JAZZ = ("call", "media", {"action": "play", "kind": "music", "query": "jazz"})


def test_without_a_music_service_it_says_so(tmp_path: Path) -> None:
    async def case() -> None:
        async with voice_call(tmp_path, _always(JAZZ), music={"backend": "none"}) as (call, ha, _llm):
            assert "music isn't set up" in await call.say("play some jazz music") and ha.posts("play_media") == []

    run(case())


def test_a_plex_server_with_no_such_library_is_reported_at_startup_and_as_not_set_up(tmp_path: Path, caplog: Any) -> None:
    """A mistake in the configuration makes every play fail: the reason must be said and logged, not only "HaError"."""
    class Plex(HomeAssistant):
        def _answer(self, method: str, path: str, body: Any) -> Any:
            if "browse_media" in path:
                if body.get("media_content_type") == "":  # as the real one answers
                    return 400, '{"message": "Media not found: /"}'
                kids = ([{"title": "Playlists", "media_content_type": "playlists"}] if body.get("media_content_type") == "plex"
                        else [{"title": "Plex", "media_content_type": "plex"}])
                return {"service_response": {BAR: {"title": "x", "children": kids}}}
            return super()._answer(method, path, body)

    async def case() -> None:
        kept: list[Any] = []
        async with voice_call(tmp_path, _always(JAZZ), music={"backend": "plex", "plex_library": "Music"}, ha=Plex(),
                              before=kept.append) as (call, ha, _llm):
            said = await call.say("play some jazz music")
            assert "music isn't set up: the Plex server has no music library called Music" in said
            assert ha.posts("play_media") == []
            assert await asyncio.to_thread(kept[0].check) == ["media.music: the Plex server has no music library called Music"]
        assert "music is not set up" in caplog.text

    run(case())


# ------------------------------------------------------------------------------------------ after a private turn


def test_after_a_private_turn_everything_local_still_works_and_no_search_leaves(tmp_path: Path) -> None:
    async def case() -> None:
        library, sent, kept = Library(), [], []

        def before(brain: Any) -> None:
            kept.append(brain)

            def opener(req: Any, timeout: float = 0) -> Any:
                sent.append(req.full_url)
                raise OSError("no network in tests")
            brain._media.spotify.opener = opener

        def model(body: Any) -> list[tuple[Any, ...]]:
            out, said = tool_results(body), next(m["content"] for m in reversed(body["messages"]) if m["role"] == "user")
            if out:
                return [("text", f"tool said: {out[-1]}")]
            if said.startswith("play"):
                query = "Heavy Water" if "Heavy" in said else "So What"
                return [("call", "media", {"action": "play", "kind": "music", "query": query})]
            return [("text", "Your secret is safe.")]

        music = {"backend": "spotify", "client_id_env": "SP_ID", "client_secret_env": "SP_SECRET"}
        async with voice_call(tmp_path, model, library=library, music=music, before=before) as (call, ha, _llm):
            await asyncio.sleep(0.1)  # the start-up check of the music backend asks Spotify; nobody's words are in it
            sent.clear()
            assert await call.say("My surprise party for Dana is on Thursday", "private") == "Your secret is safe."
            assert "Playing Heavy Water" in await call.say("play Heavy Water")
            assert library.started == ["b1"]
            assert await call.say(OFF) == "Turned off the Office Lights." and ha.asked == ["turn off the Office Lights"]
            assert "no music search may leave the house" in await call.say("play the song So What")
            assert sent == []
            assert await call.say(INVITATIONS[0]) in FIRST_REPLIES
            here = ("gw", call.room)
            game = kept[0].questions._games[here]
            assert game.phase == "playing" and game.local_only  # no hosted judge and no cloud review for it
            assert kept[0].questions.hosted_judge_facts(here) is None

    run(case())


def test_an_invitation_replaces_a_game_whose_review_was_withdrawn_without_a_word_about_it(tmp_path: Path) -> None:
    async def case() -> None:
        kept: list[Any] = []

        def before(brain: Any) -> None:
            kept.append(brain)
            brain.questions._review_sink = lambda exchanges: None
        def model(body: Any) -> list[tuple[Any, ...]]:
            return [("text", '{"intent": "none"}')]
        async with voice_call(tmp_path, model, before=before) as (call, _, _llm):
            assert "cloud model" in await call.say("start the game of questions playtest")
            await call.say("My surprise party for Dana is on Thursday", "private")
            assert await call.say(INVITATIONS[0]) in FIRST_REPLIES
            assert kept[0].questions._games[GAME_KEY].local_only

    run(case())
