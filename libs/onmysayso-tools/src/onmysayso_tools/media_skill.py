"""Music and audiobooks as a skill the decision model can pick: play, pause, resume, stop, next, volume, what is playing.

The skill only reads the words into a call of the ``media`` tool. Rights, privacy, rooms and what may leave the house stay
with that tool and its dispatch. The form acts only after the decision model picked it, and only on a whole request it can
read; anything else goes on as before, to the chat model.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from onmysayso_tools.media import BookOffer
from onmysayso_tools.form import Field, FieldType, Form, FormTurnCall, FormTurnOutcome, HandOn, Ready, parse_number_text
from onmysayso_tools.music_kinds import kind_asked, may_be_a_title
from onmysayso_tools.outcome import Failed, Untried
from onmysayso_tools.skill_spec import Skill, SkillLlm, SkillResult
from onmysayso_voice.speakerid.access import Cap

_LEAD = re.compile(
    r"^(?:(?:please|hey|hi|ok|okay|so|well|yes|yeah|alright|now|can you|could you|would you|will you|just|"
    r"i want you to|i'd like you to|i would like you to)\b[ ,]*)+", re.I)
_TAIL = re.compile(r"(?:[ ,]+(?:please|thanks|thank you))+$", re.I)
_CONTROL_TAIL = re.compile(r"(?:[ ,]+(?:please|thanks|thank you|now|for me|for us))+$", re.I)

# Places people name that may have no speaker: passed on as a room, so that the tool says so instead of searching for them.
_PLACES = ("bathroom", "bedroom", "kitchen", "living room", "lounge", "garage", "office", "den", "dining room", "basement",
           "garden", "patio", "hallway", "study", "attic", "nursery", "porch")

_MUSIC = r"(?:(?:the|this|that|my|our) )?(?:music|song|track|album|playlist|radio|playback|audio ?book)"
_THING = rf"(?: (?:it|{_MUSIC}))?"
_CONTROLS: tuple[tuple[re.Pattern[str], Mapping[str, str]], ...] = tuple(
    (re.compile(pattern), args) for pattern, args in (
        (rf"pause{_THING}|(?:hold|pause) on the music", {"action": "pause"}),
        (rf"stop{_THING}|stop playing{_THING}|turn off {_MUSIC}|turn {_MUSIC} off", {"action": "stop"}),
        (rf"(?:resume|unpause){_THING}|(?:continue|carry on with|keep playing) (?:it|{_MUSIC})|keep playing|"
         r"start (?:it|the music) (?:again|back up)", {"action": "resume"}),
        (r"next(?: (?:song|track|one))?(?: please)?|skip(?: (?:it|this|that|(?:this|the|that) (?:one|song|track)))?|"
         r"(?:play )?(?:the )?next (?:song|track)|(?:go to|skip to) the next (?:song|track|one)", {"action": "next"}),
        (r"previous(?: (?:song|track|one))?|(?:play )?(?:the )?(?:previous|last) (?:song|track)(?: again)?|"
         r"go back (?:a|one) (?:song|track)|(?:go )?back to the (?:previous|last) (?:song|track)", {"action": "previous"}),
        (r"(?:turn it|turn the volume|turn the music|volume) up|turn up (?:the )?(?:volume|music)|(?:a (?:bit|little) )?louder|"
         r"make it louder", {"action": "volume", "change": "up"}),
        (r"(?:turn it|turn the volume|turn the music|volume) down|turn down (?:the )?(?:volume|music)|"
         r"(?:a (?:bit|little) )?(?:quieter|softer)|make it (?:quieter|softer)", {"action": "volume", "change": "down"}),
        (r"what(?:'s| is) (?:this |the )?(?:song |track )?(?:playing|on the speaker)|what (?:song|track|music) is (?:this|playing)|"
         r"what(?:'s| is) this (?:song|track)|what(?:'s| is) this (?:song|track) called|who(?:'s| is) (?:singing|this by)",
         {"action": "now_playing"}),
    ))
_LEVEL = re.compile(r"(?:(?:set|turn|put) (?:the )?(?:music )?volume (?:to|at)|volume(?: to)?) (?P<level>[a-z0-9 -]+?)(?: percent| %|%)?")

_PLAY = re.compile(
    r"^(?P<verb>play|start playing|shuffle|listen to|i want to (?:hear|listen to)|i'd like to (?:hear|listen to)|let's hear)"
    r"(?: me| us)? (?P<what>.+)$", re.I)
_PUT_ON = re.compile(r"^put (?:on (?P<after>.+)|(?P<before>.+) on)$", re.I)
_BOOK_FIRST = re.compile(r"^(?:the |my |an? )?audio ?book(?: of| called)? (?P<title>.+)$", re.I)
# "The album X" says what kind of thing X is. A radio station, or a type word said after the name, is left to the chat model.
_TYPED = re.compile(r"^(?:the )?(?P<type>song|track|album|artist|playlist)(?: called)? (?P<name>.+)$", re.I)
_TYPE_LAST = re.compile(r"\b(?:radio|station|album|playlist)\b", re.I)
_BOOK_LAST = re.compile(r"^(?:the )?(?P<title>.+?) audio ?book$", re.I)

# What the words ask for is not in the words ("play it", "something else"), or needs what was said before.
_REFERRING = re.compile(
    r"(?:some )?more|(?:it|that|this|them|one|these|those|anything)|(?:that|this|the) (?:one|song|track|album|music|same|other(?: one)?)|"
    r"(?:the )?(?:first|second|third|last|next|previous|other) (?:one|song|track)|(?:something|another) .*|"
    r"(?:it|that|this) .*|(?:my|our) (?:song|audio ?book|book)", re.I)
# A second wish, a time, a manner or another kind of thing: the chat model can do more with these than one call.
_NOT_ONE_PLAY = re.compile(
    r"\b(?:and|then)\s+(?:also\s+)?(?:turn|set|switch|add|tell|remind|open|close|lock|unlock|stop|pause|resume|skip|dim|start|"
    r"cancel|what|announce|make|put|play|call|wake|read|send)\b|"
    r"\b(?:instead|again|only|just|nothing but|something like|similar to|louder|quieter|quietly|loudly|softly|volume)\b|"
    r"\b(?:on (?:repeat|loop|spotify|plex)|everywhere|in (?:all|every|both) \w+|upstairs|downstairs)\b|"
    r"\b(?:game|games|quiz|timer|alarm|reminder|list|recipe|news|weather|lights?|lamps?|fan|tv|television|"
    r"books?|ebook|e-book|chapters?|novel|story|stories|video|movie night)\b|"
    r"\b(?:for (?:\S+ )?(?:\S+ )?(?:seconds?|minutes?|hours?)|until|(?:at|in) \S+ (?:o'?clock|minutes?|hours?|[ap]\.?m\.?)|"
    r"when (?:i|we)|if (?:you|it|there)|tomorrow|later)\b|^(?:with|along|a round|dumb|dead|twenty questions)\b", re.I)


def _room_suffix(text: str, rooms: tuple[str, ...]) -> tuple[str, str]:
    """``(text without its room, room)``: a configured room or alias, a place that may lack a speaker, or "here"."""
    if m := re.search(r" (?:in here|(?:on|in|through) (?:this|my) (?:device|speaker|computer|laptop|phone|browser))$", text, re.I):
        return text[:m.start()], "here"
    names = sorted({*rooms, *_PLACES}, key=len, reverse=True)
    known = "|".join(re.escape(n) for n in names)
    if m := re.search(rf" (?:on|in|through) (?:the |my )?(?P<room>{known})(?: speakers?| sound ?bar)?$", text, re.I):
        return text[:m.start()], m["room"].lower()
    if m := re.search(r" (?:on|in|through) (?:the |my )?(?:(?P<room>\w+(?: \w+)?) (?:speakers?|sound ?bar)|(?P<screen>tv|television))$",
                      text, re.I):
        return text[:m.start()], (m["room"] or m["screen"]).lower()
    return text, ""


def _with_room(args: Mapping[str, Any], room: str) -> dict[str, Any]:
    return {**args, **({"room": room} if room else {})}


def _control(text: str, rooms: tuple[str, ...]) -> dict[str, Any] | None:
    said, room = _room_suffix(_CONTROL_TAIL.sub("", text).lower(), rooms)
    for pattern, args in _CONTROLS:
        if pattern.fullmatch(said):
            return _with_room(args, room)
    if m := _LEVEL.fullmatch(said):
        level = parse_number_text(m["level"])
        if level is not None and 0 <= level <= 100:
            return _with_room({"action": "volume", "level": int(level)}, room)
    return None


def _play(text: str, rooms: tuple[str, ...], audiobooks: bool) -> dict[str, Any] | None:
    text, room = _room_suffix(text, rooms)
    put = False
    if m := _PLAY.match(text):
        what = m["what"]
    elif m := _PUT_ON.match(text):
        what, put = m["after"] or m["before"], True
    else:
        return None
    what = re.sub(r" on shuffle$", "", what, flags=re.I)
    # "For me" and "here" may end a title ("Wait for Me"): dropped only after a kind of music, which has none.
    bare = re.sub(r"(?: (?:for me|for us|here|now))+$", "", what, flags=re.I)
    if bare != what:
        if not (kind_asked(bare, text) or re.fullmatch(r"(?:some |a )?(?:music|song)", bare, re.I)):
            return None
        what = bare
    kind = "music"
    if book := _BOOK_FIRST.match(what) or _BOOK_LAST.match(what):
        kind, what = "audiobook", book["title"]
        if not audiobooks or re.fullmatch(r"(?:an?|some|any|another)", what, re.I):
            return None
    if _REFERRING.fullmatch(what) or _NOT_ONE_PLAY.search(what) or re.search(r"\bfrom\b|\baudio ?books?\b", what, re.I):
        return None
    if re.fullmatch(r"(?:some |any |a )?(?:music|songs?|something|anything)", what, re.I):
        what = "music"  # the tool asks what they would like
    elif put and not (kind == "audiobook" or kind_asked(what, text) or re.search(r" music$", what, re.I)):
        return None  # "put the kettle on"
    args: dict[str, Any] = {"action": "play", "kind": kind, "query": what}
    if kind == "music" and not kind_asked(what, text):
        if typed := _TYPED.match(what):
            args |= {"query": typed["name"], "media_type": "track" if typed["type"].lower() == "song" else typed["type"].lower()}
        elif _TYPE_LAST.search(what):
            return None
    return _with_room(args, room)


def parse_media_request(text: str, *, rooms: tuple[str, ...] = (), audiobooks: bool = False) -> dict[str, Any] | None:
    """The ``media`` call for a whole request, or None when any of it is not understood."""
    said = " ".join(text.replace("\u2019", "'").split()).strip(" .!?")
    said = _TAIL.sub("", _LEAD.sub("", said)).strip(" ,.!?")
    if not said:
        return None
    return _control(said, rooms) or _play(said, rooms, audiobooks)


ALONE = "without_chat_model"  # ``skills.music``: answer these two without the chat model as well; off by default


def parse_music_settings(raw: Any) -> dict[str, bool]:
    if raw is None:
        return {ALONE: False}
    if not isinstance(raw, Mapping):
        raise ValueError("skills.music must be an object")
    if extra := set(raw) - {ALONE}:
        raise ValueError(f"unknown skills.music key(s): {sorted(extra)}")
    if not isinstance(value := raw.get(ALONE, False), bool):
        raise ValueError(f"skills.music.{ALONE} must be true or false")
    return {ALONE: value}


def _alone(settings: object) -> bool:
    return isinstance(settings, Mapping) and settings.get(ALONE) is True


def _song_without_artist(args: Mapping[str, Any], said: str) -> bool:
    """A title that may be a song, with nobody named: the chat model knows who is best known for it."""
    query = str(args.get("query") or "")
    if args["action"] != "play" or args.get("kind") != "music" or args.get("media_type") not in (None, "track"):
        return False
    if query == "music" or re.search(r"\bby\b", query, re.I):
        return False
    return not kind_asked(query, said) or may_be_a_title(query)


def _hands_back(result: SkillResult, settings: Mapping[str, Any]) -> bool:
    return isinstance(result.value, Untried) and result.value.nothing_by_name and not _alone(settings)


def _run_media_turn(call: FormTurnCall) -> FormTurnOutcome | None:
    # Code alone does not decide that words are about music ("play a game"): the decision model picks this skill first.
    if call.open_only or call.decision_client is None:
        return HandOn("waits_for_decision", mine=False)
    rooms = call.ctx.extra.get("media_rooms")
    if rooms is None:
        return HandOn("no_speakers_here", mine=False)
    args = parse_media_request(call.text, rooms=rooms, audiobooks=bool(call.ctx.extra.get("media_audiobooks")))
    # Not ``mine``: what follows is what would have followed had this skill not been picked.
    if args is None:
        return HandOn("not_a_plain_media_request", mine=False)
    if (call.ctx.extra.get("media_fills_artist") and not _alone(call.ctx.extra.get("skill_settings"))
            and _song_without_artist(args, call.text)):
        return HandOn("song_without_artist", mine=False)
    return Ready(args)


def _sentence(text: str) -> str:
    text = text.strip()
    return f"{text[:1].upper()}{text[1:]}" + ("" if text.endswith((".", "!", "?")) else ".")


def speak_media(result: SkillResult) -> str:
    """What the tool's result says aloud; its texts for the chat model are not read out."""
    out = result.value
    if isinstance(out, Failed):
        if out.said == Failed.said and out.startswith("error: could not "):
            return _sentence("Sorry, I " + out.removeprefix("error: ").removesuffix(" Tell the user that reason."))
        return _sentence(f"Sorry, {out.said}")
    if not isinstance(out, str):
        return "Sorry, that didn't work."
    if isinstance(out, BookOffer) and out.said:
        return _sentence(out.said)
    return _sentence(out.replace(" Ask the user which one, then call again with that kind.", " Which would you like?"))


MEDIA_FORM = Form(
    name="media",
    fields=(Field("action", FieldType.NAME, "What should I do with the music?"),),
    run_turn=_run_media_turn,
)

MEDIA_SKILL = Skill(
    name="music",
    description=("Everything about music, radio and audiobooks on the speakers: play, pause, resume, stop, skip, volume and "
                 "what is playing. Not ebooks read aloud, games, announcements, lights or timers."),
    examples=("play some jazz in the living room", "pause the music", "skip this song"),
    read_args=lambda _text: None,
    run=None,
    speak=speak_media,
    tool="media",
    cap=Cap.DEVICE_CONTROL,
    changes=True,
    egress=False,  # the tool itself decides, turn by turn, whether a search may leave the house
    egress_note="A music search goes to the music service only when the turn may use the web.",
    allow_private=False,
    allow_guest=True,
    allow_child=True,
    form=MEDIA_FORM,
    plain_result_looks=True,
    hands_back=_hands_back,
    llm=SkillLlm.SOMETIMES,
    decision_model=True,
)
