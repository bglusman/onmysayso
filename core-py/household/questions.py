"""Game of Questions, with room-scoped players, a local umpire and tennis scoring."""
from __future__ import annotations

import logging
import json
import math
import re
from copy import deepcopy
from random import Random, SystemRandom
from dataclasses import dataclass, field, replace
from time import monotonic
from threading import Lock
from typing import Any, Callable, Literal, Mapping

from onmysayso_tools.outcome import Failed, Malformed, Untried
from onmysayso_voice.transport.wake_gate import TranscriptWakeDetector, is_closer

Judge = Callable[..., str | None]  # judge(previous, reply, claim=None, ruling=None) -> verdict; ``ruling``: the fault being disputed
Opponent = Callable[[str], str | None]
_AI = "__librarian_opponent__"
# "fault", "fault: that was a statement", "challenge, off topic", "I call a fault"
_CHALLENGE = re.compile(r"^\s*(?:i\s+(?:call\s+)?(?:a\s+)?)?(?P<word>fault|challenge|objection)\b[\s:,.!-]*(?P<reason>.*)$", re.I)
_SHARED = "__shared_device_player_2__"
_NO_GAME = "No game is active. Say start the game of questions."
_WHO_IS_PLAYING = "Who is playing? Say one with SaySo, two on this phone, or two on separate devices."
_IDLE_S = 3600
_LOBBY_IDLE_S = 120
GROWN_UP_REPLY = "The Game of Questions is a grown-up game, so we can't play that one."
CHILD_PLAY_PROMPT = (
    "Games that work just by talking, for when they ask to play or ask what you can play. Offer two at a time, never "
    "push one unasked, and keep every turn short. Twenty questions: they think of an animal or thing and you guess, one "
    "yes-or-no question at a time. I spy, the other way round: you cannot see, so they spy something, give you a clue, "
    "and you guess. A story told together, one sentence each. Picnic memory: each turn repeats the list and adds one "
    "thing to bring. Would you rather, with two silly, kind choices. Rhymes: take turns finding a word that rhymes. "
    "Do not suggest the Game of Questions to children."
)
_SOLO_CHOICES = frozenset({
    "one", "one player", "one person", "one human", "solo",
    *(p.format(name) for name in ("sayso", "say so")
      for p in ("one with {}", "one human with {}", "play with {}", "just me and {}", "{} and me")),
})
_EXPLAIN_RULES = frozenset({
    "explain", "explain the rules", "please explain", "i don t know the rules",
    "we don t know the rules", "rules", "what are the rules", "how do we play",
    "how do you play", "can you explain the rules", "could you explain the rules",
    "would you explain the rules", "please explain the rules", "tell us the rules",
    "repeat the rules", "say the rules again",
})
_NOT_YET = frozenset({"not yet", "no not yet", "wait", "hold on", "one moment", "just a second"})
_NOT_READY = frozenset({"no", "nope", "nah", "no thanks", "not now", "maybe later", "never mind",
                        "not ready", "i m not ready", "we re not ready", "i am not ready", "we are not ready"})
GAME_DESCRIPTION = ("Game of Questions, inspired by Tom Stoppard’s Rosencrantz and Guildenstern Are Dead. "
                    "Players answer questions with related questions. SaySo can umpire or play. "
                    "Two humans can share one microphone by taking turns as Player 1 and Player 2. "
                    "Faults use tennis scoring.")
_RULES = ("Player 1 serves with any question. Answer each question with a related question. "
          "Statements, repetition within a tennis game, clear rhetorical assertions, hesitation and off topic replies "
          "are faults. A fault awards your opponent a tennis point. We play to two sets. Are you ready?")
_STOP_COMMANDS = {"stop", "stop game", "stop the game", "stop this game", "stop the game of questions",
                  "end game", "end the game", "end this game", "end the game of questions",
                  "quit", "quit game", "quit the game", "cancel game", "stop playing",
                  "break game", "sayso break", "say so break", "sayso stop", "say so stop",
                  "sayso stop game", "say so stop game",
                  "let s stop", "lets stop", "can we stop", "i want to stop", "i m done",
                  "i am done", "we re done", "we are done", "end the questions game",
                  "stop playing the game", "stop playing questions", "exit the game",
                  "give up", "i give up", "we give up", "i quit", "we quit"}
_GIVING_UP = {"give up", "i give up", "we give up", "i quit", "we quit"}  # asked ("I quit?"), they are moves
_ENOUGH = {"enough", "that s enough", "i ve had enough", "no more", "no more questions"}  # like "stop"
BareStop = Literal["pause", "end"]  # what "stop" or "that's all" does to a game being played (site setting ``questions_stop``)
Control = Literal["stop", "closer", "pause", "resume", "wake"]
_WAKE = TranscriptWakeDetector()  # the default wake phrases: a site's own ones are the voice agent's setting and do not reach here
_ASKED = re.compile(r"^\s*(?:(?:please|can you|could you|would you|can we|could we)\b[\s,]*)+", re.I)
_WANTED = re.compile(r"^(?:(?:(?:(?:i|we) )?(?:just )?(?:want|would like|d like) )?to|let s|lets|s) ")  # "I want to", also cut short
_POLITE_END = re.compile(r"(?: (?:please|now|thanks))+$")
_PAUSE = re.compile(r"(?:(?:ok|okay|alright|let s|lets) )*pause(?:(?: (?:the|this|our))?(?: questions)? game(?: of questions)?)?(?: (?:please|now|thanks))*")
_FRESH_PAUSE_S = 180.0  # for this long after a pause, with nothing else asked for, a bare "stop" or "continue" is the game's
_AFRESH = re.compile(r"\b(?:new|another|fresh|over|restart)\b", re.I)
_RESUME = re.compile(r"(?:(?:ok|okay|alright|yes|let s|lets) )*(?:continue|resume|keep going)"
                     r"(?: with)?(?:(?: (?:the|this|our))?(?: questions)? game(?: of questions)?)?(?: (?:please|now|thanks))*")
_QUESTION = re.compile(r"^(?:who|what|when|where|why|how|which|whose|whom|is|are|am|was|were|"
                       r"do|does|did|can|could|would|will|shall|should|may|might|have|has|had|"
                       r"must|isn.t|aren.t|don.t|doesn.t|didn.t|won.t|wouldn.t|can.t|couldn.t|"
                       r"shouldn.t|wasn.t|weren.t|haven.t|hasn.t|hadn.t)\b", re.I)


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


# "Would you like to play a game of questions?" is itself the first move of a solo game, so it is matched in code: asked as a
# question to the assistant, in any of the ways people say it (and speech-to-text mishears it, "a game with questions").
# Statements and commands ("let's play...", "play questions", "can you explain...") are not here: they get the guided start.
_GAME_NAME = r"(?:(?:the |a |some )?(?:game|round|match) (?:of |with |about |for )?)"
_ADJ = r"(?:(?:quick|little|short|fun|nice|friendly) )*"
_A = r"(?:(?:a|an|the|another|one|some) )?"
_GAME = rf"(?:{_A}{_ADJ}{_GAME_NAME}{{1,2}}questions?|{_A}{_ADJ}questions? (?:game|match))"  # says "game" or "round"
_GAME_OR_BARE = rf"(?:{_GAME}|questions)"  # after "play", plain "questions" is the game too
_JUST_PLAY = rf"(?:play {_GAME}|play questions)"
_PLAY = rf"(?:(?:play|try|start|have|do) {_GAME}|play questions)"
_PLAYING = rf"(?:(?:playing|trying|starting|having) {_GAME}|playing questions)"
_ASK_FULL = (  # names who is asked, so words may come before it in the same breath
    rf"(?:would|wouldn t) you (?:like|care|want|love|be willing|be up) (?:to {_PLAY}|for {_GAME})"
    rf"|would you (?:like|fancy) {_GAME}"
    rf"|would you be (?:up for|interested in|open to) (?:{_GAME}|{_PLAYING})"
    rf"|(?:do|don t|d) you (?:want to|wanna|care to) {_PLAY}"
    rf"|(?:do|don t|d) you (?:want|fancy|feel like|care for) (?:{_GAME}|{_PLAYING})"
    rf"|(?:shall|should) we {_JUST_PLAY}"
    rf"|(?:how|what) about (?:{_GAME}|{_PLAYING}|(?:we|you and i|you and me) {_PLAY})"
    rf"|(?:are you|you) up for (?:{_GAME}|{_PLAYING})"
    rf"|can you {_JUST_PLAY}"  # "can you start a game of questions" asks for the guided start
)
_ASK_SHORT = (  # the subject is dropped or comes first: only at the start of the sentence, or "I want to play" would match
    rf"(?:you )?(?:want to|wanna|care to) {_PLAY}|(?:you )?(?:fancy|care for|feel like) (?:{_GAME}|{_PLAYING})"
    rf"|(?:you )?want {_GAME}|up for (?:{_GAME}|{_PLAYING})"
)
_FILLER = (r"(?:(?:hey|hi|hello|say ?so|so|well|ok|okay|alright|right|now|um|uh|please|actually|anyway|then|and|but|yes|yeah|no"
           r"|today|tonight|again|instead|together|with me|with us|for a bit|for a while|thanks|thank you) )*")
# What may follow it. No "no", "actually" or "but": those take it back ("...of questions? Actually, no.").
_AFTER = (r"(?:(?:say ?so|please|now|right now|then|today|tonight|again|instead|together|with me|with us|for a bit|for a while"
          r"|thanks|thank you) )*")
_INVITE_FULL = re.compile(rf"(?P<before>.*?)\b(?:{_ASK_FULL}) {_AFTER}")
_INVITE_SHORT = re.compile(rf"{_FILLER}(?:{_ASK_SHORT}) {_AFTER}")
# Words before the invitation that make it something else: a report of it, a condition, or another question about it.
_NOT_ASKED = frozenset("ask asks asked asking say says said saying wrote writes written read reads quoted quotes repeat repeats repeated tell tells told phrase word words if when whenever whether "
                       "why what how who where which not never".split())


def invitation_in(text: str) -> str | None:
    """The sentence that invites the assistant to a game of questions, else None. It must be the last thing said; what
    came before it ("I'll do that later. Right now, ...") does not matter."""
    sentences = [part for part in re.split(r"(?<=[.!?])\s+", text.strip()) if _normalize(part)]
    while len(sentences) > 1 and re.fullmatch(_AFTER, _normalize(sentences[-1]) + " "):
        sentences.pop()  # "...a game of questions? Say-So?"
    if not sentences:
        return None
    said = re.sub(rf"^({_FILLER})tell me ", r"\1", _normalize(sentences[-1]) + " ")  # "Tell me, would you like to..."
    full = _INVITE_FULL.fullmatch(said)
    if (full is not None and not _NOT_ASKED & set(full["before"].split())) or _INVITE_SHORT.fullmatch(said):
        return sentences[-1]
    return None


def _unaddressed(text: str) -> str:
    """``text`` without the wake phrase before or after it: nothing is left of the wake phrase alone."""
    match = _WAKE.detect(text, b"")
    bare = text if match is None else match.command
    if match is None:
        bare = re.sub(r"^\s*(?:(?:hey|hi|um+|uh+)[\s,]+)*say ?so\b[\s,]*", "", bare, flags=re.I)
    return re.sub(r"[\s,]*\b(?:say ?so)\W*$", "", bare, flags=re.I)


def _plain(text: str) -> str:
    """The normalized words without the wake phrase and the politeness around them."""
    return _POLITE_END.sub("", _normalize(re.sub(r"^\s*please\b[\s,]*(?=\w)", "", _unaddressed(text), flags=re.I)))


def _asks(text: str) -> bool:
    return text.rstrip().endswith("?")


def is_stop(text: str) -> bool:
    if _asks(text) and _plain(text) in _GIVING_UP:
        return False  # "[Do you] give up?"
    if _normalize(text) in _STOP_COMMANDS:
        return True
    bare = _unaddressed(text)
    if _names_game(bare):  # "Would you quit?" is a fair question in the game, "Can you stop the game?" is not
        bare = _ASKED.sub("", bare)
    words = _plain(bare)
    if _asks(text) and not _names_game(text):
        return words in _STOP_COMMANDS  # "Want to quit?" is a fair question too
    return words in _STOP_COMMANDS or _WANTED.sub("", words) in _STOP_COMMANDS


# The client is deaf while a reply is spoken and just after it, so the first word is often lost: "[end] the game", "[give] up".
_STOP_TAILS = {" ".join(words[i:]) for words in (phrase.split() for phrase in _STOP_COMMANDS | _ENOUGH)
               for i in range(1, len(words))} - _STOP_COMMANDS - _ENOUGH


def stop_tail(text: str) -> Literal["stop", "ask"] | None:
    """What to do about the end of a stop phrase whose first words were lost. "stop": it can be little else, and a pause loses
    nothing. "ask": one loose word ("up"), or it was heard as a question ("The game?", "Give up?")."""
    words = _plain(text)
    if _asks(text):
        return "ask" if words in _STOP_TAILS | _ENOUGH | {"give up"} else None
    if words not in _STOP_TAILS:
        return None
    return "stop" if " " in words or words in ("game", "playing") else "ask"


_YES = re.compile(r"(?:yes|yeah|yep|yup|sure|ok|okay|i do|we do|please)(?: (?:please|i do|we do|i want to|stop|stop it|let s stop))*")
_NO = re.compile(r"(?:(?:no|nope|nah|not yet|not now|i don t|we don t|don t|no thanks|no thank you|don t stop|keep playing|let s keep playing"
                 r"|let s play|play on|go on|keep going|continue)(?: |$))+")

_YES_OR_NO = re.compile(r"(?:(?P<yes>yes|yeah|yep|yup|sure|ok|okay|alright)|no|nope|nah)\b ?")
_STOPPING = re.compile(r"\b(?:stop|stopping|quit|quitting|end|enough|done|finish|finished|pause|give up)\b")
_PLAYING_ON = re.compile(r"\b(?:keep|continue|carry on|go on|going|play|playing|resume)\b")
_NOT = re.compile(r"\b(?:not|never|(?:don|didn|doesn|isn|aren|wouldn|shouldn) ?t)\b")


def stop_answer(text: str) -> tuple[Control | None, str]:
    """What an answer to "Do you want to stop?" does, and what is left to act on when it is a command or a move of its own. What follows
    a yes or no counts for more than the word itself: "Okay, continue.", "No, enough."."""
    words = _plain(text)
    if _asks(text):
        return None, text
    said: Control | None = None
    while words not in _ENOUGH and (begins := _YES_OR_NO.match(words)) is not None:
        said, words = "stop" if begins["yes"] else "resume", words[begins.end():]
    if words in _ENOUGH or said is None and _YES.fullmatch(words):
        return "stop", ""
    if said is None:
        return ("resume", "") if _NO.fullmatch(words) else (None, text)
    if is_stop(words) or _APPEAL.fullmatch(words):
        return None, words  # "Yes, end the game.", "No, that was a question."
    wants: Control | None = "stop" if _STOPPING.search(words) else "resume" if _PLAYING_ON.search(words) else None
    if wants is not None and _NOT.search(words):
        wants = "resume" if wants == "stop" else "stop"
    return wants or said, ""


# What a player says against a ruling, whole or without its first word.
_APPEAL = re.compile(
    r"(?:(?:no|but|hey|wait|well|sorry|excuse me|i think|i thought) )*(?:"
    r"(?:(?:(?:that|this|it|mine) )?(?:was|is|s) )?(?:(?:definitely|clearly|totally|actually|really|just) )*a (?:(?:fair|valid|real|good|proper|perfectly good) )?question"
    r"|(?:i )?(?:did )?(?:ask|asked) (?:you )?a question|(?:i )?(?:was|m) asking(?: (?:you )?a question)?"
    r"|(?:(?:that|this|it) )?(?:wasn t|isn t|was not|is not)(?: (?:a fault|a statement|a repeat|hesitation|rhetoric|off topic|fair|right))?"
    r"|(?:that|this|it) (?:was|is|s) (?:wrong|on topic|related|not (?:right|fair|a fault|a statement|off topic))"
    r"|not (?:a fault|a statement|fair|off topic)|i disagree"
    r"|(?:(?:i|we) )?(?:(?:want to|would like to|d like to) )?(?:appeal|challenge)(?: (?:that|this|it|(?:the|that|this|your) (?:ruling|call|fault|decision)))?"
    r"|(?:the|that|this|your) (?:ruling|decision)"
    r")(?: (?:please|though))?")
_APPEALS_ASKED = re.compile(r"\b(?:that was|was an? (?:\w+ )?question|asked|appeal|challenge|objection)\b")  # an appeal also when it was heard with a question mark
_SCORE = ("game score", "what is the score", "what s the score", "is the score", "s the score", "the score", "score")
# One word that is a whole answer to a question, so a fault and no fragment; and words that start a sentence of their own.
_ANSWERS = frozenset("yes yeah yep yup no nope nah maybe perhaps probably sure never always ok okay".split())
_SUBJECT = re.compile(r"(?:i|you|he|she|it|we|they|this|that|there)\b")


def is_fragment(text: str, *, answering: bool) -> bool:
    """One or two words that are no attempt at a move: too little was heard to rule on. A whole answer ("No.", "I disagree.") or
    anything that may be a question ("Says who?") is an attempt. ``answering``: there is a question to say yes or no to."""
    words = re.findall(r"[a-z0-9]+(?:['’][a-z]+)*", text.lower())
    if not 1 <= len(words) <= 2 or "?" in text or any(_QUESTION.match(word) for word in words):
        return False
    if re.match(r"(?:um+|uh+|erm+|er+|hmm+)$", words[0]) or (len(words) == 2 and _SUBJECT.match(words[0])):
        return False
    return not (answering and (words[0] in _ANSWERS or words in (["not", "really"], ["of", "course"])))


def _names_game(text: str) -> bool:
    return not {"game", "questions"}.isdisjoint(_normalize(text).split())


def control_in(text: str) -> Control | None:
    """What ``text`` does to a game when it is one of the words that are never a move. "End the game" is not here."""
    said = _unaddressed(text)
    if not _normalize(said):
        return "wake" if _normalize(text) else None
    said = _ASKED.sub("", said)
    words = _normalize(said)
    if _plain(text) in _ENOUGH and not _asks(text):
        return "stop"
    if is_closer(said):
        return "closer" if "stop" not in words.split() or "listening" in words.split() else "stop"
    if is_stop(text) and "stop" in words.split():
        return "stop"  # "stop the game": it can be gone on with; "end the game", "quit" are not here
    if _PAUSE.fullmatch(words):
        return "pause"
    return "resume" if _RESUME.fullmatch(words) else None


def _means_to_join(normalized: str, text: str, game: _Game) -> bool:
    """Whether a newcomer's words are aimed at a game with a free seat. With a review pending this only decides whether
    they are told why they cannot join."""
    if normalized in ("yes", "yeah", "no", "no thanks", "i consent", "skip review", "got it", "we re good",
                      "we are good"):
        return True
    if {"agree", "here", "join", "game", "rules", "explain", "know", "ready", "play"} & set(normalized.split()):
        return True
    # Once play has started, the second player joins with a move, which is a question.
    return not game.review_requested and game.phase == "playing" and bool(
        text.strip().endswith("?") or _QUESTION.match(text.strip()))


# Requests to begin that ``RoomQuestions.command`` reads itself, as normalized.
_BY_CODE_START = ("start the game of questions", "let s play the game of questions", "lets play the game of questions",
          "play the game of questions", "start game of questions", "play questions",
          "start the question game", "let s play questions", "lets play questions",
          "let s play a game of questions", "lets play a game of questions", "can we play a game of questions",
          "can we play the game of questions", "game of questions")
_BY_CODE_SOLO = ("play the question game with me", "play the game of questions with me", "start a solo game of questions")
_BY_CODE_PAIR = ("play the game of questions with two people on this device",
          "play a game of questions with two people on this device",
          "play the game of questions with two people on this phone",
          "play a game of questions with two people on this phone",
          "start a two player game of questions on this device",
          "start a two player game of questions on this phone",
          "play questions with two people on this device",
          "play questions with two people on this phone")
_BY_CODE_PAIR_NOW = ("start a two player game of questions on this device now",
                 "start a two player game of questions on this phone now",
                 "play the game of questions with two people on this phone now",
                 "play the game of questions with two people on this device now")
_BY_CODE_NOW = ("start the game of questions now", "just play the game of questions", "skip the rules and play",
          "start directly", "skip the rules", "let s just play", "lets just play")


def is_invitation(text: str) -> bool:
    """Recognize a direct invitation that serves as the first solo question."""
    return invitation_in(text) is not None


def is_game_ask(text: str) -> bool:
    named = re.search(r"\b(?:game of questions|(?<!twenty[ -])(?<!20[ -])questions? game|play questions)\b", text, re.I)
    return bool(named) or is_invitation(text)


# The assistant's first reply to an invitation. Fixed lines, not the model: this reply is the whole joke, so it has to be a
# good related question every time, at once, with no slip, no rules talk and no ruling. Each works for any wording above.
FIRST_REPLIES: tuple[str, ...] = (
    "What makes you think I'd want to?", "Haven't we already started?", "Is that your opening move?", "Why do you ask?",
    "What would I get if I won?", "Do you really think you could beat me?", "Are you sure you could keep up?",
    "What if I said no?", "Who put you up to this?", "When have I ever refused?", "Would you like me to?",
    "Do I seem like the type?", "What's in it for me?", "Do you always open so politely?", "Are you feeling lucky?",
    "Would that be fair on you?",
)


def is_clear_question(text: str) -> bool:
    """Identify spoken question forms even when transcription omits punctuation."""
    clean = text.strip()
    if re.search(r"[?!.]\s*\S", clean) or clean.count("?") > 1:
        return False
    words = _normalize(clean)
    if len(words.split()) < 3:
        return False
    if re.match(r"^(?:do|does|did) (?:it|this|that|the|a|an|your|my)\b|^have (?:a|an|the|your|my)\b", words):
        return False
    return bool(
        re.match(r"^(?:who|what|when|where|why|how|which|whose|whom) "
                 r"(?:am|is|are|was|were|do|does|did|can|could|would|will|should|may|might|have|has|had|"
                 r"would|might|makes|made|happened|caused)\b", words)
        or re.match(r"^(?:am|is|are|was|were|do|does|did|can|could|would|will|should|have|has|had) "
                    r"(?:i|you|he|she|it|we|they|the|a|an|this|that|there|your|my)\b", words)
    )


def _shared_start(normalized: str) -> bool:
    """Recognize an explicit request for two humans sharing one microphone."""
    if not re.match(r"^(?:please |can we |could we |let s |lets |i want to |we want to )?"
                    r"(?:start|restart|play|begin)\b", normalized):
        return False
    if not re.search(r"\b(?:game of questions|questions game|question game|play questions)\b", normalized):
        return False
    people = re.search(r"\b(?:(?:two|2|both) (?:people|players|humans)|both of us|two of us)\b", normalized)
    device = re.search(r"\b(?:this|one|same|single|a) (?:phone|device|microphone|mic)\b", normalized)
    return bool(people and device)


def _fault(text: str, used: set[str]) -> str | None:
    clean = text.strip()
    normalized = _normalize(clean)
    if not normalized:
        return "silence"
    if re.match(r"^(?:um+|uh+|erm+|er+|hmm+)\b", clean, re.I):
        return "hesitation"
    if normalized in used:
        return "repetition"
    if len(re.findall(r"\?+", clean)) > 1:
        return "more than one question"
    # Speech recognition often omits question marks and adds punctuation. Let the
    # umpire decide whether an ambiguous utterance is a question.
    return None


def parse_generated_question(raw: str) -> str | None:
    """Accept a JSON question or a single plain question from a local player model."""
    clean = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        value = json.loads(clean)
        question = value.get("question") if isinstance(value, dict) else None
    except ValueError:
        match = re.search(r'"question"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)"', clean)
        try:
            question = json.loads('"' + match.group(1) + '"') if match else None
        except ValueError:
            question = None
        if not isinstance(question, str) or not question.endswith("?"):
            partial = re.search(r'"question"\s*:\s*"([^?"\n]{1,499}\?)', clean)
            question = partial.group(1) if partial else (clean if not clean.startswith("{") else None)
    if not isinstance(question, str):
        return None
    question = question.strip()
    if question.count("?") == 1 and question.partition("?")[2].strip(' .!"\'”') == "":
        question = question.partition("?")[0] + "?"
    if len(question) > 500 or question.count("?") != 1 or not question.endswith("?"):
        return None
    return question



def ai_question(previous: str, generate: Opponent, wait: Callable[[float], None], *,
                rng: Random | None = None) -> str | None:
    """Give the AI a variable pause and occasional playable mistakes."""
    rng = rng or SystemRandom()
    wait(rng.uniform(0.35, 1.5))
    if rng.random() < 0.20:
        slip = rng.choice(("repeat", "statement", "hesitation", "nonsequitur"))
        if slip == "repeat":
            return previous
        if slip == "statement":
            return "I haven't the faintest idea."
        if slip == "hesitation":
            return "Um, what do you think?"
        return "How many legs does a chair have?"
    return generate(previous)


@dataclass
class TennisScore:
    """Two-player best-of-three sets, with a seven-point tiebreak at six-all."""
    points: list[int] = field(default_factory=lambda: [0, 0])
    games: list[int] = field(default_factory=lambda: [0, 0])
    sets: list[int] = field(default_factory=lambda: [0, 0])
    set_scores: list[tuple[int, int]] = field(default_factory=list)
    server: int = 0
    tiebreak_server: int | None = None

    @property
    def tiebreak(self) -> bool:
        return self.tiebreak_server is not None

    @property
    def finished(self) -> bool:
        return max(self.sets) >= 2

    def point(self, winner: int) -> str:
        if self.finished:
            raise ValueError("Match already finished")
        loser = 1 - winner
        self.points[winner] += 1
        first_server = self.tiebreak_server
        target = 7 if first_server is not None else 4
        if self.points[winner] < target or self.points[winner] - self.points[loser] < 2:
            if first_server is not None:
                total = sum(self.points)
                self.server = first_server if total % 4 in (0, 3) else 1 - first_server
            return "point"
        was_tiebreak = first_server is not None
        self.games[winner] += 1
        self.points = [0, 0]
        self.server = 1 - (first_server if first_server is not None else self.server)
        self.tiebreak_server = None
        if was_tiebreak or (self.games[winner] >= 6 and self.games[winner] - self.games[loser] >= 2):
            self.set_scores.append((self.games[0], self.games[1]))
            self.sets[winner] += 1
            self.games = [0, 0]
            return "match" if self.finished else "set"
        if self.games == [6, 6]:
            self.tiebreak_server = self.server
        return "game"

    def points_text(self, names: list[str]) -> str:
        a, b = self.points
        if self.tiebreak:
            return f"Tiebreak {names[0]} {a}, {names[1]} {b}"
        if min(a, b) >= 3:
            if a == b:
                return "Deuce"
            return f"Advantage {names[0 if a > b else 1]}"
        labels = ("love", "fifteen", "thirty", "forty")
        return f"{labels[a]} to {labels[b]}"

    def describe(self, names: list[str]) -> str:
        points = self.points_text(names)
        if not self.tiebreak and min(self.points) < 3:
            a, b = points.split(" to ")
            points = f"{names[0]} {a}, {names[1]} {b}"
        last = f" Last set {self.set_scores[-1][0]} to {self.set_scores[-1][1]}." if self.set_scores else ""
        return (f"{points}. Games {self.games[0]} to {self.games[1]}. "
                f"Sets {self.sets[0]} to {self.sets[1]}.{last}")


@dataclass(frozen=True)
class _Ruling:
    """The last fault against a person, with the game as it was before it: what a challenge can bring back."""
    player: str
    previous: str
    said: str  # what was heard; empty: nothing was, in time
    fault: str
    score: TennisScore
    used: set[str]
    recent_moves: list[dict]
    exchanges: int  # how many were kept for the review before this one


# What the umpire answers, and the fault it means. "repetition" is not here: exact repeats are found in code.
_FAULTS = {"statement": "a statement", "non sequitur": "a non sequitur", "hesitation": "hesitation", "rhetoric": "rhetoric"}
# Why a fault stands, said after a challenge.
_REASONS = {"a statement": "It did not ask anything.", "a non sequitur": "It did not follow from the question before it.",
            "hesitation": "It started with a filler word.", "rhetoric": "It could not be answered.",
            "repetition": "It was already asked in this game.", "more than one question": "It was more than one question.",
            "silence": "I heard no words."}


@dataclass
class _Game:
    players: list[str]
    touched: float
    turn: str
    solo: bool
    phase: str
    previous: str = ""
    used: set[str] = field(default_factory=set)
    ready: set[str] = field(default_factory=set)
    score: TennisScore = field(default_factory=TennisScore)
    revision: int = 0
    review_requested: bool = False
    consent: set[str] = field(default_factory=set)
    exchanges: list[dict] = field(default_factory=list)
    review_sent: bool = False
    shared_account: str | None = None
    shared_ready: int = 0
    direct_requested: bool = False
    recent_moves: list[dict] = field(default_factory=list)
    announcement_made: bool = False
    local_only: bool = False  # a move was made with private content in context: no hosted judge, no cloud review
    paused: bool = False  # kept as it is: no moves, no countdown, and other requests are ordinary turns
    aside: bool = False  # something else was asked for while paused: a bare "stop" may be about that
    stop_asked: bool = False  # "Do you want to stop?" was the last thing said to the players
    fragments: int = 0  # in a row
    ruling: _Ruling | None = None  # open to challenge until a person makes the next move
    rules_read: bool = False  # _RULES has been read and ended with "Are you ready?"

    @property
    def in_play(self) -> bool:
        return self.phase == "playing" and not self.paused and not self.score.finished

    def names(self) -> list[str]:
        return ["SaySo" if p == _AI else f"Player {i + 1}" for i, p in enumerate(self.players)] + (
            ["opponent"] if len(self.players) == 1 else [])

    def label(self, player: str) -> str:
        return self.names()[self.players.index(player)]

    def opening(self) -> str:
        return f"{self.label(self.turn)}, serve with a question."

    def next_up(self) -> str:
        """Whose turn it is, after a ruling. Nothing for the assistant: its question follows."""
        if self.turn not in self.players or self.turn == _AI:
            return ""
        what = "turn" if self.previous else "serve"
        return f"Your {what}." if self.solo else f"{self.label(self.turn)}, your {what}."

    def call(self, outcome: str, winner: int) -> str:
        """The score after a point, as short as it can be: nobody is heard while it is read out. Who leads is always named,
        and games and sets only when one was just won."""
        def name(i: int) -> str:
            return "you" if self.solo and self.players[i] != _AI else self.names()[i]

        def standing(pair: list[int], each: str = "", unit: str = "") -> str:
            low, high = sorted(pair)
            units = f" {unit}{'s' if high != 1 else ''}" if unit else ""
            if low == high:
                return f"{high}{units} all."
            leader = name(pair.index(high))
            return f"{'You lead' if leader == 'you' else leader + ' leads'}{each}, {high}{units} to {low}."

        score = self.score
        if outcome == "game":
            return f"Game to {name(winner)}. {standing(score.games, unit='game')}" + (" Tiebreak." if score.tiebreak else "")
        if outcome in ("set", "match"):
            low, high = sorted(score.set_scores[-1])
            won = f"Set to {name(winner)}, {high} to {low}. "
            if outcome == "set":
                return won + standing(score.sets, unit="set")
            who = name(winner)
            return won + f"{'You win' if who == 'you' else who + ' wins'} the match, {max(score.sets)} sets to {min(score.sets)}."
        if score.tiebreak:
            return standing(score.points, each=" the tiebreak")
        low, high = sorted(score.points)
        if low >= 3:
            who = name(score.points.index(high))
            return "Deuce." if low == high else "Your advantage." if who == "you" else f"Advantage {who}."
        words = ("love", "fifteen", "thirty", "forty")
        if low == high:
            return f"{words[low].capitalize()} all."
        who = name(score.points.index(high))
        return f"{'You lead' if who == 'you' else who + ' leads'}, {words[high]} {words[low]}."

    def remember(self, player: str, previous: str, said: str, fault: str) -> None:
        """Keep the game as it is just before a fault against a person."""
        if player != _AI:
            self.ruling = _Ruling(player, previous, said, fault, deepcopy(self.score), set(self.used), list(self.recent_moves),
                                  len(self.exchanges))

    def where(self, *, quote: bool = True) -> str:
        if self.turn not in self.players:
            return "Back to the game. Waiting for the other player."
        if not self.previous:
            return f"Back to the game. {self.opening()}"
        return f"Back to the game. {self.label(self.turn)}, " + (
            f"the question was: {self.previous}" if quote else "answer the last question.")


class Questions:
    """Bounded, ephemeral state shared by authenticated players in one gateway room."""

    def __init__(self, clock: Callable[[], float] = monotonic,
                 review_sink: Callable[[list[dict]], None] | None = None,
                 hesitation_s: float = 8.0, bare_stop: BareStop = "pause") -> None:
        if not math.isfinite(hesitation_s) or hesitation_s <= 0:
            raise ValueError("hesitation_s must be positive and finite")
        self._clock = clock
        self._review_sink = review_sink
        self.hesitation_s = hesitation_s
        self._bare_stop = bare_stop
        self._games: dict[tuple[str, str], _Game] = {}
        self._first_replies: list[str] = []  # a shuffled pass over FIRST_REPLIES, so one is not repeated until all were used
        self._lock = Lock()

    def _hesitation_notice(self) -> str:
        seconds = f"{self.hesitation_s:g}"
        unit = "second" if self.hesitation_s == 1 else "seconds"
        return f"You have {seconds} {unit} to start speaking on your turn before hesitation is called."

    def _starting(self, game: _Game) -> str:
        game.announcement_made = True
        return self._hesitation_notice() + " " + game.opening()

    @staticmethod
    def _idle_limit(game: _Game) -> float:
        return _IDLE_S if game.phase == "playing" else _LOBBY_IDLE_S

    def _get(self, key: tuple[str, str]) -> _Game | None:
        game = self._games.get(key)
        if game is not None and self._clock() - game.touched > self._idle_limit(game):
            del self._games[key]
            return None
        return game

    def rules_read(self, key: tuple[str, str]) -> bool:
        with self._lock:
            game = self._get(key)
            return game is not None and game.phase == "lobby" and not game.paused and not game.score.finished and game.rules_read

    def exists(self, key: tuple[str, str]) -> bool:
        with self._lock:
            return self._get(key) is not None

    def end_for_disconnect(self, key: tuple[str, str], accounts: set[str]) -> None:
        """End a room game when a participating voice connection closes."""
        exchanges = None
        with self._lock:
            game = self._get(key)
            if game is not None and any(account in game.players for account in accounts):
                exchanges = self._take_review(game)
                del self._games[key]
        self._send_review(exchanges)

    def steer(self, key: tuple[str, str], player: str, what: Control, *, named: bool = False,
              hosted: bool = False) -> str | None:
        """Pause, resume or end the game on one of the words that are never a move. None: they are not about this game.
        ``named``: the game itself was mentioned ("continue the game"). ``hosted``: a cloud model may read the reply, now
        or in the history, so it repeats no question that was private or may be another person's."""
        with self._lock:
            game = self._get(key)
            if game is None or game.score.finished:
                return None
            mine = player in game.players
            if mine:
                game.stop_asked = False
            quote = not hosted or (game.solo and not game.local_only)
            if game.paused:
                if not mine or what not in ("stop", "resume"):
                    return None  # an ordinary turn
                if not named and (game.aside or self._clock() - game.touched > _FRESH_PAUSE_S):
                    return None  # it may be about something else: the model, told of the pause, decides or asks
                if what == "stop" and self._bare_stop == "pause":  # stopping never loses a game
                    return "The game is paused. Say end the game to finish it."
                if what == "resume":
                    if game.turn == _AI:  # its question was never asked
                        game.turn, game.previous = next(p for p in game.players if p != _AI), ""
                    game.paused, game.touched = False, self._clock()
                    game.revision += 1
                    return game.where(quote=quote)
            elif game.phase != "playing":
                if what not in ("stop", "closer"):
                    return None
            elif what == "wake":
                return "Yes?"
            elif what == "resume":
                return game.where(quote=quote) if mine else None
            elif what == "pause" or self._bare_stop == "pause":
                if not mine:
                    return Failed("Only a player can pause this game.", "only a player can pause this game")
                return self._pause(game)
        return self.control(key, player, "stop")

    def _pause(self, game: _Game) -> str:
        game.paused, game.aside, game.stop_asked, game.fragments, game.touched = True, False, False, 0, self._clock()
        game.revision += 1  # a move being judged does not count
        return "Paused."

    def takes_part(self, key: tuple[str, str], player: str) -> bool:
        """``player`` has a seat in a game that is being played."""
        with self._lock:
            game = self._get(key)
            return game is not None and game.in_play and player in game.players

    def stop_asked(self, key: tuple[str, str], player: str, *, answered: bool = False) -> bool:
        """Whether ``player`` was just asked "Do you want to stop?". ``answered``: whatever they said, it is asked no more."""
        with self._lock:
            game = self._get(key)
            if game is None or not game.in_play or player not in game.players:
                return False
            asked = game.stop_asked
            if answered and asked:
                game.stop_asked, game.fragments = False, 0
            return asked

    def ask_stop(self, key: tuple[str, str]) -> str:
        with self._lock:
            game = self._get(key)
            if game is None or not game.in_play:
                return ""
            game.stop_asked, game.touched = True, self._clock()
            return "Do you want to stop?"

    def fragment(self, key: tuple[str, str], player: str, text: str) -> str | None:
        """Too little was heard to be a move: it costs nothing, and the second in a row gets an offer to stop."""
        with self._lock:
            game = self._get(key)
            if game is None or not game.in_play or not is_fragment(text, answering=bool(game.previous)):
                return None
            if player in game.players:
                if game.shared_account != player and game.turn not in (player, "*"):
                    return None  # not their turn: they are told so
            elif game.solo or len(game.players) >= 2:
                return None
            game.fragments += 1
            game.touched = self._clock()
            game.stop_asked = game.fragments > 1
            heard = text.strip().rstrip(".,!;:")
            return f'I only caught "{heard}". ' + ("Do you want to stop?" if game.stop_asked else "Go again.")

    def aside(self, key: tuple[str, str]) -> None:
        """Something else was asked for in the room while the game is paused."""
        with self._lock:
            game = self._get(key)
            if game is not None and game.paused:
                game.aside = True

    def paused_note(self, key: tuple[str, str], player: str) -> str:
        """What the model is told about ``player``'s paused game, or nothing."""
        with self._lock:
            game = self._get(key)
            if game is None or not game.paused or player not in game.players:
                return ""
            minutes = int((self._clock() - game.touched) // 60)
        when = "less than a minute" if minutes < 1 else "a minute" if minutes == 1 else f"{minutes} minutes"
        return (f"A game of questions was paused {when} ago. \"Stop\", \"continue\" or \"resume\" may be about the game or about "
                "something started since, such as music. If the conversation does not make clear which, ask which one in one "
                "short question and do nothing yet. To go on with the game, call questions_game with resume. It is paused already, "
                "so call it with stop only when they ask to end the game.")

    def paused(self, key: tuple[str, str]) -> bool:
        with self._lock:
            game = self._get(key)
            return game is not None and game.paused

    def control(self, key: tuple[str, str], player: str, action: str, *, solo: bool = False,
                direct: bool = False, review: bool = False, shared: bool = False,
                replace_existing: bool = False, local_only: bool = False) -> str:
        if not all(key) or not player:
            return Failed("A verified room and player are required.", "I don't know who is playing, or where")
        if action == "stop":
            with self._lock:
                game = self._get(key)
                if game is None:
                    return Untried(_NO_GAME, "no game was running")
                if player not in game.players:
                    return Failed("Only a player can stop this game.", "only a player can stop this game")
                exchanges = self._take_review(game)
                del self._games[key]
            self._send_review(exchanges)
            return "Game stopped."
        with self._lock:
            now = self._clock()
            for expired in [k for k, g in self._games.items() if now - g.touched > self._idle_limit(g)]:
                del self._games[expired]
            game = self._get(key)
            if action == "start":
                if game is not None and not game.score.finished:
                    if game.paused or (not (shared or solo or replace_existing)) or player not in game.players:
                        if game.paused and player not in game.players:
                            return "Someone else's game is paused here. A player has to stop it first."
                        return ("The game is paused. Say continue the game, or end the game." if game.paused
                                else "The game is already active. What would you like to do?")
                if len(self._games) >= 128 and key not in self._games:
                    del self._games[min(self._games, key=lambda k: self._games[k].touched)]
                players = [player, _AI] if solo else [player, _SHARED] if shared else [player]
                if review and self._review_sink is None:
                    return "Cloud review is unavailable on this instance."
                phase = "consent" if review else "presence_direct" if shared and direct else "presence" if shared \
                    else "playing" if solo and direct else "lobby" if solo else "setup"
                self._games[key] = _Game(players, now, player, solo, phase, review_requested=review,
                                         shared_account=player if shared else None, direct_requested=direct,
                                         local_only=local_only)
                if review:
                    return ("May the first few game exchanges be sent to a cloud model for review after play? "
                            "Each player can say I agree or no.")
                if shared:
                    return "Player 2, please say I'm here to join the game."
                if not solo:
                    return _WHO_IS_PLAYING
                if direct:
                    return self._starting(self._games[key])
                return ("Do you know the rules, or should I explain?" if solo
                        else "Do both players know the rules, or should I explain?" if shared
                        else "Does everyone know the rules, or should I explain?")
            if game is None:
                return _NO_GAME
            if action == "status":
                return f"{', '.join(game.names())}. {game.score.describe(game.names())}"
            return "Unknown game action."

    def active(self, key: tuple[str, str]) -> bool:
        """A game is under way and what is said may be meant for it. A paused one is not."""
        with self._lock:
            game = self._get(key)
            return game is not None and not game.score.finished and not game.paused

    def phase(self, key: tuple[str, str]) -> str | None:
        with self._lock:
            game = self._get(key)
            return game.phase if game is not None and not game.score.finished else None

    def timeout(self, key: tuple[str, str], reporter: str) -> str:
        """Score silence only for a playing game with a human due to speak."""
        exchanges = None
        with self._lock:
            game = self._get(key)
            if (game is None or not game.in_play or len(game.players) < 2
                    or reporter not in game.players or game.turn not in game.players
                    or game.turn == _AI):
                return ""
            if game.stop_asked:
                return self._pause(game)  # silence after "Do you want to stop?" is no hesitation: a "yes" may have been lost
            player = game.turn
            previous = game.previous
            game.remember(player, previous, "", "hesitation")
            game.fragments = 0
            games_before = sum(game.score.games) + sum(sum(pair) for pair in game.score.set_scores)
            result = self._award(game, player, "hesitation")
            # A timeout has no opponent generator attached. Give the human the next serve.
            if game.solo and not game.score.finished and game.turn == _AI:
                game.turn = next(p for p in game.players if p != _AI)
            if not game.score.finished and game.turn in game.players:
                result += " " + game.next_up()
            games_after = sum(game.score.games) + sum(sum(pair) for pair in game.score.set_scores)
            if games_after > games_before:
                game.recent_moves.clear()
            else:
                game.recent_moves.append({"previous": previous[:180], "reply": "", "fault": "hesitation"})
                del game.recent_moves[:-8]
            exchanges = self._take_review(game) if game.score.finished else None
            game.revision += 1
            game.touched = self._clock()
        self._send_review(exchanges)
        return result

    def in_play(self, key: tuple[str, str]) -> bool:
        with self._lock:
            game = self._get(key)
            return game is not None and game.in_play

    def keep_local(self, key: tuple[str, str], player: str) -> tuple[str, bool]:
        """Keep every move of ``player``'s game in the house from now on. If that withdrew a cloud review, what to say
        about it, and whether the question about the review was still open (what to say then ends with the next one)."""
        with self._lock:
            game = self._get(key)
            if game is None or player not in game.players:
                return "", False
            game.local_only = True
            withdrawn = game.review_requested and not game.review_sent
            mode_chosen = game.solo or len(game.players) == 2 or bool(game.consent)  # consent is asked again after it
            game.review_requested = False
            game.consent.clear()
            game.exchanges.clear()
            notice = "Cloud review is off for this game."
            asked = withdrawn and game.phase == "consent"
            if asked:
                game.phase = "lobby" if mode_chosen else "setup"
                notice += (" Do you know the rules, or should I explain?" if game.solo
                           else " Does everyone know the rules, or should I explain?" if mode_chosen
                           else " " + _WHO_IS_PLAYING)
            return (notice, asked) if withdrawn else ("", False)

    def hosted_judge_facts(self, key: tuple[str, str]) -> dict | None:
        """``judge_facts`` for a judge outside the house, or None if this game may not leave it. One lock for the check
        and the facts, so a move made with private context cannot slip in between."""
        with self._lock:
            game = self._get(key)
            return self._facts(game) if game is not None and game.solo and not game.local_only else None

    def judge_facts(self, key: tuple[str, str]) -> dict:
        """Ephemeral, bounded context for one umpire decision; no identity or raw audio."""
        with self._lock:
            game = self._get(key)
            return self._facts(game) if game is not None else {}

    @staticmethod
    def _facts(game: _Game) -> dict:
        return {
            "game_questions": sorted(game.used),
            # The account id never leaves: this may go to a hosted umpire.
            "recent_moves": [{k: v for k, v in move.items() if k != "player"} for move in game.recent_moves[-8:]],
            "score": {"points": list(game.score.points), "games": list(game.score.games), "sets": list(game.score.sets)},
            "hesitation_evidence": None,
        }

    def may_invite(self, key: tuple[str, str], player: str) -> bool:
        """An invitation starts a game unless one is being played (there it is just a question) or another person has
        joined the one being set up. A guided start left half way must not swallow it."""
        with self._lock:
            return self._may_invite(self._get(key), player)

    @staticmethod
    def _may_invite(game: _Game | None, player: str) -> bool:
        return (game is None or game.score.finished
                or ((game.phase != "playing" or game.paused) and all(p in (player, _AI, _SHARED) for p in game.players)))

    def invitation(self, key: tuple[str, str], player: str, text: str, guard: Callable[[], None],
                   *, local_only: bool = False) -> str:
        """The invitation itself is the first question of a solo rally: answer it with a question and nothing else."""
        guard()
        if not all(key) or not player:
            return "A verified room and player are required."
        asked = invitation_in(text) or text
        with self._lock:  # one lock for the check and the start: a game begun meanwhile by someone else is not replaced
            if not self._may_invite(self._get(key), player):
                return "The game is already active. What would you like to do?"
            if len(self._games) >= 128 and key not in self._games:
                del self._games[min(self._games, key=lambda k: self._games[k].touched)]
            game = self._games[key] = _Game([player, _AI], self._clock(), player, True, "playing", direct_requested=True,
                                            local_only=local_only)
            if not self._first_replies:
                self._first_replies = SystemRandom().sample(FIRST_REPLIES, len(FIRST_REPLIES))
            question = self._first_replies.pop()
            game.previous, game.used, game.turn = question, {_normalize(asked), _normalize(question)}, player
            game.recent_moves = [{"previous": asked[:180], "reply": question, "fault": None, "player": _AI}]
            game.announcement_made = True  # the hesitation notice would give the joke away, now or on a later turn
        return question

    def skip_lobby(self, key: tuple[str, str], player: str, normalized: str) -> bool:
        if normalized not in ("start now", "start directly", "skip the rules", "let s just play", "lets just play",
                              "start the game of questions now", "just play the game of questions"):
            return False
        with self._lock:
            game = self._get(key)
            if game is None or game.phase != "lobby" or player not in game.players:
                return False
            game.phase, game.turn, game.touched = "playing", game.players[0], self._clock()
            game.revision += 1
            return True

    def lobby(self, key: tuple[str, str], player: str, text: str) -> str | None:
        """Return a lobby reply, or start play and let a question through as the first move."""
        normalized = _normalize(text)
        with self._lock:
            game = self._get(key)
            if game is None or game.phase == "playing":
                return None
            if game.phase == "setup":
                if player != game.players[0]:
                    return "Player 1 is choosing the game mode."
                if normalized in _SOLO_CHOICES:
                    game.players, game.solo = [player, _AI], True
                    game.phase = "playing" if game.direct_requested else "lobby"
                    game.touched = self._clock()
                    game.revision += 1
                    return self._starting(game) if game.phase == "playing" else "Do you know the rules, or should I explain?"
                if normalized in ("two on this phone", "two people on this phone", "two players on this phone",
                                  "two on one phone", "two on this device", "two on one device",
                                  "two people one device", "two players one device") or (
                    re.search(r"\b(?:two|2|both) (?:people|players|humans)\b", normalized)
                    and re.search(r"\b(?:this|one|same|single) (?:phone|device|microphone|mic)\b", normalized)
                ):
                    game.players, game.shared_account = [player, _SHARED], player
                    was_review = game.review_requested
                    if game.review_requested:
                        game.review_requested = False
                        game.consent.clear()
                    game.phase = "presence_direct" if game.direct_requested else "presence"
                    game.touched = self._clock()
                    game.revision += 1
                    return ("Cloud review skipped for a shared phone. " if was_review else "") + \
                        "Player 2, please say I'm here to join the game."
                if normalized in ("two on separate devices", "two separate devices", "two matrix accounts",
                                  "two on different devices", "two devices"):
                    game.phase = "consent" if game.review_requested else "playing" if game.direct_requested else "lobby"
                    game.touched = self._clock()
                    game.revision += 1
                    return ("Does the other player agree to a cloud model reviewing the exchanges?" if game.phase == "consent"
                            else self._starting(game) if game.phase == "playing"
                            else "Does everyone know the rules, or should I explain?")
                return "Say one with SaySo, two on this phone, or two on separate devices."
            if player not in game.players:
                if game.solo or len(game.players) >= 2:
                    return "This game already has two players."
                game.players.append(player)
            if game.phase in ("presence", "presence_direct"):
                acknowledged = normalized in ("here", "player two here", "player 2 here", "i am player two",
                                              "i m player two", "ready player two", "player two ready",
                                              "ready player 2", "player 2 ready") or bool(re.match(
                    r"^(?:(?:yes|yeah|hi|hello|okay|ok) )?(?:i m here|i am here|player (?:two|2) here)\b",
                    normalized,
                ))
                if acknowledged:
                    game.phase, game.touched = ("playing" if game.phase == "presence_direct" else "lobby"), self._clock()
                    game.revision += 1
                    if game.phase == "playing":
                        return self._starting(game)
                    return "Do both players know the rules, or should I explain?"
                return "Player 2, please say I'm here to join the game."
            if game.phase == "consent":
                if normalized in ("no", "no thanks", "skip review"):
                    game.review_requested = False
                    game.phase = "lobby" if game.solo else "setup"
                    return ("No review will be sent. Do you know the rules, or should I explain?" if game.solo
                            else "No review will be sent. " + _WHO_IS_PLAYING)
                if normalized in ("i agree", "yes", "i consent"):
                    game.consent.add(player)
                    if len(game.players) == 1 and not game.solo:
                        game.phase = "setup"
                        return _WHO_IS_PLAYING
                    if all(p in game.consent or p == _AI for p in game.players) and (game.solo or len(game.players) == 2):
                        game.phase = "lobby"
                        return "Does everyone know the rules, or should I explain?"
                    return "Does the other player agree to a cloud model reviewing the exchanges?"
                return "Do you agree to a cloud model reviewing the first few exchanges after play?"
            # After one player said they know them, the question is whether the other does: "no" then asks for the rules.
            other_asked = bool(game.ready or game.shared_ready)
            if normalized in _EXPLAIN_RULES or (normalized == "no" and (other_asked or not game.rules_read)):
                game.rules_read = True
                game.ready.clear()
                game.shared_ready = 0
                game.touched = self._clock()
                return _RULES
            if game.rules_read and normalized in _NOT_YET:
                game.touched = self._clock()
                return "Okay, no rush. Say ready when you want to start, or stop to cancel."
            if game.rules_read and normalized in _NOT_READY:
                del self._games[key]
                return "Okay, no problem. Just ask whenever you want to play."
            everyone = normalized in ("we know the rules", "we both know the rules", "everyone knows the rules",
                                      "we re ready", "we are ready", "start now", "skip the rules", "we re good",
                                      "we are good", "we know how to play")
            individual = normalized in ("yes", "i know the rules", "i know", "ready", "i m ready", "i am ready",
                                        "i already know the rules", "i know how to play", "i ve played before",
                                        "i already know how to play", "got it", "no need to explain",
                                        "no thanks let s play", "we don t need the rules")
            individual = individual or bool(re.fullmatch(
                r"(?:yeah |yes |okay )?i (?:already )?know (?:the )?rules(?: already)?", normalized))
            if everyone or individual:
                if everyone:
                    game.phase = "playing"
                    game.turn = game.players[0]
                    game.touched = self._clock()
                    game.revision += 1
                    return self._starting(game)
                if game.shared_account is not None:
                    game.shared_ready += 1
                    game.touched = self._clock()
                    if game.shared_ready < 2:
                        return "Does Player 2 know the rules, or would they like an explanation?"
                    game.phase, game.turn = "playing", game.players[0]
                    game.revision += 1
                    return self._starting(game)
                game.ready.add(player)
                game.touched = self._clock()
                if game.solo or (len(game.players) == 2 and all(p in game.ready for p in game.players)):
                    game.phase, game.turn = "playing", game.players[0]
                    game.revision += 1
                    return self._starting(game)
                return "Does the other player know the rules, or would they like an explanation?"
            # A player's question can serve immediately after the rules check.
            question = re.sub(r"^(?:well|so|wait)[, ]+", "", text.strip(), flags=re.I)
            if question.endswith("?") or _QUESTION.match(question):
                game.phase, game.turn, game.touched = "playing", game.players[0], self._clock()
                game.revision += 1
                return None
            return "Say ready when you want to start, or stop to cancel." if game.rules_read else "Would you like me to explain the rules, or shall we play?"

    def move(self, key: tuple[str, str], player: str, text: str, judge: Judge | None,
             opponent: Opponent | None, expected: _Game | None = None,
             guard: Callable[[], None] = lambda: None) -> str | None:
        with self._lock:
            game = self._get(key)
            if expected is not None and game is not expected:
                return "The game changed. Please try again."
            if game is None or not game.in_play:
                return None
            if player not in game.players:
                if game.solo or len(game.players) >= 2:
                    return "This game already has two players."
                game.players.append(player)
            if game.shared_account == player:
                player = game.turn
            if game.turn == "*":
                if len(game.players) < 2:
                    return "Wait for the other player's turn."
                game.turn = player
            if player != game.turn:
                return "Wait for the other player's turn."
            previous, used, revision = game.previous, set(game.used), game.revision
        fault = _fault(text, used)
        if fault is None:
            verdict = judge(previous, text) if judge is not None else "ok"
            with self._lock:
                if self._get(key) is not game or game.revision != revision:
                    return ""
            if verdict == "statement":
                # A clear interrogative can still be off topic, but must not lose a point for being a statement.
                fault = None if is_clear_question(text) else "a statement"
            elif verdict == "non sequitur":
                fault = "a non sequitur"
            elif verdict == "hesitation":
                fault = "hesitation"
            elif verdict == "repetition":
                # Exact repeats are checked against the whole tennis game by _fault.
                # A model's semantic similarity judgment is too broad for this rule.
                fault = None
            elif verdict == "rhetoric":
                fault = "rhetoric"
            elif verdict != "ok":
                return "The umpire could not judge that exchange. Please try again."
        guard()
        with self._lock:
            if self._get(key) is not game or game.revision != revision:
                return "The game changed. Please try again."
            result = self._commit(game, player, text, fault)
            exchanges = self._take_review(game) if game.score.finished else None
            game.revision += 1
            game.touched = self._clock()
            # After an AI fault the next human opens the rally, including at game boundaries.
            if player == _AI and not game.score.finished and game.turn == _AI:
                game.turn = next(p for p in game.players if p != _AI)
            if fault and not game.score.finished:
                result = f"{result} {game.next_up()}".strip()
            if not game.announcement_made:
                game.announcement_made = True
                result = " ".join(part for part in (self._hesitation_notice(), result) if part)
        self._send_review(exchanges)
        return self._ai_turn(key, game, player, result, judge, opponent, guard) if player != _AI else result

    @staticmethod
    def _commit(game: _Game, player: str, text: str, fault: str | None) -> str:
        """Enter a ruled move in the game. What to say about a fault, or nothing."""
        previous = game.previous
        games_before = sum(game.score.games) + sum(sum(pair) for pair in game.score.set_scores)
        if player != _AI:
            game.ruling, game.fragments = None, 0
        if fault:
            game.remember(player, previous, text, fault)
            result = Questions._award(game, player, fault)
        else:
            game.previous = text
            game.used.add(_normalize(text))
            game.turn = next((p for p in game.players if p != player), "*")
            result = ""
        games_after = sum(game.score.games) + sum(sum(pair) for pair in game.score.set_scores)
        if games_after > games_before:
            game.recent_moves.clear()
        else:
            game.recent_moves.append({"previous": previous[:180], "reply": text[:180], "fault": fault, "player": player})
            del game.recent_moves[:-8]
        if game.review_requested and len(game.exchanges) < 24 and sum(sum(s) for s in game.score.set_scores) + sum(game.score.games) < 3:
            game.exchanges.append({
                "player": game.players.index(player) + 1, "role": "ai" if player == _AI else "human",
                "previous": previous[:500], "reply": text[:500], "fault": fault,
                "points": list(game.score.points), "games": list(game.score.games), "sets": list(game.score.sets),
            })
        return result

    def _ai_turn(self, key: tuple[str, str], game: _Game, player: str, result: str, judge: Judge | None,
                 opponent: Opponent | None, guard: Callable[[], None]) -> str:
        """``result``, and the assistant's own move after it when it is the assistant's turn."""
        with self._lock:
            if self._get(key) is not game or not game.solo or game.score.finished or game.turn != _AI:
                return result
            previous = game.previous
        try:
            question = opponent(previous) if opponent is not None else None
            if question is None:
                self._recover_ai(key, game, player)
                return " ".join(part for part in (result, "The AI player is unavailable. Restarting the rally.",
                                                   game.opening()) if part)
            with self._lock:
                if self._get(key) is not game or game.paused:
                    return ""
            ai_result = self.move(key, _AI, question, judge, None, expected=game, guard=guard)
        except Exception:
            self._recover_ai(key, game, player)
            raise
        if ai_result and ("could not judge" in ai_result or "game changed" in ai_result.lower()):
            self._recover_ai(key, game, player)
            return f"{result} The AI could not be judged. Please restart the rally. {game.opening()}".strip()
        return " ".join(part for part in (result, question, ai_result) if part)

    @staticmethod
    def _opposing(game: _Game, player: str) -> dict | None:
        """The last move, when it is the other side's and was not ruled a fault."""
        last = game.recent_moves[-1] if game.recent_moves else None
        if (last is None or last.get("fault") or not last.get("reply") or last.get("player") in (None, player)
                or player not in game.players):
            return None
        return last

    def opposing_move(self, key: tuple[str, str], player: str) -> bool:
        with self._lock:
            game = self._get(key)
            return game is not None and self._opposing(game, game.turn if game.shared_account == player else player) is not None

    def challenge(self, key: tuple[str, str], player: str, claim: str, judge: Judge | None,
                  opponent: Opponent | None, guard: Callable[[], None] = lambda: None) -> str:
        """A player claims the opponent's last move was a fault ("fault: that was a statement").

        Only the most recent move can be challenged, and only by the other side. The umpire re-judges it with the
        claim in view: upheld, the point goes to the challenger and the rally restarts; rejected, play goes on."""
        with self._lock:
            game = self._get(key)
            if game is None or not game.in_play:
                return "There is no game in progress to challenge."
            if game.shared_account == player:
                player = game.turn  # one microphone, two players: the challenger is the player whose turn it is now
            last = self._opposing(game, player)
            if last is None:
                return "There is no opposing move to challenge. Only the last move can be challenged."
            previous, reply, revision, offender = last["previous"], last["reply"], game.revision, last["player"]
        if judge is None:
            return "The umpire is unavailable, so the move stands."
        verdict = judge(previous, reply, claim=claim or "no reason given")
        fault = _FAULTS.get(verdict or "")
        guard()
        if fault is None and verdict not in ("ok", "repetition"):
            return "The umpire could not judge the challenge. The move stands."
        with self._lock:
            if self._get(key) is not game or game.revision != revision:
                return "The game changed. The challenge was not judged."
            if fault is None:
                return "Challenge rejected. The move stands. Play on."
            game.ruling = None
            game.remember(offender, previous, reply, fault)
            if game.ruling is not None:  # the move is taken out as well: if the ruling falls it is entered again
                kept = len(game.exchanges)
                if game.exchanges and game.exchanges[-1]["reply"][:180] == reply:
                    kept -= 1
                game.ruling = replace(game.ruling, recent_moves=game.recent_moves[:-1], exchanges=kept)
            last["fault"] = fault
            result = "Challenge upheld. " + self._award(game, offender, fault)
            game.revision += 1
            game.touched = self._clock()
            exchanges = self._take_review(game) if game.score.finished else None
            if not game.score.finished:
                result = f"{result} {game.next_up()}".strip()
        self._send_review(exchanges)
        return self._ai_turn(key, game, player, result, judge, opponent, guard)

    def appealable(self, key: tuple[str, str], player: str) -> bool:
        """The last thing a person did in this game was ruled a fault, and ``player`` is in it."""
        with self._lock:
            game = self._get(key)
            return game is not None and game.in_play and game.ruling is not None and player in game.players

    def appeal(self, key: tuple[str, str], player: str, claim: str, judge: Judge | None, opponent: Opponent | None,
               guard: Callable[[], None] = lambda: None) -> str:
        """A second ruling on the last fault, asked for by the player it was given against. If it falls, the game goes back to
        before it and on from the disputed move; the assistant's serve since then, if any, never happened."""
        with self._lock:
            game = self._get(key)
            if game is None or not game.in_play or game.ruling is None:
                return "There is no ruling to challenge."
            ruling, revision = game.ruling, game.revision
            if game.shared_account != player and ruling.player != player:
                return f"Only {game.label(ruling.player)} can challenge that ruling."
            following = game.next_up()

        def stands(reason: str) -> str:
            return f"The fault stands. {reason} {following}".strip()

        if not ruling.said:
            return stands("I heard nothing in time.")
        if ruling.fault in ("repetition", "silence", "more than one question"):  # facts, not judgment
            return stands(_REASONS[ruling.fault])
        verdict = judge(ruling.previous, ruling.said, claim=claim, ruling=ruling.fault) if judge is not None else None
        fault = _FAULTS.get(verdict or "")
        if fault == "a statement" and is_clear_question(ruling.said):
            fault = None
        guard()
        with self._lock:
            if self._get(key) is not game or game.revision != revision:
                return "The game changed. The challenge was not judged."
            if fault is not None:
                return stands(_REASONS[fault])
            if verdict not in ("ok", "repetition", "statement"):
                return stands("The umpire could not look at it again.")
            game.score, game.used, game.recent_moves = ruling.score, ruling.used, ruling.recent_moves
            game.previous, game.turn = ruling.previous, ruling.player
            del game.exchanges[ruling.exchanges:]  # nothing comes back that was withdrawn since
            self._commit(game, ruling.player, ruling.said, None)
            game.revision += 1
            game.touched = self._clock()
            result = f"Overturned. The point goes back. {game.next_up()}".strip()
        return self._ai_turn(key, game, ruling.player, result, judge, opponent, guard)

    @staticmethod
    def _take_review(game: _Game) -> list[dict] | None:
        if game.review_requested and not game.review_sent and game.exchanges:
            game.review_sent = True
            return list(game.exchanges)
        return None

    def _send_review(self, exchanges: list[dict] | None) -> None:
        if exchanges and self._review_sink is not None:
            try:
                self._review_sink(exchanges)
            except OSError:
                logging.getLogger(__name__).warning("Could not queue game review")

    def _recover_ai(self, key: tuple[str, str], game: _Game, player: str) -> None:
        with self._lock:
            if self._games.get(key) is game and game.turn == _AI:
                game.turn = player
                game.previous = ""
                game.revision += 1

    @staticmethod
    def _award(game: _Game, player: str, fault: str) -> str:
        spoken_fault = "off topic" if fault == "a non sequitur" else fault
        other = next((p for p in game.players if p != player), None)
        if other is None:
            game.previous, game.turn = "", "*"
            return f"Fault, {spoken_fault}. Waiting for the other player."
        outcome = game.score.point(game.players.index(other))
        game.previous = ""
        if outcome in ("game", "set", "match"):
            game.used.clear()
        game.turn = game.players[game.score.server]
        return f"Fault, {spoken_fault}. {game.call(outcome, game.players.index(other))}"


def changes(args: Mapping[str, Any]) -> bool:
    """Whether this call starts or stops a game."""
    return args.get("action") != "status"


QUESTION_SCHEMA: dict[str, object] = {
    "type": "function",
    "function": {
        "name": "questions_game",
        "description": GAME_DESCRIPTION + " Start a rules check, start directly, play solo with the AI, "
                       "play two humans on one microphone with turn-based player labels, "
                       "show the tennis score, resume a paused game, or stop. Players speak their own questions.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["start", "solo", "shared", "start_now", "solo_now",
                                                    "shared_now", "status", "resume", "stop"]},
            },
            "required": ["action"],
        },
    },
}


@dataclass(frozen=True)
class RoomQuestions:
    games: Questions
    device: str
    room: str
    player: str
    review_allowed: bool = False
    local_only: bool = False  # this turn holds private content: a game it starts never leaves the house
    review_refusal: str = "Cloud review is unavailable for this account."
    hosted: bool = False  # this household has a cloud model, which may read what is said here

    def active(self) -> bool:
        return self.games.active((self.device, self.room))

    def paused(self) -> bool:
        return self.games.paused((self.device, self.room))

    def steer(self, text: str) -> str | None:
        what, named = control_in(text), _names_game(text)
        if what is None and not named and is_stop(text) and self.paused():
            what = "stop"  # "quit", "stop playing": as unclear as "stop" when something else is going on
        # On a paused game it may be "[continue] the game", which must not end it.
        if what is None and stop_tail(text) == "stop" and (self._takes_part() or (self.paused() and self.games._bare_stop == "pause")):
            what, named = "stop", False
        if what is None or (what == "resume" and text.strip().endswith("?") and self.games.in_play((self.device, self.room))):
            return None  # "Keep going?" in a rally is a question; "That's all?" is no fair move, and is taken as "that's all"
        return self.games.steer((self.device, self.room), self.player, what, named=named, hosted=self.hosted)

    def _takes_part(self) -> bool:
        return self.games.takes_part((self.device, self.room), self.player)

    def is_appeal(self, text: str) -> bool:
        """Whether ``text`` is this player's appeal against the last ruling."""
        return self._takes_part() and self._is_appeal(text)

    def _is_appeal(self, text: str) -> bool:
        """Said straight after a fault against a person. "Fault" is always about the other side's move; "challenge" is too when
        it gives a reason and there is such a move."""
        key = (self.device, self.room)
        if not self.games.appealable(key, self.player):
            return False
        if _asks(text) and not _APPEALS_ASKED.search(_plain(text)):
            return False  # "It isn't?" is a move
        if _APPEAL.fullmatch(_plain(text)):
            return True
        claimed = _CHALLENGE.match(text)
        if claimed is None or claimed["word"].lower() == "fault":
            return False
        reason = _plain(claimed["reason"])
        return not reason or bool(_APPEAL.fullmatch(reason)) or not self.games.opposing_move(key, self.player)

    def settles(self, text: str) -> bool:
        """The game knows what ``text`` is without asking a model for the speaker's intent."""
        if is_stop(text) or control_in(text) is not None:
            return True
        if self.phase() is None and self.opens_by_code(text):
            return True
        words = _plain(text)
        if self.games.rules_read((self.device, self.room)) and words in (_NOT_YET | _NOT_READY):
            return True
        return self._takes_part() and (
            stop_tail(text) is not None or words in _SCORE or self._is_appeal(text)
            or (self.games.stop_asked((self.device, self.room), self.player)
                and stop_answer(text) != (None, text)))

    def heard(self, text: str) -> None:
        """Called on every turn: a request made while the game is paused decides what a later bare "stop" is about."""
        if control_in(text) is None and not is_stop(text) and stop_tail(text) != "stop":
            self.games.aside((self.device, self.room))

    def paused_note(self) -> str:
        return self.games.paused_note((self.device, self.room), self.player)

    def phase(self) -> str | None:
        return self.games.phase((self.device, self.room))

    def may_invite(self) -> bool:
        return self.games.may_invite((self.device, self.room), self.player)

    def judge_facts(self) -> dict:
        return self.games.judge_facts((self.device, self.room))

    def keep_local(self) -> tuple[str, bool]:
        return self.games.keep_local((self.device, self.room), self.player)

    def hosted_judge_facts(self) -> dict | None:
        return self.games.hosted_judge_facts((self.device, self.room))

    def run(self, args: dict) -> str:
        action = args.get("action")
        if action == "resume":
            return (self.games.steer((self.device, self.room), self.player, "resume", named=True, hosted=self.hosted)
                    or Failed("There is no game of yours to go on with.", "there is no game of yours to go on with"))
        if action not in ("start", "solo", "shared", "start_now", "solo_now", "shared_now", "status", "stop"):
            return Malformed("Invalid game action.")
        start = action in ("start", "solo", "shared", "start_now", "solo_now", "shared_now")
        return self.games.control((self.device, self.room), self.player, "start" if start else action,
                                  solo=action in ("solo", "solo_now"), shared=action in ("shared", "shared_now"),
                                  direct=action in ("start_now", "solo_now", "shared_now"),
                                  local_only=self.local_only)

    def leave_paused(self) -> None:
        """End what this player had paused, as another activity begins; other people's stays paused."""
        if self.paused():
            self.run({"action": "stop"})

    def opens_by_code(self, text: str) -> bool:
        """Whether ``command`` knows how to begin from ``text`` without a model saying what was meant."""
        n = _normalize(text)
        return _shared_start(n) or any(n in known for known in (
            _BY_CODE_START, _BY_CODE_SOLO, _BY_CODE_PAIR, _BY_CODE_PAIR_NOW, _BY_CODE_NOW))

    def command(self, text: str, judge: Judge | None = None, opponent: Opponent | None = None,
                guard: Callable[[], None] = lambda: None, intent: str | None = None) -> str | None:
        guard()
        normalized = _normalize(text)
        invitation = is_invitation(text)
        phase = self.phase()
        if self.games.stop_asked((self.device, self.room), self.player, answered=True):
            what, text = stop_answer(text)
            if what is not None:
                return self.games.steer((self.device, self.room), self.player, what, hosted=self.hosted)
        steered = self.steer(text)
        if steered is not None:
            return steered
        if phase is not None and is_stop(text) and (_names_game(text) or not self.paused()):
            return self.run({"action": "stop"})
        if invitation and self.may_invite():
            return self.games.invitation((self.device, self.room), self.player, text, guard, local_only=self.local_only)
        if self.paused() and intent == "stop":
            intent = None  # only a phrase that says so ends a paused game: this may be about a game on the TV
        if self.paused() and intent in ("start_solo", "start_shared", "start_two_device", "start_unknown"):
            if _AFRESH.search(text):
                self.run({"action": "stop"})  # refused when it is other people's game
            else:
                intent = "start_unknown"  # the game they mean is the one that is waiting
        if intent == "stop" and phase is not None:
            return self.games.steer((self.device, self.room), self.player, "stop") or self.run({"action": "stop"})
        if intent == "score" and phase is not None:
            return self.run({"action": "status"})
        if intent == "start_shared":
            return self.run({"action": "shared"})
        if intent == "start_solo" and not invitation:
            return self.run({"action": "solo"})
        if intent == "start_two_device":
            result = self.games.control((self.device, self.room), self.player, "start", replace_existing=True,
                                        local_only=self.local_only)
            if "Who is playing" in result:
                return self.command("Two on separate devices", judge, opponent, guard)
            return result
        if intent == "start_unknown" and self.paused():
            return self.games.steer((self.device, self.room), self.player, "resume", named=True, hosted=self.hosted)
        if intent == "start_unknown" and self.phase() is None:
            return self.run({"action": "start"})
        if intent == "presence_confirm" and phase in ("presence", "presence_direct"):
            return self.games.lobby((self.device, self.room), self.player, "I'm here")
        if intent == "rules_known" and phase == "lobby":
            return self.games.lobby((self.device, self.room), self.player, "I know the rules")
        if intent == "rules_known_all" and phase == "lobby":
            return self.games.lobby((self.device, self.room), self.player, "We both know the rules")
        if intent == "rules_explain" and phase == "lobby" and not (
                self.games.rules_read((self.device, self.room)) and normalized in (_NOT_YET | _NOT_READY)):
            return self.games.lobby((self.device, self.room), self.player, "Explain the rules")
        if phase == "setup" and intent in ("choose_solo", "choose_shared", "choose_two_device"):
            choice = {"choose_solo": "One with SaySo", "choose_shared": "Two on this phone",
                      "choose_two_device": "Two on separate devices"}[intent]
            return self.games.lobby((self.device, self.room), self.player, choice)
        key = (self.device, self.room)
        if self.local_only:
            with self.games._lock:
                current = self.games._get(key)
                if current is not None and not current.score.finished and self.player not in current.players and (
                        current.solo or len(current.players) >= 2
                        or not _means_to_join(normalized, text, current)):
                    return None  # no seat, or no wish for one: an ordinary turn, not a move or a refusal
        if not self.review_allowed:
            with self.games._lock:
                current = self.games._get(key)
                if current is not None and current.review_requested and not current.score.finished and not current.paused:
                    return self.review_refusal
        if phase is not None and normalized in ("withdraw review", "cancel review"):  # paused too
            with self.games._lock:
                game = self.games._get(key)
                if game is None or self.player not in game.players:
                    return "Only a player can withdraw review."
                if game.review_sent:
                    return "The review was already submitted."
                game.review_requested = False
                game.exchanges.clear()
            return "Review withdrawn. No further exchanges will be sent."
        if self.games.active(key):
            if normalized in _BY_CODE_PAIR or normalized in _BY_CODE_PAIR_NOW or _shared_start(normalized):
                return self.run({"action": "shared_now" if normalized in _BY_CODE_PAIR_NOW or normalized.endswith(" now")
                                 else "shared"})
            if _plain(text) in _SCORE:
                return self.run({"action": "status"})
            if self.games.skip_lobby(key, self.player, normalized):
                with self.games._lock:
                    started = self.games._get(key)  # another player's turn may have stopped it since skip_lobby
                    if started is None:
                        return _NO_GAME
                    return self.games._starting(started)
            if self._takes_part():
                if stop_tail(text) == "ask":
                    return self.games.ask_stop(key)
                if self._is_appeal(text):
                    return self.games.appeal(key, self.player, text.strip(), judge, opponent, guard)
            claimed = _CHALLENGE.match(text) if self.games.in_play(key) else None  # lobby talk is not a challenge
            if claimed is not None:
                return self.games.challenge(key, self.player, claimed["reason"].strip(), judge, opponent, guard)
            lobby = self.games.lobby(key, self.player, text)
            if lobby is not None:
                return lobby
            return (self.games.fragment(key, self.player, text)
                    or self.games.move(key, self.player, text, judge, opponent, guard=guard))
        if self.games.exists(key) and _plain(text) in _SCORE:
            return self.run({"action": "status"})
        if self.games.exists(key) and not self.paused() and normalized in _STOP_COMMANDS:
            return self.run({"action": "stop"})
        if normalized in ("start the game of questions playtest", "start a playtest game of questions"):
            if not self.review_allowed:
                return self.review_refusal
            return self.games.control(key, self.player, "start", review=True)
        if normalized in ("playtest the game of questions with me", "start a solo questions playtest"):
            if not self.review_allowed:
                return self.review_refusal
            return self.games.control(key, self.player, "start", solo=True, review=True)
        if normalized in _BY_CODE_SOLO:
            return self.run({"action": "solo"})
        if normalized in _BY_CODE_PAIR_NOW:
            return self.run({"action": "shared_now"})
        if normalized in _BY_CODE_PAIR or _shared_start(normalized):
            return self.run({"action": "shared_now" if normalized.endswith(" now") else "shared"})
        if normalized in ("what is the game of questions", "explain the game of questions",
                          "tell me about the game of questions"):
            return GAME_DESCRIPTION + " " + _RULES
        if normalized in _BY_CODE_START:
            return self.run({"action": "start"})
        if normalized in _BY_CODE_NOW:
            return self.run({"action": "start_now"})
        if normalized in ("play the game of questions with me now", "start solo game of questions now"):
            return self.run({"action": "solo_now"})
        return None
