"""Spoken books reading skill, policy decision, strict whole-sentence parser, and form.

Every word of a spoken request must be accounted for; leftover words return ``None``
so the turn hands on rather than acting on a partial match. Reading aloud needs a
``BookPlayer``: ``books_player.AccountBookPlayer`` streams to the device that asks. What to do with a name is decided by the
read-only look-up in ``offer``. Access to the
owner's Booklore account is governed by the ``books`` policy decision (default:
identified grown-ups only; children, guests, unknown voices, TV-doubtful turns, and
private turns are refused). Of the grown-ups, only the account's owner
(``books.owner``) is answered unless ``books.other_adults`` is set.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, cast

from onmysayso_tools.form import (
    Ask,
    Executed,
    Field,
    FieldLimits,
    FieldType,
    Form,
    FormTurnCall,
    FormTurnOutcome,
    HandOn,
    OpenForm,
    parse_duration_text,
)
from onmysayso_tools.offer import Offer, offer
from onmysayso_tools.skill_spec import Asker, PolicyLimit, Skill, SkillLlm, SkillResult, SkillStatus
from onmysayso_voice.speakerid.access import Cap

log = logging.getLogger(__name__)

BOOKS_DECISION = "books"
DEFAULT_REWIND_S = 30.0
_MAX_DISAMBIG_OPTIONS = 3
# What a model is told when it asks the skill for what is left to whatever else plays.
LEFT_ELSEWHERE = "The books skill cannot do that here. Use the media tool for whatever plays."

_LEAD_POLITE_RE = re.compile(
    r"^(?:(?:hey|hi|hello|please|thanks|thank\s+you|okay|ok|alright|well|so|"
    r"(?:can|could|would|will)\s+you|just)(?:[ ,]+|$))+",
    re.I,
)
_TAIL_POLITE_RE = re.compile(
    r"(?:[ ,]+(?:please|for\s+me|to\s+me|thanks|thank\s+you))+$",
    re.I,
)
_PUNCT_TRIM_RE = re.compile(r"^[.,!?;:\s]+|[.,!?;:\s]+$")

_READ_CURRENT_RE = re.compile(
    r"^(?:read(?:\s+me)?\s+(?:my(?:\s+current)?\s+book|the\s+book\s+i(?:'m|\s+am)\s+reading)|"
    r"start(?:\s+reading)?\s+my\s+book|open\s+my\s+book)$",
    re.I,
)
_RESUME_RE = re.compile(
    r"^(?:go\s+on\s+reading(?:\s+my\s+book)?|keep\s+reading(?:\s+my\s+book)?|"
    r"continue\s+reading(?:\s+my\s+book)?|carry\s+on\s+reading(?:\s+my\s+book)?|"
    r"resume\s+reading(?:\s+my\s+book)?|continue\s+my\s+book|resume\s+my\s+book|"
    r"go\s+on\s+with\s+my\s+book|carry\s+on\s+with\s+my\s+book|"
    r"put\s+(?:my|the)\s+book\s+back\s+on|"
    r"pick\s+up\s+where\s+i\s+left\s+off(?:\s+in\s+my\s+book)?)$",
    re.I,
)
_STOP_RE = re.compile(
    r"^(?:stop\s+reading(?:\s+my\s+book)?|pause\s+reading(?:\s+my\s+book)?|"
    r"stop\s+(?:the|my)\s+book|pause\s+(?:the|my)\s+book)$",
    re.I,
)
_REWIND_BIT_RE = re.compile(
    r"^(?:go\s+back|rewind|skip\s+back|jump\s+back|back)\s+(?:a\s+bit|a\s+little(?:\s+bit)?|slightly)$",
    re.I,
)
_REWIND_DUR_RE = re.compile(
    r"^(?:go\s+back|rewind|skip\s+back|jump\s+back)\s+(?P<dur>.+)$",
    re.I,
)
_WHERE_RE = re.compile(
    r"^(?:where\s+am\s+i(?:\s+in\s+(?:my|the|this)\s+book)?|"
    r"where\s+did\s+i\s+leave\s+off(?:\s+in\s+(?:my|the|this)\s+book)?|"
    r"what\s+chapter\s+am\s+i\s+(?:on|in)(?:\s+(?:of|in)\s+(?:my|the|this)\s+book)?|"
    r"what\s+is\s+my\s+place(?:\s+in\s+(?:my|the|this)\s+book)?)$",
    re.I,
)
_LEFT_CHAPTER_RE = re.compile(
    r"^(?:how\s+(?:much|long)\s+(?:is|do\s+i\s+have)\s+left\s+in\s+(?:this|the|my)\s+chapter|"
    r"how\s+(?:much|long)\s+of\s+(?:this|the|my)\s+chapter\s+is\s+left|"
    r"how\s+many\s+minutes\s+(?:are\s+)?left\s+in\s+(?:this|the|my)\s+chapter)$",
    re.I,
)
_LEFT_BOOK_RE = re.compile(
    r"^(?:how\s+(?:much|long)\s+(?:is|do\s+i\s+have)\s+left\s+in\s+(?:this|the|my)\s+book|"
    r"how\s+(?:much|long)\s+of\s+(?:this|the|my)\s+book\s+is\s+left|"
    r"how\s+many\s+minutes\s+(?:are\s+)?left\s+in\s+(?:this|the|my)\s+book)$",
    re.I,
)
_READ_EXPLICIT_BOOK_RE = re.compile(
    r"^(?:read(?:\s+me)?|start\s+reading|continue\s+reading|resume\s+reading|put\s+on)\s+the\s+book\s+(?P<title>.+)$",
    re.I,
)
_READ_TITLE_RE = re.compile(
    r"^(?:read(?:\s+me)?|start\s+reading|continue\s+reading|resume\s+reading)\s+(?P<title>.+)$",
    re.I,
)
_NON_BOOK_TARGETS = frozenset({
    "news", "the news", "headlines", "the headlines", "email", "emails", "my email", "my emails",
    "mail", "my mail", "message", "messages", "my messages", "text", "texts", "my texts",
    "list", "the list", "my list", "recipe", "the recipe", "my recipe", "weather", "the weather",
    "story", "a story", "bedtime story", "a bedtime story", "joke", "a joke", "poem", "a poem",
    "article", "the article", "an article", "page", "that page", "this page", "the page",
    "it", "this", "that", "them", "something", "anything", "out loud", "aloud",
    "the sign", "sign", "label", "the label", "the time", "time", "the date", "date",
    "the clock", "clock", "the thermostat", "thermostat", "the temperature", "temperature",
    "the timer", "timers", "the timers", "the alarm", "alarms", "the alarms",
    "the reminder", "reminders", "the reminders", "the calendar", "calendar",
    "the horoscope", "horoscope", "the lyrics", "lyrics", "the ingredients", "ingredients",
    "the directions", "directions", "the instructions", "instructions", "the manual", "manual",
    "between the lines", "it back",
})
_NON_BOOK_PREFIXES = (
    "me a ", "me the ", "my ", "your ", "our ", "all my ", "all the ",
    "back ", "up on ", "off ", "out ", "over ", "into ", "through ", "about ",
    "the last ", "the first ", "the next ", "the latest ", "the new ",
    "the message ", "the email ", "the letter ", "the note ", "the notification ",
    "glasses ",
)
_CHOICE_STOP_WORDS = frozenset({
    "the", "a", "an", "of", "and", "or", "in", "on", "at", "to", "for", "by", "with",
    "my", "it", "this", "that", "one", "book", "title",
})
_UNHANDLED_TAIL_RE = re.compile(
    r"\b(?:in\s+the\s+\w+|on\s+the\s+\w+|at\s+\d|tomorrow|tonight|today|later|yesterday|"
    r"from\s+chapter|chapter\s+\d|page\s+\d|quietly|loudly|softly|slowly|faster|slower|"
    r"and\s+(?:turn|switch|set|dim|play|pause|stop|remind|tell|ask))\b",
    re.I,
)
_YES_RE = re.compile(r"^(?:(?:yes|yeah|yep|sure|ok|okay)(?:[ ,]+(?:please|go\s+(?:ahead|on)|do))?|"
                     r"please(?:\s+do)?|go\s+(?:ahead|on)(?:\s+please)?|do\s+that|read\s+it)[.! ]*$", re.I)
# Words that are no book's name when no book has them: such a request is somebody else's.
_NOT_A_TITLE = re.compile(r"\b(?:lists?|messages?|e-?mails?|news|recipes?|weather|forecast|score|timers?|alarms?|reminders?|calendar)\b",
                          re.I)
_CANCEL_RE = re.compile(r"^(?:cancel|never\s*mind|forget\s+it|none(?:\s+of\s+them)?|stop|no(?:\s+thanks)?)$", re.I)
_ORDINALS = {
    "1": 0, "one": 0, "first": 0, "the first": 0, "the first one": 0, "first one": 0, "number 1": 0, "number one": 0,
    "2": 1, "two": 1, "second": 1, "the second": 1, "the second one": 1, "second one": 1, "number 2": 1, "number two": 1,
    "3": 2, "three": 2, "third": 2, "the third": 2, "the third one": 2, "third one": 2, "number 3": 2, "number three": 2,
}

_REFUSALS = {
    "private_turn": "I can't open your books on a private or off-the-record turn.",
    "perhaps_the_tv": "I didn't open your books because I couldn't be sure that wasn't from the television.",
    "unknown_voice": "I can't open the owner's books because I don't recognize your voice.",
    "guest": "Guests don't have access to the owner's books.",
    "child": "Children don't have access to the owner's books.",
    "adult_only": "Only an identified grown-up can open the owner's books.",
    "not_owner": "These are another person's books, so I can't open them for you.",
    "no_owner": "I don't know whose books these are, so I haven't opened them. The books owner setting says whose.",
    "policy_error": "I couldn't check book access policy, so nothing was opened.",
}


@dataclass(frozen=True)
class BooksFacts:
    """Plain input facts for the ``books`` policy decision."""

    speaker_profile: str
    speaker_guest: bool
    speaker_child: bool
    speaker_voice_known: bool
    perhaps_the_tv: bool
    private_turn: bool
    speaker_is_owner: bool  # of the book account
    owner_set: bool
    other_adults: bool  # the household lets other grown-ups open them too


@dataclass(frozen=True)
class BooksOutcome:
    """Plain output of the ``books`` policy decision."""

    allow: bool
    reason: str


BOOKS_FALLBACK = BooksOutcome(False, "policy_error")


def decide_books(facts: BooksFacts) -> BooksOutcome:
    """Default policy: only the account's owner, identified and grown up, or another grown-up where the household allows it."""
    checks = (
        (facts.private_turn, "private_turn"),
        (facts.perhaps_the_tv, "perhaps_the_tv"),
        (not facts.speaker_voice_known or facts.speaker_profile == "unknown", "unknown_voice"),
        (facts.speaker_guest or facts.speaker_profile == "guest", "guest"),
        (facts.speaker_child or facts.speaker_profile == "child", "child"),
        (facts.speaker_profile != "adult", "adult_only"),
        (not (facts.other_adults or facts.speaker_is_owner), "not_owner" if facts.owner_set else "no_owner"),
    )
    for hit, reason in checks:
        if hit:
            return BooksOutcome(False, reason)
    return BooksOutcome(True, "")


@dataclass(frozen=True)
class BookSummary:
    """One book on the shelf as seen by the reading skill."""

    book_id: str
    title: str
    author: str = ""
    last_read_at: float | None = None
    pct: float = 0.0
    chapter_index: int = 0
    chapter_title: str = ""
    chapter_minutes_left: float | None = None
    book_minutes_left: float | None = None
    started: bool | None = None  # None: taken from ``pct`` and ``last_read_at``
    finished: bool = False

    @property
    def in_progress(self) -> bool:
        started = self.started if self.started is not None else self.pct > 0 or self.last_read_at is not None
        return started and not self.finished


@dataclass(frozen=True)
class ReadingStatus:
    """Current playback status reported by ``BookPlayer``."""

    book_id: str
    title: str
    author: str = ""
    chapter_index: int = 0
    chapter_title: str = ""
    pct: float = 0.0
    chapter_minutes_left: float | None = None
    book_minutes_left: float | None = None
    playing: bool = False
    saved: bool | None = None
    save_reason: str = ""
    problem: str = ""  # why it could not be started, to be said as it is


class BookPlayer(Protocol):
    """Playback interface behind which satellite audio output connects."""

    def start(self, book: BookSummary, *, rewind_s: float = 0.0, restart: bool = False) -> ReadingStatus:
        """``restart``: from the beginning, and the saved place moves with it. Only after the person was asked."""
        ...
    def resume(self) -> ReadingStatus | None: ...
    def stop(self) -> ReadingStatus | None: ...
    def rewind(self, seconds: float) -> ReadingStatus | None: ...
    def status(self) -> ReadingStatus | None: ...


class BooksHost(Protocol):
    """Per-turn adapter connecting ``books_skill`` to the policy engine, shelf, and player."""

    speaker_profile: str
    speaker_guest: bool
    speaker_child: bool
    speaker_voice_known: bool
    perhaps_the_tv: bool
    private_turn: bool
    speaker_is_owner: bool
    owner_set: bool
    other_adults: bool
    player: BookPlayer | None  # None: nothing here reads aloud

    other_playback: bool  # audiobooks or ebooks can be played by other means

    def playing_here(self) -> bool: ...
    def decide(self, facts: BooksFacts) -> BooksOutcome: ...
    def reading(self) -> list[BookSummary]: ...
    def find(self, query: str) -> list[BookSummary]: ...
    def unreachable(self) -> tuple[str, ...]: ...  # sources that did not answer the last look-up


class BookProtectedError(ValueError):
    """Raised when a book is copy-protected (DRM) and cannot be read aloud."""


def _is_protected_error(exc: ValueError) -> bool:
    if isinstance(exc, BookProtectedError):
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return "drm" in name or "drm-protected" in msg or "copy-protected" in msg


@dataclass(frozen=True)
class BooksIntent:
    """Parsed whole-sentence intent for the books skill."""

    action: str  # read_current, read_title, resume, stop, rewind, where, left_chapter, left_book
    query: str = ""
    seconds: float = 0.0
    explicit: bool = False


def _strip_polite(text: str) -> str:
    s = _PUNCT_TRIM_RE.sub("", " ".join(text.strip().split()))
    s = _LEAD_POLITE_RE.sub("", s)
    s = _TAIL_POLITE_RE.sub("", s)
    return _PUNCT_TRIM_RE.sub("", s).strip()


def parse_books_command(text: str) -> BooksIntent | None:
    """Parse a full spoken books command; return ``None`` if any word is left unaccounted for."""
    s = _strip_polite(text)
    if not s:
        return None
    if _READ_CURRENT_RE.match(s):
        return BooksIntent("read_current")
    if _RESUME_RE.match(s):
        return BooksIntent("resume")
    if _STOP_RE.match(s):
        return BooksIntent("stop")
    if _REWIND_BIT_RE.match(s):
        return BooksIntent("rewind", seconds=DEFAULT_REWIND_S)
    if m := _REWIND_DUR_RE.match(s):
        dur_text = m.group("dur").strip()
        dur_s = parse_duration_text(dur_text)
        if dur_s is None or dur_s <= 0:
            return None
        return BooksIntent("rewind", seconds=float(dur_s))
    if _WHERE_RE.match(s):
        low = s.lower()
        return BooksIntent("where", explicit=any(w in low for w in ("book", "chapter", "place")))
    if _LEFT_CHAPTER_RE.match(s):
        return BooksIntent("left_chapter")
    if _LEFT_BOOK_RE.match(s):
        return BooksIntent("left_book")
    if m := _READ_EXPLICIT_BOOK_RE.match(s):
        title = _PUNCT_TRIM_RE.sub("", m.group("title")).strip()
        if not title or _UNHANDLED_TAIL_RE.search(title):
            return None
        return BooksIntent("read_title", query=title, explicit=True)
    if m := _READ_TITLE_RE.match(s):
        title = _PUNCT_TRIM_RE.sub("", m.group("title")).strip()
        if not title:
            return None
        low = title.lower()
        if low in _NON_BOOK_TARGETS or low.startswith(_NON_BOOK_PREFIXES):
            if not low.startswith("my book"):
                return None
        if _UNHANDLED_TAIL_RE.search(title):
            return None
        return BooksIntent("read_title", query=title, explicit=False)
    return None


def left_to_other_playback(action: str, host: BooksHost) -> bool:
    """With nothing here to read aloud, whether ``action`` is for whatever else plays: media, or ebooks on a device."""
    if _get_player(host) is not None:
        return False
    if action in ("read_title", "resume", "stop", "rewind"):
        return True
    if not host.other_playback or action not in ("read_current", "where", "left_chapter", "left_book"):
        return False
    # A question of place or time is about what plays or is paused here, and for whoever may not open the shelf about theirs.
    return action == "read_current" or host.playing_here() or not _check_policy(host).allow


def _for_something_else(intent: BooksIntent, text: str, host: BooksHost) -> bool:
    """The same for spoken words, which also say whether a book of the shelf is meant at all."""
    if _get_player(host) is not None:
        return False
    if left_to_other_playback(intent.action, host) or (intent.action == "where" and not intent.explicit):
        return True
    # Beside audiobooks, "what chapter am I on" may be about one of those: only "... book" is the shelf's.
    return host.other_playback and re.search(r"\bbook\b", text, re.I) is None


class _Shelf(Protocol):
    """The part of the owner's library (``onmysayso_books.sources.Library``) that is asked."""

    def reading(self) -> list[Any]: ...
    def find(self, query: str) -> list[Any]: ...


def _book_summary(book: Any) -> BookSummary:
    """One ``ShelfBook`` for this skill."""
    return BookSummary(book.book_id, book.title, book.author, last_read_at=book.last_read_at, pct=book.pct,
                       started=book.started, finished=book.finished)


@dataclass(frozen=True)
class ShelfHost:
    """The ``BooksHost`` of one turn: the owner's library, the ``books`` decision and what plays in the place."""

    _shelf: _Shelf
    _decide: Callable[[BooksFacts], BooksOutcome]
    _place: Any  # its ``media`` tool and the one that quietens a room, either of which may be None
    _room: str | None
    _device_id: str
    speaker_profile: str
    speaker_guest: bool
    speaker_child: bool
    speaker_voice_known: bool
    perhaps_the_tv: bool
    private_turn: bool
    speaker_is_owner: bool
    owner_set: bool
    other_adults: bool
    _on_read: Callable[[], None]  # what comes off the shelf is the owner's: the reply is kept private
    _caller: Any = None  # the device that asks (``media.CallerTarget``)

    @property
    def player(self) -> BookPlayer | None:
        """None: no voice server, no speaker tool or a device that plays no sound, so nothing is read aloud."""
        media = self._place.media
        if getattr(media, "account_books", None) is None or self._caller is None or not self._caller.can_play:
            return None
        from onmysayso_tools.books_player import AccountBookPlayer  # it imports the speaker tool, which this module must not

        return AccountBookPlayer(media, self._caller)

    def allowed(self) -> bool:
        """Whether this turn may hear the owner's books."""
        return _check_policy(cast("BooksHost", self)).allow

    def unreachable(self) -> tuple[str, ...]:
        return tuple(getattr(self._shelf, "failed", ()))

    @property
    def other_playback(self) -> bool:
        """Audiobooks or ebooks can be played by other means."""
        media = self._place.media
        return media is not None and ((media.config.audiobooks and media.abs is not None) or media.ebooks is not None)

    def decide(self, facts: BooksFacts) -> BooksOutcome:
        return self._decide(facts)

    def playing_here(self) -> bool:
        here = self._place.quieter
        return here is not None and (here.holds_book_here(self._room)
                                     or here.asked_here(self._room, "stop", device_id=self._device_id) is not None)

    def reading(self) -> list[BookSummary]:
        return self._read(self._shelf.reading())

    def find(self, query: str) -> list[BookSummary]:
        return self._read(self._shelf.find(query))

    def _read(self, books: list[Any]) -> list[BookSummary]:
        if books:
            self._on_read()
        return [_book_summary(b) for b in books]


def _format_minutes(minutes: float | None) -> str:
    if minutes is None:
        return "an unknown amount of time"
    if minutes < 1.0:
        return "less than a minute"
    rounded = round(minutes)
    if rounded < 60:
        return f"about {rounded} minute" if rounded == 1 else f"about {rounded} minutes"
    hours, mins = divmod(rounded, 60)
    h_part = f"{hours} hour" if hours == 1 else f"{hours} hours"
    if mins == 0:
        return f"about {h_part}"
    m_part = f"{mins} minute" if mins == 1 else f"{mins} minutes"
    return f"about {h_part} and {m_part}"


def _so_far(st: ReadingStatus) -> str:
    return f" You're at {round(st.pct)} percent of {st.title}." if st.pct > 0 else ""


def _format_label(title: str, author: str) -> str:
    return f"{title} by {author}" if author else title


def _format_disambig(candidates: list[BookSummary]) -> str:
    shown = candidates[:_MAX_DISAMBIG_OPTIONS]
    items = [f"{i}. {_format_label(b.title, b.author)}" for i, b in enumerate(shown, 1)]
    if len(candidates) > _MAX_DISAMBIG_OPTIONS:
        extra = len(candidates) - _MAX_DISAMBIG_OPTIONS
        return f"Which book did you mean? {', '.join(items)}, or {extra} more."
    if len(items) == 2:
        return f"Which book did you mean: {items[0]}, or {items[1]}?"
    return f"Which book did you mean: {', '.join(items[:-1])}, or {items[-1]}?"


def _check_policy(host: BooksHost) -> BooksOutcome:
    return host.decide(
        BooksFacts(
            speaker_profile=host.speaker_profile,
            speaker_guest=host.speaker_guest,
            speaker_child=host.speaker_child,
            speaker_voice_known=host.speaker_voice_known,
            perhaps_the_tv=host.perhaps_the_tv,
            private_turn=host.private_turn,
            speaker_is_owner=host.speaker_is_owner,
            owner_set=host.owner_set,
            other_adults=host.other_adults,
        )
    )


def _get_player(host: BooksHost) -> BookPlayer | None:
    return getattr(host, "player", None)


def _status_or_current(host: BooksHost) -> ReadingStatus | None:
    player = _get_player(host)
    if player is not None:
        st = player.status()
        if st is not None:
            return st
    reading = host.reading()
    if not reading:
        return None
    b = reading[0]
    return ReadingStatus(
        book_id=b.book_id,
        title=b.title,
        author=b.author,
        chapter_index=b.chapter_index,
        chapter_title=b.chapter_title,
        pct=b.pct,
        chapter_minutes_left=b.chapter_minutes_left,
        book_minutes_left=b.book_minutes_left,
        playing=False,
    )


def _unreachable(host: BooksHost) -> str:
    ask = getattr(host, "unreachable", None)
    return " and ".join(ask()) if ask is not None else ""


def _plain_title(title: str) -> str:
    said = title.lower().replace("&", " and ").replace("'", "").replace("\u2019", "")
    return re.sub(r"^(?:the|a|an) ", "", " ".join(re.findall(r"[^\W_]+", said)))


def _look_up(host: BooksHost, query: str, matches: list[BookSummary]) -> Offer[BookSummary]:
    said = _plain_title(query.rpartition(" by ")[0] or query)

    def exact(book: BookSummary) -> bool:
        titles = {_plain_title(book.title), _plain_title(query)}
        # Said without its subtitle, and nothing else it could be.
        short = len(matches) == 1 and _plain_title(re.split(r": | - | \(", book.title)[0]) == said
        return len(titles) == 1 or _plain_title(book.title) == said or short

    return offer(matches, exact=exact, going=lambda b: b.in_progress, sure=not _unreachable(host))


def _question(host: BooksHost, book: BookSummary) -> str:
    """The one thing to ask before ``book`` is read."""
    label = _format_label(book.title, book.author)
    away = _unreachable(host)
    lead = f"I couldn't reach {away}, so your place may be old. " if away else ""
    if book.finished:
        return f"{lead}You've finished {label}. Shall I read it again from the start? Your saved place would move back."
    if book.in_progress:
        return f"{lead}Did you mean {label}? Shall I go on with it?"
    return f"{lead}I have {label}, which you haven't started. Shall I read it from the start?"


def _ask(call: FormTurnCall, host: BooksHost, query: str, books: list[BookSummary], *, confirm: bool) -> Ask:
    saved = [{"book_id": b.book_id, "title": b.title, "author": b.author, "finished": b.finished} for b in books]
    form = OpenForm(form_name="books", values={"action": "read_title", "query": query, "candidates": saved, "confirm": confirm},
                    asked_field="book_id", private=bool(host.private_turn))
    question = _question(host, books[0]) if confirm else _format_disambig(books)
    return Ask(question, call.store.put(call.ctx.key, form))


def _start_book(host: BooksHost, book: BookSummary, *, restart: bool = False) -> SkillResult:
    player = _get_player(host)
    if player is None:
        at = f"You're at {round(book.pct)} percent of " if book.pct > 0 else "Your book is "
        return SkillResult(SkillStatus.FAILED, f"{at}{_format_label(book.title, book.author)}, but I can't read it aloud here yet.",
                           reason="no_player")
    st = player.start(book, restart=True) if restart else player.start(book)
    if not st.playing:
        if st.problem:
            return SkillResult(SkillStatus.FAILED, st.problem, reason="not_playing")
        return SkillResult(SkillStatus.FAILED, f"I couldn't start reading {_format_label(st.title, st.author)}.", reason="not_playing")
    where = f" in {st.chapter_title}" if st.chapter_title else ""
    pct_txt = f" at {round(st.pct)} percent" if st.pct > 0 else ""
    return SkillResult(SkillStatus.OK, f"Reading {_format_label(st.title, st.author)}{where}{pct_txt}.")


def _is_playing(host: BooksHost) -> bool:
    player = _get_player(host)
    if player is None:
        return False
    st = player.status()
    return bool(st is not None and st.playing)


def run_books(args: Mapping[str, Any], host: BooksHost) -> SkillResult:
    """Execute one books action after checking policy."""
    gate = _check_policy(host)
    if not gate.allow:
        return SkillResult(SkillStatus.REFUSED, _REFUSALS.get(gate.reason, _REFUSALS["policy_error"]), reason=gate.reason)

    action = str(args.get("action") or "").strip().lower() or "unknown"
    try:
        return _run_books_inner(args, host)
    except ValueError as exc:
        if _is_protected_error(exc):
            log.warning("books refused copy-protected book during %s: %s", action, type(exc).__name__)
            return SkillResult(
                SkillStatus.FAILED,
                "That book is copy-protected, so I can't read it aloud.",
                reason="protected_book",
            )
        raise
    except (TimeoutError, OSError, RuntimeError) as exc:
        log.warning("books shelf error during %s: %s", action, type(exc).__name__)
        return SkillResult(SkillStatus.FAILED, "I couldn't reach your book shelf right now.", reason="shelf_error")


def _not_found(host: BooksHost, query: str) -> str:
    away = _unreachable(host)
    if away:
        return f"I couldn't reach {away}, so I can't tell whether you have {query}."
    return f"I couldn't find a book called {query}."


def _run_books_inner(args: Mapping[str, Any], host: BooksHost) -> SkillResult:
    action = str(args.get("action") or "").strip().lower()
    if action == "read_current":
        reading = host.reading()
        if not reading:
            away = _unreachable(host)
            said = f"I couldn't reach {away}, and I have no other book in progress." if away else "You don't have a book in progress right now."
            return SkillResult(SkillStatus.FAILED, said, reason="unreachable" if away else "no_book")
        return _start_book(host, reading[0])

    if action == "read_title":
        book_id = str(args.get("book_id") or "").strip()
        query = str(args.get("query") or "").strip()
        if book_id:
            candidates = args.get("candidates") or ()
            chosen = next((b for b in candidates if isinstance(b, BookSummary) and b.book_id == book_id), None)
            if chosen is None:
                chosen = next((b for b in host.find(query) if b.book_id == book_id), None)
            if chosen is None:
                return SkillResult(SkillStatus.FAILED, "I couldn't find that book anymore.")
            return _start_book(host, chosen, restart=args.get("restart") is True)
        if not query:
            return SkillResult(SkillStatus.FAILED, "Which book would you like me to read?")
        matches = host.find(query)
        if not matches:
            return SkillResult(SkillStatus.FAILED, _not_found(host, query))
        if _get_player(host) is None:
            if len(matches) == 1:
                return _start_book(host, matches[0])
            return SkillResult(SkillStatus.FAILED, _format_disambig(matches), reason="ambiguous")
        found = _look_up(host, query, matches)
        if found.verdict == "start":
            return _start_book(host, found.items[0])
        if found.verdict == "choose":
            return SkillResult(SkillStatus.FAILED, _format_disambig(list(found.items)), reason="ambiguous")
        # A yes could not be tied to this answer, so the words that ask again are given.
        book = found.items[0]
        return SkillResult(SkillStatus.FAILED, f"I have {_format_label(book.title, book.author)}. "
                           f"To hear it, say: read me the book {book.title}.", reason="ambiguous")

    if action == "resume":
        player = _get_player(host)
        if player is None:
            return SkillResult(SkillStatus.FAILED, "Playback isn't set up here.", reason="no_player")
        st = player.resume()
        if st is None:
            reading = host.reading()
            if not reading:
                return SkillResult(SkillStatus.FAILED, "There's no book to continue right now.")
            return _start_book(host, reading[0])
        if not st.playing:
            return SkillResult(SkillStatus.FAILED, f"I couldn't continue {_format_label(st.title, st.author)}.", reason="not_playing")
        return SkillResult(SkillStatus.OK, f"Continuing {_format_label(st.title, st.author)}.")

    if action == "stop":
        player = _get_player(host)
        if player is None:
            return SkillResult(SkillStatus.FAILED, "Playback isn't set up here.", reason="no_player")
        st = player.stop()
        if st is None:
            return SkillResult(SkillStatus.OK, "No book is playing.")
        if st.saved is True:
            return SkillResult(SkillStatus.OK, f"Stopped reading {st.title}. Your place is saved at {round(st.pct)} percent.")
        if st.saved is False:
            return SkillResult(SkillStatus.OK, f"Stopped reading {st.title}, but I couldn't save your place.")
        return SkillResult(SkillStatus.OK, f"Stopped reading {st.title} at {round(st.pct)} percent.")

    if action == "rewind":
        player = _get_player(host)
        if player is None:
            return SkillResult(SkillStatus.FAILED, "Playback isn't set up here.", reason="no_player")
        secs = float(args.get("seconds") or DEFAULT_REWIND_S)
        st = player.rewind(secs)
        if st is None:
            return SkillResult(SkillStatus.FAILED, "No book is playing right now.")
        return SkillResult(SkillStatus.OK, f"Went back {int(round(secs))} seconds in {st.title}.")

    if action == "where":
        st = _status_or_current(host)
        if st is None:
            return SkillResult(SkillStatus.FAILED, "You don't have a book open right now.", reason="no_book")
        ch_part = f", in {st.chapter_title}" if st.chapter_title else (f", chapter {st.chapter_index}" if st.chapter_index else "")
        if st.pct <= 0 and not ch_part:
            return SkillResult(SkillStatus.OK, f"You're reading {_format_label(st.title, st.author)}, but I can't tell how far you are.")
        return SkillResult(SkillStatus.OK, f"You're at {round(st.pct)} percent of {_format_label(st.title, st.author)}{ch_part}.")

    if action == "left_chapter":
        st = _status_or_current(host)
        if st is None:
            return SkillResult(SkillStatus.FAILED, "You don't have a book open right now.", reason="no_book")
        ch_name = st.chapter_title or "this chapter"
        if st.chapter_minutes_left is None:
            return SkillResult(SkillStatus.OK, f"I can't tell how much is left in {ch_name}.{_so_far(st)}")
        return SkillResult(SkillStatus.OK, f"There is {_format_minutes(st.chapter_minutes_left)} left in {ch_name}.")

    if action == "left_book":
        st = _status_or_current(host)
        if st is None:
            return SkillResult(SkillStatus.FAILED, "You don't have a book open right now.", reason="no_book")
        if st.book_minutes_left is None:
            return SkillResult(SkillStatus.OK, f"I can't tell how long is left in {st.title}.{_so_far(st)}")
        return SkillResult(SkillStatus.OK, f"There is {_format_minutes(st.book_minutes_left)} left in {st.title}.")

    return SkillResult(SkillStatus.FAILED, "I didn't understand that book request.")


def _pick_candidate(text: str, raw_candidates: list[dict[str, str]]) -> dict[str, str] | None:
    norm = _strip_polite(text).lower()
    if not norm:
        return None
    if norm in _ORDINALS:
        idx = _ORDINALS[norm]
        return raw_candidates[idx] if 0 <= idx < len(raw_candidates) else None
    if norm.isdigit() or len(norm) < 2 or norm in _CHOICE_STOP_WORDS:
        return None
    pat = re.compile(rf"\b{re.escape(norm)}\b", re.I)
    hits = [
        c for c in raw_candidates
        if pat.search(c["title"]) or (c["author"] and pat.search(c["author"]))
    ]
    return hits[0] if len(hits) == 1 else None


def _executed(res: SkillResult) -> Executed:
    """What a dispatched book action says, kept private; a failure without words of its own never says "Done"."""
    ok = res.status is SkillStatus.OK
    return Executed(str(res.value or ("Done." if ok else "I couldn't do that with your book.")), changed=ok, failed=not ok, private=True)


def _run_books_turn(call: FormTurnCall) -> FormTurnOutcome:
    raw_host = call.ctx.extra.get("books_host")
    host: BooksHost | None = raw_host if raw_host is not None else None
    key = call.ctx.key
    open_form = call.store.peek(key)
    if open_form is not None and open_form.form_name != "books":
        open_form = None

    if host is None:
        return HandOn("books_not_configured", mine=False)

    if open_form is not None and open_form.values.get("candidates"):
        chosen = _answered(call, host, open_form)
        if chosen is not None:
            return chosen

    if call.open_only:
        return HandOn("no_open_books_form", mine=False)

    intent = parse_books_command(call.text)
    if intent is None:
        return HandOn("not_a_books_command", mine=False)
    player = _get_player(host)
    # Before the policy: what is not about the shelf must not be answered with "I can't open the owner's books".
    if _for_something_else(intent, call.text, host):
        return HandOn("not_for_the_shelf", mine=False)
    ours = player.status() if player is not None else None
    if player is not None and ours is None:
        if intent.action in ("stop", "rewind"):
            return HandOn("no_book_playing", mine=False)
        if intent.action in ("where", "left_chapter", "left_book") and host.other_playback and (
                host.playing_here() or re.search(r"\bbook\b", call.text, re.I) is None):
            return HandOn("about_something_else", mine=False)

    # Check policy before querying the shelf (never leak titles to unauthorized speakers).
    gate = _check_policy(host)
    if not gate.allow:
        call.store.clear(key)
        if player is not None and intent.action == "stop":  # anybody may stop what is being read; nothing is told
            player.stop()
            return Executed("Stopped.")
        if intent.action == "read_title" and not intent.explicit and (
                _NOT_A_TITLE.search(intent.query) or (player is not None and host.other_playback)):
            return HandOn("not_for_the_shelf", mine=False)
        return Executed(_REFUSALS.get(gate.reason, _REFUSALS["policy_error"]), failed=True)

    if intent.action == "rewind" and not _is_playing(host):
        return HandOn("no_book_playing", mine=False)
    if intent.action == "where" and not intent.explicit and not _is_playing(host):
        return HandOn("no_book_playing", mine=False)

    try:
        if intent.action == "read_title":
            matches = host.find(intent.query)
            if not matches:
                # "Read me the forecast" and a misheard title look alike: only words that name a book get an answer.
                named = intent.explicit or " by " in intent.query
                if named and not _NOT_A_TITLE.search(intent.query):
                    return Executed(_not_found(host, intent.query), failed=True)
                return HandOn("no_matching_book", mine=False)
            if player is None:
                if len(matches) > 1:
                    return _ask(call, host, intent.query, matches, confirm=False)
                chosen_book = matches[0]
            else:
                found = _look_up(host, intent.query, matches)
                if found.verdict != "start":
                    return _ask(call, host, intent.query, list(found.items), confirm=found.verdict == "confirm")
                chosen_book = found.items[0]
            res = call.dispatch({"action": "read_title", "book_id": chosen_book.book_id, "query": intent.query})
        else:
            if player is not None and ours is None and intent.action in ("read_current", "resume"):
                reading = host.reading()
                if reading and _unreachable(host):  # another place may be newer: asked, not assumed
                    return _ask(call, host, reading[0].title, reading[:1], confirm=True)
            res = call.dispatch({"action": intent.action, "query": intent.query, "seconds": intent.seconds})
    except ValueError as exc:
        if _is_protected_error(exc):
            log.warning("books refused copy-protected book during %s: %s", intent.action, type(exc).__name__)
            return Executed("That book is copy-protected, so I can't read it aloud.", failed=True)
        raise
    except (TimeoutError, OSError, RuntimeError) as exc:
        log.warning("books shelf error during %s: %s", intent.action, type(exc).__name__)
        return Executed("I couldn't reach your book shelf right now.", failed=True)

    call.store.clear(key)
    if isinstance(res, SkillResult) and res.reason == "no_book" and player is None:
        return HandOn("no_book_in_progress", mine=False)  # nothing to say about it: not claimed
    if isinstance(res, SkillResult):
        return _executed(res)
    return Executed(str(res or "Done."), private=True)


def _answered(call: FormTurnCall, host: BooksHost, open_form: OpenForm) -> FormTurnOutcome | None:
    """The answer to "which book?" or "shall I read it?"; None when this turn is a new request."""
    key = call.ctx.key
    norm = _strip_polite(call.text)
    said = " ".join(call.text.strip().strip(".!?").split())
    if _CANCEL_RE.match(norm):
        call.store.clear(key)
        return Executed("Okay, nothing started.")
    raw_cands = list(open_form.values["candidates"])
    confirm = bool(open_form.values.get("confirm"))
    picked = raw_cands[0] if confirm and (_YES_RE.match(said) or _YES_RE.match(norm)) else _pick_candidate(call.text, raw_cands)
    if picked is None:
        if parse_books_command(call.text) is None:
            return HandOn("not_a_book_choice", mine=False)
        return None
    gate = _check_policy(host)
    call.store.clear(key)
    if not gate.allow:
        return Executed(_REFUSALS.get(gate.reason, _REFUSALS["policy_error"]), failed=True)
    if picked.get("finished") and not confirm:  # picked from a list: starting it over still moves the saved place
        book = BookSummary(picked["book_id"], picked["title"], picked["author"], finished=True)
        return _ask(call, host, picked["title"], [book], confirm=True)
    args = {"action": "read_title", "book_id": picked["book_id"], "query": picked["title"]}
    if picked.get("finished"):
        args["restart"] = True
    res = call.dispatch(args)
    return _executed(res) if isinstance(res, SkillResult) else Executed(str(res or "Done."))


BOOKS_FORM = Form(
    name="books",
    fields=(
        Field("action", FieldType.CHOICE, "What would you like to do with your book?", required=True),
        Field("query", FieldType.NAME, "Which book?", required=False, limits=FieldLimits(max_length=120)),
        Field("book_id", FieldType.NAME, "Which book did you mean?", required=False, limits=FieldLimits(max_length=64)),
        Field("seconds", FieldType.NUMBER, "How far back?", required=False, limits=FieldLimits(min_value=1, max_value=3600)),
    ),
    allow_chat_model=False,
    run_turn=_run_books_turn,
    is_full_request=lambda text: parse_books_command(text) is not None,
    stop_closes=True,
)


def _skill_run(args: Mapping[str, Any], ctx: Any) -> SkillResult:
    host = getattr(ctx.assistant, "books_host", None)
    return SkillResult(SkillStatus.FAILED, "Books aren't set up here.") if host is None else run_books(args, host)


def _may_read_books(who: Asker) -> bool:
    return decide_books(
        BooksFacts(
            speaker_profile=who.profile,
            speaker_guest=who.guest,
            speaker_child=who.child,
            speaker_voice_known=who.profile != "unknown",
            perhaps_the_tv=False,
            private_turn=who.private_turn,
            speaker_is_owner=True,  # whose the account is, is asked on the turn; this is about the role alone
            owner_set=True,
            other_adults=False,
        )
    ).allow


BOOKS_SKILL = Skill(
    name="books",
    title="Books",
    description="Say which ebook you are reading and how far you are in it, as a percentage. Only the owner of the book account is answered unless the household allows other grown-ups. Reads it aloud on the device that asks, from where you are, and goes back in it; a book you have not started is asked about first. Planned, not working yet: saying how much is left.",
    examples=("where am I in my book", "read me my book"),
    read_args=lambda _t: None,
    run=_skill_run,
    speak=lambda r: r.value if isinstance(r.value, str) and r.value.strip() else "Done.",
    cap=Cap.MEMORY_READ,
    changes=True,
    egress=False,
    allow_private=False,
    allow_guest=False,
    allow_child=False,
    form=BOOKS_FORM,
    retry_on_miss=False,
    limits=(PolicyLimit(_may_read_books),),
    llm=SkillLlm.SOMETIMES,
    decision_model=True,
    direct_reply=True,  # a chat model that asks for it gets nothing back to retell
)
