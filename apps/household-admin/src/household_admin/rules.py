"""The named decisions of the core in plain words: what each is about, what the built-in rule does, ready-made other rules, and
situations to try a script on. Which decisions exist, and what they may be asked and may answer, comes from the core;
``tests/test_rules.py`` holds this list equal to it and runs every ready-made rule through the core."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

EVERYTHING = ["device_control", "hosted_audio", "hosted_models", "local_answer", "locks", "memory_read", "memory_write", "privacy_override", "purchases", "read_private_memory", "timers", "web_egress"]
ADULT = [c for c in EVERYTHING if c not in ("hosted_audio", "locks", "purchases", "read_private_memory")]
CHILD = ["local_answer", "timers"]


@dataclass(frozen=True)
class Choice:
    """A rule to pick instead of the built-in one."""

    id: str
    title: str
    what: str
    script: str


@dataclass(frozen=True)
class Rule:
    name: str
    title: str
    question: str
    builtin: str
    situations: tuple[tuple[str, dict[str, Any]], ...]
    choices: tuple[Choice, ...] = ()
    everyday: bool = False  # worth showing first
    delegates: tuple[str, ...] = field(default=("builtin",))


def _access(**facts: Any) -> dict[str, Any]:
    return {"ceiling": "unknown", "device_user": None, "is_gateway": True, "mode": "normal", "guest_hint": False, "limit": None, "speaker_state": "identified", "speaker_person": "Maya",
            "speaker_ceiling": "adult", "speaker_caps": ADULT, "playing": False, "turn_source": "wake", "voice_recognized": True, "place": "home", "others_listening": False, **facts}


def _route(**facts: Any) -> dict[str, Any]:
    return {"caps": ADULT, "guest": False, "private_turn": False, "holds_private": False, "no_store": False, "own_private_reader": False, "prefer_hosted": True, "has_local": True,
            "local_is_private": True, "unsure_whose": False, "zone_can_store": True, **facts}


def _books(**facts: Any) -> dict[str, Any]:
    return {"speaker_profile": "adult", "speaker_guest": False, "speaker_child": False, "speaker_voice_known": True, "perhaps_the_tv": False, "private_turn": False,
            "speaker_is_owner": True, "owner_set": True, "other_adults": False, **facts}


def _start(**facts: Any) -> dict[str, Any]:
    return {"smoke": False, "no_store": False, "guest": False, "may_write_memory": True, "save_requests": True, "save_everyone": False, "history_all_storable": True,
            "history_traceable_all": True, **facts}


def _keep(**facts: Any) -> dict[str, Any]:
    return {"storable": True, "keeps_all": False, "zone_can_store": True, "place_keeps": True, "save_requests": True, "has_trace": True, "history_all_storable": True,
            "history_traceable_all": True, **facts}


def _open(**facts: Any) -> dict[str, Any]:
    return {"turn_source": "followup", "speaker_profile": "adult", "speaker_lowered": False, "speaker_guest": False, "asked_by_profile": "adult", "same_account": True, "room": "kitchen",
            "within_window": True, **facts}


def _room(**facts: Any) -> dict[str, Any]:
    return {"room_known": True, "room_has_speaker": False, "has_default_room": True, "private_room": False, "action_kind": "start", "single_speaker": False, "outside": False, **facts}


def _mistake(**facts: Any) -> dict[str, Any]:
    return {"profile": "adult", "guest": False, "lowered": False, "voice_known": True, "perhaps_the_tv": False,
            "private_turn": False, "no_store": False, "count_today": 0, "room": "kitchen", "place": "home", **facts}


def _calendar(**changed: Any) -> dict[str, Any]:
    return {"profile": "adult", "lowered": False, "guest": False, "perhaps_the_tv": False, "shared_room": False,
            "voice_sure": True, "personal": False, "own": False, "private": False, **changed}


RULES: tuple[Rule, ...] = (
    Rule("unsure_wake", "Not sure it was meant", "It heard something like its name, and is not sure that it was meant. What now?",
         "It asks “did you mean me?” when it is in doubt, and stays silent when it was most likely not meant.",
         (("It is in doubt", {"in_band": True}), ("It was most likely not meant", {"in_band": False})),
         (Choice("quiet", "Stay silent when in doubt", "Never asks back. Good with a television in the room; a real request may be missed.",
                 'function decide(facts)\n    return { mode = "silent" }\nend\n'),
          Choice("eager", "Answer when in doubt", "Rather answers once too often than misses you.",
                 'function decide(facts)\n    if facts.in_band then\n        return { mode = "answer" }\n    end\n    return { mode = "silent" }\nend\n')), everyday=True),
    Rule("listening_media", "Music while you speak", "Music or a book plays, and somebody says its name. What happens to the sound?",
         "Music goes down to a quarter, a book is paused. Both come back afterwards.",
         (("Music plays, somebody says its name", {"kind": "music", "room": "kitchen", "source": "wake"}), ("A book plays, somebody presses the button", {"kind": "audiobook", "room": "kitchen", "source": "button"}),
          ("Music plays, the microphone hears speech", {"kind": "music", "room": "kitchen", "source": "speech"})),
         (Choice("pause", "Pause everything", "Music stops too while it listens and speaks.",
                 'function decide(facts)\n    if facts.source == "speech" then\n        return delegate("builtin", facts)\n    end\n    return { action = "pause", percent = 0 }\nend\n'),
          Choice("half", "Music only down to half", "For quiet listeners with good microphones.",
                 'function decide(facts)\n    if facts.kind == "music" and facts.source ~= "speech" then\n        return { action = "volume", percent = 50 }\n    end\n    return delegate("builtin", facts)\nend\n')),
         everyday=True),
    Rule("media_room", "Music without a room", "Somebody asks for music and names no room, and there is no speaker where they are.",
         "It asks which room. If the house has one speaker only, it uses that. From a call or a chat it starts nothing in the house.",
         (("In the kitchen, which has a speaker", _room(room_has_speaker=True)), ("In the hall, which has none", _room()), ("No idea which room it is, and one speaker in the house", _room(room_known=False, single_speaker=True)),
          ("In a private bedroom without a speaker", _room(private_room=True)), ("In a call, from somewhere else", _room(room_known=False, outside=True))),
         (Choice("usual", "Use the usual room", "Never asks: the music starts in the usual room.",
                 'function decide(facts)\n    if facts.has_default_room then\n        return { action = "default_room" }\n    end\n    return { action = "refuse" }\nend\n'),
          Choice("here", "Only where you are", "Music never starts in another room.",
                 'function decide(facts)\n    if facts.room_has_speaker or facts.action_kind ~= "start" then\n        return delegate("builtin", facts)\n    end\n    return { action = "refuse" }\nend\n')),
         everyday=True),
    Rule("ask_first", "Think first, then the answer", "Somebody who likes to be asked first wants to know something. Ask back, or explain?",
         "For people who have it switched on, it asks what they think, and explains the second time.",
         (("Theo wonders about something", {"enabled": True, "in_activity": False, "wondering": True, "asked_previously": False}), ("Theo was asked already", {"enabled": True, "in_activity": False, "wondering": True, "asked_previously": True}),
          ("Maya, who does not want this", {"enabled": False, "in_activity": False, "wondering": True, "asked_previously": False})),
         (Choice("never", "Always just explain", "Switches it off for everybody at once.", 'function decide(facts)\n    return { mode = "none" }\nend\n'),), everyday=True),
    Rule("skill_choice", "When two skills fit", "A title could be a song and a book. Which skill gets it?",
         "The strongest reason wins: you named the kind, you are in the middle of it, or it is in your own collection. Then your order of skills. Then it asks.",
         (("A book you are reading, and a song of that name", {"reasons": {"reading": "in_progress", "music": "catalogue"}, "order": ["music", "reading"]}),
          ("Two that fit equally well, with an order", {"reasons": {"reading": "own", "music": "own"}, "order": ["reading", "music"]}), ("Two that fit equally well, without one", {"reasons": {"reading": "own", "music": "own"}, "order": []})),
         (Choice("ask", "Ask whenever two fit", "Never guesses between two.",
                 'function decide(facts)\n    local fits, last = 0, nil\n    for name, reason in pairs(facts.reasons) do\n        if reason ~= "similar" then\n            fits, last = fits + 1, name\n        end\n    end\n    if fits == 1 then\n        return { choice = last }\n    end\n    return { choice = "ask" }\nend\n'),),
         everyday=True),
    Rule("open_question", "Who may answer its question", "It asked something aloud. Somebody else in the room answers. Does that count?",
         "Yes, whoever answers right away at that microphone.",
         (("The same person answers", _open()), ("A child answers for a parent", _open(speaker_profile="child", same_account=False)), ("Somebody answers much later", _open(within_window=False))),
         (Choice("same", "Only whom it asked", "Somebody else has to ask again themselves.",
                 'function decide(facts)\n    if not facts.same_account then\n        return { allow = false }\n    end\n    return delegate("builtin", facts)\nend\n'),
          Choice("adults", "A child cannot answer for an adult", "Everybody else can.",
                 'function decide(facts)\n    if facts.asked_by_profile == "adult" and facts.speaker_profile ~= "adult" then\n        return { allow = false }\n    end\n    return delegate("builtin", facts)\nend\n')),
         everyday=True),
    Rule("turn_access", "What this voice may do", "Before anything else: who is this, and what may they do now?",
         "What you set under People. An unknown voice may ask questions and set timers. While something plays, a voice it does not know may only ask.",
         (("Maya, an adult it knows", _access()), ("Theo, a child", _access(speaker_person="Theo", speaker_ceiling="child", speaker_caps=CHILD)), ("Somebody it does not know", _access(speaker_state="none", speaker_person=None, speaker_ceiling="unknown", speaker_caps=[], voice_recognized=False)),
          ("A voice it does not know, with a film on", _access(speaker_state="none", speaker_person=None, speaker_ceiling="unknown", speaker_caps=[], playing=True, voice_recognized=False))),
         (Choice("tv_silent", "With a film on, unknown voices get nothing", "Not even an answer.",
                 'function decide(facts)\n    local r = delegate("builtin", facts)\n    if facts.playing and not facts.voice_recognized then\n        r.caps = {}\n    end\n    return r\nend\n'),)),
    Rule("hosted_allowed", "May an online model see this", "Can the words of this request go to a model outside the house?",
         "Only what a known adult says in an ordinary conversation, when nothing private is in it.",
         (("Maya asks something ordinary", {"caps": ADULT, "guest": False, "holds_private": False}), ("Maya, in a private conversation", {"caps": ADULT, "guest": False, "holds_private": True}), ("Theo, a child", {"caps": CHILD, "guest": False, "holds_private": False}),
          ("A guest", {"caps": CHILD, "guest": True, "holds_private": False})),
         (Choice("never", "Nothing to online models", "The second chat model and an online decision model get nothing. The main chat model still answers, wherever it is.", 'function decide(facts)\n    return { allowed = false }\nend\n'),)),
    Rule("hosted_voice", "May an online voice say this", "Can this line be spoken by a voice that is rented online, if one is set up?",
         "Yes, everything. What was to be kept at home is spoken at home where there is a voice there, whatever this says.",
         (("Maya asks something ordinary", {"caps": ADULT, "guest": False, "notice": False}), ("A guest", {"caps": CHILD, "guest": True, "notice": False}),
          ("An alarm rings", {"caps": ADULT, "guest": False, "notice": True})),
         (Choice("never", "Always the voice at home", "Nothing is spoken by a rented voice.", 'function decide(facts)\n    return { allowed = false }\nend\n'),
          Choice("no_notices", "Only in conversation", "Alarms, timers and reminders use the voice at home.",
                 'function decide(facts)\n    if facts.notice then\n        return { allowed = false }\n    end\n    return delegate("builtin", facts)\nend\n'))),
    Rule("model_route", "Which chat model answers", "Which of the two chat models gets this request, and is a warning needed?", "The second one, when it is on and may see the words. A private request without a private model gets a warning first.",
         (("Maya, ordinary", _route()), ("Maya, private", _route(private_turn=True, holds_private=True)), ("Private, and no private model there", _route(private_turn=True, holds_private=True, local_is_private=False)))),
    Rule("memory_reads", "What may be looked up in memory", "May private notes be read for this answer?", "Never for an online model, and only by the person themselves.",
         (("An online model answers", {"use_hosted": True, "viewer_local": False}), ("A model at home answers their own request", {"use_hosted": False, "viewer_local": True}))),
    Rule("memory_visibility", "Who will see what is remembered", "Is this kept for one person, or for the household?", "For the person alone when it was private or said by a teen or child, else for the household.",
         (("An ordinary request", {"private_turn": False, "keeps_to_self": False, "private_context": False}), ("Said in private", {"private_turn": True, "keeps_to_self": False, "private_context": False}), ("A teen", {"private_turn": False, "keeps_to_self": True, "private_context": False})),
         (Choice("own", "Always for the person alone", "Nobody hears what somebody else asked it to remember.", 'function decide(facts)\n    return { visibility = "person" }\nend\n'),)),
    Rule("memory_start", "May this be kept at all", "Before a request is answered: can it be remembered or written down?", "Not when it is off the record, from a guest, or from somebody without that right.",
         (("Maya, ordinary", _start()), ("Off the record", _start(no_store=True)), ("A guest", _start(guest=True)))),
    Rule("memory_keep", "Is it kept in the end", "After the answer: what is really written down?", "What was allowed at the start, if the place where it is kept agrees.",
         (("An ordinary request", _keep()), ("The memory of this room keeps nothing", _keep(zone_can_store=False)))),
    Rule("announce", "May this announcement go out", "Somebody asks to announce something to another room or everybody. Allow it?",
         "Allows short announcements within the rate limit from known residents on non-private, non-TV turns; guests may only announce to the room they are in, and unknown or restricted-lowered voices are denied.",
         (("An adult tells the office dinner is ready", {"speaker_profile": "adult", "speaker_guest": False, "speaker_lowered": False, "speaker_voice_known": True, "perhaps_the_tv": False, "private_turn": False, "asking_room": "kitchen", "target_room": "office", "target_is_asking_room": False, "target_scope": "room", "hour": 18, "minute": 30, "recent_count": 0, "text_chars": 15}),
          ("A private turn tries to announce", {"speaker_profile": "adult", "speaker_guest": False, "speaker_lowered": False, "speaker_voice_known": True, "perhaps_the_tv": False, "private_turn": True, "asking_room": "kitchen", "target_room": "office", "target_is_asking_room": False, "target_scope": "room", "hour": 18, "minute": 30, "recent_count": 0, "text_chars": 15}),
          ("A voice that may be the TV", {"speaker_profile": "unknown", "speaker_guest": False, "speaker_lowered": False, "speaker_voice_known": False, "perhaps_the_tv": True, "private_turn": False, "asking_room": "living room", "target_room": "office", "target_is_asking_room": False, "target_scope": "all", "hour": 21, "minute": 0, "recent_count": 0, "text_chars": 20}))),
    Rule("remind_others", "May this person remind someone else", "Somebody asks to set a reminder for another person. Allow it?",
         "Only an identified, non-lowered adult on a normal (non-private, non-TV) turn may remind someone else.",
         (("An adult on a normal turn", {"profile": "adult", "lowered": False, "guest": False, "child": False, "private_turn": False, "perhaps_the_tv": False}),
          ("A child tries to remind someone else", {"profile": "child", "lowered": False, "guest": False, "child": True, "private_turn": False, "perhaps_the_tv": False}),
          ("A private turn tries to remind someone else", {"profile": "adult", "lowered": False, "guest": False, "child": False, "private_turn": True, "perhaps_the_tv": False}))),
    Rule("books", "Who may open the ebook shelf", "Somebody asks for a book to be read, or how much of it is left. The shelf and the place in the book belong to one person.",
         "Only the grown-up whose book account it is, known by voice, on an ordinary turn; other grown-ups too where the household allows it. Nobody else, and nothing that may be the television.",
         (("Maya asks for the book", _books()), ("Jonas, another grown-up", _books(speaker_is_owner=False)), ("Theo, a child", _books(speaker_profile="child", speaker_child=True)), ("A guest", _books(speaker_profile="guest", speaker_guest=True)),
          ("A voice nobody knows", _books(speaker_profile="unknown", speaker_voice_known=False)), ("Perhaps the television", _books(perhaps_the_tv=True)))),
    Rule("calendar_access", "Who may hear a calendar", "Somebody asks what is on today, tomorrow or this week. Read this calendar to them?",
         "The household's calendars to adults, teens and children. A person's calendar only to that person, recognized by this turn's own voice or device, and one marked private not in a shared room. Nothing to guests, unknown voices, lowered turns, or anything that may be the television.",
         (("Maya hears the family calendar", _calendar()), ("Maya, surely, asks for her own", _calendar(personal=True, own=True)),
          ("The voice may not be Maya's", _calendar(personal=True, own=True, voice_sure=False)), ("Theo asks for Maya's", _calendar(profile="child", personal=True)),
          ("Maya's private one in the kitchen", _calendar(personal=True, own=True, private=True, shared_room=True)), ("A guest", _calendar(profile="guest", guest=True))),
         (Choice("household_only", "Never read a person's own calendar", "Only the household's calendars are read.",
                 'function decide(facts)\n    if facts.personal then\n        return { allowed = false }\n    end\n    return delegate("builtin", facts)\nend\n'),)),
    Rule("list_access", "Who may read or change lists", "Somebody asks to read, add to, tick off, remove from, clear, or undo on a shopping or to-do list. Allow it?",
         "Adults and teens may do everything on lists; children may read, add, and undo (never remove, tick, or clear). Guests, unknown voices, lowered turns, and anything that may be the television are refused.",
         (("Maya reads a list", {"profile": "adult", "lowered": False, "guest": False, "perhaps_the_tv": False, "action": "read"}),
          ("Theo adds an item", {"profile": "child", "lowered": False, "guest": False, "perhaps_the_tv": False, "action": "add"}),
          ("Theo removes an item", {"profile": "child", "lowered": False, "guest": False, "perhaps_the_tv": False, "action": "remove"}),
          ("A lowered turn adds an item", {"profile": "adult", "lowered": True, "guest": False, "perhaps_the_tv": False, "action": "add"}),
          ("Perhaps the television", {"profile": "unknown", "lowered": False, "guest": False, "perhaps_the_tv": True, "action": "add"})),
         (Choice("adults_only", "Only adults may use lists", "Refuses children, teens, guests, unknown voices, lowered turns, and possible TV.",
                 'function decide(facts)\n    if facts.profile == "adult" and not facts.lowered and not facts.guest and not facts.perhaps_the_tv then\n        return delegate("builtin", facts)\n    end\n    return { allowed = false }\nend\n'),)),
    Rule("carried_yes", "Short answer after someone else", "A turn's voice is only assumed (not recognized from this turn, nor a session turn that still sounds like them). Allow high-harm actions or a yes to an open confirmation?",
         "No: ordinary answers and device controls keep working in a private room or on a call wake, but locks, purchases, private memory, and confirmations wait for a voice recognized from this turn (or a session turn that sounds like them).",
         (("Same person, sounds alike", {"how": "session", "alike": True, "kind": "confirm"}),
          ("Follow-up does not sound alike, lock or private memory", {"how": "session", "alike": False, "kind": "high_harm"}),
          ("Follow-up does not sound alike, yes to confirmation", {"how": "session", "alike": False, "kind": "confirm"}),
          ("Unrecognized voice on wake, lock or private memory", {"how": "none", "alike": False, "kind": "high_harm"}),
          ("Name only said, yes to confirmation", {"how": "name", "alike": False, "kind": "confirm"}))),
    Rule("stt_hints", "Own words for speech recognition", "Which word hints may go to this speech-to-text server?",
         "On your home network, shared words and names in settings are sent (not everybody's names on a guest device), and a person's private words only on their own device or room for a known non-guest account. A room microphone with one account counts as such, even if the room is shared. When a device entry configures stt_host, that address overrides what the satellite reports. To an online speech server, nothing is sent until a script chooses that server for hearing. The default servers (wyoming-faster-whisper 3.13.0 and mlx-stt-server with Cohere 2) ignore per-request word hints today; Qwen3-ASR and Whisper through mlx-stt-server accept them as hotwords.",
         (("Speech server at home, shared room", {"on_house_network": True, "private_room": False, "has_private_words": False, "guest_device": False, "account_is_unknown": False, "stt_host": "speech.local"}),
          ("Speech server at home, personal device with private words", {"on_house_network": True, "private_room": True, "has_private_words": True, "guest_device": False, "account_is_unknown": False, "stt_host": "speech.local"}),
          ("Speech server at home, guest device", {"on_house_network": True, "private_room": False, "has_private_words": False, "guest_device": True, "account_is_unknown": False, "stt_host": "speech.local"}),
          ("Speech server at home, unknown single account with private words", {"on_house_network": True, "private_room": True, "has_private_words": True, "guest_device": False, "account_is_unknown": True, "stt_host": "speech.local"}),
          ("Online speech server, personal device with private words", {"on_house_network": False, "private_room": True, "has_private_words": True, "guest_device": False, "account_is_unknown": False, "stt_host": "stt.example.com"})),
         (Choice("none", "Send no words at all", "Switches off word hints everywhere, including on your home network.",
                 'function decide(facts)\n    return { send_household = false, send_names = false, send_private = false, send_unknown_names = false }\nend\n'),)),
    Rule("alarm_stop", "Who may stop an alarm", "An alarm rings, and somebody in the room says stop or snooze.",
         "Anybody in the room may, as with an alarm clock. A voice that may be the television, without a wake word, only puts it off: it rings again after five minutes, at most twice.",
         (("Its owner says stop", {"profile": "adult", "own": True, "perhaps_the_tv": False, "woke": False, "snooze": False, "quieted": 0}),
          ("A child in the room says stop", {"profile": "child", "own": False, "perhaps_the_tv": False, "woke": False, "snooze": False, "quieted": 0}),
          ("Perhaps the television says stop", {"profile": "unknown", "own": False, "perhaps_the_tv": True, "woke": False, "snooze": False, "quieted": 0}),
          ("Perhaps the television, for the third time", {"profile": "unknown", "own": False, "perhaps_the_tv": True, "woke": False, "snooze": False, "quieted": 2})),
         (Choice("owner", "Only whoever set it", "For others in the room it is put off for five minutes and rings again.",
                 'function decide(facts)\n    if facts.own then\n        return delegate("builtin", facts)\n    end\n    return { action = "quiet" }\nend\n'),
          Choice("anybody", "Any voice at all", "Also what may be the television ends it.",
                 'function decide(facts)\n    return { action = "end" }\nend\n')), everyday=True),
    Rule("mistake_capture", "Saving a marked moment", "Somebody says “that was wrong”. Save the turn before so the house can learn from it?",
         "Known adults and teens are saved with their words; children are counted and saved without words; guests and unknown voices are not saved. Private and off-the-record turns are never saved whatever this rule says.",
         (("An adult says that was wrong", _mistake()),
          ("A child says that was wrong", _mistake(profile="child")),
          ("A guest says that was wrong", _mistake(profile="guest", guest=True, voice_known=False)),
          ("Off the record", _mistake(no_store=True))),
         (Choice("never", "Never save marked moments", "Disables saving moments for everybody.",
                 'function decide(facts)\n    return { mode = "none", daily_limit = 0 }\nend\n'),
          Choice("adults_only", "Only adults, never children or teens", "Only known adults may save moments.",
                 'function decide(facts)\n    if facts.profile == "adult" then\n        return delegate("builtin", facts)\n    end\n    return { mode = "none", daily_limit = 0 }\nend\n'))),
)
BY_NAME = {r.name: r for r in RULES}
# These decide who may do what, what is kept and which model hears it. A script for them is the owner's, on the page.
OWNERS = tuple(r.name for r in RULES if not r.everyday)
