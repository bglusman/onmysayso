"""The system prompt names the access identity for a recognized user, never for a guest."""
import time
from types import SimpleNamespace

import pytest

from librarian_memory.memory import Event, LogMemory, MemoryPolicy, Viewer
from librarian_tools.agent import Agent, speaker_note


def _prompt(viewer: Viewer) -> str:
    agent = Agent(None, None, MemoryPolicy(LogMemory(":memory:")), assistant=None, user=viewer.profile, guest=viewer.guest)
    return agent.system_prompt(viewer, "who am I", SimpleNamespace(ms={}), hosted=False)


def test_prompt_names_the_access_identity_and_how_it_is_known():
    prompt = _prompt(Viewer("Alice", local=True))
    assert "Current user identity from the access policy: Alice." in prompt
    assert "from the account or device they use. You were told nothing about their voice" in prompt


def SpeakerVoice(how, why=None, nearest=None, saved=()):
    return SimpleNamespace(how=how, why=why, nearest=nearest, saved=saved)


@pytest.mark.parametrize("voice, says", [
    (SpeakerVoice("voice", saved=("alice", "bob")), "matches the voice saved for them"),
    (SpeakerVoice("short_reply", saved=("alice", "bob")), "recognized just before"),
    (SpeakerVoice("name", saved=("alice", "bob")), "still learning how they sound"),
    (SpeakerVoice("none", "too_short", "bob", ("alice", "bob")), "too little was said to tell. It sounds most like Bob"),
    (SpeakerVoice("session", nearest="alice", saved=("alice", "bob")), "you recognized them by their voice a moment ago"),
])
def test_the_model_is_told_how_the_speaker_is_known_and_a_hosted_one_or_a_guest_gets_no_names(voice, says):
    def prompt(hosted, guest):
        agent = Agent(None, None, MemoryPolicy(LogMemory(":memory:")), assistant=SimpleNamespace(speaker_voice=voice), user="Alice", guest=guest)
        return agent.system_prompt(Viewer("Alice", local=not hosted, guest=guest), "who am I", SimpleNamespace(ms={}), hosted=hosted)

    own = prompt(False, False)
    assert says in own and "Voices saved on this device: Alice, Bob." in own
    for other in (prompt(True, False), prompt(False, True)):
        assert says.partition(". It sounds")[0] in other
        assert "Alice" not in other and "Bob" not in other


@pytest.mark.parametrize("voice, says, never", [
    (SpeakerVoice("none", "too_short", None, ("alice",)), ["heard too little", "a full sentence", "never say that you have no voice saved"], []),
    (SpeakerVoice("none", "too_short", "bob", ("alice", "bob")), ["you think it is Bob but are not sure. Then ask them to say a full sentence"], ["heard too little"]),
    (SpeakerVoice("none", "not_alike", "bob", ("alice", "bob")), ["you think it is Bob but are not sure", "never say that you have no voice saved"], ["full sentence"]),
    (SpeakerVoice("none", "nobody_saved"), ["no voice is saved on this device yet"], ["never say that you have no voice saved"]),
])
def test_an_unclear_voice_is_told_as_it_is(voice, says, never):
    note = speaker_note(voice, names=True)
    assert all(s in note for s in says) and not any(s in note for s in never)


def test_a_prompt_that_may_go_to_a_hosted_model_leaves_the_name_out():
    viewer = Viewer("Alice", local=False)
    agent = Agent(None, None, MemoryPolicy(LogMemory(":memory:")), assistant=None, user="Alice")
    for kwargs in ({"hosted": True}, {}):  # leaving the choice out means hosted
        assert "Alice" not in agent.system_prompt(viewer, "who am I", SimpleNamespace(ms={}), **kwargs)
    assert "Alice" in agent.system_prompt(viewer, "who am I", SimpleNamespace(ms={}), hosted=False)


def test_the_agent_run_sends_the_name_only_when_no_hosted_model_is_in_the_order():
    class Llm:
        name = "x"

        def __init__(self):
            self.prompts = []

        def chat(self, messages, tools):
            self.prompts.append(messages[0]["content"])
            yield "text", "ok"

    for hosted_present, private, name_expected in ((True, False, False), (True, True, True), (False, False, True)):
        hosted, local = (Llm() if hosted_present else None), Llm()
        agent = Agent(hosted, local, MemoryPolicy(LogMemory(":memory:")), assistant=SimpleNamespace(), user="Alice")
        list(agent.run("hello", private, SimpleNamespace(ms={}, route={}, notes=[], tool_results=[])))
        sent = (local if private or hosted is None else hosted).prompts[0]
        assert ("Alice" in sent) is name_expected, (hosted_present, private)


def test_guest_prompt_does_not_name_an_identity():
    assert "Current user identity" not in _prompt(Viewer("household", local=True, guest=True))


def _prompt_with(assistant: object) -> str:
    viewer = Viewer("Alice", local=True)
    agent = Agent(None, None, MemoryPolicy(LogMemory(":memory:")), assistant=assistant, user="Alice")
    return agent.system_prompt(viewer, "what lights can you control", SimpleNamespace(ms={}))


def test_prompt_does_not_say_the_office_light_is_the_only_device_when_home_assistant_exists():
    prompt = _prompt_with(SimpleNamespace(home=object()))
    assert "home_assistant" in prompt
    assert "only device" not in prompt and "only control one light" not in prompt.replace("never say you can only", "")


def test_prompt_keeps_the_office_only_rule_without_home_assistant():
    assert "only device you may switch is the office light" in _prompt_with(SimpleNamespace(home=None))


def test_what_was_said_in_an_earlier_conversation_is_dated():
    memory = MemoryPolicy(LogMemory(":memory:"))
    memory.append(Event("old", "Alice", "remember", "the porch light is at 10 percent", ts=time.mktime((2026, 3, 2, 8, 5, 0, 0, 0, -1))))
    memory.flush()
    agent = Agent(None, None, memory, assistant=None, user="Alice")
    prompt = agent.system_prompt(Viewer("Alice", local=True), "is the porch light on", SimpleNamespace(ms={}))
    assert "maybe not now: (Monday March 2, 8:05 AM) the porch light is at 10 percent" in prompt
