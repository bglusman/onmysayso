"""The system prompt names the access identity for a recognized user, never for a guest."""
from types import SimpleNamespace

from librarian_memory.memory import LogMemory, MemoryPolicy, Viewer
from librarian_tools.agent import Agent


def _prompt(viewer: Viewer) -> str:
    agent = Agent(None, None, MemoryPolicy(LogMemory(":memory:")), assistant=None, user=viewer.profile, guest=viewer.guest)
    return agent.system_prompt(viewer, "who am I", SimpleNamespace(ms={}), hosted=False)


def test_prompt_names_the_access_identity_and_disclaims_voice_identity():
    prompt = _prompt(Viewer("Alice", local=True))
    assert "Current user identity from the access policy: Alice." in prompt
    assert "does not establish the speaker's voice identity" in prompt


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
