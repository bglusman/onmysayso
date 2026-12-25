"""Pipeline glue with fake models: routing to skills, privacy, fallbacks, never crashing a turn."""

import numpy as np

from onmysayso_tools.ha import OFFICE_LIGHTS, HaClient
from ptt_demo.pipeline import Assistant, Components
from onmysayso_router.hedged import HedgedRouter
from onmysayso_router.route import RouteResult, extract_params

AUDIO = np.zeros(16000, np.float32)


class Rules:
    """Keyword router standing in for Jev / llama3.2."""

    def __init__(self, name, fail=False):
        self.name, self.fail, self.calls = name, fail, []

    def route(self, text):
        self.calls.append(text)
        if self.fail:
            raise RuntimeError("down")
        t = text.lower()
        skill = ("timer" if "timer" in t else "ha_device" if "light" in t else
                 "fact_lookup" if "weather" in t else None)
        return RouteResult(skill, {skill or "timer": 0.9 if skill else 0.1}, extract_params(skill, text), False, 1)


class LLM:
    def __init__(self, name, fail=False):
        self.name, self.fail, self.calls = name, fail, []

    def stream(self, text):
        self.calls.append(text)
        if self.fail:
            raise RuntimeError("llm down")
        yield from ["Octopuses have ", "three hearts. ", "Neat!"]


class Sink:
    def __init__(self):
        self.out = []

    def start(self, sr):
        self.cur = []

    def write(self, a):
        self.cur.append(a)

    def finish(self, tag):
        self.out.append((tag, len(self.cur)))


def make(text, hosted_fail=False, llm_fail=False, stt_fail=False):
    hosted, local = Rules("hosted", hosted_fail), Rules("local")
    llm, local_llm = LLM("hosted", llm_fail), LLM("local")

    def stt(x):
        if stt_fail:
            raise RuntimeError("stt down")
        return text, {"filter": "ok", "raw": text}
    sink = Sink()
    c = Components(stt=stt, stt_fallback=lambda x: (text, {"filter": "ok"}),
                   router=HedgedRouter("hedged", hosted, local, 1.0), llm=llm, local_llm=local_llm,
                   tts=(24000, lambda s: iter([np.zeros(10, np.float32)])), sink=sink, ha=HaClient(token=None),
                   timer_scale=0.001)
    return Assistant(c), hosted, local, llm, local_llm, sink


def test_office_light_goes_to_ha_dry_run():
    a, *_ = make("Librarian, turn on the office light.")
    t = a.turn(AUDIO, "light")
    assert t.action == "light" and "dry run" in t.reply
    assert a.c.ha.calls == [{"method": "POST", "path": "/api/services/light/turn_on",
                             "body": {"entity_id": next(iter(OFFICE_LIGHTS))}, "dry_run": True}]
    assert t.command == "turn on the office light."


def test_kitchen_light_is_refused_without_ha_call():
    a, *_ = make("turn on the kitchen light")
    t = a.turn(AUDIO, "k")
    assert t.action == "say" and a.c.ha.calls == []


def test_timer_is_real_and_announces():
    a, _, _, _, _, sink = make("set a timer for one minute")
    t = a.turn(AUDIO, "timer")
    assert t.reply == "Timer set for 1 minute."
    assert a.timers.wait(2)
    assert a.timers.fired == ["1 minute"] and sink.out[-1][0] == "timer_done"


def test_open_question_goes_to_hosted_llm_with_timings():
    a, _, _, llm, local_llm, _ = make("why do octopuses have three hearts")
    t = a.turn(AUDIO, "open")
    assert t.action == "llm" and llm.calls and not local_llm.calls
    assert t.route["llm"] == "hosted"
    assert {"stt", "router", "first_token", "tts_first_audio", "total_first_audio"} <= set(t.ms)


def test_private_keeps_router_and_llm_local():
    a, hosted, local, llm, local_llm, _ = make("private question: what gift should I get my wife")
    t = a.turn(AUDIO, "priv")
    assert t.private and hosted.calls == [] and llm.calls == []
    assert local.calls and local_llm.calls and t.route["used"] == "local"


def test_hosted_failures_fall_back_to_local():
    a, _, _, _, local_llm, _ = make("why is the sky blue", hosted_fail=True, llm_fail=True)
    t = a.turn(AUDIO, "fb")
    assert t.route["used"] == "local" and local_llm.calls and t.reply.startswith("Octopuses")


def test_stt_failure_uses_fallback_and_turn_never_raises():
    a, *_ = make("what's the weather", stt_fail=True)
    t = a.turn(AUDIO, "w")
    assert t.action == "weather" and any("stt fallback" in n for n in t.notes)
    a.c.router = None  # break the router completely: still answers via the LLM
    t = a.turn(AUDIO, "broken")
    assert t.action == "llm" and t.reply


def test_empty_transcript_says_sorry():
    a, *_ = make("")
    assert a.turn(AUDIO, "e").reply == "Sorry, I didn't catch that."


def test_missing_router_params_are_filled_by_rules():
    a, hosted, *_ = make("turn on the office light")
    hosted.route = lambda text: RouteResult("ha_device", {"ha_device": 1.0}, {"device": "light"}, False, 1)
    t = a.turn(AUDIO, "p")
    assert t.action == "light" and t.route["params"]["action"] == "on"


def _voices(a, hosted_fail=False):
    """Swap in a recording hosted voice and a recording local voice."""
    used = []

    def hosted(s):
        used.append("hosted")
        if hosted_fail:
            raise OSError("429")
        yield np.zeros(10, np.float32)

    def local(s):
        used.append("local")
        yield np.zeros(10, np.float32)
    a.c.tts, a.c.tts_local = (24000, hosted), (24000, local)
    return used


def test_private_turn_speaks_with_local_voice():
    a, *_ = make("Librarian, privately tell me a joke.")
    used = _voices(a)
    a.turn(AUDIO, "private")
    assert used and set(used) == {"local"}


def test_normal_turn_speaks_with_hosted_voice():
    a, *_ = make("Librarian, tell me a joke.")
    used = _voices(a)
    a.turn(AUDIO, "joke")
    assert used and set(used) == {"hosted"}


def test_hosted_voice_failure_falls_back_to_local():
    a, *_ = make("Librarian, tell me a joke.")
    used = _voices(a, hosted_fail=True)
    t = a.turn(AUDIO, "joke")
    assert used[:2] == ["hosted", "local"] and any("tts fallback" in n for n in t.notes)
    assert "tts_first_audio" in t.ms


def test_private_turn_keeps_a_local_chosen_voice():
    a, *_ = make("Librarian, privately tell me a joke.")
    used = _voices(a)
    a.c.tts_hosted = False  # the chosen voice is already local (e.g. a clone): private does not change it
    a.turn(AUDIO, "private")
    assert used and set(used) == {"hosted"}


def test_local_voice_failure_uses_emergency_voice_and_logs_it_loudly(capsys):
    a, *_ = make("Librarian, tell me a joke.")
    used = _voices(a, hosted_fail=True)
    a.c.tts_hosted, a.c.tts_local_name = False, "chatterbox-turbo"
    t = a.turn(AUDIO, "joke")
    assert used[:2] == ["hosted", "local"]
    assert any("tts fallback (chatterbox-turbo)" in n for n in t.notes)
    assert "EMERGENCY TTS FALLBACK to chatterbox-turbo" in capsys.readouterr().out


def test_hands_free_confirm_drops_turns_without_the_wake_word():
    a, hosted, local, _, _, sink = make("the library and the barbarian")
    t = a.turn(AUDIO, "hf", require_wake=True)
    assert t.action == "no_wake" and t.reply == "" and sink.out == []
    assert hosted.calls == [] and local.calls == []


def test_hands_free_confirm_accepts_the_plural_mishearing():
    a, *_ = make("Librarians, turn on the office light.")
    t = a.turn(AUDIO, "hf", require_wake=True)
    assert t.action == "light" and t.command == "turn on the office light."
    assert a.speaking == 0


class Hallucinating(Rules):
    """Router that reproduces the hands-free run: free-form device names and a made-up timer duration."""

    def route(self, text):
        r = super().route(text)
        if r.skill == "ha_device":
            r.params = {"device": "office light", "action": "on"}
        if r.skill == "timer":
            r.params = {"duration_s": 3600}
        return r


def make_hallucinating(text):
    a, *rest = make(text)
    a.c.router = HedgedRouter("hedged", Hallucinating("hosted"), Hallucinating("local"), 1.0)
    return a


def test_router_device_name_office_light_still_switches_the_office_light():
    a = make_hallucinating("turn on the office light")
    t = a.turn(AUDIO, "light")
    assert t.action == "light" and "dry run" in t.reply
    assert a.c.ha.calls[0]["body"] == {"entity_id": next(iter(OFFICE_LIGHTS))}


def test_timer_question_answers_without_setting_a_timer():
    a = make_hallucinating("how long is left on the timer?")
    t = a.turn(AUDIO, "q")
    assert t.action == "timer" and a.timers.pending == 0
    assert "no timers" in t.reply.lower()
    a.timers.set(600, "pasta")
    t = a.turn(AUDIO, "q2")
    # The timer is read back a moment after it is set, so under load it may already say 9 minutes 59 seconds.
    assert a.timers.pending == 1 and ("10 minutes" in t.reply or "9 minutes" in t.reply)


def test_timer_list_names_each_timer():
    a, *_ = make("what timers do I have")
    a.timers.set(600, "pasta")
    a.timers.set(60)
    t = a.turn(AUDIO, "list")
    assert a.timers.pending == 2 and "2 timers" in t.reply and "pasta" in t.reply


# ------------------------------------------------------------------ STT chosen before audio leaves


def stt_pair(a):
    calls = []
    a.c.stt = lambda x: (calls.append("hosted"), ("hello", {"filter": "ok"}))[1]
    a.c.stt_fallback = lambda x: (calls.append("local"), ("hello", {"filter": "ok"}))[1]
    a.c.stt_hosted = True
    return calls


def test_private_or_off_the_record_default_or_guest_forces_local_stt():
    from onmysayso_memory.memory import Privacy
    for kw in ({"privacy": Privacy(device_mode="off_the_record")}, {"privacy": Privacy(user_mode="private")},
               {"guest": True}):
        a, *_ = make("hello")
        for k, v in kw.items():
            setattr(a.c, k, v)
        calls = stt_pair(a)
        a.turn(AUDIO, "s")
        assert calls == ["local"], kw


def test_normal_turn_keeps_the_chosen_stt():
    a, *_ = make("hello")
    calls = stt_pair(a)
    a.turn(AUDIO, "s")
    assert calls == ["hosted"]


def test_local_only_turn_without_local_stt_sends_nothing():
    from onmysayso_memory.memory import Privacy
    a, *_ = make("hello")
    calls = stt_pair(a)
    a.c.stt_fallback, a.c.privacy = None, Privacy(user_mode="private")
    used = []
    a.c.tts_local = (24000, lambda s: used.append("local") or iter([np.zeros(1)]))
    a.c.tts = (24000, lambda s: used.append("hosted") or iter([np.zeros(1)]))
    t = a.turn(AUDIO, "s")
    assert calls == [] and t.reply == "Sorry, something went wrong." and used == ["local"]
