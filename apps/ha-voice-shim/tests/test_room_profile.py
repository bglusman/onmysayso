"""A room request's ``user`` field names the profile of the account that spoke; the shim may only lower the turn with it."""

import json

import pytest
from librarian_voice.speakerid.access import PROFILES, DeviceProfile, IdentityConfig, TurnAccess, device_access

from ha_voice_shim import server
from ha_voice_shim.identity import IdentityRuntime


def ask(monkeypatch, user="__absent__", identity=None, extra=None):
    seen = {}

    def fake_run_llm(body, upstream, model, fast, turn, room=False, access=None):
        seen["access"], seen["room"] = access, room
        return {"role": "assistant", "content": "ok"}

    monkeypatch.setattr(server, "run_llm", fake_run_llm)
    body = {"messages": [{"role": "user", "content": "what time is it"}], **(extra or {})}
    if user != "__absent__":
        body["user"] = user
    server.openai_chat(body, lambda b: {}, "m", None, identity)
    return seen["access"]


@pytest.mark.parametrize("name", ["adult", "teen", "child", "guest", "unknown"])
def test_a_named_profile_lowers_the_room_turn_to_that_profile_within_the_shared_channel(monkeypatch, name):
    a = ask(monkeypatch, name)
    assert a.profile == name and a.caps == PROFILES[name] & DeviceProfile.SHARED.ceiling


@pytest.mark.parametrize("bad", ["__absent__", None, "", "root", "ADULTS", 7, ["adult"], {"a": 1}])
def test_a_missing_or_garbage_profile_is_unknown_never_the_device_default(monkeypatch, bad):
    a = ask(monkeypatch, bad)
    assert a.profile == "unknown" and a.caps == PROFILES["unknown"]


def test_a_profile_never_raises_a_stricter_device(monkeypatch):
    ident = IdentityRuntime(IdentityConfig(device_profile=DeviceProfile.CHILD))
    a = ask(monkeypatch, "adult", identity=ident)
    assert a.profile == "adult" and a.caps == PROFILES["child"]  # named adult, but the device is a child's: caps only intersect
    assert not a.caps & ~PROFILES["child"]


def test_a_room_turn_cannot_be_restored_or_pass_for_the_device_itself(monkeypatch):
    a = ask(monkeypatch, "adult")
    assert a.basis == "request_profile" and not a.certain_adult


def test_an_adult_room_turn_holds_no_high_harm_capability_and_is_not_the_device_owner(monkeypatch):
    from librarian_voice.speakerid.access import HIGH_HARM

    from ha_voice_shim.identity import acts_as_device_owner
    a = ask(monkeypatch, "adult")
    assert a.profile == "adult" and a.device_profile == DeviceProfile.SHARED
    assert not a.caps & HIGH_HARM and a.caps == PROFILES["adult"] & DeviceProfile.SHARED.ceiling
    assert not acts_as_device_owner(a)


def test_the_ollama_endpoint_is_not_a_room_and_ignores_the_field(monkeypatch):
    seen = {}

    def fake_run_llm(body, upstream, model, fast, turn, room=False, access=None):
        seen["access"], seen["room"] = access, room
        return {"role": "assistant", "content": "ok"}

    monkeypatch.setattr(server, "run_llm", fake_run_llm)
    server.chat({"messages": [{"role": "user", "content": "hi"}], "user": "child"}, lambda b: {}, "m")
    assert seen["access"] is None and seen["room"] is False


def test_the_helper_accepts_a_turn_access_base_and_only_intersects():
    base = device_access(IdentityConfig()).lower_to("teen", "voice_lower")
    out = server.room_access(base, "adult")
    assert out.caps == base.caps and isinstance(out, TurnAccess)


# ---- with a real fast path: what the route log and Hermes see for a room turn

def room_body(text, user="adult"):
    return {"user": user, "messages": [{"role": "user", "content": text}]}


def up(body):
    return {"choices": [{"message": {"content": "fine"}}]}


@pytest.mark.parametrize("profile", ["adult", "teen", "child", "unknown", None])
def test_a_room_turn_logs_no_utterance_text_whatever_profile_it_names(make_fast, kit, profile):
    fp = make_fast(kit.FakeRouter(None))
    server.openai_chat(room_body("what is the capital of france", profile), up, "Q", fp)
    row = kit.rows(fp)[0]
    assert row["text"] is None and row["reply"] is None and "france" not in json.dumps(row)


def test_a_refused_spoken_directive_in_an_adult_room_turn_is_refused_and_logged_without_its_text(make_fast, kit):
    fp = make_fast(kit.FakeRouter(None))
    fp.identity = IdentityRuntime(IdentityConfig(), device="room")  # the shipped default (mode off) is enough to refuse
    out = server.openai_chat(room_body("use Gemini for this", "adult"), up, "Q", fp)
    assert out["choices"][0]["message"]["content"] == server.DIRECTIVE_REFUSED
    rows_ = kit.rows(fp)
    assert rows_ and all(r["text"] is None and "Gemini" not in json.dumps(r) for r in rows_)
    row = rows_[0]  # the same room redaction as any other room turn: no name, no utterance-derived id, private
    assert row["user"] == "room" and row["conversation_id"] is None and row["privacy_mode"] == "private"


def test_hermes_is_never_asked_for_a_room_turn_even_an_adult_one(make_fast, kit):
    from ha_voice_shim.hermes import HermesBackend
    seen = []
    h = HermesBackend(lambda q: seen.append(q) or "hermes says hi", ("ask hermes",), 1.0)
    for profile in ("adult", "teen", None):
        fp = make_fast(kit.FakeRouter(None))
        out = server.chat({"messages": [{"role": "user", "content": "ask Hermes what is a cat"}]}, up, "Q", fp, h,
                          actuate=False, profile=profile)
        assert "hermes says hi" not in out["message"]["content"]
    assert seen == []
