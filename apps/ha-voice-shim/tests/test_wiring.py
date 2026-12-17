"""build_fastpath uses the demo's router config and never needs the network in tests."""

import threading

from ha_voice_shim import fastpath


def test_off_mode_builds_no_fast_path():
    assert fastpath.build_fastpath("off", timeout=1.5, omlx_base="http://x", model="m") is None


def test_hedged_wiring_matches_the_demo(monkeypatch, tmp_path, kit):
    import librarian_router.factory as fac
    built = {}
    monkeypatch.setattr(fac, "make_hosted_router", lambda: built.setdefault("hosted", kit.FakeRouter()))
    monkeypatch.setattr(fac, "make_local_router", lambda model, base, fb, backup=None: built.setdefault(
        "local", type("L", (), {"route": lambda s, t: None})()) if (built.update(local_args=(model, base, fb)) or True) else None)
    fp = fastpath.build_fastpath("hedged", timeout=1.5, omlx_base="http://omlx:1", model="Qwen",
                                 log_path=tmp_path / "r.jsonl", ha=kit.FakeHA(), memory_db=tmp_path / "m.sqlite")
    for t in threading.enumerate():
        if t.name == "router-build":
            t.join(5)
    assert fp.router.mode == "hedged" and fp.router.timeout == 1.5 and fp.router.hosted is built["hosted"]
    assert built["local_args"] == ("Qwen", "http://omlx:1", None)
    assert fp.tools.base_names == ("get_time", "weather", "memory_search", "remember")
    assert fp.tools.names == fp.tools.base_names + ("set_timer", "query_timer", "list_timers", "cancel_timer")


def test_missing_hosted_credentials_leave_a_local_only_router(monkeypatch, tmp_path, kit):
    import librarian_router.factory as fac

    def no_key():
        raise RuntimeError("OPENCODE_GO_API_KEY not set")
    monkeypatch.setattr(fac, "make_hosted_router", no_key)
    monkeypatch.setattr(fac, "make_local_router", lambda *a, **k: type("L", (), {"route": lambda s, t: None})())
    fp = fastpath.build_fastpath("hedged", timeout=1.5, omlx_base="http://omlx:1", model="Qwen",
                                 log_path=tmp_path / "r.jsonl", ha=kit.FakeHA(), memory_db=tmp_path / "m.sqlite")
    for t in threading.enumerate():
        if t.name == "router-build":
            t.join(5)
    assert fp.router.hosted is None and fp.router.local is not None


def test_local_mode_never_builds_the_hosted_router(monkeypatch, tmp_path, kit):
    import librarian_router.factory as fac

    def hosted():
        raise AssertionError("local mode must not build or call hosted Jev")
    monkeypatch.setattr(fac, "make_hosted_router", hosted)
    monkeypatch.setattr(fac, "make_local_router", lambda *a, **k: type("L", (), {"route": lambda s, t: None})())
    fp = fastpath.build_fastpath("local", timeout=1.5, omlx_base="http://omlx:1", model="Qwen",
                                 log_path=tmp_path / "r.jsonl", ha=kit.FakeHA(), memory_db=tmp_path / "m.sqlite")
    for t in threading.enumerate():
        if t.name == "router-build":
            t.join(5)
    assert fp.router.mode == "local" and fp.router.hosted is None


def _stub_local(monkeypatch, built):
    import librarian_router.factory as fac

    class Local:
        def route(self, text):
            built.setdefault("local_calls", []).append(text)
    monkeypatch.setattr(fac, "make_local_router", lambda *a, **k: Local())


def test_gemini_choice_wiring_uses_the_frozen_v4_router_and_a_400ms_budget(monkeypatch, tmp_path, kit):
    import librarian_router.factory as fac
    from librarian_router.hedged import ChoiceRouter

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "test-key-not-real")

    def no_jev():
        raise AssertionError("gemini-choice must not build Jev")
    monkeypatch.setattr(fac, "make_hosted_router", no_jev)
    _stub_local(monkeypatch, {})
    fp = fastpath.build_fastpath("hedged", timeout=1.5, omlx_base="http://omlx:1", model="Qwen",
                                 log_path=tmp_path / "r.jsonl", ha=kit.FakeHA(), memory_db=tmp_path / "m.sqlite",
                                 router="gemini-choice")
    for t in threading.enumerate():
        if t.name == "router-build":
            t.join(5)
    r = fp.router
    assert isinstance(r, ChoiceRouter) and r.timeout == 0.4 and r.local is not None
    assert (r.hosted.variant, r.hosted.tau, r.hosted.nu) == ("v4", 0.7, 0.1)
    assert fp.mode == "gemini-choice"


def test_default_router_is_still_jev_hedged(monkeypatch, tmp_path, kit):
    import librarian_router.factory as fac
    monkeypatch.setattr(fac, "make_hosted_router", lambda: kit.FakeRouter())
    _stub_local(monkeypatch, {})
    fp = fastpath.build_fastpath("hedged", timeout=1.5, omlx_base="http://omlx:1", model="Qwen",
                                 log_path=tmp_path / "r.jsonl", ha=kit.FakeHA(), memory_db=tmp_path / "m.sqlite")
    for t in threading.enumerate():
        if t.name == "router-build":
            t.join(5)
    assert fp.router.mode == "hedged" and fp.mode == "hedged"


def test_unknown_router_is_rejected(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        fastpath.build_fastpath("hedged", timeout=1.5, omlx_base="http://x", model="m", router="nope")


def test_gemini_choice_without_credentials_keeps_private_turns_local(monkeypatch, tmp_path, kit):
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.setattr("librarian_providers.opencode_go._key_from_env", lambda: (_ for _ in ()).throw(RuntimeError("no key")))
    _stub_local(monkeypatch, {})
    fp = fastpath.build_fastpath("hedged", timeout=1.5, omlx_base="http://omlx:1", model="Qwen",
                                 log_path=tmp_path / "r.jsonl", ha=kit.FakeHA(), memory_db=tmp_path / "m.sqlite",
                                 router="gemini-choice")
    for t in threading.enumerate():
        if t.name == "router-build":
            t.join(5)
    assert fp.router.hosted is None and fp.router.local is not None
