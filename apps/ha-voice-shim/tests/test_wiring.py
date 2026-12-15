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
    assert fp.tools.names == ("get_time", "weather", "memory_search", "remember")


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
