"""ChoiceRouter: gemini choice alone with a short budget, private turns local only (hosted mocked)."""

import threading
import time

import pytest
from onmysayso_router.hedged import ChoiceRouter
from onmysayso_router.route import RouteResult


class Mock:
    name = "mock"

    def __init__(self, delay=0.0, boom=None):
        self.delay, self.boom, self.calls = delay, boom, []

    def route(self, text):
        self.calls.append(text)
        time.sleep(self.delay)
        if self.boom:
            raise self.boom
        return RouteResult("time", {"time": 0.9}, {}, False, 1.0)


def test_hit_is_labelled_gemini_choice():
    r = ChoiceRouter(Mock(), None, 0.5).route("what time is it")
    assert (r.used, r.result.skill) == ("gemini-choice", "time")


def test_timeout_raises_so_the_caller_falls_through():
    router = ChoiceRouter(Mock(delay=0.5), Mock(), 0.05)
    try:
        with pytest.raises(TimeoutError):
            router.route("hi")
    finally:
        router.pool.shutdown(wait=True)


def test_error_propagates():
    router = ChoiceRouter(Mock(boom=RuntimeError("x")), Mock(), 0.5)
    try:
        with pytest.raises(RuntimeError):
            router.route("hi")
    finally:
        router.pool.shutdown(wait=True)


def test_private_uses_local_and_never_hosted():
    hosted, local = Mock(), Mock()
    r = ChoiceRouter(hosted, local, 0.5).route("secret", private=True)
    assert r.used == "local" and hosted.calls == [] and local.calls == ["secret"]


def test_private_without_local_raises_not_hosted():
    hosted = Mock()
    with pytest.raises(RuntimeError):
        ChoiceRouter(hosted, None, 0.5).route("secret", private=True)
    assert hosted.calls == []


def test_hung_calls_fill_the_slots_then_fail_fast_and_recover():
    gate = threading.Event()
    finished = 0
    done_ev = threading.Event()
    lock = threading.Lock()

    class GatedMock(Mock):
        def route(self, text):
            nonlocal finished
            self.calls.append(text)
            if not gate.is_set():
                gate.wait(5.0)
            try:
                return RouteResult("time", {"time": 0.9}, {}, False, 1.0)
            finally:
                with lock:
                    finished += 1
                    if finished == 4:
                        done_ev.set()

    router = ChoiceRouter(GatedMock(), None, 0.02)
    try:
        for _ in range(4):
            with pytest.raises(TimeoutError):
                router.route("hi")
        with pytest.raises(RuntimeError, match="busy"):
            router.route("hi")
        assert len(router.hosted.calls) == 4
        gate.set()
        assert done_ev.wait(5.0)
        assert router.route("hi").used == "gemini-choice"
    finally:
        gate.set()
        router.pool.shutdown(wait=True)
