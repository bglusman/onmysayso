import sys
from pathlib import Path

import pytest

# Some tests share fakes from sibling test modules (``from test_pipeline import make``); test dirs have no
# __init__.py (import-mode=importlib), so put this dir on the path for those imports.
sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture(autouse=True)
def _close_hedged_router_pools(monkeypatch):
    """Shut down HedgedRouter thread pools created during a test so no non-daemon worker threads leak."""
    from onmysayso_router.hedged import HedgedRouter

    created = []
    orig_init = HedgedRouter.__init__

    def _tracked_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        created.append(self)

    monkeypatch.setattr(HedgedRouter, "__init__", _tracked_init)
    try:
        yield
    finally:
        for router in created:
            router.local_pool.shutdown(wait=True)
            router.hosted_pool.shutdown(wait=True)


@pytest.fixture(autouse=True)
def _stop_timers(monkeypatch):
    """Stop timers a test set: one left running rings during a later test and prints into its captured output."""
    from onmysayso_tools.logic import TimerManager

    threads = []
    orig_set = TimerManager.set

    def _tracked_set(self, *args, **kwargs):
        tid = orig_set(self, *args, **kwargs)
        thread = self._timers.get(tid)
        if thread is not None:
            threads.append(thread)
        return tid

    monkeypatch.setattr(TimerManager, "set", _tracked_set)
    yield
    for thread in threads:
        thread.cancel()
        thread.join()
