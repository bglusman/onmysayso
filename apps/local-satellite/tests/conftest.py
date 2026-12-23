import asyncio
import inspect
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
# The end-to-end test runs the real core with the LiveKit agent's fixture (fake model and Home Assistant), not a copy of it.
sys.path.insert(0, str(HERE.parents[1] / "livekit-agent" / "tests"))


@pytest.fixture(autouse=True)
def busy_machine(monkeypatch):
    """A loaded test machine can hold a fake device's thread back for seconds; that is not an unplugged cable."""
    from local_satellite import audio_io
    monkeypatch.setattr(audio_io, "STALL_S", 15.0)


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    """Run ``async def`` tests with asyncio.run (no pytest-asyncio: the root run has no such plugin)."""
    if inspect.iscoroutinefunction(pyfuncitem.obj):
        args = {a: pyfuncitem.funcargs[a] for a in pyfuncitem._fixtureinfo.argnames}
        asyncio.run(pyfuncitem.obj(**args))
        return True
    return None
