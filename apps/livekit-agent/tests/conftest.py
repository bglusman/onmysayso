import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from lkhelpers import ENV, RAW  # noqa: E402

from livekit_agent.config import parse_config  # noqa: E402


@pytest.fixture
def raw():
    return copy.deepcopy(RAW)


@pytest.fixture
def cfg(raw):
    return parse_config(raw, ENV)


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    """Run ``async def`` tests with asyncio.run (no pytest-asyncio: the root run has no such plugin)."""
    import asyncio
    import inspect
    if inspect.iscoroutinefunction(pyfuncitem.obj):
        args = {a: pyfuncitem.funcargs[a] for a in pyfuncitem._fixtureinfo.argnames}
        asyncio.run(pyfuncitem.obj(**args))
        return True
    return None
