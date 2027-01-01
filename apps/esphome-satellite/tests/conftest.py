import asyncio
import inspect
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
# The end-to-end test runs the real core with the LiveKit agent's fixture (fake model and Home Assistant), not a copy of it.
sys.path.insert(0, str(HERE.parents[1] / "livekit-agent" / "tests"))
# test_scenes needs it too, but some tests import that module while running, which the leftover guard reports
sys.path.insert(0, str(HERE.parents[2] / "core-py"))


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    """Run ``async def`` tests with asyncio.run (no pytest-asyncio: the root run has no such plugin)."""
    if inspect.iscoroutinefunction(pyfuncitem.obj):
        args = {a: pyfuncitem.funcargs[a] for a in pyfuncitem._fixtureinfo.argnames}
        asyncio.run(pyfuncitem.obj(**args))
        return True
    return None


def pytest_collection_modifyitems(items):
    """Forward ``@pytest.mark.scorecard(...)`` metadata into JUnit XML ``<properties>``."""
    for item in items:
        props = {}
        # listchain() runs module -> class -> function; own_markers puts decorators before pytest.param marks.
        for node in item.listchain():
            for marker in node.own_markers:
                if marker.name == "scorecard":
                    props.update(marker.kwargs)
        for key, value in props.items():
            item.user_properties.append((f"scorecard_{key}", str(value)))
