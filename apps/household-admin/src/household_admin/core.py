"""The one door to the household core. Everything this app knows about settings, rights and policies comes through here.

``core-py`` is a folder and not an installed package, so it is put on the path the way ``core-py/endpoint.py`` does it. The core
knows nothing of this app.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

CORE_PY = Path(os.environ.get("ONMYSAYSO_CORE_PY") or Path(__file__).resolve().parents[4] / "core-py")
if str(CORE_PY) not in sys.path:
    sys.path.insert(0, str(CORE_PY))

from household.authority import offered_tools  # noqa: E402
from household.brain import HouseholdBrain  # noqa: E402
from household.config import HouseholdConfig, endpoint_is_private_capable, load_config, parse_config  # noqa: E402
from household.gateway import SlotState, SlotView, caps_for  # noqa: E402
from household.listening import ListeningRequest  # noqa: E402
from household.mcp_config import Who  # noqa: E402
from household.policy import TurnDecision, decide_turn  # noqa: E402
from household.policy_engine import PolicyDispatcher, PolicySpec  # noqa: E402
from household.policy_lua import default_policy_engines  # noqa: E402
from household.policy_trial import check_script, decision_shapes, try_policy  # noqa: E402
from household.skill_offers import build_clash_groups  # noqa: E402
from onmysayso_client.settings import on_house_network  # noqa: E402
from household.request_log import DIR_NAME as REQUEST_LOG_DIR  # noqa: E402



def at_home(url: str) -> bool:
    """Whether an address leads to a computer on the house network, judged as the core judges it. A name under .invalid leads nowhere,
    so nothing leaves the house by it."""
    try:
        name = (urlsplit(url).hostname or "").rstrip(".")
    except ValueError:
        return False
    return bool(name) and (name.endswith(".invalid") or on_house_network(url))


# A trial start says the same things as a real one; its warnings would only confuse whoever reads this app's own log.
logging.getLogger("household").setLevel(logging.ERROR)
logging.getLogger("core_py").setLevel(logging.ERROR)

__all__ = [
    "CORE_PY", "REQUEST_LOG_DIR", "HouseholdBrain", "HouseholdConfig", "ListeningRequest", "PolicyDispatcher", "PolicySpec",
    "SlotState", "SlotView", "TurnDecision", "Who", "at_home", "build_clash_groups", "caps_for", "check_script", "decide_turn", "decision_shapes",
    "default_policy_engines", "endpoint_is_private_capable", "load_config", "offered_tools", "parse_config", "try_policy",
]
