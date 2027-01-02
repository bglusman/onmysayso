"""The household's permission rules. They are written and proved in ``spec/dafny``, translated to Rust, and compiled.

There is no Python copy: change a rule in the model, run ``libs/onmysayso-policy/generate.sh`` and rebuild.
"""

from onmysayso_policy._built import check as _check
from onmysayso_policy._native import (
    Slot,
    Turn,
    allows_reader,
    attested_caps,
    device_access,
    gateway_access,
    parse_profile,
    reauth_accepted,
    select_zone,
    tool_caps,
)

_check()

__all__ = [
    "Slot", "Turn", "allows_reader", "attested_caps", "device_access", "gateway_access", "parse_profile",
    "reauth_accepted", "select_zone", "tool_caps",
]
