"""Everything that can be read or changed, by group. Importing a module declares its operations in ``registry``."""

from __future__ import annotations

from household_admin.registry import Registry

registry = Registry()

from household_admin.operations import (  # noqa: E402, F401 - each declares its operations
    overview, satellites, people, skills, privacy, models, behaviour, activity, devices, settings, history, admin,
)

__all__ = ["registry"]
