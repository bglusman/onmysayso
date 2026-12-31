"""The ``mcp`` section of the config: which servers there are, which of their tools may be used, and by whom."""

from __future__ import annotations

import enum
from collections.abc import Mapping
from dataclasses import dataclass, field

DEFAULT_TIMEOUT_S = 5.0
DEFAULT_MAX_TOOLS = 8
DEFAULT_PLACE = "home"


class Who(enum.Enum):
    """Closed vocabulary of who may use a tool. Guests and voices nobody can place never may."""

    ADULTS = "adults"
    FAMILY = "family"  # identified adults, teens and children, within the limits of their own profile
    NAMED = "named"  # the people listed, and nobody else


@dataclass(frozen=True)
class Users:
    who: Who
    people: frozenset[str] = frozenset()


@dataclass(frozen=True)
class McpToolConfig:
    name: str
    offered_as: str  # "<server>__<tool>", what the model calls it
    users: Users
    changes: bool = True
    ask_first: bool = True
    description: str = ""  # instead of the server's


@dataclass(frozen=True)
class McpServerConfig:
    name: str
    tools: tuple[McpToolConfig, ...]
    command: tuple[str, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict, repr=False)
    url: str = field(default="", repr=False)
    token: str | None = field(default=None, repr=False)
    outside: bool = True
    timeout_s: float = DEFAULT_TIMEOUT_S
    places: frozenset[str] = frozenset({DEFAULT_PLACE})

    @property
    def words(self) -> str:
        return self.name.replace("_", " ")


@dataclass(frozen=True)
class McpConfig:
    servers: tuple[McpServerConfig, ...]
