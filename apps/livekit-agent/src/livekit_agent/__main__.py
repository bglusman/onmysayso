"""Run: LIVEKIT_AGENT_CONFIG=site.toml python -m livekit_agent start   (dev | start | connect: LiveKit Agents CLI)."""

from __future__ import annotations

import sys

from livekit.agents import cli

from livekit_agent.room_agent import export_worker_env, main_config, server
from livekit_agent.config import ConfigError


def main() -> None:
    try:
        cfg = main_config()
        export_worker_env(cfg)
    except ConfigError as e:
        sys.exit(str(e))
    cli.run_app(server)


if __name__ == "__main__":
    main()
