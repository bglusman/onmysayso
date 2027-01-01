"""Run: LIVEKIT_AGENT_CONFIG=site.toml python -m livekit_agent start   (dev | start | connect: LiveKit Agents CLI)."""

from __future__ import annotations

import os
import sys

from livekit.agents import cli

from onmysayso_voice.transport.raw_audio import expire_at_startup
from livekit_agent.room_agent import build_core, check_recording, export_worker_env, main_config, server
from onmysayso_client.settings import ConfigError


def main() -> None:
    expire_at_startup(os.environ.get("ONMYSAYSO_RAW_AUDIO_DIR"))
    try:
        cfg = main_config()
        export_worker_env(cfg)
        check_recording(cfg=cfg, create=True)
        if cfg.engine == "core":
            build_core(cfg)  # a missing token, voice model or voice profiles stops the start, not each call
    except ConfigError as e:
        sys.exit(str(e))
    cli.run_app(server)


if __name__ == "__main__":
    main()
