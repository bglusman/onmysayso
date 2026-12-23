"""Mint a short-lived LiveKit room token for one person: livekit-agent-token --identity NAME [--room ROOM].

The API key and secret come from the environment variables the config names. The shared E2EE key is printed only
with --print-key (a client needs it to join an encrypted room); the token is printed to stdout, details to stderr.
A token for a plaintext room is refused unless the identity is listed in [e2ee] plaintext_identities.
"""

from __future__ import annotations

import argparse
import sys
from datetime import timedelta

from livekit import api

from librarian_client.settings import ConfigError, secret
from livekit_agent.config import Config, load_config


def mint(cfg: Config, identity: str, room: str, environ: dict[str, str] | None = None) -> str:
    identity = identity.strip()
    if not identity:
        raise ConfigError("identity must not be blank")
    if identity == cfg.agent_name:
        raise ConfigError(f"identity {identity!r} is the agent's own: a second connection with it would replace the agent")
    if room not in cfg.rooms:
        raise ConfigError(f"room {room!r} is not in [rooms] names ({', '.join(cfg.rooms)})")
    if not cfg.e2ee_for(room) and identity not in cfg.plaintext_identities:
        raise ConfigError(f"room {room!r} is plaintext and {identity!r} is not in [e2ee] plaintext_identities")
    key, sec = secret(cfg.api_key_env, environ), secret(cfg.api_secret_env, environ)
    if not key or not sec:
        raise ConfigError(f"set {cfg.api_key_env} and {cfg.api_secret_env} in the environment")
    grants = api.VideoGrants(room_join=True, room=room, can_publish=True, can_subscribe=True, can_publish_data=True)
    return (api.AccessToken(key, sec).with_identity(identity).with_name(identity).with_grants(grants)
            .with_ttl(timedelta(seconds=cfg.token_ttl_seconds)).to_jwt())


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    p.add_argument("--config", default=None, help="site config (default $LIVEKIT_AGENT_CONFIG)")
    p.add_argument("--identity", required=True)
    p.add_argument("--room", default=None, help="default: the first room in the config")
    p.add_argument("--print-key", action="store_true", help="also print the shared E2EE key (stderr)")
    a = p.parse_args(argv)
    try:
        cfg = load_config(a.config)
        room = a.room or cfg.rooms[0]
        token = mint(cfg, a.identity, room)
    except ConfigError as e:
        sys.exit(str(e))
    print(f"url: {cfg.client_url()}  room: {room}  e2ee: {cfg.e2ee_for(room)}  ttl: {cfg.token_ttl_seconds}s", file=sys.stderr)
    if a.print_key and cfg.e2ee_for(room):
        print(f"e2ee key: {secret(cfg.e2ee_key_env)}", file=sys.stderr)
    print(token)


if __name__ == "__main__":
    main()
