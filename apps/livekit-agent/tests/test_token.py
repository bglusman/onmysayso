import time

import pytest
from lkhelpers import ENV
from livekit import api

from livekit_agent.config import ConfigError
from livekit_agent.token import mint


def claims(token):
    return api.TokenVerifier(ENV["LIVEKIT_API_KEY"], ENV["LIVEKIT_API_SECRET"]).verify(token)


def test_token_is_scoped_to_one_room_and_identity(cfg):
    c = claims(mint(cfg, "alice", "house", ENV))
    assert c.identity == "alice" and c.video.room == "house" and c.video.room_join
    assert not c.video.room_create and not c.video.room_admin


def test_token_expires_per_config(cfg):
    import jwt
    d = jwt.decode(mint(cfg, "alice", "house", ENV), options={"verify_signature": False})
    assert cfg.token_ttl_seconds - 5 <= d["exp"] - time.time() <= cfg.token_ttl_seconds  # the configured ttl, not less


def test_token_ttl_follows_a_non_default_config_value(raw):
    import jwt

    from livekit_agent.config import parse_config
    raw["livekit"]["token_ttl_seconds"] = 90
    cfg90 = parse_config(raw, ENV)
    assert cfg90.token_ttl_seconds == 90
    d = jwt.decode(mint(cfg90, "alice", "house", ENV), options={"verify_signature": False})
    assert 85 <= d["exp"] - time.time() <= 90  # a hardcoded default would be ~600


def test_unknown_room_is_refused(cfg):
    with pytest.raises(ConfigError, match="not in"):
        mint(cfg, "alice", "elsewhere", ENV)


def test_plaintext_room_only_for_listed_identities(cfg):
    assert mint(cfg, "owner", "house-plain", ENV)
    with pytest.raises(ConfigError, match="plaintext_identities"):
        mint(cfg, "alice", "house-plain", ENV)


def test_missing_api_credentials_are_a_clear_error(cfg):
    with pytest.raises(ConfigError, match="LIVEKIT_API_KEY"):
        mint(cfg, "alice", "house", {})


@pytest.mark.parametrize("identity", ["", " ", "\t", "librarian-agent", " librarian-agent "])
def test_given_a_blank_or_the_agents_own_identity_when_minting_then_it_is_refused(cfg, identity):
    with pytest.raises(ConfigError, match="identity"):
        mint(cfg, identity, "house", ENV)


def test_given_a_padded_identity_when_minting_then_the_trimmed_identity_is_used(cfg):
    assert claims(mint(cfg, " alice ", "house", ENV)).identity == "alice"
