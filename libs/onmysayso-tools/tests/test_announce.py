"""Unit tests for ``onmysayso_tools.announce`` (busy-speaker guard, pause/resume, config validation, Announcer)."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from onmysayso_tools.announce import (
    ANNOUNCE_TRIES,
    MEDIA_INTERRUPT_MODES,
    WHEN_BUSY_MODES,
    AnnounceConfig,
    Announcer,
    announcement,
    speaker_busy,
)
from onmysayso_tools.ha import AllowlistError, HaClient, HaError, check_announce

PLAYER = "media_player.living_room_sonos"
ENGINE = "tts.example_engine"
NOTIFY = "notify.mobile_app_example_phone"

BOTH = AnnounceConfig(notify=NOTIFY, tts_engine=ENGINE, media_player=PLAYER)
SPEAKER_ONLY = AnnounceConfig(tts_engine=ENGINE, media_player=PLAYER)
PAUSE_RESUME = AnnounceConfig(notify=NOTIFY, tts_engine=ENGINE, media_player=PLAYER, media_interrupt="pause_resume")


class FakeHA(HaClient):
    """In-memory HaClient subclass recording writes without network I/O."""

    def __init__(
        self,
        *,
        states: dict[str, dict[str, Any]] | None = None,
        down: bool = False,
        dry_run: bool = False,
    ) -> None:
        super().__init__(token="t-test", url="http://ha.invalid", dry_run=dry_run)
        self.states: dict[str, dict[str, Any]] = dict(states or {})
        self.down = down
        self.sent: list[tuple[str, str, dict[str, Any] | None]] = []

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        if self.down:
            raise HaError("down")
        if method == "GET":
            entity_id = path.rsplit("/", 1)[1]
            if entity_id not in self.states:
                raise HaError("404")
            return self.states[entity_id]
        self.sent.append((method, path, body))
        return []


def paths(ha: FakeHA) -> list[str]:
    return [p for _, p, _ in ha.sent]


# ------------------------------------------------------------------ speaker_busy
@pytest.mark.parametrize(("state", "expected"), [
    ({"state": "playing"}, True),
    ({"state": "PLAYING"}, True),
    ({"state": "paused"}, True),
    ({"state": "buffering"}, True),
    ({"state": "on", "attributes": {"source": "TV"}}, True),
    ({"state": "on"}, True),
    ({"state": "idle", "attributes": {"source": "HDMI 1"}}, True),
    ({"state": "idle", "attributes": {"app_name": "Optical"}}, True),
    ({"state": "idle", "attributes": {"source": "Line-In"}}, True),
    ({"state": "unexpected_state"}, True),
    ({"state": "idle"}, False),
    ({"state": "idle", "attributes": {"source": "Spotify"}}, False),
    ({"state": "off"}, False),
    ({"state": "standby"}, False),
    ({"state": "unavailable"}, False),
    ({"state": "unknown"}, False),
    ({"state": ""}, False),
    ({}, False),
    (None, False),
    ("playing", False),
])
def test_speaker_busy_truth_table(state: Any, expected: bool) -> None:
    assert speaker_busy(state) is expected


# ------------------------------------------------------------------ default skip / notify_only
@pytest.mark.parametrize("when_busy", ["skip", "notify_only"])
def test_tv_playing_notifies_phone_and_skips_speaker(when_busy: str) -> None:
    ha = FakeHA(states={PLAYER: {"state": "playing", "attributes": {"source": "TV"}}})
    cfg = AnnounceConfig(notify=NOTIFY, tts_engine=ENGINE, media_player=PLAYER, when_busy=when_busy)
    assert Announcer(ha, cfg)("Your pasta timer is done.") is True
    assert ha.sent == [
        ("POST", "/api/services/notify/mobile_app_example_phone", {"message": "Your pasta timer is done."}),
    ]


def test_speaker_idle_sends_phone_first_then_tts() -> None:
    ha = FakeHA(states={PLAYER: {"state": "idle"}})
    assert Announcer(ha, BOTH)("Your pasta timer is done.") is True
    assert paths(ha) == ["/api/services/notify/mobile_app_example_phone", "/api/services/tts/speak"]


def test_state_read_failure_fails_open_and_sends_both(caplog: pytest.LogCaptureFixture) -> None:
    ha = FakeHA(states={})
    with caplog.at_level(logging.WARNING):
        assert Announcer(ha, BOTH)("Your SECRETWORDS timer is done.") is True
    assert paths(ha) == ["/api/services/notify/mobile_app_example_phone", "/api/services/tts/speak"]
    assert "SECRETWORDS" not in caplog.text


def test_state_read_allowlist_error_fails_open(caplog: pytest.LogCaptureFixture) -> None:
    class DeniedRead(FakeHA):
        def state(self, entity_id: str) -> dict[str, Any]:
            raise AllowlistError("not readable")

    ha = DeniedRead()
    with caplog.at_level(logging.WARNING):
        assert Announcer(ha, BOTH)("Your SECRETWORDS timer is done.") is True
    assert paths(ha) == ["/api/services/notify/mobile_app_example_phone", "/api/services/tts/speak"]
    assert "SECRETWORDS" not in caplog.text


def test_no_notify_and_busy_returns_false_and_sends_nothing() -> None:
    ha = FakeHA(states={PLAYER: {"state": "playing"}})
    assert Announcer(ha, SPEAKER_ONLY)("Your pasta timer is done.") is False
    assert ha.sent == []


def test_skip_log_has_entity_state_and_no_message_text(caplog: pytest.LogCaptureFixture) -> None:
    ha = FakeHA(states={PLAYER: {"state": "playing", "attributes": {"source": "TV"}}})
    with caplog.at_level(logging.INFO):
        assert Announcer(ha, BOTH)("Your SECRETWORDS timer is done.") is True
    skip_records = [r for r in caplog.records if "skipped on a busy speaker" in r.getMessage()]
    assert len(skip_records) == 1
    assert skip_records[0].getMessage() == f"timer announcement skipped on a busy speaker ({PLAYER}, state=playing)"
    assert "SECRETWORDS" not in caplog.text


# ------------------------------------------------------------------ pause_resume
def test_pause_resume_when_playing_runs_in_order() -> None:
    ha = FakeHA(states={PLAYER: {"state": "playing"}})
    assert Announcer(ha, PAUSE_RESUME)("Your tea timer is done.") is True
    assert ha.sent == [
        ("POST", "/api/services/notify/mobile_app_example_phone", {"message": "Your tea timer is done."}),
        ("POST", "/api/services/media_player/media_pause", {"entity_id": PLAYER}),
        ("POST", "/api/services/tts/speak", {
            "entity_id": ENGINE,
            "media_player_entity_id": PLAYER,
            "message": "Your tea timer is done.",
        }),
        ("POST", "/api/services/media_player/media_play", {"entity_id": PLAYER}),
    ]


@pytest.mark.parametrize("state", [
    {"state": "paused"},
    {"state": "on", "attributes": {"source": "TV"}},
    {"state": "buffering"},
])
def test_pause_resume_when_busy_but_not_playing_only_notifies_and_speaks(state: dict[str, Any]) -> None:
    ha = FakeHA(states={PLAYER: state})
    assert Announcer(ha, PAUSE_RESUME)("Your tea timer is done.") is True
    assert paths(ha) == ["/api/services/notify/mobile_app_example_phone", "/api/services/tts/speak"]


def test_pause_resume_when_idle_plain_announces() -> None:
    ha = FakeHA(states={PLAYER: {"state": "idle"}})
    assert Announcer(ha, PAUSE_RESUME)("Your tea timer is done.") is True
    assert paths(ha) == ["/api/services/notify/mobile_app_example_phone", "/api/services/tts/speak"]


def test_pause_resume_failing_tts_still_resumes_playback() -> None:
    class FailingTts(FakeHA):
        def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
            if path == "/api/services/tts/speak":
                raise HaError("tts down")
            return super()._req(method, path, body)

    ha = FailingTts(states={PLAYER: {"state": "playing"}})
    assert Announcer(ha, PAUSE_RESUME)("Your tea timer is done.") is True
    assert paths(ha) == [
        "/api/services/notify/mobile_app_example_phone",
        "/api/services/media_player/media_pause",
        "/api/services/media_player/media_play",
    ]

    ha_speaker_only = FailingTts(states={PLAYER: {"state": "playing"}})
    cfg = AnnounceConfig(tts_engine=ENGINE, media_player=PLAYER, media_interrupt="pause_resume")
    assert Announcer(ha_speaker_only, cfg)("Your tea timer is done.") is False
    assert paths(ha_speaker_only) == [
        "/api/services/media_player/media_pause",
        "/api/services/media_player/media_play",
    ]


def test_pause_resume_failing_pause_still_speaks_without_logging_text(caplog: pytest.LogCaptureFixture) -> None:
    class FailingPause(FakeHA):
        def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
            if path == "/api/services/media_player/media_pause":
                raise HaError("pause unsupported")
            return super()._req(method, path, body)

    ha = FailingPause(states={PLAYER: {"state": "playing"}})
    with caplog.at_level(logging.WARNING):
        assert Announcer(ha, PAUSE_RESUME)("Your SECRETWORDS timer is done.") is True
    assert paths(ha) == ["/api/services/notify/mobile_app_example_phone", "/api/services/tts/speak"]
    assert "SECRETWORDS" not in caplog.text


def test_pause_resume_failing_play_does_not_fail_announcement(caplog: pytest.LogCaptureFixture) -> None:
    class FailingPlay(FakeHA):
        def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
            if path == "/api/services/media_player/media_play":
                raise HaError("play unsupported")
            return super()._req(method, path, body)

    ha = FailingPlay(states={PLAYER: {"state": "playing"}})
    with caplog.at_level(logging.WARNING):
        assert Announcer(ha, PAUSE_RESUME)("Your SECRETWORDS timer is done.") is True
    assert paths(ha) == [
        "/api/services/notify/mobile_app_example_phone",
        "/api/services/media_player/media_pause",
        "/api/services/tts/speak",
    ]
    assert "SECRETWORDS" not in caplog.text


# ------------------------------------------------------------------ Announcer return value on failure / empty config
def test_announcer_returns_false_when_every_target_fails_or_none_configured() -> None:
    attempts: list[str] = []

    class AlwaysDown(FakeHA):
        def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
            if method == "POST":
                attempts.append(path)
                raise HaError("down")
            return super()._req(method, path, body)

    ha = AlwaysDown(states={PLAYER: {"state": "idle"}})
    assert Announcer(ha, BOTH)("Your pasta timer is done.") is False
    assert attempts.count("/api/services/notify/mobile_app_example_phone") == ANNOUNCE_TRIES
    assert attempts.count("/api/services/tts/speak") == ANNOUNCE_TRIES

    assert Announcer(FakeHA(), AnnounceConfig())("Your pasta timer is done.") is False


# ------------------------------------------------------------------ config parsing: from_env == from_dict
def test_config_defaults_and_positional_construction() -> None:
    assert WHEN_BUSY_MODES == frozenset({"skip", "notify_only"})
    assert MEDIA_INTERRUPT_MODES == frozenset({"off", "pause_resume"})

    cfg_env = AnnounceConfig.from_env({})
    cfg_dict = AnnounceConfig.from_dict({})
    assert cfg_env == cfg_dict
    assert cfg_env.when_busy == "skip"
    assert cfg_env.media_interrupt == "off"
    assert cfg_env.configured is False

    pos = AnnounceConfig(NOTIFY, ENGINE, PLAYER)
    assert pos.when_busy == "skip"
    assert pos.media_interrupt == "off"
    assert pos.configured is True
    assert pos.describe() == "I'll send it to your phone and say it on the speaker when it's done."
    assert pos.channels() == "a phone notification and speech on a speaker"


_ENV_TO_DICT = {
    "SHIM_ANNOUNCE_NOTIFY": "notify",
    "SHIM_ANNOUNCE_TTS_ENGINE": "tts_engine",
    "SHIM_ANNOUNCE_MEDIA_PLAYER": "media_player",
    "SHIM_ANNOUNCE_WHEN_BUSY": "when_busy",
    "SHIM_MEDIA_INTERRUPT": "media_interrupt",
}


@pytest.mark.parametrize(("env", "expected"), [
    ({}, AnnounceConfig()),
    ({"SHIM_ANNOUNCE_NOTIFY": " Mobile_App_X "}, AnnounceConfig(notify="notify.mobile_app_x")),
    (
        {"SHIM_ANNOUNCE_NOTIFY": "notify.mobile_app_x", "SHIM_ANNOUNCE_TTS_ENGINE": "tts.e",
         "SHIM_ANNOUNCE_MEDIA_PLAYER": "media_player.s"},
        AnnounceConfig(notify="notify.mobile_app_x", tts_engine="tts.e", media_player="media_player.s"),
    ),
    ({"SHIM_ANNOUNCE_WHEN_BUSY": "  SKIP "}, AnnounceConfig(when_busy="skip")),
    ({"SHIM_ANNOUNCE_WHEN_BUSY": "Notify_Only"}, AnnounceConfig(when_busy="notify_only")),
    ({"SHIM_ANNOUNCE_WHEN_BUSY": "   "}, AnnounceConfig(when_busy="skip")),
    ({"SHIM_MEDIA_INTERRUPT": " OFF "}, AnnounceConfig(media_interrupt="off")),
    ({"SHIM_MEDIA_INTERRUPT": " Pause_Resume\t"}, AnnounceConfig(media_interrupt="pause_resume")),
    ({"SHIM_MEDIA_INTERRUPT": ""}, AnnounceConfig(media_interrupt="off")),
    (
        {"SHIM_ANNOUNCE_WHEN_BUSY": "notify_only", "SHIM_MEDIA_INTERRUPT": "pause_resume"},
        AnnounceConfig(when_busy="notify_only", media_interrupt="pause_resume"),
    ),
])
def test_from_dict_valid_matches_from_env(env: dict[str, str], expected: AnnounceConfig) -> None:
    d = {_ENV_TO_DICT[k]: v for k, v in env.items()}
    assert AnnounceConfig.from_env(env) == expected
    assert AnnounceConfig.from_dict(d) == expected


@pytest.mark.parametrize(("env", "env_var", "dict_key"), [
    ({"SHIM_ANNOUNCE_NOTIFY": "light.kitchen"}, "SHIM_ANNOUNCE_NOTIFY", "notify"),
    ({"SHIM_ANNOUNCE_NOTIFY": "notify.Bad Name"}, "SHIM_ANNOUNCE_NOTIFY", "notify"),
    ({"SHIM_ANNOUNCE_TTS_ENGINE": "tts.e"}, "SHIM_ANNOUNCE_TTS_ENGINE", "tts_engine"),
    ({"SHIM_ANNOUNCE_MEDIA_PLAYER": "media_player.s"}, "SHIM_ANNOUNCE_MEDIA_PLAYER", "media_player"),
    (
        {"SHIM_ANNOUNCE_TTS_ENGINE": "media_player.e", "SHIM_ANNOUNCE_MEDIA_PLAYER": "media_player.s"},
        "SHIM_ANNOUNCE_TTS_ENGINE",
        "tts_engine",
    ),
    ({"SHIM_ANNOUNCE_WHEN_BUSY": "speak"}, "SHIM_ANNOUNCE_WHEN_BUSY", "when_busy"),
    ({"SHIM_ANNOUNCE_WHEN_BUSY": "always"}, "SHIM_ANNOUNCE_WHEN_BUSY", "when_busy"),
    ({"SHIM_MEDIA_INTERRUPT": "duck"}, "SHIM_MEDIA_INTERRUPT", "media_interrupt"),
    ({"SHIM_MEDIA_INTERRUPT": "true"}, "SHIM_MEDIA_INTERRUPT", "media_interrupt"),
])
def test_from_dict_invalid_matches_from_env(env: dict[str, str], env_var: str, dict_key: str) -> None:
    d = {_ENV_TO_DICT[k]: v for k, v in env.items()}
    with pytest.raises(ValueError, match=env_var):
        AnnounceConfig.from_env(env)
    with pytest.raises(ValueError, match=dict_key):
        AnnounceConfig.from_dict(d)


def test_from_dict_accepts_none_values_and_rejects_non_string_or_non_mapping() -> None:
    assert AnnounceConfig.from_dict({"notify": None, "tts_engine": None, "media_player": None}) == AnnounceConfig()
    for bad in ({"notify": 123}, {"tts_engine": True}, {"when_busy": 1}, {"media_interrupt": ["off"]}):
        with pytest.raises(ValueError):
            AnnounceConfig.from_dict(bad)
    with pytest.raises(ValueError):
        AnnounceConfig.from_dict("not-a-mapping")  # type: ignore[arg-type]


# ------------------------------------------------------------------ announcement text & HA allowlist
def test_announcement_text() -> None:
    assert announcement("pasta") == "Your pasta timer is done."
    assert announcement("") == "Your timer is done."
    assert announcement("pasta", late=True) == "Your pasta timer is done (late)."
    assert announcement("", late=True) == "Your timer is done (late)."


def test_check_announce_media_player_allowlist() -> None:
    check_announce("/api/services/media_player/media_pause")
    check_announce("/api/services/media_player/media_play")
    for bad in (
        "/api/services/media_player/play_media",
        "/api/services/media_player/media_stop",
        "/api/services/media_player/media_pause/x",
        "/api/services/media_player/media_play/x",
        "/api/services/media_player/media_play2",
        "/api/services/media_player/MEDIA_PAUSE",
        "/api/services/media_player/",
    ):
        with pytest.raises(AllowlistError):
            check_announce(bad)


@pytest.mark.parametrize("bad", [
    "light.kitchen",
    "tts.example_engine",
    "media_player.",
    "media_player.Bad",
    "media_player.a/b",
    "",
])
def test_media_pause_and_play_reject_non_media_player(bad: str) -> None:
    ha = HaClient(token="t", dry_run=True)
    with pytest.raises(AllowlistError):
        ha.media_pause(bad)
    with pytest.raises(AllowlistError):
        ha.media_play(bad)


def test_media_pause_and_play_go_through_announce_and_respect_dry_run() -> None:
    dry = FakeHA(dry_run=True)
    dry.media_pause(PLAYER)
    dry.media_play(PLAYER)
    assert dry.sent == []
    assert [(c["path"], c["body"], c["dry_run"]) for c in dry.calls] == [
        ("/api/services/media_player/media_pause", {"entity_id": PLAYER}, True),
        ("/api/services/media_player/media_play", {"entity_id": PLAYER}, True),
    ]
