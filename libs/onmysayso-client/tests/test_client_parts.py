"""The parts of the library that have no other home for a test; CoreBrain's own tests run with the agent that first used it."""

import logging
import math
import struct

import pytest

from onmysayso_client.hearing import Ear, MicLevelLog
from onmysayso_client.recording import check_recording_env, records_everyone
from onmysayso_client.settings import ConfigError, core_section, on_house_network
from onmysayso_client.wyoming_client import WyomingError, WyomingTranscriber
from onmysayso_voice.speakerid.policy import Tier
from onmysayso_voice.transport import Speaker

LOG = logging.getLogger("test.recording")
ON = {"ONMYSAYSO_RAW_AUDIO_DIR": "/some/dir", "ONMYSAYSO_RAW_AUDIO_ACCOUNT": "owner"}


def test_recording_refuses_a_directory_without_an_account_and_is_off_when_it_could_not_write():
    with pytest.raises(ConfigError, match="ONMYSAYSO_RAW_AUDIO_ACCOUNT"):
        check_recording_env({"ONMYSAYSO_RAW_AUDIO_DIR": "/some/dir"}, log=LOG)
    assert check_recording_env(ON, log=LOG).enabled
    assert not check_recording_env(ON, log=LOG, cannot_record="no").enabled
    assert not check_recording_env({}, log=LOG).enabled
    with pytest.raises(ConfigError, match="required"):
        check_recording_env({}, log=LOG, require=True)


def test_the_core_section_keeps_the_token_out_of_the_file_and_a_plain_connection_in_the_house():
    errors: list[str] = []
    core_section({"core": {"url": "ws://core.example.com/ws", "device_id": "d", "token_env": "T", "token": "x"}}, errors)
    assert any("must not appear" in e for e in errors) and any("house network" in e for e in errors)
    errors.clear()
    assert core_section({"core": {"url": "wss://core.example.com/ws", "device_id": "d", "token_env": "T"}}, errors) and not errors
    assert on_house_network("ws://127.0.0.1:1/ws") and not on_house_network("ws://8.8.8.8/ws")


async def test_an_unreachable_speech_server_is_a_wyoming_error_without_the_audio():
    def refuse(_host, _port):
        raise ConnectionRefusedError
    with pytest.raises(WyomingError, match="ConnectionRefusedError"):
        await WyomingTranscriber("192.0.2.1", 1, client_factory=refuse).transcribe(b"\0\0")


def test_a_device_records_everyone_when_told_to_or_when_nobody_else_can_speak_on_it():
    assert records_everyone(ON | {"ONMYSAYSO_RAW_AUDIO_ACCOUNT": "*"}, ["owner", "other"])
    assert records_everyone(ON, ["owner"])
    assert not records_everyone(ON, ["owner", "other"])
    assert not records_everyone(ON)  # a call: anyone can join
    assert not records_everyone({"ONMYSAYSO_RAW_AUDIO_ACCOUNT": "*"}, ["owner"])


def test_ear_tracks_speaker_and_resets_previous_stream_only_when_idle():
    unknown, alex, kid = Speaker("unknown", Tier.RESTRICTED), Speaker("alex", Tier.ADULT), Speaker("kid", Tier.RESTRICTED)
    resets: list[str] = []
    ear = Ear([unknown, alex, kid], resets.append)
    assert ear.speaker == unknown and ear.identity == "unknown"
    ear.point_to("ALEX")
    assert ear.speaker == alex and ear.identity == "unknown" and resets == []
    assert not ear.follow(idle=False) and ear.identity == "unknown" and resets == []
    assert ear.follow(idle=True) and ear.identity == "alex" and resets == ["unknown"]
    assert not ear.follow(idle=True) and resets == ["unknown"]
    ear.point_to("missing")
    assert ear.speaker == alex
    ear.reset("missing")
    assert ear.speaker == unknown and ear.identity == "unknown" and resets == ["unknown", "alex"]
    ear.reset("KID")
    assert ear.speaker == kid and ear.identity == "kid" and resets == ["unknown", "alex", "unknown"]


def test_mic_level_log_reports_number_once_per_minute_and_warns_when_flat(caplog):
    now = [0.0]
    logger = logging.getLogger("test.mic_level")
    meter = MicLevelLog(interval_s=60.0, clock=lambda: now[0], logger=logger)
    tone = struct.pack("<" + "h" * 100, *([1000, -1000] * 50))
    silence = bytes(200)
    stuck_dc = struct.pack("<" + "h" * 100, *([1234] * 100))

    with caplog.at_level(logging.INFO, logger="test.mic_level"):
        assert meter.feed(b"") is None
        assert meter.feed(b"\x01") is None
        assert meter.feed(tone) is None
        now[0] = 59.9  # just under the limit
        assert meter.feed(tone) is None
        assert caplog.records == []
        now[0] = 60.0  # hits the limit
        dbfs = meter.feed(tone)
        assert dbfs is not None and -31.0 < dbfs < -29.0
        assert len(caplog.records) == 1
        assert caplog.records[0].levelno == logging.INFO
        assert "dBFS" in caplog.records[0].message and meter.last_flat is False

        # Flat silence warns.
        caplog.clear()
        now[0] = 119.9
        assert meter.feed(silence) is None
        assert caplog.records == []
        now[0] = 120.0
        dbfs = meter.feed(silence)
        assert dbfs == -96.0 and meter.last_flat is True
        assert len(caplog.records) == 1
        assert caplog.records[0].levelno == logging.WARNING
        assert "flat" in caplog.records[0].message

        # Flat non-zero DC also warns and resets zero_samples.
        caplog.clear()
        now[0] = 180.0
        dbfs = meter.feed(stuck_dc)
        assert dbfs is not None and -29.5 < dbfs < -27.5 and meter.last_flat is True
        assert meter.zero_samples == 0
        assert len(caplog.records) == 1
        assert caplog.records[0].levelno == logging.WARNING
        assert "flat" in caplog.records[0].message


def test_mic_level_log_reports_observed_audio_duration_not_idle_gap_and_counts_zeros(caplog):
    now = [0.0]
    logger = logging.getLogger("test.mic_level_gap")
    meter = MicLevelLog(interval_s=60.0, sample_rate=16000, clock=lambda: now[0], logger=logger)
    one_sec = bytes(16000 * 2)

    with caplog.at_level(logging.WARNING, logger="test.mic_level_gap"):
        meter.feed(one_sec)
        assert meter.zero_samples == 16000
        now[0] = 3600.0  # one-hour idle gap between ESPHome runs
        meter.feed(one_sec)
        assert meter.zero_samples == 32000
        assert len(caplog.records) == 1
        msg = caplog.records[0].message
        assert "2.0 s of audio" in msg and "3600" not in msg
        meter.feed(struct.pack("<h", 1))
        assert meter.zero_samples == 0


def test_saved_speakers_args_and_ceiling_picker_expose_persisted_introduced_roles(tmp_path):
    import numpy as np

    from onmysayso_client.hearing import CeilingPicker, TurnSource
    from onmysayso_client.people import People, people_speakers, saved_speakers_args
    from onmysayso_voice.speakerid.policy import ProfileStore, Role

    profiles = tmp_path / "voices.npz"
    store = ProfileStore()
    store.enroll("alex", Role.ADULT, [np.array([1.0, 0.0, 0.0, 0.0])])
    store.enroll("robin", Role.TEEN, [np.array([0.0, 1.0, 0.0, 0.0])])
    store.mark_introduced("robin", by="alex", day="2026-12-01", at=1.0, account="voice-robin-11223344")
    # Colliding introduced entry with configured name must be ignored.
    store.enroll("pat", Role.ADULT, [np.array([0.0, 0.0, 1.0, 0.0])])
    store.mark_introduced("pat", by="alex", day="2026-12-01", at=2.0, account="voice-pat-55667788")
    store.save(profiles)

    people = People(
        profiles=profiles,
        model="campplus",
        accounts={"alex": "room-alex"},
        newcomers={"pat": "room-pat"},
        unknown="room-unknown",
        threshold=0.5,
        margin=0.05,
        keep_s=30.0,
    )
    roles, introduced = saved_speakers_args(people)
    assert introduced == {"robin": "voice-robin-11223344"}
    speakers = {s.identity: s.ceiling for s in people_speakers(people, Tier.RESTRICTED, ("room-unknown",), roles, introduced=introduced)}
    assert speakers["voice-robin-11223344"] is Tier.TEEN
    assert "voice-pat-55667788" not in speakers

    # CeilingPicker.introduced_role_for loads persisted roles even before the first pick().
    class _NoopPicker:
        async def pick(self, pcm: bytes) -> str:
            return "room-unknown"

    cp = CeilingPicker(_NoopPicker(), people, private=False, unknown_ceiling=Tier.RESTRICTED, turn_source=lambda: TurnSource.FOLLOWUP)
    assert cp.introduced_role_for("voice-robin-11223344") == "teen"


def test_mic_level_log_sums_full_scale_samples_exactly():
    """The squares of full-scale samples overflow 16 and 32 bits; the level must still be the exact one."""
    now = [0.0]
    meter = MicLevelLog(interval_s=1.0, clock=lambda: now[0], logger=logging.getLogger("test.mic_level_full"))
    loud = struct.pack("<4h", -32768, -32768, 32767, -32768) * 4096
    meter.feed(loud + b"\x01")  # a trailing odd byte is not a sample
    now[0] = 1.0
    assert meter.feed(loud) == 20.0 * math.log10(math.sqrt((3 * 32768**2 + 32767**2) / 4) / 32768.0)
