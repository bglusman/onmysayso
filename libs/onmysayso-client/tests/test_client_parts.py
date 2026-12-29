"""The parts of the library that have no other home for a test; CoreBrain's own tests run with the agent that first used it."""

import logging

import pytest

from onmysayso_client.hearing import Ear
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
