"""Parsing, encoding, tightening and the secret rule, with a seeded violation per rule."""

import json

import pytest

from onmysayso_protocol import messages as m


def hello(**kw):
    base = {"type": "hello", "protocol": 1, "device_id": "web-alice", "token": "t0k3n-value", "client_kind": "web"}
    return json.dumps(base | kw)


def test_hello_roundtrip_and_defaults():
    msg = m.parse_client(hello(capabilities={"audio_out": ["pcm16le"]}))
    assert msg == m.Hello(1, "web-alice", "t0k3n-value", "web", {"audio_out": ["pcm16le"]})
    assert m.parse_client(hello()).capabilities == {}
    assert m.parse_client(hello()).smoke is None
    assert "smoke" not in m.to_dict(m.parse_client(hello()))
    smoke_msg = m.parse_client(hello(smoke=True))
    assert smoke_msg.smoke is True
    assert m.to_dict(smoke_msg)["smoke"] is True
    assert m.parse_client(m.encode(smoke_msg)) == smoke_msg


def test_every_message_survives_encode_then_parse():
    client = [m.TurnStart("t1", "text", text="hi", privacy_hint="private"), m.TurnStart("t2", "audio"),
              m.TurnStart("timeout", "game_timeout", speaker=m.TurnSpeaker("@alice:example.org")),
              m.TurnStart("t3", "text", text="hi", speaker=m.TurnSpeaker("@alice:example.org")),
              m.TurnStart("t4", "text", text="hi", speaker=m.TurnSpeaker(
                  "@alice:example.org", m.InlineSpeakerCheck(score=0.82, mixed=False))),
              m.TurnStart("t5", "text", text="hi", speaker=m.TurnSpeaker(
                  "@alice:example.org", m.InlineSpeakerCheck(score=None, mixed=True))),
              m.SpeakerIdentify("@alice:example.org", "both", score=0.91),
              m.SpeakerIdentify("@alice:example.org", "account", score=None),
              m.SpeakerIdentify("voice-robin-a1b2c3d4", "voice", score=0.88, introduced_role="adult"),
              m.SpeakerIdentify("voice-robin-a1b2c3d4", "voice", score=0.88, introduced_role="teen"),
              m.SpeakerIdentify("voice-robin-a1b2c3d4", "voice", score=0.88, introduced_role="child"),
              m.SpeakerCheck("t4", "@alice:example.org", score=0.12, mixed=False),
              m.SpeakerCheck("t5", "@alice:example.org", score=None, mixed=True),
              m.ListenStart(), m.ListenStart("wake"), m.ListenStart("button"), m.ListenStart("followup"),
              m.ListenStart("speaking"),
              m.ListenEnd(),
              m.TurnEnd("t2"), m.TurnCancel(), m.TurnCancel("t2")]
    server = [m.HelloOk(1, "s1", "normal", False, False, user="Alice", limits={"max_text_chars": 2000}),
              m.HelloOk(1, "s2", "normal", True, False),
              m.HelloOk(1, "s3", "normal", True, False, features=["speaker_attestation"]),
              m.Mode("private", True, False, turn_id="t1"),
              m.TranscriptPartial("t1", "a"), m.TranscriptFinal("t1", "ab"), m.ReplyText("t1", 0, "x"),
              m.ReplyAudio("t1", "pcm16le", 24000), m.ReplyDone("t1", "cancelled"),
              m.Notify("timer", "n1", "done", label="pasta", duration_s=120), m.Notify("announcement", "n2", "hi"),
              m.SpeakerState("@alice:example.org", "identified", "identified"),
              m.SpeakerState("@alice:example.org", "unknown", "demoted"),
              m.SpeakerState("@alice:example.org", "unknown", "identify_refused"),
              m.ListeningMode("t1", "wake_word"), m.ListeningMode("t2", "always"),
              m.Error("busy", "in progress", turn_id="t1")]
    assert [m.parse_client(m.encode(x)) for x in client] == client
    assert "introduced_role" not in m.to_dict(m.SpeakerIdentify("@alice:example.org", "account"))
    assert m.to_dict(m.SpeakerIdentify("voice-robin-a1b2c3d4", "voice", score=0.88, introduced_role="adult"))["introduced_role"] == "adult"
    assert [m.parse_server(m.encode(x)) for x in server] == server
    assert "features" not in m.to_dict(m.HelloOk(1, "s2", "normal", True, False))
    assert m.to_dict(m.HelloOk(1, "s3", "normal", True, False, features=["speaker_attestation"]))["features"] == [
        "speaker_attestation"
    ]


def test_unknown_fields_are_ignored_but_unknown_types_are_not():
    msg = m.parse_client(json.dumps({"type": "turn.start", "turn_id": "t1", "input": "audio", "mode": "normal",
                                     "guest": False, "child": False, "future": [1]}))
    assert msg == m.TurnStart("t1", "audio")
    with pytest.raises(m.ProtocolError) as e:
        m.parse_client('{"type":"turn.pause"}')
    assert e.value.code == "bad_message"


@pytest.mark.parametrize("raw", [
    "not json", "[]", '{"no":"type"}', '{"type":5}',
    hello(protocol="1"), hello(protocol=True), hello(device_id="a b"), hello(device_id="x" * 65),
    hello(token=""), hello(token="x" * 257), hello(client_kind="toaster"), hello(capabilities=[]),
    hello(capabilities={"audio_in": "pcm"}),
    hello(smoke="yes"), hello(smoke=1), hello(in_house="yes"), hello(in_house=1),
    '{"type":"notify.state","notify_id":"ann-1"}', '{"type":"notify.state","notify_id":"ann-1","state":"heard"}',
    '{"type":"notify.state","notify_id":"a b","state":"playing"}',
    '{"type":"turn.start","turn_id":"t1","input":"video"}',
    '{"type":"turn.start","turn_id":"t1","input":"text"}',
    '{"type":"turn.start","turn_id":"t1","input":"text","text":"   "}',
    '{"type":"turn.start","turn_id":"t1","input":"game_timeout","text":"hello"}',
    '{"type":"turn.start","turn_id":"t1","input":"audio","privacy_hint":"public"}',
    '{"type":"turn.start","turn_id":"../x","input":"audio"}',
    '{"type":"turn.start","turn_id":"t1\\n","input":"audio"}',
    '{"type":"turn.end","turn_id":"t1\\n"}',
    json.dumps({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "x" * 2001}),
    '{"type":"turn.end"}',
    '{"type":"turn.end","turn_id":"t1","turn_id":"t2"}',  # duplicate keys are rejected, not "last one wins"
    '{"type":"hello","type":"turn.end","turn_id":"t1"}',
    '{"type":"hello","protocol":1,"device_id":"a","token":"t","client_kind":"web","capabilities":{"x":[],"x":[]}}',
    '{"type":"speaker.identify","account":"","score":0.5,"method":"voice"}',
    '{"type":"speaker.identify","account":"   ","score":0.5,"method":"voice"}',
    json.dumps({"type": "speaker.identify", "account": "a" * 129, "score": 0.5, "method": "voice"}),
    '{"type":"speaker.identify","account":"@a:b\\n","score":0.5,"method":"voice"}',
    '{"type":"speaker.identify","account":"@a:b","score":-0.01,"method":"voice"}',
    '{"type":"speaker.identify","account":"@a:b","score":1.01,"method":"voice"}',
    '{"type":"speaker.identify","account":"@a:b","score":NaN,"method":"voice"}',
    '{"type":"speaker.identify","account":"@a:b","score":Infinity,"method":"voice"}',
    '{"type":"speaker.identify","account":"@a:b","score":true,"method":"voice"}',
    '{"type":"speaker.identify","account":"@a:b","score":"0.5","method":"voice"}',
    '{"type":"speaker.identify","account":"@a:b","score":0.5,"method":"magic"}',
    '{"type":"speaker.identify","account":"@a:b","score":0.5}',
    '{"type":"speaker.identify","account":"@a:b","account":"@c:d","score":0.5,"method":"voice"}',
    '{"type":"speaker.identify","account":"voice-robin-a1b2c3d4","score":0.5,"method":"voice","introduced_role":"admin"}',
    '{"type":"speaker.identify","account":"voice-robin-a1b2c3d4","score":0.5,"method":"voice","introduced_role":"guest"}',
    '{"type":"speaker.identify","account":"voice-robin-a1b2c3d4","score":0.5,"method":"voice","introduced_role":""}',
    '{"type":"speaker.identify","account":"voice-robin-a1b2c3d4","score":0.5,"method":"voice","introduced_role":123}',
    '{"type":"speaker.identify","account":"voice-robin-a1b2c3d4","score":0.5,"method":"voice","introduced_role":true}',
    '{"type":"speaker.identify","account":"voice-robin-a1b2c3d4","score":0.5,"method":"voice","introduced_role":"adult","introduced_role":"child"}',
    '{"type":"speaker.check","turn_id":"t1","account":"@a:b","score":1.5,"mixed":false}',
    '{"type":"speaker.check","turn_id":"t1","account":"@a:b","score":NaN,"mixed":false}',
    '{"type":"speaker.check","turn_id":"t1","account":"@a:b","score":0.5,"mixed":"no"}',
    '{"type":"speaker.check","turn_id":"t1","account":"","score":0.5,"mixed":false}',
    '{"type":"speaker.check","account":"@a:b","score":0.5,"mixed":false}',
    '{"type":"turn.start","turn_id":"t1","input":"text","text":"hi","speaker":"@a:b"}',
    '{"type":"turn.start","turn_id":"t1","input":"text","text":"hi","speaker":{}}',
    '{"type":"turn.start","turn_id":"t1","input":"text","text":"hi","speaker":{"account":"@a:b","check":"bad"}}',
    '{"type":"turn.start","turn_id":"t1","input":"text","text":"hi","speaker":{"account":"@a:b","check":{"score":2.0,"mixed":false}}}',
    '{"type":"turn.start","turn_id":"t1","input":"text","text":"hi","speaker":{"account":"@a:b","check":{"score":0.5,"mixed":1}}}',
    '{"type":"turn.start","turn_id":"t1","input":"text","text":"hi","speaker":{"account":"@a:b","account":"@c:d"}}',
    '{"type":"listen.start","source":"invalid"}',
    '{"type":"listen.start","source":123}',
    '{"type":"listen.start","source":"wake","source":"button"}',
    '{"type":"listen.end","x":1,"x":2}',
])
def test_malformed_client_messages_are_rejected(raw):
    with pytest.raises(m.ProtocolError) as e:
        m.parse_client(raw)
    assert e.value.code == "bad_message"


@pytest.mark.parametrize("raw", [
    '{"type":"speaker.state","account":"","state":"identified","reason":"identified"}',
    '{"type":"speaker.state","account":"@a:b","state":"guest","reason":"identified"}',
    '{"type":"speaker.state","account":"@a:b","state":"unknown","reason":"expired"}',
    '{"type":"speaker.state","account":"@a:b","state":"unknown"}',
    '{"type":"listening.mode","turn_id":"t1","mode":"sometimes"}',
    '{"type":"listening.mode","mode":"always"}',
    '{"type":"hello.ok","protocol":1,"session":"s1","mode":"normal","guest":false,"child":false,"features":"speaker_attestation"}',
    '{"type":"hello.ok","protocol":1,"session":"s1","mode":"normal","guest":false,"child":false,"features":[""]}',
    '{"type":"hello.ok","protocol":1,"session":"s1","mode":"normal","guest":false,"child":false,"features":[1]}',
])
def test_malformed_server_speaker_messages_are_rejected(raw):
    with pytest.raises(m.ProtocolError) as e:
        m.parse_server(raw)
    assert e.value.code == "bad_message"


def test_missing_required_field_names_the_field():
    with pytest.raises(m.ProtocolError, match="device_id"):
        m.parse_client('{"type":"hello","protocol":1,"token":"x","client_kind":"web"}')


@pytest.mark.parametrize("derived,hint,expected", [
    ("normal", None, "normal"), ("normal", "normal", "normal"), ("normal", "private", "private"),
    ("normal", "off_the_record", "off_the_record"), ("private", "normal", "private"),
    ("private", "off_the_record", "off_the_record"), ("off_the_record", "private", "off_the_record"),
    ("off_the_record", "normal", "off_the_record"), ("private", "guest", "private"),
])
def test_hint_only_tightens(derived, hint, expected):
    assert m.tighten(derived, hint) == expected


def test_seeded_loosening_is_caught():
    """A tighten() that returned the hint would let a client lower the mode; these must stay true."""
    assert m.tighten("private", "normal") != "normal"
    assert m.tighten("off_the_record", "private") != "private"


def test_tighten_rejects_an_unknown_derived_mode():
    with pytest.raises(ValueError):
        m.tighten("public", None)


def test_token_is_not_in_repr_or_error_text():
    secret = "s3cr3t-token-value"
    msg = m.parse_client(hello(token=secret))
    assert secret not in repr(msg) and secret not in str(msg)
    with pytest.raises(m.ProtocolError) as e:
        m.parse_client(hello(token=secret, client_kind="toaster"))
    assert secret not in str(e.value)


def test_modes_run_least_to_most_restrictive():
    assert m.MODES == ("normal", "private", "off_the_record")


def test_limits_and_codes_are_consistent():
    assert set(m.CLOSE_CODES) >= {"too_large", "unauthorized", "rate_limited", "hello_timeout"}
    assert all(1000 <= c <= 4999 for c in m.CLOSE_CODES.values())
    assert m.LIMITS["max_audio_bytes_per_s"] >= 32000  # at least real time at 16 kHz PCM16


@pytest.mark.parametrize("raw", ["[" * 20000, '{"type":' * 20000, "[" * 20000 + "]" * 20000])
def test_deeply_nested_json_is_a_protocol_error_not_a_crash(raw):
    for parse in (m.parse_client, m.parse_server):
        with pytest.raises(m.ProtocolError) as e:
            parse(raw)
        assert e.value.code == "bad_message"


def test_a_voice_turn_start_carries_the_listening_mode_and_word_limit_and_older_clients_need_neither():
    full = m.TurnStart("t1", "text", text="hi", speaker=m.TurnSpeaker("@a:x"), listening_mode="wake_word", reply_max_words=40)
    assert m.parse_client(m.encode(full)) == full
    older = m.parse_client(json.dumps({"type": "turn.start", "turn_id": "t2", "input": "text", "text": "hi"}))
    assert older.listening_mode is None and older.reply_max_words is None and older.spoken_question is None
    assert "listening_mode" not in m.encode(older)  # None is not on the wire
    assert "spoken_question" not in m.encode(older)


def test_spoken_question_round_trips_for_followup_and_enforces_limits():
    at_limit = "a" * 199 + "?"
    assert len(at_limit) == 200
    for q in ("Did you mean Dashiell Hammett?", at_limit):
        turn = m.TurnStart("t1", "text", text="Yes.", speaker=m.TurnSpeaker("@a:x"),
                           turn_source="followup", spoken_question=q)
        assert m.parse_client(m.encode(turn)) == turn
    for bad in (
        {"type": "turn.start", "turn_id": "t1", "input": "text", "text": "Yes.", "turn_source": "followup", "spoken_question": "a" * 200 + "?"},
        {"type": "turn.start", "turn_id": "t1", "input": "text", "text": "Yes.", "turn_source": "followup", "spoken_question": ""},
        {"type": "turn.start", "turn_id": "t1", "input": "text", "text": "Yes.", "turn_source": "followup", "spoken_question": "   "},
        {"type": "turn.start", "turn_id": "t1", "input": "text", "text": "Yes.", "turn_source": "followup", "spoken_question": "hi\nthere?"},
        {"type": "turn.start", "turn_id": "t1", "input": "text", "text": "Yes.", "turn_source": "followup", "spoken_question": 123},
        {"type": "turn.start", "turn_id": "t1", "input": "text", "text": "Yes.", "turn_source": "wake", "spoken_question": "Did you mean Hammett?"},
        {"type": "turn.start", "turn_id": "t1", "input": "text", "text": "Yes.", "spoken_question": "Did you mean Hammett?"},
        {"type": "turn.start", "turn_id": "t1", "input": "game_timeout", "speaker": {"account": "@a:x"}, "spoken_question": "Ready?"},
    ):
        with pytest.raises(m.ProtocolError) as e:
            m.parse_client(json.dumps(bad))
        assert e.value.code == "bad_message"


@pytest.mark.parametrize("field,value", [("listening_mode", "sometimes"), ("listening_mode", 1), ("reply_max_words", 0),
                                         ("reply_max_words", 5000), ("reply_max_words", "40"), ("reply_max_words", True)])
def test_a_bad_listening_mode_or_word_limit_is_refused(field, value):
    frame = {"type": "turn.start", "turn_id": "t1", "input": "text", "text": "hi", field: value}
    with pytest.raises(m.ProtocolError):
        m.parse_client(json.dumps(frame))


def test_reply_text_can_be_a_line_that_is_no_part_of_the_reply():
    line = m.ReplyText("t1", 0, "Just a moment. ", interim=True)
    assert m.parse_server(m.encode(line)) == line
    assert "interim" not in m.encode(m.ReplyText("t1", 0, "hi"))
    with pytest.raises(m.ProtocolError):
        m.parse_server('{"type":"reply.text","turn_id":"t1","seq":0,"delta":"x","interim":"yes"}')


def test_reply_done_can_say_to_speak_it_verbatim():
    done = m.ReplyDone("t1", "complete", verbatim=True)
    assert m.parse_server(m.encode(done)) == done
    assert m.parse_server('{"type":"reply.done","turn_id":"t1","reason":"complete"}').verbatim is None
    with pytest.raises(m.ProtocolError):
        m.parse_server('{"type":"reply.done","turn_id":"t1","reason":"complete","verbatim":"yes"}')


def test_reply_done_carries_game_and_program_flags():
    done = m.ReplyDone("t1", "complete", game_active=True, program_running=True)
    assert m.parse_server(m.encode(done)) == done
    plain = m.parse_server('{"type":"reply.done","turn_id":"t1","reason":"complete"}')
    assert plain.game_active is None and plain.program_running is None
    with pytest.raises(m.ProtocolError):
        m.parse_server('{"type":"reply.done","turn_id":"t1","reason":"complete","game_active":"yes"}')
    with pytest.raises(m.ProtocolError):
        m.parse_server('{"type":"reply.done","turn_id":"t1","reason":"complete","program_running":1}')


def test_program_state_round_trips_and_requires_bool():
    for running in (True, False):
        msg = m.ProgramState(running=running)
        assert m.parse_server(m.encode(msg)) == msg
    for bad in ('{"type":"program.state","running":"yes"}', '{"type":"program.state","running":1}', '{"type":"program.state"}'):
        with pytest.raises(m.ProtocolError):
            m.parse_server(bad)


@pytest.mark.parametrize("voice", [m.SpeakerVoice("voice", saved=("alex", "sam")), m.SpeakerVoice("none", "not_alike", "alex"), m.SpeakerVoice("name"), m.SpeakerVoice("session", nearest="alex")])
def test_a_turn_says_how_the_speaker_is_known(voice):
    turn = m.TurnStart("t1", "text", text="hi", speaker=m.TurnSpeaker("@a:x", voice=voice))
    assert m.parse_client(m.encode(turn)) == turn


@pytest.mark.parametrize("voice", ["voice", {}, {"how": "guess"}, {"how": "none", "why": "bored"}, {"how": "none", "nearest": "a\nb"},
                                   {"how": "voice", "saved": "alex"}, {"how": "voice", "saved": [""]}, {"how": "voice", "saved": ["x"] * 65},
                                   {"how": "session", "alike": "false"}, {"how": "session", "alike": 0}, {"how": "session", "alike": 1}])
def test_an_odd_account_of_how_the_speaker_is_known_fails_closed(voice):
    frame = {"type": "turn.start", "turn_id": "t1", "input": "text", "text": "hi", "speaker": {"account": "@a:x", "voice": voice}}
    parsed = m.parse_client(json.dumps(frame)).speaker
    assert parsed == m.TurnSpeaker("@a:x", voice=m.SpeakerVoice(how="none", why="failed"))
    assert m.voice_is_assumed(parsed.voice) is True


def test_a_device_names_only_media_players_to_watch_and_is_told_only_on_or_off():
    hello = {"type": "hello", "protocol": 1, "device_id": "sat", "token": "t0k3n-value", "client_kind": "satellite"}
    assert m.parse_client(json.dumps(hello | {"watch": ["media_player.living_room_tv"]})).watch == ["media_player.living_room_tv"]
    for bad in ([], ["light.den"], ["media_player.../x"], ["media_player.a"] * 9, "media_player.a", ["binary_sensor.front_door"]):
        with pytest.raises(m.ProtocolError):
            m.parse_client(json.dumps(hello | {"watch": bad}))
    assert m.parse_server(json.dumps({"type": "playback.state", "on": True})) == m.PlaybackState(True)


def test_only_those_three_kinds_of_entity_may_be_watched():
    for good in ("media_player.den", "sensor.bar_audio_input_format", "binary_sensor.plug_playing"):
        assert m.WATCHABLE.fullmatch(good)
    for bad in ("sensor.front_door_battery", "media_player.den/x", "media_player.den\n", "binary_sensor.x_playing_extra"):
        assert not m.WATCHABLE.fullmatch(bad)


def test_turn_start_playing_round_trips_and_requires_bool():
    for val in (True, False):
        turn = m.TurnStart("t1", "text", text="turn off all the lights", playing=val)
        assert m.parse_client(m.encode(turn)) == turn
    omitted = m.parse_client('{"type":"turn.start","turn_id":"t1","input":"text","text":"hi"}')
    assert omitted.playing is None
    assert "playing" not in m.encode(omitted)
    for bad in ('"yes"', '1', '0', '{}'):
        with pytest.raises(m.ProtocolError):
            m.parse_client(f'{{"type":"turn.start","turn_id":"t1","input":"text","text":"hi","playing":{bad}}}')


def test_a_household_announcement_says_how_long_it_may_wait_and_is_answered():
    note = m.Notify("announcement", "ann-1", "Alice says: hi.", household=True, expires_in_s=119)
    assert m.parse_server(m.encode(note)) == note
    with pytest.raises(m.ProtocolError):
        m.parse_server(json.dumps({**json.loads(m.encode(note)), "expires_in_s": -1}))
    for state in m.NOTIFY_STATES:
        assert m.parse_client(m.encode(m.NotifyState("ann-1", state))) == m.NotifyState("ann-1", state)
    assert m.parse_client(hello(in_house=True)).in_house is True
    assert m.parse_client(hello()).in_house is None
