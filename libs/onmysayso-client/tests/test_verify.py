"""Tests for ``onmysayso_client.verify`` against an in-process fake core transport (sandbox blocks loopback TCP connects).

The fake WebSocket session speaks the real ``onmysayso_protocol`` wire frames and drives the real ``CoreBrain`` client.
"""

from __future__ import annotations

import asyncio
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from onmysayso_protocol import messages as m

from onmysayso_client import verify as verify_mod
from onmysayso_client.core_brain import CoreBrain, account_tag
from onmysayso_client.settings import ConfigError
from onmysayso_client.verify import (
    DELAYED_TASK_PROMPT,
    ROOM_PROMPT,
    format_report,
    load_verify_config,
    main,
    run_verify,
)

TOKEN = "not-a-token"
SECRET_UTTERANCE = "the canary reply nobody should read"


@dataclass
class FakeCoreBehavior:
    expected_token: str = TOKEN
    features: list[str] = field(default_factory=lambda: ["speaker_attestation", "voice_session", "smoke_check"])
    refuse_accounts: set[str] = field(default_factory=set)
    router_routed: bool | None = None
    router_reply: str = "You have no timers running."
    room_reply: str = f"You are in the kitchen. {SECRET_UTTERANCE}"
    room_error: str | None = None
    delayed_reply: str = f"Okay, I'll remind you in five seconds. {SECRET_UTTERANCE}"
    delayed_notify_text: str | None = f"Time is up: pineapple. {SECRET_UTTERANCE}"
    delayed_notify_kind: str = "timer"
    delayed_notify_label: str | None = "pineapple"
    delayed_notify_duration_s: int | None = 5
    delayed_notify_delay_s: float = 0.02
    delayed_error: str | None = None
    pre_turn_notify_text: str | None = None
    hang_on_turn: bool = False
    identified_accounts: list[str] = field(default_factory=list)
    seen_turns: list[str] = field(default_factory=list)
    seen_turn_frames: list[m.TurnStart] = field(default_factory=list)
    seen_hellos: list[m.Hello] = field(default_factory=list)


class _FakeTransport:
    def get_extra_info(self, name: str) -> Any:
        return ("127.0.0.1", 18765) if name == "peername" else None


class _FakeConn:
    transport = _FakeTransport()


class _FakeResponse:
    history: tuple[Any, ...] = ()
    connection = _FakeConn()


class _FakeWebSocket:
    def __init__(self, behavior: FakeCoreBehavior) -> None:
        self._behavior = behavior
        self._response = _FakeResponse()
        self._inbox: asyncio.Queue[aiohttp.WSMessage] = asyncio.Queue()
        self._tasks: list[asyncio.Task[None]] = []
        self.closed = False

    def _enqueue(self, msg: Any) -> None:
        if not self.closed:
            self._inbox.put_nowait(aiohttp.WSMessage(type=aiohttp.WSMsgType.TEXT, data=m.encode(msg), extra=None))

    async def send_str(self, raw: str) -> None:
        msg = m.parse_client(raw)
        if isinstance(msg, m.Hello):
            self._behavior.seen_hellos.append(msg)
            if msg.token != self._behavior.expected_token:
                self._enqueue(m.Error(code="unauthorized", message="bad token", fatal=True))
                await self.close()
                return
            self._enqueue(
                m.HelloOk(
                    protocol=1,
                    session="s-verify",
                    mode="normal",
                    guest=True,
                    child=False,
                    features=list(self._behavior.features),
                )
            )
        elif isinstance(msg, m.SpeakerIdentify):
            self._behavior.identified_accounts.append(msg.account)
            if msg.account in self._behavior.refuse_accounts:
                self._enqueue(m.SpeakerState(account=msg.account, state="unknown", reason="identify_refused"))
            else:
                self._enqueue(m.SpeakerState(account=msg.account, state="identified", reason="identified"))
                if self._behavior.pre_turn_notify_text is not None:
                    text = self._behavior.pre_turn_notify_text
                    self._behavior.pre_turn_notify_text = None
                    self._enqueue(m.Notify(kind="timer", notify_id="n-stale", text=text, duration_s=5))
        elif isinstance(msg, m.TurnStart):
            text = msg.text or ""
            self._behavior.seen_turns.append(text)
            self._behavior.seen_turn_frames.append(msg)
            if self._behavior.hang_on_turn:
                return
            if text == ROOM_PROMPT:
                if self._behavior.room_error:
                    self._enqueue(m.Error(code=self._behavior.room_error, message="failed", turn_id=msg.turn_id))
                else:
                    self._enqueue(m.ReplyText(turn_id=msg.turn_id, seq=0, delta=self._behavior.room_reply))
                    self._enqueue(m.ReplyDone(turn_id=msg.turn_id, reason="complete"))
            elif text == verify_mod.ROUTER_PROMPT:
                self._enqueue(m.ReplyText(turn_id=msg.turn_id, seq=0, delta=self._behavior.router_reply))
                self._enqueue(m.ReplyDone(turn_id=msg.turn_id, reason="complete", routed=self._behavior.router_routed))
            elif text == DELAYED_TASK_PROMPT:
                if self._behavior.delayed_error:
                    self._enqueue(m.Error(code=self._behavior.delayed_error, message="failed", turn_id=msg.turn_id))
                else:
                    self._enqueue(m.ReplyText(turn_id=msg.turn_id, seq=0, delta=self._behavior.delayed_reply))
                    self._enqueue(m.ReplyDone(turn_id=msg.turn_id, reason="complete"))
                    if self._behavior.delayed_notify_text is not None:
                        notify_text = self._behavior.delayed_notify_text
                        notify_kind = self._behavior.delayed_notify_kind
                        notify_label = self._behavior.delayed_notify_label
                        notify_dur = self._behavior.delayed_notify_duration_s
                        delay_s = self._behavior.delayed_notify_delay_s

                        async def emit(
                            ntext: str = notify_text,
                            nkind: str = notify_kind,
                            nlabel: str | None = notify_label,
                            ndur: int | None = notify_dur,
                            delay: float = delay_s,
                        ) -> None:
                            await asyncio.sleep(delay)
                            self._enqueue(
                                m.Notify(kind=nkind, notify_id="n-1", text=ntext, label=nlabel, duration_s=ndur)
                            )

                        self._tasks.append(asyncio.create_task(emit()))
            else:
                self._enqueue(m.ReplyText(turn_id=msg.turn_id, seq=0, delta="unexpected prompt"))
                self._enqueue(m.ReplyDone(turn_id=msg.turn_id, reason="complete"))
        elif isinstance(msg, m.TurnCancel):
            self._enqueue(m.ReplyDone(turn_id=msg.turn_id or "t-0", reason="cancelled"))

    async def receive(self) -> aiohttp.WSMessage:
        return await self._inbox.get()

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            for task in self._tasks:
                task.cancel()
            self._tasks.clear()
            self._inbox.put_nowait(aiohttp.WSMessage(type=aiohttp.WSMsgType.CLOSE, data=1000, extra=None))


class FakeSession:
    def __init__(self, behavior: FakeCoreBehavior) -> None:
        self.behavior = behavior
        self.closed = False
        self.trust_env = False
        self._default_proxy = None
        self.sockets: list[_FakeWebSocket] = []

    async def ws_connect(self, _url: str, **_kwargs: Any) -> _FakeWebSocket:
        ws = _FakeWebSocket(self.behavior)
        self.sockets.append(ws)
        return ws

    async def close(self) -> None:
        self.closed = True


def _write_toml(
    tmp_path: Path,
    extra: str = "",
    *,
    room_name: str = "kitchen",
    room_kind: str = "private",
    room_account: str | None = "kitchen-room",
) -> Path:
    acct_line = f'account = "{room_account}"\n' if room_account is not None else ""
    text = (
        f'[room]\nname = "{room_name}"\nkind = "{room_kind}"\n{acct_line}\n'
        f'[core]\nurl = "ws://127.0.0.1:18765/ws"\ndevice_id = "kitchen-voice"\ntoken_env = "VERIFY_TOKEN"\n\n'
        f"{extra}"
    )
    path = tmp_path / "sat.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _by_name(results: list[Any]) -> dict[str, Any]:
    return {r.name: r for r in results}


async def test_all_checks_pass_and_turn_detector_skips_when_absent(tmp_path: Path):
    behavior = FakeCoreBehavior()
    # Real satellite configs have no [listening] turn_detector keys.
    cfg = load_verify_config(_write_toml(tmp_path))
    results = await run_verify(cfg, TOKEN, environ={}, session=FakeSession(behavior), notify_timeout_s=1.0)
    by = _by_name(results)
    assert len(results) == 7
    assert all(r.ok for r in results), format_report(results)
    assert by["turn_detector"].skipped
    assert by["router"].skipped
    assert "not configured" in by["turn_detector"].detail
    assert all(h.smoke is True for h in behavior.seen_hellos)
    assert all(f.privacy_hint is None for f in behavior.seen_turn_frames)
    assert "RAW AUDIO RECORDING: OFF" in by["recording"].detail
    report = format_report(results)
    assert "SKIP turn_detector: not configured" in report
    assert "4 passed, 3 skipped, 0 failed" in report
    assert TOKEN not in report
    assert SECRET_UTTERANCE not in report


@pytest.mark.parametrize(("state", "line"), [
    ("on", "PASS web_voice: on; the speech-to-text and text-to-speech servers answer"),
    ("text_only", "PASS web_voice: on, replies are text only"),
    ("off", "SKIP web_voice: off"),
    ("down", "FAIL web_voice: on, but a speech server does not answer"),
])
async def test_the_report_says_whether_web_voice_is_on(tmp_path: Path, state: str, line: str):
    behavior = FakeCoreBehavior()
    behavior.features.append(f"web_voice_{state}")
    cfg = load_verify_config(_write_toml(tmp_path))
    results = await run_verify(cfg, TOKEN, environ={}, session=FakeSession(behavior), notify_timeout_s=1.0)
    assert line in format_report(results)


EXAMPLE = Path(__file__).resolve().parents[3] / "apps" / "esphome-satellite" / "config.example.toml"


@pytest.mark.skipif(not EXAMPLE.exists(), reason="a library-only checkout has no app; the whole gate runs this")
def test_esphome_example_config_is_accepted_by_verify(tmp_path: Path):
    example_path = EXAMPLE
    raw = tomllib.loads(example_path.read_text(encoding="utf-8"))
    assert "room" in raw and "core" in raw
    sat = tmp_path / "esphome.toml"
    sat.write_text(example_path.read_text(encoding="utf-8"), encoding="utf-8")
    cfg = load_verify_config(sat)
    behavior = FakeCoreBehavior(
        delayed_notify_text="Your timer is done.",
        delayed_notify_label=None,
        delayed_notify_duration_s=5,
    )
    results = asyncio.run(run_verify(cfg, TOKEN, environ={}, session=FakeSession(behavior), notify_timeout_s=1.0))
    by = _by_name(results)
    assert all(r.ok for r in results), format_report(results)
    assert by["turn_detector"].skipped
    assert by["notify"].ok
    assert all(f.privacy_hint == "restricted" for f in behavior.seen_turn_frames)


async def test_people_ignores_room_and_wake_word_accounts_and_uses_unknown_restricted(tmp_path: Path):
    behavior = FakeCoreBehavior(
        delayed_notify_text="Your timer is done.",
        delayed_notify_label=None,
        delayed_notify_duration_s=5,
    )
    extra = (
        '[wake_words]\nokay_nabu = "kitchen-wake-ignored"\n\n'
        '[people]\nunknown = "kitchen-unknown"\n'
        'accounts = { alex = "kitchen-alex", sam = "kitchen-sam" }\n'
        'newcomers = { robin = "kitchen-robin" }\n'
    )
    cfg = load_verify_config(_write_toml(tmp_path, extra, room_account="kitchen-room-ignored"))
    by = _by_name(await run_verify(cfg, TOKEN, environ={}, session=FakeSession(behavior), notify_timeout_s=1.0))
    assert all(r.ok for r in by.values())
    assert set(behavior.identified_accounts) == {
        "kitchen-unknown",
        "kitchen-alex",
        "kitchen-sam",
        "kitchen-robin",
    }
    assert "kitchen-room-ignored" not in behavior.identified_accounts
    assert "kitchen-wake-ignored" not in behavior.identified_accounts
    assert behavior.seen_turn_frames
    assert all(f.speaker is not None and f.speaker.account == "kitchen-unknown" for f in behavior.seen_turn_frames)
    assert all(f.privacy_hint == "restricted" for f in behavior.seen_turn_frames)


async def test_people_never_falls_back_to_person_when_unknown_fails(tmp_path: Path):
    behavior = FakeCoreBehavior(refuse_accounts={"kitchen-unknown"})
    extra = (
        '[people]\nunknown = "kitchen-unknown"\n'
        'accounts = { alex = "kitchen-alex" }\n'
    )
    cfg = load_verify_config(_write_toml(tmp_path, extra, room_account=None))
    by = _by_name(await run_verify(cfg, TOKEN, environ={}, session=FakeSession(behavior), notify_timeout_s=0.5))
    assert not by["accounts"].ok
    assert account_tag("kitchen-unknown") in by["accounts"].detail
    assert "kitchen-unknown" not in by["accounts"].detail
    assert not by["room"].ok
    assert not by["notify"].ok
    assert behavior.seen_turn_frames == []


async def test_shared_room_sends_restricted_and_accepts_quiet_timer_notify(tmp_path: Path):
    behavior = FakeCoreBehavior(
        delayed_notify_text="Your timer is done.",
        delayed_notify_label=None,
        delayed_notify_duration_s=5,
    )
    cfg = load_verify_config(_write_toml(tmp_path, room_kind="shared"))
    by = _by_name(await run_verify(cfg, TOKEN, environ={}, session=FakeSession(behavior), notify_timeout_s=1.0))
    assert all(r.ok for r in by.values())
    assert len(behavior.seen_turn_frames) == 2
    assert all(f.privacy_hint == "restricted" for f in behavior.seen_turn_frames)
    assert "duration_s=5" in by["notify"].detail

    # Wrong duration or non-timer notify must fail on quiet turns.
    bad_dur = FakeCoreBehavior(
        delayed_notify_text="Your timer is done.",
        delayed_notify_label=None,
        delayed_notify_duration_s=10,
    )
    by_bad = _by_name(await run_verify(cfg, TOKEN, environ={}, session=FakeSession(bad_dur), notify_timeout_s=0.1))
    assert not by_bad["notify"].ok

    bad_kind = FakeCoreBehavior(
        delayed_notify_kind="announcement",
        delayed_notify_text="pineapple",
        delayed_notify_duration_s=5,
    )
    by_kind = _by_name(await run_verify(cfg, TOKEN, environ={}, session=FakeSession(bad_kind), notify_timeout_s=0.1))
    assert not by_kind["notify"].ok


async def test_older_core_without_smoke_check_closes_before_identify_and_runs_no_turns(tmp_path: Path):
    from onmysayso_client.core_brain import SPOKEN_ERRORS, CoreProtocolError, _CoreClient
    from onmysayso_voice.speakerid.policy import Tier
    from onmysayso_voice.transport.access import access_for
    import dataclasses

    behavior = FakeCoreBehavior(features=["speaker_attestation", "voice_session"])
    session = FakeSession(behavior)
    cfg = load_verify_config(_write_toml(tmp_path))
    results = await run_verify(cfg, TOKEN, environ={}, session=session, notify_timeout_s=1.0)
    by = _by_name(results)
    assert not by["accounts"].ok
    assert "smoke_check" in by["accounts"].detail
    assert "upgrade and restart" in by["accounts"].detail.lower()
    assert not by["room"].ok
    assert not by["notify"].ok
    assert behavior.identified_accounts == []
    assert behavior.seen_turns == []
    assert session.sockets and all(ws.closed for ws in session.sockets)

    # Multi-account config stops after the first old-core handshake (no extra connections, no identify, no turns).
    extra = '[people]\nunknown = "kitchen-unknown"\naccounts = { alex = "kitchen-alex" }\n'
    cfg_multi = load_verify_config(_write_toml(tmp_path, extra, room_account=None))
    behavior_m = FakeCoreBehavior(features=["speaker_attestation", "voice_session"])
    session_m = FakeSession(behavior_m)
    res_m = await run_verify(cfg_multi, TOKEN, environ={}, session=session_m, notify_timeout_s=1.0)
    assert not _by_name(res_m)["accounts"].ok
    assert len(session_m.sockets) == 1
    assert session_m.sockets[0].closed
    assert behavior_m.identified_accounts == []
    assert behavior_m.seen_turns == []

    # Direct _CoreClient raises CoreProtocolError and closes right after hello.ok.
    behavior_c = FakeCoreBehavior(features=["speaker_attestation", "voice_session"])
    session_c = FakeSession(behavior_c)
    client = _CoreClient(cfg.core, TOKEN, "kitchen", "kitchen-room", lambda: session_c, smoke=True)
    with pytest.raises(CoreProtocolError, match="smoke_check"):
        await client.ensure_connected()
    assert session_c.sockets and session_c.sockets[0].closed
    assert behavior_c.identified_accounts == []
    assert behavior_c.seen_turns == []

    # Direct CoreBrain.reply() without ensure_connected() also refuses before speaker.identify and turn.start.
    behavior_r = FakeCoreBehavior(features=["speaker_attestation", "voice_session"])
    session_r = FakeSession(behavior_r)
    brain = CoreBrain(cfg.core, TOKEN, room="kitchen", session=session_r, smoke=True)
    access = dataclasses.replace(access_for(Tier.ADULT, None), person="kitchen-room")
    out = await brain.reply(ROOM_PROMPT, [], access)
    assert out == SPOKEN_ERRORS["core_old"]
    assert brain.last_protocol_error and "upgrade and restart" in brain.last_protocol_error.lower()
    assert session_r.sockets and session_r.sockets[0].closed
    assert behavior_r.identified_accounts == []
    assert behavior_r.seen_turns == []


async def test_ha_only_announce_mode_skips_notify_and_never_runs_delayed_task(tmp_path: Path):
    behavior = FakeCoreBehavior(features=["speaker_attestation", "voice_session", "smoke_check", "announce_ha_only"])
    cfg = load_verify_config(_write_toml(tmp_path))
    results = await run_verify(cfg, TOKEN, environ={}, session=FakeSession(behavior), notify_timeout_s=1.0)
    by = _by_name(results)
    assert all(r.ok for r in results)
    assert by["notify"].skipped
    assert "ha_only" in by["notify"].detail
    assert DELAYED_TASK_PROMPT not in behavior.seen_turns
    assert "SKIP notify:" in format_report(results)


async def test_accounts_check_fails_when_any_account_is_refused_without_clear_name(tmp_path: Path):
    behavior = FakeCoreBehavior(refuse_accounts={"kitchen-robin"})
    extra = (
        '[people]\nunknown = "kitchen-unknown"\n'
        'accounts = { alex = "kitchen-alex" }\n'
        'newcomers = { robin = "kitchen-robin" }\n'
    )
    cfg = load_verify_config(_write_toml(tmp_path, extra, room_account=None))
    by = _by_name(await run_verify(cfg, TOKEN, environ={}, session=FakeSession(behavior), notify_timeout_s=1.0))
    assert not by["accounts"].ok
    assert account_tag("kitchen-robin") in by["accounts"].detail
    assert "kitchen-robin" not in by["accounts"].detail
    assert by["room"].ok  # unknown connected and ran room check


async def test_accounts_check_fails_when_no_accounts_configured(tmp_path: Path):
    cfg = load_verify_config(_write_toml(tmp_path, room_account=None))
    by = _by_name(await run_verify(cfg, TOKEN, environ={}, session=FakeSession(FakeCoreBehavior()), notify_timeout_s=0.5))
    assert not by["accounts"].ok
    assert not by["room"].ok
    assert not by["notify"].ok
    assert not by["recording"].ok
    assert "not connected" in by["recording"].detail


async def test_accounts_check_fails_on_bad_token_and_recording_unknown(tmp_path: Path):
    cfg = load_verify_config(_write_toml(tmp_path))
    results = await run_verify(
        cfg,
        "WRONG_CANARY_TOKEN_XYZ",
        environ={},
        session=FakeSession(FakeCoreBehavior()),
        notify_timeout_s=0.5,
    )
    by = _by_name(results)
    assert not by["accounts"].ok
    assert not by["recording"].ok
    assert "not connected" in by["recording"].detail
    assert "WRONG_CANARY_TOKEN_XYZ" not in format_report(results)


@pytest.mark.parametrize(
    "room_name, reply, expected_ok",
    [
        ("kitchen", f"You are in the garage. {SECRET_UTTERANCE}", False),
        ("den", "You are near the garden.", False),
        ("den", "I am not sure, maybe the garden.", False),
        ("office", "Ask the officer.", False),
        ("kitchen", "I don't know whether you are in the kitchen.", False),
        ("living_room", "You are in the living room.", True),
        ("kitchen", "You are in the kitchen.", True),
    ],
)
async def test_room_check_word_boundaries_and_uncertainty(tmp_path: Path, room_name: str, reply: str, expected_ok: bool):
    behavior = FakeCoreBehavior(room_reply=reply)
    cfg = load_verify_config(_write_toml(tmp_path, room_name=room_name))
    results = await run_verify(cfg, TOKEN, environ={}, session=FakeSession(behavior), notify_timeout_s=1.0)
    by = _by_name(results)
    assert by["room"].ok is expected_ok
    assert SECRET_UTTERANCE not in format_report(results)


async def test_recording_uses_satellite_rules_and_reports_everyone_vs_one_account(tmp_path: Path):
    debug_core = FakeCoreBehavior(features=["speaker_attestation", "voice_session", "smoke_check", "debug_log"])
    rec_dir = str(tmp_path / "rec")

    # (a) dir + account + consent WITHOUT enabled=true -> OFF -> FAIL with debug_log
    cfg_no_enabled = load_verify_config(
        _write_toml(tmp_path, f'[recording]\nconsent = true\ndir = "{rec_dir}"\naccount = "*"\n')
    )
    by_ne = _by_name(await run_verify(cfg_no_enabled, TOKEN, environ={}, session=FakeSession(debug_core), notify_timeout_s=1.0))
    assert not by_ne["recording"].ok
    assert "RAW AUDIO RECORDING: OFF" in by_ne["recording"].detail

    # (b) enabled=true + consent=true WITHOUT dir -> FAIL (satellite refuses to start)
    cfg_no_dir = load_verify_config(_write_toml(tmp_path, "[recording]\nenabled = true\nconsent = true\n"))
    by_nd = _by_name(await run_verify(cfg_no_dir, TOKEN, environ={}, session=FakeSession(debug_core), notify_timeout_s=1.0))
    assert not by_nd["recording"].ok
    assert "dir is required" in by_nd["recording"].detail

    # (c) env sets ONLY ACCOUNT_ENV while file has enabled=true -> env wins -> OFF -> FAIL with debug_log
    cfg_enabled = load_verify_config(
        _write_toml(tmp_path, f'[recording]\nenabled = true\nconsent = true\ndir = "{rec_dir}"\naccount = "*"\n')
    )
    by_env_acct = _by_name(
        await run_verify(
            cfg_enabled,
            TOKEN,
            environ={"ONMYSAYSO_RAW_AUDIO_ACCOUNT": "kitchen-room"},
            session=FakeSession(debug_core),
            notify_timeout_s=1.0,
        )
    )
    assert not by_env_acct["recording"].ok
    assert "RAW AUDIO RECORDING: OFF" in by_env_acct["recording"].detail

    # (d) EVERYONE passes even with debug_log
    by_all = _by_name(await run_verify(cfg_enabled, TOKEN, environ={}, session=FakeSession(debug_core), notify_timeout_s=1.0))
    assert by_all["recording"].ok
    assert "EVERYONE" in by_all["recording"].detail

    # (e) one-account recording with multiple configured accounts -> FAIL with debug_log, says '1 account'
    cfg_one = load_verify_config(
        _write_toml(
            tmp_path,
            f'[wake_words]\nokay_nabu = "kitchen-wake"\n\n'
            f'[recording]\nenabled = true\nconsent = true\ndir = "{rec_dir}"\naccount = "kitchen-room"\n',
        )
    )
    by_one = _by_name(await run_verify(cfg_one, TOKEN, environ={}, session=FakeSession(debug_core), notify_timeout_s=1.0))
    assert not by_one["recording"].ok
    assert "1 account" in by_one["recording"].detail
    assert "not everyone is recorded" in by_one["recording"].detail

    # (f) one-account recording with account NOT on this device -> FAIL
    cfg_wrong_acct = load_verify_config(
        _write_toml(
            tmp_path,
            f'[recording]\nenabled = true\nconsent = true\ndir = "{rec_dir}"\naccount = "other-room"\n',
        )
    )
    by_wrong = _by_name(
        await run_verify(cfg_wrong_acct, TOKEN, environ={}, session=FakeSession(FakeCoreBehavior()), notify_timeout_s=1.0)
    )
    assert not by_wrong["recording"].ok
    assert "other-room" not in by_wrong["recording"].detail
    assert "not configured on this device" in by_wrong["recording"].detail


async def test_recording_fails_when_on_without_consent_or_env_misconfigured(tmp_path: Path):
    rec_dir = str(tmp_path / "rec")
    cfg_toml = load_verify_config(_write_toml(tmp_path, f'[recording]\nenabled = true\ndir = "{rec_dir}"\n'))
    by_toml = _by_name(await run_verify(cfg_toml, TOKEN, environ={}, session=FakeSession(FakeCoreBehavior()), notify_timeout_s=1.0))
    assert not by_toml["recording"].ok
    assert "consent = true" in by_toml["recording"].detail

    cfg_env = load_verify_config(_write_toml(tmp_path))
    env = {"ONMYSAYSO_RAW_AUDIO_DIR": rec_dir, "ONMYSAYSO_RAW_AUDIO_ACCOUNT": "kitchen-room"}
    by_env = _by_name(await run_verify(cfg_env, TOKEN, environ=env, session=FakeSession(FakeCoreBehavior()), notify_timeout_s=1.0))
    assert not by_env["recording"].ok
    assert "RAW AUDIO RECORDING: ON" in by_env["recording"].detail
    assert "EVERYONE" in by_env["recording"].detail

    cfg_bad = load_verify_config(_write_toml(tmp_path, "[recording]\nconsent = true\n"))
    by_bad = _by_name(
        await run_verify(cfg_bad, TOKEN, environ={"ONMYSAYSO_RAW_AUDIO_DIR": rec_dir}, session=FakeSession(FakeCoreBehavior()), notify_timeout_s=1.0)
    )
    assert not by_bad["recording"].ok
    assert "RAW AUDIO RECORDING: OFF" in by_bad["recording"].detail


async def test_turn_detector_silence_passes_and_non_silence_enforces_limit(tmp_path: Path):
    silence_cfg = load_verify_config(
        _write_toml(tmp_path, '[listening]\nturn_detector = "silence"\nturn_detector_min_silence_ms = 900\n')
    )
    res_silence = _by_name(
        await run_verify(silence_cfg, TOKEN, environ={}, session=FakeSession(FakeCoreBehavior()), notify_timeout_s=1.0)
    )["turn_detector"]
    assert res_silence.ok and not res_silence.skipped

    too_high_cfg = load_verify_config(
        _write_toml(tmp_path, '[listening]\nturn_detector = "smart_turn"\nturn_detector_min_silence_ms = 451\n')
    )
    res_high = _by_name(
        await run_verify(too_high_cfg, TOKEN, environ={}, session=FakeSession(FakeCoreBehavior()), notify_timeout_s=1.0)
    )["turn_detector"]
    assert not res_high.ok
    assert "451" in res_high.detail and "450" in res_high.detail

    missing_cfg = load_verify_config(_write_toml(tmp_path, '[listening]\nturn_detector = "smart_turn"\n'))
    res_missing = _by_name(
        await run_verify(missing_cfg, TOKEN, environ={}, session=FakeSession(FakeCoreBehavior()), notify_timeout_s=1.0)
    )["turn_detector"]
    assert not res_missing.ok
    assert "450" in res_missing.detail

    longer_ok = load_verify_config(
        _write_toml(tmp_path, '[listening]\nturn_silence_s = 0.9\nturn_detector = "smart_turn"\nturn_detector_min_silence_ms = 750\n')
    )
    res_longer_ok = _by_name(
        await run_verify(longer_ok, TOKEN, environ={}, session=FakeSession(FakeCoreBehavior()), notify_timeout_s=1.0)
    )["turn_detector"]
    assert res_longer_ok.ok

    longer_bad = load_verify_config(
        _write_toml(tmp_path, '[listening]\nturn_silence_s = 0.9\nturn_detector = "smart_turn"\nturn_detector_min_silence_ms = 751\n')
    )
    res_longer_bad = _by_name(
        await run_verify(longer_bad, TOKEN, environ={}, session=FakeSession(FakeCoreBehavior()), notify_timeout_s=1.0)
    )["turn_detector"]
    assert not res_longer_bad.ok
    assert "750" in res_longer_bad.detail

    people_cfg = load_verify_config(
        _write_toml(
            tmp_path,
            '[listening]\nturn_silence_s = 1.2\nturn_detector = "smart_turn"\nturn_detector_min_silence_ms = 451\n'
            '[people]\nprofiles = "voices.npz"\nunknown = "kitchen-unknown"\naccounts = { maya = "kitchen-maya" }\n',
        )
    )
    res_people = _by_name(
        await run_verify(people_cfg, TOKEN, environ={}, session=FakeSession(FakeCoreBehavior()), notify_timeout_s=1.0)
    )["turn_detector"]
    assert not res_people.ok
    assert "450" in res_people.detail


@pytest.mark.parametrize("extra", ["", 'turn_detector = "silence"\n'])
@pytest.mark.parametrize("value", [0.29, 3.01, -0.5, 10.0])
def test_parse_verify_config_rejects_out_of_range_turn_silence_s(tmp_path: Path, extra: str, value: float):
    path = _write_toml(tmp_path, f"[listening]\nturn_silence_s = {value}\n{extra}")
    with pytest.raises(ConfigError, match="turn_silence_s.*0\\.3.*3\\.0"):
        load_verify_config(path)


@pytest.mark.parametrize("value", [0.3, 3.0])
def test_parse_verify_config_accepts_boundary_turn_silence_s(tmp_path: Path, value: float):
    cfg = load_verify_config(_write_toml(tmp_path, f"[listening]\nturn_silence_s = {value}\n"))
    assert cfg.turn_silence_ms == round(value * 1000)


async def test_notify_refusals_curly_apostrophe_stale_notify_and_core_errors(tmp_path: Path):
    cfg = load_verify_config(_write_toml(tmp_path))

    # Timeout
    by_silent = _by_name(
        await run_verify(cfg, TOKEN, environ={}, session=FakeSession(FakeCoreBehavior(delayed_notify_text=None)), notify_timeout_s=0.1)
    )
    assert not by_silent["notify"].ok

    # Curly apostrophe refusal must be caught and never leak reply text.
    by_curly = _by_name(
        await run_verify(
            cfg,
            TOKEN,
            environ={},
            session=FakeSession(FakeCoreBehavior(delayed_reply="I can\u2019t unlock that.", delayed_notify_text=None)),
            notify_timeout_s=0.5,
        )
    )
    assert not by_curly["notify"].ok
    assert "lock or cover" in by_curly["notify"].detail
    assert "unlock that" not in by_curly["notify"].detail

    # One-sided words (lock word without refusal, or refusal without lock word) are NOT lock/cover refusals.
    by_one_sided_lock = _by_name(
        await run_verify(
            cfg,
            TOKEN,
            environ={},
            session=FakeSession(FakeCoreBehavior(delayed_reply="The garage is closed.")),
            notify_timeout_s=0.5,
        )
    )
    assert by_one_sided_lock["notify"].ok

    by_one_sided_refusal = _by_name(
        await run_verify(
            cfg,
            TOKEN,
            environ={},
            session=FakeSession(FakeCoreBehavior(delayed_reply="I can't help with that right now.")),
            notify_timeout_s=0.5,
        )
    )
    assert by_one_sided_refusal["notify"].ok

    # Refusal in notify frame must fail and hide notify text.
    by_nref = _by_name(
        await run_verify(
            cfg,
            TOKEN,
            environ={},
            session=FakeSession(FakeCoreBehavior(delayed_notify_text="Sorry, covers are restricted here.")),
            notify_timeout_s=0.5,
        )
    )
    assert not by_nref["notify"].ok
    assert "lock or cover" in by_nref["notify"].detail
    assert "covers are restricted" not in by_nref["notify"].detail

    # Pre-turn stale pineapple notify must be drained and must NOT falsely pass.
    by_stale = _by_name(
        await run_verify(
            cfg,
            TOKEN,
            environ={},
            session=FakeSession(FakeCoreBehavior(pre_turn_notify_text="stale pineapple", delayed_notify_text=None)),
            notify_timeout_s=0.1,
        )
    )
    assert not by_stale["notify"].ok

    # Core errors on room and delayed task turns.
    by_err = _by_name(
        await run_verify(
            cfg,
            TOKEN,
            environ={},
            session=FakeSession(FakeCoreBehavior(room_error="internal", delayed_error="busy")),
            notify_timeout_s=0.5,
        )
    )
    assert not by_err["room"].ok and "core error" in by_err["room"].detail
    assert not by_err["notify"].ok and "core error" in by_err["notify"].detail


async def test_total_timeout_bounds_hanging_core(tmp_path: Path):
    cfg = load_verify_config(_write_toml(tmp_path))
    started = time.monotonic()
    results = await run_verify(
        cfg,
        TOKEN,
        environ={},
        session=FakeSession(FakeCoreBehavior(hang_on_turn=True)),
        total_timeout_s=0.4,
        notify_timeout_s=0.4,
    )
    elapsed = time.monotonic() - started
    by = _by_name(results)
    assert elapsed < 2.0
    assert not by["room"].ok
    assert "timed out" in by["room"].detail
    assert not by["notify"].ok
    assert "timed out" in by["notify"].detail


def test_cli_exit_codes_and_missing_token_and_no_inline_token(tmp_path: Path, monkeypatch, capsys):
    def fake_brain(core_cfg, token, room="", *, session=None, records_all=False, smoke=False):
        return CoreBrain(
            core_cfg,
            token,
            room=room,
            session=FakeSession(FakeCoreBehavior()),
            records_all=records_all,
            smoke=smoke,
        )

    monkeypatch.setattr(verify_mod, "CoreBrain", fake_brain)
    sat = _write_toml(tmp_path)
    code = main(["--config", str(sat), "--notify-timeout", "1"], environ={"VERIFY_TOKEN": TOKEN})
    out = capsys.readouterr()
    assert code == 0, out.out + out.err
    lines = [ln for ln in out.out.splitlines() if ln.strip()]
    assert len(lines) == 8
    assert lines[3].startswith("SKIP turn_detector:")
    assert lines[4].startswith("SKIP router:")
    assert lines[6] == "SKIP web_voice: core does not report web voice"
    assert lines[7] == "Summary: 4 passed, 3 skipped, 0 failed"
    assert TOKEN not in out.out and TOKEN not in out.err
    assert SECRET_UTTERANCE not in out.out and SECRET_UTTERANCE not in out.err

    # Failing run exits 1
    def fake_brain_fail(core_cfg, token, room="", *, session=None, records_all=False, smoke=False):
        return CoreBrain(
            core_cfg,
            token,
            room=room,
            session=FakeSession(FakeCoreBehavior(room_reply="hallway")),
            records_all=records_all,
            smoke=smoke,
        )

    monkeypatch.setattr(verify_mod, "CoreBrain", fake_brain_fail)
    assert main(["--config", str(sat), "--notify-timeout", "1"], environ={"VERIFY_TOKEN": TOKEN}) == 1
    assert "FAIL room:" in capsys.readouterr().out

    # Missing token env var exits 2
    assert main(["--config", str(sat)], environ={}) == 2
    assert "VERIFY_TOKEN" in capsys.readouterr().err

    # Inline token in TOML is rejected
    bad_inline = tmp_path / "inline.toml"
    bad_inline.write_text(
        '[room]\nname = "kitchen"\naccount = "k"\n'
        '[core]\nurl = "ws://127.0.0.1:1/ws"\ndevice_id = "d"\ntoken_env = "T"\ntoken = "nope"\n',
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="token must not appear"):
        load_verify_config(bad_inline)


async def test_router_check_reports_state_and_fails_when_enabled_but_not_routed(tmp_path: Path):
    cfg = load_verify_config(_write_toml(tmp_path))
    for tag, expected in (("router_off", "off"), ("router_none", "none")):
        b = FakeCoreBehavior(features=["speaker_attestation", "voice_session", "smoke_check", tag])
        by = _by_name(await run_verify(cfg, TOKEN, environ={}, session=FakeSession(b), notify_timeout_s=1.0))
        assert by["router"].ok and by["router"].skipped and expected in by["router"].detail

    b_pass = FakeCoreBehavior(
        features=["speaker_attestation", "voice_session", "smoke_check", "router_hosted", "router_timers"],
        router_routed=True,
    )
    by_pass = _by_name(await run_verify(cfg, TOKEN, environ={}, session=FakeSession(b_pass), notify_timeout_s=1.0))
    assert by_pass["router"].ok and not by_pass["router"].skipped and "hosted routed" in by_pass["router"].detail

    b_fail = FakeCoreBehavior(
        features=["speaker_attestation", "voice_session", "smoke_check", "router_hosted", "router_timers"],
        router_routed=False,
    )
    by_fail = _by_name(await run_verify(cfg, TOKEN, environ={}, session=FakeSession(b_fail), notify_timeout_s=1.0))
    assert not by_fail["router"].ok and "not routed" in by_fail["router"].detail

    # Shared room (restricted turn): hosted-only skips (never sends restricted to hosted); local tests and enforces routing.
    shared_cfg = load_verify_config(_write_toml(tmp_path, room_kind="shared"))
    b_shared_hosted = FakeCoreBehavior(
        features=["speaker_attestation", "voice_session", "smoke_check", "router_hosted", "router_timers"],
        delayed_notify_text="Your timer is done.", delayed_notify_label=None, delayed_notify_duration_s=5,
    )
    by_sh = _by_name(await run_verify(shared_cfg, TOKEN, environ={}, session=FakeSession(b_shared_hosted), notify_timeout_s=1.0))
    assert by_sh["router"].ok and by_sh["router"].skipped and verify_mod.ROUTER_PROMPT not in b_shared_hosted.seen_turns

    b_shared_local = FakeCoreBehavior(
        features=["speaker_attestation", "voice_session", "smoke_check", "router_local", "router_timers"],
        delayed_notify_text="Your timer is done.", delayed_notify_label=None, delayed_notify_duration_s=5,
        router_routed=True,
    )
    by_sl = _by_name(await run_verify(shared_cfg, TOKEN, environ={}, session=FakeSession(b_shared_local), notify_timeout_s=1.0))
    assert by_sl["router"].ok and not by_sl["router"].skipped and verify_mod.ROUTER_PROMPT in b_shared_local.seen_turns
