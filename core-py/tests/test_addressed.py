"""Tests for addressed-speech filtering: protocol, config, hosted gate, brain integration, local noul, and eval."""

from __future__ import annotations

import asyncio
import hashlib
import io
import itertools
import json
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from onmysayso_bench.addressed_eval import DEFAULT_DATASET, evaluate, format_report, load_dataset
from onmysayso_memory.memory import MODES
from onmysayso_protocol import messages as m
from onmysayso_providers.opencode_go import BillingSourceError, OpenCodeGoError
from onmysayso_router.route import OpenAIChoiceClient
from onmysayso_voice.transport.wake_gate import WakeGate

CORE_DIR = Path(__file__).resolve().parents[1]
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from household.timers import PersistentTimerScheduler  # noqa: E402
from household.brain import HouseholdBrain  # noqa: E402
from household.config import parse_config  # noqa: E402
from household.policy import decide_turn  # noqa: E402
from household.skill_router import SkillRouter, never_drop  # noqa: E402

GATEWAY_TOKEN = "gw-secret-token"
DEVICE_TOKEN = "dev-secret-token"


class FakeLLM:
    def __init__(self, reply: str = "Sure, done.") -> None:
        self.reply = reply
        self.calls: list[list[dict[str, Any]]] = []

    def chat(self, messages: list[dict[str, Any]], tools: Any, *, cancel: Any = None, **_: Any) -> Any:
        self.calls.append(messages)
        yield ("text", self.reply)


class FakeNoulClient:
    def __init__(self, score: Any = 0.9, *, delay_s: float = 0.0, error: Exception | None = None) -> None:
        self.score = score
        self.delay_s = delay_s
        self.error = error
        self.calls: list[tuple[str, dict[str, Any], dict[str, str]]] = []

    def systemone(self, model: str, state: str, questions: dict[str, str]) -> tuple[dict[str, float], None, float]:
        self.calls.append((model, json.loads(state), dict(questions)))
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        return {"addressed": self.score}, None, 1.0

    def choose(self, model: str, state: str, instructions: str, options: dict[str, str]) -> tuple[dict[str, float], None, float]:
        del model, state, instructions
        return {k: (0.99 if k == "none" else 0.01) for k in options}, None, 1.0


def _base_cfg(tmp_path: Path, decisions: dict[str, Any] | None = None, debug: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "version": 1,
        "state_dir": str(tmp_path / "state"),
        "devices": [
            {
                "device_id": "sat-1",
                "token_sha256": hashlib.sha256(GATEWAY_TOKEN.encode()).hexdigest(),
                "user": None,
                "ceiling": "unknown",
                "gateway": True,
                "attested_accounts": {"@alice:example.org": {"person": "Alice", "ceiling": "adult"}},
            },
            {
                "device_id": "web-1",
                "token_sha256": hashlib.sha256(DEVICE_TOKEN.encode()).hexdigest(),
                "user": "Alice",
                "ceiling": "adult",
            },
        ],
        "llm": {"url": "http://127.0.0.1:9999", "model": "local-m", "private_capable": True},
        "ha": {"url": "http://127.0.0.1:9998", "dry_run": True},
        **({"decisions": decisions} if decisions is not None else {}),
        **({"debug": debug} if debug is not None else {}),
    }


class _FakeConn:
    def __init__(self, room: str = "kitchen") -> None:
        self.room = room
        self.sent: list[Any] = []
        self.busy = False

    async def send_msg(self, msg: Any) -> None:
        self.sent.append(msg)

    async def error(self, code: str, msg: str, turn_id: str | None = None) -> None:
        self.sent.append((code, msg, turn_id))


def _make_brain(
    tmp_path: Path,
    noul: FakeNoulClient | None = None,
    local_noul: FakeNoulClient | None = None,
    decisions: dict[str, Any] | None = None,
    debug: dict[str, Any] | None = None,
    llm_reply: str = "Sure, done.",
) -> tuple[HouseholdBrain, FakeLLM, Any, _FakeConn]:
    raw = _base_cfg(tmp_path, decisions=decisions or {"router": "gemini-decision-2", "addressed": "on"}, debug=debug)
    hh = parse_config(raw)
    brain = HouseholdBrain(hh, decision_client=noul, local_decision_client=local_noul)
    fake_llm = FakeLLM(llm_reply)
    brain._local_llm = fake_llm
    brain._hosted_llm = None
    dev = hh.web_devices()["sat-1"]
    conn = _FakeConn()
    return brain, fake_llm, dev, conn


async def _identify(brain: HouseholdBrain, dev: Any, conn: _FakeConn, acct: str = "@alice:example.org") -> None:
    await brain.on_speaker_message(dev, conn, m.SpeakerIdentify(account=acct, method="account"))


async def _say(
    brain: HouseholdBrain,
    dev: Any,
    conn: _FakeConn,
    text: str,
    *,
    turn_id: str = "t1",
    turn_source: str | None = "followup",
    mode: str = "normal",
    acct: str = "@alice:example.org",
    privacy_hint: str | None = None,
) -> list[str]:
    speaker = m.TurnSpeaker(account=acct) if dev.gateway else None
    return [
        d async for d in brain.reply(
            conn=conn, device=dev, turn_id=turn_id, text=text,
            mode=mode, guest=False, child=False, speaker=speaker,
            privacy_hint=privacy_hint, listening_mode="wake_word", reply_max_words=40,
            turn_source=turn_source,
        )
    ]


# ---------------------------------------------------------------------------- protocol & wake_gate


def test_protocol_turn_source_and_reply_done_ignored() -> None:
    old = m.parse_client(json.dumps({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "hi"}))
    assert isinstance(old, m.TurnStart) and old.turn_source is None
    for src in ("wake", "followup"):
        parsed = m.parse_client(m.encode(m.TurnStart(turn_id="t1", input="text", text="hi", turn_source=src)))
        assert isinstance(parsed, m.TurnStart) and parsed.turn_source == src
    with pytest.raises(m.ProtocolError):
        m.parse_client(json.dumps({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "hi", "turn_source": "button"}))
    done_old = m.parse_server(json.dumps({"type": "reply.done", "turn_id": "t1"}))
    assert isinstance(done_old, m.ReplyDone) and done_old.ignored is None
    done_ig = m.parse_server(m.encode(m.ReplyDone(turn_id="t1", ignored=True)))
    assert isinstance(done_ig, m.ReplyDone) and done_ig.ignored is True


def _wait_addressed_record(caplog: pytest.LogCaptureFixture, timeout_s: float = 1.5) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for r in reversed(caplog.records):
            msg = r.getMessage()
            if msg.startswith("core_addressed "):
                return json.loads(msg.removeprefix("core_addressed "))
            if msg.startswith("core_turn "):
                rec = json.loads(msg.removeprefix("core_turn "))
                if "addressed" in rec:
                    return rec
        time.sleep(0.01)
    raise AssertionError("timed out waiting for addressed log record")


def test_wake_gate_tracks_kind_per_turn_and_speaker() -> None:
    now = [0.0]
    g = WakeGate(mode="wake_word", idle_s=10.0, clock=lambda: now[0])
    assert not hasattr(g, "last_kind")
    d1 = g.admit("a", "Librarian what time is it", b"")
    assert d1.action == "pass" and d1.kind == "wake"
    now[0] = 2.0
    d2 = g.admit("a", "and tomorrow", b"")
    assert d2.action == "pass" and d2.kind == "followup"
    # Bare wake word: the command that follows it counts as "wake", then the next turn is "followup".
    d_bare = g.admit("a", "Librarian", b"")
    assert d_bare.action == "ack" and d_bare.kind == "wake"
    d_cmd = g.admit("a", "turn off the lights", b"")
    assert d_cmd.action == "pass" and d_cmd.kind == "wake"
    d_next = g.admit("a", "and the hallway", b"")
    assert d_next.action == "pass" and d_next.kind == "followup"
    # Interleaved speakers do not overwrite each other's turn kind.
    assert g.admit("a", "Librarian", b"").kind == "wake"
    assert g.admit("b", "Librarian set a timer", b"").kind == "wake"
    assert g.admit("b", "for five minutes", b"").kind == "followup"
    assert g.admit("a", "turn off the kitchen light", b"").kind == "wake"
    # Engaged turn is labelled "engaged", not "followup".
    d_eng = g.admit("a", "is it an animal", b"", engaged=True)
    assert d_eng.action == "pass" and d_eng.kind == "engaged"
    # Always mode leaves kind unset.
    g_always = WakeGate(mode="always")
    d_always = g_always.admit("a", "hello", b"")
    assert d_always.action == "pass" and d_always.kind is None


# ---------------------------------------------------------------------------- config & startup


def test_config_addressed_defaults_and_validation(tmp_path: Path) -> None:
    dec = parse_config(_base_cfg(tmp_path)).decisions
    assert dec.addressed == "log"
    assert dec.addressed_wake_threshold == 0.05
    assert dec.addressed_followup_threshold == 0.30
    assert parse_config(_base_cfg(tmp_path, {"addressed": "off"})).decisions.addressed == "off"
    assert parse_config(_base_cfg(tmp_path, {"addressed": "on", "addressed_wake_threshold": 0.0, "addressed_followup_threshold": 1.0})).decisions.addressed == "on"
    for bad in ({"addressed": "maybe"}, {"addressed": True}, {"addressed_wake_threshold": -0.01}, {"addressed_followup_threshold": 1.01}, {"addressed_wake_threshold": True}):
        with pytest.raises(ValueError, match="addressed"):
            parse_config(_base_cfg(tmp_path, bad))


def test_startup_logs_when_addressed_cannot_work(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="core_py.brain"):
        HouseholdBrain(parse_config(_base_cfg(tmp_path, {"router": "off", "addressed": "on"})))
    assert any("no decision backend available" in r.message for r in caplog.records)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="core_py.brain"):
        HouseholdBrain(parse_config(_base_cfg(tmp_path, {"router": "off", "addressed": "off"})))
    assert any("addressed check: off" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------- hosted gate matrix & failure modes


def test_skill_router_addressed_hosted_gate_matrix() -> None:
    for ceiling, mode, guest_hint in itertools.product(("adult", "child", "guest", "household", "teen"), MODES, (False, True)):
        decision = decide_turn(ceiling=ceiling, user="Alice", mode=mode, guest_hint=guest_hint)
        expected = ceiling == "adult" and mode == "normal" and not guest_hint
        hosted = FakeNoulClient(0.2)
        router = SkillRouter(hosted)
        res = router.addressed("pass the salt", turn_source="followup", previous_reply="Done.", decision=decision)
        assert bool(hosted.calls) is expected, (ceiling, mode, guest_hint)
        assert res == (0.2 if expected else None)
        # Dual backend: non-hosted turns use local_client only.
        h2, l2 = FakeNoulClient(0.1), FakeNoulClient(0.8)
        res2 = SkillRouter(h2, local_client=l2).addressed("pass the salt", turn_source="followup", decision=decision)
        assert bool(h2.calls) is expected
        assert bool(l2.calls) is (not expected)
        assert res2 == (0.1 if expected else 0.8)


def test_skill_router_addressed_errors_timeout_and_billing() -> None:
    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    for bad in (float("nan"), 1.5, -0.1, True, "0.5"):
        assert SkillRouter(FakeNoulClient(bad)).addressed("hi", turn_source="followup", decision=dec) is None
    assert SkillRouter(FakeNoulClient(error=OpenCodeGoError("503"))).addressed("hi", turn_source="followup", decision=dec) is None
    assert SkillRouter(FakeNoulClient(0.2, delay_s=0.5), timeout_s=0.05).addressed("hi", turn_source="followup", decision=dec) is None
    billing_router = SkillRouter(FakeNoulClient(error=BillingSourceError("metered")))
    assert billing_router.addressed("hi", turn_source="followup", decision=dec) is None
    assert billing_router.disabled is True


def test_never_drop_matches_stop_and_cancel() -> None:
    for text in ("stop", "Stop the timer", "cancel", "cancel that please", "hey cancel"):
        assert never_drop(text), text
    for text in ("pass the salt", "did the dog go out", "turn off the lamp"):
        assert not never_drop(text), text


# ---------------------------------------------------------------------------- brain integration


def test_ignored_followup_speaks_nothing_calls_no_llm_writes_no_memory_and_logs(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    async def run() -> None:
        noul = FakeNoulClient(0.10)  # < followup threshold 0.30
        brain, llm, dev, conn = _make_brain(tmp_path, noul=noul, decisions={"router": "gemini-decision-2", "addressed": "on"})
        await _identify(brain, dev, conn)
        with caplog.at_level(logging.INFO, logger="core_py.brain"):
            out = await _say(brain, dev, conn, "pass the salt please", turn_id="t1", turn_source="followup")
        assert out == []
        assert llm.calls == []
        assert brain.take_ignored("@alice:example.org", "t1") is True
        assert brain.take_ignored("@alice:example.org", "t1") is False
        assert brain._sessions[id(conn)].histories == {} or all(len(h) == 0 for h in brain._sessions[id(conn)].histories.values())
        logs = [json.loads(r.getMessage().removeprefix("core_turn ")) for r in caplog.records if r.getMessage().startswith("core_turn ")]
        assert len(logs) == 1
        assert logs[0]["outcome"] == "ignored"
        assert logs[0]["route"] == {"via": "ignored", "tools": []}
        assert logs[0]["addressed"] == {"p": 0.1, "src": "followup", "mode": "on", "ignored": True, "would_ignore": True}
        assert "pass the salt" not in json.dumps(logs[0])

    asyncio.run(run())


def test_wake_vs_followup_thresholds_and_boundaries(tmp_path: Path) -> None:
    async def run() -> None:
        # 0.05 is at wake threshold (NOT ignored) and under followup threshold 0.30 (ignored).
        noul = FakeNoulClient(0.05)
        brain, llm, dev, conn = _make_brain(tmp_path, noul=noul)
        await _identify(brain, dev, conn)
        assert await _say(brain, dev, conn, "dim lamp", turn_id="t1", turn_source="wake") == ["Sure, done."]
        assert len(llm.calls) == 1
        assert await _say(brain, dev, conn, "pass salt", turn_id="t2", turn_source="followup") == []
        assert len(llm.calls) == 1
        # Previous reply from t1 was passed to noul for t2.
        assert noul.calls[-1][1]["previous_reply"] == "Sure, done."
        # Just under wake threshold (0.049 < 0.05) IS ignored.
        noul.score = 0.049
        assert await _say(brain, dev, conn, "coming honey", turn_id="t3", turn_source="wake") == []
        assert brain.take_ignored("@alice:example.org", "t3") is True
        # At followup threshold (0.30 >= 0.30) is NOT ignored.
        noul.score = 0.30
        assert await _say(brain, dev, conn, "and hallway", turn_id="t4", turn_source="followup") == ["Sure, done."]

    asyncio.run(run())


def test_log_mode_records_without_dropping_and_off_mode_skips_call(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    async def run() -> None:
        noul_log = FakeNoulClient(0.01)
        brain, llm, dev, conn = _make_brain(tmp_path / "log", noul=noul_log, decisions={"router": "gemini-decision-2", "addressed": "log"})
        await _identify(brain, dev, conn)
        with caplog.at_level(logging.INFO, logger="core_py.brain"):
            out = await _say(brain, dev, conn, "pass the salt", turn_id="t1", turn_source="followup")
            rec = _wait_addressed_record(caplog)
        assert out == ["Sure, done."] and len(llm.calls) == 1
        assert brain.take_ignored("@alice:example.org", "t1") is False
        assert rec["addressed"] == {"p": 0.01, "src": "followup", "mode": "log", "ignored": False, "would_ignore": True}

        noul_off = FakeNoulClient(0.01)
        b_off, llm_off, d_off, c_off = _make_brain(tmp_path / "off", noul=noul_off, decisions={"router": "gemini-decision-2", "addressed": "off"})
        await _identify(b_off, d_off, c_off)
        assert await _say(b_off, d_off, c_off, "pass the salt", turn_id="t1", turn_source="followup") == ["Sure, done."]
        assert noul_off.calls == [] and len(llm_off.calls) == 1

    asyncio.run(run())


def test_log_mode_judges_off_reply_path_and_still_records_verdict(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    async def run() -> None:
        noul_off = FakeNoulClient(0.01, delay_s=0.6)
        b_off, _, d_off, c_off = _make_brain(tmp_path / "off", noul=noul_off, decisions={"router": "gemini-decision-2", "addressed": "off"})
        await _identify(b_off, d_off, c_off)
        t0 = time.perf_counter()
        assert await _say(b_off, d_off, c_off, "pass the salt", turn_id="t0", turn_source="followup") == ["Sure, done."]
        off_s = time.perf_counter() - t0

        noul_log = FakeNoulClient(0.01, delay_s=0.6)
        b_log, llm_log, d_log, c_log = _make_brain(tmp_path / "log", noul=noul_log, decisions={"router": "gemini-decision-2", "addressed": "log"})
        await _identify(b_log, d_log, c_log)
        with caplog.at_level(logging.INFO, logger="core_py.brain"):
            t1 = time.perf_counter()
            out = await _say(b_log, d_log, c_log, "pass the salt", turn_id="t1", turn_source="followup")
            log_s = time.perf_counter() - t1
            assert out == ["Sure, done."] and len(llm_log.calls) == 1
            assert log_s - off_s < 0.2, f"log mode added {log_s - off_s:.3f}s"
            rec = _wait_addressed_record(caplog)
        assert len(noul_log.calls) == 1
        assert rec["addressed"] == {"p": 0.01, "src": "followup", "mode": "log", "ignored": False, "would_ignore": True}

    asyncio.run(run())


def test_addressed_failures_isolate_backoff_from_skill_routing() -> None:
    from household.skill_spec import Skill
    from onmysayso_voice.speakerid.access import Cap

    class _Client(FakeNoulClient):
        def choose(self, model: str, state: str, instructions: str, options: dict[str, str]) -> tuple[dict[str, float], None, float]:
            del model, state, instructions
            return {k: (0.95 if k == "ping" else 0.01) for k in options}, None, 1.0

    dec = decide_turn(ceiling="adult", user="Alice", mode="normal", guest_hint=False)
    skill = Skill(
        name="ping", description="ping", examples=("ping",), read_args=lambda _t: {},
        run=lambda _a, _c: None, speak=lambda _r: "pong",  # type: ignore[arg-type,return-value]
        cap=Cap.LOCAL_ANSWER, egress=False, allow_private=True, allow_guest=True, allow_child=True,
    )
    router = SkillRouter(_Client(1.5))
    assert router.addressed("hi", turn_source="followup", decision=dec) is None
    assert router.addressed("hi", turn_source="followup", decision=dec) is None
    assert router._in_backoff(stage="addressed") is True
    assert router._in_backoff(stage="route") is False
    assert router._in_backoff(stage="pick") is False
    assert router.choose("ping", [skill], decision=dec) is skill
    # BillingSourceError may still stop all hosted calls.
    billing = SkillRouter(_Client(error=BillingSourceError("metered")))
    assert billing.addressed("hi", turn_source="followup", decision=dec) is None
    assert billing.disabled is True


def test_on_mode_exempts_questions_confirmations_games_socratic_and_unknown_uses_strict_threshold(tmp_path: Path) -> None:
    from household.forget import Asked
    from household.mcp_tools import AskedChange
    from household.socratic import SocraticSession

    async def run() -> None:
        noul = FakeNoulClient(0.10)  # < followup (0.30) but >= wake (0.05)
        brain, llm, dev, conn = _make_brain(tmp_path, noul=noul, decisions={"router": "gemini-decision-2", "addressed": "on"})
        await _identify(brain, dev, conn)
        # Unknown turn_source uses strict wake threshold (0.05), so 0.10 is NOT dropped.
        assert await _say(brain, dev, conn, "turn on lamp", turn_id="u1", turn_source="mystery") == ["Sure, done."]
        assert noul.calls[-1][1]["source"] == "wake"
        noul.calls.clear()
        # Plain yes/no after a reply ending in "?" is never judged or dropped.
        llm.reply = "Would you like me to lock the front door as well?"
        noul.score = 0.9
        assert await _say(brain, dev, conn, "lock the back door", turn_id="q0", turn_source="wake") == [llm.reply]
        noul.calls.clear()
        noul.score = 0.01
        llm.reply = "Locked."
        assert await _say(brain, dev, conn, "yes", turn_id="q1", turn_source="followup") == ["Locked."]
        assert await _say(brain, dev, conn, "no", turn_id="q2", turn_source="followup") == []  # prev_reply now "Locked."
        assert len(noul.calls) == 1
        # Pending forget confirmation is exempt.
        state = brain._conn_state(dev, conn)
        hk = next(iter(state.histories))
        state.asked_to_forget = (hk, Asked(user="@alice:example.org", texts=("fact",), local=False, until=time.monotonic() + 60, read_out=("fact",), private=False))
        noul.calls.clear()
        assert await _say(brain, dev, conn, "yes", turn_id="f1", turn_source="followup")
        assert noul.calls == []
        # Pending MCP confirmation is exempt (set _mcp so TurnMcp receives asked_to_change).
        brain._mcp = SimpleNamespace(reads_only=lambda _n: False, names=lambda: (), find=lambda _n: None)  # type: ignore[assignment]
        state.asked_to_change = (hk, AskedChange(name="s__t", args={}, words="do it?", person="Alice", until=time.monotonic() + 60))
        assert await _say(brain, dev, conn, "yes", turn_id="m1", turn_source="followup")
        assert noul.calls == []
        brain._mcp = None
        # Active RoomQuestions game is exempt.
        brain.questions.control((dev.device_id, conn.room), "@alice:example.org", "start", solo=True, direct=True)
        assert await _say(brain, dev, conn, "is it an animal", turn_id="g1", turn_source="followup")
        assert noul.calls == []
        brain.questions.control((dev.device_id, conn.room), "@alice:example.org", "stop")
        # Active Socratic session is exempt.
        from household.brain import _DialogKey
        state.socratic_sessions[_DialogKey(slot="@alice:example.org")] = SocraticSession(active=True)
        assert await _say(brain, dev, conn, "because gravity", turn_id="s1", turn_source="followup")
        assert noul.calls == []

    asyncio.run(run())


def test_on_mode_never_drops_on_binary_local_backend_and_warns_at_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    import urllib.request

    def fake_urlopen(req: Any, timeout: float = 0) -> Any:
        del req, timeout
        return io.StringIO(json.dumps({"choices": [{"message": {"content": '{"addressed": false}'}}]}))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    local_bin = OpenAIChoiceClient("http://127.0.0.1:8001/v1", "qwen", timeout=1.0)
    hosted = FakeNoulClient(0.9)
    raw = _base_cfg(tmp_path, decisions={"router": "gemini-decision-2", "addressed": "on"})
    raw["devices"][0]["attested_accounts"]["@kid:example.org"] = {"person": "Kid", "ceiling": "child"}
    hh = parse_config(raw)
    with caplog.at_level(logging.WARNING, logger="core_py.brain"):
        brain = HouseholdBrain(hh, decision_client=hosted, local_decision_client=local_bin)
    assert any("binary backend" in r.message and "recording instead of dropping" in r.message for r in caplog.records)
    brain._local_llm = FakeLLM("Sure, kid.")
    brain._hosted_llm = None
    dev, conn = hh.web_devices()["sat-1"], _FakeConn()

    async def run() -> None:
        await _identify(brain, dev, conn, acct="@kid:example.org")
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="core_py.brain"):
            deltas = [d async for d in brain.reply(
                conn=conn, device=dev, turn_id="k1", text="what time is it",
                mode="normal", guest=False, child=True, speaker=m.TurnSpeaker(account="@kid:example.org"),
                listening_mode="wake_word", reply_max_words=40, turn_source="wake",
            )]
        assert deltas == ["Sure, kid."]
        assert hosted.calls == []
        assert brain.take_ignored("@kid:example.org", "k1") is False
        rec = [json.loads(r.getMessage().removeprefix("core_turn ")) for r in caplog.records if r.getMessage().startswith("core_turn ")][-1]
        assert rec["addressed"] == {"p": 0.0, "src": "wake", "mode": "on", "ignored": False, "would_ignore": True, "binary": True}

    asyncio.run(run())


def test_voice_core_uses_gate_decision_kind_and_exempts_engaged_and_held_go_on() -> None:
    from onmysayso_voice.speakerid.policy import Tier
    from onmysayso_voice.transport import Speaker, TranscriptWakeDetector, VoiceCore, WakeGate

    async def run() -> None:
        seen: list[dict[str, Any]] = []
        vad = SimpleNamespace(is_speech=lambda _b: False, reset=lambda: None)
        async def _noop(*_a: Any, **_kw: Any) -> None:
            return None

        async def _synth(_text: str) -> Any:
            if False:
                yield b""

        t = SimpleNamespace(floor=asyncio.Lock(), play=_noop, drain=_noop, stop=_noop)

        class _Brain:
            accepts_voice_context = True
            accepts_turn_source = True
            accepts_check = True

            async def reply(self, text: str, history: Any, access: Any, **kw: Any) -> str:
                seen.append(kw)
                return "ok"

        class _Stt:
            async def transcribe(self, pcm: bytes) -> str:
                return ""

        gate = WakeGate(TranscriptWakeDetector(), mode="wake_word")
        core = VoiceCore(transcriber=_Stt(), synthesizer=SimpleNamespace(sample_rate=16000, synthesize_pcm=_synth), brain=_Brain(),
                         policy=SimpleNamespace(listen=lambda *a, **kw: True, ignore_ms=0),
                         vad_factory=lambda: vad, keep_history=False, wake_gate=gate)
        a = Speaker("@a:x", Tier.ADULT)
        b = Speaker("@b:x", Tier.ADULT)
        # Bare wake by A, then wake+followup by B, then command by A -> A still gets "wake".
        assert gate.admit(a.identity, "Librarian", b"").action == "ack"
        await core._turn_body(t, b, b"\x00\x00", None, 0.0, {}, (), [], heard_text="Librarian hi")
        assert seen[-1]["turn_source"] == "wake"
        await core._turn_body(t, b, b"\x00\x00", None, 0.0, {}, (), [], heard_text="and more")
        assert seen[-1]["turn_source"] == "followup"
        await core._turn_body(t, a, b"\x00\x00", None, 0.0, {}, (), [], heard_text="turn off the lights")
        assert seen[-1]["turn_source"] == "wake"
        # Engaged turn omits turn_source so the brain never drops it.
        core._engaged = (a.identity, time.monotonic() + 30.0)
        await core._turn_body(t, a, b"\x00\x00", None, 0.0, {}, (), [], heard_text="yes")
        assert "turn_source" not in seen[-1]
        # Held "go on" falling through because of caps check omits turn_source too.
        from onmysayso_voice.speakerid.access import Cap
        core._rest[a.identity] = ("rest of reply", time.monotonic() + 60.0, False, Cap.LOCKS)
        await core._turn_body(t, a, b"\x00\x00", None, 0.0, {}, (), [], heard_text="go on")
        assert "turn_source" not in seen[-1]

    asyncio.run(run())


def test_never_drops_stop_cancel_ringing_timer_or_non_satellite_or_old_client(tmp_path: Path) -> None:
    async def run() -> None:
        noul = FakeNoulClient(0.0)
        brain, llm, sat, conn = _make_brain(tmp_path, noul=noul)
        await _identify(brain, sat, conn)
        for i, txt in enumerate(("stop", "cancel", "cancel that timer", "that's all")):
            assert await _say(brain, sat, conn, txt, turn_id=f"s{i}", turn_source="followup")
        assert noul.calls == []
        # Old satellite client omitting turn_source: untouched.
        assert await _say(brain, sat, conn, "pass the salt", turn_id="old1", turn_source=None) == ["Sure, done."]
        assert noul.calls == []
        # Non-gateway (web) device: untouched even if turn_source passed.
        web_dev = brain._cfg.web_devices()["web-1"]
        assert await _say(brain, web_dev, _FakeConn(), "pass the salt", turn_id="w1", turn_source="followup") == ["Sure, done."]
        assert noul.calls == []
        # Ringing timer alert on sat-1: never dropped!
        brain._alerts[sat.device_id] = time.monotonic()
        assert await _say(brain, sat, conn, "quiet please", turn_id="r1", turn_source="followup") == ["Sure, done."]
        assert noul.calls == []
        # Stale alert (>60s ago): check resumes.
        brain._alerts[sat.device_id] = time.monotonic() - 61.0
        assert await _say(brain, sat, conn, "pass the salt", turn_id="r2", turn_source="followup") == []
        assert len(noul.calls) == 1

    asyncio.run(run())


def test_backend_error_and_off_the_record_privacy(tmp_path: Path) -> None:
    async def run() -> None:
        noul = FakeNoulClient(error=OpenCodeGoError("down"))
        brain, llm, dev, conn = _make_brain(
            tmp_path, noul=noul,
            decisions={"router": "gemini-decision-2", "addressed": "on"},
            debug={"save_requests": True},
        )
        await _identify(brain, dev, conn)
        assert await _say(brain, dev, conn, "what time is it", turn_id="t1", turn_source="followup") == ["Sure, done."]
        # Off-the-record turn must never hit hosted noul and never write to request log.
        llm.reply = "SECRET_OFF_RECORD"
        noul.error, noul.score = None, 0.01
        noul.calls.clear()
        assert await _say(brain, dev, conn, "secret note", turn_id="t2", turn_source="followup", mode="off_the_record") == ["SECRET_OFF_RECORD"]
        assert noul.calls == []
        # Check request log has t1 (normal) and NOT t2 (off_the_record).
        req_files = sorted((tmp_path / "state" / "request-log").glob("requests-*.jsonl"))
        assert len(req_files) == 1
        logged = [json.loads(line) for line in req_files[0].read_text().splitlines()]
        assert [r["turn_id"] for r in logged] == ["t1"]
        # Next private turn uses local backend only and must not leak off-the-record previous reply.
        local_noul = FakeNoulClient(0.9)
        brain._skill_router.local_client = local_noul  # type: ignore[union-attr]
        llm.reply = "Sure, done."
        assert await _say(brain, dev, conn, "follow up", turn_id="t3", turn_source="followup", mode="private") == ["Sure, done."]
        assert local_noul.calls and local_noul.calls[-1][1].get("previous_reply") != "SECRET_OFF_RECORD"

    asyncio.run(run())


# ---------------------------------------------------------------------------- local noul adapter & eval script


def test_openai_choice_client_systemone(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.request

    seen: list[dict[str, Any]] = []
    responses = ['{"addressed": true}', '{"addressed": false}', '{"addressed": "yes"}']

    def fake_urlopen(req: Any, timeout: float = 0) -> Any:
        seen.append(json.loads(req.data.decode("utf-8")))
        content = responses.pop(0)
        return io.StringIO(json.dumps({"choices": [{"message": {"content": content}}]}))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = OpenAIChoiceClient("http://127.0.0.1:8001/v1", "qwen", timeout=1.0)
    ans1, _, _ = client.systemone("ignored", '{"utterance":"hi"}', {"addressed": "to assistant?"})
    ans2, _, _ = client.systemone("ignored", '{"utterance":"salt"}', {"addressed": "to assistant?"})
    assert ans1 == {"addressed": 1.0} and ans2 == {"addressed": 0.0}
    assert seen[0]["response_format"]["json_schema"]["name"] == "noul"
    with pytest.raises(ValueError, match="invalid noul"):
        client.systemone("ignored", '{"utterance":"?"}', {"addressed": "to assistant?"})


def test_addressed_eval_dataset_and_report() -> None:
    rows = load_dataset(DEFAULT_DATASET)
    assert len(rows) == 30
    assert {r["source"] for r in rows} == {"wake", "followup"}
    assert {r["addressed"] for r in rows} == {True, False}

    def fake_score(text: str, source: str, prev: str | None) -> float:
        if text == "what time is it":
            raise RuntimeError("boom")
        return 0.9 if "lights" in text or "timer" in text or "yes" in text else 0.01

    res = evaluate(fake_score, rows, wake_threshold=0.05, followup_threshold=0.30)
    assert res["counts"]["all"]["errors"] == 1
    assert res["counts"]["all"]["caught_chatter"] == res["counts"]["all"]["chatter"]
    report = format_report({"fake": res})
    assert "[fake]" in report and "real_ignored=" in report and "chatter_caught=" in report


def test_esphome_transport_turn_source_and_voice_core_closes_window() -> None:
    from esphome_satellite.transport import EspTransport
    from onmysayso_voice.speakerid.policy import Tier
    from onmysayso_voice.transport import Speaker, TranscriptWakeDetector, VoiceCore, WakeGate

    async def run() -> None:
        dev = SimpleNamespace(up=True, muted=False, wants_flac=False, can_listen_while_playing=False,
                              event=lambda *a, **kw: None, wake_words_on=lambda _on: asyncio.sleep(0))
        srv = SimpleNamespace(offer=lambda _c: "http://x", cut=lambda: None, close=lambda: asyncio.sleep(0))
        vad = SimpleNamespace(is_speech=lambda _b: False, reset=lambda: None)
        gate = WakeGate(TranscriptWakeDetector(), mode="wake_word")
        t = EspTransport([Speaker("@a:x", Tier.ADULT)], dev, srv, gate, vad, listen_s=5.0, conversation_max_s=60.0)
        # Button press / wake word -> "wake"
        await t.on_start("okay_nabu")
        assert t.turn_source == "wake"
        # Follow-up listen with no wake word -> "followup"
        t._going_on = True
        await t.on_start(None)
        assert t.turn_source == "followup"
        # VoiceCore passes turn_source and closes wake window when take_ignored returns True
        seen: list[dict[str, Any]] = []

        class _Brain:
            accepts_voice_context = True
            accepts_turn_source = True

            async def reply(self, text: str, history: Any, access: Any, **kw: Any) -> str:
                seen.append(kw)
                return ""

            def take_ignored(self, identity: str) -> bool:
                return True

        class _Stt:
            async def transcribe(self, pcm: bytes) -> str:
                return "pass the salt"

        core = VoiceCore(transcriber=_Stt(), synthesizer=SimpleNamespace(sample_rate=16000), brain=_Brain(),
                         policy=SimpleNamespace(listen=lambda *a, **kw: True, ignore_ms=0),
                         vad_factory=lambda: vad, keep_history=False, wake_gate=gate)
        gate.open_window("@a:x", 20.0)
        assert gate.window_open("@a:x") is True
        outcome = await core._turn_body(t, Speaker("@a:x", Tier.ADULT), b"\x00\x00", None, 0.0, {}, (), [], heard_text="pass the salt")
        assert outcome == "no_wake", outcome
        assert seen and seen[0]["turn_source"] == "followup"
        assert gate.window_open("@a:x") is False

    asyncio.run(run())


def test_an_answer_to_the_assistants_question_needs_near_certainty_to_be_dropped(tmp_path: Path) -> None:
    async def run() -> None:
        noul = FakeNoulClient(0.1)  # under the follow-up threshold, over the strict one
        brain, llm, sat, conn = _make_brain(tmp_path, noul=noul)
        llm.reply = "Which light, the kitchen or the hallway?"
        await _identify(brain, sat, conn)
        assert await _say(brain, sat, conn, "turn a light on", turn_id="q1", turn_source="wake")
        assert await _say(brain, sat, conn, "the kitchen one", turn_id="q2", turn_source="followup")

    asyncio.run(run())


def test_an_alert_announced_through_home_assistant_counts_as_ringing(tmp_path: Path) -> None:
    rang: list[str] = []
    hub = PersistentTimerScheduler(db_path=tmp_path / "t.sqlite", announcer=lambda _text: True, on_alert=rang.append)
    assert asyncio.run(hub._deliver_ha(1, "sat-1", "tea", quiet=False, late=False)) is True
    assert rang == ["sat-1"]
