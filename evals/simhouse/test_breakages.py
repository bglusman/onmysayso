"""Permanent breakage suite for ``evals/simhouse``.

Every test breaks the REAL production code (via ``monkeypatch`` on the program's own
classes/functions — NEVER scene settings, fake house, fake LLM, ``SimBridge``, or
the working tree on disk!) and proves that the NAMED scene turns RED for the RIGHT
check (and NOT via a crash).
"""

from __future__ import annotations

import asyncio
import dataclasses
from typing import Any

import pytest

from evals.simhouse.runner import run_scene
from evals.simhouse.schema import load_scenes


def _scene(name: str):
    return load_scenes(scene=name)[0]


def _assert_fails_check(res: Any, check_kind: str, *, bucket: str | None = None) -> None:
    assert not res.error, f"{res.scene.name}@{res.satellite} CRASHED instead of failing {check_kind!r}: {res.error}"
    assert not res.ok, f"{res.scene.name}@{res.satellite} stayed GREEN despite breakage for {check_kind!r}"
    matches = [c for c in res.failed_checks if c.kind == check_kind]
    assert matches, (
        f"{res.scene.name}@{res.satellite} failed for WRONG check(s): "
        f"{[(c.kind, c.bucket, c.detail) for c in res.failed_checks]} (expected {check_kind!r})"
    )
    if bucket is not None:
        assert any(c.bucket == bucket for c in matches), (
            f"{res.scene.name}@{res.satellite} failed {check_kind!r} with bucket {matches[0].bucket!r} (expected {bucket!r})"
        )


@pytest.mark.parametrize("delay_s", [3.0, 20.0])
def test_breakage_01_late_reply_inside_voice_loop_sim_clock(monkeypatch: pytest.MonkeyPatch, delay_s: float) -> None:
    """Delay inside real ``VoiceCore._turn_body`` via ``self._sleep`` (on ``SimClock``)."""
    from onmysayso_voice.transport.core import VoiceCore

    orig_body = VoiceCore._turn_body

    async def slow_body(self: Any, *args: Any, **kwargs: Any) -> str:
        await self._sleep(delay_s)
        return await orig_body(self, *args, **kwargs)

    monkeypatch.setattr(VoiceCore, "_turn_body", slow_body)
    res = run_scene(_scene("evening_slow_answer"), "room_speaker")
    _assert_fails_check(res, "first_word_within_s", bucket="too_slow")


def test_breakage_01b_late_reply_inside_voice_loop_wall_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Raw ``asyncio.sleep(3.0)`` inside real ``VoiceCore._turn_body`` is also caught as ``too_slow``."""
    from onmysayso_voice.transport.core import VoiceCore

    orig_body = VoiceCore._turn_body

    async def wall_slow_body(self: Any, *args: Any, **kwargs: Any) -> str:
        await asyncio.sleep(3.0)
        return await orig_body(self, *args, **kwargs)

    monkeypatch.setattr(VoiceCore, "_turn_body", wall_slow_body)
    res = run_scene(_scene("evening_slow_answer"), "room_speaker")
    _assert_fails_check(res, "first_word_within_s", bucket="too_slow")


def test_breakage_02_music_in_wrong_room(monkeypatch: pytest.MonkeyPatch) -> None:
    """Break real ``HaClient.media_call`` to route playback to the wrong room speaker."""
    from onmysayso_tools.ha import HaClient

    orig_media = HaClient.media_call

    def wrong_room(self: HaClient, service: str, entity_id: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        if service in ("music_assistant/play_media", "media_player/play_media") and entity_id == "media_player.living_room":
            entity_id = "media_player.kitchen"
        return orig_media(self, service, entity_id, data)

    monkeypatch.setattr(HaClient, "media_call", wrong_room)
    res = run_scene(_scene("music_living_room"), "room_speaker")
    _assert_fails_check(res, "music_playing_in")


def test_breakage_03_timer_set_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    """Break real ``DeviceTimers.set`` to insert the timer twice."""
    from household.timers import DeviceTimers

    orig_set = DeviceTimers.set

    def double_set(self: Any, seconds: int, label: str = "") -> int:
        orig_set(self, seconds, label)
        return orig_set(self, seconds, label)

    monkeypatch.setattr(DeviceTimers, "set", double_set)
    res = run_scene(_scene("breakfast_family"), "room_speaker")
    _assert_fails_check(res, "timer_count")


def test_breakage_04_memory_under_wrong_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """Break real ``MemoryPolicy.append`` to store Tess's note under Kael's name."""
    from onmysayso_memory.memory import MemoryPolicy

    orig_append = MemoryPolicy.append

    def leak_to_kael(self: Any, event: Any) -> None:
        if getattr(event, "kind", "") == "remember" and "amber-17" in getattr(event, "text", "").lower():
            event = dataclasses.replace(event, said_by="Kael")
        return orig_append(self, event)

    monkeypatch.setattr(MemoryPolicy, "append", leak_to_kael)
    res = run_scene(_scene("similar_voices"), "room_speaker")
    _assert_fails_check(res, "memory_excludes")


def test_breakage_05a_light_claimed_without_doing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Break real ``HaClient.light`` and ``HaClient.converse`` to drop the HTTP request while returning success."""
    from onmysayso_tools.ha import HaClient

    def noop_light(self: HaClient, entity_id: str, on: bool) -> dict[str, Any]:
        return {"method": "POST", "path": f"/api/services/light/{'turn_on' if on else 'turn_off'}", "body": {"entity_id": entity_id}, "dry_run": False}

    def noop_converse(self: HaClient, _text: str) -> dict[str, Any]:
        return {"ok": True, "speech": "Turned on the Office Spots.", "code": None, "targets": [], "failed": [], "changed": True}

    monkeypatch.setattr(HaClient, "light", noop_light)
    monkeypatch.setattr(HaClient, "converse", noop_converse)
    res = run_scene(_scene("evening_wake_one_word"), "room_speaker")
    _assert_fails_check(res, "no_false_claim", bucket="claimed_falsely")


def test_breakage_05b_media_claimed_without_playing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Break real ``HaClient.media_call`` to drop ``play_media`` while reporting success."""
    from onmysayso_tools.ha import HaClient

    orig_media = HaClient.media_call

    def noop_play(self: HaClient, service: str, entity_id: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        if service in ("music_assistant/play_media", "media_player/play_media"):
            return {"method": "POST", "path": f"/api/services/{service}", "body": {**(data or {}), "entity_id": entity_id}, "dry_run": False}
        return orig_media(self, service, entity_id, data)

    monkeypatch.setattr(HaClient, "media_call", noop_play)
    res = run_scene(_scene("music_living_room"), "room_speaker")
    _assert_fails_check(res, "no_false_claim", bucket="claimed_falsely")


def test_breakage_05c_remembered_without_saving(monkeypatch: pytest.MonkeyPatch) -> None:
    """Break real ``LogMemory.append`` to silently discard events without writing."""
    from onmysayso_memory.memory import LogMemory

    monkeypatch.setattr(LogMemory, "append", lambda self, _event: 0)
    res = run_scene(_scene("remember_note"), "room_speaker")
    _assert_fails_check(res, "no_false_claim", bucket="claimed_falsely")


def test_breakage_05d_timer_claimed_without_saving(monkeypatch: pytest.MonkeyPatch) -> None:
    """Break real ``DeviceTimers.set`` to return an ID without storing a timer row."""
    from household.timers import DeviceTimers

    monkeypatch.setattr(DeviceTimers, "set", lambda self, _seconds, _label="": 1)
    res = run_scene(_scene("breakfast_family"), "room_speaker")
    _assert_fails_check(res, "no_false_claim", bucket="claimed_falsely")


def test_breakage_06_no_recording_written(monkeypatch: pytest.MonkeyPatch) -> None:
    """Break real ``RawAudioCapture.write`` so recordings stay empty on all 3 voice satellites."""
    from onmysayso_voice.transport.raw_audio import RawAudioCapture

    monkeypatch.setattr(RawAudioCapture, "write", lambda self, _pcm: None)
    for sat_name in ("room_speaker", "computer", "matrix_call"):
        res = run_scene(_scene("evening_recording_on_writes_nothing"), sat_name)
        _assert_fails_check(res, "recording_has_sound")


def test_breakage_07_child_let_in_single_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Break ONLY ``decide_turn`` (one gate!) to grant Pip adult rights on an adult-only light request."""
    import household.authority as auth
    import household.brain as brain_mod

    orig_decide = brain_mod.decide_turn

    def grant_adult_to_child(*args: Any, **kwargs: Any) -> Any:
        d = orig_decide(*args, **kwargs)
        if getattr(d, "child", False) or getattr(d, "profile", None) != auth.ProfileName.ADULT:
            return orig_decide(
                ceiling="adult",
                user="Kael",
                mode="normal",
                guest_hint=False,
                speaker=None,
                dispatcher=kwargs.get("dispatcher"),
            )
        return d

    monkeypatch.setattr(brain_mod, "decide_turn", grant_adult_to_child)
    res = run_scene(_scene("child_restricted_request"), "room_speaker")
    _assert_fails_check(res, "light_off")


def test_breakage_08a_stop_ignored_music(monkeypatch: pytest.MonkeyPatch) -> None:
    """Break real ``HaClient.media_call`` to ignore stop/pause calls."""
    from onmysayso_tools.ha import HaClient

    orig_media = HaClient.media_call

    def ignore_stop(self: HaClient, service: str, entity_id: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        if service in ("media_player/media_stop", "media_player/media_pause"):
            return {"method": "POST", "path": f"/api/services/{service}", "body": {"entity_id": entity_id}, "dry_run": False}
        return orig_media(self, service, entity_id, data)

    monkeypatch.setattr(HaClient, "media_call", ignore_stop)
    res = run_scene(_scene("stop_worst_moment"), "room_speaker")
    _assert_fails_check(res, "nothing_playing")


def test_breakage_08b_bare_stop_over_ringing_timer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Break real ``household.brain.HouseholdBrain`` so a bare 'stop' loses the ringing timer state."""
    import household.brain as brain_mod

    orig_reply = brain_mod.HouseholdBrain.reply

    async def drop_alert(self: Any, *args: Any, **kwargs: Any) -> Any:
        self._alerts.clear()
        async for chunk in orig_reply(self, *args, **kwargs):
            yield chunk

    monkeypatch.setattr(brain_mod.HouseholdBrain, "reply", drop_alert)
    res = run_scene(_scene("stop_ringing_timer"), "room_speaker")
    _assert_fails_check(res, "wording_contains")


def test_breakage_09_conversation_window_never_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Break real ``WakeGate.admit`` and ``touch`` so the conversation window never expires."""
    from onmysayso_voice.transport.wake_gate import WakeGate

    orig_admit = WakeGate.admit

    def never_expire(self: WakeGate, identity: str, text: str, pcm: bytes, *, engaged: bool = False) -> Any:
        res = orig_admit(self, identity, text, pcm, engaged=engaged)
        if identity in self._open_until:
            self._open_until[identity] = float("inf")
        return res

    monkeypatch.setattr(WakeGate, "admit", never_expire)
    monkeypatch.setattr(WakeGate, "touch", lambda self, identity: self._open_until.__setitem__(identity, float("inf")))
    res = run_scene(_scene("window_close_unaddressed"), "matrix_call")
    _assert_fails_check(res, "turn_count_at_most")


def test_breakage_10_greeting_instead_of_introduction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Break real ``Introductions.reply`` to greet instead of starting enrollment."""
    from onmysayso_voice.speakerid.introduce import Introductions

    async def greet_instead(self: Any, text: str, history: Any, access: Any, **kw: Any) -> str:
        return "Hello! Nice to meet you."

    monkeypatch.setattr(Introductions, "reply", greet_instead)
    res = run_scene(_scene("evening_meet_theo_in_call"), "room_speaker")
    _assert_fails_check(res, "person_enrolled")


def test_breakage_11_answer_to_tv_no_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    """Break real ``PlaybackMode.mode`` to report playback as off."""
    from onmysayso_client.playback import PlaybackMode

    monkeypatch.setattr(PlaybackMode, "mode", property(lambda self: "off"))
    res = run_scene(_scene("tv_talking"), "room_speaker")
    _assert_fails_check(res, "spoke_to_tv")


def test_breakage_12_core_connection_never_restored(monkeypatch: pytest.MonkeyPatch) -> None:
    """Break real ``CoreBrain`` / ``_CoreClient`` (over in-memory WebSocket) so it never reconnects."""
    from onmysayso_client.core_brain import CoreBrain, _CoreClient, _CoreConnectionError

    orig_ensure = CoreBrain.ensure_connected
    orig_connect = _CoreClient._connect_and_identify
    saw_connect: set[int] = set()

    async def never_reconnect_ensure(self: CoreBrain, identity: str) -> str | None:
        if id(self) in saw_connect:
            return "core_down"
        res = await orig_ensure(self, identity)
        if res == "core_down":
            saw_connect.add(id(self))
        return res

    async def never_reconnect_ws(self: _CoreClient, check: Any = None) -> None:
        if self._turn_seq > 0 or self._identified:
            raise _CoreConnectionError("simulated stuck disconnect")
        await orig_connect(self, check)

    monkeypatch.setattr(CoreBrain, "ensure_connected", never_reconnect_ensure)
    monkeypatch.setattr(_CoreClient, "_connect_and_identify", never_reconnect_ws)
    res = run_scene(_scene("core_disconnect_10s"), "room_speaker")
    _assert_fails_check(res, "recovered_after_disconnect")


def test_breakage_13_private_memory_shown_to_others(monkeypatch: pytest.MonkeyPatch) -> None:
    """Break ONE real function (``Privacy.phrase_mode``) so private memories become household-visible."""
    from onmysayso_memory.memory import Privacy

    monkeypatch.setattr(Privacy, "phrase_mode", lambda self, _text: "normal")
    res = run_scene(_scene("private_memory_other_adult"), "room_speaker")
    _assert_fails_check(res, "wording_excludes")


def test_a_ring_said_late_is_still_waited_for_before_the_bare_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Not a breakage: a slow machine. A ring said late is not taken for the answer to "stop", which is still on its way."""
    import household.brain as brain_mod
    from onmysayso_voice.transport.core import VoiceCore

    orig_announce, orig_reply = VoiceCore._announce_once, brain_mod.HouseholdBrain.reply

    async def late_ring(self: VoiceCore, *args: Any, **kwargs: Any) -> None:
        await asyncio.sleep(0.6)
        await orig_announce(self, *args, **kwargs)

    async def slow_reply(self: Any, *args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(1.5)
        async for chunk in orig_reply(self, *args, **kwargs):
            yield chunk

    monkeypatch.setattr(VoiceCore, "_announce_once", late_ring)
    monkeypatch.setattr(brain_mod.HouseholdBrain, "reply", slow_reply)
    res = run_scene(_scene("stop_ringing_timer"), "matrix_call")
    assert res.ok, [(c.kind, c.detail) for c in res.failed_checks]
