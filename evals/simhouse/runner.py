"""Scene runner driving one ``Scene`` on one satellite through the real core and sessions."""

from __future__ import annotations

import asyncio
import random
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from onmysayso_voice.speakerid.policy import ProfileStore

from evals.simhouse.checks import CheckResult, SceneTrace, evaluate_trace, primary_bucket
from evals.simhouse.clock import SimClock
from evals.simhouse.core_ws import RealCoreBridge
from evals.simhouse.house import SimBridge, build_sim_brain, timer_rows
from evals.simhouse.satellites import (
    _wait_until,
    _setup_profiles,
    run_on_computer,
    run_on_matrix_call,
    run_on_matrix_chat,
    run_on_room_speaker,
)
from evals.simhouse.schema import Scene
from evals.simhouse.speech import (
    FullModeConfig,
    FullModeError,
    HonestSkip,
    MistakeRecognizer,
    ScriptedHouseLLM,
    SimEmbedder,
    SimTts,
    VoiceBank,
    apply_known_mistake,
    build_full_components,
    load_full_config,
)

UNKNOWN_ACCT = "@unknown:example.org"


@dataclass
class SceneResult:
    scene: Scene
    satellite: str
    results: list[CheckResult] = field(default_factory=list)
    bucket: str = "right"
    elapsed_s: float = 0.0
    skipped: bool = False
    skip_reason: str = ""
    error: str = ""
    notes: list[str] = field(default_factory=list)
    first_sound_s: float | None = None

    @property
    def ok(self) -> bool:
        return not self.error and not self.skipped and all(r.ok for r in self.results)

    @property
    def failed_checks(self) -> list[CheckResult]:
        return [r for r in self.results if not r.ok]


def _build_stt_queue(scene: Scene, rng: random.Random, *, mistake_prob: float) -> list[str]:
    out: list[str] = []
    for ln in scene.lines:
        if ln.event or (not ln.say and not ln.split_say and ln.stt_as is None):
            continue
        if ln.split_say:
            out.extend(ln.split_say)
        elif ln.stt_as is not None:
            out.append(ln.stt_as)
        else:
            out.append(apply_known_mistake(ln.say, rng, prob=mistake_prob))
    return out


async def _run_async(
    scene: Scene,
    satellite: str,
    *,
    speed: str,
    seed: int,
    mistake_prob: float,
    tmp_path: Path,
    full_cfg: FullModeConfig | None,
    environ: dict[str, str] | None,
) -> SceneResult:
    t0 = time.monotonic()
    clock = SimClock()
    rng = random.Random(seed)
    bank = VoiceBank(scene.people)

    if full_cfg is not None:
        try:
            stt, tts, embed, llm = build_full_components(full_cfg, environ)
        except FullModeError as exc:
            return SceneResult(
                scene=scene,
                satellite=satellite,
                bucket="wrong",
                elapsed_s=time.monotonic() - t0,
                error=f"FullModeError: {exc}",
            )
    else:
        embed = SimEmbedder(bank)
        llm = ScriptedHouseLLM(
            delay_s=float(scene.settings.get("llm_delay_s", 0.0)),
            books=tuple(b.title for b in scene.house.books),
            clock=clock,
            bad_claim=bool(scene.settings.get("bad_claim", False)),
            bad_claim_kind=str(scene.settings.get("bad_claim_kind", "")),
        )
        stt_queue = _build_stt_queue(scene, rng, mistake_prob=mistake_prob)
        stt = MistakeRecognizer(
            stt_queue,
            delay_s=float(scene.settings.get("stt_delay_s", 0.0)),
            clock=clock,
        )
        tts = SimTts(
            delay_s=float(scene.settings.get("tts_delay_s", 0.0)),
            clock=clock,
        )

    profiles_path, accounts, newcomers, children = _setup_profiles(scene, tmp_path, bank)

    brain, hh_dev, ha, abs_fake = build_sim_brain(
        scene, tmp_path, llm, device_id=f"sim-{satellite}", unknown_account=UNKNOWN_ACCT
    )
    await brain.startup()
    initial_timer_count = len(timer_rows(brain))
    uses_real_core = any(ln.event.lower() in ("core_down", "core_up") for ln in scene.lines)
    bridge: SimBridge | RealCoreBridge
    if uses_real_core:
        bridge = RealCoreBridge(
            brain, hh_dev, scene.room, clock=clock,
            in_house=satellite in ("room_speaker", "computer"),
            satellite_kind=satellite,
        )
    else:
        bridge = SimBridge(
            brain, hh_dev, scene.room, clock=clock,
            in_house=satellite in ("room_speaker", "computer"),
            satellite_kind=satellite,
        )
    rec_dir: Path | None = None
    rec_on = False
    rec_banner = ""
    tv_replies: list[str] = []
    notes: list[str] = []
    core_errors: list[str] = []
    sound_count = 0
    line_sound_lats: list[float | None] = []
    line_limits: list[tuple[int, float | None]] = []

    try:
        async def execute_lines(
            *,
            speak_fn: Any,
            tv_toggle: Any,
            wait_idle: Any,
            wait_listening: Any | None = None,
            announced: Callable[[], int] | None = None,
            guard_s: float = 0.0,
        ) -> None:
            for idx_line, ln in enumerate(scene.lines):
                next_line = scene.lines[idx_line + 1] if idx_line + 1 < len(scene.lines) else None
                next_is_followup = next_line is not None and not next_line.event and next_line.wake is False
                if ln.event:
                    ev = ln.event.lower()
                    if ev == "core_down":
                        bridge.disconnect()
                        notes.append("core disconnected")
                    elif ev == "core_up":
                        bridge.restore_server()
                        # Exercise the real reconnect path via ensure_connected.
                        for p in scene.people:
                            if p.known or p.newcomer:
                                await bridge.ensure_connected(p.acct)
                        notes.append(f"core reconnected ({bridge.reconnect_count})")
                    elif ev == "tv_on":
                        ha.tv_override = True
                        tv_toggle(True)
                    elif ev == "tv_off":
                        ha.tv_override = False
                        tv_toggle(False)
                    elif ev == "music_on":
                        target_room = str((ln.event_value or {}).get("room", scene.room)).lower() if isinstance(ln.event_value, dict) else scene.room
                        title = str((ln.event_value or {}).get("title", "Background Music")) if isinstance(ln.event_value, dict) else "Background Music"
                        for pl in ha.players.values():
                            if pl.room == target_room:
                                pl.playing = True
                                pl.media_kind = "music"
                                pl.media_title = title
                                ha.music_played.append((pl.entity_id, title))
                    elif ev == "wait":
                        dur = float(ln.event_value if ln.event_value is not None else 0.1)
                        clock.advance(dur)
                        await asyncio.sleep(min(dur, 0.15) if speed == "fast" else dur)
                    elif ev == "timers_due":
                        await asyncio.sleep(0.03)
                        before = announced() if announced is not None else 0
                        due = brain.timers._db.execute("SELECT id FROM timers WHERE fired IN (0, 3)").fetchall()
                        for (tid,) in due:
                            brain.timers._db.execute("UPDATE timers SET due_epoch = ? WHERE id = ?", (time.time() - 0.01, tid))
                            brain.timers._schedule_task(tid, time.time())
                        await asyncio.sleep(0.12)
                        # Only a ring that has been said opens the window for a bare "stop": a busy machine says it late.
                        if announced is not None and due:
                            await _wait_until(lambda before=before: announced() > before, 5.0)
                    elif ev == "seed_memory":
                        from onmysayso_memory.memory import Event

                        if brain._memory_policy is not None and isinstance(ln.event_value, dict):
                            brain._memory_policy.append(Event(
                                session_id="seed",
                                said_by=str(ln.event_value.get("who", "Kael")),
                                kind="remember",
                                text=str(ln.event_value.get("text", "")),
                                visibility=str(ln.event_value.get("visibility", "person")),
                            ))
                            brain._memory_policy.flush()
                    continue

                is_tv = ln.who.strip().lower() == "tv"
                person = next((p for p in scene.people if p.slug == ln.who.strip().lower()), None)
                voice_id = "tv" if is_tv else (person.voice_id if person else ln.who.strip().lower())
                if not is_tv:
                    line_limits.append((idx_line, ln.expect_reply_within_s))

                if satellite == "matrix_chat":
                    text = ln.stt_as if ln.stt_as is not None else ln.say
                    await speak_fn(ln.who.strip().lower(), text, is_tv)
                    continue

                if ln.split_say:
                    gap_s = max(0.12, guard_s + 0.2)
                    for idx, _part in enumerate(ln.split_say):
                        pcm = bank.synthesize(
                            voice_id,
                            max(0.7, ln.seconds / len(ln.split_say)),
                            from_next_room=ln.from_next_room,
                            with_noise=ln.with_noise,
                            seed=seed + idx + 1,
                        )
                        await speak_fn(voice_id, pcm, ln.wake if idx == 0 else False, is_tv, ln.over_answer if idx == 0 else False)
                        await asyncio.sleep(gap_s)
                else:
                    pcm = bank.synthesize(
                        voice_id,
                        ln.seconds,
                        pause_mid_s=ln.pause_mid_s,
                        from_next_room=ln.from_next_room,
                        with_noise=ln.with_noise,
                        seed=seed + 7,
                    )
                    await speak_fn(voice_id, pcm, ln.wake, is_tv, ln.over_answer)
                if next_is_followup and wait_listening is not None:
                    await wait_listening(2.0)
                else:
                    await wait_idle(2.0)

        if satellite == "room_speaker":
            rec_dir, rec_on, rec_banner, tv_replies, sat_notes, sound_count, line_sound_lats = await run_on_room_speaker(
                scene, tmp_path, bridge, embed, stt, tts,
                profiles_path, accounts, newcomers, children, UNKNOWN_ACCT,
                clock, execute_lines,
            )
        elif satellite == "computer":
            rec_dir, rec_on, rec_banner, tv_replies, sat_notes, sound_count, line_sound_lats = await run_on_computer(
                scene, tmp_path, bridge, embed, stt, tts,
                profiles_path, accounts, newcomers, children, UNKNOWN_ACCT,
                clock, execute_lines,
            )
        elif satellite == "matrix_call":
            rec_dir, rec_on, rec_banner, tv_replies, sat_notes, sound_count, line_sound_lats = await run_on_matrix_call(
                scene, tmp_path, bridge, embed, stt, tts,
                profiles_path, accounts, newcomers, children, UNKNOWN_ACCT,
                clock, execute_lines,
            )
        elif satellite == "matrix_chat":
            rec_dir, rec_on, rec_banner, tv_replies, sat_notes, sound_count, line_sound_lats = await run_on_matrix_chat(
                scene, bridge, clock, execute_lines,
            )
        else:
            raise ValueError(f"unknown satellite {satellite!r}")
        notes.extend(sat_notes)

        enrolled = set(ProfileStore.load(profiles_path).roles.keys()) if profiles_path.exists() else set()
        lats = [t.first_word_s for t in bridge.turns if t.first_word_s is not None and not t.core_down]
        sound_lats = [x for x in line_sound_lats if x is not None]
        first_sound_s = max(sound_lats) if sound_lats else (max(lats) if lats else None)
        per_line_lat: list[tuple[int, float | None, float | None]] = []
        for pos, (line_idx, limit) in enumerate(line_limits):
            measured = line_sound_lats[pos] if pos < len(line_sound_lats) else None
            per_line_lat.append((line_idx, limit, measured))

        if brain._memory_policy is not None:
            brain._memory_policy.flush()
        mem_rows: list[tuple[str, str]] = []
        if brain._log_memory is not None:
            with brain._log_memory._lock:
                mem_rows = [
                    (str(r[0]), str(r[1]))
                    for r in brain._log_memory.db.execute(
                        "SELECT said_by, text FROM events WHERE kind = 'remember' AND forgotten_at IS NULL"
                    ).fetchall()
                ]

        trace = SceneTrace(
            scene=scene,
            satellite=satellite,
            bridge=bridge,
            ha=ha,
            abs_fake=abs_fake,
            tts_said=list(tts.said),
            enrolled_voices=enrolled,
            recording_dir=rec_dir,
            recording_enabled=rec_on,
            recording_banner=rec_banner,
            tv_replies=tv_replies,
            elapsed_s=time.monotonic() - t0,
            core_errors=core_errors,
            first_word_s=max(lats) if lats else None,
            first_sound_s=first_sound_s,
            turn_latencies=lats,
            line_latencies=per_line_lat,
            sound_played_count=sound_count,
            memory_remember_count=len(mem_rows),
            memory_remember_events=mem_rows,
            reconnect_count=bridge.reconnect_count,
            initial_timer_count=initial_timer_count,
            notes=notes,
        )
        checks = evaluate_trace(trace)
        return SceneResult(
            scene=scene,
            satellite=satellite,
            results=checks,
            bucket=primary_bucket(checks),
            elapsed_s=time.monotonic() - t0,
            notes=notes,
            first_sound_s=first_sound_s,
        )
    except Exception as exc:  # noqa: BLE001 - report scene crash cleanly in summary
        return SceneResult(
            scene=scene,
            satellite=satellite,
            bucket="wrong",
            elapsed_s=time.monotonic() - t0,
            error=f"{type(exc).__name__}: {exc}",
            notes=notes,
        )
    finally:
        await bridge.shutdown()


def run_scene(
    scene: Scene,
    satellite: str,
    *,
    speed: str = "fast",
    seed: int = 20261230,
    mistake_prob: float = 0.0,
    config_path: Path | None = None,
    environ: dict[str, str] | None = None,
    tmp_path: Path | None = None,
) -> SceneResult:
    """Run one ``Scene`` synchronously on one satellite."""
    full_cfg: FullModeConfig | None = None
    if speed == "full":
        try:
            full_cfg = load_full_config(config_path, environ)
        except HonestSkip as exc:
            return SceneResult(scene=scene, satellite=satellite, skipped=True, skip_reason=str(exc))
        except FullModeError as exc:
            return SceneResult(scene=scene, satellite=satellite, bucket="wrong", error=f"FullModeError: {exc}")

    timeout_s = float(scene.settings.get("timeout_s", 30.0))

    def _exec(work_dir: Path) -> SceneResult:
        try:
            return asyncio.run(
                asyncio.wait_for(
                    _run_async(
                        scene,
                        satellite,
                        speed=speed,
                        seed=seed,
                        mistake_prob=mistake_prob,
                        tmp_path=work_dir,
                        full_cfg=full_cfg,
                        environ=environ,
                    ),
                    timeout=timeout_s,
                )
            )
        except TimeoutError:
            return SceneResult(
                scene=scene,
                satellite=satellite,
                bucket="wrong",
                elapsed_s=timeout_s,
                error=f"TimeoutError: scene exceeded {timeout_s:.1f}s timeout",
            )

    if tmp_path is not None:
        return _exec(tmp_path)
    with tempfile.TemporaryDirectory(prefix="simhouse-") as td:
        return _exec(Path(td))
