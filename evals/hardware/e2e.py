"""Real-core dry-run end-to-end hardware benchmark stage.

Runs fixed synthetic household utterances through the real ``core-py/household.brain.HouseholdBrain`` with
``ha.dry_run = true`` and an in-memory fake ``HaClient`` (no network beyond the configured local model servers).

Usage:
  env -u OPENCODE_API_KEY -u OPENCODE_GO_API_KEY \\
    uv run python -m evals.hardware.e2e \\
      --chat-url http://127.0.0.1:18090/v1 --chat-model Qwen3.5-0.8B-Q8_0 \\
      [--decision-url http://127.0.0.1:18090/v1 --decision-model Qwen3.5-0.8B-Q8_0]
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import json
import logging
import os
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CORE_PY = ROOT / "core-py"
if str(CORE_PY) not in sys.path:
    sys.path.insert(0, str(CORE_PY))

from onmysayso_bench.eval_score import median, percentile  # noqa: E402
from onmysayso_client.settings import on_house_network  # noqa: E402
from onmysayso_tools.builtin_routes import BUILTIN_ROUTE_NAMES  # noqa: E402
from onmysayso_tools.ha import OFFICE_LIGHT, OFFICE_LIGHTS, Device as HaDevice, HaClient  # noqa: E402
from onmysayso_tools.home import HomeTool  # noqa: E402
from web_client.devices import make_device  # noqa: E402

from household.brain import HouseholdBrain  # noqa: E402
from household.config import DEFAULT_PLACE, parse_config  # noqa: E402
from household.skill_spec import SkillRegistry  # noqa: E402

E2E_CASE_SET_VERSION = "e2e-household-v1"
MIN_P95_SAMPLES = 20
BENCH_TOKEN = "e2e-bench-fake-token-000000000000"
BENCH_DEVICE_ID = "bench-device"
BENCH_USER = "Adult"
BENCH_ROOM = "kitchen"

FAKE_DEVICES: tuple[HaDevice, ...] = (
    HaDevice(name="Kitchen light", domain="light", entity_id="light.kitchen", can=("brightness",)),
    HaDevice(name="Living room light", domain="light", entity_id="light.living_room", can=("brightness",)),
    HaDevice(name="Office lamp", domain="light", entity_id="light.office_lamp", can=("brightness",)),
    HaDevice(name="Porch light", domain="switch", entity_id="switch.porch"),
)

FAKE_STATES: dict[str, dict[str, Any]] = {
    "light.kitchen": {"entity_id": "light.kitchen", "state": "off", "attributes": {"friendly_name": "Kitchen light", "brightness": 0}},
    "light.living_room": {"entity_id": "light.living_room", "state": "on", "attributes": {"friendly_name": "Living room light", "brightness": 204}},
    "light.office_lamp": {"entity_id": "light.office_lamp", "state": "off", "attributes": {"friendly_name": "Office lamp", "brightness": 0}},
    "switch.porch": {"entity_id": "switch.porch", "state": "off", "attributes": {"friendly_name": "Porch light"}},
    "weather.forecast_home": {
        "entity_id": "weather.forecast_home",
        "state": "partlycloudy",
        "attributes": {"temperature": 18, "temperature_unit": "C", "humidity": 55, "wind_speed": 10},
    },
    "sensor.office_temperature": {
        "entity_id": "sensor.office_temperature",
        "state": "20.5",
        "attributes": {"unit_of_measurement": "C", "friendly_name": "Office temperature"},
    },
}

# Fixed synthetic household cases (no real names). Includes tricky utterances that show where skills still hand off.
E2E_CASES: tuple[dict[str, Any], ...] = (
    {"id": "timer_set", "text": "Set a pasta timer for ten minutes.", "expected": "skill", "expected_skill": "timer_set"},
    {"id": "timer_query", "text": "How long is left on my timer?", "expected": "skill", "expected_skill": "timer_query"},
    {"id": "timer_cancel", "text": "Cancel the pasta timer.", "expected": "skill", "expected_skill": "timer_cancel"},
    {"id": "timer_compound", "text": "Set a five minute timer and also turn off the kitchen light.", "expected": "chat", "expected_skill": None},
    {"id": "light_kitchen_on", "text": "Turn on the kitchen light.", "expected": "skill", "expected_skill": "lights"},
    {"id": "light_living_dim", "text": "Dim the living room light to thirty percent.", "expected": "skill", "expected_skill": "lights"},
    {"id": "light_porch_off", "text": "Turn off the porch light.", "expected": "skill", "expected_skill": "lights"},
    {"id": "light_ambiguous", "text": "Turn on the lights.", "expected": "skill", "expected_skill": "lights"},
    {"id": "weather_today", "text": "What is the weather today?", "expected": "skill", "expected_skill": "weather_query"},
    {"id": "weather_tomorrow", "text": "Will it rain tomorrow?", "expected": "skill", "expected_skill": "weather_query"},
    {"id": "weather_this_week", "text": "What is the weather like this week?", "expected": "skill", "expected_skill": "weather_query"},
    {"id": "alarm_set_7am", "text": "Set an alarm for seven a.m.", "expected": "skill", "expected_skill": "alarms"},
    {"id": "alarm_set_8pm", "text": "Set an alarm for eight p.m.", "expected": "skill", "expected_skill": "alarms"},
    {"id": "alarm_remove_sunday", "text": "Remove all alarms of sunday.", "expected": "skill", "expected_skill": "alarms"},
    {"id": "reminder_trash", "text": "Remind me to take out the trash at six p.m.", "expected": "skill", "expected_skill": "reminders"},
    {"id": "reminder_kitchen_scope", "text": "Remind everyone in the kitchen to wash hands.", "expected": "skill", "expected_skill": "reminders"},
    {"id": "announce_dinner", "text": "Announce dinner is ready.", "expected": "skill", "expected_skill": "announce"},
    {"id": "chat_octopus", "text": "Tell me a fun fact about octopuses.", "expected": "chat", "expected_skill": None},
    {"id": "chat_sky", "text": "Why is the sky blue?", "expected": "chat", "expected_skill": None},
    {"id": "chat_capital", "text": "What is the capital of Japan?", "expected": "chat", "expected_skill": None},
)

STEP_KEYS: tuple[str, ...] = (
    "policy_setup",
    "addressed",
    "router",
    "home_read",
    "classify",
    "llm_step0",
    "tool_step0",
    "first_delta",
    "core_total",
)


class _FakeDryRunHa(HaClient):
    """In-memory dry-run ``HaClient`` that never touches the network."""

    def __init__(self) -> None:
        super().__init__(
            token="dry-run-fake-token",
            url="http://127.0.0.1:0",
            dry_run=True,
            allowlist=OFFICE_LIGHTS,
            office_light=OFFICE_LIGHT,
        )
        self._states = {k: dict(v) for k, v in FAKE_STATES.items()}

    def exposed_devices(self, limit: int = 150) -> list[HaDevice]:
        return list(FAKE_DEVICES[:limit])

    def restricted_names(self) -> list[tuple[str, str]]:
        return []

    def light_areas(self) -> dict[str, str]:
        return {
            "light.kitchen": "kitchen",
            "light.living_room": "living room",
            "light.office_lamp": "office",
        }

    def state(self, entity_id: str) -> dict[str, Any]:
        self.calls.append({"path": f"/api/states/{entity_id}", "dry_run": True})
        if entity_id in self._states:
            return dict(self._states[entity_id])
        return {"entity_id": entity_id, "state": "unknown", "attributes": {}}

    def weather_forecast(self, entity_id: str, kind: str) -> list[dict[str, Any]]:
        self.calls.append({"path": f"/api/services/weather/get_forecasts:{kind}", "dry_run": True})
        return [
            {"datetime": "2027-01-01T12:00:00Z", "condition": "partlycloudy", "temperature": 18, "templow": 9},
            {"datetime": "2027-01-02T12:00:00Z", "condition": "rainy", "temperature": 12, "templow": 6},
        ]

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        self.calls.append({"method": method, "path": path, "dry_run": True})
        return {"ok": True}


class _FakeConn:
    """Minimal in-memory connection accepted by ``HouseholdBrain.reply``."""

    def __init__(self, room: str = BENCH_ROOM) -> None:
        self.room = room
        self.busy = False
        self.caps: dict[str, Any] = {}
        self.sent: list[Any] = []

    async def send_msg(self, msg: Any) -> None:
        self.sent.append(msg)


class _CoreTurnCapture(logging.Handler):
    """Captures the structured privacy-safe ``core_turn`` JSON emitted by ``core_py.brain``."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.records: list[dict[str, Any]] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if not msg.startswith("core_turn "):
            return
        try:
            payload = json.loads(msg[len("core_turn "):])
        except ValueError:
            return
        if isinstance(payload, dict):
            self.records.append(payload)


def cases_hash(cases: Sequence[dict[str, Any]] = E2E_CASES) -> str:
    raw = json.dumps(list(cases), sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def runner_hash() -> str:
    data = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()[:16]


def _p95(values: list[float]) -> float | None:
    if len(values) < MIN_P95_SAMPLES:
        return None
    val = percentile(values, 95)
    return round(val, 2) if val is not None else None


def _wrap_skills_for_field_names(registry: SkillRegistry, sink: list[str]) -> SkillRegistry:
    """Wrap ``read_args`` only to record extracted field NAMES (never values) while calling the real reader."""
    wrapped = []
    for skill in registry.all():
        orig_read = skill.read_args

        def _make_reader(fn: Callable[..., Any]) -> Callable[..., Any]:
            def _wrapped_read(*args: Any, **kwargs: Any) -> Any:
                res = fn(*args, **kwargs)
                params = getattr(res, "args", None)
                if isinstance(params, dict):
                    sink.extend(sorted(str(k) for k in params))
                elif isinstance(res, dict):
                    sink.extend(sorted(str(k) for k in res))
                return res
            return _wrapped_read

        wrapped.append(dataclasses.replace(skill, read_args=_make_reader(orig_read)))
    return SkillRegistry(wrapped)


def _check_local_url(url: str | None, label: str) -> None:
    if not url:
        return
    if not on_house_network(url):
        raise ValueError(f"{label} must be on the house/loopback network for dry-run e2e")


def _build_config(
    state_dir: Path,
    *,
    chat_url: str,
    chat_model: str,
    chat_api_key_env: str | None,
    decision_url: str | None,
    decision_model: str | None,
    decision_api_key_env: str | None,
    decision_mode: str,
) -> tuple[Any, dict[str, str]]:
    env: dict[str, str] = {}
    if chat_api_key_env and chat_api_key_env in os.environ:
        env[chat_api_key_env] = os.environ[chat_api_key_env]
    if decision_api_key_env and decision_api_key_env in os.environ:
        env[decision_api_key_env] = os.environ[decision_api_key_env]

    token_sha = hashlib.sha256(BENCH_TOKEN.encode("utf-8")).hexdigest()
    llm_cfg: dict[str, Any] = {
        "url": chat_url,
        "model": chat_model,
        "private_capable": True,
    }
    if chat_api_key_env:
        llm_cfg["api_key_env"] = chat_api_key_env

    routes = [r for r in BUILTIN_ROUTE_NAMES if r != "books"]
    decisions_cfg: dict[str, Any] = {
        "router": decision_mode,
        "routes": routes,
        "target_picker": "model" if decision_mode == "local" else "exact",
        "addressed": "off",
    }
    if decision_mode == "local":
        assert decision_url and decision_model
        local_cfg: dict[str, Any] = {"url": decision_url, "model": decision_model, "private_capable": True}
        if decision_api_key_env:
            local_cfg["api_key_env"] = decision_api_key_env
        decisions_cfg["local"] = local_cfg

    raw = {
        "version": 1,
        "state_dir": str(state_dir),
        "turn_deadline_s": 30.0,
        "devices": [
            {
                "device_id": BENCH_DEVICE_ID,
                "token_sha256": token_sha,
                "user": BENCH_USER,
                "ceiling": "adult",
                "default_mode": "normal",
            }
        ],
        "llm": llm_cfg,
        "ha": {
            "url": "http://127.0.0.1:0",
            "dry_run": True,
            "home_tool": True,
        },
        "weather": {"source": "home_assistant"},
        "announce": {"mode": "ws_only"},
        "decisions": decisions_cfg,
    }
    return parse_config(raw, environ=env), env


async def run_e2e(
    *,
    chat_url: str,
    chat_model: str,
    chat_api_key_env: str | None = None,
    decision_url: str | None = None,
    decision_model: str | None = None,
    decision_api_key_env: str | None = None,
    cases: Sequence[dict[str, Any]] = E2E_CASES,
    chat_client: Any = None,
    local_decision_client: Any = None,
    check_network: bool = True,
) -> dict[str, Any]:
    """Execute ``cases`` through the real ``HouseholdBrain`` in dry-run mode and return structured metrics."""
    if check_network:
        _check_local_url(chat_url, "chat_url")
        _check_local_url(decision_url, "decision_url")

    decision_mode = "local" if (local_decision_client is not None or (decision_url and decision_model)) else "off"
    c_hash = cases_hash(cases)
    r_hash = runner_hash()

    with tempfile.TemporaryDirectory(prefix="onmysayso-e2e-") as td:
        cfg, _ = _build_config(
            Path(td),
            chat_url=chat_url,
            chat_model=chat_model,
            chat_api_key_env=chat_api_key_env,
            decision_url=decision_url or ("http://127.0.0.1:0" if local_decision_client is not None else None),
            decision_model=decision_model or ("injected-local" if local_decision_client is not None else None),
            decision_api_key_env=decision_api_key_env,
            decision_mode=decision_mode,
        )
        brain = HouseholdBrain(cfg, local_decision_client=local_decision_client)
        fake_ha = _FakeDryRunHa()
        home_tool = HomeTool(fake_ha, known_rooms=("kitchen", "living room", "office", "porch"))
        home_tool.refresh()
        old_place = brain._places[DEFAULT_PLACE]
        brain._places[DEFAULT_PLACE] = dataclasses.replace(old_place, ha=fake_ha, home=home_tool)
        if chat_client is not None:
            brain._local_llm = chat_client
        field_sink: list[str] = []
        brain._skills = _wrap_skills_for_field_names(brain._skills, field_sink)

        device = make_device(BENCH_DEVICE_ID, BENCH_TOKEN, user=BENCH_USER)
        capture = _CoreTurnCapture()
        brain_logger = logging.getLogger("core_py.brain")
        old_level = brain_logger.level
        brain_logger.addHandler(capture)
        if old_level == logging.NOTSET or old_level > logging.INFO:
            brain_logger.setLevel(logging.INFO)

        case_rows: list[dict[str, Any]] = []
        step_samples: dict[str, list[float]] = {k: [] for k in STEP_KEYS}
        try:
            for idx, case in enumerate(cases, 1):
                conn = _FakeConn(room=BENCH_ROOM)
                await brain.on_connect(device, conn)
                cid = str(case["id"])
                text = str(case["text"])
                expected = str(case["expected"])
                expected_skill = case.get("expected_skill")
                capture.records.clear()
                field_sink.clear()
                chunks: list[str] = []
                t0 = time.perf_counter()
                err_cls: str | None = None
                try:
                    async for piece in brain.reply(
                        conn=conn,
                        device=device,
                        turn_id=f"e2e-{idx}",
                        text=text,
                        mode="normal",
                        guest=False,
                        child=False,
                    ):
                        if isinstance(piece, str):
                            chunks.append(piece)
                except Exception as exc:  # noqa: BLE001 - record error class without aborting remaining cases
                    err_cls = type(exc).__name__
                finally:
                    brain.on_disconnect(device, conn)
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                reply = "".join(chunks).strip()
                rec = capture.records[-1] if capture.records else {}
                raw_route = rec.get("route")
                route: dict[str, Any] = raw_route if isinstance(raw_route, dict) else {}
                raw_ms = rec.get("ms")
                ms: dict[str, Any] = raw_ms if isinstance(raw_ms, dict) else {}
                via = str(route.get("via") or ("error" if err_cls else "unknown"))
                skill_val = route.get("skill")
                skill = str(skill_val) if isinstance(skill_val, str) else None
                tools_val = route.get("tools")
                tools = [str(t) for t in tools_val] if isinstance(tools_val, list) else []
                reason_val = route.get("reason")
                reason = str(reason_val) if isinstance(reason_val, str) else (f"error:{err_cls}" if err_cls else None)
                outcome = str(rec.get("outcome") or ("error" if err_cls else "unknown"))
                needed_chat_model = via == "model"
                step_ms: dict[str, float] = {}
                for k in STEP_KEYS:
                    v = ms.get(k)
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        fv = round(float(v), 2)
                        step_ms[k] = fv
                        step_samples[k].append(fv)
                if "core_total" not in step_ms:
                    step_ms["core_total"] = wall_ms
                    step_samples["core_total"].append(wall_ms)

                case_rows.append({
                    "id": cid,
                    "expected": expected,
                    "expected_skill": str(expected_skill) if expected_skill else None,
                    "via": via,
                    "skill": skill,
                    "tools": tools,
                    "fields": sorted(set(field_sink)),
                    "handon_reason": reason,
                    "needed_chat_model": needed_chat_model,
                    "outcome": outcome,
                    "reply_non_empty": bool(reply),
                    "reply_chars": len(reply),
                    "ms": step_ms,
                })
        finally:
            brain_logger.removeHandler(capture)
            brain_logger.setLevel(old_level)
            await brain.shutdown()

    n = len(case_rows)
    completed = sum(1 for r in case_rows if r["outcome"] == "complete")
    errors = sum(1 for r in case_rows if r["outcome"] not in ("complete", "ignored"))
    no_chat_count = sum(1 for r in case_rows if not r["needed_chat_model"])
    skill_handled_count = sum(1 for r in case_rows if r["via"] == "decision")
    skill_expected = [r for r in case_rows if r["expected"] == "skill"]
    skill_expected_no_chat = sum(1 for r in skill_expected if not r["needed_chat_model"])

    handons: list[dict[str, str | None]] = []
    for r in case_rows:
        if r["expected"] == "skill" and r["needed_chat_model"]:
            handons.append({
                "case_id": r["id"],
                "expected_skill": r["expected_skill"],
                "via": r["via"],
                "reason": r["handon_reason"] or "fell_through_to_chat_model",
            })

    step_latency_ms: dict[str, dict[str, float | int | None]] = {}
    for k, vals in step_samples.items():
        if not vals:
            continue
        med = median(vals)
        step_latency_ms[k] = {
            "p50_ms": round(med, 2) if med is not None else None,
            "p95_ms": _p95(vals),
            "n": len(vals),
        }

    return {
        "case_set_version": E2E_CASE_SET_VERSION,
        "case_hash": c_hash,
        "runner_hash": r_hash,
        "decision_mode": decision_mode,
        "decision_model": decision_model if decision_mode == "local" else None,
        "n": n,
        "completed": completed,
        "errors": errors,
        "no_chat_model_count": no_chat_count,
        "no_chat_model_rate": round(no_chat_count / n, 4) if n else None,
        "skill_handled_count": skill_handled_count,
        "skill_handled_rate": round(skill_handled_count / n, 4) if n else None,
        "skill_expected_n": len(skill_expected),
        "skill_expected_no_chat": skill_expected_no_chat,
        "skill_handons": handons,
        "step_latency_ms": step_latency_ms,
        "cases": case_rows,
    }


def main(argv: list[str] | None = None) -> int:
    # Never let hosted OpenCode keys leak into the dry-run hardware benchmark.
    os.environ.pop("OPENCODE_API_KEY", None)
    os.environ.pop("OPENCODE_GO_API_KEY", None)

    ap = argparse.ArgumentParser(description="Run the real-core dry-run end-to-end benchmark stage.")
    ap.add_argument("--chat-url", required=True)
    ap.add_argument("--chat-model", required=True)
    ap.add_argument("--chat-api-key-env", default=None)
    ap.add_argument("--decision-url", default=None)
    ap.add_argument("--decision-model", default=None)
    ap.add_argument("--decision-api-key-env", default=None)
    a = ap.parse_args(argv)

    try:
        out = asyncio.run(
            run_e2e(
                chat_url=a.chat_url,
                chat_model=a.chat_model,
                chat_api_key_env=a.chat_api_key_env,
                decision_url=a.decision_url,
                decision_model=a.decision_model,
                decision_api_key_env=a.decision_api_key_env,
            )
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(json.dumps({"error": type(exc).__name__}), file=sys.stderr)
        return 2
    print(json.dumps(out, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
