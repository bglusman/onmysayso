"""Offline tests for ``evals/addressed`` using content-dependent fakes (no network)."""

from __future__ import annotations

import io
import json
import sys
import threading
import time
import urllib.error
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = REPO_ROOT / "core-py"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from household.skill_router import (  # noqa: E402
    ADDRESSED_INSTRUCTIONS,
    INSTRUCTIONS,
    NONE_DESCRIPTION,
)
from onmysayso_providers.opencode_go import BillingSourceError, MissingKey, OpenCodeGoError  # noqa: E402

from evals.addressed import report as rep  # noqa: E402
from evals.addressed import run as runner  # noqa: E402


class FakeDecisionClient:
    """Content-dependent fake matching ``OpenCodeGo``'s ``systemone``/``choose`` interface.

    Inspects utterance text, source, previous_reply, instructions, and options so tests never rely on
    constant stub outputs.
    """

    def __init__(
        self,
        *,
        addr_delay_s: float = 0.0,
        choose_delay_s: float = 0.0,
        addr_overrides: dict[str, float] | None = None,
        unint_overrides: dict[str, float] | None = None,
        addr_errors: dict[str, Exception] | None = None,
        choose_errors: dict[str, Exception] | None = None,
        bad_choose_scores: dict[str, dict[str, Any]] | None = None,
        c2_bonus: float = 0.0,
    ) -> None:
        self.addr_delay_s = addr_delay_s
        self.choose_delay_s = choose_delay_s
        self.addr_overrides = addr_overrides or {}
        self.unint_overrides = unint_overrides or {}
        self.addr_errors = addr_errors or {}
        self.choose_errors = choose_errors or {}
        self.bad_choose_scores = bad_choose_scores or {}
        self.c2_bonus = c2_bonus
        self.lock = threading.Lock()
        self.systemone_calls: list[dict[str, Any]] = []
        self.choose_calls: list[dict[str, Any]] = []

    def _route_for(self, text: str) -> str:
        t = text.lower()
        if "timer" in t:
            if any(w in t for w in ("cancel", "stop", "clear", "delete", "turn off", "end")):
                return "timer_cancel"
            if any(w in t for w in ("list", "show", "what timers", "how many timers", "any timers", "which timers")):
                return "timer_list"
            if any(w in t for w in ("how long", "how much time", "check", "when does", "still going", "still running")):
                return "timer_query"
            return "timer_set"
        if any(w in t for w in ("light", "lamp", "chandelier")):
            if any(w in t for w in ("off", "kill", "dark")):
                return "light_off"
            return "light_on"
        return "none"

    def _addr_prob(self, text: str, source: str, prev: str | None) -> float:
        if text in self.addr_overrides:
            return self.addr_overrides[text]
        t = text.lower()
        if any(w in t for w in ("salt", "overtime", "librarian", "library", "um", "honey can you", "channel nine")):
            return 0.02
        if source == "followup" and prev and prev.rstrip().endswith("?"):
            return 0.92
        if self._route_for(text) != "none":
            return 0.94
        if any(w in t for w in ("weather", "time is it", "rain", "soup", "piano", "sky blue")):
            return 0.88
        return 0.15 if source == "followup" else 0.08

    def systemone(self, model: str, state: str, questions: dict[str, str]) -> tuple[dict[str, float], None, float]:
        payload = json.loads(state)
        text = payload["utterance"]
        with self.lock:
            self.systemone_calls.append({"model": model, "state": payload, "questions": dict(questions)})
        if self.addr_delay_s:
            time.sleep(self.addr_delay_s)
        if text in self.addr_errors:
            raise self.addr_errors[text]
        prob = self._addr_prob(text, payload.get("source", "wake"), payload.get("previous_reply"))
        return {"addressed": prob}, None, self.addr_delay_s * 1000.0

    def choose(self, model: str, state: str, instructions: str, options: dict[str, str]) -> tuple[dict[str, float], None, float]:
        payload = json.loads(state)
        text = payload["utterance"]
        with self.lock:
            self.choose_calls.append({
                "model": model,
                "state": payload,
                "instructions": instructions,
                "options": dict(options),
            })
        if self.choose_delay_s:
            time.sleep(self.choose_delay_s)
        if text in self.choose_errors:
            raise self.choose_errors[text]
        if text in self.bad_choose_scores:
            return self.bad_choose_scores[text], None, self.choose_delay_s * 1000.0

        keys = list(options)
        if "unintentional" in options:
            if text in self.unint_overrides:
                p_unint = self.unint_overrides[text]
            else:
                p_unint = 1.0 - self._addr_prob(text, "wake", None)
                if "Accidental wake:" in options["unintentional"]:
                    p_unint = max(0.0, min(1.0, p_unint + self.c2_bonus))
            route = self._route_for(text)
            if p_unint >= 0.5:
                rem = 1.0 - p_unint
                per = rem / max(1, len(keys) - 1)
                scores = {k: (p_unint if k == "unintentional" else per) for k in keys}
            else:
                winner = route if route in options else "none"
                w_score = max(0.0, min(1.0, 1.0 - p_unint - 0.05))
                rem = max(0.0, 1.0 - p_unint - w_score)
                others = [k for k in keys if k not in ("unintentional", winner)]
                per = rem / max(1, len(others))
                scores = {k: (p_unint if k == "unintentional" else (w_score if k == winner else per)) for k in keys}
            return scores, None, self.choose_delay_s * 1000.0

        winner = self._route_for(text)
        if winner not in options:
            winner = "none"
        others = [k for k in keys if k != winner]
        scores = {k: (0.90 if k == winner else 0.10 / max(1, len(others))) for k in keys}
        return scores, None, self.choose_delay_s * 1000.0


def _make_case(
    cid: str,
    text: str,
    *,
    source: str = "wake",
    previous_reply: str | None = None,
    addressed: bool = True,
    expected_route: str = "none",
    category: str = "chat_request",
    hard: bool = False,
    split: str = "tune",
    private: bool = False,
) -> runner.Case:
    return runner.Case(
        case_id=cid,
        text=text,
        source=source,
        previous_reply=previous_reply,
        addressed=addressed,
        expected_route=expected_route,
        category=category,
        hard=hard,
        split=split,
        private=private,
    )


def test_committed_dataset_schema_coverage_and_balance() -> None:
    cases = runner.load_cases(runner.DEFAULT_CASES)
    assert len(cases) >= 200
    assert len({c.case_id for c in cases}) == len(cases)
    assert {c.category for c in cases} == runner.VALID_CATEGORIES
    assert {c.split for c in cases} == {"tune", "holdout"}
    assert sum(1 for c in cases if c.hard) >= 60
    assert sum(1 for c in cases if c.addressed) == sum(1 for c in cases if not c.addressed)
    assert sum(1 for c in cases if c.split == "tune") == sum(1 for c in cases if c.split == "holdout")
    assert any(c.source == "followup" and c.previous_reply and c.previous_reply.rstrip().endswith("?") for c in cases)
    skills = {s.name for s in runner.build_registry().all()}
    real_routes = {c.expected_route for c in cases if c.addressed}
    assert skills <= real_routes
    assert "none" in real_routes
    assert {c.expected_route for c in cases if not c.addressed} == {"unintentional"}
    assert any(c.style == "child" for c in cases if c.addressed)
    assert any(c.style == "terse" for c in cases if c.addressed)


def test_arms_use_real_router_prompts_and_options() -> None:
    reg = runner.build_registry()
    expected_skills = {s.name for s in reg.all()}
    case = _make_case("c1", "set a timer for five minutes", expected_route="timer_set", category="skill_request")

    # Arm A uses the core's exact unmodified prompts and NONE_DESCRIPTION.
    fa = FakeDecisionClient()
    rec_a = runner.run_case_arm(case, arm="A", client=fa, model="m-a", registry=reg)
    assert fa.systemone_calls[0]["questions"] == {"addressed": ADDRESSED_INSTRUCTIONS}
    assert fa.systemone_calls[0]["model"] == "m-a"
    assert fa.choose_calls[0]["instructions"] == INSTRUCTIONS
    assert fa.choose_calls[0]["options"]["none"] == NONE_DESCRIPTION
    assert set(fa.choose_calls[0]["options"]) == expected_skills | {"none"}
    assert rec_a["route_choice"] == "timer_set"
    assert rec_a["addr_calls"] == 1 and rec_a["route_calls"] == 1

    # Arm C and C2 make 1 call, extend INSTRUCTIONS, keep NONE_DESCRIPTION verbatim, and differ on "unintentional" wording.
    fc = FakeDecisionClient()
    fc2 = FakeDecisionClient(c2_bonus=0.10)
    rec_c = runner.run_case_arm(case, arm="C", client=fc, model="m-c", registry=reg)
    rec_c2 = runner.run_case_arm(case, arm="C2", client=fc2, model="m-c", registry=reg)
    assert len(fc.systemone_calls) == 0 and len(fc.choose_calls) == 1
    assert len(fc2.systemone_calls) == 0 and len(fc2.choose_calls) == 1
    opt_c = fc.choose_calls[0]["options"]
    opt_c2 = fc2.choose_calls[0]["options"]
    assert set(opt_c) == expected_skills | {"none", "unintentional"}
    assert opt_c["none"] == NONE_DESCRIPTION
    assert opt_c2["none"] == NONE_DESCRIPTION
    assert fc.choose_calls[0]["instructions"].startswith(INSTRUCTIONS)
    assert opt_c["unintentional"] != opt_c2["unintentional"]
    assert rec_c["calls"] == 1 and rec_c2["calls"] == 1
    assert abs((rec_c2["unintentional_prob"] - rec_c["unintentional_prob"]) - 0.10) < 1e-6


def test_arm_a_skips_route_on_ignore_without_counterfactual_and_measures_sequential_latency() -> None:
    reg = runner.build_registry()
    unint = _make_case("u1", "pass the salt please", addressed=False, expected_route="unintentional", category="family_chatter")
    real = _make_case("r1", "set a timer for five minutes", expected_route="timer_set", category="skill_request")

    fake = FakeDecisionClient(addr_delay_s=0.03, choose_delay_s=0.05)
    rec_u = runner.run_case_arm(unint, arm="A", client=fake, model="m1", registry=reg, counterfactual_route=False)
    assert len(fake.systemone_calls) == 1
    assert len(fake.choose_calls) == 0
    assert rec_u["route_skipped"] is True
    assert rec_u["route_calls"] == 0
    assert rec_u["measured_ms"] < 65.0

    rec_r = runner.run_case_arm(real, arm="A", client=fake, model="m1", registry=reg, counterfactual_route=False)
    assert rec_r["addr_calls"] == 1 and rec_r["route_calls"] == 1
    assert rec_r["measured_ms"] >= 70.0  # sequential: addr (~30ms) + route (~50ms)


def test_arm_b_cancels_slow_route_when_addressed_ignores_and_waits_for_both_when_answered() -> None:
    reg = runner.build_registry()
    unint = _make_case("u1", "pass the salt please", addressed=False, expected_route="unintentional", category="family_chatter")
    real = _make_case("r1", "set a timer for five minutes", expected_route="timer_set", category="skill_request")

    fake = FakeDecisionClient(addr_delay_s=0.02, choose_delay_s=0.18)
    rec_u = runner.run_case_arm(unint, arm="B", client=fake, model="m1", registry=reg, counterfactual_route=False)
    assert rec_u["route_cancelled"] is True
    assert rec_u["measured_ms"] < 120.0  # cancelled promptly when addressed (~20ms) finished
    assert rec_u["addr_calls"] == 1 and rec_u["route_calls"] == 1

    fake2 = FakeDecisionClient(addr_delay_s=0.06, choose_delay_s=0.08)
    rec_r = runner.run_case_arm(real, arm="B", client=fake2, model="m1", registry=reg, counterfactual_route=False)
    assert rec_r["route_cancelled"] is False
    assert 70.0 <= rec_r["measured_ms"] < 130.0  # parallel: ~max(60, 80), NOT 140
    assert rec_r["route_choice"] == "timer_set"


def test_core_exemptions_and_question_answer_threshold() -> None:
    reg = runner.build_registry()
    fake = FakeDecisionClient(addr_overrides={"the kitchen one": 0.10, "pass the salt": 0.10})
    # Stop / cancel / yes-to-question are exempt from dropping across all arms.
    stop_case = _make_case("s1", "stop", category="chat_request")
    rec_stop_a = runner.run_case_arm(stop_case, arm="A", client=fake, model="m1", registry=reg)
    assert rec_stop_a["exempt"] is True and rec_stop_a["addr_calls"] == 0
    assert rep.would_ignore(rec_stop_a, wake_threshold=1.0, followup_threshold=1.0) is False

    yes_case = _make_case(
        "y1", "yes please", source="followup",
        previous_reply="Should I lock the front door?", category="followup",
    )
    rec_yes_c = runner.run_case_arm(yes_case, arm="C", client=fake, model="m1", registry=reg)
    assert rec_yes_c["exempt"] is True
    assert rep.would_ignore(rec_yes_c, wake_threshold=1.0, followup_threshold=1.0) is False

    # Free-form answer to a reply ending in "?" uses strict wake threshold (0.05), so 0.10 is NOT ignored.
    ans_case = _make_case(
        "a1", "the kitchen one", source="followup",
        previous_reply="Which light did you mean?", category="followup",
    )
    rec_ans = runner.run_case_arm(ans_case, arm="A", client=fake, model="m1", registry=reg)
    assert rec_ans["asked"] is True and rec_ans["exempt"] is False
    assert rep.would_ignore(rec_ans, wake_threshold=0.05, followup_threshold=0.30) is False

    # Same score (0.10) on a normal followup (not a question) IS ignored at followup_threshold=0.30.
    non_q = _make_case("n1", "pass the salt", source="followup", previous_reply="Done.", addressed=False, expected_route="unintentional", category="family_chatter")
    rec_non_q = runner.run_case_arm(non_q, arm="A", client=fake, model="m1", registry=reg)
    assert rec_non_q["asked"] is False
    assert rep.would_ignore(rec_non_q, wake_threshold=0.05, followup_threshold=0.30) is True


def test_errors_timeouts_and_invalid_scores_answer_instead_of_dropping() -> None:
    reg = runner.build_registry()
    err_case = _make_case("e1", "set a timer for five minutes", expected_route="timer_set", category="skill_request")
    fake_err = FakeDecisionClient(
        addr_errors={"set a timer for five minutes": OpenCodeGoError("503 down")},
        choose_errors={"set a timer for five minutes": TimeoutError("slow")},
    )
    rec_a = runner.run_case_arm(err_case, arm="A", client=fake_err, model="m1", registry=reg)
    assert rec_a["addr_error"] == "OpenCodeGoError"
    assert rec_a["route_error"] == "TimeoutError"
    assert rep.would_ignore(rec_a, wake_threshold=0.99, followup_threshold=0.99) is False
    assert rep.predicted_route(rec_a, ignored=False) == "none"

    fake_timeout = FakeDecisionClient(addr_delay_s=0.30)
    rec_to = runner.run_case_arm(err_case, arm="A", client=fake_timeout, model="m1", registry=reg, timeout_s=0.03)
    assert rec_to["addr_prob"] is None and rec_to["addr_error"] is not None
    assert rep.would_ignore(rec_to, wake_threshold=0.99, followup_threshold=0.99) is False

    # Integrated arm with NaN probability counts as an error and never drops.
    bad_scores = {"timer_set": 0.1, "timer_query": 0.0, "timer_list": 0.0, "timer_cancel": 0.0,
                  "light_on": 0.0, "light_off": 0.0, "none": 0.0, "unintentional": float("nan")}
    fake_nan = FakeDecisionClient(bad_choose_scores={"set a timer for five minutes": bad_scores})
    rec_c = runner.run_case_arm(err_case, arm="C", client=fake_nan, model="m1", registry=reg)
    assert rec_c["error"] is not None and rec_c["unintentional_prob"] is None
    assert rep.would_ignore(rec_c, wake_threshold=0.99, followup_threshold=0.99) is False

    s = rep.evaluate_slice([rec_a, rec_c], wake_threshold=0.99, followup_threshold=0.99)
    assert s["real_ignored"] == 0
    assert s["errors"] == 3  # addr_error + route_error in A, plus error in C


def test_billing_and_payment_refusals_stop_run_and_flush_prior_rows(tmp_path: Path) -> None:
    cases = [
        _make_case("c1", "set a timer for five minutes", expected_route="timer_set", category="skill_request"),
        _make_case("c2", "turn off the kitchen light", expected_route="light_off", category="skill_request"),
        _make_case("c3", "what time is it", category="chat_request"),
    ]
    out = tmp_path / "runs.jsonl"
    fake_402 = FakeDecisionClient(addr_errors={"turn off the kitchen light": OpenCodeGoError("POST /systemone HTTP 402: Payment Required")})
    with pytest.raises(BillingSourceError):
        runner.run_experiment(cases, arms=("A",), client=fake_402, model="m1", out_path=out)
    rows = rep.load_results(out)
    assert [r["case_id"] for r in rows] == ["c1"]  # flushed before stopping, c3 never called

    # Also stops on BillingSourceError raised from inside choose on integrated arm.
    fake_bill = FakeDecisionClient(choose_errors={"turn off the kitchen light": BillingSourceError("billing_source='balance'")})
    out2 = tmp_path / "runs2.jsonl"
    with pytest.raises(BillingSourceError):
        runner.run_experiment(cases, arms=("C",), client=fake_bill, model="m1", out_path=out2)
    assert [r["case_id"] for r in rep.load_results(out2)] == ["c1"]


def test_local_systemone_client_and_env_key_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    # Missing key fails loudly with env var name, never printing any secret value.
    monkeypatch.delenv("TEST_SYS1_KEY", raising=False)
    with pytest.raises(MissingKey, match="TEST_SYS1_KEY"):
        runner.make_backend("hosted", model="gemini-decision-2", api_key_env="TEST_SYS1_KEY")

    monkeypatch.setenv("TEST_SYS1_KEY", "super-secret-value")
    captured: list[tuple[str, str | None, dict[str, Any]]] = []

    def fake_urlopen(req: Any, timeout: float = 0) -> Any:
        del timeout
        body = json.loads(req.data.decode("utf-8"))
        captured.append((req.full_url, req.headers.get("Authorization"), body))
        q = body["questions"]
        if "addressed" in q:
            return io.StringIO(json.dumps({"answers": {"addressed": {"type": "noul", "noul": 0.42}}, "usage": {"cost": 0}}))
        opts = list(q["choice"]["criteria"])
        probs = {o: (0.8 if o == "none" else 0.2 / max(1, len(opts) - 1)) for o in opts}
        return io.StringIO(json.dumps({"answers": {"choice": {"type": "choice", "probabilities": probs}}, "usage": {"cost": 0}}))

    monkeypatch.setattr(runner, "_open_direct", fake_urlopen)
    client, model = runner.make_backend("local", model="loc-m", local_url="http://127.0.0.1:8080", api_key_env="TEST_SYS1_KEY")
    assert model == "loc-m"
    ans, _, _ = client.systemone("loc-m", '{"utterance":"hi"}', {"addressed": "q"})
    assert ans == {"addressed": 0.42}
    assert captured[0][0] == "http://127.0.0.1:8080/systemone"
    assert captured[0][1] == "Bearer super-secret-value"
    ch, _, _ = client.choose("loc-m", '{"utterance":"hi"}', "inst", {"a": "A", "none": "N"})
    assert ch["none"] == 0.8

    # HTTP 402 raises BillingSourceError.
    def fake_402(req: Any, timeout: float = 0) -> Any:
        del timeout
        raise urllib.error.HTTPError(req.full_url, 402, "Payment Required", {}, io.BytesIO(b"insufficient balance"))  # type: ignore[arg-type]

    monkeypatch.setattr(runner, "_open_direct", fake_402)
    with pytest.raises(BillingSourceError):
        client.systemone("loc-m", '{"utterance":"hi"}', {"addressed": "q"})

    # Non-zero metered cost raises BillingSourceError.
    def fake_cost(req: Any, timeout: float = 0) -> Any:
        del req, timeout
        return io.StringIO(json.dumps({"answers": {"addressed": {"type": "noul", "noul": 0.5}}, "usage": {"cost": 0.01}}))

    monkeypatch.setattr(runner, "_open_direct", fake_cost)
    with pytest.raises(BillingSourceError):
        client.systemone("loc-m", '{"utterance":"hi"}', {"addressed": "q"})


def test_append_latest_per_case_and_resume(tmp_path: Path) -> None:
    cases = [
        _make_case("c1", "set a timer for five minutes", expected_route="timer_set", category="skill_request"),
        _make_case("c2", "pass the salt please", addressed=False, expected_route="unintentional", category="family_chatter"),
    ]
    out = tmp_path / "runs.jsonl"
    # First run: c2 errors; c1 succeeds.
    f1 = FakeDecisionClient(addr_errors={"pass the salt please": OpenCodeGoError("transient")})
    w1 = runner.run_experiment(cases, arms=("A",), client=f1, model="m1", out_path=out)
    assert len(w1) == 2

    # Resume: c1 is skipped, c2 is retried and appended.
    f2 = FakeDecisionClient()
    w2 = runner.run_experiment(cases, arms=("A",), client=f2, model="m1", out_path=out, resume=True)
    assert [r["case_id"] for r in w2] == ["c2"]

    all_rows = rep.load_results(out)
    assert len(all_rows) == 3  # append-only
    deduped = rep.latest_per_case(all_rows)
    assert len(deduped) == 2
    by_id = {r["case_id"]: r for r in deduped}
    assert by_id["c2"]["addr_error"] is None  # latest record wins!


def test_private_cases_refuse_hosted_by_default_and_report_aggregates_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    priv = tmp_path / "priv.jsonl"
    priv.write_text(
        json.dumps({"id": "SECRET_PRIVATE_ID_1", "text": "private utterance", "source": "wake", "previous_reply": None,
                    "addressed": True, "expected_route": "none", "split": "holdout"}) + "\n"
        + json.dumps({"id": "SECRET_PRIVATE_ID_2", "text": "pass the salt please", "source": "wake", "previous_reply": None,
                      "addressed": False, "expected_route": "unintentional", "split": "holdout"}) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "runs.jsonl"
    rc = runner.main(["--backend", "hosted", "--private-cases", str(priv), "--out", str(out)])
    assert rc == 2
    assert "allow-private-hosted" in capsys.readouterr().err

    loaded = runner.load_cases(priv, private=True)
    assert all(c.case_id.startswith("priv-") for c in loaded)
    assert all("SECRET_PRIVATE_ID" not in c.case_id for c in loaded)

    fake = FakeDecisionClient(addr_overrides={"private utterance": 0.01})
    runner.run_experiment(loaded, arms=("A",), client=fake, model="m1", out_path=out)
    raw_text = out.read_text(encoding="utf-8")
    assert "SECRET_PRIVATE_ID" not in raw_text
    assert "private utterance" not in raw_text
    assert "pass the salt" not in raw_text

    summary = rep.summarize(rep.load_results(out))
    priv_entry = summary["results"]["m1|A"]["private"]
    assert priv_entry["ids_withheld"] is True
    assert priv_entry["today"]["all"]["real_ignored"] == 1
    assert priv_entry["today"]["all"]["real_ignored_ids"] == []
    text_rep = rep.format_report(summary)
    assert "Private (aggregates only; ids withheld)" in text_rep
    assert "priv-" not in text_rep


def test_report_sweep_tune_holdout_and_compound_handling() -> None:
    reg = runner.build_registry()
    cases = [
        # tune split: real at 0.25, unintended at 0.15 -> best zero-FP wake threshold on tune is 0.20 (NOT 0.30!)
        _make_case("t-r1", "real tune", expected_route="none", split="tune"),
        _make_case("t-u1", "unint tune", addressed=False, expected_route="unintentional", category="family_chatter", split="tune"),
        # holdout split: real at 0.18 (would be WRONGLY ignored at 0.20 -> proves holdout wasn't used to tune!)
        _make_case("h-r1", "real hold", expected_route="none", split="holdout"),
        _make_case("h-u1", "unint hold", addressed=False, expected_route="unintentional", category="family_chatter", split="holdout"),
        # compound real request: route call skipped in A/B
        _make_case("cmp-1", "turn off the kitchen light and then set a timer for five minutes", expected_route="none", split="holdout"),
    ]
    fake = FakeDecisionClient(addr_overrides={
        "real tune": 0.25, "unint tune": 0.15,
        "real hold": 0.18, "unint hold": 0.10,
        "turn off the kitchen light and then set a timer for five minutes": 0.90,
    })
    rows = [runner.run_case_arm(c, arm="A", client=fake, model="m1", registry=reg) for c in cases]
    cmp_row = next(r for r in rows if r["case_id"] == "cmp-1")
    assert cmp_row["is_compound"] is True and cmp_row["route_calls"] == 0

    summary = rep.summarize(rows)
    pub = summary["results"]["m1|A"]["public"]
    assert pub["tuned_thresholds"]["wake"] == 0.20
    assert pub["tune"]["all"]["real_ignored"] == 0
    assert pub["tune"]["all"]["unintended_caught"] == 1
    # On holdout at tuned threshold 0.20, h-r1 (p=0.18) IS wrongly ignored and listed by case ID.
    assert pub["holdout_tuned"]["all"]["real_ignored"] == 1
    assert pub["holdout_tuned"]["all"]["real_ignored_ids"] == ["h-r1"]
    assert pub["holdout_tuned"]["all"]["unintended_caught"] == 1
    # Route accuracy penalizes false ignore (h-r1 ignored => wrong route).
    assert pub["holdout_tuned"]["all"]["real_route_correct"] == 1
    assert pub["holdout_tuned"]["all"]["real_total"] == 2
    assert len(pub["sweep"]) == len(rep.DEFAULT_SWEEP)


def test_c3_is_told_the_source_and_previous_reply_and_c_is_not() -> None:
    reg = runner.build_registry()
    case = _make_case("c3", "yes please", source="followup", previous_reply="Shall I set it?")
    plain, told = FakeDecisionClient(), FakeDecisionClient()
    runner.run_case_arm(case, arm="C", client=plain, model="m", registry=reg)
    runner.run_case_arm(case, arm="C3", client=told, model="m", registry=reg)
    assert set(plain.choose_calls[0]["state"]) == {"utterance"}
    assert told.choose_calls[0]["state"] == {"utterance": "yes please", "source": "followup", "previous_reply": "Shall I set it?"}


def test_private_cases_never_go_to_a_remote_address_labelled_local(tmp_path, capsys) -> None:
    private = tmp_path / "p.jsonl"
    private.write_text("")
    args = ["--private-cases", str(private), "--backend", "local", "--local-url", "https://models.example.com/v1",
            "--local-model", "m", "--out", str(tmp_path / "r.jsonl")]
    assert runner.main(args) == 2
    assert "Refusing" in capsys.readouterr().err


def test_a_local_model_is_reached_without_any_proxy(monkeypatch) -> None:
    seen: list[object] = []

    class _Opener:
        def open(self, req, timeout=0):
            raise OSError("stop here")

    def build(*handlers):
        seen.extend(handlers)
        return _Opener()

    monkeypatch.setenv("http_proxy", "http://proxy.example.com:3128")
    monkeypatch.setattr("urllib.request.build_opener", build)
    with pytest.raises(OSError):
        runner._open_direct(runner.urllib.request.Request("http://127.0.0.1:1/systemone"), timeout=1.0)
    assert [h.proxies for h in seen] == [{}]
