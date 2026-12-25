import json
import pathlib

from onmysayso_bench import results


def _lines(tmp_path, spike):
    return (tmp_path / f"{spike}.jsonl").read_text().splitlines()


def test_record_appends_jsonl(tmp_path, monkeypatch):
    monkeypatch.setenv("HA_RESULTS_DIR", str(tmp_path))
    results.record("s1", "b", {"x": 1})
    results.record("s1", "b", {"x": 2})
    lines = _lines(tmp_path, "s1")
    assert len(lines) == 2
    assert all(json.loads(line)["status"] == "ok" for line in lines)


def test_record_stamps_machine(tmp_path, monkeypatch):
    monkeypatch.setenv("HA_RESULTS_DIR", str(tmp_path))
    rec = results.record("s2", "b", {})
    m = rec["machine"]
    assert m["host"] and m["chip"]
    assert m["ram_gb"] > 0
    assert set(rec) == {"ts", "spike", "backend", "status", "metrics", "notes", "license", "machine"}


def test_record_blocked(tmp_path, monkeypatch):
    monkeypatch.setenv("HA_RESULTS_DIR", str(tmp_path))
    rec = results.record_blocked("s3", "b", "no weights")
    assert rec["status"] == "blocked"
    assert rec["notes"] == "no weights"
    assert json.loads(_lines(tmp_path, "s3")[0])["notes"] == "no weights"


def test_record_tolerates_non_json_metrics(tmp_path, monkeypatch):
    monkeypatch.setenv("HA_RESULTS_DIR", str(tmp_path))
    results.record("s4", "b", {"p": pathlib.Path("x")})
    assert json.loads(_lines(tmp_path, "s4")[0])["metrics"]["p"] == "x"


def test_record_machine_override_for_remote_inference(tmp_path, monkeypatch):
    monkeypatch.setenv("HA_RESULTS_DIR", str(tmp_path))
    gpu = {"host": "gpu-vm", "chip": "NVIDIA GeForce RTX 5060 Ti", "ram_gb": 16.0, "os": "Linux"}
    rec = results.record("s5", "b", {}, machine=gpu)
    assert rec["machine"] == gpu
    assert json.loads(_lines(tmp_path, "s5")[0])["machine"]["chip"] == "NVIDIA GeForce RTX 5060 Ti"
