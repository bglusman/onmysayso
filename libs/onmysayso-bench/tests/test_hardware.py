from __future__ import annotations

import io
import json
import os
import wave
from pathlib import Path

import numpy as np
import pytest

from onmysayso_bench import hardware, local_bench, results
from onmysayso_router.route import RouteResult


def _fake_hw() -> dict:
    return {
        "chip": "Example Chip 16-core",
        "arch": "aarch64",
        "ram_gb": 128.0,
        "os": "Linux 6.11.0",
        "gpu": "NVIDIA Example GPU",
        "driver": "570.86.15",
        "power_mode": "power_limit=140.00 W",
    }


def test_hardware_info_omits_host_and_reads_linux_details(monkeypatch):
    monkeypatch.setattr(results.platform, "system", lambda: "Linux")
    monkeypatch.setattr(results.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(results.platform, "release", lambda: "6.11.0")
    monkeypatch.setattr(results, "_linux_info", lambda: ("ARM Neoverse + NVIDIA Example GPU", 128.0))
    monkeypatch.setattr(results.shutil, "which", lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)
    monkeypatch.setattr(
        results,
        "_run",
        lambda cmd: "NVIDIA Example GPU, 570.86.15, 140.00 W" if "nvidia-smi" in cmd[0] else "",
    )
    hw = results.hardware_info()
    assert "host" not in hw
    assert hw["arch"] == "aarch64"
    assert hw["gpu"] == "NVIDIA Example GPU"
    assert hw["driver"] == "570.86.15"
    assert hw["power_mode"] == "power_limit=140.00 W"
    assert hardware.find_private_leaks(hw) == []


def test_mac_details_parses_low_power_mode(monkeypatch):
    def fake_run(cmd):
        if cmd[0] == "sw_vers":
            return "15.2"
        if cmd[0] == "pmset":
            return "System-wide power settings:\n lowpowermode         1\n"
        return ""

    monkeypatch.setattr(results, "_run", fake_run)
    monkeypatch.setattr(results.platform, "machine", lambda: "arm64")
    d = results._mac_details()
    assert d["gpu"] == "Apple Silicon"
    assert d["driver"] == "macOS 15.2"
    assert d["power_mode"] == "low_power"


def test_read_peak_memory_and_write_run(tmp_path: Path):
    mem = results.read_peak_memory_gb()
    assert mem is not None and mem > 0.0
    out = results.write_run(tmp_path / "nested" / "run.json", {"schema_version": 1, "ok": True})
    assert json.loads(out.read_text()) == {"schema_version": 1, "ok": True}


def test_find_private_leaks_catches_every_kind_and_allows_safe_versions():
    assert hardware.find_private_leaks({
        "model": "Qwen3.5-0.8B-Q8_0",
        "server_version": "b13559",
        "semver": "1.2.3",
        "note": hardware.PRIVACY_NOTICE,
    }) == []

    bad = {
        "host": "my-mac",
        "a": "http://192.0.2.10:18090/v1",
        "b": "person@example.org",
        "c": "10.20.30.40",
        "d": "/Users/somebody/clips",
        "e": "~/onmysayso-data/vendor",
        "f": r"C:\Users\somebody\file.txt",
        "g": "studio-box.local",
        "h": f"owned by {os.uname().nodename}",
    }
    leaks = set(hardware.find_private_leaks(bad))
    assert "host:forbidden_key" in leaks
    assert "a:url" in leaks and "a:ipv4" in leaks
    assert "b:email" in leaks
    assert "c:ipv4" in leaks
    assert "d:path" in leaks
    assert "e:path" in leaks
    assert "f:path" in leaks
    assert "g:hostname" in leaks
    if len(os.uname().nodename) >= 3:
        assert "h:identity" in leaks

    with pytest.raises(ValueError, match="privacy check failed"):
        hardware.assert_privacy_safe({"note": "secret-node-99"}, extra_banned=["secret-node-99"])


def test_scrub_text_redacts_secrets_from_error_reasons():
    raw = "failed contacting http://198.51.100.5:18090/v1 peer 203.0.113.9 at /Users/someone/model.gguf on box.ts.net"
    scrubbed = hardware._scrub_text(raw, extra_banned=["box.ts.net"])
    assert "198.51.100.5" not in scrubbed
    assert "203.0.113.9" not in scrubbed
    assert "/Users/" not in scrubbed
    assert "box.ts.net" not in scrubbed
    assert hardware.find_private_leaks({"reason": scrubbed}) == []


def test_all_stages_skipped_are_explicit_with_reasons_and_privacy_safe(tmp_path: Path):
    out = tmp_path / "run.json"
    md_out = tmp_path / "run.md"
    rc = hardware.main(["--out", str(out), "--markdown-out", str(md_out), "--label", "unit-test-box"])
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["schema_version"] == hardware.SCHEMA_VERSION
    assert data["suite_version"] == hardware.SUITE_VERSION
    assert data["privacy_notice"] == hardware.PRIVACY_NOTICE
    assert set(data["stages"]) == set(hardware.STAGES)
    for name in hardware.STAGES:
        st = data["stages"][name]
        assert st["status"] == "skipped"
        assert isinstance(st["reason"], str) and st["reason"]
    assert "host" not in data["hardware"]
    assert hardware.find_private_leaks(data, extra_banned=[str(tmp_path)]) == []
    md = md_out.read_text()
    assert hardware.PRIVACY_NOTICE in md
    for name in hardware.STAGES:
        assert f"`{name}`" in md

    sub_out = tmp_path / "subset.json"
    assert hardware.main(["--out", str(sub_out), "--stages", "chat"]) == 0
    sub_data = json.loads(sub_out.read_text())
    assert set(sub_data["stages"]) == set(hardware.STAGES)
    assert sub_data["stages"]["chat"]["reason"] == "no --chat-url provided"
    assert sub_data["stages"]["tts"]["reason"] == "not selected"


def test_chat_stage_records_metrics_and_scrubs_errors():
    seen = {}

    def fake_run(base, model, reasoning, cap, hdrs, style, convos):
        seen["model"] = model
        seen["turns"] = sum(len(c) for c in convos.values())
        return {
            "turns": seen["turns"],
            "ttft_ms_p50": 42.5,
            "ttft_ms_p95": 88.1,
            "decode_tps_p50": 61.3,
            "tokens_p50": 24.0,
            "correct_rate": 0.933,
            "correct_ci95": [0.7, 0.99],
            "arg_acc_mean": 0.95,
            "wrong_calls": 0,
            "missed": 1,
            "invalid_json_calls": 0,
            "over_cap": 0,
            "errors": 0,
        }

    def fake_probe(base, model, reasoning, hdrs, style, runs):
        return {"reply_total_ms": 510.0, "reply_total_ms_p95": 540.0, "reply_runs": runs}

    st = hardware.run_chat_stage(
        base_url="http://198.51.100.7:18090/v1",
        model="Qwen3.5-0.8B-Q8_0",
        quant="Q8_0",
        server="llama-server",
        server_version="b13559",
        cases="base",
        reply_runs=3,
        mem_gb=1.8,
        runner=fake_run,
        probe=fake_probe,
        model_info_fn=lambda *_a: {"model_id": "Qwen3.5-0.8B-Q8_0"},
    )
    assert st["status"] == "ok"
    assert st["case_set_version"] == "chat-base-v1"
    assert st["model"] == {
        "name": "Qwen3.5-0.8B-Q8_0",
        "file_or_quant": "Q8_0",
        "server": "llama-server",
        "server_version": "b13559",
    }
    assert st["latency"] == {"p50_ms": 42.5, "p95_ms": 88.1, "unit": "ms"}
    assert st["throughput"] == {"value": 61.3, "unit": "tok/s"}
    assert st["peak_memory_gb"] == 1.8
    assert st["quality"]["score"] == 0.933
    assert seen["turns"] == 15
    assert hardware.find_private_leaks(st, extra_banned=["198.51.100.7"]) == []

    def boom(*_a):
        raise RuntimeError("cannot reach http://198.51.100.7:18090/v1")

    bad = hardware.run_chat_stage(base_url="http://198.51.100.7:18090/v1", model="m", runner=boom, model_info_fn=lambda *_a: {})
    assert bad["status"] == "skipped"
    assert "198.51.100.7" not in bad["reason"]


def test_decision_stage_rejects_hosted_and_scores_local_fake():
    for hosted in ("jev_raw", "decisions_openai_raw", "go=jev-1.14:head", "struct=openai:gpt"):
        st = hardware.run_decision_stage(backend=hosted)
        assert st["status"] == "skipped"
        assert "hosted" in st["reason"]

    rows = [
        {"split": "dev", "text": "set a timer for 5 minutes", "kind": "skill", "skill": "timer", "params": {"duration": "5m"}},
        {"split": "test", "text": "set a timer for ten minutes", "kind": "skill", "skill": "timer", "params": {"duration": "10m"}},
        {"split": "test", "text": "what is the capital of Peru", "kind": "open", "skill": None, "params": {}},
        {"split": "test", "text": "turn it on", "kind": "ambiguous", "skill": None, "params": {}},
    ]

    class FakeRouter:
        name = "fake-local-router"

        def __init__(self):
            self.fit_texts = []

        def fit(self, texts, labels):
            self.fit_texts = list(texts)

        def route(self, text: str) -> RouteResult:
            if "timer" in text:
                return RouteResult("timer", {"timer": 0.95}, {"duration": "10m"}, False, 12.0)
            if "turn it on" in text:
                return RouteResult(None, {"timer": 0.4}, {}, True, 15.0)
            return RouteResult(None, {"timer": 0.05}, {}, False, 18.0)

    fr = FakeRouter()
    st = hardware.run_decision_stage(
        backend="small_llm_oai=fake",
        decision_url="http://127.0.0.1:18090/v1",
        quant="Q4_K_M",
        server="llama-server",
        router_factory=lambda: fr,
        rows_loader=lambda: rows,
    )
    assert fr.fit_texts == ["set a timer for 5 minutes"]
    assert st["status"] == "ok"
    assert st["case_set_version"] == "decision-intents-v1"
    assert st["quality"]["metric"] == "skill_acc"
    assert st["quality"]["score"] == 1.0
    assert st["latency"]["p50_ms"] == 15.0
    assert st["latency"]["p95_ms"] == 17.7
    assert st["throughput"]["unit"] == "req/s"
    assert hardware.find_private_leaks(st, extra_banned=["127.0.0.1"]) == []


def _write_wav(path: Path, pcm: bytes, sr: int = 16000) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)


def test_stt_stage_synthetic_and_manifest_wer_without_path_leaks(tmp_path: Path):
    syn1 = hardware.generate_synthetic_speech(1.0, 42)
    syn2 = hardware.generate_synthetic_speech(1.0, 42)
    syn3 = hardware.generate_synthetic_speech(1.0, 43)
    assert np.array_equal(syn1, syn2)
    assert not np.array_equal(syn1, syn3)

    st_syn = hardware.run_stt_stage(
        model="tiny.en",
        transcribe_fn=lambda pcm, sr: ("ok" if len(pcm) > sr else "short", 100.0 + len(pcm) / 1000.0),
    )
    assert st_syn["status"] == "ok"
    assert st_syn["case_set_version"] == "stt-synthetic-v1"
    assert st_syn["quality"]["metric"] == "synthetic_probe_ok"
    assert st_syn["quality"]["score"] == 1.0
    assert st_syn["throughput"]["unit"] == "xRT"

    cdir = tmp_path / "public_clips"
    cdir.mkdir()
    syn_b = hardware.generate_synthetic_speech(1.5, 43)
    _write_wav(cdir / "clip_a.wav", hardware._float_to_pcm16(syn1))
    _write_wav(cdir / "clip_b.wav", hardware._float_to_pcm16(syn_b))
    (cdir / "manifest.jsonl").write_text(
        json.dumps({"wav": "clip_a.wav", "text": "set a timer"}) + "\n"
        + json.dumps({"wav": "clip_b.wav", "text": "turn on light"}) + "\n"
    )
    expected_map = {
        len(hardware._float_to_pcm16(syn1)): "set a timer",
        len(hardware._float_to_pcm16(syn_b)): "turn off light",
    }
    st_dir = hardware.run_stt_stage(
        cases_dir=cdir,
        model="tiny.en",
        transcribe_fn=lambda pcm, sr: (expected_map[len(pcm)], 50.0),
    )
    assert st_dir["status"] == "ok"
    assert st_dir["case_set_version"] == "stt-dir-v1"
    assert st_dir["quality"]["wer"] == pytest.approx((0.0 + 1 / 3) / 2, abs=1e-3)
    assert st_dir["quality"]["exact_match_rate"] == 0.5
    blob = json.dumps(st_dir)
    assert "clip_a" not in blob and "public_clips" not in blob
    assert hardware.find_private_leaks(st_dir, extra_banned=[str(cdir)]) == []

    # Path traversal in manifest must be rejected.
    secret = tmp_path / "secret.wav"
    _write_wav(secret, hardware._float_to_pcm16(syn1))
    (cdir / "manifest.jsonl").write_text(json.dumps({"wav": "../secret.wav", "text": "x"}) + "\n")
    st_bad = hardware.run_stt_stage(cases_dir=cdir, model="tiny.en", transcribe_fn=lambda pcm, sr: ("x", 10.0))
    assert st_bad["status"] == "skipped"
    assert "secret.wav" not in st_bad["reason"]


def test_tts_stage_detects_good_clipping_and_silent_audio():
    def fake_synth(text: str):
        sr = 16000
        if "timer" in text:
            # Silent -> fails signal_ok
            pcm = np.zeros(sr // 2, dtype="<i2").tobytes()
        elif "shopping" in text:
            # Clipped -> fails no_clip and signal_ok
            pcm = np.full(sr // 2, 32767, dtype="<i2").tobytes()
        else:
            wave_f32 = hardware.generate_synthetic_speech(0.8, 7)
            pcm = hardware._float_to_pcm16(wave_f32)
        return pcm, sr, 2, 1, 25.0, 100.0 + len(text)

    st = hardware.run_tts_stage(voice="en_US-lessac-low", synthesize_fn=fake_synth)
    assert st["status"] == "ok"
    assert st["case_set_version"] == "tts-phrases-v1"
    assert st["quality"]["non_empty_rate"] == 1.0
    assert st["quality"]["no_clip_rate"] == pytest.approx(5 / 6, abs=1e-3)
    assert st["quality"]["score"] == pytest.approx(4 / 6, abs=1e-3)
    assert st["extra"]["ttfa_ms_p50"] == 25.0


def test_speaker_stage_measures_separation_and_detects_nonfinite():
    def fake_embed(wave_f32: np.ndarray) -> np.ndarray:
        # Derive a deterministic spectral-band feature so distinct f0s separate cleanly.
        spec = np.abs(np.fft.rfft(wave_f32[:4096]))
        return np.array([float(spec[20:40].mean()), float(spec[40:60].mean()), float(spec[60:85].mean())])

    st = hardware.run_speaker_stage(model="campplus", embed_fn=fake_embed)
    assert st["status"] == "ok"
    assert st["case_set_version"] == "speaker-synthetic-v1"
    assert st["quality"]["score"] == 1.0
    assert st["quality"]["dim"] == 3
    assert st["quality"]["same_minus_diff_cosine"] > 0.2

    def nan_embed(_w: np.ndarray) -> np.ndarray:
        return np.array([float("nan"), 1.0])

    st_nan = hardware.run_speaker_stage(model="campplus", embed_fn=nan_embed)
    assert st_nan["status"] == "ok"
    assert st_nan["quality"]["score"] == 0.0
    assert st_nan["quality"]["dim"] is None


def test_wyoming_wire_framing_roundtrip():
    sent = bytearray()

    class FakeSock:
        def sendall(self, data: bytes) -> None:
            sent.extend(data)

    local_bench._wyoming_write(FakeSock(), "audio-chunk", {"rate": 16000, "width": 2, "channels": 1}, b"\x01\x02\x03\x04")  # type: ignore[arg-type]
    ev_type, data, payload = local_bench._wyoming_read(io.BytesIO(bytes(sent)))
    assert ev_type == "audio-chunk"
    assert data == {"rate": 16000, "width": 2, "channels": 1}
    assert payload == b"\x01\x02\x03\x04"

    with pytest.raises(ValueError, match="maximum"):
        local_bench._wyoming_read(io.BytesIO(b'{"type":"audio-chunk","payload_length":999999999}\n'))


def test_compare_reports_table_and_refuses_version_mismatches(tmp_path: Path, capsys):
    r1 = hardware.build_report(
        {
            "chat": hardware._ok(
                case_set_version="chat-base-v1", seed=42, n=15, model_name="m1", file_or_quant="Q8_0",
                server="llama-server", server_version="b13559", p50_ms=30.0, p95_ms=55.0,
                throughput_value=45.0, throughput_unit="tok/s", peak_memory_gb=2.0,
                quality={"metric": "correct_rate", "score": 0.9},
            ),
        },
        label="mac",
        hardware=_fake_hw(),
    )
    r2 = hardware.build_report(
        {
            "chat": hardware._ok(
                case_set_version="chat-base-v1", seed=42, n=15, model_name="m1", file_or_quant="Q8_0",
                server="llama-server", server_version="b13559", p50_ms=12.0, p95_ms=20.0,
                throughput_value=110.0, throughput_unit="tok/s", peak_memory_gb=2.1,
                quality={"metric": "correct_rate", "score": 0.93},
            ),
        },
        label="dgx",
        hardware=_fake_hw(),
    )
    table = hardware.compare_reports([r1, r2])
    assert "| `chat` | mac" in table
    assert "| `chat` | dgx" in table
    assert "45 tok/s" in table and "110 tok/s" in table

    r_bad_suite = {**r2, "suite_version": "hw-bench-v99"}
    with pytest.raises(ValueError, match="suite_version"):
        hardware.compare_reports([r1, r_bad_suite])

    r_bad_case = {
        **r2,
        "stages": {**r2["stages"], "chat": {**r2["stages"]["chat"], "case_set_version": "chat-extended-v1"}},
    }
    p1 = tmp_path / "a.json"
    p2 = tmp_path / "b.json"
    p1.write_text(json.dumps(r1))
    p2.write_text(json.dumps(r_bad_case))
    assert hardware.main(["--compare", str(p1), str(p2)]) == 2
    assert "case_set_version" in capsys.readouterr().err

    p2.write_text(json.dumps(r2))
    assert hardware.main(["--compare", str(p1), str(p2)]) == 0
    assert "Hardware comparison" in capsys.readouterr().out
