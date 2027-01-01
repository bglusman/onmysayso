from __future__ import annotations

import json
import os
import re
import wave
from pathlib import Path

import numpy as np
import pytest

from onmysayso_bench import hardware, local_bench, results
from onmysayso_router.intents import score as intents_score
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


def _write_wav(path: Path, pcm: bytes, sr: int = 16000) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)


def _name_the_machine(monkeypatch, nodename: str) -> None:
    """A whole ``os.uname`` result: ``platform`` unpacks it when its cache is cold."""
    real = os.uname()
    fake = os.uname_result((real.sysname, nodename, real.release, real.version, real.machine))
    monkeypatch.setattr(hardware.os, "uname", lambda: fake)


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


def test_linux_cpu_name_without_model_name(monkeypatch):
    orig_read_text = Path.read_text

    def make_reader(mapping: dict[str, str]):
        def fake_read(self: Path, *args, **kwargs):
            key = str(self)
            if key in mapping:
                return mapping[key]
            if key in ("/proc/cpuinfo", "/proc/device-tree/model"):
                raise OSError("missing")
            return orig_read_text(self, *args, **kwargs)
        return fake_read

    # 1. /proc/cpuinfo has Hardware line instead of model name
    monkeypatch.setattr(Path, "read_text", make_reader({
        "/proc/cpuinfo": "processor\t: 0\nBogoMIPS\t: 48.00\nHardware\t: ARM Grace\n",
    }))
    monkeypatch.setattr(results.shutil, "which", lambda _n: None)
    assert results._linux_cpu_name() == "ARM Grace"

    # 2. /proc/cpuinfo has neither model name nor Hardware -> /proc/device-tree/model
    monkeypatch.setattr(Path, "read_text", make_reader({
        "/proc/cpuinfo": "processor\t: 0\nCPU implementer\t: 0x41\nCPU part\t: 0xd4f\n",
        "/proc/device-tree/model": "NVIDIA DGX Spark\x00\n",
    }))
    assert results._linux_cpu_name() == "NVIDIA DGX Spark"

    # 3. Fallback to lscpu Model name
    monkeypatch.setattr(Path, "read_text", make_reader({
        "/proc/cpuinfo": "processor\t: 0\nCPU part\t: 0xd4f\n",
    }))
    monkeypatch.setattr(results.shutil, "which", lambda n: "/usr/bin/lscpu" if n == "lscpu" else None)
    monkeypatch.setattr(results, "_run", lambda cmd: "Architecture: aarch64\nModel name: Neoverse-V2\n" if cmd == ["lscpu"] else "")
    assert results._linux_cpu_name() == "Neoverse-V2"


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


def test_read_peak_memory_and_write_run_rejects_nan(tmp_path: Path):
    mem = results.read_peak_memory_gb()
    assert mem is not None and mem > 0.0
    out = results.write_run(tmp_path / "nested" / "run.json", {"schema_version": 1, "ok": True})
    assert json.loads(out.read_text()) == {"schema_version": 1, "ok": True}
    with pytest.raises(ValueError):
        results.write_run(tmp_path / "bad.json", {"x": float("nan")})


def test_no_free_text_scrubber_and_allow_list_privacy():
    assert not hasattr(hardware, "_scrub_text")
    assert hardware.find_private_leaks({
        "model": "Qwen3.5-0.8B-Q8_0",
        "server_version": "v1.2.3",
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
    node = os.uname().nodename.strip()
    if len(node) >= 3 and node.lower() not in hardware.HARDWARE_WORDS:
        assert "h:identity" in leaks

    with pytest.raises(ValueError, match="privacy check failed"):
        hardware.assert_privacy_safe({"note": "secret-node-99"}, extra_banned=["secret-node-99"])


def test_identity_check_ignores_hardware_words_and_hardware_block(monkeypatch):
    _name_the_machine(monkeypatch, "spark")
    monkeypatch.setenv("USER", "apple")
    monkeypatch.setenv("LOGNAME", "linux")
    monkeypatch.setattr(hardware.getpass, "getuser", lambda: "darwin")

    report = hardware.build_report(
        {},
        label="my-run",
        hardware={
            "chip": "Apple M4 Max NVIDIA DGX Spark Linux Darwin",
            "arch": "aarch64",
            "ram_gb": 128.0,
            "os": "Linux 6.11.0 (Darwin)",
            "gpu": "NVIDIA Spark GPU",
            "driver": "Apple 15.2",
            "power_mode": "normal",
        },
    )
    assert hardware.find_private_leaks(report) == []

    # Non-hardware username still fails caller label validation, NOT hardware block.
    monkeypatch.setenv("USER", "privateuser99")
    monkeypatch.setattr(hardware.getpass, "getuser", lambda: "privateuser99")
    with pytest.raises(ValueError, match="identity"):
        hardware.build_report({}, label="privateuser99", hardware={"chip": "privateuser99 chip", "arch": "arm64", "ram_gb": 8.0, "os": "Linux", "gpu": None, "driver": None, "power_mode": None})

    # Hardware block containing even that token does NOT trip full-report identity check.
    ok_report = hardware.build_report(
        {},
        label="clean-label",
        hardware={"chip": "privateuser99 chip", "arch": "arm64", "ram_gb": 8.0, "os": "Linux", "gpu": None, "driver": None, "power_mode": None},
    )
    assert hardware.find_private_leaks(ok_report) == []


def test_strict_caller_validation_refuses_before_benchmarking(monkeypatch, tmp_path: Path):
    called = False

    def fail_if_called(*_a, **_k):
        nonlocal called
        called = True
        raise AssertionError("benchmark should not have run")

    monkeypatch.setattr(hardware, "run_chat_stage", fail_if_called)

    for bad_args in (
        ["--label", "bad label with spaces"],
        ["--label", "host/sub"],
        ["--label", "a@b"],
        ["--label", "a" * 65],
        ["--label", ".."],
        ["--chat-server-version", "v1;rm -rf /"],
        ["--chat-server", "http://127.0.0.1:8080"],
        ["--chat-quant", "Q8 0"],
        ["--tts-voice", "../evil"],
        ["--stt-language", "en/US"],
    ):
        rc = hardware.main(["--out", str(tmp_path / "r.json"), *bad_args])
        assert rc == 2, bad_args
    assert not called


def test_model_name_strips_directories():
    assert hardware._sanitize_model_name("/Users/someone/models/Qwen3.5-0.8B-Q8_0.gguf") == "Qwen3.5-0.8B-Q8_0.gguf"
    assert hardware._sanitize_model_name("ggml-org/Qwen3.5-0.8B-GGUF") == "Qwen3.5-0.8B-GGUF"
    assert hardware._sanitize_model_name(r"C:\models\llama3.2:3b.gguf") == "llama3.2:3b.gguf"
    with pytest.raises(ValueError):
        hardware._sanitize_model_name("/dir/bad model name.gguf")


def test_all_stages_skipped_are_explicit_with_fixed_codes(tmp_path: Path):
    out = tmp_path / "run.json"
    md_out = tmp_path / "run.md"
    rc = hardware.main(["--out", str(out), "--markdown-out", str(md_out), "--label", "unit-test-box"])
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["schema_version"] == hardware.SCHEMA_VERSION
    # Suite version check still matches v2 (test fixture previously wrote hw-bench-v1 in comment).
    assert hardware.SUITE_VERSION == "hw-bench-v2"
    assert hardware.SPEAKER_MODELS == hardware.speaker_embedders.MODELS
    assert data["privacy_notice"] == hardware.PRIVACY_NOTICE
    assert set(data["stages"]) == set(hardware.STAGES)
    for name in hardware.STAGES:
        st = data["stages"][name]
        assert st["status"] == "skipped"
        assert isinstance(st["reason"], str) and st["reason"]
        assert st["peak_memory_gb"] is None
    assert "host" not in data["hardware"]
    assert hardware.find_private_leaks(data, extra_banned=[str(tmp_path)]) == []
    md = md_out.read_text()
    assert hardware.PRIVACY_NOTICE in md
    assert "Peak mem" not in md
    assert "Server mem" not in md
    assert "| Errors |" in md
    for name in hardware.STAGES:
        assert f"`{name}`" in md

    sub_out = tmp_path / "subset.json"
    assert hardware.main(["--out", str(sub_out), "--stages", "chat"]) == 0
    sub_data = json.loads(sub_out.read_text())
    assert sub_data["stages"]["chat"]["reason"] == "no_chat_url"
    assert sub_data["stages"]["tts"]["reason"] == "not_selected"


def test_chat_stage_warmup_server_header_drop_mem_typed_and_errors():
    calls: list[str] = []

    def fake_warmup():
        calls.append("warmup")
        raise RuntimeError("transient warmup hiccup")

    def fake_run(base, model, reasoning, cap, hdrs, style, convos):
        calls.append(f"run:{model}")
        return {
            "turns": sum(len(c) for c in convos.values()),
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
        calls.append("probe")
        return {"reply_total_ms": 510.0, "reply_total_ms_p95": 540.0, "reply_runs": runs}

    # Server header containing URL/spaces is dropped without losing finished run; model path stripped.
    st = hardware.run_chat_stage(
        base_url="http://198.51.100.7:18090/v1",
        model="/Users/somebody/models/Qwen3.5-0.8B-Q8_0.gguf",
        quant="Q8_0",
        server_version="v1.0",
        cases="base",
        reply_runs=3,
        mem_gb=1.8,
        runner=fake_run,
        probe=fake_probe,
        warmup_fn=fake_warmup,
        model_info_fn=lambda *_a: {"server_header": "bad http://198.51.100.7/srv"},
    )
    assert calls == ["warmup", "run:Qwen3.5-0.8B-Q8_0.gguf", "probe"]
    assert st["status"] == "ok"
    assert st["model"]["name"] == "Qwen3.5-0.8B-Q8_0.gguf"
    assert st["model"]["server"] is None
    # base has 15 turns (< 20) -> p95 must be omitted
    assert st["latency"]["p95_ms"] is None
    assert st["extra"]["reply_total_ms_p95"] is None
    assert st["peak_memory_gb"] == 1.8
    assert st["extra"]["memory_note"] == "caller-typed"
    assert st["case_hash"]
    md = hardware.render_markdown(hardware.build_report({"chat": st}, hardware=_fake_hw()))
    assert "Server mem (GB, typed)" in md

    # Low tokens_p50 suppresses decode_tps.
    def short_run(*_a):
        return {
            "turns": 20, "ttft_ms_p50": 10.0, "ttft_ms_p95": 25.0,
            "decode_tps_p50": 9999.0, "tokens_p50": 7.0,
            "correct_rate": 1.0, "errors": 0,
        }

    st_short = hardware.run_chat_stage(
        base_url="http://127.0.0.1:18090/v1", model="m",
        runner=short_run, probe=fake_probe, warmup_fn=lambda: None, model_info_fn=lambda *_a: {},
    )
    assert st_short["throughput"]["value"] is None
    assert st_short["latency"]["p95_ms"] == 25.0

    # Runner crash emits fixed reason code + class name ONLY, never message.
    def boom(*_a):
        raise RuntimeError("secret-token-xyz http://198.51.100.7:18090/v1 /Users/alice")

    bad = hardware.run_chat_stage(
        base_url="http://198.51.100.7:18090/v1", model="m",
        runner=boom, warmup_fn=lambda: None, model_info_fn=lambda *_a: {},
    )
    assert bad["status"] == "failed"
    assert bad["reason"] == "chat_failed:RuntimeError"
    assert "secret-token-xyz" not in json.dumps(bad)

    # Probe failure after finished run does NOT lose turn results; marks partial.
    def probe_boom(*_a):
        raise RuntimeError("probe secret path /Users/bob")

    part = hardware.run_chat_stage(
        base_url="http://127.0.0.1:18090/v1", model="m",
        runner=short_run, probe=probe_boom, warmup_fn=lambda: None, model_info_fn=lambda *_a: {},
    )
    assert part["status"] == "partial"
    assert part["n"] == 20
    assert part["quality"]["errors"] == 1
    assert part["extra"]["probe_failed"] == "probe_failed:RuntimeError"
    assert "probe secret" not in json.dumps(part)


def test_decision_stage_rejects_hosted_warmup_p95_and_empty_ambiguity():
    for hosted in ("jev_raw", "decisions_openai_raw", "go=jev-1.14:head", "struct=openai:gpt"):
        st = hardware.run_decision_stage(backend=hosted)
        assert st["status"] == "skipped"
        assert st["reason"] == "hosted_backend_excluded"

    # Empty ambiguity set must not write NaN.
    no_amb = [
        {"split": "test", "text": "set timer", "kind": "skill", "skill": "timer", "params": {}},
    ]
    preds = [RouteResult("timer", {"timer": 0.9}, {}, False, 10.0)]
    sc = intents_score(no_amb, preds)
    assert sc["ambiguity_detection"] is None
    assert sc["ffp_ambiguous"] is None
    assert sc["ffp_open"] is None
    assert json.dumps(sc, allow_nan=False)

    # 19 samples -> p95 None; 20 samples -> p95 present. Warm-up call is NOT counted.
    for count, expect_p95 in ((19, False), (20, True)):
        rows = [
            {"split": "dev", "text": "dev timer", "kind": "skill", "skill": "timer", "params": {}},
            *[
                {"split": "test", "text": f"set timer {i}", "kind": "skill", "skill": "timer", "params": {}}
                for i in range(count)
            ],
        ]
        seen = 0

        class FakeRouter:
            name = "fake-router"

            def fit(self, texts, labels):
                pass

            def route(self, text: str) -> RouteResult:
                nonlocal seen
                seen += 1
                if seen == 1:
                    return RouteResult(None, {}, {}, False, 99999.0)  # warm-up outlier
                return RouteResult("timer", {"timer": 0.95}, {}, False, 10.0 + seen)

        st = hardware.run_decision_stage(
            backend="small_llm_oai=fake",
            decision_url="http://127.0.0.1:18090/v1",
            router_factory=FakeRouter,
            rows_loader=lambda rows=rows: rows,
        )
        assert seen == count + 1
        assert st["status"] == "ok"
        assert st["n"] == count
        assert st["peak_memory_gb"] is None
        assert st["quality"]["ambiguity_detection"] is None
        assert st["latency"]["p50_ms"] < 1000.0
        assert (st["latency"]["p95_ms"] is not None) is expect_p95
        json.dumps(st, allow_nan=False)


def test_stt_stage_timing_probe_only_warmup_partial_failed_and_unicode_wer(tmp_path: Path):
    # Unicode & accented WER checks.
    assert hardware.word_error_rate("Café résumé", "café résumé") == 0.0
    assert hardware.word_error_rate("cafe\u0301", "caf\u00e9") == 0.0
    assert hardware.word_error_rate("Café", "Cafe") == 1.0
    assert hardware.word_error_rate("Привет мир", "Привет дом") == 0.5
    assert hardware.word_error_rate("Привет мир", "wrong words") == 1.0
    assert hardware.word_error_rate("こんにちは 世界", "こんにちは 世界") == 0.0
    assert hardware.word_error_rate("مرحبا بالعالم", "مرحبا") == 0.5

    # Synthetic STT: timing probe only (no quality score), warm-up uncounted.
    seen = 0

    def fake_syn(pcm: bytes, sr: int) -> tuple[str, float]:
        nonlocal seen
        seen += 1
        if seen == 1:
            raise RuntimeError("warmup fail")
        return "ignored", 50.0

    st_syn = hardware.run_stt_stage(model="tiny.en", transcribe_fn=fake_syn)
    assert seen == 5  # 1 warmup + 4 clips
    assert st_syn["status"] == "ok"
    assert st_syn["quality"]["metric"] == "timing_probe_only"
    assert st_syn["quality"]["score"] is None
    md = hardware.render_markdown(hardware.build_report({"stt": st_syn}, hardware=_fake_hw()))
    assert "synthetic_probe_ok" not in md

    # Partial errors -> status "partial".
    idx = 0

    def partial_fn(pcm: bytes, sr: int) -> tuple[str, float]:
        nonlocal idx
        idx += 1
        if idx == 3:
            raise RuntimeError("boom /Users/secret")
        return "ok", 25.0

    st_part = hardware.run_stt_stage(model="tiny.en", transcribe_fn=partial_fn)
    assert st_part["status"] == "partial"
    assert st_part["quality"]["errors"] == 1
    assert "secret" not in json.dumps(st_part)

    # All calls fail -> status "failed" (not "skipped").
    def all_fail(pcm: bytes, sr: int) -> tuple[str, float]:
        raise RuntimeError("dead")

    st_fail = hardware.run_stt_stage(model="tiny.en", transcribe_fn=all_fail)
    assert st_fail["status"] == "failed"
    assert st_fail["reason"] == "all_calls_failed"
    assert st_fail["quality"]["errors"] == 4

    # Manifest WER & no path leak & case_hash independent of filename.
    syn1 = hardware.generate_synthetic_speech(1.0, 42)
    syn2 = hardware.generate_synthetic_speech(1.5, 43)
    cdir1 = tmp_path / "dir_one"
    cdir2 = tmp_path / "dir_two"
    cdir1.mkdir()
    cdir2.mkdir()
    _write_wav(cdir1 / "alpha.wav", hardware._float_to_pcm16(syn1))
    _write_wav(cdir1 / "beta.wav", hardware._float_to_pcm16(syn2))
    (cdir1 / "manifest.jsonl").write_text(
        json.dumps({"wav": "alpha.wav", "text": "café au lait"}) + "\n"
        + json.dumps({"wav": "beta.wav", "text": "привет мир"}) + "\n"
    )
    _write_wav(cdir2 / "renamed1.wav", hardware._float_to_pcm16(syn1))
    _write_wav(cdir2 / "renamed2.wav", hardware._float_to_pcm16(syn2))
    (cdir2 / "manifest.jsonl").write_text(
        json.dumps({"wav": "renamed1.wav", "text": "café au lait"}) + "\n"
        + json.dumps({"wav": "renamed2.wav", "text": "привет мир"}) + "\n"
    )
    expected = {len(hardware._float_to_pcm16(syn1)): "café au lait", len(hardware._float_to_pcm16(syn2)): "привет дом"}
    st1 = hardware.run_stt_stage(cases_dir=cdir1, model="tiny.en", transcribe_fn=lambda p, _sr: (expected[len(p)], 20.0))
    st2 = hardware.run_stt_stage(cases_dir=cdir2, model="tiny.en", transcribe_fn=lambda p, _sr: (expected[len(p)], 20.0))
    assert st1["case_hash"] == st2["case_hash"]
    assert st1["quality"]["wer"] == pytest.approx(0.25, abs=1e-3)
    assert "alpha" not in json.dumps(st1) and "dir_one" not in json.dumps(st1)


def test_tts_clipping_counts_runs_not_single_sample_normalization():
    sr = 16000
    base_wave = (hardware.generate_synthetic_speech(0.8, 7) * 20000.0).astype("<i2")

    # Single sample at full scale (Piper normalization) -> NOT clipping.
    single_peak = base_wave.copy()
    single_peak[100] = 32767
    assert hardware._has_clipping_run(single_peak.astype(np.float64)) is False

    # Two consecutive full-scale samples -> NOT clipping (below CLIP_RUN_MIN=3).
    two_peak = base_wave.copy()
    two_peak[100:102] = 32767
    assert hardware._has_clipping_run(two_peak.astype(np.float64)) is False

    # Three consecutive full-scale samples -> CLIPPING.
    three_peak = base_wave.copy()
    three_peak[100:103] = 32767
    assert hardware._has_clipping_run(three_peak.astype(np.float64)) is True

    # Negative run of 3 -> CLIPPING.
    neg_three = base_wave.copy()
    neg_three[100:103] = -32768
    assert hardware._has_clipping_run(neg_three.astype(np.float64)) is True

    seen = 0

    def fake_synth(text: str):
        nonlocal seen
        seen += 1
        if seen == 1:
            return b"", sr, 2, 1, 9999.0, 9999.0  # warm-up discarded
        if "timer" in text:
            return np.zeros(sr // 2, dtype="<i2").tobytes(), sr, 2, 1, 25.0, 100.0
        if "shopping" in text:
            return three_peak.tobytes(), sr, 2, 1, 25.0, 100.0
        if "weather" in text:
            return single_peak.tobytes(), sr, 2, 1, 25.0, 100.0
        return base_wave.tobytes(), sr, 2, 1, 25.0, 100.0

    st = hardware.run_tts_stage(voice="en_US-lessac-low", synthesize_fn=fake_synth)
    assert seen == len(hardware.TTS_PHRASES) + 1
    assert st["status"] == "ok"
    assert st["peak_memory_gb"] is None
    assert st["quality"]["no_clip_rate"] == pytest.approx(5 / 6, abs=1e-3)
    assert st["quality"]["score"] == pytest.approx(4 / 6, abs=1e-3)
    assert st["latency"]["p95_ms"] is None
    assert st["extra"]["ttfa_ms_p95"] is None


def test_speaker_stage_corrupt_model_and_warmup_and_nonfinite(monkeypatch):
    class FakeOnnxFail(Exception):
        pass

    def corrupt_loader(_model, _threads):
        raise FakeOnnxFail("Invalid model at /Users/private/secret.onnx")

    monkeypatch.setattr(hardware, "_load_speaker_embedder", corrupt_loader)
    st_corrupt = hardware.run_speaker_stage(model="campplus")
    assert st_corrupt["status"] == "skipped"
    assert st_corrupt["reason"] == "speaker_load_failed:FakeOnnxFail"
    assert "secret.onnx" not in json.dumps(st_corrupt)

    seen = 0

    def fake_embed(wave_f32: np.ndarray) -> np.ndarray:
        nonlocal seen
        seen += 1
        if seen == 1:
            raise RuntimeError("warmup error")
        spec = np.abs(np.fft.rfft(wave_f32[:4096]))
        return np.array([float(spec[20:40].mean()), float(spec[40:60].mean()), float(spec[60:85].mean())])

    st = hardware.run_speaker_stage(model="campplus", embed_fn=fake_embed)
    assert seen == 7  # 1 warmup + 6 probes
    assert st["status"] == "ok"
    assert st["peak_memory_gb"] is None
    assert st["quality"]["score"] == 1.0
    assert st["quality"]["same_minus_diff_cosine"] > 0.2


def test_main_no_crash_loses_finished_stages_and_out_md_guard(monkeypatch, tmp_path: Path):
    # --out ending in .md without --markdown-out is refused.
    assert hardware.main(["--out", str(tmp_path / "run.md")]) == 2
    assert not (tmp_path / "run.md").exists()

    # Identical --out and --markdown-out is refused.
    same = tmp_path / "same.json"
    assert hardware.main(["--out", str(same), "--markdown-out", str(same)]) == 2

    # Unset API key env var + corrupt speaker model must NOT crash or lose finished TTS stage.
    monkeypatch.delenv("MISSING_BENCH_KEY_XYZ", raising=False)
    monkeypatch.setattr(hardware, "_load_speaker_embedder", lambda *_a: (_ for _ in ()).throw(RuntimeError("corrupt /Users/x/m.onnx")))
    monkeypatch.setattr(
        hardware, "run_tts_stage",
        lambda **_k: hardware._ok(
            case_set_version="tts-phrases-v1", case_hash="abc", seed=42, n=6,
            model_name="voice", file_or_quant=None, server="wyoming", server_version=None,
            p50_ms=50.0, p95_ms=None, throughput_value=3.0, throughput_unit="xRT",
            peak_memory_gb=None, quality={"metric": "signal_ok_rate", "score": 1.0, "errors": 0},
        ),
    )
    out = tmp_path / "res.json"
    rc = hardware.main([
        "--out", str(out),
        "--chat-url", "http://127.0.0.1:18090/v1",
        "--chat-model", "m1",
        "--chat-api-key-env", "MISSING_BENCH_KEY_XYZ",
        "--speaker-model", "campplus",
    ])
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["stages"]["chat"]["status"] == "skipped"
    assert data["stages"]["chat"]["reason"] == "missing_api_key_env"
    assert data["stages"]["speaker_embedding"]["status"] == "skipped"
    assert data["stages"]["speaker_embedding"]["reason"] == "speaker_load_failed:RuntimeError"
    assert data["stages"]["tts"]["status"] == "ok"


def test_record_jsonl_is_privacy_safe_and_lists_all_statuses(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HA_RESULTS_DIR", str(tmp_path))
    _name_the_machine(monkeypatch, "spark")
    rc = hardware.main(["--label", "box-a", "--record-jsonl", "--stages", "chat"])
    assert rc == 0
    lines = (tmp_path / "hardware.jsonl").read_text().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert "host" not in row["machine"]
    assert row["backend"] == "box-a"
    assert set(row["metrics"]) >= {"schema_version", "suite_version", "seed", "stages_ok", "stages_partial", "stages_failed", "stages_skipped"}
    assert hardware.find_private_leaks(row) == []


def test_compare_reports_rules_side_by_side_and_pipe_escape(tmp_path: Path, capsys):
    def make_report(label: str, model: str, tps: float, *, case_hash: str = "h1", seed: int = 42,
                    limit: int | None = None, mem: float | None = None, chip: str = "Chip|One"):
        hw = {**_fake_hw(), "chip": chip}
        return hardware.build_report(
            {
                "chat": hardware._ok(
                    case_set_version="chat-base-v1", case_hash=case_hash, seed=seed, n=15,
                    model_name=model, file_or_quant="Q8_0", server="llama-server", server_version="v1",
                    p50_ms=30.0, p95_ms=None, throughput_value=tps, throughput_unit="tok/s",
                    peak_memory_gb=mem, quality={"metric": "correct_rate", "score": 0.9, "errors": 0},
                ),
                "decision": hardware._ok(
                    case_set_version="decision-intents-v1", case_hash="dh1", seed=seed, n=10,
                    model_name="router-a", file_or_quant=None, server=None, server_version=None,
                    p50_ms=5.0, p95_ms=None, throughput_value=100.0, throughput_unit="req/s",
                    peak_memory_gb=None, quality={"metric": "skill_acc", "score": 0.8, "errors": 0},
                    extra={"limit": limit},
                ),
            },
            seed=seed, label=label, hardware=hw,
        )

    r1 = make_report("mac", "model-alpha", 45.0)
    r2 = make_report("dgx", "model-beta", 110.0)
    table = hardware.compare_reports([r1, r2])
    # Model names side by side on the same line.
    model_lines = [ln for ln in table.splitlines() if ln.startswith("| `chat` | Model |")]
    assert len(model_lines) == 1
    assert "model-alpha" in model_lines[0] and "model-beta" in model_lines[0]
    assert "45 tok/s" in table and "110 tok/s" in table
    assert "Server mem" not in table

    # Pipe escaped when chip contains "|".
    md_esc = hardware.render_markdown(r1)
    assert r"Chip\|One" in md_esc

    # Fewer than two reports refused.
    with pytest.raises(ValueError, match="at least two"):
        hardware.compare_reports([r1])

    # Malformed inputs refused.
    for bad in ("not-a-dict", {}, {"schema_version": 1, "suite_version": "x", "stages": []}):
        with pytest.raises(ValueError, match="malformed"):
            hardware.compare_reports([r1, bad])  # type: ignore[list-item]

    # Different suite_version, seed, case_hash, missing case_hash, and decision limit refused.
    with pytest.raises(ValueError, match="suite_version"):
        hardware.compare_reports([r1, {**r2, "suite_version": "hw-bench-v99"}])
    with pytest.raises(ValueError, match="seed"):
        hardware.compare_reports([r1, make_report("dgx", "m2", 10.0, seed=99)])
    with pytest.raises(ValueError, match="case_hash"):
        hardware.compare_reports([r1, make_report("dgx", "m2", 10.0, case_hash="different")])
    with pytest.raises(ValueError, match="case_hash"):
        r_no_hash = json.loads(json.dumps(r2))
        r_no_hash["stages"]["chat"]["case_hash"] = None
        hardware.compare_reports([r1, r_no_hash])
    with pytest.raises(ValueError, match="limit"):
        hardware.compare_reports([r1, make_report("dgx", "m2", 10.0, limit=50)])

    # CLI checks.
    p1 = tmp_path / "a.json"
    p2 = tmp_path / "b.json"
    p1.write_text(json.dumps(r1))
    assert hardware.main(["--compare", str(p1)]) == 2
    p2.write_text("{not json")
    assert hardware.main(["--compare", str(p1), str(p2)]) == 2
    p2.write_text(json.dumps(r2))
    assert hardware.main(["--compare", str(p1), str(p2)]) == 0
    assert "Hardware comparison" in capsys.readouterr().out


def test_the_results_table_generator_works(tmp_path: Path):
    r_dir = tmp_path / "results"
    r_dir.mkdir()
    r = hardware.build_report(
        {
            "chat": hardware._ok(
                case_set_version="chat-base-v1", case_hash="h1", seed=42, n=15,
                model_name="m1", file_or_quant="Q8_0", server="llama-server", server_version="v1",
                p50_ms=30.0, p95_ms=None, throughput_value=45.0, throughput_unit="tok/s",
                peak_memory_gb=2.0, status="partial", reason="probe_failed:TimeoutError",
                quality={"metric": "correct_rate", "score": 0.9, "errors": 1},
            ),
        },
        label="box-one",
        hardware={**_fake_hw(), "chip": "A|B Chip"},
    )
    (r_dir / "box-one.json").write_text(json.dumps(r), encoding="utf-8")
    assert hardware.main(["--write-results-table", str(r_dir)]) == 0
    out_md = (r_dir / "README.md").read_text(encoding="utf-8")
    assert r"A\|B Chip" in out_md
    assert "Server mem (GB, typed)" in out_md
    assert "| partial |" in out_md
    assert "| 1 |" in out_md
    assert not re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", out_md)


def test_product_wyoming_clients_and_speaker_embedder_delegation(monkeypatch):
    from wyoming.asr import Transcript
    from wyoming.audio import AudioChunk, AudioStart, AudioStop

    # STT goes through onmysayso_client.wyoming_client.WyomingTranscriber
    stt_sent: list[str] = []

    class FakeSttClient:
        def __init__(self, host: str, port: int) -> None:
            assert (host, port) == ("127.0.0.1", 10300)
            self._events = [Transcript(text="  turn on kitchen light  ").event()]

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def write_event(self, ev):
            stt_sent.append(ev.type)

        async def read_event(self):
            return self._events.pop(0) if self._events else None

    pcm = hardware._float_to_pcm16(hardware.generate_synthetic_speech(0.3, 11))
    text, ms = hardware._wyoming_transcribe_client("127.0.0.1", 10300, pcm, language="en", client_factory=FakeSttClient)
    assert text == "turn on kitchen light"
    assert ms >= 0.0
    assert stt_sent[0] == "transcribe" and "audio-start" in stt_sent and stt_sent[-1] == "audio-stop"

    # TTS goes through onmysayso_client.wyoming_client.WyomingSynthesizer (accepting server sample rate)
    tts_sent: list[str] = []
    chunk = hardware._float_to_pcm16(hardware.generate_synthetic_speech(0.2, 12))

    class FakeTtsClient:
        def __init__(self, host: str, port: int) -> None:
            assert (host, port) == ("127.0.0.1", 10200)
            self._events = [
                AudioStart(rate=22050, width=2, channels=1).event(),
                AudioChunk(rate=22050, width=2, channels=1, audio=chunk).event(),
                AudioStop().event(),
            ]

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def write_event(self, ev):
            tts_sent.append(ev.type)

        async def read_event(self):
            return self._events.pop(0) if self._events else None

    out_pcm, rate, width, ch, ttfa_ms, total_ms = hardware._wyoming_synthesize_client(
        "127.0.0.1", 10200, "hello", voice="en_US-lessac-low", client_factory=FakeTtsClient
    )
    assert out_pcm == chunk
    assert (rate, width, ch) == (22050, 2, 1)
    assert ttfa_ms is not None and total_ms >= 0.0
    assert tts_sent == ["synthesize"]

    # Speaker loader delegates to onmysayso_voice.speakerid.embedders.load_embedder once weights exist
    fake_vendor = Path("/tmp/nonexistent-hw-bench-vendor")
    monkeypatch.setattr(hardware.speaker_embedders, "vendor_dir", lambda: fake_vendor)
    with pytest.raises(FileNotFoundError, match="speaker_weights_missing"):
        hardware._load_speaker_embedder("campplus", 1)

    called_with: list[tuple[str, int]] = []
    monkeypatch.setattr(Path, "is_file", lambda _self: True)
    monkeypatch.setattr(
        hardware.speaker_embedders,
        "load_embedder",
        lambda model, num_threads=1: (called_with.append((model, num_threads)) or (lambda _x: np.ones(4))),
    )
    fn, srv = hardware._load_speaker_embedder("campplus", 3)
    assert srv == "sherpa-onnx"
    assert called_with == [("campplus", 3)]
    assert fn(np.zeros(100, dtype=np.float32)).shape == (4,)


def test_chat_stage_uses_core_snapshot_by_default_and_fingerprints(monkeypatch):
    captured: list[dict] = []

    def fake_run(base, model, reasoning, cap, hdrs, style, convos, *, system=None, tools=None, tool_results=None):
        captured.append({"system": system, "tools": tools, "tool_results": tool_results, "convos": convos})
        return {
            "turns": sum(len(c) for c in convos.values()),
            "ttft_ms_p50": 25.0,
            "ttft_ms_p95": 40.0,
            "decode_tps_p50": 55.0,
            "tokens_p50": 18.0,
            "correct_rate": 0.9,
            "errors": 0,
        }

    def fake_probe(base, model, reasoning, hdrs, style, runs, *, system=None):
        assert system == captured[-1]["system"]
        return {"reply_total_ms": 300.0, "reply_runs": runs}

    monkeypatch.setattr(local_bench, "run", fake_run)
    monkeypatch.setattr(local_bench, "reply_probe", fake_probe)
    st = hardware.run_chat_stage(
        base_url="http://127.0.0.1:18090/v1",
        model="m1",
        cases="core",
        warmup_fn=lambda: None,
        model_info_fn=lambda *_a: {},
    )
    assert st["status"] == "ok"
    assert st["case_set_version"] == "chat-core-v2"
    assert st["extra"]["snapshot_version"] == hardware.chat_snapshot.CURRENT_CHAT_SNAPSHOT
    assert re.fullmatch(r"[0-9a-f]{16}", st["fingerprint"])
    assert "You are SaySo" in captured[0]["system"]
    tool_names = {t["function"]["name"] for t in captured[0]["tools"]}
    assert {"set_timer", "home_assistant", "weather", "remember", "get_time", "announce", "lists", "alarms", "reminders"} <= tool_names
    assert st["n"] >= 20 and st["latency"]["p95_ms"] == 40.0

    # Changing reasoning changes the fingerprint
    st2 = hardware.run_chat_stage(
        base_url="http://127.0.0.1:18090/v1",
        model="m1",
        cases="core",
        reasoning="low",
        warmup_fn=lambda: None,
        model_info_fn=lambda *_a: {},
    )
    assert st2["fingerprint"] != st["fingerprint"]


def test_end_to_end_stage_metrics_privacy_and_hostile_inputs():
    fake_raw = {
        "case_set_version": "e2e-household-v1",
        "case_hash": "1111222233334444",
        "runner_hash": "aaaabbbbccccdddd",
        "decision_mode": "local",
        "n": 2,
        "completed": 2,
        "errors": 0,
        "no_chat_model_rate": 0.5,
        "skill_handled_rate": 0.5,
        "skill_expected_n": 2,
        "skill_expected_no_chat": 1,
        "step_latency_ms": {
            "policy_setup": {"p50_ms": 1.2, "p95_ms": 5.0, "n": 2},
            "router": {"p50_ms": 12.5, "p95_ms": 20.0, "n": 2},
            "core_total": {"p50_ms": 40.0, "p95_ms": 80.0, "n": 2},
        },
        "skill_handons": [
            {"case_id": "alarm_remove_sunday", "expected_skill": "alarms", "via": "model", "reason": "leftover_words"},
        ],
        "cases": [
            {
                "id": "timer_set",
                "expected": "skill",
                "expected_skill": "timers",
                "via": "decision",
                "skill": "timers",
                "tools": ["set_timer"],
                "fields": ["label", "seconds"],
                "handon_reason": None,
                "needed_chat_model": False,
                "outcome": "complete",
                "reply_non_empty": True,
                "reply_chars": 26,
                "ms": {"core_total": 18.0},
            },
            {
                "id": "alarm_remove_sunday",
                "expected": "skill",
                "expected_skill": "alarms",
                "via": "model",
                "skill": None,
                "tools": [],
                "fields": [],
                "handon_reason": "leftover_words",
                "needed_chat_model": True,
                "outcome": "complete",
                "reply_non_empty": True,
                "reply_chars": 44,
                "ms": {"core_total": 62.0},
            },
        ],
    }
    st = hardware.run_end_to_end_stage(
        chat_url="http://127.0.0.1:18090/v1",
        chat_model="local-chat",
        decision_url="http://127.0.0.1:18090/v1",
        decision_model="local-dec",
        e2e_runner=lambda **_k: fake_raw,
    )
    assert st["status"] == "ok"
    assert st["quality"]["no_chat_model_rate"] == 0.5
    assert st["quality"]["skill_handled_rate"] == 0.5
    # < 20 samples -> p95 must be omitted
    assert st["latency"]["p95_ms"] is None
    assert st["extra"]["step_latency_ms"]["router"]["p95_ms"] is None
    assert re.fullmatch(r"[0-9a-f]{16}", st["fingerprint"])

    rep = hardware.build_report({"end_to_end": st}, label="e2e-box", hardware=_fake_hw(), commit="1234567", commit_dirty=False)
    hardware._validate_report(rep, 0)
    md = hardware.render_markdown(rep)
    assert "End-to-end step latencies" in md
    assert "End-to-end skill hand-ons" in md
    assert "alarm_remove_sunday" in md
    assert "1234567" in md

    # Skip when hosted decision backend or missing runner
    assert hardware.run_end_to_end_stage(
        chat_url="http://127.0.0.1:18090/v1", chat_model="m", decision_backend="jev_raw"
    )["reason"] == "hosted_backend_excluded"
    assert hardware.run_end_to_end_stage(
        chat_url="http://127.0.0.1:18090/v1", chat_model="m", runner_path=Path("/nonexistent/e2e.py")
    )["reason"] == "no_core_runner"


def test_compare_and_results_table_separate_unmatched_fingerprints(tmp_path: Path):
    def mk_rep(label: str, fp: str | None, tps: float, *, ts: str, commit: str | None):
        r = hardware.build_report(
            {
                "chat": hardware._ok(
                    case_set_version="chat-core-v1", case_hash="0123456789abcdef", fingerprint=fp,
                    seed=42, n=20, model_name="m1", file_or_quant="Q8_0", server="llama-server",
                    server_version="v1", p50_ms=30.0, p95_ms=50.0, throughput_value=tps,
                    throughput_unit="tok/s", peak_memory_gb=None,
                    quality={"metric": "correct_rate", "score": 0.9, "errors": 0},
                ),
            },
            label=label, hardware=_fake_hw(), commit=commit, commit_dirty=False,
        )
        r["ts"] = ts
        return r

    old_legacy = mk_rep("legacy", None, 10.0, ts="2026-11-01T00:00:00+00:00", commit=None)
    old_fp = mk_rep("old-fp", "1111111111111111", 20.0, ts="2026-12-01T00:00:00+00:00", commit="aaaaaaa")
    new_a = mk_rep("new-a", "2222222222222222", 50.0, ts="2027-01-01T00:00:00+00:00", commit="bbbbbbb")
    new_b = mk_rep("new-b", "2222222222222222", 75.0, ts="2027-01-02T00:00:00+00:00", commit="ccccccc")

    cmp_md = hardware.compare_reports([old_legacy, old_fp, new_a, new_b])
    assert "Older / different fingerprint (not compared)" in cmp_md
    assert "not compared" in cmp_md
    assert "50 tok/s" in cmp_md and "75 tok/s" in cmp_md
    assert "older: no fingerprint" in cmp_md
    assert "11111111 differs from 22222222" in cmp_md

    r_dir = tmp_path / "results"
    r_dir.mkdir()
    for name, rep in (("legacy", old_legacy), ("old-fp", old_fp), ("new-a", new_a), ("new-b", new_b)):
        (r_dir / f"{name}.json").write_text(json.dumps(rep), encoding="utf-8")
    table = hardware.render_results_table(r_dir)
    assert "## Results" in table
    assert "## Older results (different fingerprint — not comparable)" in table
    assert "| new-a |" in table and "| new-b |" in table
    assert "| legacy |" in table and "| old-fp |" in table
    assert "older: no fingerprint" in table
    assert "bbbbbbb" in table and "ccccccc" in table


def _valid_chat_report(label: str = "box-a", *, reasoning: str = "off", cap: int = 1024, reply_runs: int = 1,
                       chip: str = "Example Chip") -> dict:
    return hardware.build_report(
        {
            "chat": hardware._ok(
                case_set_version="chat-base-v1", case_hash="0123456789abcdef", seed=42, n=15,
                model_name="Qwen3.5-0.8B-Q8_0", file_or_quant="Q8_0", server="llama-server", server_version="v1",
                p50_ms=30.0, p95_ms=None, throughput_value=50.0, throughput_unit="tok/s",
                peak_memory_gb=None, quality={"metric": "correct_rate", "score": 0.9, "errors": 0},
                extra={"cases": "base", "reasoning": reasoning, "reasoning_style": "all",
                       "cap": cap, "reply_runs": reply_runs, "warmup": True},
            ),
        },
        label=label,
        hardware={**_fake_hw(), "chip": chip},
    )


def test_hostile_contributor_files_refused_by_strict_schema(tmp_path: Path):
    base = _valid_chat_report()

    mutations: list[tuple[str, dict]] = []

    def mutate(name: str, fn) -> None:
        copy = json.loads(json.dumps(base))
        fn(copy)
        mutations.append((name, copy))

    mutate("unknown_root_key", lambda r: r.update({"evil": 1}))
    mutate("unknown_hw_key", lambda r: r["hardware"].update({"host": "secret"}))
    mutate("unknown_stage_key", lambda r: r["stages"]["chat"].update({"extra_field": 1}))
    mutate("unknown_model_key", lambda r: r["stages"]["chat"]["model"].update({"url": "x"}))
    mutate("unknown_quality_key", lambda r: r["stages"]["chat"]["quality"].update({"note2": "x"}))
    mutate("unknown_extra_key", lambda r: r["stages"]["chat"]["extra"].update({"cmd": "rm"}))
    mutate("bad_label_pattern", lambda r: r.update({"label": "@admin"}))
    mutate("bad_model_pattern", lambda r: r["stages"]["chat"]["model"].update({"name": "[x](y)"}))
    mutate("bool_as_seed", lambda r: r.update({"seed": True}))
    mutate("bool_as_ram", lambda r: r["hardware"].update({"ram_gb": True}))
    mutate("negative_ram", lambda r: r["hardware"].update({"ram_gb": -1.0}))
    mutate("string_ram", lambda r: r["hardware"].update({"ram_gb": "lots"}))
    mutate("score_over_one", lambda r: r["stages"]["chat"]["quality"].update({"score": 1.2}))
    mutate("score_negative", lambda r: r["stages"]["chat"]["quality"].update({"score": -0.1}))
    mutate("ci95_inverted", lambda r: r["stages"]["chat"]["quality"].update({"ci95": [0.9, 0.1]}))
    mutate("negative_errors", lambda r: r["stages"]["chat"]["quality"].update({"errors": -1}))
    mutate("bad_quality_note", lambda r: r["stages"]["chat"]["quality"].update({"note": "<script>alert(1)</script>"}))
    mutate("bad_privacy_notice", lambda r: r.update({"privacy_notice": "fake @admin"}))
    mutate("bad_ts", lambda r: r.update({"ts": "not-a-timestamp"}))
    mutate("bad_reasoning", lambda r: r["stages"]["chat"]["extra"].update({"reasoning": "max"}))
    mutate("zero_cap", lambda r: r["stages"]["chat"]["extra"].update({"cap": 0}))
    mutate("missing_stage", lambda r: r["stages"].pop("tts"))
    mutate("unknown_stage", lambda r: r["stages"].update({"bogus": r["stages"]["tts"]}))
    mutate("wrong_hardware_type", lambda r: r.update({"hardware": "mac"}))
    mutate("wrong_model_type", lambda r: r["stages"]["chat"].update({"model": 123}))
    mutate("bad_commit", lambda r: r.update({"commit": "not-hex!"}))
    mutate("bool_commit_dirty", lambda r: r.update({"commit_dirty": "yes"}))
    mutate("bad_fingerprint", lambda r: r["stages"]["chat"].update({"fingerprint": "short"}))
    mutate("bad_e2e_decision_mode", lambda r: r["stages"]["end_to_end"]["extra"].update({"decision_mode": "hosted"}))
    mutate("bad_step_latency_neg", lambda r: r["stages"]["end_to_end"]["extra"].update({"step_latency_ms": {"router": {"p50_ms": -1.0, "p95_ms": None, "n": 1}}}))
    mutate("bad_skill_handon_key", lambda r: r["stages"]["end_to_end"]["extra"].update({"skill_handons": [{"case_id": "x", "expected_skill": "timers", "via": "model", "reason": "bad", "text": "leak"}]}))
    mutate("control_char_chip", lambda r: r["hardware"].update({"chip": "Chip\x00Evil"}))

    for name, bad in mutations:
        d = tmp_path / name
        d.mkdir()
        (d / "contrib.json").write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError, match="malformed"):
            hardware.render_results_table(d)
        assert hardware.main(["--write-results-table", str(d)]) == 2

    # Non-standard JSON NaN constant is also refused.
    nan_dir = tmp_path / "nan_case"
    nan_dir.mkdir()
    (nan_dir / "contrib.json").write_text(json.dumps(base).replace('"ram_gb": 128.0', '"ram_gb": NaN'), encoding="utf-8")
    with pytest.raises(ValueError):
        hardware.render_results_table(nan_dir)

    # Hostile filename stem is refused.
    stem_dir = tmp_path / "stem_case"
    stem_dir.mkdir()
    (stem_dir / "bad@name.json").write_text(json.dumps(base), encoding="utf-8")
    with pytest.raises(ValueError, match="malformed"):
        hardware.render_results_table(stem_dir)


def test_markdown_escaping_kills_html_links_images_mentions_and_wrong_types_never_crash():
    hostile = "<script>alert(1)</script> [click](foo) ![img](bar) @admin *em* __bold__ ~~del~~ `code` #123 | col \\ esc"
    escaped = hardware._md_cell(hostile)
    for forbidden in ("<script>", "</script>", "[click]", "![img]", "(foo)", "(bar)", "@admin", "*em*", "__bold__", "~~del~~", "`code`", "#123"):
        assert forbidden not in escaped
    assert r"\|" in escaped
    assert r"\\" in escaped
    assert "&#64;admin" in escaped
    assert "&lt;script&gt;" in escaped
    assert "&#35;123" in escaped

    # Even with hostile text in chip (allowed free-form hardware string), generated markdown neutralizes it.
    rep = _valid_chat_report(chip=hostile)
    md = hardware.render_markdown(rep)
    assert "<script>" not in md
    assert "@admin" not in md
    assert "[click]" not in md
    assert "![img]" not in md

    # Wrong types passed directly to renderer helpers never crash.
    broken = {
        "suite_version": ["bad"],
        "privacy_notice": 123,
        "seed": {"not": "int"},
        "hardware": "not-a-dict",
        "stages": {
            "chat": {
                "status": "ok",
                "model": 42,
                "latency": "fast",
                "throughput": [],
                "quality": "good",
                "peak_memory_gb": "<img src=x>",
                "extra": 7,
            },
            "decision": "oops",
        },
    }
    rendered = hardware.render_markdown(broken)
    assert "&lt;img src=x&gt;" in rendered
    assert "| `chat` |" in rendered
    assert hardware._stage_model_cell({"model": 42}) == "—"
    assert hardware._stage_quality_cell({"quality": ["bad"]}) == "—"
    assert hardware._stage_errors_cell({"status": "ok", "quality": "bad"}) == "0"
    assert hardware._stage_tp_cell({"throughput": "bad"}) == "—"
    assert hardware._stage_lat_cell({"latency": True}) == "—"
    assert hardware._hw_label({"hardware": "bad", "label": "<x>@y"}) == "&lt;x&gt;&#64;y"


def test_decision_and_stt_count_failed_calls_as_wrong_and_reqs_is_honest():
    rows = [
        {"split": "test", "text": "set timer", "kind": "skill", "skill": "timer", "params": {}},
        {"split": "test", "text": "set alarm", "kind": "skill", "skill": "alarm", "params": {}},
        {"split": "test", "text": "tell a joke", "kind": "open", "skill": None, "params": {}},
        {"split": "test", "text": "turn it on", "kind": "ambiguous", "skill": None, "params": {}},
    ]

    class FlakyRouter:
        name = "flaky"

        def route(self, text: str) -> RouteResult:
            # First call is warm-up.
            if not hasattr(self, "_warmed"):
                self._warmed = True
                return RouteResult(None, {}, {}, False, 1.0)
            if text in ("set alarm", "turn it on"):
                raise RuntimeError("boom")
            if text == "set timer":
                return RouteResult("timer", {"timer": 0.9}, {}, False, 50.0)
            return RouteResult(None, {}, {}, False, 50.0)

    st = hardware.run_decision_stage(
        backend="small_llm_oai=flaky",
        decision_url="http://127.0.0.1:18090/v1",
        router_factory=FlakyRouter,
        rows_loader=lambda: rows,
    )
    assert st["status"] == "partial"
    assert st["quality"]["errors"] == 2
    assert st["quality"]["score"] == pytest.approx(0.5, abs=1e-3)
    assert st["quality"]["skill_recall"] == pytest.approx(0.5, abs=1e-3)
    assert st["quality"]["ambiguity_detection"] == 0.0
    # 2 ok calls at 50ms each -> throughput must NOT exceed 20 req/s even on instant fake.
    assert st["throughput"]["value"] <= 20.0 + 1e-6

    # STT directory WER: 1 perfect clip + 1 failed clip -> wer=0.5, score=0.5, exact=0.5, xRT uses ok clip only.
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        cdir = Path(td)
        p1 = hardware._float_to_pcm16(hardware.generate_synthetic_speech(1.0, 1))
        p2 = hardware._float_to_pcm16(hardware.generate_synthetic_speech(3.0, 2))
        _write_wav(cdir / "c1.wav", p1)
        _write_wav(cdir / "c2.wav", p2)
        (cdir / "manifest.jsonl").write_text(
            json.dumps({"wav": "c1.wav", "text": "turn on lights"}) + "\n"
            + json.dumps({"wav": "c2.wav", "text": "set a timer"}) + "\n"
        )
        seen = 0

        def flaky_stt(_pcm: bytes, _sr: int) -> tuple[str, float]:
            nonlocal seen
            seen += 1
            if seen == 1:
                return "", 10.0  # warm-up
            if seen == 3:
                raise RuntimeError("dropped")
            return "turn on lights", 500.0

        stt = hardware.run_stt_stage(cases_dir=cdir, model="tiny.en", transcribe_fn=flaky_stt)
        assert stt["status"] == "partial"
        assert stt["quality"]["errors"] == 1
        assert stt["quality"]["wer"] == pytest.approx(0.5, abs=1e-3)
        assert stt["quality"]["score"] == pytest.approx(0.5, abs=1e-3)
        assert stt["quality"]["exact_match_rate"] == pytest.approx(0.5, abs=1e-3)
        # Only 1.0s clip succeeded in 0.5s -> xRT = 2.0 (NOT 4.0s / 0.5s = 8.0!).
        assert stt["throughput"]["value"] == pytest.approx(2.0, abs=0.05)


def test_empty_tts_audio_and_non_finite_speaker_embeddings_are_errors():
    sr = 16000
    good_wave = (hardware.generate_synthetic_speech(0.8, 3) * 20000.0).astype("<i2").tobytes()

    # Partial empty TTS audio -> partial, error counted, score penalized.
    idx = 0

    def partial_empty_tts(_text: str):
        nonlocal idx
        idx += 1
        if idx == 1:
            return good_wave, sr, 2, 1, 10.0, 50.0  # warm-up
        if idx == 2:
            return b"", sr, 2, 1, None, 50.0
        return good_wave, sr, 2, 1, 10.0, 50.0

    tts_part = hardware.run_tts_stage(voice="en_US-lessac-low", synthesize_fn=partial_empty_tts)
    assert tts_part["status"] == "partial"
    assert tts_part["quality"]["errors"] == 1
    assert tts_part["quality"]["non_empty_rate"] == pytest.approx(5 / 6, abs=1e-3)

    # All empty TTS audio -> failed.
    tts_fail = hardware.run_tts_stage(voice="en_US-lessac-low", synthesize_fn=lambda _t: (b"", sr, 2, 1, None, 50.0))
    assert tts_fail["status"] == "failed"
    assert tts_fail["quality"]["errors"] == 6

    # Partial non-finite speaker embeddings -> partial, error counted, score penalized.
    sidx = 0

    def partial_nan_embed(_w: np.ndarray) -> np.ndarray:
        nonlocal sidx
        sidx += 1
        if sidx == 1:
            return np.array([1.0, 2.0, 3.0])  # warm-up
        if sidx == 2:
            return np.array([1.0, float("nan"), 3.0])
        if sidx == 3:
            return np.array([float("inf"), 2.0, 3.0])
        return np.array([1.0, 2.0, float(sidx)])

    spk_part = hardware.run_speaker_stage(model="campplus", embed_fn=partial_nan_embed)
    assert spk_part["status"] == "partial"
    assert spk_part["quality"]["errors"] == 2
    assert spk_part["quality"]["score"] == pytest.approx(4 / 6, abs=1e-3)

    # All non-finite speaker embeddings -> failed.
    spk_fail = hardware.run_speaker_stage(model="campplus", embed_fn=lambda _w: np.array([float("nan"), 0.0]))
    assert spk_fail["status"] == "failed"
    assert spk_fail["quality"]["errors"] == 6


def test_unwritable_outputs_checked_before_run_and_late_write_failure_still_prints(monkeypatch, tmp_path: Path, capsys):
    called = False

    def fail_if_called(**_k):
        nonlocal called
        called = True
        raise AssertionError("stage should not run when output is unwritable")

    monkeypatch.setattr(hardware, "run_chat_stage", fail_if_called)

    # --out is an existing directory -> refused before running.
    d = tmp_path / "is_dir"
    d.mkdir()
    assert hardware.main(["--out", str(d), "--stages", "chat"]) == 2
    assert not called

    # --markdown-out parent is a regular file -> refused before running.
    afile = tmp_path / "afile"
    afile.write_text("x")
    assert hardware.main(["--markdown-out", str(afile / "out.md"), "--stages", "chat"]) == 2
    assert not called

    # --record-jsonl target directory is a regular file -> refused before running.
    monkeypatch.setenv("HA_RESULTS_DIR", str(afile))
    assert hardware.main(["--record-jsonl", "--stages", "chat"]) == 2
    assert not called

    # --out read-only file -> refused before running.
    ro = tmp_path / "ro.json"
    ro.write_text("{}")
    ro.chmod(0o444)
    try:
        assert hardware.main(["--out", str(ro), "--stages", "chat"]) == 2
        assert not called
    finally:
        ro.chmod(0o644)

    # Late write failure on --out still writes --markdown-out, prints the report, and returns non-zero.
    out = tmp_path / "late.json"
    md_out = tmp_path / "late.md"
    monkeypatch.setattr(hardware, "run_chat_stage", lambda **_k: hardware._skip("chat", "chat-base-v1", 42, "no_chat_url"))
    monkeypatch.setattr(results, "write_run", lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk full")))
    rc = hardware.main(["--out", str(out), "--markdown-out", str(md_out), "--stages", "chat"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "# Hardware benchmark" in captured.out
    assert "disk full" in captured.err
    assert md_out.is_file()


def test_compare_refuses_different_chat_reasoning_cap_reply_runs_and_shows_them():
    r1 = _valid_chat_report("mac", reasoning="off", cap=1024, reply_runs=3)
    r2 = _valid_chat_report("dgx", reasoning="off", cap=1024, reply_runs=3)
    table = hardware.compare_reports([r1, r2])
    assert "| `chat` | Reasoning | off | off |" in table
    assert "| `chat` | Output cap | 1024 | 1024 |" in table
    assert "| `chat` | Reply runs | 3 | 3 |" in table

    with pytest.raises(ValueError, match="reasoning"):
        hardware.compare_reports([r1, _valid_chat_report("dgx", reasoning="low", cap=1024, reply_runs=3)])
    with pytest.raises(ValueError, match="cap"):
        hardware.compare_reports([r1, _valid_chat_report("dgx", reasoning="off", cap=512, reply_runs=3)])
    with pytest.raises(ValueError, match="reply_runs"):
        hardware.compare_reports([r1, _valid_chat_report("dgx", reasoning="off", cap=1024, reply_runs=1)])


def test_run_chat_stage_counts_reply_probe_partial_errors():
    st = hardware.run_chat_stage(
        base_url="http://127.0.0.1:18090/v1",
        model="m",
        reply_runs=20,
        runner=lambda *_a: {
            "turns": 20, "ttft_ms_p50": 10.0, "ttft_ms_p95": 20.0,
            "decode_tps_p50": 50.0, "tokens_p50": 20.0, "correct_rate": 1.0, "errors": 0,
        },
        probe=lambda *_a: {
            "reply_total_ms": 400.0, "reply_total_ms_p95": 500.0,
            "reply_runs": 20, "reply_ok_runs": 18, "reply_errors": 2,
        },
        warmup_fn=lambda: None,
        model_info_fn=lambda *_a: {},
    )
    assert st["status"] == "partial"
    assert st["reason"] == "probe_partial"
    assert st["quality"]["errors"] == 2
    assert st["extra"]["reply_errors"] == 2
    assert st["extra"]["reply_total_ms_p95"] is None


def test_e2e_timeout_scales_and_keeps_finished_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert hardware.e2e_timeout_s(1) < hardware.e2e_timeout_s(20) < hardware.e2e_timeout_s(50)
    assert hardware.e2e_timeout_s(20) > 300.0

    # Fake child writes _meta + 2 finished cases to --cases-out, verifies env scrubbing, then stalls.
    fake_runner = tmp_path / "slow_e2e.py"
    fake_runner.write_text(
        """import argparse, json, os, sys, time
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--case-count", action="store_true")
ap.add_argument("--chat-url")
ap.add_argument("--chat-model")
ap.add_argument("--cases-out", type=Path)
ap.add_argument("--decision-url")
ap.add_argument("--decision-model")
a = ap.parse_args()
if a.case_count:
    print(5)
    raise SystemExit(0)
for bad in ("OPENCODE_API_KEY", "OPENAI_API_KEY", "ONMYSAYSO_SECRET_DIR", "BRAVE_API_KEY"):
    if bad in os.environ:
        raise SystemExit(9)
with a.cases_out.open("w", encoding="utf-8") as f:
    f.write(json.dumps({"_meta": {"case_set_version": "e2e-household-v1", "case_hash": "1111222233334444", "runner_hash": "aaaabbbbccccdddd", "sources_hash": "eeeeeeeeffffffff", "decision_mode": "local", "decision_model": "dec-m", "total_cases": 5}}) + "\\n")
    for cid in ("c1", "c2"):
        f.write(json.dumps({"_case": {"id": cid, "expected": "skill", "expected_skill": "timer_set", "via": "decision", "skill": "timer_set", "tools": ["set_timer"], "fields": [], "handon_reason": None, "needed_chat_model": False, "expected_result_ok": True, "wrong_pick": False, "skill_handled_ok": True, "no_chat_model_ok": True, "decision_calls": 1, "decision_failures": 0, "blocked_egress_attempts": 0, "outcome": "complete", "reply_non_empty": True, "reply_chars": 12, "ms": {"core_total": 10.0}}}) + "\\n")
    f.flush()
time.sleep(10)
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENCODE_API_KEY", "sk-leak")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-leak")
    monkeypatch.setenv("ONMYSAYSO_SECRET_DIR", "/tmp/leak")
    monkeypatch.setenv("BRAVE_API_KEY", "sk-leak")

    st = hardware.run_end_to_end_stage(
        chat_url="http://127.0.0.1:18090/v1",
        chat_model="local-chat",
        decision_url="http://127.0.0.1:18090/v1",
        decision_model="dec-m",
        runner_path=fake_runner,
        timeout_s=0.5,
    )
    assert st["status"] == "partial"
    assert st["reason"] == "e2e_timeout"
    assert st["n"] == 5
    assert st["extra"]["timed_out"] is True
    assert len(st["extra"]["e2e_cases"]) == 2
    assert st["extra"]["decision_model"] == "dec-m"
    assert st["quality"]["decision_calls"] == 2
    assert st["quality"]["no_chat_model_rate"] == 1.0
    rep = hardware.build_report({"end_to_end": st}, label="slow-box", hardware=_fake_hw())
    hardware._validate_report(rep, 0)


def test_stage_code_hashes_cover_inputs_requests_timing_and_scoring(monkeypatch: pytest.MonkeyPatch):
    from onmysayso_bench import eval_score, router_eval
    from onmysayso_router import route as router_route

    # Chat hash tracks local_bench, eval_score, and chat_snapshot files.
    orig_source_hash = hardware._source_hash
    seen: dict[str, list[object]] = {}

    def spy_hash(*objs):
        seen.setdefault(current, []).extend(objs)
        return orig_source_hash(*objs)

    monkeypatch.setattr(hardware, "_source_hash", spy_hash)
    for stage in ("chat", "decision", "stt", "tts", "speaker_embedding", "end_to_end"):
        current = stage
        hardware._stage_code_hash(stage, extra_code_hash="0123456789abcdef")

    assert Path(local_bench.__file__) in seen["chat"]
    assert Path(eval_score.__file__) in seen["chat"]
    assert Path(hardware.chat_snapshot.__file__) in seen["chat"]
    assert Path(router_eval.__file__) in seen["decision"]
    assert Path(router_route.__file__) in seen["decision"]
    assert Path(eval_score.__file__) in seen["decision"]
    assert hardware.generate_synthetic_speech in seen["stt"]
    assert repr(hardware.STT_SYNTHETIC_DURS) in seen["stt"]
    assert hardware._norm_words in seen["stt"]
    assert Path(eval_score.__file__) in seen["stt"]
    assert repr(hardware.TTS_PHRASES) in seen["tts"]
    assert hardware._has_clipping_run in seen["tts"]
    assert hardware.generate_synthetic_speech in seen["speaker_embedding"]
    assert repr(hardware.SPEAKER_SYNTHETIC_F0S) in seen["speaker_embedding"]
    assert hardware._cosine in seen["speaker_embedding"]
    assert Path(eval_score.__file__) in seen["end_to_end"]
    assert "0123456789abcdef" in seen["end_to_end"]


def test_benchmarking_docs_example_uses_real_prompt_and_six_stages():
    doc = (Path(__file__).resolve().parents[3] / "docs" / "BENCHMARKING.md").read_text(encoding="utf-8")
    assert "five stages" not in doc.lower()
    assert "all six stages" in doc.lower()
    assert "--chat-cases core" in doc
    assert "--chat-cases base" not in doc
    assert "core-chat-v2.json" in doc
