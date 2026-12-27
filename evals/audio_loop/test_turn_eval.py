from __future__ import annotations

import array
import json
import sys
import wave
from pathlib import Path
from typing import Any

import pytest

from evals.audio_loop import turn_eval
from onmysayso_voice.transport.types import SAMPLE_RATE
from onmysayso_voice.voxturn import VOXTURN_LICENSE


def _write_wav(path: Path, samples: list[int], *, sr: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = array.array("h", samples)
    if sys.byteorder != "little":
        pcm.byteswap()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


class _FakeModel:
    def __init__(self, p_yes: float) -> None:
        self._p_yes = p_yes

    def predict(self, audio: Any, sample_rate: int = SAMPLE_RATE, questions: list[str] | None = None):
        return {"eot": {"yes": self._p_yes, "no": 1.0 - self._p_yes}}


def test_load_examples_from_subfolders_hides_filenames(tmp_path: Path) -> None:
    speech = [8000] * (SAMPLE_RATE * 300 // 1000)
    silence = [0] * (SAMPLE_RATE * 660 // 1000)
    _write_wav(tmp_path / "eot" / "sensitive_name.wav", speech + silence)
    _write_wav(tmp_path / "hold" / "other_name.wav", speech + silence[: SAMPLE_RATE * 150 // 1000] + speech)

    examples = turn_eval.load_examples(tmp_path)
    assert len(examples) == 2
    assert [e.end_of_turn for e in examples] == [True, False]
    assert all("sensitive_name" not in e.id and "other_name" not in e.id for e in examples)


def test_load_examples_from_manifest_and_rejects_traversal(tmp_path: Path) -> None:
    speech = [8000] * (SAMPLE_RATE * 300 // 1000)
    silence = [0] * (SAMPLE_RATE * 660 // 1000)
    _write_wav(tmp_path / "clips" / "a.wav", speech + silence)
    manifest = tmp_path / "labels.jsonl"
    manifest.write_text(json.dumps({"file": "clips/a.wav", "end_of_turn": True}) + "\n", encoding="utf-8")

    examples = turn_eval.load_examples(tmp_path)
    assert len(examples) == 1
    assert examples[0].end_of_turn is True

    manifest.write_text(json.dumps({"file": "../outside.wav", "end_of_turn": True}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="escapes data_dir"):
        turn_eval.load_examples(tmp_path)


def test_run_eval_compares_silence_and_fake_voxturn(tmp_path: Path) -> None:
    speech = [8000] * (SAMPLE_RATE * 300 // 1000)
    silence = [0] * (SAMPLE_RATE * 660 // 1000)
    _write_wav(tmp_path / "eot" / "pos.wav", speech + silence)
    # 600 ms pause triggers silence_hang at default hang_ms=600, letting us verify VoxTurn holds below its threshold.
    _write_wav(tmp_path / "hold" / "neg.wav", speech + silence[: SAMPLE_RATE * 600 // 1000] + speech)

    examples = turn_eval.load_examples(tmp_path)
    # Score 0.65 sits between default eot_threshold (0.5) and voxturn_eot_threshold (0.8).
    reports = turn_eval.run_eval(
        examples,
        ("silence", "voxturn"),
        voxturn_model=_FakeModel(0.65),
        eot_threshold=0.5,
        voxturn_eot_threshold=0.8,
        voxturn_requery_ms=250,
    )
    assert [r.detector for r in reports] == ["silence_hang", "voxturn"]
    assert reports[0].total == 2
    assert reports[1].total == 2
    assert reports[0].false_cutoff_rate == pytest.approx(1.0)
    # VoxTurn uses voxturn_eot_threshold (0.8), so score 0.65 avoids the false cutoff.
    assert reports[1].false_cutoff_rate == pytest.approx(0.0)
    table = turn_eval.format_reports(reports)
    assert "silence_hang" in table and "voxturn" in table


def test_cli_requires_model_dir_for_voxturn_and_writes_json_for_silence(tmp_path: Path, capsys) -> None:
    speech = [8000] * (SAMPLE_RATE * 300 // 1000)
    silence = [0] * (SAMPLE_RATE * 660 // 1000)
    _write_wav(tmp_path / "eot" / "private_clip.wav", speech + silence)

    rc_missing = turn_eval.main(["--data-dir", str(tmp_path), "--detectors", "voxturn"])
    assert rc_missing == 2
    err = capsys.readouterr().err
    assert VOXTURN_LICENSE in err

    out_json = tmp_path / "report.json"
    rc_ok = turn_eval.main(["--data-dir", str(tmp_path), "--detectors", "silence", "--output", str(out_json)])
    assert rc_ok == 0
    stdout = capsys.readouterr().out
    assert "private_clip" not in stdout
    assert "private_clip" not in out_json.read_text(encoding="utf-8")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["clips"] == 1
    assert data["reports"][0]["detector"] == "silence_hang"


def test_privacy_and_validation_guards(tmp_path: Path, capsys) -> None:
    eot = tmp_path / "eot"
    eot.mkdir()
    # Non-file .wav directory is ignored; symlink escaping data_dir is rejected without leaking filename.
    (eot / "secret_dir_clip.wav").mkdir()
    outside = tmp_path.parent / f"{tmp_path.name}_outside_secret.wav"
    _write_wav(outside, [8000] * (SAMPLE_RATE * 300 // 1000))
    try:
        (eot / "escape_secret.wav").symlink_to(outside)
        with pytest.raises(ValueError) as exc:
            turn_eval.load_examples(tmp_path)
        assert "escape_secret" not in str(exc.value)
        assert "outside_secret" not in str(exc.value)
    finally:
        outside.unlink(missing_ok=True)
    (eot / "escape_secret.wav").unlink(missing_ok=True)
    # Invalid CLI thresholds/parameters fail cleanly instead of exiting 0 with bogus metrics.
    speech = [8000] * (SAMPLE_RATE * 300 // 1000)
    silence = [0] * (SAMPLE_RATE * 660 // 1000)
    _write_wav(eot / "ok.wav", speech + silence)
    assert len(turn_eval.load_examples(tmp_path)) == 1
    for bad, needle in (
        (["--eot-threshold", "nan"], "eot_threshold"),
        (["--eot-threshold", "1.5"], "eot_threshold"),
        (["--max-s", "0"], "max_s"),
        (["--min-ms", "-1"], "min_ms"),
    ):
        assert turn_eval.main(["--data-dir", str(tmp_path), "--detectors", "silence", *bad]) == 1
        assert needle in capsys.readouterr().err


def test_manifest_symlink_escape_abs_path_and_empty_wav(tmp_path: Path, capsys) -> None:
    data = tmp_path / "data"
    data.mkdir()
    outside_manifest = tmp_path / "outside_labels.jsonl"
    outside_manifest.write_text(json.dumps({"file": "a.wav", "end_of_turn": True}) + "\n", encoding="utf-8")
    manifest = data / "labels.jsonl"
    manifest.symlink_to(outside_manifest)
    with pytest.raises(ValueError, match="escapes data_dir"):
        turn_eval.load_examples(data)
    manifest.unlink()

    outside_wav = tmp_path / "abs.wav"
    _write_wav(outside_wav, [8000] * (SAMPLE_RATE * 100 // 1000))
    manifest.write_text(json.dumps({"file": str(outside_wav), "end_of_turn": True}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="relative"):
        turn_eval.load_examples(data)

    empty = data / "eot" / "empty.wav"
    empty.parent.mkdir(parents=True)
    empty.write_bytes(b"")
    manifest.unlink()
    assert turn_eval.main(["--data-dir", str(data), "--detectors", "silence"]) == 1
    err = capsys.readouterr().err
    assert "empty" not in err
    assert "could not decode audio file" in err
