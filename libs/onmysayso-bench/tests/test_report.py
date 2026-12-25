import json

from onmysayso_bench import report


def _row(spike, backend, status, **metrics):
    return {"spike": spike, "backend": backend, "status": status, "metrics": metrics,
            "notes": "n", "license": "mit", "machine": {"chip": "M5"}}


def test_blocked_rows_come_first(tmp_path):
    rows = [_row("a", "ok1", "ok", acc=0.91234), _row("b", "x", "blocked")]
    (tmp_path / "a.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    text = report.render(report.load(tmp_path))
    assert text.index("Blocked or pending") < text.index("## a")
    assert "acc=0.912" in text


def test_bad_json_names_file(tmp_path):
    (tmp_path / "x.jsonl").write_text("{nope")
    try:
        report.load(tmp_path)
    except ValueError as exc:
        assert "x.jsonl:1" in str(exc)
    else:
        raise AssertionError("expected ValueError")
