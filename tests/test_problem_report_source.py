"""``onmysayso report`` recognizes log lines by reading this repository's own source: it must still find them."""

from pathlib import Path

from onmysayso_infra import report_logs

ROOT = Path(__file__).resolve().parents[1]


def test_the_cores_log_lines_and_tools_are_found_in_the_source():
    source = report_logs.read_source(ROOT)
    reader = report_logs.Reader(source, numbers=False)
    reader.feed([(None, "WARNING household.request_log: request log write failed: OSError")])
    assert [(e.module, e.text) for e in reader.out.entries.values()] == [("household/request_log.py",
                                                                          "request log write failed: %s")]
    assert {"set_timer", "weather"} <= source.tools and "BrainError" in source.exceptions
