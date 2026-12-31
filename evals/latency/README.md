# Latency measurements

Run `python -m evals.latency.report --check-budget` to check the proposed stage budget. The design's 1,500 ms target and stage allocations are provisional. They do not establish a measured SLO.

The core emits `core_turn` records at INFO and the voice transport emits `voice_turn` records. Both contain numeric timing data and outcomes only. Collect logs from the pinned deployment and run `python -m evals.latency.report CORE_LOG VOICE_LOG`. Keep logs from one host and clock domain when interpreting concurrent overlap. Reports include sample counts, nearest-rank percentiles, a descriptive bootstrap interval and missing stage values as null.

The speech end is estimated from frame arrival and the segmenter's trailing silence. Chunk boundaries can affect this estimate. The first audio target measures the first chunk queued to the transport. It does not prove when a listener heard it. Measure actual playout with the room probe or a recorded call. The LLM stage measures time in LLM calls up to the first token, excluding tool execution. Deterministic replies have no LLM sample. Game-specific model calls are not yet instrumented. Core and voice samples are reported independently, so stage percentiles cannot be added to derive an end-to-end percentile. The synthetic fast-feed harness cannot establish real latency. Run paced calls with concurrent speakers and background load for overlap measurements. Investigate missing or failed turns alongside the success distribution.

The SLO result is null when logs contain failures, cuts, empty turns, invalid records or missing first-audio timings. Overlap is calculated within each voice process lifetime. A spoken gateway error can still count as heard, so inspect core and gateway errors alongside the report.
