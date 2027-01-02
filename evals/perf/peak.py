"""Run a script and write the peak resident memory of the process when it ends: ``python -m evals.perf.peak OUT SCRIPT [ARG...]``."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

from onmysayso_bench.results import read_peak_memory_gb


def peak_mb() -> float:
    try:  # Linux: ru_maxrss would also count what the parent held when it started this process, VmHWM does not
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    gb = read_peak_memory_gb()
    if gb is None:
        raise RuntimeError("this system does not report peak memory")
    return gb * 1024


def main() -> None:
    out, script = Path(sys.argv[1]), sys.argv[2]
    sys.argv = sys.argv[2:]
    sys.path.insert(0, str(Path(script).resolve().parent))
    try:
        runpy.run_path(script, run_name="__main__")
    except KeyboardInterrupt:  # how the harness stops the core: its server hands the signal on once it has shut down
        pass
    finally:
        out.write_text(f"{peak_mb():.1f}")


if __name__ == "__main__":
    main()
