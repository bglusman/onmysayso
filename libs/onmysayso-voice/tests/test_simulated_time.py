"""The made-up clock of ``run_simulated`` belongs to the thread that runs the loop."""

import threading
import time

from onmysayso_voice.transport.fake import run_simulated


def test_another_thread_keeps_the_real_clock():
    """A thread that waits by the clock (the repeat runner's stall does) would wait for ever on one that only the loop moves."""
    moved: list[float] = []

    def read_twice() -> None:
        for clock in (time.monotonic, time.perf_counter):
            before = clock()
            threading.Event().wait(0.05)
            moved.append(clock() - before)

    async def case() -> float:
        before = time.monotonic()
        thread = threading.Thread(target=read_twice)
        thread.start()
        thread.join()
        return time.monotonic() - before

    assert run_simulated(case()) == 0  # this thread's clock is the made-up one: nothing slept, so no time passed
    assert len(moved) == 2 and all(m >= 0.03 for m in moved)
