"""``python -m ptt_demo.probe``: list Go models and check each tool-chat client answers a tool call."""

from __future__ import annotations

import os
import sys
import time

from librarian_tools.agent import GoToolChat, OllamaToolChat, OpenAIToolChat


def probe() -> int:
    """List Go models and check tool calling on the hosted and local clients (one tiny call each)."""
    from ptt_demo.backends import STUDIO, STUDIO_MODEL, studio_key
    from librarian_providers.opencode_go import OpenCodeGo
    tool = [{"type": "function", "function": {"name": "get_time", "description": "Current time",
                                               "parameters": {"type": "object", "properties": {}}}}]
    msgs = [{"role": "system", "content": "Use tools when useful."}, {"role": "user", "content": "What time is it?"}]
    try:
        models = OpenCodeGo(timeout=20, retries=1).models()
        print(f"{time.strftime('%Y-%m-%d')} Go /models ({len(models)}): {', '.join(sorted(models))}")
    except Exception as e:  # noqa: BLE001 - probe output
        print(f"Go /models failed: {type(e).__name__}: {e}")
    cands = [*(GoToolChat(m) for m in os.environ.get("PROBE_GO_MODELS", "claude-haiku-5-5").split(",")),
             OpenAIToolChat(STUDIO_MODEL, STUDIO, studio_key()), OllamaToolChat("qwen3.8:27b-q4_K_M")]
    for c in cands:
        t0 = time.perf_counter()
        try:
            evs = list(c.chat(msgs, tool))
            calls = [v for k, v in evs if k == "tool_calls"]
            print(f"{c.name}: tools={'YES' if calls else 'no call'} {calls[:1]} "
                  f"text={''.join(v for k, v in evs if k == 'text')[:60]!r} {(time.perf_counter() - t0) * 1000:.0f} ms")
        except Exception as e:  # noqa: BLE001 - probe output
            print(f"{c.name}: FAILED {type(e).__name__}: {str(e)[:200]}")
    return 0


if __name__ == "__main__":
    sys.exit(probe())
