"""Scripted end-to-end check through HA's conversation API (run on the LAN, after the HA changes are applied).

    HOME_ASSISTANT_URL=http://<ha-host>:8123 HOME_ASSISTANT_TOKEN=... uv run python apps/ha-voice-shim/e2e_check.py [--out results.json]

By default it only sends read-only sentences (a general question, temperatures, which lights are on, a follow-up). The
cases that switch a light need `--actuate --light <entity_id>` and a target the owner has approved.

Sends a few sentences to /api/conversation/process, prints reply, latency and the pass/fail of each expectation,
and restores the office light to its starting state. The token is read from the environment and never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request

from ha_voice_shim.server import EMPTY, UNAVAILABLE

OFFICE = ""  # set by --light; no default on purpose, so nothing real is switched by accident
# (sentence, kind, light state expected afterwards or None). Direct sentences go to HA's built-in agent (local
# intents and the Apple TV conversation trigger); llm sentences go to the Librarian agent. A pipeline with
# prefer_local_intents tries the first and falls back to the second; REST cannot run a pipeline, so the two
# stages are exercised separately here.
AGENTS = {"direct": "conversation.home_assistant", "llm": "conversation.librarian"}
# (sentence, kind, light state expected afterwards or None, regex the spoken reply must match or None, continues the
# previous sentence's conversation). Cases with a light state switch it; the rest are read-only.
SCRIPT_SENTENCES = {"open Foo on the Apple TV"}
CASES = [
    ("turn on the lights in the office", "direct", "on", None, False),
    ("turn off the lights in the office", "direct", "off", None, False),
    ("open Foo on the Apple TV", "direct", None, None, False),
    ("it's dark in the office", "llm", "on", None, False),
    ("what is the capital of France", "llm", None, "Paris", False),
    ("what is the temperature in the living room", "llm", None, r"\d", False),
    ("which lights are on in the kitchen", "llm", None, None, False),
    ("and in the living room", "llm", None, None, True),  # needs the previous turn: tests that history is forwarded
]


def call(method: str, path: str, body: dict | None = None, timeout: float = 90.0):
    req = urllib.request.Request(os.environ["HOME_ASSISTANT_URL"] + path, json.dumps(body).encode() if body is not None else None, method=method,
                                 headers={"Authorization": f"Bearer {os.environ['HOME_ASSISTANT_TOKEN']}",
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def light_state() -> str:
    return call("GET", f"/api/states/{OFFICE}")["state"]


def wait_for_light(want: str, seconds: float = 4.0) -> str:
    """The light entity can lag the service call by a moment; poll briefly."""
    end = time.time() + seconds
    while (s := light_state()) != want and time.time() < end:
        time.sleep(0.3)
    return s


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out")
    p.add_argument("--scripts", action="store_true", help="also run the sentence that triggers the Apple TV script (an unknown app, so no device moves)")
    p.add_argument("--actuate", action="store_true", help="also run the cases that switch a light")
    p.add_argument("--light", help="light entity the actuating cases may switch (their sentences name the office)")
    a = p.parse_args()
    global OFFICE
    if a.actuate:
        if not a.light:
            p.error("--actuate needs --light <entity_id>")
        OFFICE = a.light
    cases = [c for c in CASES if (a.actuate or c[2] is None) and (a.scripts or c[0] not in SCRIPT_SENTENCES)]
    conv_id = None
    start = light_state() if a.actuate else None
    rows, ok_all = [], True
    try:
        for text, kind, want, pattern, follow in cases:
            t = time.time()
            r = call("POST", "/api/conversation/process", {"text": text, "language": "en", "agent_id": AGENTS[kind],
                                                              **({"conversation_id": conv_id} if follow and conv_id else {})})
            conv_id = r.get("conversation_id")
            dt = time.time() - t
            speech = (r.get("response", {}).get("speech", {}).get("plain", {}) or {}).get("speech", "")
            rtype = r.get("response", {}).get("response_type")
            after = wait_for_light(want) if want else None
            ok = rtype != "error" and speech not in (UNAVAILABLE, EMPTY) and (want is None or after == want) \
                and (pattern is None or re.search(pattern, speech) is not None)
            ok_all &= ok
            rows.append({"text": text, "kind": kind, "seconds": round(dt, 2), "response_type": rtype, "speech": speech, "light_after": after, "ok": ok})
            print(f"{'ok  ' if ok else 'FAIL'} {dt:5.1f}s [{kind}] {text!r} -> {rtype}: {speech!r}")
    finally:
        if a.actuate and start in ("on", "off") and light_state() != start:
            call("POST", f"/api/services/light/turn_{start}", {"entity_id": OFFICE})
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=1)
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
