"""--engine gemini-live: the whole turn goes to Gemini Live (audio in, audio out) instead of the cascade.

Reuses the raw websocket Session and URL from librarian_providers.gemini_live. Tool calls go through the same
TimerManager and office-light allowlist as the cascade. Privacy rules do not apply on this engine (Gemini
Live is an explicit per-device mode); audio leaves the house to Google.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from typing import Any

import numpy as np

from librarian_tools.ha import AllowlistError
from librarian_tools.logic import describe_duration
from ptt_demo.pipeline import Assistant, TurnLog

SYSTEM = ("You are Librarian, a concise household voice assistant. Reply in one or two short spoken sentences. "
          "Use set_office_light to turn the office light on or off, and set_timer for timers. "
          "You can only control the office light.")
TOOLS = [{"function_declarations": [
    {"name": "set_office_light", "description": "Turn the office light on or off.",
     "parameters": {"type": "object", "properties": {"on": {"type": "boolean"}}, "required": ["on"]}},
    {"name": "set_timer", "description": "Start a countdown timer.",
     "parameters": {"type": "object", "properties": {"seconds": {"type": "integer"}}, "required": ["seconds"]}}]}]


def _tool(asst: Assistant, name: str, args: dict[str, Any], t: TurnLog) -> str:
    try:
        if name == "set_office_light":
            call = asst.c.ha.light(asst.c.ha.office_light_id(), bool(args.get("on")))
            return "ok (dry run)" if call["dry_run"] else "ok"
        if name == "set_timer":
            s = int(args.get("seconds", 0))
            if s <= 0:
                return "error: need a positive duration"
            asst.timers.set(s)
            return f"timer set for {describe_duration(s)}"
    except AllowlistError as e:
        t.notes.append(f"allowlist refused: {e}")
        return "error: not allowed"
    return f"error: unknown tool {name}"


async def _turn(asst: Assistant, audio: np.ndarray, t: TurnLog, t_release: float) -> None:
    import websockets

    from librarian_providers.gemini_live import MODEL, URL, Session
    setup = {"setup": {"model": f"models/{MODEL}", "generationConfig": {"responseModalities": ["AUDIO"]},
                       "systemInstruction": {"parts": [{"text": SYSTEM}]}, "tools": TOOLS,
                       "inputAudioTranscription": {}, "outputAudioTranscription": {},
                       # Push-to-talk: we mark the turn ourselves instead of relying on server VAD.
                       "realtimeInputConfig": {"automaticActivityDetection": {"disabled": True}}}}
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
    asst.c.sink.start(24000)
    try:
        async with websockets.connect(URL, additional_headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                                      max_size=None) as ws:
            s = Session(ws)
            await s.send(setup)
            json.loads(await ws.recv())["setupComplete"]
            step = 16000 * 2 // 10
            await s.send({"realtimeInput": {"activityStart": {}}})
            for i in range(0, len(pcm), step):  # recorded already: send as fast as the socket takes it
                await s.audio(pcm[i:i + step])
            await s.send({"realtimeInput": {"activityEnd": {}}})
            t_sent = time.perf_counter()
            async for raw in ws:
                msg = json.loads(raw)
                if "toolCall" in msg:
                    resps = []
                    for fc in msg["toolCall"].get("functionCalls", []):
                        res = _tool(asst, fc["name"], fc.get("args", {}), t)
                        t.notes.append(f"tool {fc['name']}({fc.get('args')}) -> {res}")
                        resps.append({"id": fc.get("id"), "name": fc["name"], "response": {"result": res}})
                    await s.send({"toolResponse": {"functionResponses": resps}})
                sc = msg.get("serverContent")
                if not sc:
                    continue
                t.transcript += sc.get("inputTranscription", {}).get("text", "")
                t.reply += sc.get("outputTranscription", {}).get("text", "")
                for p in sc.get("modelTurn", {}).get("parts", []):
                    if b := p.get("inlineData", {}).get("data"):
                        if "total_first_audio" not in t.ms:
                            now = time.perf_counter()
                            t.ms["total_first_audio"] = (now - t_release) * 1000
                            t.ms["first_token"] = (now - t_sent) * 1000
                        asst.c.sink.write(np.frombuffer(base64.b64decode(b), "<i2").astype(np.float32) / 32768)
                if sc.get("turnComplete") and "total_first_audio" in t.ms:
                    break
    finally:
        asst.c.sink.finish(t.tag)


def live_turn(asst: Assistant, audio: np.ndarray, tag: str, t_release: float | None = None) -> TurnLog:
    t_release = t_release or time.perf_counter()
    t = TurnLog(tag, action="gemini-live", route={"used": "gemini-live"})
    try:
        with asst.speak_lock:
            asyncio.run(asyncio.wait_for(_turn(asst, audio, t, t_release), timeout=40))
    except Exception as e:  # noqa: BLE001 - fallback stage, error logged
        t.notes.append(f"gemini-live failed: {type(e).__name__}: {str(e)[:150]}")
        t.reply = asst.speak(["Sorry, Gemini Live isn't answering."], tag, t_release, t)
    t.command = t.transcript.strip()
    return asst._done(t)
