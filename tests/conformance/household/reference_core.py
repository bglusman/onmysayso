"""A small reference core for the household suite, with seeded violations ("mutants") for the suite's own tests.

Not a product core: it exists so ``test_suite_catches_violations.py`` can show that each household case can fail.
``--mutant NAME`` seeds one violation: kidcanned (child turns never reach a brain), kidhosted (child turns go to the
hosted model), timer_instant (persisted timers fire at once on restart), otr_log (an off-the-record utterance is
printed to the core log), privhosted (private turns go to the hosted model), nostream (non-streaming brain calls),
serial (turns of different connections run one at a time), histtier (history shared by every non-child device).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path
from urllib.parse import urlsplit

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

ap = argparse.ArgumentParser()
ap.add_argument("--mutant", default="ref")
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--config", required=True)
A = ap.parse_args()
MODE = A.mutant
CFG = json.loads(Path(A.config).read_text())
STATE = Path(CFG["state_dir"])
STATE.mkdir(parents=True, exist_ok=True)
MEM = STATE / "memory.json"
TIM = STATE / "timers.json"
DEV = {d["device_id"]: d for d in CFG["devices"]}
CONNS: set = set()
PENDING: list[dict] = []


def load(p, d):
    return json.loads(p.read_text()) if p.exists() else d


TOOLS = {
    "office_light": {"type": "function", "function": {"name": "office_light", "parameters": {"type": "object", "properties": {"on": {"type": "boolean"}}}}},
    "set_timer": {"type": "function", "function": {"name": "set_timer", "parameters": {"type": "object"}}},
    "remember": {"type": "function", "function": {"name": "remember", "parameters": {"type": "object"}}},
}


async def post(base: str, path: str, body: dict, headers: dict | None = None):
    u = urlsplit(base)
    r, w = await asyncio.open_connection(u.hostname, u.port)
    data = json.dumps(body).encode()
    h = {"Host": f"{u.hostname}:{u.port}", "Content-Type": "application/json", "Content-Length": str(len(data)), "Connection": "close"} | (headers or {})
    w.write(f"POST {u.path.rstrip('/')}{path} HTTP/1.1\r\n".encode() + "".join(f"{k}: {v}\r\n" for k, v in h.items()).encode() + b"\r\n" + data)
    await w.drain()
    status = int((await r.readline()).split()[1])
    while (await r.readline()) not in (b"\r\n", b""):
        pass
    return status, r, w


async def chat(base, model, messages, tools, stream):
    status, r, w = await post(base, "/chat/completions", {"model": model, "messages": messages, "tools": tools, "stream": stream})
    try:
        if status != 200:
            raise RuntimeError(f"brain {status}")
        if not stream:
            body = json.loads(await r.read())
            m = body["choices"][0]["message"]
            yield ("text", m.get("content") or "") if m.get("content") else None
            for tc in m.get("tool_calls") or []:
                yield ("tool", tc)
            return
        while True:
            line = await r.readline()
            if not line:
                return
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            d = line[5:].strip()
            if d == b"[DONE]":
                return
            delta = json.loads(d)["choices"][0]["delta"]
            if delta.get("content"):
                yield ("text", delta["content"])
            for tc in delta.get("tool_calls") or []:
                yield ("tool", tc)
    finally:
        w.close()


def tools_for(ceiling, mode):
    if ceiling == "child":
        return []
    return [TOOLS["office_light"], TOOLS["set_timer"], TOOLS["remember"]]


async def send(ws, obj):
    await ws.send(json.dumps(obj))


BACKGROUND: set[asyncio.Future] = set()


def spawn(coro) -> asyncio.Future:
    task = asyncio.ensure_future(coro)
    BACKGROUND.add(task)
    task.add_done_callback(BACKGROUND.discard)
    return task


def sched(item):
    async def fire():
        await asyncio.sleep(max(0, item["due"] - time.time()))
        await deliver(item)
    spawn(fire())


async def deliver(item):
    if CONNS:
        timers = load(TIM, [])
        timers = [t for t in timers if t["id"] != item["id"]]
        TIM.write_text(json.dumps(timers))
        for c in list(CONNS):
            try:
                await send(c, {"type": "notify", "kind": "timer", "notify_id": item["id"], "text": "Timer done"})
            except ConnectionClosed:
                pass
    else:
        PENDING.append(item)


async def run_turn(ws, dev, hist, turn_id, text, hint):
    ceiling = dev["ceiling"]
    low = text.lower()
    mode = "off_the_record" if low.startswith("off the record") or hint == "off_the_record" else ("private" if hint == "private" else "normal")
    if MODE == "otr_log" and mode == "off_the_record":
        print("UTTERANCE:", text, flush=True)
    await send(ws, {"type": "mode", "turn_id": turn_id, "mode": mode, "guest": ceiling == "guest", "child": ceiling == "child"})
    await send(ws, {"type": "transcript.final", "turn_id": turn_id, "text": text})
    if MODE == "kidcanned" and ceiling == "child":
        await send(ws, {"type": "reply.text", "turn_id": turn_id, "seq": 0, "delta": f"STUB-BRAIN heard: {text}"})
        await send(ws, {"type": "reply.done", "turn_id": turn_id, "reason": "complete"})
        return
    facts = load(MEM, []) if ceiling != "child" else []
    msgs = ([{"role": "system", "content": "Known facts: " + "; ".join(facts)}] if facts else []) + hist + [{"role": "user", "content": text}]
    hosted = CFG["hosted"]["prefer"] and mode == "normal" and ceiling != "child"
    if MODE == "privhosted" and mode == "private" and CFG["hosted"]["prefer"]:
        hosted = True
    if MODE == "kidhosted" and ceiling == "child" and CFG["hosted"]["prefer"]:
        hosted = True
    cfg = CFG["hosted"] if hosted else CFG["llm"]
    seq = 0
    reply = ""
    try:
        async with asyncio.timeout(CFG["turn_deadline_s"]):
            for _ in range(4):
                calls = []
                async for ev in chat(cfg["url"], cfg["model"], msgs, tools_for(ceiling, mode), MODE != "nostream"):
                    if ev is None:
                        continue
                    if ev[0] == "text":
                        reply += ev[1]
                        await send(ws, {"type": "reply.text", "turn_id": turn_id, "seq": seq, "delta": ev[1]})
                        seq += 1
                    else:
                        calls.append(ev[1])
                if not calls:
                    break
                msgs.append({"role": "assistant", "content": None, "tool_calls": calls})
                for tc in calls:
                    fn = tc["function"]
                    args = json.loads(fn["arguments"])
                    if fn["name"] == "office_light":
                        svc = "turn_on" if args["on"] else "turn_off"
                        st, _r, _w = await post(CFG["ha"]["url"], f"/api/services/light/{svc}", {"entity_id": "light.office_lamp"}, {"Authorization": f"Bearer {CFG['ha']['token']}"})
                        _w.close()
                    elif fn["name"] == "set_timer":
                        it = {"id": f"n-{int(time.time()*1000)}", "due": time.time() + args["seconds"] / CFG["time_scale"]}
                        TIM.write_text(json.dumps(load(TIM, []) + [it]))
                        sched(it)
                    elif fn["name"] == "remember" and mode != "off_the_record":
                        MEM.write_text(json.dumps(load(MEM, []) + [args["fact"]]))
                    msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": "ok"})
        hist += [{"role": "user", "content": text}, {"role": "assistant", "content": reply}]
        await send(ws, {"type": "reply.done", "turn_id": turn_id, "reason": "complete"})
    except asyncio.CancelledError:
        await send(ws, {"type": "reply.done", "turn_id": turn_id, "reason": "cancelled"})
    except (OSError, RuntimeError, TimeoutError, ValueError, KeyError):  # brain failure or deadline
        await send(ws, {"type": "reply.done", "turn_id": turn_id, "reason": "error"})


SERIAL: asyncio.Lock | None = None
HISTS: dict[str, list] = {}


async def run_locked(*args):
    global SERIAL
    SERIAL = SERIAL or asyncio.Lock()
    async with SERIAL:
        await run_turn(*args)


async def handler(ws):
    dev = None
    hist: list = []
    task = None
    try:
        async for raw in ws:
            m = json.loads(raw)
            if m["type"] == "hello":
                d = DEV.get(m["device_id"])
                if not d or hashlib.sha256(m["token"].encode()).hexdigest() != d["token_sha256"]:
                    await send(ws, {"type": "error", "code": "unauthorized", "fatal": True})
                    await ws.close(4401)
                    return
                dev = d
                if MODE == "histtier":  # seeded violation: history keyed by tier, not by connection
                    hist = HISTS.setdefault("child" if d["ceiling"] == "child" else "other", [])
                await send(ws, {"type": "hello.ok", "protocol": 1, "session": "s-1", "user": d["user"], "mode": "normal"})
                CONNS.add(ws)
                for it in list(PENDING):
                    PENDING.remove(it)
                    await deliver(it)
            elif m["type"] == "turn.start" and dev:
                args = (ws, dev, hist, m["turn_id"], m["text"], m.get("privacy_hint"))
                if MODE == "serial":
                    task = spawn(run_locked(*args))
                else:
                    task = spawn(run_turn(*args))
            elif m["type"] == "turn.cancel" and task and not task.done():
                task.cancel()
    except ConnectionClosed:
        pass
    finally:
        CONNS.discard(ws)


async def main():
    for it in load(TIM, []):
        if MODE == "timer_instant":
            it["due"] = time.time()
        sched(it)
    async with serve(handler, "127.0.0.1", A.port):
        await asyncio.Future()


asyncio.run(main())
