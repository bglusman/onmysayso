"""One real uvicorn server on a loopback port and a real WebSocket client: the in-process tests do not cover
uvicorn's own handshake, the 403 for a refused upgrade, or its frame size cap."""

import asyncio
import json

import uvicorn
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus
from web_client.__main__ import MAX_WS_BYTES
from web_client.server import create_app
from ws_harness import CAPS, fast_config, run


async def serve():
    cfg = fast_config(allowed_origins=frozenset({"http://localhost:8765"}))
    server = uvicorn.Server(uvicorn.Config(create_app(cfg), host="127.0.0.1", port=0, log_level="error",
                                           access_log=False, ws_max_size=MAX_WS_BYTES))
    task = asyncio.create_task(server.serve())
    while not server.started:  # noqa: ASYNC110 - uvicorn sets `started` on this loop; there is no Event to await
        await asyncio.sleep(0.01)
    return server, task, server.servers[0].sockets[0].getsockname()[1]


def hello(token="mock-alice-token"):
    return json.dumps({"type": "hello", "protocol": 1, "device_id": "web-alice", "token": token,
                       "client_kind": "web", "capabilities": CAPS})


def test_a_real_client_completes_a_text_turn_and_is_refused_from_a_bad_origin():
    async def case():
        server, task, port = await serve()
        try:
            url = f"ws://127.0.0.1:{port}/ws"
            async with connect(url, origin="http://localhost:8765") as ws:
                await ws.send(hello())
                assert json.loads(await ws.recv())["type"] == "hello.ok"
                await ws.send(json.dumps({"type": "turn.start", "turn_id": "t1", "input": "text", "text": "hi"}))
                audio = 0
                while True:
                    ev = await ws.recv()
                    if isinstance(ev, bytes):
                        audio += len(ev)
                    elif json.loads(ev)["type"] == "reply.done":
                        break
                assert audio == 24000
            for target, origin in ((url, "https://evil.example"), (url + "?token=mock-alice-token", "http://localhost:8765")):
                try:
                    async with connect(target, origin=origin):
                        raise AssertionError("upgrade should have been refused")
                except InvalidStatus as e:
                    assert e.response.status_code == 403
            async with connect(url, origin="http://localhost:8765") as ws:  # bad token: fatal error then close 4401
                await ws.send(hello("nope-nope"))
                assert json.loads(await ws.recv())["code"] == "unauthorized"
                try:
                    await ws.recv()
                except ConnectionClosed as e:
                    assert e.rcvd.code == 4401
        finally:
            server.should_exit = True
            await task
    run(case())
