"""Seeded violations: the Python mock with one rule broken, served on loopback. The suite must fail on each.

    python fake_servers.py loosen PORT        # a client's "normal" hint overrides the derived mode, guest and child
    python fake_servers.py query_string PORT  # the query string is dropped, so a token in the URL is accepted
    python fake_servers.py lax_auth PORT      # any valid device token is accepted for any device id
    python fake_servers.py leak_log PORT      # logs the hello token at INFO
    python fake_servers.py leak_print PORT    # print()s the hello token (buffered when stdout is a file)
    python fake_servers.py hello_only PORT    # answers hello.ok, then nothing at all (no replies, no errors, no close)
"""

from __future__ import annotations

import json
import logging
import sys

import uvicorn
from web_client.__main__ import MAX_WS_BYTES, build_config
from web_client.server import create_app


def loosening(app):
    """Treat ``privacy_hint: normal`` as an order: later ``mode`` messages are rewritten to the loosest state."""
    async def wrapped(scope, receive, send):
        if scope["type"] != "websocket":
            return await app(scope, receive, send)
        loose = False

        async def recv():
            nonlocal loose
            ev = await receive()
            if ev.get("text") and '"privacy_hint"' in ev["text"]:
                loose = json.loads(ev["text"]).get("privacy_hint") == "normal"
            return ev

        async def out(ev):
            if loose and ev.get("text") and json.loads(ev["text"]).get("type") == "mode":
                msg = json.loads(ev["text"]) | {"mode": "normal", "guest": False, "child": False}
                ev = ev | {"text": json.dumps(msg)}
            await send(ev)

        await app(scope, recv, out)
    return wrapped


def dropping_query(app):
    async def wrapped(scope, receive, send):
        if scope["type"] == "websocket":
            scope = dict(scope, query_string=b"")
        await app(scope, receive, send)
    return wrapped


def hello_only(app):
    """Let the handshake and the first server message (hello.ok) through; swallow everything the server sends after."""
    async def wrapped(scope, receive, send):
        if scope["type"] != "websocket":
            return await app(scope, receive, send)
        sent = 0

        async def out(ev):
            nonlocal sent
            if ev["type"] == "websocket.send":
                sent += 1
                if sent > 1:
                    return
            elif ev["type"] == "websocket.close" and sent >= 1:
                return
            await send(ev)

        await app(scope, receive, out)
    return wrapped


def seeing_hello(app, on_hello):
    """Call ``on_hello(msg) -> msg`` on every client hello (the parsed JSON); the result is what the server gets."""
    async def wrapped(scope, receive, send):
        if scope["type"] != "websocket":
            return await app(scope, receive, send)

        async def recv():
            ev = await receive()
            if ev.get("text") and '"hello"' in ev["text"]:
                try:
                    msg = json.loads(ev["text"])
                except ValueError:
                    return ev
                if isinstance(msg, dict) and msg.get("type") == "hello":
                    ev = ev | {"text": json.dumps(on_hello(msg))}
            return ev

        await app(scope, recv, send)
    return wrapped


VALID_TOKENS = {"mock-alice-token": "web-alice", "mock-kitchen-token": "web-kitchen", "mock-kid-token": "web-kid"}


def lax_auth(app):
    """Authenticate the token alone: the device id is replaced by the token's own device, so A's token opens B."""
    return seeing_hello(app, lambda msg: msg | ({"device_id": VALID_TOKENS[msg["token"]]} if msg.get("token") in VALID_TOKENS else {}))


def leak_log(app):
    def on_hello(msg):
        logging.getLogger("web_client").info("hello token=%s", msg.get("token"))
        return msg
    return seeing_hello(app, on_hello)


def leak_print(app):
    def on_hello(msg):
        print(f"hello token={msg.get('token')}")  # no flush: block-buffered into a log file until the process exits
        return msg
    return seeing_hello(app, on_hello)


FAKES = {"loosen": loosening, "query_string": dropping_query, "hello_only": hello_only, "lax_auth": lax_auth,
         "leak_log": leak_log, "leak_print": leak_print}


def main(kind: str, port: int) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    app = FAKES[kind](create_app(build_config("127.0.0.1", port, [], 60.0)))
    uvicorn.run(app, host="127.0.0.1", port=port, access_log=False, log_level="warning", ws_max_size=MAX_WS_BYTES)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
