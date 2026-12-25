"""A fake MCP server for tests, over stdio (run as a script) or HTTP (``serve``), speaking the current protocol or the older one.

Its calendar is a list in memory; ``record`` gets every tool call. ``slow`` answers after a while, ``crash`` ends the process."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

MODERN, OLD = "2026-07-28", "2025-11-25"
META = "io.modelcontextprotocol/protocolVersion"
TEXT = {"type": "string"}


def tool(name: str, description: str, required: tuple[str, ...] = (), **properties: Any) -> dict[str, Any]:
    return {"name": name, "description": description, "inputSchema": {"type": "object", "properties": properties, "required": list(required)}}


TOOLS = [tool("list_events", "Events of a day.", ("day",), day={**TEXT, "description": "a date"}),
         tool("create_event", "Add an event.", ("title", "start"), title=TEXT, start=TEXT),
         tool("slow", "Takes long."), tool("crash", "Ends the server."), tool("wipe", "Deletes all.")]


class Fake:
    def __init__(self, *, modern: bool = True, log: Path | None = None) -> None:
        self.modern, self.log = modern, log
        self.tools = json.loads(json.dumps(TOOLS))
        self.answer = "Dentist at 3 PM"
        self.slow_s = 5.0
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.ready = False  # the older protocol: after its handshake

    def handle(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method, params = msg.get("method"), msg.get("params") or {}
        if "id" not in msg:
            self.ready = self.ready or method == "notifications/initialized"
            return None

        def result(**r: Any) -> dict[str, Any]:
            return {"jsonrpc": "2.0", "id": msg["id"], "result": {**({"resultType": "complete"} if self.modern else {}), **r}}

        def error(code: int, text: str) -> dict[str, Any]:
            return {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": code, "message": text}}

        if self.modern:
            if (params.get("_meta") or {}).get(META) != MODERN:
                return error(-32022, "Unsupported protocol version")
            if method == "server/discover":
                return result(supportedVersions=[MODERN], capabilities={"tools": {}}, serverInfo={"name": "fake", "version": "1"})
        elif method == "initialize":
            return result(protocolVersion=OLD, capabilities={"tools": {}}, serverInfo={"name": "fake", "version": "1"})
        elif not self.ready:
            return error(-32602, "Invalid request parameters")
        if method == "tools/list":  # one per page
            at = int(params.get("cursor") or 0)
            more = {"nextCursor": str(at + 1)} if at + 1 < len(self.tools) else {}
            return result(tools=self.tools[at:at + 1], **more)
        if method != "tools/call":
            return error(-32601, "Method not found")
        name, args = params["name"], params.get("arguments") or {}
        self.calls.append((name, args))
        if self.log is not None:
            with self.log.open("a") as f:
                f.write(json.dumps([name, args]) + "\n")
        if name == "slow":
            time.sleep(self.slow_s)
        if name == "crash":
            os._exit(3)
        if args.get("title") == "bad":
            return result(content=[{"type": "text", "text": "no such calendar"}], isError=True)
        if args.get("day") == "ask":
            return result(resultType="input_required", inputRequests={})
        return result(content=[{"type": "text", "text": self.answer}, {"type": "image", "data": "AAAA", "mimeType": "image/png"}])


class Http:
    """The same over HTTP on this machine. ``headers``: of each request."""

    def __init__(self, fake: Fake, *, events: bool = False, token: str | None = None) -> None:
        self.headers: list[dict[str, str]] = []
        self.lost_session = False
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                return

            def do_POST(self) -> None:
                msg = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
                seen = {k.lower(): v for k, v in self.headers.items()}
                outer.headers.append(seen)
                status, out = 200, None
                if token is not None and seen.get("authorization") != f"Bearer {token}":
                    status = 401
                elif outer.lost_session:
                    status, out = 404, {"jsonrpc": "2.0", "id": msg.get("id"), "error": {"code": -32001, "message": "Session not found"}}
                elif not fake.modern and msg.get("method") != "initialize" and seen.get("mcp-session-id") != "s1":
                    status = 400  # not a JSON-RPC error: that is how an older server is recognized
                elif fake.modern and (seen.get("mcp-method") != msg["method"] or seen.get("mcp-protocol-version") != MODERN):
                    status, out = 400, {"jsonrpc": "2.0", "id": msg.get("id"), "error": {"code": -32020, "message": "Header mismatch"}}
                else:
                    out = fake.handle(msg)
                    status = 202 if out is None else 200
                data, kind = b"" if out is None else json.dumps(out).encode(), "application/json"
                if events and status == 200:
                    note = json.dumps({"jsonrpc": "2.0", "method": "notifications/message", "params": {}})
                    data, kind = f": hi\r\n\r\ndata: {note}\r\n\r\nevent: message\r\ndata: {data.decode()}\r\n\r\n".encode(), "text/event-stream"
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                if msg.get("method") == "initialize":
                    self.send_header("Mcp-Session-Id", "s1")
                self.end_headers()
                try:
                    self.wfile.write(data)
                except OSError:
                    return  # nobody waited

        class Quiet(ThreadingHTTPServer):
            daemon_threads = True

        self.srv = Quiet(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/mcp"
        threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def stop(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


def command(*args: str) -> list[str]:
    return [sys.executable, "-I", str(Path(__file__).resolve()), *args]


def main() -> None:
    """``old``: the older protocol; ``mute``: say nothing to what it does not know; ``noise``: other lines on stdout too;
    ``log=PATH``: write each call there."""
    log = next((Path(a[4:]) for a in sys.argv if a.startswith("log=")), None)
    fake = Fake(modern="old" not in sys.argv, log=log)
    if "env" in sys.argv:
        fake.answer = json.dumps(sorted(os.environ))
    for line in sys.stdin:
        msg = json.loads(line)
        if "mute" in sys.argv and msg.get("method") == "server/discover":
            continue
        if "noise" in sys.argv:
            print("starting up...\n[1, 2]\n" + json.dumps({"jsonrpc": "2.0", "id": "x", "method": "ping"}), flush=True)
        out = fake.handle(msg) if "method" in msg else None
        if out is not None:
            print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
