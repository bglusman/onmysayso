"""What a new TLS connection for every model call costs, against keeping one open (#154).

    uv run --all-packages python -m evals.perf.connection

The new-connection times are the product's own client (``household.llm``); the kept ones are the same request sent on one
``http.client`` connection, which the product cannot do today. The server is a local fake with a made-up certificate
behind a proxy that holds every byte back by half the round-trip time.

Not in the numbers: the round trip of the TCP handshake (the local kernel answers it before the proxy can delay it), so a
real new connection costs about one round trip more than shown. Nor DNS, a real server, or a server closing an idle
connection.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import os
import ssl
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2] / "core-py"))

from household import llm

_ANSWER = json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}}]}).encode()
_MESSAGES = [{"role": "user", "content": "why is the sky blue " * 200}]  # about 4 kB, as a prompt with its tools may be


class _Model(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(_ANSWER)))
        self.end_headers()
        self.wfile.write(_ANSWER)

    def log_message(self, format: str, *args: object) -> None:
        return


async def _pass_on(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, delay: float) -> None:
    loop = asyncio.get_running_loop()
    held: asyncio.Queue[tuple[float, bytes]] = asyncio.Queue()

    async def send() -> None:
        while True:
            due, data = await held.get()
            await asyncio.sleep(max(0.0, due - loop.time()))
            if not data:
                break
            writer.write(data)
        writer.close()

    sender = asyncio.create_task(send())
    try:
        while data := await reader.read(65536):
            held.put_nowait((loop.time() + delay, data))
    except ConnectionError:
        pass
    held.put_nowait((loop.time() + delay, b""))
    await sender


@contextmanager
def _server(work: Path, rtt_s: float, accepted: list[None]) -> Iterator[int]:
    """The HTTPS fake behind the delaying proxy; yields the proxy's port and counts its connections in ``accepted``."""
    cert, key = work / "cert.pem", work / "key.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=localhost",
                    "-addext", "subjectAltName=DNS:localhost", "-keyout", str(key), "-out", str(cert)],
                   check=True, capture_output=True)
    model = ThreadingHTTPServer(("127.0.0.1", 0), _Model)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(cert, key)
    model.socket = context.wrap_socket(model.socket, server_side=True)
    threading.Thread(target=model.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()

    open_now: set[asyncio.Task[None]] = set()

    async def through(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        accepted.append(None)
        task = asyncio.current_task()
        assert task is not None
        open_now.add(task)
        there_reader, there_writer = await asyncio.open_connection("127.0.0.1", model.server_address[1])
        await asyncio.gather(_pass_on(reader, there_writer, rtt_s / 2), _pass_on(there_reader, writer, rtt_s / 2))

    proxy = asyncio.run_coroutine_threadsafe(asyncio.start_server(through, "127.0.0.1", 0), loop).result(10)
    async def finish() -> None:
        proxy.close()
        await asyncio.wait_for(asyncio.gather(*open_now), 10)  # both ends have closed theirs: let the last bytes through

    try:
        yield proxy.sockets[0].getsockname()[1]
    finally:
        asyncio.run_coroutine_threadsafe(finish(), loop).result(20)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(10)
        model.shutdown()
        model.server_close()


def measure(rtt_ms: float, calls: int) -> dict[str, float]:
    """Median ms of one model call with a new connection and with a kept one, and how many connections each made."""
    accepted: list[None] = []
    before = os.environ.get("SSL_CERT_FILE")
    with tempfile.TemporaryDirectory() as tmp, _server(Path(tmp), rtt_ms / 1000, accepted) as port:
        os.environ["SSL_CERT_FILE"] = str(Path(tmp) / "cert.pem")
        llm._tls_context.cache_clear()  # it must trust the made-up certificate, and forget it afterwards
        try:
            chat = llm.AbortableOpenAIToolChat("fake", f"https://localhost:{port}/v1", timeout=20)

            def new() -> None:
                list(chat.chat(_MESSAGES, []))

            new()  # the first one reads the certificate store
            fresh = _times(new, calls)
            fresh_connections = len(accepted) - 1

            kept = http.client.HTTPSConnection("localhost", port, timeout=20, context=llm._tls_context())
            payload = json.dumps({"model": "fake", "messages": _MESSAGES, "stream": True}).encode()

            def again() -> None:
                kept.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
                kept.getresponse().read()

            start = len(accepted)
            again()  # opens it
            reused = _times(again, calls)
            kept_connections = len(accepted) - start
            kept.close()
        finally:
            llm._tls_context.cache_clear()
            if before is None:
                del os.environ["SSL_CERT_FILE"]
            else:
                os.environ["SSL_CERT_FILE"] = before
    return {"new_ms": statistics.median(fresh), "kept_ms": statistics.median(reused),
            "new_connections_per_call": fresh_connections / calls, "kept_connections": kept_connections}


def _times(call: Callable[[], None], calls: int) -> list[float]:
    found = []
    for _ in range(calls):
        start = time.perf_counter()
        call()
        found.append((time.perf_counter() - start) * 1000)
    return found


def main() -> None:
    print("round trip ms   new connection ms   kept connection ms   difference ms")
    for rtt in (0, 20, 80, 150):
        r = measure(rtt, 20)
        print(f"{rtt:13d}{r['new_ms']:20.1f}{r['kept_ms']:21.1f}{r['new_ms'] - r['kept_ms']:16.1f}")


if __name__ == "__main__":
    main()
