"""Port selection (80/443 when allowed and free, else 8790) and optional port-80 redirect.

Uses ``asyncio.start_server`` (listening only; never opens outbound connections) so it stays strictly within the admin app's
listen-only architecture rule.
"""

from __future__ import annotations

import asyncio
import errno
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

log = logging.getLogger("household_admin")

FALLBACK_PORT = 8790
BindStatus = Literal["ok", "in_use", "denied", "error"]


def preferred_ports(*, tls: bool, fallback: int = FALLBACK_PORT) -> list[int]:
    """Preferred listening ports in order: 443 then fallback for TLS; 80 then fallback for plain HTTP."""
    primary = 443 if tls else 80
    return [primary] if primary == fallback else [primary, fallback]


def probe_bind(host: str, port: int) -> BindStatus:
    """Test whether ``host:port`` can be bound right now, then immediately close the listening socket."""
    async def _try() -> BindStatus:
        try:
            srv = await asyncio.start_server(lambda _r, _w: None, host=host, port=port, reuse_address=True)
        except PermissionError:
            return "denied"
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                return "in_use"
            if exc.errno in (errno.EACCES, errno.EPERM):
                return "denied"
            return "error"
        srv.close()
        await srv.wait_closed()
        return "ok"

    return asyncio.run(_try())


@dataclass(frozen=True)
class PortChoice:
    port: int
    tried: list[tuple[int, BindStatus]]


def pick_port(
    host: str,
    *,
    tls: bool,
    fallback: int = FALLBACK_PORT,
    binder: Callable[[str, int], BindStatus] = probe_bind,
) -> PortChoice:
    """Pick the first free, bindable port from ``preferred_ports``. Never takes a port that is in use."""
    tried: list[tuple[int, BindStatus]] = []
    for port in preferred_ports(tls=tls, fallback=fallback):
        status = binder(host, port)
        tried.append((port, status))
        if status == "ok":
            return PortChoice(port=port, tried=tried)
    raise OSError(f"no free port available (tried {', '.join(f'{p}: {s}' for p, s in tried)})")


def _has_ctl(text: str) -> bool:
    return any(ord(c) < 0x20 or ord(c) == 0x7F for c in text)


def redirect_response(raw_request: bytes, *, allowed_hosts: frozenset[str], target_scheme: str, target_port: int) -> bytes:
    """Build a minimal plain-HTTP guide page with NO session, cookies, or scripts. Refuses malformed or foreign Host headers."""
    head, _, _ = raw_request.partition(b"\r\n\r\n")
    if b"\r" in head.replace(b"\r\n", b"") or b"\n" in head.replace(b"\r\n", b""):
        return b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    lines = head.decode("latin-1").split("\r\n")
    if not lines or not lines[0]:
        return b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    parts = lines[0].split(" ")
    if len(parts) < 2:
        return b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    target = parts[1]
    if _has_ctl(target) or not target.startswith("/") or target.startswith("//"):
        target = "/"
    host_header = ""
    for line in lines[1:]:
        name, sep, value = line.partition(":")
        if sep and name.strip().lower() == "host":
            if host_header:
                return b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            host_header = value.strip().lower()
    if not host_header or _has_ctl(host_header):
        return b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    try:
        parsed_host = urlsplit(f"http://{host_header}").hostname
        bare_allowed = {urlsplit(f"http://{h}").hostname or h for h in allowed_hosts}
    except ValueError:
        return b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    if not parsed_host or (host_header not in allowed_hosts and parsed_host not in bare_allowed):
        body = b"This name is not one this program answers to.\n"
        return (
            b"HTTP/1.1 421 Misdirected Request\r\nContent-Type: text/plain; charset=utf-8\r\n"
            + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("latin-1")
            + body
        )
    host_out = f"[{parsed_host}]" if ":" in parsed_host else parsed_host
    default_port = 443 if target_scheme == "https" else 80
    port_suffix = "" if target_port == default_port else f":{target_port}"
    url = f"{target_scheme}://{host_out}{port_suffix}{target}"
    safe_url = url.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    body = (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<title>On My Say-So — Use HTTPS</title></head><body>"
        "<h1>Use HTTPS</h1>"
        "<p>Plain HTTP is not served on the home network, so no session or password is accepted here.</p>"
        f"<p>Continue over encrypted HTTPS at <a href=\"{safe_url}\">{safe_url}</a>.</p>"
        "<p>If your browser warns about a self-signed certificate, compare its SHA-256 fingerprint "
        "with the one shown by running the <code>household-admin code</code> command in a shell on the host.</p>"
        "</body></html>\n"
    ).encode("utf-8")
    return (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: text/html; charset=utf-8\r\n"
        b"Content-Security-Policy: default-src 'none'; frame-ancestors 'none'\r\n"
        b"X-Content-Type-Options: nosniff\r\n"
        b"Cache-Control: no-store\r\n"
        + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("latin-1")
        + body
    )


class RedirectServer:
    """Small background port-80 redirect server pointing allowed names to the main port/scheme."""

    def __init__(self, host: str, *, allowed_hosts: frozenset[str], target_scheme: str, target_port: int, port: int = 80) -> None:
        self.host = host
        self.port = port
        self.allowed_hosts = frozenset(h.lower() for h in allowed_hosts)
        self.target_scheme = target_scheme
        self.target_port = target_port
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_event: asyncio.Event | None = None
        self._thread: threading.Thread | None = None
        self.started = False
        self.error = ""

    def start(self) -> bool:
        ready = threading.Event()

        def _runner() -> None:
            loop = asyncio.new_event_loop()
            self._loop = loop
            asyncio.set_event_loop(loop)
            stop_event = asyncio.Event()
            self._stop_event = stop_event

            async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
                try:
                    data = await asyncio.wait_for(reader.read(8192), timeout=5.0)
                    writer.write(redirect_response(data, allowed_hosts=self.allowed_hosts, target_scheme=self.target_scheme, target_port=self.target_port))
                    await writer.drain()
                except (OSError, TimeoutError):
                    pass
                finally:
                    writer.close()

            async def _serve() -> None:
                try:
                    server = await asyncio.start_server(_handle, host=self.host, port=self.port, reuse_address=True)
                except OSError as exc:
                    self.error = f"could not bind port {self.port} ({exc.strerror or type(exc).__name__})"
                    ready.set()
                    return
                self.started = True
                ready.set()
                try:
                    await stop_event.wait()
                finally:
                    server.close()
                    await server.wait_closed()

            try:
                loop.run_until_complete(_serve())
            finally:
                loop.close()

        self._thread = threading.Thread(target=_runner, name="sayso-redirect-80", daemon=True)
        self._thread.start()
        ready.wait(timeout=3.0)
        return self.started

    def stop(self) -> None:
        if self._loop is not None and self._stop_event is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._stop_event.set)
        if self._thread is not None:
            self._thread.join(timeout=3.0)
