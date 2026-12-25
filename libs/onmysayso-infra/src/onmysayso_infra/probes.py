"""Read-only probes: the only module of this lib that opens connections. There is no write, no read of a file's
content and no command beyond a fixed process listing, so a check cannot change a host or see a secret."""

from __future__ import annotations

import errno
import http.client
import os
import socket
import ssl
import stat as statmod
import subprocess
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlsplit


@dataclass(frozen=True)
class TcpOutcome:
    ok: bool
    reason: str = ""      # "" | refused | timeout | unreachable | error


@dataclass(frozen=True)
class HttpOutcome:
    status: int | None
    reason: str = ""      # "" | refused | timeout | unreachable | error


@dataclass(frozen=True)
class FileStat:
    mode: int
    size: int
    is_file: bool


class Probes(Protocol):
    def tcp_connect(self, host: str, port: int, timeout: float) -> TcpOutcome: ...
    def tcp_connect_on_host(self, host: str, port: int, timeout: float) -> TcpOutcome: ...   # a connect made FROM the host (loopback-only services)
    def http_get(self, url: str, timeout: float) -> HttpOutcome: ...
    def http_get_on_host(self, url: str, timeout: float) -> HttpOutcome: ...   # a GET made FROM the host (loopback-only services)
    def stat(self, path: str) -> FileStat | None: ...
    def process_names(self) -> list[str]: ...


def _reason(e: BaseException) -> str:
    if isinstance(e, (socket.timeout, TimeoutError)):
        return "timeout"
    if isinstance(e, ConnectionRefusedError):
        return "refused"
    if isinstance(e, socket.gaierror) or (isinstance(e, OSError) and e.errno in (errno.EHOSTUNREACH, errno.ENETUNREACH,
                                                                                 errno.EHOSTDOWN)):
        return "unreachable"
    return "error"


class LocalProbes:
    """Probes run from this machine. `ps_argv` is the process listing command (a seam for tests)."""

    def __init__(self, ps_argv: tuple[str, ...] = ("ps", "-A", "-o", "comm=")) -> None:
        self._ps = ps_argv

    def tcp_connect(self, host: str, port: int, timeout: float) -> TcpOutcome:
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return TcpOutcome(True)
        except OSError as e:
            return TcpOutcome(False, _reason(e))

    def tcp_connect_on_host(self, host: str, port: int, timeout: float) -> TcpOutcome:
        return self.tcp_connect(host, port, timeout)   # this machine is the host

    def http_get(self, url: str, timeout: float) -> HttpOutcome:
        """One GET; the status is returned and the body is never read. A redirect is reported, not followed, and no
        header is sent beyond the defaults, so no credential can travel with it. TLS is always verified."""
        u = urlsplit(url)
        if u.scheme not in ("http", "https") or not u.hostname:
            return HttpOutcome(None, "error")
        cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        kw = {"context": ssl.create_default_context()} if u.scheme == "https" else {}
        conn = cls(u.hostname, u.port, timeout=timeout, **kw)  # type: ignore[arg-type]
        try:
            conn.request("GET", (u.path or "/") + (f"?{u.query}" if u.query else ""))
            return HttpOutcome(conn.getresponse().status)
        except (OSError, http.client.HTTPException) as e:
            return HttpOutcome(None, _reason(e))
        finally:
            conn.close()

    def http_get_on_host(self, url: str, timeout: float) -> HttpOutcome:
        return self.http_get(url, timeout)   # this machine is the host

    def stat(self, path: str) -> FileStat | None:
        try:
            st = os.stat(path)
        except OSError:
            return None
        return FileStat(mode=st.st_mode, size=st.st_size, is_file=statmod.S_ISREG(st.st_mode))

    def process_names(self) -> list[str]:
        try:
            out = subprocess.run(self._ps, capture_output=True, text=True, timeout=5, check=False).stdout
        except (OSError, subprocess.TimeoutExpired):
            return []
        return [os.path.basename(line.strip()) for line in out.splitlines() if line.strip()]
