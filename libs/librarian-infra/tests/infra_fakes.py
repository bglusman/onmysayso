"""Test doubles for the doctor: a fake host with no sockets, files or processes."""

from __future__ import annotations

from librarian_infra.probes import FileStat, HttpOutcome, TcpOutcome


class FakeProbes:
    """In-memory stand-in for a host. Every call is recorded, so a test can assert what a check touched."""

    def __init__(self, tcp=None, http=None, files=None, procs=()):
        self.tcp = dict(tcp or {})      # (host, port) -> "" (open) or a failure reason
        self.http = dict(http or {})    # url -> status int, or a failure reason string
        self.files = dict(files or {})  # path -> FileStat
        self.procs = list(procs)
        self.calls: list[tuple] = []

    def tcp_connect(self, host, port, timeout):
        self.calls.append(("tcp", host, port))
        reason = self.tcp.get((host, port), "refused")
        return TcpOutcome(ok=reason == "", reason=reason)

    def http_get(self, url, timeout):
        self.calls.append(("http", url))
        got = self.http.get(url, "refused")
        return HttpOutcome(status=got, reason="") if isinstance(got, int) else HttpOutcome(status=None, reason=got)

    def stat(self, path):
        self.calls.append(("stat", path))
        return self.files.get(path)

    def process_names(self):
        self.calls.append(("ps",))
        return list(self.procs)


def file_stat(mode=0o600, size=10):
    return FileStat(mode=mode, size=size, is_file=True)
