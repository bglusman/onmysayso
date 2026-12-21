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

    def tcp_connect_on_host(self, host, port, timeout):
        self.calls.append(("tcp-on-host", host, port))
        reason = self.tcp.get((host, port), "refused")
        return TcpOutcome(ok=reason == "", reason=reason)

    def http_get(self, url, timeout):
        self.calls.append(("http", url))
        got = self.http.get(url, "refused")
        return HttpOutcome(status=got, reason="") if isinstance(got, int) else HttpOutcome(status=None, reason=got)

    def http_get_on_host(self, url, timeout):
        self.calls.append(("http-on-host", url))
        return self.http_get(url, timeout)

    def stat(self, path):
        self.calls.append(("stat", path))
        return self.files.get(path)

    def process_names(self):
        self.calls.append(("ps",))
        return list(self.procs)


def file_stat(mode=0o600, size=10):
    return FileStat(mode=mode, size=size, is_file=True)


def local_ssh_runner(calls=None):
    """Stands in for ssh: runs the remote command string with the local sh, as sshd would; `stat -c` (GNU only) is
    answered from Python. `true` (the reachability ping) succeeds. Records each argv in `calls`."""
    import os
    import shlex
    import subprocess

    from librarian_infra.ssh_transport import RunResult

    def run(argv, timeout, input=None):
        if calls is not None:
            calls.append(list(argv))
        remote = argv[-1]
        parts = shlex.split(remote)
        if parts[:2] == ["stat", "-c"]:
            try:
                st = os.lstat(parts[-1])
            except FileNotFoundError:
                return RunResult(1, "")
            return RunResult(0, f"{st.st_mode:x} {st.st_size}\n")
        done = subprocess.run(["sh", "-c", remote], input=input, capture_output=True, timeout=10)
        return RunResult(done.returncode, done.stdout.decode())
    return run
