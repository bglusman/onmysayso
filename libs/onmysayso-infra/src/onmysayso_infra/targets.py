"""Targets: where steps run. `LocalTarget` acts on this machine's filesystem (optionally under a `root`, which is how
tests use a temp directory as a fake host). Files are opened without following symlinks and replaced atomically."""

from __future__ import annotations

import errno
import hashlib
import os
import re
import secrets
import shutil
import stat as statmod
import tarfile
from collections.abc import Sequence
from pathlib import Path

from onmysayso_infra.probes import FileStat
from onmysayso_infra.site import Host
from onmysayso_infra.ssh_transport import (Runner, RunResult, SshProbes, check_remote_path, ssh_argv,
                                           subprocess_runner)

_NAME = re.compile(r"[A-Z][A-Z0-9_]{0,63}")
_ENV_LINE = re.compile(r"^([A-Z_][A-Z0-9_]*)=")


_TREE_ROOTS = ('/opt/', '/srv/', '/var/lib/')


def _check_tree_path(path: str) -> None:
    check_remote_path(path)
    if not path.startswith(_TREE_ROOTS) or path.count('/') < 2 or path.endswith('/'):
        raise ValueError('trees may only be removed under /opt, /srv or /var/lib, at least one level down')


class LocalTarget:
    def __init__(self, root: Path | None = None, runner: Runner = subprocess_runner, *, allow_commands: bool | None = None) -> None:
        self._root, self._runner = root, runner
        # With a staging root, files go under it but a command (apt-get, rm, systemctl) would act on the REAL machine: refused
        # unless the caller says so (tests inject a fake runner and pass allow_commands=True).
        self._allow = (root is None) if allow_commands is None else allow_commands

    def _p(self, path: str) -> str:
        check_remote_path(path)
        return str(self._root) + path if self._root else path

    def stat(self, path: str) -> FileStat | None:
        try:
            st = os.lstat(self._p(path))
        except FileNotFoundError:
            return None
        return FileStat(mode=st.st_mode, size=st.st_size, is_file=statmod.S_ISREG(st.st_mode))

    def read_file(self, path: str) -> bytes | None:
        try:
            fd = os.open(self._p(path), os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            return None
        with os.fdopen(fd, "rb") as f:
            if not statmod.S_ISREG(os.fstat(f.fileno()).st_mode):
                raise OSError(errno.EISDIR, "not a regular file")
            return f.read()

    def file_sha256(self, path: str) -> str | None:
        try:
            fd = os.open(self._p(path), os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            return None
        with os.fdopen(fd, "rb") as f:
            if not statmod.S_ISREG(os.fstat(f.fileno()).st_mode):
                raise OSError(errno.EISDIR, "not a regular file")
            return hashlib.sha256(f.read()).hexdigest()

    def copy_file(self, src: str, dst: str, mode: int) -> None:
        data = self.read_file(src)
        if data is None:
            raise OSError(errno.ENOENT, "nothing to copy")
        self.write_file(dst, data, 0o600)   # created private, then widened only if asked
        if mode != 0o600:
            os.chmod(self._p(dst), mode)

    def make_dir(self, path: str, mode: int) -> None:
        real = self._p(path)
        os.makedirs(real, mode=mode, exist_ok=True)
        if os.path.islink(real):
            raise OSError(errno.ELOOP, "refusing to chmod through a symlink")
        os.chmod(real, mode)

    def write_file(self, path: str, data: bytes, mode: int) -> None:
        real = self._p(path)
        tmp = f"{real}.tmp-{secrets.token_hex(4)}"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, mode)
            os.replace(tmp, real)
        except OSError:
            if os.path.lexists(tmp):
                os.unlink(tmp)
            raise

    def remove_file(self, path: str) -> None:
        real = self._p(path)
        if os.path.isdir(real) and not os.path.islink(real):
            raise OSError(errno.EISDIR, "refusing to remove a directory as a file")
        try:
            os.unlink(real)
        except FileNotFoundError:
            pass

    def set_mode(self, path: str, mode: int) -> None:
        real = self._p(path)
        if os.path.islink(real):
            raise OSError(errno.ELOOP, "refusing to chmod through a symlink")
        os.chmod(real, mode)

    def remove_dir_if_empty(self, path: str) -> None:
        try:
            os.rmdir(self._p(path))
        except (FileNotFoundError, OSError) as e:
            if isinstance(e, OSError) and e.errno not in (errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST):
                raise

    def secret_names(self, path: str) -> set[str]:
        """Names defined in an env file. Values are not kept: each line is cut at the first '='."""
        data = self.read_file(path)
        if data is None:
            return set()
        return {m.group(1) for line in data.decode(errors="replace").splitlines() if (m := _ENV_LINE.match(line))}

    def generate_secret_file(self, path: str, names: Sequence[str], mode: int) -> None:
        """Make the file (or add the missing names to it) with fresh random values made here and written straight
        to the file, which is created with `mode` before the first byte. Existing names and values are kept."""
        for n in names:
            if not _NAME.fullmatch(n):
                raise ValueError("secret names are UPPER_SNAKE_CASE")
        real = self._p(path)
        have = self.secret_names(path)
        add = [n for n in names if n not in have]
        fd = os.open(real, os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, mode)
        with os.fdopen(fd, "a+") as f:
            os.fchmod(f.fileno(), mode)   # a looser existing file is tightened to `mode`
            if add and f.seek(0, 2) > 0:
                f.seek(f.tell() - 1)
                if f.read(1) != "\n":
                    f.write("\n")   # an unterminated last line must not swallow the new name
            for n in add:
                f.write(f"{n}={secrets.token_urlsafe(32)}\n")

    def extract_tar(self, dest: str, data: bytes) -> None:
        import io
        base = self._p(dest)
        with tarfile.open(fileobj=io.BytesIO(data)) as tf:
            tf.extractall(base, filter="data")   # refuses absolute paths, `..`, and links that escape

    def remove_tree(self, path: str) -> None:
        _check_tree_path(path)
        real = self._p(path)
        if os.path.islink(real):
            raise OSError(errno.ELOOP, "refusing to remove a symlink as a tree")
        if os.path.isdir(real):
            shutil.rmtree(real)

    def prune_tree(self, path: str) -> None:
        _check_tree_path(path)
        real = self._p(path)
        if os.path.islink(real):
            raise OSError(errno.ELOOP, "refusing to prune a symlink as a tree")
        for folder, dirs, files in os.walk(real, topdown=False):   # never follows a link
            built = {"target", "__pycache__"} & set(os.path.relpath(folder, os.path.dirname(real)).split(os.sep))
            for name in [*files, *(d for d in dirs if os.path.islink(os.path.join(folder, d)))]:
                if built or name.endswith((".so", ".pyc")):
                    os.unlink(os.path.join(folder, name))
            if not os.listdir(folder):
                os.rmdir(folder)

    def run(self, argv: Sequence[str], timeout: float = 30) -> RunResult:
        if not self._allow:
            raise OSError(errno.EPERM, "commands are not run with a staging root: they would act on the real machine, not the staging directory")
        return self._runner(list(argv), timeout)


# ---- a host reached over ssh -------------------------------------------------------------------------------------
# Each verb is one fixed shell script that lives in this file; the only values passed are positional arguments
# (validated paths and octal modes), so no site or manifest value is ever interpreted as shell. Secret values are
# made on the host and written straight to the file: they never pass through this process, argv or a log.

_SH_READ = '[ -L "$1" ] && exit 3; [ -e "$1" ] || exit 4; [ -f "$1" ] || exit 3; cat -- "$1"'
_SH_MKDIR = '[ -L "$1" ] && exit 3; mkdir -p -m "$2" -- "$1" && chmod -- "$2" "$1"'
_SH_WRITE = '[ -L "$1" ] && exit 3; umask 077; t=$(mktemp "$1.tmp.XXXXXX") || exit 1; cat > "$t" && chmod "$2" "$t" && mv -f -- "$t" "$1" || { rm -f -- "$t"; exit 1; }'
_SH_CHMOD = '[ -L "$1" ] && exit 3; [ -e "$1" ] || exit 4; chmod -- "$2" "$1"'
_SH_SHA = '[ -L "$1" ] && exit 3; [ -e "$1" ] || exit 4; [ -f "$1" ] || exit 3; sha256sum -- "$1" | cut -d" " -f1'
_SH_COPY = '[ -L "$1" ] && exit 3; [ -L "$2" ] && exit 3; [ -f "$1" ] || exit 4; umask 077; t=$(mktemp "$2.tmp.XXXXXX") || exit 1; cp -- "$1" "$t" && chmod "$3" "$t" && mv -f -- "$t" "$2" || { rm -f -- "$t"; exit 1; }'
_SH_RM = '[ -d "$1" ] && [ ! -L "$1" ] && exit 3; rm -f -- "$1"'
_SH_PRUNE = ('[ -L "$1" ] && exit 3; [ -d "$1" ] || exit 0; '   # paths from the pruned directory: what is above it does not count
             'cd -- "$(dirname -- "$1")" && d="./$(basename -- "$1")" && '
             'find "$d" \\( -path "*/target/*" -o -path "*/__pycache__/*" -o -name "*.so" -o -name "*.pyc" \\) '
             '\\( -type f -o -type l \\) -delete && find "$d" -depth -type d -empty -delete')
_SH_NAMES = 'sed -n "s/^\\([A-Z_][A-Z0-9_]*\\)=.*/\\1/p" "$1"'
_SH_SECRET = ('umask 077; f="$1"; m="$2"; shift 2; touch "$f" && chmod "$m" "$f" || exit 1; '
              'if [ -s "$f" ] && [ -n "$(tail -c1 "$f")" ]; then echo >> "$f"; fi; '
              'for n in "$@"; do grep -q "^$n=" "$f" || '
              'printf "%s=%s\\n" "$n" "$(head -c 32 /dev/urandom | base64 | tr -d "=+/\\n")" >> "$f" || exit 1; done')


def _check_tar(data: bytes) -> None:
    """Refuse a tar stream with an absolute, `..` or link-escaping member before it leaves the controller."""
    import io
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        for m in tf:
            parts = m.name.split("/")
            if m.name.startswith("/") or ".." in parts:
                raise ValueError("unsafe path in archive")
            if (m.issym() or m.islnk()) and (m.linkname.startswith("/") or ".." in m.linkname.split("/")):
                raise ValueError("unsafe link in archive")


class SshTarget:
    def __init__(self, host: Host, config: Path, runner: Runner = subprocess_runner) -> None:
        self._probes = SshProbes(host, config, runner)   # validates the host's values
        self._host, self._config, self._runner = host, config, runner

    def _sh(self, script: str, *args: str, stdin: bytes | None = None, timeout: float = 30) -> RunResult:
        argv = ssh_argv(self._config, self._host.name, ["sh", "-c", script, "sh", *args])
        r = self._runner(argv, timeout, input=stdin) if stdin is not None else self._runner(argv, timeout)
        if r.code == 255:
            raise OSError(errno.EHOSTUNREACH, "host unreachable")
        return r

    def stat(self, path: str) -> FileStat | None:
        return self._probes.stat(path)

    def read_file(self, path: str) -> bytes | None:
        r = self._sh(_SH_READ, check_remote_path(path))
        if r.code == 4:
            return None
        if r.code != 0:
            raise OSError(errno.EIO, "refusing to read (symlink, not a regular file, or error)")
        return r.stdout.encode()

    def make_dir(self, path: str, mode: int) -> None:
        if self._sh(_SH_MKDIR, check_remote_path(path), f"{mode:o}").code != 0:
            raise OSError(errno.EIO, "make_dir failed")

    def write_file(self, path: str, data: bytes, mode: int) -> None:
        if self._sh(_SH_WRITE, check_remote_path(path), f"{mode:o}", stdin=data).code != 0:
            raise OSError(errno.EIO, "write failed")

    def remove_file(self, path: str) -> None:
        if self._sh(_SH_RM, check_remote_path(path)).code != 0:
            raise OSError(errno.EIO, "remove failed")

    def file_sha256(self, path: str) -> str | None:
        r = self._sh(_SH_SHA, check_remote_path(path))
        if r.code == 4:
            return None
        if r.code != 0:
            raise OSError(errno.EIO, "could not hash the file")
        return r.stdout.strip()

    def copy_file(self, src: str, dst: str, mode: int) -> None:
        if self._sh(_SH_COPY, check_remote_path(src), check_remote_path(dst), f"{mode:o}").code != 0:
            raise OSError(errno.EIO, "copy failed")

    def set_mode(self, path: str, mode: int) -> None:
        if self._sh(_SH_CHMOD, check_remote_path(path), f"{mode:o}").code != 0:
            raise OSError(errno.EIO, "chmod failed")

    def remove_dir_if_empty(self, path: str) -> None:
        self._sh('rmdir -- "$1" 2>/dev/null; true', check_remote_path(path))

    def secret_names(self, path: str) -> set[str]:
        r = self._sh(_SH_NAMES, check_remote_path(path))
        return set(r.stdout.split()) if r.code == 0 else set()

    def generate_secret_file(self, path: str, names: Sequence[str], mode: int) -> None:
        for n in names:
            if not _NAME.fullmatch(n):
                raise ValueError("secret names are UPPER_SNAKE_CASE")
        if self._sh(_SH_SECRET, check_remote_path(path), f"{mode:o}", *names).code != 0:
            raise OSError(errno.EIO, "secret file failed")

    def extract_tar(self, dest: str, data: bytes) -> None:
        _check_tar(data)
        r = self._sh('tar -x --no-same-owner --no-same-permissions -C "$1" -f -', check_remote_path(dest), stdin=data, timeout=300)
        if r.code != 0:
            raise OSError(errno.EIO, "tar extract failed")

    def remove_tree(self, path: str) -> None:
        _check_tree_path(path)
        if self._sh('[ -L "$1" ] && exit 3; [ -d "$1" ] || exit 0; rm -rf -- "$1"', path).code != 0:
            raise OSError(errno.EIO, "remove tree failed")

    def prune_tree(self, path: str) -> None:
        _check_tree_path(path)
        if self._sh(_SH_PRUNE, path).code != 0:
            raise OSError(errno.EIO, "prune tree failed")

    def run(self, argv: Sequence[str], timeout: float = 30) -> RunResult:
        return self._runner(ssh_argv(self._config, self._host.name, list(argv)), timeout)
