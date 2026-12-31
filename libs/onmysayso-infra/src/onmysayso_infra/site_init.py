"""`onmysayso site init`: write a starter site file from a few plain answers. The core and its services are always planned;
a channel (how people talk to it) is opt-in; with no model endpoint given, the local CPU model server is planned too."""

from __future__ import annotations

import os
import platform
import re
from collections.abc import Callable
from pathlib import Path

CHANNELS = {"matrix": ["matrix-homeserver", "livekit-sfu"]}   # components a channel adds (the Matrix agent and token service wait on their installers)
_NAME = re.compile(r"[a-z][a-z0-9-]{0,30}")
_ADDR = re.compile(r"[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?")
_SHA = re.compile(r"[0-9a-f]{40}")
_URL = re.compile(r"https?://[A-Za-z0-9.-]+(:[0-9]{1,5})?(/[A-Za-z0-9._~/-]*)?")


class InitError(ValueError):
    pass


def small_model_problem() -> str:
    """Why the ready-made llama.cpp of `deploy/llama-server` cannot run on this computer, or "". Known before anything is downloaded."""
    name, version = platform.libc_ver()
    numbers = [int(n) for n in version.split(".")[:2] if n.isdigit()]
    if platform.machine() not in ("aarch64", "arm64") or name != "glibc" or not numbers or numbers >= [2, 38]:
        return ""
    return ("the small model does not run on this computer: on a 64-bit ARM processor it needs Debian 13, Ubuntu 24.04 or newer. Take a model "
            "server that does run, such as Ollama (https://ollama.com/download), and give its address and model here")


def _q(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9._:/@+-]*", value):
        raise InitError("values may use letters, digits and . _ : / @ + - only")
    return f'"{value}"'


def render(*, host: str, transport: str, address: str, user: str, identity_file: str, commit: str, llm_url: str,
           llm_model: str, channels: list[str], site_name: str = "home") -> str:
    if not _NAME.fullmatch(host):
        raise InitError("host name: lowercase letters, digits and dashes")
    if transport not in ("local", "ssh"):
        raise InitError("transport must be local or ssh")
    if transport == "ssh" and (not _ADDR.fullmatch(address) or address.startswith("-")):
        raise InitError("an ssh host needs an address that is an IP address or a plain host name")
    if not _SHA.fullmatch(commit):
        raise InitError("commit must be a full 40-character git sha (a branch name is not pinned)")
    for c in channels:
        if c not in CHANNELS:
            raise InitError(f"unknown channel {c!r} (one of: {', '.join(sorted(CHANNELS))}, or none)")
    local_model = not llm_url
    if llm_url and not llm_model:
        raise InitError("name the model at that server (the local model's name is only right for the local server)")
    if llm_url and not _URL.fullmatch(llm_url):
        raise InitError("model endpoint must be an http(s) URL")
    lines = ["schema = 1", f"site = {_q(site_name)}", "", f"[hosts.{host}]", f"transport = {_q(transport)}"]
    if transport == "ssh":
        lines += [f"address = {_q(address)}", f"user = {_q(user or 'root')}"]
        if identity_file:
            lines.append(f"identity_file = {_q(identity_file)}")
    comps = ["core", "household-admin"] + (["wyoming-faster-whisper", "wyoming-piper"]) + (["llama-server"] if local_model else [])
    for ch in channels:
        comps += CHANNELS[ch]
    for cid in comps:
        lines += ["", f"[components.{cid}]", f"host = {_q(host)}"]
        if cid == "core":
            lines += ["[components.core.config]", f"commit = {_q(commit)}",
                      *(["turn_deadline_s = 60   # the small model is slow, most of all on the first question"] if local_model else []),
                      f"llm_url = {_q(llm_url or 'http://127.0.0.1:18090')}", f"llm_model = {_q(llm_model or 'qwen3.5-0.8b')}"]
        if cid == "household-admin":
            lines += ["[components.household-admin.config]", f"commit = {_q(commit)}"]
        if cid == "livekit-sfu":
            lines += ["[components.livekit-sfu.config]", 'node_ip = "CHANGE-ME"   # the LAN address other devices reach this host on (not 127.0.0.1)']
        if cid == "matrix-homeserver":
            lines += ["[components.matrix-homeserver.config]", 'server_name = "CHANGE-ME.example"   # permanent once chosen']
    return "\n".join(lines) + "\n"


def run_init(answers: dict[str, str], out: Path, ask: Callable[[str, str], str], *, force: bool = False, checked_out: str = "") -> str:
    """Fill missing answers by asking (each question has a default and a one-line why), then write `out` (0600)."""
    if out.exists() and not force:
        raise InitError(f"{out} exists; choose another --out or pass --force")
    a = dict(answers)

    def need(key: str, question: str, default: str) -> None:
        if key not in a:   # ask only for what is missing
            a[key] = ask(question, default)

    need("transport", "Where will the assistant run: on this computer (local) or on another one reached over ssh (ssh)?", "local")
    if a["transport"] == "ssh":
        need("address", "What is that computer's address?", "")
        need("user", "Which user should the installer log in as?", "root")
        need("identity_file", "Path of the ssh private key to use (the key itself is never read or stored)", "")
    need("commit", "Which version to install? A full 40-character commit sha of this repository; empty takes the one that is checked out here", checked_out)
    need("llm_url", "Model server URL? Empty installs a small model on this computer: it needs no key, but it can take 30 seconds to answer on a small computer and "
         "often misunderstands. It is good for a first try. For daily use, give the address of a stronger one", "")
    if not a["llm_url"] and a["transport"] == "local" and (why := small_model_problem()):
        raise InitError(why)
    if a["llm_url"]:
        need("llm_model", "Model name at that server?", "")
    chans = a.get("channels")
    if chans is None:
        chans = ask(f"How will people talk to it, besides what the core serves directly? ({', '.join(sorted(CHANNELS))}, or none). Several are fine; none is fine.", "none")
    channels = [c.strip() for c in chans.replace(",", " ").split() if c.strip() and c.strip() != "none"]
    text = render(host=a.get("host", "librarian"), transport=a["transport"], address=a.get("address", ""), user=a.get("user", ""),
                  identity_file=a.get("identity_file", ""), commit=a["commit"], llm_url=a["llm_url"], llm_model=a.get("llm_model", ""),
                  channels=channels)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    return text
