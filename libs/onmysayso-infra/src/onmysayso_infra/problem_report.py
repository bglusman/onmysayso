"""``onmysayso report``: one problem report in a fixed format, to read and then paste into an issue or an email.

It sends nothing. It is built from named fields only (an allowlist): a value is written because this module knows what
it is and that it is safe at the chosen level, never because something else failed to scrub it. Three levels:

  minimal (default)   versions, machine, shape of the configuration (bucketed counts), health checks, log lines by the
                      fixed text in the source
  detailed            adds exact counts and numbers: timings, HTTP statuses, numbers in log lines, how long ago
  household-words     adds the household's own names of people, rooms, devices and hosts; and, only with
                      ``--include-spoken-words``, what was said in one saved "that was wrong" moment

No level reads audio, holds a key, token, address or path (but see the spoken words), or a private or
off-the-record turn."""

from __future__ import annotations

import argparse
import getpass
import ipaddress
import json
import os
import platform
import re
import sys
import time
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

from onmysayso_infra import machine_info, report_logs
from onmysayso_infra import ssh_transport as ssh
from onmysayso_infra.doctor import run_doctor
from onmysayso_infra.manifest import find_manifests, load_manifests
from onmysayso_infra.probes import LocalProbes
from onmysayso_infra.site import Site, find_site_file, load_site

LEVELS = ("minimal", "detailed", "household-words")
EMAIL = "hello@onmysayso.org"
ISSUE_URL = "https://github.com/bglusman/onmysayso/issues/new?template=problem-report.yml&title=" + quote("[problem] ")
MAX_READ = 5_000_000      # the end of each log file that is read
MAX_LOG_ENTRIES = 80
MAX_REPORT = 60_000       # a GitHub issue takes 65,536 characters
HOUSEHOLD_FILE = Path("/etc/onmysayso/household.json")
UNITS = ("onmysayso-*", "llama-server", "livekit", "tuwunel", "wyoming-piper", "wyoming-faster-whisper")
CHECK_LINE = re.compile(r"^(PASS|FAIL|SKIP) (accounts|room|recording|turn_detector|router|notify):", re.M)
FAMILIES = ("qwen", "gemma", "llama", "mistral", "mixtral", "phi", "deepseek", "granite", "glm", "kimi", "minimax",
            "gpt", "claude", "gemini", "hermes", "tacit", "laya", "jev")
LANGUAGES = frozenset("english german french spanish italian portuguese dutch swedish norwegian danish finnish polish "
                      "czech japanese chinese korean hindi arabic turkish russian ukrainian greek hebrew".split())
DISTROS = frozenset("debian ubuntu fedora arch alpine rhel centos rocky almalinux raspbian linuxmint opensuse-leap "
                    "opensuse-tumbleweed nixos pop".split())
CHIP = re.compile(r"(?:Apple|Intel|AMD|ARM|NVIDIA|Qualcomm|Raspberry|QEMU|Common KVM|Cortex|Neoverse|arm64|aarch64|x86_64)"
                  r"[A-Za-z0-9 ()@._+/-]{0,80}")
SHA = re.compile(r"[0-9a-f]{40}")
SHA256_FILE = re.compile(r"([0-9a-f]{12})\.json")

# What masking does to words that were said, if the household chose to include them. Patterns over free speech: they
# catch the written forms a transcript usually has and miss others (a number said as words, a name, a street in prose).
_MASKS = tuple(re.compile(p, re.I) for p in (
    # from the word that announces a secret to the end: what follows can be worded in any way
    r"\b\w*(?:key|secret|token|password|passwd|passcode|passphrase|bearer|code|combination)s?\b.*",
    r"\bpins?\b.*",
    r"\b[a-z][a-z0-9+.-]*://\S+",
    r"\S+@\S+",
    r"[@!#][\w.=/+-]+:[\w.-]+",
    r"\b(?:\d{1,3}\s*(?:\.|\bdot\b)\s*){3}\d{1,3}(?:[:/]\d+)?",
    r"(?<![\w:])(?:[0-9a-f]{0,4}:){2,7}[0-9a-f]{0,4}",
    r"(?<![\w-])(?:[\w-]+\.)+[a-z]{2,}\b",
    r"(?<!\w)(?:~|[a-z]:)?[\\/][\w.-]+(?:[\\/][\w.-]*)*",
    r"\b(?:sk[-_]|ghp_|gho_|github_pat_|xox[abp]-|AKIA|AIza|syt_)[\w-]{4,}",
    r"\beyJ[\w-]+\.[\w-]+\.[\w-]+",
    r"\b(?=[\w+/=-]*\d)[\w+/=-]{16,}",
    r"\b\d{1,5}\s+(?:[\w'-]+\s+){0,3}(?:street|st|road|rd|avenue|ave|lane|ln|drive|court|way|place|boulevard|blvd)\b",
    r"\+?\d(?:[ .()-]{0,2}\d){3,}",
))
# A "name" of one of these shapes is a key, a phone number or a device's address, and is not a word of the household.
_NOT_A_NAME = tuple(re.compile(p, re.I) for p in (
    r"(?:^|[^a-z])(?:sk[-_]|ghp_|gho_|github_pat_|xox[abp]-|akia|aiza|syt_)",
    r"(?=[^ ]*\d)[^ ]{20,}",
    r"(?<![0-9a-f])(?:[0-9a-f]{2}[-_ ]?){5}[0-9a-f]{2}(?![0-9a-f])",   # a MAC, and long runs of hex
    r"(?<!\d)(?:\d{1,3}[-_ ]){3}\d{1,3}(?!\d)",
    r"(?:\d\D?){7}",
))


class ReportError(ValueError):
    """The report cannot be made as asked. The message is for the terminal, never for the report."""


def add_parser(sub: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    r = sub.add_parser("report", help="write an anonymized problem report to read and send yourself; sends nothing")
    r.add_argument("--level", choices=LEVELS, default="minimal", help="how much to include (default: the least)")
    r.add_argument("--out", default="onmysayso-report.md", help="file to write (default: %(default)s)")
    r.add_argument("--force", action="store_true", help="overwrite --out")
    r.add_argument("--site", help="site file, for health checks (default: as for doctor)")
    r.add_argument("--root", help="the source tree the system was installed from")
    r.add_argument("--household", help="household JSON (default: the site file's config_path, then /etc/onmysayso/household.json)")
    r.add_argument("--state-dir", help="the core's state folder (default: state_dir in the household file)")
    r.add_argument("--log-file", action="append", default=[], help="a saved log, text or `journalctl -o json` (repeatable)")
    r.add_argument("--no-journal", action="store_true", help="do not read this machine's journal")
    r.add_argument("--since-hours", type=int, default=24, help="how far back to read the journal (default: %(default)s)")
    r.add_argument("--check-output", help="saved output of `onmysayso verify`; only each check's name and result are kept")
    r.add_argument("--moment", help='a saved "that was wrong" moment: its id, or "last"')
    r.add_argument("--include-spoken-words", action="store_true",
                   help="with --moment and --level household-words: include what was said in it (adults' moments that may leave the house)")


# ---- small allowlists ----

def _one(value: object, allowed: object) -> str:
    return value if isinstance(value, str) and value in allowed else "other"   # type: ignore[operator]


def _count(n: int, level: str) -> str:
    if level != "minimal":
        return str(n)
    return str(n) if n <= 1 else "2-3" if n <= 3 else "4-9" if n <= 9 else "10+"


def _yes(value: object) -> str:
    return "yes" if value else "no"


def _dict(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: object) -> list[Any]:
    return value if isinstance(value, list) else []


def model_family(name: object) -> str:
    """A model's family and size from a fixed list, never its name: a name can hold a person's or a folder's."""
    if not isinstance(name, str):
        return "not set"
    low = name.lower()
    family = next((f for f in FAMILIES if f in low), "other")
    size = re.search(r"(?<![\d.])(\d{1,3}(?:\.\d)?)b(?![a-z])", low)
    return f"{family} {size.group(1)}B" if size else family


def endpoint_place(url: object) -> str:
    """Where a model runs, never its address."""
    try:
        host = urlsplit(url).hostname if isinstance(url, str) else None
    except ValueError:
        host = None
    if not host:
        return "unknown"
    try:
        ip = ipaddress.ip_address(host)
        return "this machine" if ip.is_loopback else "house network" if ip.is_private else "hosted"
    except ValueError:
        pass
    if host == "localhost":
        return "this machine"
    return "house network" if "." not in host or host.endswith((".local", ".lan", ".home.arpa", ".internal")) else "hosted"


# ---- collectors ----

def versions(root: Path, site: Site | None, runner: ssh.Runner) -> list[str]:
    def git(*args: str) -> str:
        res = runner(["git", "-C", str(root), *args], 10.0)
        return res.stdout.strip() if res.code == 0 else ""

    sha = git("rev-parse", "HEAD")
    if SHA.fullmatch(sha):
        dirty = " (with local changes)" if git("status", "--porcelain", "--untracked-files=no") else ""
        commit = sha[:12] + dirty
    else:
        placed = site.components.get("core") if site else None
        pinned = placed.config.get("commit") if placed else None
        commit = f"{pinned[:12]} (from the site file)" if isinstance(pinned, str) and SHA.fullmatch(pinned) else "unknown"
    return [f"- commit: {commit}", f"- python: {'.'.join(map(str, sys.version_info[:3]))}"]


def _identity() -> set[str]:
    out = {platform.node(), platform.node().split(".")[0], os.environ.get("USER", "")}
    try:
        out.add(getpass.getuser())
    except (OSError, KeyError):
        pass
    return {x.casefold() for x in out if len(x) >= 3}


def machine(words: set[str]) -> list[str]:
    info = machine_info.hardware_info()
    banned = _identity() | {w.casefold() for w in words if len(w) >= 3}

    def chip(value: object) -> str:
        if not value:
            return "none"
        text = str(value)
        return text if CHIP.fullmatch(text) and not any(b in text.casefold() for b in banned) else "other"

    release = re.match(r"\d+(?:\.\d+){0,2}", platform.release())
    system = _one(platform.system(), ("Linux", "Darwin", "Windows"))
    lines = [f"- system: {system} {release.group(0) if release else ''}".rstrip()]
    if system == "Linux":
        try:
            os_release = platform.freedesktop_os_release()
        except OSError:
            os_release = {}
        number = os_release.get("VERSION_ID", "")
        number = number if re.fullmatch(r"\d{1,4}(\.\d{1,2})?", number) else ""
        lines.append(f"- distribution: {_one(os_release.get('ID'), DISTROS)} {number}".rstrip())
    ram = info.get("ram_gb")
    return [*lines,
            f"- architecture: {_one(info.get('arch'), ('x86_64', 'aarch64', 'arm64', 'armv7l', 'AMD64'))}",
            f"- processor: {chip(info.get('chip'))}",
            f"- memory: {round(ram) if isinstance(ram, (int, float)) else 0} GB",
            f"- graphics: {chip(info.get('gpu'))}"]


def household_words(household: Mapping[str, Any], site: Site | None) -> dict[str, list[str]]:
    """The names this household gave things. Addresses, account ids and paths are not names and never get in."""
    groups: dict[str, set[str]] = {"people": set(), "rooms": set(), "devices": set(), "places": set(), "hosts": set()}

    def add(group: str, *values: object) -> None:
        for v in values:
            if (isinstance(v, str) and 0 < len(v.strip()) <= 40 and re.fullmatch(r"[\w][\w '-]*", v.strip())
                    and not any(shape.search(v.strip()) for shape in _NOT_A_NAME)):
                groups[group].add(v.strip())

    for device in map(_dict, _list(household.get("devices"))):
        add("devices", device.get("device_id"))
        add("people", device.get("user"))
        add("people", *(_dict(a).get("person") for a in _dict(device.get("attested_accounts")).values()))
    add("people", *_dict(household.get("people")))
    places = _dict(household.get("places"))
    add("places", *places)
    for where in (household, *map(_dict, places.values())):
        media = _dict(where.get("media"))
        add("rooms", *_dict(media.get("speakers")), *_dict(media.get("aliases")), media.get("default_room"))
    aliases = _dict(_dict(household.get("announce")).get("room_aliases"))
    add("rooms", *aliases, *aliases.values())
    if site:
        add("hosts", *site.hosts)
    return {k: sorted(v) for k, v in groups.items()}


def shape(household: Mapping[str, Any], level: str) -> list[str]:
    def endpoint(key: str, raw: object) -> str:
        if not isinstance(raw, dict):
            return f"- {key}: not set"
        return f"- {key}: {model_family(raw.get('model'))}, {endpoint_place(raw.get('url'))}, key {_yes(raw.get('api_key') or raw.get('api_key_env'))}"

    devices = [_dict(d) for d in _list(household.get("devices"))]
    profiles = ("adult", "teen", "child", "household", "guest", "unknown")
    by_ceiling: dict[str, int] = {}
    for d in devices:
        key = _one(d.get("ceiling", "unknown"), profiles)
        by_ceiling[key] = by_ceiling.get(key, 0) + 1
    decisions, debug, places = (_dict(household.get(k)) for k in ("decisions", "debug", "places"))
    wheres = [_dict(p) for p in places.values()] or [household]
    language = household.get("language", "English")
    lines = [
        f"- devices: {_count(len(devices), level)} ("
        + (", ".join(f"{k} {_count(v, level)}" for k, v in sorted(by_ceiling.items())) or "none")
        + f"), gateways {_count(sum(bool(d.get('gateway')) for d in devices), level)}",
        endpoint("llm", household.get("llm")),
        endpoint("hosted model", household.get("hosted")),
        endpoint("local decision model", decisions.get("local")),
        f"- decision router: {_one(decisions.get('router', 'auto'), ('auto', 'off', 'gemini-decision-2', 'local'))}",
        f"- addressed check: {_one(decisions.get('addressed', 'log'), ('off', 'log', 'on'))}",
        f"- places: {_count(max(len(places), 1), level)}",
        "- language: " + ("as asked" if language is None else _one(str(language).lower(), LANGUAGES)),
        "- Home Assistant: " + _yes(any(w.get("ha") for w in wheres))
        + ", dry run: " + _yes(any(_dict(w.get("ha")).get("dry_run") for w in wheres)),
        "- speakers: " + _yes(any(w.get("media") for w in wheres)),
    ]
    lines += [f"- {k}: {_yes(household.get(k))}" for k in
              ("memory", "announce", "books", "recipes", "programs", "policy", "mcp", "gathering")]
    lines += [f"- save requests: {_yes(debug.get('save_requests') is True)}",
              f"- save everyone's requests: {_yes(debug.get('save_everyone') is True)}"]
    if level != "minimal":
        for key, value in (("turn_deadline_s", household.get("turn_deadline_s")), ("keep_days", debug.get("keep_days"))):
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                lines.append(f"- {key}: {value}")
    return lines


def _reason(message: str, level: str, known: Mapping[str, Any]) -> str:
    """One of a fixed set of reasons, read from the doctor's message. The message holds addresses and paths and stays here."""
    for needle, reason in (("connection refused", "refused"), ("timed out", "timeout"), ("unreachable", "unreachable"),
                           ("Could not ask", "unreachable"), ("does not exist", "missing"), ("has mode", "wrong mode"),
                           ("is empty", "empty"), ("is not a regular file", "not a file"), ("No process named", "not running")):
        if needle in message:
            return reason
    if status := re.search(r" answered (\d{3}), expected (\d{3})\.", message):
        return f"HTTP status {status[1]}, expected {status[2]}" if level != "minimal" else "wrong HTTP status"
    if crashed := re.search(r"Check crashed: (\w+)\.", message):
        return "check crashed" + (f" ({crashed[1]})" if crashed[1] in known["exceptions"] else "")
    if message.startswith("Settings need attention"):
        keys = [k for k in re.findall(r"[a-z_0-9]+", message.split("(", 1)[-1]) if k in known["keys"]]
        return "bad settings" + (f": {', '.join(keys)}" if keys else "")
    return ""


def health(site: Site | None, root: Path, level: str, source: report_logs.Source, runner: ssh.Runner,
           names: set[str], timeout: float = 10.0) -> list[str]:
    if site is None:
        return ["not run: no site file (--site)"]
    try:
        manifests = load_manifests(find_manifests(root))
        remote = [h for h in site.hosts.values() if h.transport == "ssh"]
        probes = {}
        if remote:
            cfg = ssh.write_ssh_config(remote, ssh.state_dir(dict(os.environ), Path.home()))
            probes = {h.name: ssh.SshProbes(h, cfg, runner) for h in remote}
        report = run_doctor(site, manifests, LocalProbes(), timeout_cap=timeout, host_probes=probes)
    except (ValueError, OSError) as exc:   # SiteError, ManifestError and DoctorConfigError are ValueErrors
        return [f"not run: {type(exc).__name__} (run `onmysayso doctor` to see why)"]
    lines = []
    for c in report.components:
        known = {"exceptions": source.exceptions, "keys": {k.key for k in manifests[c.id].config}}
        host = site.components[c.id].host
        on = f" on {host}" if level == "household-words" and host in names else ""
        lines.append(f"- {c.id}{on}: {c.state}")
        for x in c.checks:
            if x.severity.value != "ok":
                why = _reason(x.message, level, known)
                lines.append(f"  - {x.name}: {x.severity.value}" + (f" ({why})" if why else ""))
    return lines or ["nothing to check"]


def _tail(path: Path) -> str:
    with path.open("rb") as f:
        size = f.seek(0, os.SEEK_END)
        f.seek(max(0, size - MAX_READ))
        return f.read().decode("utf-8", errors="replace")


def read_logs(a: argparse.Namespace, reader: report_logs.Reader, runner: ssh.Runner) -> list[str]:
    notes = []
    for number, name in enumerate(a.log_file, 1):
        try:
            reader.feed(report_logs.journal_lines(_tail(Path(name).expanduser())))
            notes.append(f"- log file {number}: read")
        except OSError as exc:
            notes.append(f"- log file {number}: not readable ({type(exc).__name__})")
    if not a.no_journal:
        argv = ["journalctl", "--no-pager", "-o", "json", "-n", "5000", "--since", f"-{max(1, a.since_hours)}h"]
        argv += [x for unit in UNITS for x in ("-u", unit)]
        res = runner(argv, 30.0)
        if res.code == 0:
            reader.feed(report_logs.journal_lines(res.stdout))
            notes.append("- journal: read")
        else:
            notes.append("- journal: not available here (run on the core's machine, or give --log-file)")
    return notes


def log_section(logs: report_logs.Logs, level: str, now: float) -> list[str]:
    ordered = sorted(logs.entries.values(), key=lambda e: (e.level not in ("ERROR", "CRITICAL"), e.level != "WARNING", -e.count))
    lines = []
    for e in ordered[:MAX_LOG_ENTRIES]:
        line = f"- {e.level} {e.module} x{_count(e.count, level)}: {json.dumps(e.text, ensure_ascii=False)[1:-1][:200]}"
        if level != "minimal":
            if e.extra:
                line += f" [{', '.join(e.extra)}]"
            if e.last is not None:
                line += f" (last {max(0, int((now - e.last) // 60))} min ago)"
        lines.append(line)
    if len(ordered) > MAX_LOG_ENTRIES:
        lines.append(f"- (left out: {len(ordered) - MAX_LOG_ENTRIES} further kinds of line)")
    lines.append(f"- lines not recognized, and left out: {_count(logs.dropped, level)}")
    return lines


def _stats(values: list[float]) -> str:
    ordered = sorted(values)
    return f"median {ordered[len(ordered) // 2]:.0f}, max {ordered[-1]:.0f}" if ordered else ""


def turns(state: Path | None, logs: report_logs.Logs, level: str, source: report_logs.Source) -> list[str]:
    tally: dict[str, int] = {}
    times: dict[str, list[float]] = {}

    def add(key: str) -> None:
        tally[key] = tally.get(key, 0) + 1

    lines = [f"- from the service log, outcome {k}: {_count(v, level)}" for k, v in sorted(logs.turns.items())]
    if level != "minimal":
        lines += [f"- {k} ms: {_stats(v)}" for k, v in sorted(logs.turn_ms.items())]
    try:   # iterdir, not glob: a folder this user may not read must say so, not look empty
        entries = (state / "request-log").iterdir() if state else iter(())
        files = sorted(p for p in entries if re.fullmatch(r"requests-\d{4}-\d\d-\d\d\.jsonl", p.name))[-2:]
        records = [line for f in files for line in _tail(f).splitlines()]
    except FileNotFoundError:
        records = []
    except OSError as exc:
        return [*lines, f"- request log: not readable ({type(exc).__name__}; on an installed system run with sudo)"]
    for raw in records:
        try:
            record = json.loads(raw)
        except ValueError:
            continue
        # Private, off-the-record and anything not clearly neither: not even counted.
        if not isinstance(record, dict) or record.get("mode") != "normal" or record.get("private") is not False:
            continue
        add(f"outcome {_one(record.get('outcome'), report_logs.TURN_OUTCOMES)}")
        add(f"answered by {_one(record.get('via'), ('model', 'decision', 'direct', 'ignored'))}")
        for tool in _list(record.get("tools")):
            add(f"tool {_one(tool, source.tools)}")
        for call in map(_dict, _list(record.get("calls"))):
            status = call.get("status")
            if isinstance(status, int) and 100 <= status <= 599:
                add(f"model HTTP status {status}")
            if error := call.get("error"):
                add(f"model error {_one(str(error).split(':')[0], source.exceptions)}")
            for key in ("first_ms", "total_ms"):
                if isinstance(value := call.get(key), (int, float)) and not isinstance(value, bool):
                    times.setdefault(key, []).append(float(value))
    lines += [f"- request log, {k}: {_count(v, level)}" for k, v in sorted(tally.items())]
    if level != "minimal":
        lines += [f"- model {k}: {_stats(v)}" for k, v in sorted(times.items())]
    return lines or ["none found (the service log has turns only at log level info; the request log is off by default)"]


def mask(text: str) -> str:
    for pattern in _MASKS:
        text = pattern.sub("[masked]", text)
    return " ".join(text.split())[:500]


def _moments(state: Path) -> list[tuple[str, str, Mapping[str, Any]]]:
    found = []
    folder = state / "marked-moments"
    for path in folder.iterdir() if folder.exists() else ():
        match = SHA256_FILE.fullmatch(path.name)
        if match and path.is_file() and not path.is_symlink():
            try:
                data = _dict(json.loads(_tail(path)))
            except ValueError:
                continue
            found.append((str(data.get("ts", "")), match[1], data))
    return sorted(found)


def _may_go(moment: Mapping[str, Any]) -> bool:
    return moment.get("may_leave_house") is True and moment.get("role") == "adult"


def moments(state: Path | None, a: argparse.Namespace, source: report_logs.Source, names: set[str]) -> list[str]:
    if state is None:
        return ["not looked for: the state folder is not known (--state-dir)"]
    try:
        found = _moments(state)
    except OSError as exc:
        if a.moment:
            raise ReportError(f"cannot read the saved moments ({type(exc).__name__})") from None
        return [f"not readable ({type(exc).__name__})"]
    # Only an adult's moment that may leave the house goes anywhere. Of any other, nothing: not even that it is there.
    lines = [f"- saved: {_count(sum(_may_go(d) for _, _, d in found), a.level)}"]
    if not a.moment:
        return lines
    data = next((d for _, ident, d in reversed(found) if a.moment in ("last", ident)), None)
    if data is None:
        raise ReportError('no saved moment with that id (use --moment last for the newest)')
    if not _may_go(data):
        return [*lines, "- chosen moment: withheld (it may not leave the house, or is not an adult's)"]
    lines.append(f"- chosen moment, satellite: {_one(data.get('satellite'), ('room_speaker', 'computer', 'matrix_call', 'matrix_chat'))}")
    household = a.level == "household-words"
    if household:
        lines += [f"- {k}: {_one(data.get(k), names)}" for k in ("person", "room", "device_id")]
    for number, turn in enumerate(map(_dict, _list(data.get("turns"))), 1):
        if turn.get("mode") != "normal":
            continue
        tools = ", ".join(_one(t, source.tools) for t in _list(turn.get("tools"))) or "none"
        lines.append(f"- turn {number}: input {_one(turn.get('input'), ('wake', 'followup', 'typed', 'call'))}, answered by "
                     f"{_one(turn.get('via'), ('model', 'decision', 'direct', 'ignored'))}, outcome "
                     f"{_one(turn.get('outcome'), report_logs.TURN_OUTCOMES)}, tools {tools}")
        if a.include_spoken_words:
            lines += [f"  - {k}: {mask(str(turn.get(k) or '')) or '(not saved)'}" for k in ("heard", "reply")]
    if a.include_spoken_words and data.get("note"):
        lines.append(f"- what was said after \"that was wrong\": {mask(str(data['note']))}")
    return lines


def limits(level: str, spoken: bool) -> list[str]:
    out = [
        "Read this report before you send it. What it cannot promise:",
        "- It shows what is set up: hardware, software versions and counts. Together these can be rare enough to point "
        "to one household, and your GitHub account or email address says who sent it.",
        "- Log lines do not say which turn was private, so counts and timings can include private turns. Their words do not.",
        "- It trusts the installed source: a log message you added yourself is copied as you wrote it.",
    ]
    if level == "household-words":
        out.append("- You chose to include your household's own names.")
    if spoken:
        out.append("- You chose to include spoken words. Some keys, numbers and addresses are masked, by pattern only. Do "
                   "not rely on it: anything that was said can still be in them, so read them.")
    return out


# ---- the command ----

def build(a: argparse.Namespace, *, root: Path, runner: ssh.Runner, now: Callable[[], float] = time.time) -> str:
    if a.include_spoken_words and (a.level != "household-words" or not a.moment):
        raise ReportError("--include-spoken-words needs --moment and --level household-words: what was said can hold anything")
    notes: list[str] = []
    site: Site | None = None
    try:
        xdg = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
        if path := find_site_file(a.site, os.environ, Path.cwd(), xdg):
            site = load_site(path)
    except (ValueError, OSError) as exc:
        notes.append(f"- site file: not readable ({type(exc).__name__})")
    placed = site.components.get("core") if site else None
    configured = placed.config.get("config_path") if placed else None
    household_path = Path(a.household or configured or HOUSEHOLD_FILE).expanduser()
    household: Mapping[str, Any] = {}
    try:
        household = _dict(json.loads(household_path.read_text(encoding="utf-8")))
    except (ValueError, OSError) as exc:
        notes.append(f"- household file: not readable ({type(exc).__name__}); give --household")
    raw_state = a.state_dir or household.get("state_dir")
    state = Path(raw_state).expanduser() if isinstance(raw_state, str) and raw_state else None

    source = report_logs.read_source(root)
    source.tools |= _skill_names(root)
    words = household_words(household, site)
    every_word = {w for group in words.values() for w in group}
    shown = every_word if a.level == "household-words" else set()
    reader = report_logs.Reader(source, numbers=a.level != "minimal", words=shown)
    notes += read_logs(a, reader, runner)
    logs = reader.out

    sections: list[tuple[str, list[str]]] = [
        ("Versions", versions(root, site, runner)),
        ("Machine", machine(every_word)),
        ("Sources", notes or ["- none"]),
        ("Configuration shape", shape(household, a.level) if household else ["not available"]),
        ("Health checks", health(site, root, a.level, source, runner, every_word)),
    ]
    if a.check_output:
        try:
            found = CHECK_LINE.findall(_tail(Path(a.check_output).expanduser()))
        except OSError as exc:
            raise ReportError(f"cannot read --check-output ({type(exc).__name__})") from None
        sections.append(("Verify", [f"- {name}: {result}" for result, name in found[:20]] or ["no result lines found"]))
    sections += [("Turns", turns(state, logs, a.level, source)), ('Saved "that was wrong" moments', moments(state, a, source, every_word))]
    if a.level == "household-words":
        sections.append(("Household words", [f"- {k}: {', '.join(v) or 'none'}" for k, v in words.items()]))
    sections += [("Log lines", log_section(logs, a.level, now())),
                 ("Tracebacks", ["```", *logs.tracebacks, "```"] if logs.tracebacks else ["none found"]),
                 ("Limits", limits(a.level, a.include_spoken_words))]
    text = f"# On My Say-So problem report (format 1)\n\nLevel: {a.level}\n"
    for title, lines in sections:
        block = f"\n## {title}\n\n" + "\n".join(lines) + "\n"
        if len(text) + len(block) > MAX_REPORT:
            block = f"\n## {title}\n\n(left out: the report would be too long)\n"
        text += block
    return text


def _skill_names(root: Path) -> set[str]:
    """Skills are tools too, under the names their files give them."""
    names = set()
    for path in root.glob("libs/*/src/**/*skill*.py"):
        try:
            names |= set(re.findall(r'\btool="([a-z][a-z0-9_]{0,40})"', path.read_text(encoding="utf-8")))
        except (OSError, UnicodeDecodeError):
            continue
    return names


def _write(path: Path, text: str, *, force: bool) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | (os.O_TRUNC if force else os.O_EXCL)
    try:
        fd = os.open(path, flags, 0o600)
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
    except FileExistsError:
        raise ReportError(f"{path} exists; choose another --out or add --force") from None
    except OSError as exc:
        raise ReportError(f"cannot write {path} ({type(exc).__name__})") from None


def run(a: argparse.Namespace, *, root: Path, runner: ssh.Runner) -> int:
    try:
        if not (root / "libs").is_dir():
            root = Path(__file__).resolve().parents[4]   # the tree this program itself was installed from
        if not (root / "libs").is_dir():
            raise ReportError("cannot find the installed source tree: give --root")
        text = build(a, root=root, runner=runner)
        out = Path(a.out).expanduser()
        _write(out, text, force=a.force)
    except ReportError as exc:
        print(f"onmysayso report: error: {exc}", file=sys.stderr)
        return 2
    except (tomllib.TOMLDecodeError, RecursionError) as exc:
        print(f"onmysayso report: error: {type(exc).__name__}", file=sys.stderr)
        return 2
    print(text)
    print("-" * 72)
    print(f"Saved to {out}. NOTHING HAS BEEN SENT.\n"
          "Read it above or in the file; edit or delete anything you like. Then, if you want to send it:\n"
          f"  GitHub (public): open {ISSUE_URL}\n"
          "      say what happened, and paste the file into the report box\n"
          f"  or email: {EMAIL} (paste the file, or attach it)\n"
          "A security problem does not belong in a public issue: see SECURITY.md.")
    return 0
