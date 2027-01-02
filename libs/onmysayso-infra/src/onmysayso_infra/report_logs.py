"""Log lines for the problem report, by allowlist: a line is recognised only if it was made by a log call in the
installed source, and what goes into the report is that call's text as written in the public source, never the line.
Anything else is counted and dropped. From a recognised line only these may come along: numbers of ``%d``/``%f``
places (level detailed), and a ``%s`` place whose whole value is one of the household's own words (level
household-words)."""

from __future__ import annotations

import ast
import builtins
import json
import re
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from pathlib import Path

LEVELS = {"debug": "DEBUG", "info": "INFO", "warning": "WARNING", "error": "ERROR", "exception": "ERROR",
          "critical": "CRITICAL"}
MAX_LINE = 2000
MIN_LITERAL = 8   # a template of little but placeholders says nothing about which code logged
_SPEC = re.compile(r"%(?:\([a-z_]+\))?[-#0 +]*\d*(?:\.\d+)?([sdifrx%])")
_NUMERIC = frozenset("difx")
_NUMBER = re.compile(r"-?\d{1,12}(?:\.\d{1,6})?")
_PREFIX = re.compile(
    r"^(?:\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:[.,]\d+)?(?:Z|[+-]\d\d:?\d\d)?\s+)?"
    r"(?:(DEBUG|INFO|WARNING|ERROR|CRITICAL)\s+)?(?:([A-Za-z_][\w.]*):\s+)?")
_FRAME = re.compile(r'^\s+File "([^"]+)", line (\d{1,6}), in (\S+)$')
_EXC = re.compile(r"^([A-Za-z_][\w.]*?)(?::\s.*)?$")
_TRACEBACK = "Traceback (most recent call last):"


@dataclass(frozen=True)
class Template:
    module: str        # path under a source folder, as in the repository: "household/brain.py"
    logger: str        # the name the logger prints
    level: str
    text: str
    pattern: re.Pattern[str]
    kinds: tuple[str, ...]
    literal: int


@dataclass
class Source:
    """What the installed source says can appear in a log: templates, exception and tool names, functions."""

    templates: list[Template] = field(default_factory=list)
    exceptions: set[str] = field(default_factory=set)
    tools: set[str] = field(default_factory=set)
    functions: dict[str, set[str]] = field(default_factory=dict)   # module -> names of its functions


def _compile(text: str) -> tuple[re.Pattern[str], tuple[str, ...], int]:
    parts, kinds, literal, last = ["^"], [], 0, 0
    for m in _SPEC.finditer(text):
        piece = text[last:m.start()]
        parts.append(re.escape(piece))
        literal += sum(ch.isalpha() for ch in piece)
        if m.group(1) == "%":
            parts.append("%")
        else:
            kinds.append(m.group(1))
            parts.append(r"(-?[0-9.]+)" if m.group(1) in _NUMERIC else r"(.*?)")
        last = m.end()
    piece = text[last:]
    parts.append(re.escape(piece) + "$")
    literal += sum(ch.isalpha() for ch in piece)
    return re.compile("".join(parts)), tuple(kinds), literal


def _message(node: ast.expr) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):   # an f-string: its fixed parts, each place an unknown %s
        return "".join(v.value.replace("%", "%%") if isinstance(v, ast.Constant) and isinstance(v.value, str) else "%s"
                       for v in node.values)
    return None


def _is_logger(node: ast.expr) -> bool:
    if isinstance(node, ast.Call):
        return isinstance(node.func, ast.Attribute) and node.func.attr == "getLogger"
    name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ""
    return name == "log" or name.endswith(("_log", "logger"))


def _roots(root: Path) -> list[Path]:
    return [p for p in (*sorted(root.glob("libs/*/src")), *sorted(root.glob("apps/*/src")), root / "core-py") if p.is_dir()]


def read_source(root: Path) -> Source:
    out = Source(exceptions={n for n, v in vars(builtins).items() if isinstance(v, type) and issubclass(v, BaseException)})
    for base in _roots(root):
        for path in sorted(base.rglob("*.py")):
            rel = path.relative_to(base)
            if "tests" in rel.parts or any(p.startswith(".") for p in rel.parts):
                continue
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
                continue   # its lines are simply not recognised
            _read_module(out, rel, tree)
    return out


def _read_module(out: Source, rel: Path, tree: ast.Module) -> None:
    module = rel.as_posix()
    dotted = ".".join(rel.with_suffix("").parts)
    names: dict[str, str] = {}   # logger variable -> the name it was made with
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and _is_logger(node.value) and node.value.args:
            arg = node.value.args[0]
            for target in node.targets:
                if isinstance(target, ast.Name) and isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    names[target.id] = arg.value
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.functions.setdefault(module, set()).add(node.name)
        elif isinstance(node, ast.ClassDef) and node.name.endswith(("Error", "Exception")):
            out.exceptions.add(node.name)
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == "Tool" and node.args:
                if (name := _message(node.args[0])) and re.fullmatch(r"[a-z][a-z0-9_]{0,40}", name):
                    out.tools.add(name)
            if isinstance(func, ast.Attribute) and func.attr in LEVELS and _is_logger(func.value) and node.args:
                text = _message(node.args[0])
                if text is None:
                    continue
                pattern, kinds, literal = _compile(text)
                if literal >= MIN_LITERAL:
                    var = func.value.id if isinstance(func.value, ast.Name) else ""
                    out.templates.append(Template(module, names.get(var, dotted), LEVELS[func.attr], text, pattern,
                                                  kinds, literal))


@dataclass
class Entry:
    level: str
    module: str
    text: str
    count: int = 0
    last: float | None = None   # when, as seconds since 1970, if the log says
    extra: list[str] = field(default_factory=list)   # allowlisted values of the last such line


@dataclass
class Logs:
    entries: dict[tuple[str, str, str], Entry] = field(default_factory=dict)
    dropped: int = 0
    turns: dict[str, int] = field(default_factory=dict)       # outcome -> how often, from ``core_turn`` lines
    turn_ms: dict[str, list[float]] = field(default_factory=dict)
    tracebacks: list[str] = field(default_factory=list)       # "household/brain.py:12 in reply", "ValueError"


TURN_OUTCOMES = frozenset({"complete", "error", "timeout", "cancelled", "ignored"})
TURN_STAGES = frozenset({"policy_setup", "core_total", "first_delta", "first_token", "home_read", "classify", "router",
                         "addressed"})


class Reader:
    def __init__(self, source: Source, *, numbers: bool, words: Collection[str] = ()) -> None:
        self.source, self.numbers = source, numbers
        self.words = {w.casefold() for w in words}
        self.out = Logs()
        self._in_traceback = False
        self._ordered = sorted(source.templates, key=lambda t: -t.literal)

    def feed(self, lines: Iterable[tuple[float | None, str]]) -> None:
        for when, line in lines:
            if line.strip():
                self._line(when, line.rstrip("\r\n")[:MAX_LINE])

    def _line(self, when: float | None, line: str) -> None:
        if line == _TRACEBACK:
            self._in_traceback = True
            self._trace("Traceback")
            return
        if self._in_traceback:
            if frame := _FRAME.match(line):
                self._frame(*frame.groups())
                return
            if line.startswith((" ", "\t")):   # the source line under a frame: left out
                return
            self._in_traceback = False
            if (exc := _EXC.match(line)) and (name := exc.group(1).rsplit(".", 1)[-1]) in self.source.exceptions:
                self._trace(name)
                return
        prefix = _PREFIX.match(line)
        assert prefix is not None   # every part of it is optional
        level, logger = prefix.group(1), prefix.group(2)
        message = line[prefix.end():]
        if logger == "core_turn":
            message = line[prefix.start(2):]
        if message.startswith("core_turn "):
            if self._turn(message[len("core_turn "):]):
                return
            self.out.dropped += 1
            return
        found = [(t, m) for t in self._ordered if (level is None or t.level == level) and (m := t.pattern.match(message))]
        here = [(t, m) for t, m in found if logger in (t.logger, t.module)]
        if logger is not None and not here:
            # "name: " was the start of the message itself, not a logger's name
            whole = line[prefix.start(2):]
            found = [(t, m) for t in self._ordered if (level is None or t.level == level) and (m := t.pattern.match(whole))]
        if not (here or found):
            self.out.dropped += 1
            return
        template, match = (here or found)[0]
        entry = self.out.entries.setdefault((template.level, template.module, template.text),
                                            Entry(template.level, template.module, template.text))
        entry.count += 1
        entry.last = when if when is not None else entry.last
        entry.extra = self._extra(template, match)

    def _extra(self, template: Template, match: re.Match[str]) -> list[str]:
        out = []
        for place, (kind, value) in enumerate(zip(template.kinds, match.groups(), strict=True), 1):
            if kind in _NUMERIC:
                if self.numbers and _NUMBER.fullmatch(value):
                    out.append(f"#{place}={value}")
            elif (plain := value.strip("'\"")).casefold() in self.words:
                out.append(f"#{place}={plain}")
            elif plain in self.source.exceptions:
                out.append(f"#{place}={plain}")
        return out

    def _trace(self, item: str) -> None:
        if len(self.out.tracebacks) < 60:
            self.out.tracebacks.append(item)

    def _frame(self, path: str, number: str, function: str) -> None:
        posix = path.replace("\\", "/")
        for module, functions in self.source.functions.items():
            if posix.endswith("/" + module):
                self._trace(f"  {module}:{int(number)}" + (f" in {function}" if function in functions else ""))
                return
        self._trace("  (frame outside this software)")

    def _turn(self, raw: str) -> bool:
        try:
            record = json.loads(raw)
            outcome, timings = record["outcome"], record["ms"]
            if outcome not in TURN_OUTCOMES or not isinstance(timings, dict):
                return False
        except (ValueError, KeyError, TypeError):
            return False
        self.out.turns[outcome] = self.out.turns.get(outcome, 0) + 1
        for key, value in timings.items():
            if key in TURN_STAGES and isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < 1e9:
                self.out.turn_ms.setdefault(key, []).append(float(value))
        return True


def journal_lines(text: str) -> Iterable[tuple[float | None, str]]:
    """``journalctl -o json`` output, or ordinary lines, as (time, line). A message of several lines is split."""
    for raw in text.splitlines():
        when, message = None, raw
        if raw.startswith("{"):
            try:
                record = json.loads(raw)
                message = record["MESSAGE"]
                when = int(record["__REALTIME_TIMESTAMP"]) / 1e6
            except (ValueError, KeyError, TypeError):
                message = raw
        if isinstance(message, str):   # journald gives bytes that are not text as a list of numbers
            for line in message.split("\n"):
                yield when, line
