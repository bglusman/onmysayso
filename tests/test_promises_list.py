"""tests/promises.toml is complete and truthful about its own tests."""

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = tomllib.loads((ROOT / "tests" / "promises.toml").read_text())
PROMISES = DATA["promise"]
PLAN = ROOT / "docs" / "DECISIONS.md"
PLAN_DECISION_RE = re.compile(r"^\| \**(D\d+)\b", re.M)

_OUTCOME_PLUGIN = """
import json
import os

def pytest_runtest_logreport(report):
    rec = {
        "nodeid": report.nodeid,
        "when": report.when,
        "outcome": report.outcome,
        "wasxfail": hasattr(report, "wasxfail"),
    }
    with open(os.environ["PROMISE_OUTCOME_FILE"], "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\\n")
"""


def _xfails(path: Path) -> dict[str, bool | None]:
    """test name -> None if not xfail, else whether the xfail is strict."""
    found: dict[str, bool | None] = {}
    for node in ast.parse(path.read_text()).body:
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) or not node.name.startswith("test_"):
            continue
        found[node.name] = None
        for dec in node.decorator_list:
            if isinstance(dec, ast.Attribute | ast.Name) and ast.unparse(dec).endswith("mark.xfail"):
                found[node.name] = False
            elif isinstance(dec, ast.Call) and ast.unparse(dec.func).endswith("mark.xfail"):
                found[node.name] = any(k.arg == "strict" and ast.literal_eval(k.value) is True for k in dec.keywords)
    return found


def _plan_decisions(text: str) -> set[str]:
    return set(PLAN_DECISION_RE.findall(text))


def unpassed(promises: list[dict], *, root: Path = ROOT) -> list[str]:
    """Run every kept promise's named test under pytest and require every collected case to pass (no skip, no xfail)."""
    kept = [(p["id"], str(p["test"])) for p in promises if p.get("status") == "kept" and p.get("test")]
    if not kept:
        return []
    targets = list(dict.fromkeys(test for _, test in kept))
    with tempfile.TemporaryDirectory() as tmp:
        plugin_dir = Path(tmp)
        (plugin_dir / "_promise_outcome_plugin.py").write_text(_OUTCOME_PLUGIN)
        out_file = plugin_dir / "outcomes.jsonl"
        env = dict(os.environ)
        env["PROMISE_OUTCOME_FILE"] = str(out_file)
        env["PYTHONPATH"] = (
            f"{plugin_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(plugin_dir)
        )
        subprocess.run(
            [
                sys.executable, "-m", "pytest", "--no-header", "-q",
                "-o", "addopts=", "--rootdir=.", "-p", "no:cacheprovider",
                "-p", "_promise_outcome_plugin", *targets,
            ],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        records = [json.loads(line) for line in out_file.read_text().splitlines() if line] if out_file.is_file() else []
    by_nodeid: dict[str, dict[str, tuple[str, bool]]] = {}
    for rec in records:
        by_nodeid.setdefault(rec["nodeid"], {})[rec["when"]] = (rec["outcome"], bool(rec["wasxfail"]))

    bad: list[str] = []
    for name, target in kept:
        matched = {nid: phases for nid, phases in by_nodeid.items() if nid == target or nid.startswith(f"{target}[")}
        if not matched:
            bad.append(f"{name}: kept, but its test did not run ({target})")
            continue
        for nid, phases in sorted(matched.items()):
            for when in ("setup", "call", "teardown"):
                outcome, wasxfail = phases.get(when, ("missing", False))
                if outcome != "passed" or wasxfail:
                    note = "xfail" if wasxfail else outcome
                    bad.append(f"{name}: kept, but {nid} did not pass ({when}={note})")
                    break
    return bad


def problems(promises: list[dict], *, root: Path = ROOT, run_kept: bool = True) -> list[str]:
    bad: list[str] = []
    ids = [p["id"] for p in promises]
    bad += [f"{i}: listed twice" for i in sorted({i for i in ids if ids.count(i) > 1})]
    kept_to_run: list[dict] = []
    for p in promises:
        name, status, test = p["id"], p.get("status"), p.get("test")
        if status not in ("kept", "missing", "unchecked", "superseded"):
            bad.append(f"{name}: unknown status {status!r}")
        if status in ("missing", "unchecked"):
            where = root / p["tracked"] if p.get("tracked") else None
            if where is None or not where.is_file() or f"`{name}`" not in where.read_text():
                bad.append(f"{name}: {status} needs a document that names it (tracked)")
        if status == "kept" and not test:
            bad.append(f"{name}: kept needs a test")
        if status == "superseded" and not p.get("note"):
            bad.append(f"{name}: superseded needs a note")
        if test:
            file, _, func = test.partition("::")
            test_path = root / file
            tests = _xfails(test_path) if test_path.is_file() else {}
            if func not in tests:
                bad.append(f"{name}: no such test {test}")
            elif status == "kept" and tests[func] is not None:
                bad.append(f"{name}: kept, but its test is expected to fail")
            elif status == "kept":
                kept_to_run.append(p)
            elif status == "missing" and tests[func] is not True:
                bad.append(f"{name}: missing, so its test must be xfail(strict=True)")
    if run_kept and kept_to_run:
        bad += unpassed(kept_to_run, root=root)
    promises_test = root / "core-py" / "tests" / "test_promises.py"
    if promises_test.is_file():
        listed = {t["test"].partition("::")[2] for t in promises if t.get("test") and t.get("status") == "missing"}
        for func, strict in _xfails(promises_test).items():
            if strict is not None and func not in listed:
                bad.append(f"{func}: expected to fail but no missing promise names it")
    return bad


def test_every_promise_is_accounted_for() -> None:
    assert problems(PROMISES, run_kept=False) == []


def test_every_kept_promise_really_passes() -> None:
    assert unpassed(PROMISES) == []


def test_every_plan_decision_is_accounted_for() -> None:
    rows = _plan_decisions(PLAN.read_text())
    assert rows, "plan decision regex matched no rows"
    assert "D29" in rows, "plan decision regex missed bold row D29"
    covered = {d for p in PROMISES for d in p.get("decisions", [])} | set(DATA["not_behaviour"])
    assert rows - covered == set(), "plan decisions that are neither a promise nor marked not behaviour"


def test_the_checks_catch_a_false_claim(tmp_path: Path) -> None:
    (tmp_path / "core-py" / "tests").mkdir(parents=True)
    fake_promises = tmp_path / "core-py" / "tests" / "test_promises.py"
    fake_promises.write_text(
        "import pytest\n"
        "@pytest.mark.xfail(strict=True)\n"
        "def test_strict(): assert False\n"
        "@pytest.mark.xfail(strict=False)\n"
        "def test_nonstrict(): assert False\n"
        "@pytest.mark.xfail\n"
        "def test_bare_xfail(): assert False\n"
        "def test_plain(): assert True\n"
    )
    (tmp_path / "gaps.md").write_text("`dup` `ns` `px`\n")
    gaps = {"tracked": "gaps.md"}
    assert any("listed twice" in b for b in problems(
        [{"id": "dup", "status": "unchecked", **gaps}, {"id": "dup", "status": "unchecked", **gaps}],
        root=tmp_path,
    ))
    assert any("unknown status" in b for b in problems([{"id": "u", "status": "maybe"}], root=tmp_path))
    assert any("needs a document" in b for b in problems([{"id": "m", "status": "missing"}], root=tmp_path))
    assert any("needs a document" in b for b in problems([{"id": "m", "status": "missing", **gaps}], root=tmp_path))
    assert any("needs a document" in b for b in problems([{"id": "dup", "status": "missing", "tracked": "nowhere.md"}], root=tmp_path))
    assert not any("needs a document" in b for b in problems([{"id": "dup", "status": "missing", **gaps}], root=tmp_path))
    assert any("needs a document" in b for b in problems([{"id": "c", "status": "unchecked"}], root=tmp_path))
    assert any("kept needs a test" in b for b in problems([{"id": "k", "status": "kept"}], root=tmp_path))
    assert any("superseded needs a note" in b for b in problems([{"id": "s", "status": "superseded"}], root=tmp_path))
    assert any("no such test" in b for b in problems([{"id": "z", "status": "kept", "test": "tests/nope.py::test_x"}], root=tmp_path))
    assert any("expected to fail" in b for b in problems(
        [{"id": "x", "status": "kept", "test": "core-py/tests/test_promises.py::test_strict"}],
        root=tmp_path,
    ))
    assert any("xfail(strict=True)" in b for b in problems(
        [{"id": "ns", "status": "missing", **gaps, "test": "core-py/tests/test_promises.py::test_nonstrict"}],
        root=tmp_path,
    ))
    assert any("xfail(strict=True)" in b for b in problems(
        [{"id": "px", "status": "missing", **gaps, "test": "core-py/tests/test_promises.py::test_plain"}],
        root=tmp_path,
    ))
    assert any("no missing promise names it" in b for b in problems([], root=tmp_path))
    # Bold and plain decision rows are both parsed.
    assert _plan_decisions("| D1 Plain\n| **D29** Bold\n") == {"D1", "D29"}


@pytest.mark.parametrize(
    ("name", "source"),
    [
        ("bare_xfail", "import pytest\n@pytest.mark.xfail\ndef test_t(): assert False\n"),
        ("module_xfail", "import pytest\npytestmark = pytest.mark.xfail\ndef test_t(): assert False\n"),
        ("body_xfail", "import pytest\ndef test_t(): pytest.xfail('r')\n"),
        ("aliased_xfail", "import pytest\nxf = pytest.mark.xfail\n@xf\ndef test_t(): assert False\n"),
        ("imported_skip", "from pytest import skip\ndef test_t(): skip('r')\n"),
        ("fixture_skip", "import pytest\n@pytest.fixture\ndef f(): pytest.skip('r')\ndef test_t(f): pass\n"),
        ("param_xfail", "import pytest\n@pytest.mark.parametrize('v', [pytest.param(1, marks=pytest.mark.xfail)])\n"
                        "def test_t(v): assert False\n"),
        ("empty_parametrize", "import pytest\n@pytest.mark.parametrize('v', [])\ndef test_t(v): pass\n"),
        ("bare_xpass", "import pytest\n@pytest.mark.xfail\ndef test_t(): assert True\n"),
    ],
)
def test_a_non_passing_test_cannot_back_a_kept_promise(tmp_path: Path, name: str, source: str) -> None:
    file = tmp_path / "test_x.py"
    file.write_text(source)
    promise = [{"id": name, "status": "kept", "test": "test_x.py::test_t"}]
    assert unpassed(promise, root=tmp_path), f"{name} unexpectedly counted as passed"
    assert problems(promise, root=tmp_path), f"{name} unexpectedly passed problems()"


def test_a_passing_test_can_back_a_kept_promise(tmp_path: Path) -> None:
    (tmp_path / "test_ok.py").write_text("def test_pass(): assert True\n")
    promise = [{"id": "ok", "status": "kept", "test": "test_ok.py::test_pass"}]
    assert problems(promise, root=tmp_path) == []
