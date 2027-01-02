"""The lib dependency graph in docs/STRUCTURE.md is the spec: declared deps must stay within it, it must stay
acyclic, and a lib's code and tests may import only itself and its declared deps (never spikes, demo, apps,
checks or the root tests). Each lib ships a short README and its own tests."""

import ast
from pathlib import Path

import pytest

from checks.lib_graph import ROOT, closure, cycle, declared, declared_apps, documented, documented_apps

FORBIDDEN_TOP = {"spikes", "demo", "ptt_demo", "checks", "tests"}


def top_imports(src: str) -> set[str]:
    out = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Import):
            out |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            out.add(n.module.split(".")[0])
    return out


def import_violations(lib: str, files: dict[str, str], graph: dict[str, set[str]]) -> list[str]:
    allowed = {d.replace("-", "_") for d in closure(lib, graph)}
    bad = []
    for path, src in sorted(files.items()):
        for mod in sorted(top_imports(src)):
            if mod in FORBIDDEN_TOP or (mod.startswith("onmysayso_") and mod not in allowed):
                bad.append(f"{path}: imports {mod}")
    return bad


def lib_files(lib: str) -> dict[str, str]:
    base = ROOT / "libs" / lib
    return {str(p.relative_to(ROOT)): p.read_text() for p in sorted(base.rglob("*.py")) if ".venv" not in p.parts}


def test_documented_graph_is_acyclic_and_complete():
    doc = documented()
    assert set(doc) == {f"onmysayso-{n}" for n in
                        ("providers", "memory", "infra", "protocol", "lua", "programs", "router", "voice", "bench", "tools", "client", "books", "policy")}
    assert all(d in doc for deps in doc.values() for d in deps)
    assert cycle(doc) is None


def test_declared_deps_stay_within_the_documented_graph():
    doc, dec = documented(), declared()
    assert set(dec) <= set(doc), "every libs/* dir must be in docs/STRUCTURE.md"
    assert {k: sorted(v - doc[k]) for k, v in dec.items() if v - doc[k]} == {}


def test_libs_import_only_their_declared_deps():
    dec = declared()
    assert {lib: b for lib in dec if (b := import_violations(lib, lib_files(lib), dec))} == {}


def test_each_lib_has_a_short_readme_and_tests():
    for lib in declared():
        base = ROOT / "libs" / lib
        assert len((base / "README.md").read_text().splitlines()) <= 35, lib
        assert list((base / "tests").glob("test_*.py")) or lib == "onmysayso-infra", lib


def app_import_violations(app: str, files: dict[str, str], graph: dict[str, set[str]], apps: set[str]) -> list[str]:
    """An app's code and tests may import itself, its declared deps (libs and apps, transitively) and nothing from
    spikes, checks or the root tests. Another app's module is an import like any lib's."""
    allowed = {d.replace("-", "_") for d in closure(app, graph)}
    others = {a.replace("-", "_") for a in apps}
    bad = []
    for path, src in sorted(files.items()):
        for mod in sorted(top_imports(src)):
            if mod in FORBIDDEN_TOP - others or ((mod.startswith("onmysayso_") or mod in others) and mod not in allowed):
                bad.append(f"{path}: imports {mod}")
    return bad


def app_files(app: str) -> dict[str, str]:
    base = ROOT / "apps" / app
    return {str(p.relative_to(ROOT)): p.read_text() for p in sorted(base.rglob("*.py")) if ".venv" not in p.parts}


def test_declared_app_deps_stay_within_the_documented_graph():
    doc, dec = documented_apps(), declared_apps()
    assert set(dec) == set(doc), "every apps/* dir needs a row in docs/STRUCTURE.md and the reverse"
    assert {k: sorted(v - doc[k]) for k, v in dec.items() if v - doc[k]} == {}
    assert cycle({**declared(), **dec}) is None


def test_apps_import_only_their_declared_deps():
    graph = {**declared(), **declared_apps()}
    apps = set(declared_apps())
    assert {a: b for a in apps if (b := app_import_violations(a, app_files(a), graph, apps))} == {}


# ------------------------------------------------------------------ seeded violations fail


def test_seeded_cycle_is_caught():
    assert cycle({"a": {"b"}, "b": {"c"}, "c": {"a"}}) is not None
    assert cycle({"a": {"b"}, "b": set()}) is None


def test_seeded_undeclared_or_spike_import_is_caught():
    graph = {"onmysayso-a": {"onmysayso-b"}, "onmysayso-b": set(), "onmysayso-c": set()}
    files = {"x.py": "import onmysayso_b\nfrom onmysayso_c import y\n", "t.py": "def f():\n    import spikes.results\n"}
    assert import_violations("onmysayso-a", files, graph) == ["t.py: imports spikes", "x.py: imports onmysayso_c"]


def test_documented_table_parses(tmp_path: Path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "STRUCTURE.md").write_text(
        "| `onmysayso-x` (`onmysayso_x`) | - | a |\n| `onmysayso-y` (`onmysayso_y`) | x, z | b |\n")
    assert documented(tmp_path) == {"onmysayso-x": set(), "onmysayso-y": {"onmysayso-x", "onmysayso-z"}}


def test_affected_follows_deps_and_the_gate():
    from checks.lib_graph import affected
    graph = {"onmysayso-a": {"onmysayso-b"}, "onmysayso-b": set()}
    assert affected("onmysayso-a", ["libs/onmysayso-b/src/b/x.py"], graph)
    assert not affected("onmysayso-b", ["libs/onmysayso-a/src/a/x.py", "docs/x.md"], graph)
    assert affected("onmysayso-b", ["scripts/check"], graph)


def test_seeded_app_import_and_dependency_violations_are_caught():
    graph = {"onmysayso-a": set(), "onmysayso-b": set(), "app-x": {"onmysayso-a"}, "app-y": set()}
    files = {"x.py": "import onmysayso_a\nimport onmysayso_b\nfrom app_y import z\n", "t.py": "import spikes\nimport app_x\n"}
    assert app_import_violations("app-x", files, graph, {"app-x", "app-y"}) == [
        "t.py: imports spikes", "x.py: imports app_y", "x.py: imports onmysayso_b"]
    assert app_import_violations("app-y", {"t.py": "import app_x\n"}, graph, {"app-x", "app-y"}) == ["t.py: imports app_x"]


def test_declared_apps_reads_apps_and_rejects_a_missing_workspace_source(tmp_path: Path):
    for name, extra in (("one", ""), ("two", '[tool.uv.sources]\nonmysayso-x = { workspace = true }\none = { workspace = true }\n')):
        d = tmp_path / "apps" / name
        d.mkdir(parents=True)
        deps = '"onmysayso-x", "one"' if name == "two" else ""
        (d / "pyproject.toml").write_text(f'[project]\nname = "{name}"\ndependencies = [{deps}]\n{extra}')
    assert declared_apps(tmp_path) == {"one": set(), "two": {"onmysayso-x", "one"}}
    (tmp_path / "apps" / "two" / "pyproject.toml").write_text('[project]\nname = "two"\ndependencies = ["onmysayso-x"]\n')
    with pytest.raises(ValueError, match="workspace"):
        declared_apps(tmp_path)


def test_documented_apps_table_parses(tmp_path: Path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "STRUCTURE.md").write_text(
        "| `onmysayso-x` (`onmysayso_x`) | - | a |\n| `onmysayso-y` (`onmysayso_y`) | x | b |\n"
        "| app `one` (`one`) | none | c |\n| app `two` (`two`) | y, one | d |\n| app `three` (`t`) | all libs except y | e |\n")
    assert documented_apps(tmp_path) == {"one": set(), "two": {"onmysayso-y", "one"}, "three": {"onmysayso-x"}}
