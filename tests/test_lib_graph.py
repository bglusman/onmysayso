"""The lib dependency graph in docs/STRUCTURE.md is the spec: declared deps must stay within it, it must stay
acyclic, and a lib's code and tests may import only itself and its declared deps (never spikes, demo, apps,
checks or the root tests). Each lib ships a short README and its own tests."""

import ast
from pathlib import Path

from checks.lib_graph import ROOT, closure, cycle, declared, documented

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
            if mod in FORBIDDEN_TOP or (mod.startswith("librarian_") and mod not in allowed):
                bad.append(f"{path}: imports {mod}")
    return bad


def lib_files(lib: str) -> dict[str, str]:
    base = ROOT / "libs" / lib
    return {str(p.relative_to(ROOT)): p.read_text() for p in sorted(base.rglob("*.py")) if ".venv" not in p.parts}


def test_documented_graph_is_acyclic_and_complete():
    doc = documented()
    assert set(doc) == {f"librarian-{n}" for n in
                        ("providers", "memory", "infra", "protocol", "router", "voice", "bench", "tools")}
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
        assert list((base / "tests").glob("test_*.py")) or lib == "librarian-infra", lib


# ------------------------------------------------------------------ seeded violations fail


def test_seeded_cycle_is_caught():
    assert cycle({"a": {"b"}, "b": {"c"}, "c": {"a"}}) is not None
    assert cycle({"a": {"b"}, "b": set()}) is None


def test_seeded_undeclared_or_spike_import_is_caught():
    graph = {"librarian-a": {"librarian-b"}, "librarian-b": set(), "librarian-c": set()}
    files = {"x.py": "import librarian_b\nfrom librarian_c import y\n", "t.py": "def f():\n    import spikes.results\n"}
    assert import_violations("librarian-a", files, graph) == ["t.py: imports spikes", "x.py: imports librarian_c"]


def test_documented_table_parses(tmp_path: Path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "STRUCTURE.md").write_text(
        "| `librarian-x` (`librarian_x`) | - | a |\n| `librarian-y` (`librarian_y`) | x, z | b |\n")
    assert documented(tmp_path) == {"librarian-x": set(), "librarian-y": {"librarian-x", "librarian-z"}}


def test_affected_follows_deps_and_the_gate():
    from checks.lib_graph import affected
    graph = {"librarian-a": {"librarian-b"}, "librarian-b": set()}
    assert affected("librarian-a", ["libs/librarian-b/src/b/x.py"], graph)
    assert not affected("librarian-b", ["libs/librarian-a/src/a/x.py", "docs/x.md"], graph)
    assert affected("librarian-b", ["scripts/check"], graph)
