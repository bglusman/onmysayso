"""Every library module is used by the running system, or says why not.

The decision router was built, tested and imported by the old path, and by nothing in the new one. Its own tests stayed
green. A whole-library check is not enough: a running library borrows two text helpers from the router package.
This still cannot see an unused function inside a used module: promises.toml covers behaviour.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE_RUNNING = ("core-py/household", "core-py/endpoint.py")
# What actually runs in the house (ha-voice-shim is shipped by deploy/livekit/docker-compose.yaml.tmpl under the
# optional ``shim`` profile and documented as a launchd service). Add an entry point here when one is deployed; remove
# it when it is retired.
RUNNING = (*CORE_RUNNING, "apps/livekit-agent/src", "apps/esphome-satellite/src",
           "apps/local-satellite/src", "apps/web-client/src", "apps/ha-voice-shim/src")
# Modules nothing running reaches, each with why. A name covers its submodules only when it ends in ".*".
NOT_RUNNING = {
    "onmysayso_voice.speakerid.score_norm": "score calibration, measured by evals/voice_id; wired in only if it wins there",
    "onmysayso_bench.*": "evaluation tools",
    "onmysayso_tools.about": "used by apps/household-admin, which is not deployed in the house yet",
    "onmysayso_infra.*": "setup and repair tools, run by hand",
    "onmysayso_books.books_cli": "a command run by hand",
    "onmysayso_books.__main__": "the same command",
    "onmysayso_client.verify": "the smoke receipt, run by hand through `onmysayso verify`",
    "onmysayso_router.anyjev": "router experiment",
    "onmysayso_router.laya": "router experiment",
    "onmysayso_router.duplexjev": "router experiment",
    "onmysayso_voice.speakerid.evaluation": "evaluation tool",
    "onmysayso_voice.speakerid.replay_guard": "Phase 3a standalone fingerprinter; sensitive-command wiring + challenge-response follow next",
    "onmysayso_voice.transport.fake": "test double",
    "onmysayso_memory.testing": "test helpers",
    "onmysayso_memory.honcho_import": "one-off import tool",
    "onmysayso_voice.emphasis": "emphasis shadow scoring is not in the running system",
    "onmysayso_voice.emphasis_cues": "as above",
    "onmysayso_voice.speakerid.learn": "unchecked",
    "onmysayso_voice.speakerid.stt_step": "unchecked",
    "onmysayso_voice.voices": "unchecked: per-person voices",
    "onmysayso_voice.fx": "unchecked",
    "onmysayso_voice.stt": "unchecked",
    "onmysayso_providers.gemini_live": "unchecked",
    "onmysayso_providers.duplexjev": "unchecked",
}


def _modules() -> dict[str, Path]:
    out = {}
    for src in sorted((ROOT / "libs").glob("*/src")):
        for file in src.rglob("*.py"):
            parts = file.relative_to(src).with_suffix("").parts
            out[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = file
    return out


def _imports(file: Path, name: str, modules: dict[str, Path]) -> set[str]:
    """Library modules that ``file`` imports, or loads dynamically via ``import_module``/``__import__``."""
    package = name.split(".") if file.name == "__init__.py" else name.split(".")[:-1]
    found: set[str] = set()
    for node in ast.walk(ast.parse(file.read_text())):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                base = ".".join(package[: len(package) - node.level + 1] + ([node.module] if node.module else []))
            found |= {base, *(f"{base}.{a.name}" for a in node.names)}
        elif (
            isinstance(node, ast.Call)
            and (
                (isinstance(node.func, ast.Name) and node.func.id in ("import_module", "__import__"))
                or (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
            )
        ):
            target = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "name"), None)
            if isinstance(target, ast.Constant) and isinstance(target.value, str):
                found.add(target.value)
    return found & set(modules)


def reached(running: tuple[str, ...] = RUNNING) -> set[str]:
    modules = _modules()
    missing = [p for p in running if not (ROOT / p).exists()]
    assert not missing, f"entry points that no longer exist: {missing}"
    todo: list[str] = []
    for path in (ROOT / p for p in running):
        for file in path.rglob("*.py") if path.is_dir() else [path]:
            todo += _imports(file, "entry.point", modules)
    seen: set[str] = set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        parts = name.split(".")
        todo += _imports(modules[name], name, modules)
        todo += [p for p in (".".join(parts[:k]) for k in range(1, len(parts))) if p in modules]
    return seen


def _covers(entry: str, module: str) -> bool:
    return module == entry or (entry.endswith(".*") and (module + ".").startswith(entry[:-1]))


def _audit(modules: set[str], used: set[str], explained: dict[str, str]) -> tuple[list[str], list[str]]:
    unused = modules - used
    unexplained = sorted(m for m in unused if not any(_covers(e, m) for e in explained))
    stale = sorted(e for e in explained if not any(_covers(e, m) for m in unused))
    return unexplained, stale


def test_every_library_module_is_used_or_explained() -> None:
    unexplained, stale = _audit(set(_modules()), reached(), NOT_RUNNING)
    assert unexplained == [], "built but not used by anything running: wire it in, or say why in NOT_RUNNING"
    assert stale == [], "now used, or gone: remove from NOT_RUNNING"


def test_an_unused_module_in_a_used_library_is_seen() -> None:
    assert "onmysayso_router.route" in reached()  # borrowed by onmysayso_tools
    assert "onmysayso_router.anyjev" not in reached()


def test_the_core_does_not_reach_the_decision_router() -> None:
    core_used = reached(CORE_RUNNING)
    assert "onmysayso_router.gemini_decision" not in core_used
    assert "onmysayso_router.factory" not in core_used
    assert "onmysayso_router.hedged" not in core_used


def test_strings_only_count_as_imports_in_dynamic_import_calls(tmp_path: Path) -> None:
    modules = {"onmysayso_router.gemini_decision": tmp_path / "dummy.py"}
    label_only = tmp_path / "label.py"
    label_only.write_text('LOG = "onmysayso_router.gemini_decision"\n')
    assert _imports(label_only, "label", modules) == set()
    dynamic = tmp_path / "dyn.py"
    dynamic.write_text('import importlib\nimportlib.import_module("onmysayso_router.gemini_decision")\n')
    assert _imports(dynamic, "dyn", modules) == {"onmysayso_router.gemini_decision"}
    builtin = tmp_path / "bi.py"
    builtin.write_text('__import__("onmysayso_router.gemini_decision")\n')
    assert _imports(builtin, "bi", modules) == {"onmysayso_router.gemini_decision"}


def test_audit_flags_unexplained_unused_and_stale_entries() -> None:
    unexplained, stale = _audit(
        {"pkg.used", "pkg.orphan"},
        {"pkg.used"},
        {"pkg.used": "actually used now"},
    )
    assert unexplained == ["pkg.orphan"]
    assert stale == ["pkg.used"]
