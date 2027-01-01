"""Every third-party or workspace import in libs/*/src and apps/*/src is either a direct dependency in that
member's pyproject.toml, an ImportError-guarded optional dependency, or a documented non-workspace runtime import."""

from __future__ import annotations

import ast
import importlib.metadata
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Packages whose Python import name differs from their PyPI distribution name (when not installed locally).
IMPORT_ALIASES: dict[str, set[str]] = {
    "azure": {"azure-identity", "azure-storage-blob"},
    "kaldi_native_fbank": {"kaldi-native-fbank"},
    "mlx_audio": {"mlx-audio"},
    "mlx_whisper": {"mlx-whisper"},
    "parselmouth": {"praat-parselmouth"},
    "sherpa_onnx": {"sherpa-onnx"},
}

# Imports that are intentionally NOT in uv.lock / pyproject.toml for a member, and must remain ImportError-guarded.
EXTERNAL_ONLY: dict[tuple[str, str], str] = {
    ("apps/mlx-stt-server", "mlx"): "mlx-audio==0.6.13 lives in the server's own venv (conflicts with ha-chatterbox-tts 0.6.9)",
    ("apps/mlx-stt-server", "mlx_audio"): "mlx-audio==0.6.13 lives in the server's own venv (conflicts with ha-chatterbox-tts 0.6.9)",
    ("apps/ptt-demo", "kokoro_onnx"): "eval-only wake clip generator; not in uv.lock",
    ("libs/onmysayso-router", "anyjev"): "eval-only vendor venv; not in uv.lock",
    ("libs/onmysayso-router", "laya"): "eval-only vendor venv; not in uv.lock",
    ("libs/onmysayso-router", "mlx"): "eval-only vendor venv (Apple silicon); not declared by onmysayso-router",
    ("libs/onmysayso-router", "mlx_lm"): "eval-only vendor venv; not in uv.lock",
}

# Non-package source trees loaded via explicit sys.path setup (keyed by exact repo-relative file path and module).
PATH_DOOR_IMPORTS: dict[tuple[str, str], str] = {
    ("apps/household-admin/src/household_admin/core.py", "household"): "core-py/ is loaded onto sys.path via CORE_PY",
}


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _dep_name(spec: str) -> str:
    return _norm(re.split(r"[\s<>=!~\[;]", spec, maxsplit=1)[0])


def _is_import_error_handler(handlers: list[ast.ExceptHandler]) -> bool:
    for h in handlers:
        if isinstance(h.type, ast.Name) and h.type.id in {"ImportError", "ModuleNotFoundError"}:
            return True
        if isinstance(h.type, ast.Tuple) and any(
            isinstance(e, ast.Name) and e.id in {"ImportError", "ModuleNotFoundError"} for e in h.type.elts
        ):
            return True
    return False


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _member_modules(member_dir: Path) -> set[str]:
    src = member_dir / "src"
    if not src.is_dir():
        return set()
    mods = {
        p.name for p in src.iterdir()
        if p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__" and not p.name.endswith(".egg-info")
    }
    mods |= {p.stem for p in src.glob("*.py")}
    return mods


def _installed_map(root: Path) -> dict[str, set[str]]:
    mod_to_dists: dict[str, set[str]] = {}
    for mod, dists in importlib.metadata.packages_distributions().items():
        mod_to_dists.setdefault(mod, set()).update(_norm(d) for d in dists)
    for mod, dists in IMPORT_ALIASES.items():
        mod_to_dists.setdefault(mod, set()).update(dists)
    for py in sorted([*(root / "libs").glob("*/pyproject.toml"), *(root / "apps").glob("*/pyproject.toml")]):
        data = tomllib.loads(py.read_text())
        dist = _norm(data["project"]["name"])
        for mod in _member_modules(py.parent):
            mod_to_dists.setdefault(mod, set()).add(dist)
    return mod_to_dists


def _collect_imports(source: str, filename: str) -> list[tuple[str, int, bool]]:
    """Return ``(top_module, lineno, import_error_guarded)`` for every non-TYPE_CHECKING import."""
    tree = ast.parse(source, filename=filename)
    found: list[tuple[str, int, bool]] = []

    def walk(node: ast.AST, *, guarded: bool) -> None:
        if isinstance(node, ast.Try):
            in_guard = guarded or _is_import_error_handler(node.handlers)
            for child in node.body:
                walk(child, guarded=in_guard)
            for handler in node.handlers:
                for child in handler.body:
                    walk(child, guarded=guarded)
            for child in (*node.orelse, *node.finalbody):
                walk(child, guarded=guarded)
            return
        if isinstance(node, ast.If) and _is_type_checking(node.test):
            for child in node.orelse:
                walk(child, guarded=guarded)
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((alias.name.split(".")[0], node.lineno, guarded))
            return
        if isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                found.append((node.module.split(".")[0], node.lineno, guarded))
            return
        for child in ast.iter_child_nodes(node):
            walk(child, guarded=guarded)

    walk(tree, guarded=False)
    return found


def member_violations(
    member_dir: Path,
    root: Path,
    mod_to_dists: dict[str, set[str]],
    *,
    external_only: dict[tuple[str, str], str] = EXTERNAL_ONLY,
    path_doors: dict[tuple[str, str], str] = PATH_DOOR_IMPORTS,
) -> list[str]:
    data = tomllib.loads((member_dir / "pyproject.toml").read_text())
    proj = data["project"]
    deps = {_dep_name(d) for d in proj.get("dependencies", [])}
    opt_deps = {_dep_name(d) for grp in proj.get("optional-dependencies", {}).values() for d in grp}
    own_mods = _member_modules(member_dir)
    member_rel = member_dir.relative_to(root).as_posix()
    src_dir = member_dir / "src"
    if not src_dir.is_dir():
        return []
    violations: list[str] = []
    for py_file in sorted(src_dir.rglob("*.py")):
        rel = py_file.relative_to(root).as_posix()
        for mod, lineno, guarded in _collect_imports(py_file.read_text(), rel):
            if mod in sys.stdlib_module_names or mod == "__future__" or mod in own_mods:
                continue
            if (rel, mod) in path_doors:
                continue
            dists = mod_to_dists.get(mod, {_norm(mod)})
            if dists & deps:
                continue
            if guarded and ((dists & opt_deps) or (member_rel, mod) in external_only):
                continue
            if dists & opt_deps:
                reason = "optional dependency import is not guarded by except ImportError"
            elif guarded:
                reason = "guarded import is neither an optional dependency nor listed in EXTERNAL_ONLY"
            else:
                reason = "undeclared import"
            violations.append(f"{rel}:{lineno}: imports {mod} ({reason})")
    return violations


def test_every_member_src_import_is_declared_or_guarded_optional() -> None:
    mod_to_dists = _installed_map(ROOT)
    members = sorted([*(ROOT / "libs").glob("*/pyproject.toml"), *(ROOT / "apps").glob("*/pyproject.toml")])
    assert members, "no workspace members found"
    bad: list[str] = []
    for py in members:
        bad.extend(member_violations(py.parent, ROOT, mod_to_dists))
    assert bad == [], "\n".join(bad)


def test_seeded_dependency_violations_are_caught(tmp_path: Path) -> None:
    pkg = tmp_path / "libs" / "demo-lib"
    src = pkg / "src" / "demo_lib"
    src.mkdir(parents=True)
    (pkg / "pyproject.toml").write_text(
        '[project]\nname = "demo-lib"\nversion = "0.0.0"\n'
        'dependencies = ["declared-pkg"]\n'
        '[project.optional-dependencies]\nopt = ["optional-pkg"]\n'
    )
    (src / "__init__.py").write_text("")
    (src / "ok.py").write_text(
        "from __future__ import annotations\n"
        "import json\n"
        "from typing import TYPE_CHECKING\n"
        "import declared_pkg\n"
        "from demo_lib import __init__\n"
        "if TYPE_CHECKING:\n"
        "    import only_for_types\n"
        "def load():\n"
        "    try:\n"
        "        import optional_pkg\n"
        "    except ImportError as exc:\n"
        "        raise ImportError('missing') from exc\n"
    )
    assert member_violations(pkg, tmp_path, _installed_map(tmp_path)) == []

    (src / "bad.py").write_text(
        "import undeclared_pkg\n"
        "import optional_pkg\n"
        "def broad_guard():\n"
        "    try:\n"
        "        import other_pkg\n"
        "    except Exception:\n"
        "        return None\n"
        "def unapproved_guard():\n"
        "    try:\n"
        "        import mystery_pkg\n"
        "    except ImportError:\n"
        "        return None\n"
    )
    bad = member_violations(pkg, tmp_path, _installed_map(tmp_path))
    assert bad == [
        "libs/demo-lib/src/demo_lib/bad.py:1: imports undeclared_pkg (undeclared import)",
        "libs/demo-lib/src/demo_lib/bad.py:2: imports optional_pkg (optional dependency import is not guarded by except ImportError)",
        "libs/demo-lib/src/demo_lib/bad.py:5: imports other_pkg (undeclared import)",
        "libs/demo-lib/src/demo_lib/bad.py:10: imports mystery_pkg (guarded import is neither an optional dependency nor listed in EXTERNAL_ONLY)",
    ]
