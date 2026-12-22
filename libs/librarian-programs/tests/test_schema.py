"""Tests for ``librarian_programs.schema`` (``PROGRAM_TOOL`` and ``program_schema``)."""

from __future__ import annotations

import importlib
import sys

from librarian_programs.schema import PROGRAM_TOOL, program_schema


def test_program_tool_name_and_default_schema() -> None:
    assert PROGRAM_TOOL == "run_program"
    schema = program_schema()
    assert schema["type"] == "function"
    fn = schema["function"]
    assert fn["name"] == "run_program"
    params = fn["parameters"]
    assert params["type"] == "object"
    assert params["required"] == ["code"]
    assert params["properties"]["code"]["type"] == "string"

    desc = fn["description"]
    assert "25s total" in desc
    assert "Max 50 tool calls" in desc
    for helper in (
        "call(tool_name, args_table)",
        "sleep(seconds)",
        "print(...)",
        "tools()",
        "contains(s, sub)",
        "icontains(s, sub)",
        "startswith(s, p)",
        "endswith(s, p)",
        "lower(s)",
        "upper(s)",
        "trim(s)",
        "split(s, sep)",
        "replace(s, old, new)",
    ):
        assert helper in desc
    assert "Example 1" in desc
    assert "Example 2" in desc


def test_program_schema_custom_limits() -> None:
    schema = program_schema(10.0, 15)
    desc = schema["function"]["description"]
    assert "10s total" in desc
    assert "Max 15 tool calls" in desc


def test_importing_schema_does_not_import_lupa(monkeypatch) -> None:
    for mod in [k for k in sys.modules if k == "lupa" or k.startswith("lupa.")]:
        monkeypatch.delitem(sys.modules, mod, raising=False)
    monkeypatch.setitem(sys.modules, "lupa", None)
    monkeypatch.delitem(sys.modules, "librarian_programs.schema", raising=False)

    mod = importlib.import_module("librarian_programs.schema")
    assert mod.PROGRAM_TOOL == "run_program"
    assert mod.program_schema(5.0, 3)["function"]["name"] == "run_program"
