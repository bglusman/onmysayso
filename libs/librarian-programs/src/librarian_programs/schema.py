"""Model-facing tool name and JSON schema for sandboxed Lua 5.4 programs."""

from __future__ import annotations

from typing import Any

PROGRAM_TOOL = "run_program"


def program_schema(max_runtime_s: float = 25.0, max_tool_calls: int = 50) -> dict[str, Any]:
    """Schema for the sandboxed Lua 5.4 program tool (offered only when programs are enabled)."""
    desc = (
        "Run a short sandboxed Lua 5.4 program to chain multiple tool calls, wait between steps, or branch on tool "
        "results. Use this when a request needs delays, loops, or conditional steps; for a single tool call, call "
        "that tool directly.\n"
        f"Available functions: call(tool_name, args_table) -> string, sleep(seconds) (max 30s each, "
        f"{max_runtime_s:g}s total), print(...), tools(), contains(s, sub), icontains(s, sub), startswith(s, p), "
        f"endswith(s, p), lower(s), upper(s), trim(s), split(s, sep), replace(s, old, new). Max {max_tool_calls} "
        "tool calls. No os/io/require/pcall/coroutines. Use Lua syntax (~= for not-equal, .. to join strings).\n\n"
        "Example 1 (delay between actions):\n"
        'call("home_assistant", {request = "turn off the office light"})\n'
        "sleep(3)\n"
        'call("home_assistant", {request = "turn on the office light"})\n'
        'print("blinked office light")\n\n'
        "Example 2 (condition on a tool result):\n"
        'local r = call("home_assistant", {request = "is the porch light on"})\n'
        'if icontains(r, "on") then\n'
        '  call("home_assistant", {request = "turn off the porch light"})\n'
        '  print("turned porch light off")\n'
        "else\n"
        '  print("porch light was already off")\n'
        "end"
    )
    return {
        "type": "function",
        "function": {
            "name": PROGRAM_TOOL,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Short sandboxed Lua 5.4 program to run."},
                },
                "required": ["code"],
            },
        },
    }
