"""Model-facing tool name and JSON schema for sandboxed Lua 5.4 programs."""

from __future__ import annotations

from typing import Any

PROGRAM_TOOL = "run_program"


def program_schema(max_runtime_s: float = 25.0, max_tool_calls: int = 50, *, max_sleep_s: float = 30.0,
                   goes_on: bool = False, running: bool = False) -> dict[str, Any]:
    """Schema for the sandboxed Lua 5.4 program tool (offered only when programs are enabled). ``goes_on``: a program that takes
    longer than a turn goes on after it. ``running``: one is, so it can be stopped."""
    later = (
        "Use it for everything that is to be done later, or step by step over time: sleep, then call. A timer cannot do that, "
        "it only announces. A program that sleeps for more than a few seconds goes on by itself after your reply. Then locks and covers "
        "are refused, and a step that fails ends it. If it only looked things up, the user hears what it prints when it ends, so print "
        "one full sentence; if it changed anything, nobody hears it. "
        "Work out the exact value for every step, such as a level in percent, and let loops end.\n"
    ) if goes_on else ""
    desc = (
        "Run a short sandboxed Lua 5.4 program to chain multiple tool calls, wait between steps, or branch on tool "
        "results. Use this when a request needs delays, loops, or conditional steps; for a single tool call, call "
        "that tool directly.\n" + later +
        f"Available functions: call(tool_name, args_table) -> string, sleep(seconds) (max {max_sleep_s:g}s each, "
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
    if goes_on:
        desc += (
            "\n\nExample 3 (steps over time):\n"
            "for level = 60, 20, -10 do\n"
            '  call("home_assistant", {request = "set the hall lamp to " .. level .. "% brightness"})\n'
            "  sleep(5)\n"
            "end"
        )
    properties: dict[str, Any] = {"code": {"type": "string", "description": "Short sandboxed Lua 5.4 program to run."}}
    if running:
        properties["stop"] = {"type": "boolean", "description": "true: end what is still running in the background, when that is what the user wants stopped. With code, "
                                                                "that program is run instead of it; without, nothing else is done."}
    return {
        "type": "function",
        "function": {
            "name": PROGRAM_TOOL,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": [] if running else ["code"],
            },
        },
    }
