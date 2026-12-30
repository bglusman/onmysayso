"""CLI entry point delegating to ``onmysayso_tools.skill_index``."""

from __future__ import annotations

from onmysayso_tools.skill_index import main

if __name__ == "__main__":
    raise SystemExit(main())
