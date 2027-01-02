"""Whether the compiled module is the one these sources give. An old build that cargo or uv took for current would
apply old rules without a word, so it is refused here: at install, and when the core starts."""

import zlib
from pathlib import Path

from onmysayso_policy._native import sources

LIBRARY = Path(__file__).resolve().parents[2]  # in an editable install; elsewhere there are no sources to compare


def checksum(root: Path, parts: tuple[str, ...]) -> str:
    """As ``sums.rs`` does it."""
    files = sorted((p.relative_to(root).as_posix(), p) for part in parts for p in (root / part).rglob("*.rs"))
    total = 0
    for name, path in files:
        total = zlib.crc32(name.encode() + b"\0" + path.read_bytes() + b"\0", total)
    return f"{total:08x}"


def check(library: Path = LIBRARY) -> None:
    if not (library / "rust" / "lib.rs").is_file():  # not editable: built from the sources it was installed from
        return
    expected = (checksum(library, ("rust",)), checksum(library / "generated", ("policy/src", "runtime/src")))
    if sources() != expected:
        raise ImportError(
            f"the compiled permission rules are not built from the sources in {library} (built {sources()}, sources "
            f"{expected}). Rebuild them: uv sync --reinstall-package onmysayso-policy"
        )
