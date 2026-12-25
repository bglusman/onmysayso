"""Read-only Honcho conclusion exporter and human-approved importer CLI.

Export reads Honcho via ``HonchoClient`` (``POST /conclusions/list``) and writes ONLY the ``--out`` review file
(mode 0600, refusing overwrite unless ``--force``). Import reads only lines the owner checked ``[x]`` (using any
edited text after ``|``), deduplicates by ``meta.honcho_id``, and writes into the target zone through the same
roster, ACL, and privacy checks as live turns.

CLI:
    python -m onmysayso_memory.honcho_import export --url ... --workspace ... --peers owner --out review.txt
    python -m onmysayso_memory.honcho_import import-approved --file review.txt --zones zones.toml --zone home
"""

from __future__ import annotations

import argparse
import datetime
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from onmysayso_memory.honcho import HonchoClient
from onmysayso_memory.memory import Privacy, mode_flags
from onmysayso_memory.people import Roster, StoragePeopleMemory, load_people_config
from onmysayso_memory.zones import ZoneRegistry, load_zones_config

_SECTION_RE = re.compile(r"^\[person:([a-zA-Z0-9_.:@-]+)\]$")
_LINE_RE = re.compile(r"^\[( |x|X)\]\s+([^\s|]+)\s*\|\s*(.*)$")
_EXPORTED_AT_RE = re.compile(r"\bexported_at=(\S+)")


@dataclass(frozen=True)
class ApprovedFact:
    person: str
    honcho_id: str
    text: str


@dataclass(frozen=True)
class ImportReport:
    imported: int
    skipped_existing: int
    skipped_policy: int


def flatten_content(text: str) -> str:
    """Flatten multi-line conclusion text to a single normalized whitespace line."""
    return " ".join(str(text or "").split())


def normalize_text(text: str) -> str:
    """Case-insensitive normalized text used to deduplicate identical conclusions in export."""
    return flatten_content(text).lower()


def fetch_conclusions(client: HonchoClient, peer: str, *, page_size: int = 100) -> list[dict[str, Any]]:
    """Read-only paginated fetch of a peer's conclusions via ``POST /conclusions/list``."""
    out: list[dict[str, Any]] = []
    page = 1
    while True:
        resp = (
            client.call(
                "POST",
                "/conclusions/list",
                {"filters": {"observer_id": peer, "observed_id": peer}},
                query={"size": page_size, "page": page},
            )
            or {}
        )
        items = list(resp.get("items") or [])
        if not items:
            break
        out.extend(items)
        pages = resp.get("pages")
        total = resp.get("total")
        if pages is not None and page >= int(pages):
            break
        if total is not None and len(out) >= int(total):
            break
        if pages is None and total is None and len(items) < page_size:
            break
        page += 1
    return out


def render_export(
    by_person: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    url: str,
    workspace: str,
    exported_at: str | None = None,
    peer_ids: Mapping[str, str] | None = None,
) -> str:
    """Render conclusions into the human-reviewable text format with deduplication and provenance comments."""
    stamp = exported_at or datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [
        "# honcho-export v1",
        f"# source: {url} workspace={workspace} exported_at={stamp}",
        "# Flip [ ] to [x] to approve a fact (you may edit the text after '|'). Unchecked lines are ignored.",
    ]
    peers_map = peer_ids or {}
    for person, items in by_person.items():
        peer_label = peers_map.get(person, person)
        seen: dict[str, str] = {}
        body: list[str] = []
        kept = 0
        for item in items:
            cid = str(item.get("id") or "").strip()
            flat = flatten_content(str(item.get("content") or ""))
            if not cid or not flat:
                continue
            norm = flat.lower()
            if norm in seen:
                body.append(f"# duplicate of {seen[norm]}")
                continue
            seen[norm] = cid
            kept += 1
            level = flatten_content(str(item.get("level") or "unknown"))
            created = flatten_content(str(item.get("created_at") or "unknown"))
            body.append(f"# level={level} created={created}")
            body.append(f"[ ] {cid} | {flat}")
        lines.append("")
        lines.append(f"[person:{person}]")
        lines.append(f"# peer={peer_label} conclusions={kept}")
        lines.extend(body)
    return "\n".join(lines) + "\n"


def _write_mode_600(path: Path, text: str, *, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"refusing to overwrite existing file {path}; pass --force")
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if force else os.O_EXCL)
    fd = os.open(path, flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
    finally:
        os.chmod(path, 0o600)


def _parse_peer_specs(peers: Sequence[str | tuple[str, str]]) -> list[tuple[str, str]]:
    parsed: list[tuple[str, str]] = []
    for entry in peers:
        if isinstance(entry, tuple):
            peer_id, person = entry
        elif "=" in entry:
            peer_id, _, person = entry.partition("=")
        else:
            peer_id = person = entry
        peer_id, person = peer_id.strip(), person.strip()
        if not peer_id or not person:
            raise ValueError(f"invalid peer spec {entry!r}")
        parsed.append((peer_id, person))
    return parsed


def export_conclusions(
    client: HonchoClient,
    *,
    peers: Sequence[str | tuple[str, str]],
    out_path: Path | str,
    url: str,
    workspace: str,
    page_size: int = 100,
    force: bool = False,
    exported_at: str | None = None,
) -> Path:
    """Export conclusions for ``peers`` from Honcho (read-only) to ``out_path`` (mode 0600)."""
    dest = Path(out_path).expanduser()
    if dest.exists() and not force:
        raise FileExistsError(f"refusing to overwrite existing file {dest}; pass --force")
    specs = _parse_peer_specs(peers)
    by_person: dict[str, list[dict[str, Any]]] = {}
    peer_ids: dict[str, str] = {}
    for peer_id, person in specs:
        by_person[person] = fetch_conclusions(client, peer_id, page_size=page_size)
        peer_ids[person] = peer_id
    content = render_export(by_person, url=url, workspace=workspace, exported_at=exported_at, peer_ids=peer_ids)
    _write_mode_600(dest, content, force=force)
    return dest


def parse_review_file(text: str) -> tuple[str, list[ApprovedFact]]:
    """Parse a review file, returning ``(exported_at, approved_facts)`` for ``[x]`` lines only."""
    exported_at = ""
    current_person: str | None = None
    approved: list[ApprovedFact] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            if not exported_at and (m := _EXPORTED_AT_RE.search(line)):
                exported_at = m[1]
            continue
        if m := _SECTION_RE.fullmatch(line):
            current_person = m[1]
            continue
        if m := _LINE_RE.fullmatch(line):
            if current_person is None:
                raise ValueError(f"line {lineno}: fact outside any [person:...] section")
            mark, cid, fact_text = m[1], m[2], m[3].strip()
            if mark.lower() == "x" and fact_text:
                approved.append(ApprovedFact(person=current_person, honcho_id=cid, text=fact_text))
            continue
        raise ValueError(f"line {lineno}: unrecognized line format")
    return exported_at, approved


def _existing_honcho_ids(registry: ZoneRegistry, zone_name: str) -> set[str]:
    zone_rt = registry.zone(zone_name)
    if zone_rt.storage is None:
        return set()
    # Forgotten facts count as existing: importing the same review file again must not bring one back.
    events = zone_rt.storage.scan(kinds=("remember",), include_tombstoned=True, limit=100_000)
    return {str(e.meta["honcho_id"]) for e in events if e.meta.get("honcho_id")}


def import_approved(
    review_path: Path | str,
    registry: ZoneRegistry,
    zone_name: str,
    *,
    dry_run: bool = False,
) -> ImportReport:
    """Import ``[x]`` lines from ``review_path`` into ``zone_name`` through privacy/ACL checks (idempotent)."""
    zone_rt = registry.zone(zone_name)
    exported_at, facts = parse_review_file(Path(review_path).expanduser().read_text(encoding="utf-8"))
    existing = _existing_honcho_ids(registry, zone_name)
    privacy = Privacy()

    imported = 0
    skipped_existing = 0
    skipped_policy = 0

    for fact in facts:
        if fact.honcho_id in existing:
            skipped_existing += 1
            continue
        person = registry.roster.known(fact.person)
        if (
            person is None
            or not registry.roster.stores(person)
            or not zone_rt.config.allows_reader(person, registry.roster)
        ):
            skipped_policy += 1
            continue
        vis, no_store = mode_flags(privacy.resolve(fact.text))
        if no_store:
            skipped_policy += 1
            continue
        if vis == "person" and (zone_rt.config.is_remote or not zone_rt.config.allow_person_private):
            skipped_policy += 1
            continue

        if not dry_run:
            meta = {"source": "honcho_import", "honcho_id": fact.honcho_id, "exported_at": exported_at}
            if isinstance(zone_rt.memory, StoragePeopleMemory):
                zone_rt.memory.remember(person, fact.text, "honcho-import", visibility=vis, meta=meta)
            else:
                zone_rt.memory.remember(person, fact.text, "honcho-import")
            zone_rt.fetcher.invalidate(person)
        existing.add(fact.honcho_id)
        imported += 1

    return ImportReport(imported=imported, skipped_existing=skipped_existing, skipped_policy=skipped_policy)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m onmysayso_memory.honcho_import")
    sub = parser.add_subparsers(dest="cmd", required=True)

    exp = sub.add_parser("export", help="Read-only export of Honcho conclusions to a review file")
    exp.add_argument("--url", required=True)
    exp.add_argument("--workspace", required=True)
    exp.add_argument("--peers", nargs="+", required=True, help="Peer ids (or peer=person mappings)")
    exp.add_argument("--out", required=True)
    exp.add_argument("--force", action="store_true")
    exp.add_argument("--page-size", type=int, default=100)
    exp.add_argument("--api-key-env", default="SHIM_HONCHO_API_KEY")

    imp = sub.add_parser("import-approved", help="Import [x]-checked lines into a target memory zone")
    imp.add_argument("--file", required=True)
    imp.add_argument("--zones", required=True)
    imp.add_argument("--people", default=os.environ.get("SHIM_PEOPLE_FILE", ""))
    imp.add_argument("--zone", required=True)
    imp.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == "export":
        peers: list[str] = []
        for raw in args.peers:
            peers.extend(p.strip() for p in raw.split(",") if p.strip())
        key = os.environ.get(args.api_key_env) or None
        client = HonchoClient(args.url, args.workspace, key=key)
        dest = export_conclusions(
            client,
            peers=peers,
            out_path=args.out,
            url=args.url,
            workspace=args.workspace,
            page_size=args.page_size,
            force=args.force,
        )
        print(f"exported review file to {dest}")
        return 0

    if not args.people:
        print("error: --people or SHIM_PEOPLE_FILE is required", file=sys.stderr)
        return 2
    roster = Roster.from_toml(load_people_config(args.people))
    zcfg = load_zones_config(args.zones)
    registry = ZoneRegistry.from_config(zcfg, roster)
    try:
        report = import_approved(args.file, registry, args.zone, dry_run=args.dry_run)
    finally:
        registry.close()
    prefix = "[dry-run] " if args.dry_run else ""
    print(
        f"{prefix}imported={report.imported} skipped_existing={report.skipped_existing}"
        f" skipped_policy={report.skipped_policy}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
