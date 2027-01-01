"""Privacy scan: fail when tracked files hold household-specific data. Privacy is code (AGENTS.md).

Flags, in tracked files only:
  name     a household name from the private names list (see below); whole word, case-insensitive
  matrix   a Matrix ID on the household server (matrix.$ONMYSAYSO_PRIVACY_DOMAIN)
  lan-ip   an address on the household subnet ($ONMYSAYSO_PRIVACY_SUBNET.*)
  host     a hostname on the household domain that is not listed under [hosts] in checks/privacy_allowlist.toml
  audio    a tracked audio file (.wav .flac .ogg .mp3 ...) not listed under [[audio]] with a recorded source

The names list is never committed. It is read from all of: the file named by $ONMYSAYSO_PRIVACY_NAMES_FILE,
the gitignored file ./.privacy-names, and the env var $ONMYSAYSO_PRIVACY_NAMES (a CI secret); the names are combined. One name per line
(or comma-separated); blank lines and `#` comments are ignored. With none of them present the names check is skipped locally (the output says so); in CI (GITHUB_ACTIONS) that is a FAILURE unless
$ONMYSAYSO_PRIVACY_NAMES_OPTIONAL is set, which the workflow does only while the secret has not been added. Hits print the file, line and kind, never the matched household name.

Legitimate uses (a synthetic fixture with a Matrix ID, a documentation host) go in checks/privacy_allowlist.toml,
each with a reason. A `[[allow]]` entry is path glob + kinds + reason; an `[[audio]]` entry is an EXACT path (no globs) + source
+ synthetic = true + a sha256 table pinning the clip; a `[[binary]]` entry is an exact path + sha256 + reason. A household name found inside a
binary file's byte views fails closed and cannot be allowlisted (a chance match in an image is possible; rename or re-encode the file).

    python -m checks.privacy_scan                 # tracked files of the working tree (git ls-files)
    python -m checks.privacy_scan --rev REV       # the tree of a git revision, read-only (allowlist: the working tree's)
    python -m checks.privacy_scan --show          # print matched Matrix IDs and hosts (default: redacted, they can hold names)

Set $ONMYSAYSO_PRIVACY_DOMAIN and $ONMYSAYSO_PRIVACY_SUBNET ("192.168.7") to those of your own household; the defaults are made up.
Paths are scanned as well as contents. Audio is recognised by content as well as by extension. A tracked binary that the scan cannot read must be listed under [[binary]] (path, sha256, reason); the scan never decompresses.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
import tomllib
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from checks.forbidden_files import AUDIO

ROOT = Path(__file__).resolve().parent.parent
ALLOWLIST = ROOT / "checks" / "privacy_allowlist.toml"
NAMES_FILE = ROOT / ".privacy-names"
# The domain of the household whose data must stay out. The default is made up: set yours, or these checks guard nothing real.
DOMAIN = os.environ.get("ONMYSAYSO_PRIVACY_DOMAIN") or "household-example" + ".com"
MATRIX = re.compile(rf"@[A-Za-z0-9._=/+-]+:matrix\.{re.escape(DOMAIN)}", re.I)
# The first three numbers of the addresses of that household's network, made up as well.
SUBNET = os.environ.get("ONMYSAYSO_PRIVACY_SUBNET") or "10.11.12"
LAN_IP = re.compile(r"(?<!\d)" + r"\.".join(f"0*{int(part)}" for part in SUBNET.split(".")) + r"\.\d{1,3}(?!\d)")
HOST = re.compile(rf"(?<![A-Za-z0-9-])((?:[A-Za-z0-9-]+\.)*{re.escape(DOMAIN)})\b", re.I)
KINDS = {"matrix", "lan-ip", "host"}  # "name" is deliberately not allowlistable


@dataclass(frozen=True)
class Hit:
    path: str
    line: int
    kind: str
    detail: str

    def __str__(self) -> str:
        where = f"{self.path}:{self.line}" if self.line else self.path
        return f"{where}: {self.kind} {self.detail}".rstrip()


def norm(text: str) -> str:
    """NFKC (fullwidth and compatibility forms fold to plain letters) with format characters such as zero-width joiners removed."""
    return "".join(c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c) != "Cf")


_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])")


def camel_split(text: str) -> str:
    """`wrenPrefs` -> `wren Prefs`, so a name inside an identifier still has word boundaries."""
    return _CAMEL.sub(" ", text)


def parse_names(raw: str) -> list[str]:
    names = []
    for line in raw.splitlines():
        line = line.split("#", 1)[0]
        names += [n for n in (norm(x.strip()) for x in line.split(",")) if n]   # a BOM-only or zero-width-only token is empty after normalising: skip it, or it matches every line
    return names


def load_names(env: Mapping[str, str] | None = None, names_file: Path = NAMES_FILE) -> list[str] | None:
    """Household names from ALL sources combined, or None (then only the names check is skipped)."""
    env = os.environ if env is None else env
    explicit = env.get("ONMYSAYSO_PRIVACY_NAMES_FILE")
    sources: list[str] = []
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise SystemExit(f"privacy_scan: ONMYSAYSO_PRIVACY_NAMES_FILE={explicit} is not a file")
        sources.append(p.read_text())
    if names_file.is_file():
        sources.append(names_file.read_text())
    sources.append(env.get("ONMYSAYSO_PRIVACY_NAMES", ""))
    names: list[str] = []
    for raw in sources:   # the UNION of every source: a stale local file must not hide names that only the CI secret holds
        for n in parse_names(raw):
            if n not in names:
                names.append(n)
    return names or None


_MASK: list[re.Pattern[str]] = []   # the substring masker for the names last compiled (see mask_names)


def name_regex(names: list[str] | None) -> re.Pattern[str] | None:
    _MASK.clear()
    if not names:
        return None
    _MASK.append(re.compile("|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)), re.I))   # longest first: `al` must not shadow `alex`
    return re.compile(r"(?<![^\W\d_])(?:" + "|".join(re.escape(n) for n in names) + r")(?:'?s)?(?![^\W\d_])", re.I)   # a possessive or plural still counts


def glob_regex(glob: str) -> re.Pattern[str]:
    """Path glob: `*` and `?` stay inside one directory, `**` crosses directories."""
    out, i = "", 0
    while i < len(glob):
        if glob.startswith("**", i):
            out += ".*"
            i += 2
        elif glob[i] == "*":
            out += "[^/]*"
            i += 1
        elif glob[i] == "?":
            out += "[^/]"
            i += 1
        else:
            out += re.escape(glob[i])
            i += 1
    return re.compile(out + r"\Z")


def glob_match(path: str, globs: str | list[str]) -> bool:
    return any(glob_regex(g).match(path) for g in ([globs] if isinstance(globs, str) else globs))


def load_allowlist(path: Path = ALLOWLIST) -> dict:
    if not path.is_file():
        return {"hosts": [], "allow": [], "audio": [], "binary": []}
    data = tomllib.loads(path.read_text())
    for e in data.get("allow", []):
        if not (e.get("path") and e.get("reason") and isinstance(e.get("kinds"), list)):
            raise SystemExit(f"privacy_scan: [[allow]] entry needs path, kinds (a list) and reason: {e}")
        if not set(e["kinds"]) <= KINDS:
            raise SystemExit(f"privacy_scan: [[allow]] kinds must be among {sorted(KINDS)} (names cannot be allowlisted): {e}")
    for e in data.get("audio", []):
        paths = [e["path"]] if isinstance(e.get("path"), str) else e.get("path")
        if not (paths and e.get("source") and e.get("synthetic") is True and isinstance(e.get("sha256"), dict)):
            raise SystemExit(f"privacy_scan: [[audio]] entry needs path, source, synthetic = true (a human recording never belongs in the repository) and a sha256 table: {e}")
        for q in paths:
            if any(c in q for c in "*?[]") or e["sha256"].get(q) is None or not re.fullmatch(r"[0-9a-f]{64}", str(e["sha256"][q])):
                raise SystemExit(f"privacy_scan: [[audio]] paths are exact (no globs) and each needs its sha256: {q}")
    for e in data.get("binary", []):
        if not (e.get("path") and e.get("reason") and re.fullmatch(r"[0-9a-f]{64}", str(e.get("sha256", "")))):
            raise SystemExit(f"privacy_scan: [[binary]] entry needs an exact path, a reason and its sha256: {e}")
    return {"hosts": [h.lower() for h in data.get("hosts", {}).get("allowed", [])],
            "allow": data.get("allow", []), "audio": data.get("audio", []), "binary": data.get("binary", [])}


def allowed(path: str, kind: str, allow: list[dict]) -> bool:
    return any(kind in e["kinds"] and glob_match(path, e["path"]) for e in allow)


def redact(value: str) -> str:
    """Matrix IDs and hostnames can carry a household name: show only the stable part unless --show."""
    if value.startswith("@"):
        return "@<redacted>:" + value.split(":", 1)[1]
    parts = value.split(".")
    return "<redacted>." + ".".join(parts[-2:]) if len(parts) > 2 else value


def scan_line(path: str, n: int, line: str, names: re.Pattern[str] | None, al: dict, show: bool = False) -> list[Hit]:
    out: list[Hit] = []
    line = norm(line)
    shown = (lambda v: v) if show else redact
    for m in MATRIX.finditer(line):
        out.append(Hit(path, n, "matrix", shown(m.group(0))))
    rest = MATRIX.sub(" ", line)  # the server part of a Matrix ID is not a separate hostname
    for m in LAN_IP.finditer(rest):
        out.append(Hit(path, n, "lan-ip", m.group(0)))
    for m in HOST.finditer(rest):
        host = m.group(1).lower()
        if host not in al["hosts"]:
            out.append(Hit(path, n, "host", shown(host)))
    if names:
        m = names.search(line)
        view = "line"
        if not m:
            m, view = names.search(camel_split(line)), "camel-split line"
        if m:   # where, never what: enough to find a false positive without printing the name
            out.append(Hit(path, n, "name", f"(household name; value withheld; {view} column {m.start() + 1}, length {m.end() - m.start()})"))
    return [h for h in out if not allowed(path, h.kind, al["allow"])]


def scan_text(path: str, text: str, names: re.Pattern[str] | None, al: dict, show: bool = False) -> list[Hit]:
    """Hits in the path itself (line 0) and in every line of the text."""
    out = scan_line(path, 0, path, names, al, show)
    for n, line in enumerate(text.splitlines(), 1):
        out += scan_line(path, n, line, names, al, show)
    return out


_AUDIO_MAGIC = (b"fLaC", b"OggS", b".snd", b"#!AMR", b"caff", b"MThd", b"\x30\x26\xb2\x75\x8e\x66\xcf\x11", b"\x1a\x45\xdf\xa3")
_FTYP_AV = (b"M4A ", b"M4B ", b"M4P ", b"M4V ", b"mp41", b"mp42", b"isom", b"iso2", b"qt  ", b"dash", b"avc1")   # not heic/avif/mif1 images


def _mpeg_frame(h: bytes) -> bool:
    """A plausible MPEG audio frame header (sync, a real version, layer, bitrate and sample rate), not just any 0xFF 0xE_ pair."""
    if len(h) < 3 or h[0] != 0xFF or (h[1] & 0xE0) != 0xE0 or h[:2] == b"\xff\xfe":   # FF FE is also a UTF-16 byte order mark
        return False
    return ((h[1] >> 3) & 3) != 1 and ((h[1] >> 1) & 3) != 0 and ((h[2] >> 4) & 15) != 15 and ((h[2] >> 2) & 3) != 3


def _adts(h: bytes) -> bool:
    return len(h) >= 2 and h[0] == 0xFF and (h[1] & 0xF6) == 0xF0   # ADTS AAC sync (layer 00)


def sniff_audio(blob: bytes, strict: bool = False) -> bool:
    """Audio (or video with audio) by CONTENT, whatever the file is called: a renamed recording is still caught. Each signature is checked
    for its structure, so a text file that merely starts with `ID3` or `FORM`, or a UTF-16 file, is not taken for audio."""
    h = blob[:16]
    if h[:4] == b"RIFF" and h[8:12] in (b"WAVE", b"AVI "):
        return True
    if h[:3] == b"ID3" and len(h) >= 10 and h[3] in (2, 3, 4) and h[4] < 5 and all(b < 0x80 for b in h[6:10]):   # ID3v2.2 to 2.4
        return True
    if h[:4] == b"FORM" and h[8:12] in (b"AIFF", b"AIFC", b"8SVX"):
        return True
    if h[4:8] == b"ftyp" and (h[8:12] in _FTYP_AV or h[8:11] in (b"3gp", b"3g2")):
        return True
    if h[:4] == b".snd":
        return 24 <= int.from_bytes(h[4:8], "big") <= 65536
    if h[:4] == b"caff":
        return h[4:6] == b"\x00\x01"                                    # CAF file version 1
    if h[:4] == b"OggS":
        return len(h) >= 6 and h[4] == 0 and h[5] <= 7                                  # stream structure version 0, header-type flags
    if h[:4] == b"MThd":
        return h[4:8] == b"\x00\x00\x00\x06"
    if h[:4] == b"fLaC":
        return len(h) >= 5 and (h[4] & 0x7F) == 0                       # first block is STREAMINFO
    if h[:5] == b"#!AMR":
        return h.startswith((b"#!AMR\n", b"#!AMR-WB\n", b"#!AMR-MC"))
    return any(h.startswith(m) for m in _AUDIO_MAGIC if m not in (b".snd", b"fLaC", b"OggS", b"#!AMR", b"caff", b"MThd")) or (not strict and (_mpeg_frame(h) or _adts(h)))


_B64 = re.compile(r"[A-Za-z0-9+/_-]{16,}(?:[ \t]*\r?\n[ \t]*[A-Za-z0-9+/_-]{16,})*={0,2}")
_DATA_URI = re.compile(r"data:(?:audio|video)/[\w.+-]+(?:;[\w=.+-]+)*;base64,", re.I)


def _sniff_any_alignment(raw: str) -> bool:
    """A base64 run may start mid-quantum (a prefix such as `clip-`), so try every start offset in its first 64 characters."""
    import base64
    s = re.sub(r"\s+", "", raw)
    if len(s) < 16:
        return False
    s = s.replace("-", "+").replace("_", "/")
    for skip in range(max(1, min(64, len(s) - 15))):                           # the signature may follow any prefix (`clip-`, `data=`)
        piece = s[skip:skip + 48]
        piece += "=" * (-len(piece) % 4)
        try:
            if sniff_audio(base64.b64decode(piece), strict=True):
                return True
        except ValueError:
            continue
    return False


def embedded_audio(text: str) -> bool:
    """Audio carried inside a text file: a base64 data: audio/video URI, or a base64 run (wrapped across lines, any alignment) whose first
    bytes are an audio signature. Hex and byte-array encodings are NOT scanned (documented limit)."""
    if _DATA_URI.search(text):
        return True
    for m in _B64.finditer(text):
        run = m.group(0)
        pieces = [run, *re.split(r"\r?\n", run)]                       # the merged run AND each physical line (a blob may follow a long line)
        if any(_sniff_any_alignment(x) for x in pieces):
            return True
    return False


def scan_audio(path: str, al: dict, blob: bytes | None = None) -> list[Hit]:
    """Audio by name OR by content must be an exact, hash-pinned entry under [[audio]] (replacing a listed clip with another
    recording changes its hash)."""
    is_audio = bool(AUDIO.search(path)) or (blob is not None and sniff_audio(blob))
    if not is_audio:
        return []
    for e in al["audio"]:
        paths = [e["path"]] if isinstance(e["path"], str) else e["path"]
        if path in paths:
            if blob is not None and hashlib.sha256(blob).hexdigest() != e["sha256"][path]:
                return [Hit(path, 0, "audio", "allowlisted clip's content no longer matches its recorded sha256")]
            return []
    return [Hit(path, 0, "audio", "tracked audio without a recorded source in checks/privacy_allowlist.toml")]


def scan_binary(path: str, blob: bytes, al: dict) -> list[Hit]:
    """A tracked binary the scan cannot read (compressed, encoded, opaque) must be named in [[binary]] with its hash and a reason."""
    for e in al["binary"]:
        if e["path"] == path and hashlib.sha256(blob).hexdigest() == e["sha256"]:
            return []
    return [Hit(path, 0, "binary", "tracked binary file the scan cannot read; list it under [[binary]] with its sha256 and a reason")]


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], capture_output=True, check=True, cwd=ROOT).stdout


def binary_views(blob: bytes) -> list[str]:
    """Text views of a binary blob, so a name, address or Matrix ID inside it is still found: bytes read as Latin-1
    with NULs dropped (UTF-8 and ASCII runs, UTF-16 without a BOM), and both UTF-16 byte orders."""
    views = [blob.replace(b"\0", b"").decode("latin-1")]
    for enc in ("utf-16-le", "utf-16-be"):
        views.append(blob[: len(blob) // 2 * 2].decode(enc, errors="replace"))
    return views


def decode(blob: bytes) -> str | None:
    """Text of a blob, or None when it is binary. UTF-16 with a BOM is text only if it decodes strictly and cleanly. Any NUL (outside
    such UTF-16), bytes that are neither UTF-8 nor plausible Windows-1252, or more than 2% control bytes ANYWHERE in the file make it
    binary, which then needs a [[binary]] entry (or is a known container, see KNOWN_CONTAINERS)."""
    if blob.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            text = blob.decode("utf-16") if len(blob) % 2 == 0 else None
        except UnicodeDecodeError:
            text = None
        if text is None or text.count("\ufffd") or sum(1 for c in text if c < " " and c not in "\t\n\f\r") * 50 > max(len(text), 1):
            return None
        return text
    if b"\0" in blob:
        return None
    controls = sum(1 for b in blob if b < 0x20 and b not in (9, 10, 12, 13)) + blob.count(0x7F)
    if blob and controls * 50 > len(blob):   # more than 2% control bytes: not text
        return None
    try:
        return blob.decode("utf-8")
    except UnicodeDecodeError:
        text = blob.decode("cp1252", errors="replace")
        return None if text.count("\ufffd") * 20 > len(text) else text


# Well-formed non-audio containers that ordinary repositories hold (images, fonts, PDFs): scanned as raw views plus their path, and
# accepted without a [[binary]] entry UNLESS an audio signature is found anywhere inside (a recording hidden in a container).
_INNER_AUDIO = (b"WAVE", b"AVI LIST", b"OggS", b"fLaC", b"ID3\x03", b"ID3\x04", b"ID3\x02", b"AIFFCOMM", b"#!AMR", b"caff\x00\x01", b"MThd\0\0\0\x06",
                b"ftypM4A ", b"ftypM4B ", b"ftypisom", b"ftypiso2", b"ftypmp41", b"ftypmp42", b"ftypqt  ", b"ftypdash", b"AIFF", b"AIFC")


def _png_ok(b: bytes) -> bool:
    """A PNG is chunks up to IEND with nothing after it (a recording appended behind the image fails)."""
    import zlib
    i = 8
    while i + 12 <= len(b):
        n = int.from_bytes(b[i:i + 4], "big")
        end = i + 12 + n
        if end > len(b) or zlib.crc32(b[i + 4:i + 8 + n]) != int.from_bytes(b[i + 8 + n:end], "big"):
            return False
        if b[i + 4:i + 8] == b"IEND":
            return end == len(b)
        i = end
    return False


def known_container(blob: bytes) -> bool:
    """A well-formed PNG, GIF, JPEG or PDF with no audio signature anywhere inside and nothing trailing. Fonts and icons are not
    validated here: they need a [[binary]] entry. A magic prefix alone never makes a file acceptable."""
    if any(m in blob for m in _INNER_AUDIO):
        return False
    if blob.startswith(b"\x89PNG\r\n\x1a\n"):
        return _png_ok(blob)
    if blob.startswith((b"GIF87a", b"GIF89a")):
        return blob.endswith(b"\x3b")
    if blob.startswith(b"\xff\xd8\xff"):
        return blob.endswith(b"\xff\xd9")
    if blob.startswith(b"%PDF-"):
        return blob.rstrip(b"\r\n \0").endswith(b"%%EOF")
    return False


def tracked(rev: str | None) -> list[tuple[str, str, str | None]]:
    """(path, kind, symlink target) of each tracked file; kind is "file", "link"; gitlinks (submodules) are left out."""
    if rev:
        raw = git("ls-tree", "-r", "-z", "--full-tree", rev).decode("utf-8", "surrogateescape").split("\0")
        rows = []
        for r in filter(None, raw):
            meta, path = r.split("\t", 1)
            mode = meta.split()[0]
            if mode != "160000":
                rows.append((path, "link" if mode == "120000" else "file", None))
        return rows
    rows = []
    for path in filter(None, git("ls-files", "-z").decode("utf-8", "surrogateescape").split("\0")):
        f = ROOT / path
        if f.is_symlink():
            rows.append((path, "link", os.readlink(f)))
        elif f.is_file():
            rows.append((path, "file", None))
    return rows


def mask_names(path: str, names: re.Pattern[str]) -> str:
    """The path with every household name masked as a SUBSTRING (so `zedmac.wav` and a camelCase identifier are masked too, even where the
    word-boundary matcher would not call them a name hit); matched on the NFKC form so a decomposed or fullwidth name cannot slip through."""
    n = norm(path)
    return _MASK[0].sub("<name>", n) if _MASK else path


def scan_tree(rev: str | None, names: re.Pattern[str] | None, al: dict, show: bool = False) -> tuple[list[Hit], int]:
    """(hits, number of binary non-audio files whose content was not scanned)."""
    hits: list[Hit] = []
    binaries = 0
    for p, kind, target in tracked(rev):
        raw = p                                                                   # for reading the file; `p` below is for display only
        p = p.encode("utf-8", "surrogateescape").decode("utf-8", "replace")
        if kind == "link":
            if rev:
                target = git("show", f"{rev}:{raw}").decode("utf-8", "replace")
            hits += scan_audio(p, al)
            hits += scan_text(p, target or "", names, al, show)
            continue
        blob = git("show", f"{rev}:{raw}") if rev else (ROOT / raw).read_bytes()
        audio = scan_audio(p, al, blob)
        hits += audio
        if AUDIO.search(p) or sniff_audio(blob):
            hits += scan_text(p, "", names, al, show)  # the path only
            continue
        text = decode(blob)
        if text is None:
            binaries += 1
            if not known_container(blob):
                hits += scan_binary(p, blob, al)
            seen: set[tuple[int, str]] = set()
            for view in binary_views(blob):
                for h in scan_text(p, view, names, al, show):
                    if (h.line, h.kind) not in seen:
                        seen.add((h.line, h.kind))
                        hits.append(h)
            continue
        hits += scan_text(p, text, names, al, show)
        if embedded_audio(text):
            hits.append(Hit(p, 0, "audio", "audio embedded in a text file (data: URI or base64 run)"))
    if names:  # a household name in a file name must not reach the log through the printed path either
        hits = [replace(h, path=mask_names(h.path, names)) for h in hits]
    return hits, binaries


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rev", help="scan the tree of this git revision instead of the working tree")
    ap.add_argument("--show", action="store_true", help="print matched Matrix IDs and hostnames")
    args = ap.parse_args(argv)
    if args.rev is not None:
        git("rev-parse", "--verify", "--end-of-options", f"{args.rev}^{{tree}}")  # fails loudly on a bad revision
    names = load_names(names_file=NAMES_FILE)
    if names is None:
        print("privacy_scan: no names list (no .privacy-names, ONMYSAYSO_PRIVACY_NAMES_FILE or ONMYSAYSO_PRIVACY_NAMES, or it is "
              "empty): household-NAMES check SKIPPED; the other checks ran")
        if os.environ.get("GITHUB_ACTIONS") or os.environ.get("CI"):
            if os.environ.get("ONMYSAYSO_PRIVACY_NAMES_OPTIONAL") != "1":
                print("privacy_scan: FAIL: in CI a missing names list means children's names are not being checked. Add the repository secret "
                      "ONMYSAYSO_PRIVACY_NAMES, or set ONMYSAYSO_PRIVACY_NAMES_OPTIONAL=1 in the workflow on purpose and visibly.", file=sys.stderr)
                return 1
            print("::warning title=privacy_scan::household-names check skipped on purpose (ONMYSAYSO_PRIVACY_NAMES_OPTIONAL is set)")
    hits, binaries = scan_tree(args.rev, name_regex(names), load_allowlist(ALLOWLIST), args.show)
    for h in hits:
        print(h)
    where = f" in {args.rev}" if args.rev else ""
    print(f"privacy_scan: {len(hits)} finding(s){where}{'' if names is not None else ' (names check skipped)'};"
          f" {binaries} binary non-audio file(s) examined as raw bytes (not decompressed)")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
