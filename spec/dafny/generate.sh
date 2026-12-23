#!/usr/bin/env bash
# Regenerate spec/vectors/*.jsonl from the Dafny model. Needs `dafny` (4.11.x) on PATH; the Python backend is used, so
# no .NET SDK is needed. Deterministic: the same model yields byte-identical vectors.
#   spec/dafny/generate.sh            # rewrite spec/vectors/
#   spec/dafny/generate.sh --check    # fail if spec/vectors/ differs from what the model generates
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="$here/../vectors"
mode="write"
[ "${1:-}" = "--check" ] && mode="check"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
cd "$here"
# Verification is a separate step (spec/check); this only translates to Python and runs the generator.
dafny build --no-verify --target:py --output "$tmp/Main" Main.dfy >"$tmp/build.log" 2>&1 || { cat "$tmp/build.log" >&2; exit 1; }
python3 "$tmp/Main-py" > "$tmp/all.jsonl"
python3 -I - "$tmp/all.jsonl" "$tmp/split" <<'PY'
import json, pathlib, sys
src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
dst.mkdir()
files: dict[str, list[str]] = {}
for line in src.read_text(encoding="utf-8").splitlines():
    kind = json.loads(line)["kind"]
    files.setdefault(kind, []).append(line)
for kind, lines in files.items():
    (dst / f"{kind}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
if [ "$mode" = "check" ]; then
  diff -r "$tmp/split" "$out" >/dev/null || { echo "spec/vectors is stale: run spec/dafny/generate.sh and commit" >&2; diff -rq "$tmp/split" "$out" >&2 || true; exit 1; }
  echo "spec/vectors matches the model ($(cat "$tmp"/split/*.jsonl | wc -l | tr -d ' ') vectors)"
else
  rm -rf "$out"; mkdir -p "$out"; cp "$tmp"/split/*.jsonl "$out/"
  echo "wrote $(cat "$out"/*.jsonl | wc -l | tr -d ' ') vectors to $out"
fi
