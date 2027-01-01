#!/usr/bin/env bash
# Spike: the turn decision alone, translated to JavaScript and to Rust-compiled wasm, checked and timed side by side.
#   spike/dafny-rust/browser/build.sh <build directory outside the repo>
# Needs dafny, cargo with the wasm32-unknown-unknown target, node and npm. Uses Chrome too, where installed.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
spec="$here/../../../spec"
out="${1:?usage: build.sh <build directory>}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
rm -rf "$out/src" "$out/crate/src" "$out/crate/runtime" "$out/rs-rust" "$out/full-rust"
mkdir -p "$out/src" "$out/crate/src" "$out/npm"
cp "$spec"/dafny/*.dfy "$here/Decision.dfy" "$out/src/"
(
  cd "$out/src"
  dafny translate js --no-verify --include-runtime --output "$out/js" Decision.dfy
  dafny translate js --no-verify --include-runtime --output "$out/full" Main.dfy
  dafny translate rs --no-verify --enforce-determinism --include-runtime --output "$out/rs" Decision.dfy
)

cp "$here/package.json" "$here/package-lock.json" "$out/npm/"
(cd "$out/npm" && npm ci --ignore-scripts --no-audit --no-fund >/dev/null)
esbuild="$out/npm/node_modules/.bin/esbuild"
bundle() { NODE_PATH="$out/npm/node_modules" "$esbuild" "$1" --bundle --minify --platform=browser \
  --format=iife --global-name=SaysoDecide --legal-comments=eof --log-level=warning --outfile="$2"; }
cat "$out/js.js" "$here/decide.js" >"$out/entry.js"
bundle "$out/entry.js" "$out/decide.min.js"
sed '$d' "$out/full.js" >"$out/full-entry.js" # the last line runs Main with node's argv
echo 'module.exports = { VectorMain };' >>"$out/full-entry.js"
bundle "$out/full-entry.js" "$out/full.min.js"

cp -R "$out/rs-rust/runtime" "$out/crate/runtime"
cp "$out/rs-rust/src/rs.rs" "$out/crate/src/lib.rs"
cp "$here/api.rs" "$out/crate/src/api.rs"
echo 'pub mod api;' >>"$out/crate/src/lib.rs"
cp "$here/../crate/Cargo.toml" "$here/../crate/Cargo.lock" "$out/crate/"
(cd "$out/crate" && cargo build --release --locked --lib --target wasm32-unknown-unknown)
cp "$out/crate/target/wasm32-unknown-unknown/release/policy.wasm" "$out/decide.wasm"

for f in decide.min.js decide.wasm full.min.js; do
  echo "$f: $(wc -c <"$out/$f" | tr -d ' ') bytes, $(gzip -9 -c "$out/$f" | wc -c | tr -d ' ') gzipped"
done

# One self-contained page and one node script from the same pieces.
node - "$spec/vectors/turn_decision.jsonl" "$out" "$here/run.js" <<'JS'
const fs = require("fs");
const [vectors, out, runner] = process.argv.slice(2);
const cases = fs.readFileSync(vectors, "utf8").trim().split("\n").map(JSON.parse);
const body = fs.readFileSync(out + "/decide.min.js", "utf8") + "\n" + fs.readFileSync(runner, "utf8") +
  `\nconst CASES = ${JSON.stringify(cases)};\nconst WASM = Uint8Array.from(atob("${fs.readFileSync(out + "/decide.wasm").toString("base64")}"), (c) => c.charCodeAt(0));\n`;
fs.writeFileSync(out + "/node.js", body + "run(CASES, WASM).then((r) => console.log(JSON.stringify(r)));\n");
fs.writeFileSync(out + "/index.html", `<!doctype html><meta charset="utf-8"><pre id="r">running</pre><script>${body.replaceAll("</script", "<\\/script")}
run(CASES, WASM).then((r) => (document.getElementById("r").textContent = "RESULT " + JSON.stringify(r)), (e) => (document.getElementById("r").textContent = "ERROR " + e));</script>\n`);
JS
echo "node: $(node "$out/node.js")"
chrome="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
if [ -x "$chrome" ]; then
  echo "chrome: $(node "$here/chrome.js" "$chrome" "$out/chrome-profile" "file://$out/index.html")"
fi
