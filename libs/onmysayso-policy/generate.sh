#!/usr/bin/env bash
# Rewrite generated/ from spec/dafny. The output is committed, so building the package needs Rust and not Dafny.
#   libs/onmysayso-policy/generate.sh            # rewrite (needs dafny, spec/dafny/VERSION)
#   libs/onmysayso-policy/generate.sh --check    # fail if generated/ differs from what the model translates to
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
spec="$(cd "$here/../../spec/dafny" && pwd)"
want="$(tr -d '[:space:]' <"$spec/VERSION")"
have="$(dafny --version | awk '{print $NF}' | cut -d+ -f1)"
[ "${have%.*}" = "${want%.*}" ] || { echo "dafny $want is pinned (spec/dafny/VERSION), found $have" >&2; exit 1; }
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
(cd "$spec" && dafny translate rs --no-verify --enforce-determinism --include-runtime --rust-sync --output "$tmp/gen" Compiled.dfy >"$tmp/log" 2>&1) ||
  { cat "$tmp/log" >&2; exit 1; }
new="$tmp/new"
mkdir -p "$new/policy/src"
cp -R "$tmp/gen-rust/runtime" "$new/runtime"
rm -rf "$new/runtime/Makefile" "$new/runtime/Cargo.lock" "$new/runtime/target"
src="$(ls "$tmp"/gen-rust/src/*.rs)"
cp "$src" "$new/policy/src/lib.rs"
printf '\n/// A checksum of this crate and the runtime as they were compiled (../../sums.rs).\npub const SOURCES: &str = env!("POLICY_SOURCES");\n' >>"$new/policy/src/lib.rs"
cat >"$new/policy/build.rs" <<'BUILD'
// Written by ../../generate.sh.
#[path = "../../sums.rs"]
mod sums;

fn main() {
    let generated = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("generated/");
    sums::emit(generated, &["policy/src", "runtime/src"]);
}
BUILD
cat >"$new/policy/Cargo.toml" <<'TOML'
# Written by ../../generate.sh. The code is `dafny translate rs` of spec/dafny/Compiled.dfy; edit the model, not this.
[package]
name = "policy-gen"
version = "0.0.0"
edition = "2021"
publish = false

[lib]
doctest = false

[dependencies]
dafny_runtime = { path = "../runtime", features = ["sync"] }
TOML
if [ "${1:-}" = "--check" ]; then
  diff -r "$new" "$here/generated" >/dev/null || { echo "libs/onmysayso-policy/generated is stale: run generate.sh and commit" >&2; diff -rq "$new" "$here/generated" >&2 || true; exit 1; }
  echo "libs/onmysayso-policy/generated matches the model"
else
  rm -rf "$here/generated"; cp -R "$new" "$here/generated"
  echo "wrote $here/generated"
fi
