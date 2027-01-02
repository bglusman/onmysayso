#!/usr/bin/env bash
# Spike: translate spec/dafny to Rust and test the checked wrapper crate against every file in spec/vectors.
#   spike/dafny-rust/narrow/build.sh <build directory outside the repo>
# Needs dafny (spec/dafny/VERSION) and cargo. Proofs are spec/check's job, not this script's.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
spec="$(cd "$here/../../../spec" && pwd)"
out="${1:?usage: build.sh <build directory>}"
want="$(tr -d '[:space:]' <"$spec/dafny/VERSION")"
have="$(dafny --version | awk '{print $NF}' | cut -d+ -f1)"
[ "${have%.*}" = "${want%.*}" ] || { echo "dafny $want is pinned (spec/dafny/VERSION), found $have" >&2; exit 1; }
mkdir -p "$out"
out="$(cd "$out" && pwd)"

rm -rf "$out/gen-rust" "$out/runtime" "$out/policy-gen/src" "$out/sayso-policy/src" "$out/sayso-policy/tests" "$out/sayso-policy/examples"
(cd "$spec/dafny" && dafny translate rs --no-verify --enforce-determinism --include-runtime --output "$out/gen" Main.dfy)

mkdir -p "$out/policy-gen/src" "$out/sayso-policy"
cp -R "$out/gen-rust/runtime" "$out/runtime"
cp "$here/gen/Cargo.toml" "$out/policy-gen/"
cp "$out/gen-rust/src/gen.rs" "$out/policy-gen/src/lib.rs"
cp -R "$here/Cargo.toml" "$here/src" "$here/tests" "$here/examples" "$out/sayso-policy/"
[ -f "$here/Cargo.lock" ] && cp "$here/Cargo.lock" "$out/sayso-policy/"

cd "$out/sayso-policy"
locked=""; [ -f "$here/Cargo.lock" ] && locked="--locked"
SPEC_VECTORS="${SPEC_VECTORS:-$spec/vectors}" cargo test $locked --release -- --nocapture
