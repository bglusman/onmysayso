#!/usr/bin/env bash
# Spike: translate spec/dafny to Rust, build it, and compare it with spec/vectors. Nothing is written inside the repo.
#   spike/dafny-rust/build.sh <empty-or-reused build directory outside the repo>
# Needs dafny (spec/dafny/VERSION), cargo, and for the size step `rustup target add wasm32-unknown-unknown`.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
spec="$here/../../spec"
out="${1:?usage: build.sh <build directory>}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"

rm -rf "$out/gen-rust" "$out/crate/src" "$out/crate/runtime"
# --enforce-determinism is mandatory for the Rust backend. --no-verify: proofs are spec/check's job.
(cd "$spec/dafny" && dafny translate rs --no-verify --enforce-determinism --include-runtime --output "$out/gen" Main.dfy)

mkdir -p "$out/crate"
cp -R "$here/crate/." "$out/crate/"
cp -R "$out/gen-rust/runtime" "$out/crate/runtime"
# The generated file is used unchanged as the library root (it refers to itself as `crate::`).
cp "$out/gen-rust/src/gen.rs" "$out/crate/src/lib.rs"

cd "$out/crate"
cargo build --release --locked
./target/release/generate >"$out/all.jsonl"
cat "$spec"/vectors/*.jsonl | LC_ALL=C sort >"$out/committed.sorted"
LC_ALL=C sort "$out/all.jsonl" | cmp - "$out/committed.sorted"
echo "generated Rust reproduces all $(wc -l <"$out/all.jsonl" | tr -d ' ') committed vectors"
./target/release/room_policy "$spec/vectors/room_policy.jsonl"

# Size: an upper bound, exporting the whole vector generator so that nothing reachable from it is dropped.
cat >>src/lib.rs <<'RS'

#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub extern "C" fn spike_all_vectors() -> usize {
    use ::dafny_runtime::Sequence;
    let all = crate::PolicyVectors::_default::Vectors()
        .concat(&crate::Demotion::_default::Vectors())
        .concat(&crate::ZoneIsolation::_default::Vectors())
        .concat(&crate::SandboxBudget::_default::Vectors())
        .concat(&crate::ReauthVectors::_default::Vectors(&::dafny_runtime::int!(0)))
        .concat(&crate::PolicyDelegation::_default::Vectors());
    let all: Sequence<_> = all;
    all.iter().map(|line| line.iter().count()).sum()
}
RS
cargo build --release --locked --lib --target wasm32-unknown-unknown
wasm=target/wasm32-unknown-unknown/release/policy.wasm
echo "wasm: $(wc -c <$wasm | tr -d ' ') bytes, $(gzip -9 -c $wasm | wc -c | tr -d ' ') gzipped"
# Run it too, where node is at hand: the total length of every vector line must equal the native run's.
if command -v node >/dev/null; then
  got="$(node -e 'WebAssembly.instantiate(require("fs").readFileSync(process.argv[1]),{}).then(m=>console.log(m.instance.exports.spike_all_vectors()>>>0))' "$wasm")"
  want="$(tr -d '\n' <"$out/all.jsonl" | wc -c | tr -d ' ')"
  [ "$got" = "$want" ] || { echo "wasm run differs: $got != $want" >&2; exit 1; }
  echo "wasm run: $got characters of vectors, as native"
fi
