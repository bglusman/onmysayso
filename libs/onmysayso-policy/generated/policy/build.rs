// Written by ../../generate.sh.
#[path = "../../sums.rs"]
mod sums;

fn main() {
    let generated = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("generated/");
    sums::emit(generated, &["policy/src", "runtime/src"]);
}
