#[path = "sums.rs"]
mod sums;

fn main() {
    println!("cargo:rerun-if-changed=sums.rs");
    sums::emit(std::path::Path::new(env!("CARGO_MANIFEST_DIR")), &["rust"]);
}
