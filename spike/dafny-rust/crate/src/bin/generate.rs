//! Runs the generated `VectorMain.Main`: every vector, as the compiled model sees it.
use dafny_runtime::Sequence;

fn main() {
    let none: Vec<Sequence<dafny_runtime::DafnyChar>> = Vec::new();
    policy::VectorMain::_default::Main(&none.iter().cloned().collect());
}
