# onmysayso-policy

The permission rules of `spec/dafny`, translated to Rust and imported by Python. There is no second copy in Python.

- `generated/`: written by `./generate.sh` from the model. Committed; `spec/check` fails when it is stale. Do not edit.
- `rust/`: the checked front and the Python bindings. No rules of its own.
- Building needs Rust (`rust-toolchain.toml`). `uv sync` builds the module and rebuilds it when a Rust file changes.
- Tests: `cargo test` answers every vector of `spec/vectors`; `pytest tests` covers what only the bindings do.

See "The compiled rules the core runs" in `spec/README.md`.
