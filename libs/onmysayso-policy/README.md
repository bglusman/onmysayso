# onmysayso-policy

The permission rules of `spec/dafny`, translated to Rust and imported by Python. There is no second copy in Python.

- `generated/`: written by `./generate.sh` from the model. Committed; `spec/check` fails when it is stale. Do not edit.
- `rust/`: the checked front and the Python bindings. No rules of its own.
- Building needs Rust (`rust-toolchain.toml`). `uv sync` builds the module and rebuilds it when a Rust file changes.
- Tests: `cargo test` answers every vector of `spec/vectors`; `pytest tests` covers what only the bindings do.

## Going back to a commit from before this library

The installer of that commit does not know to remove it, and `uv sync` stops on the directory left behind. Before
applying (on the installed host), or after `git revert` or a checkout (in a clone that was built):

```sh
sudo rm -rf /opt/onmysayso/libs/onmysayso-policy    # the host; app_dir if you changed it
rm -rf libs/onmysayso-policy                        # a clone
```

See "The compiled rules the core runs" in `spec/README.md`.
