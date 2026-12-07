# Kotoha

Kotoha is an experimental next-generation Japanese input method engine with a Mozc-compatible conversion model. The project combines a Rust runtime, native platform integration layers, and Python tooling for benchmarking and evaluation.

## Repository layout

- `crates/kotoha-core`: conversion pipeline and shared input-method logic
- `crates/kotoha-dict`: dictionary data structures and lookup interfaces
- `crates/kotoha-cli`: command-line harness for exercising the conversion pipeline
- `ml`: Python benchmarking and evaluation tooling

## Development

The Rust workspace uses the 2024 edition. Common checks:

```sh
cargo check --workspace
cargo test --workspace
```

Python tooling is managed with `uv` and requires Python 3.11 or newer.
