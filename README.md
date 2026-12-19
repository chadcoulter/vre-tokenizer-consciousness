# VRE tokenizer and consciousness modules

This package contains the Rust VRE gematria tokenizer, Consciousness Register, and required Q-Minsky and photonic-compute source. It builds without the Photonic-research checkout. Copied source is under `crates/`; the public Rust re-exports are under `modules/src/lib.rs`.

Rust entry points:

- `vre_tokenizer_consciousness::tokenizer::VREGematriaInterface::new(false)` — tokenization, semantic axes, Q-Minsky parameters.
- `vre_tokenizer_consciousness::consciousness::ConsciousnessRegister::new(max_nodes, seed)` — concepts, directed relations, activation, paths, patterns, and graph metrics.
- `vre_tokenizer_consciousness::consciousness::ConsciousQminskyInterface::new(256, 8, max_concepts, seed)` — integrated process/query/dream operations.

Run from the repository root:

    cargo test --workspace --offline
    cargo run --offline -p vre-tokenizer-consciousness --example study
    cargo build --offline -p vre-tokenizer-consciousness
    python3 python/app.py "amber fox"
    cd go && go run . "amber fox"

The Python and Go applications invoke the same Rust executable via JSON over stdin/stdout. They are working language frontends, not independent ports of the algorithm. Build the Rust binary first; its default path is `target/debug/vre-tokenizer-consciousness`. Override it with `VRE_MODULE_BIN` if necessary. Python requires only the standard library; Go requires Go 1.24+. The binary accepts JSON with `text` (optional), `concepts` (optional string list), `query` (optional), `relations` (optional list of `{from,to,relation,weight}` using numeric node IDs), and `seed` (optional).

Edge coverage includes empty input/graph, Unicode, control characters, CRT depth, node-capacity rejection, invalid graph IDs, repeated concepts, and invalid JSON relation IDs. The source tests and application runs passed locally. Upstream crates emit compiler warnings. `--offline` requires cached Rust dependencies; omit it otherwise.

The ZIP in the parent directory is a shareable source archive; the repository contains the same source. The Go and Python applications call the Rust binary rather than implementing the algorithms independently.
