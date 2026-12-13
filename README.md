# GGUF-Chunker (early stage)

The repository contains a GGUF v3 parser, a byte-preserving split/merge implementation, and a normal CPU llama.cpp inference CLI. It is **not** a working chat app or lazy inference backend. The CI workflow runs formatting, Clippy, and tests on Linux and Windows. These checks passed on the current branch in GitHub Actions; this environment still has no Rust toolchain for local verification.

## Build and use

Install stable Rust on Linux or Windows, then:

```sh
cargo fmt --check
cargo clippy -- -D warnings
cargo test
cargo run -- chat /path/to/model.gguf --prompt "Hello"
cargo run -- inspect /path/to/model.gguf
cargo run -- split /path/to/model.gguf --out /path/to/model.chunks --max-chunk 512MB
cargo run -- merge /path/to/model.chunks --out /path/to/rebuilt.gguf
```

`--max-chunk` accepts integer bytes or KB, MB, GB (decimal). Output files must not already exist. The splitter writes `manifest.json` containing original metadata and tensor table, byte offsets, per-chunk SHA-256, original-file SHA-256, role, layer, and priority. It partitions the complete file, including header, inter-tensor padding, and trailing bytes. Tensor boundaries are determined from GGUF offsets; a tensor larger than the limit is split across several files. Chunk filenames are generated and constrained during merge. Merge checks all sizes and hashes before reporting success; on error, a partial output file may remain and must not be used.

Chunks are grouped by **adjacent** logical tensor roles; files can contain multiple chunks with the same role. Individually named expert tensors (`blk.N.ffn_{gate,up,down}_exps.E.*`) are recognized. Packed expert tensors cannot be separated by expert without format-specific decoding and remain in the layer chunk. The priority scores are static hints, not runtime loading behavior.

## Architecture

```text
GGUF -> bounded v3 parser -> ordered logical byte spans -> SHA-256 chunks + manifest
                                                        -> verified byte-exact merge
          pinned llama.cpp (CPU mmap) -> normal chat CLI
          future: budgeted tensor provider -> Tauri chat UI
```

A dense transformer needs **every layer for every token**: chunked inference would stream layers in order, prefetch and evict, potentially saving RAM at the cost of I/O. MoE can benefit from loading only router-selected experts where separately addressable. llama.cpp normal mmap already demand-pages data. Normal CPU mmap inference exists. Chunked inference does not; there are no benchmark results.

## Limitations

- GGUF v3 little-endian only; big-endian files are explicitly rejected. Tensor starts are checked, but full tensor extents are not validated against GGML type sizes.
- Split/merge preserves bytes but does **not** provide an inference tensor provider, active ranking, profile command, RAM budgeting or prefetching.
- Step 3b supports normal CPU-only generation with streaming bytes, Ctrl+C cancellation, `--stop`, `--seed`, `--max-tokens`, `--threads`, `--context-size`, and `--mlock` (the defaults are seed 42 and 32 tokens). Prompts are plain text, not a chat template. No server, chunked chat, GUI, SQLite, model download, bundles, benchmarks, or releases yet.
- Stage 1, Stage 2, and Steps 3a and 3b passed CI on Linux and Windows; Step 3c and stages 4–9 remain unimplemented. Do not publish a desktop-app release from this tree.

MIT licensed; see [LICENSE](LICENSE). Dependencies: serde, serde_json, sha2 (check their transitive licenses before packaging).

Step 3a builds the MIT-licensed llama.cpp submodule at tag `b13171` (commit `88405c1afe4557e6e90e078650d94d61a3a568aa`) using CMake. Clone with `git submodule update --init --recursive` and install a C++17 compiler and CMake 3.20+. We use a small C++ `extern "C"` bridge rather than bindgen to avoid exposing llama.cpp’s changing C structs and generated-header dependencies to Rust; the bridge catches C++ exceptions and owns llama.cpp objects. CI downloads the upstream TinyStories 15M Q4 model (<100 MB) to test deterministic generation. The CLI does not download models and works offline after building.

Streaming emits raw token bytes (a Unicode code point may span tokens). Cancellation is checked between decoding steps, not during a long model load or in-flight decode. `--stop` hides its matched bytes from CLI output. Context size must fit prompt plus max tokens. GPU loading, chat templating and server routes are still unsupported.
