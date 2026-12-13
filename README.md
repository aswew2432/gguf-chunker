# GGUF-Chunker (early stage)

**Written, not verified:** the repository contains a GGUF v3 parser and a byte-preserving split/merge implementation. It is **not** a working chat app or lazy inference backend. The CI workflow runs formatting, Clippy, and tests on Linux and Windows; check the Actions tab for its results. This environment has no Rust toolchain and its system package mirrors are inaccessible, so these checks could not be run here.

## Build and use

Install stable Rust on Linux or Windows, then:

```sh
cargo fmt --check
cargo clippy -- -D warnings
cargo test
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
          future: llama.cpp -> budgeted tensor provider -> Tauri chat UI
```

A dense transformer needs **every layer for every token**: chunked inference would stream layers in order, prefetch and evict, potentially saving RAM at the cost of I/O. MoE can benefit from loading only router-selected experts where separately addressable. llama.cpp normal mmap already demand-pages data. **Neither inference mode exists here; there are no valid benchmark results.**

## Limitations

- GGUF v3 little-endian only; big-endian files are explicitly rejected. Tensor starts are checked, but full tensor extents are not validated against GGML type sizes.
- Split/merge preserves bytes but does **not** provide an inference tensor provider, active ranking, profile command, RAM budgeting or prefetching.
- No normal or chunked chat, OpenAI API, GUI, SQLite, model download, AppImage, Windows installer, benchmark, or release build yet. Stages 3–9 have not been started.
- Stage 2 cannot be considered passed until CI compiles it and its tests pass. Do not publish a release from this tree.

MIT licensed; see [LICENSE](LICENSE). Dependencies: serde, serde_json, sha2 (check their transitive licenses before packaging).
