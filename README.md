# GGUF-Chunker (early stage)

The repository contains a GGUF v3 parser, a byte-preserving split/merge implementation, and a normal CPU llama.cpp inference CLI. It is **not** a working chat app or lazy inference backend. The CI workflow runs formatting, Clippy, and tests on Linux and Windows. These checks passed on the current branch in GitHub Actions; this environment still has no Rust toolchain for local verification.

## Build and use

Install stable Rust on Linux or Windows, then:

```sh
cargo fmt --check
cargo clippy -- -D warnings
cargo test
cargo run -- chat /path/to/model.gguf --prompt "Hello" --max-tokens 32
cargo run -- serve /path/to/model.gguf --port 8080
cargo run -- inspect /path/to/model.gguf
cargo run -- split /path/to/model.gguf --out /path/to/model.chunks --max-chunk 512MB
cargo run -- merge /path/to/model.chunks --out /path/to/rebuilt.gguf
cargo run -- rank /path/to/model.chunks
cargo run -- rank /path/to/model.chunks --move 5 --before 1
cargo run -- rank /path/to/model.chunks --pin 5
cargo run -- cache /path/to/model.chunks --ram-budget 8GB --get 5
```

`--max-chunk` accepts integer bytes or KB, MB, GB (decimal). Output files must not already exist. The splitter writes `manifest.json` containing original metadata and tensor table, byte offsets, per-chunk SHA-256, original-file SHA-256, role, layer, and priority. It partitions the complete file, including header, inter-tensor padding, and trailing bytes. Tensor boundaries are determined from GGUF offsets; a tensor larger than the limit is split across several files. Chunk filenames are generated and constrained during merge. Merge checks all sizes and hashes before reporting success; on error, a partial output file may remain and must not be used.

Chunks are grouped by **adjacent** logical tensor roles; files can contain multiple chunks with the same role. Individually named expert tensors (`blk.N.ffn_{gate,up,down}_exps.E.*`) are recognized. Packed expert tensors cannot be separated by expert without format-specific decoding and remain in the layer chunk. The priority scores are static hints, not runtime loading behavior.

## Architecture

```text
GGUF -> bounded v3 parser -> ordered logical byte spans -> SHA-256 chunks + manifest
                                                        -> verified byte-exact merge
          pinned llama.cpp (CPU mmap) -> normal chat CLI + loopback HTTP server
          future: budgeted tensor provider -> Tauri chat UI
```

A dense transformer needs **every layer for every token**: chunked inference would stream layers in order, prefetch and evict, potentially saving RAM at the cost of I/O. MoE can benefit from loading only router-selected experts where separately addressable. llama.cpp normal mmap already demand-pages data. Normal CPU mmap inference exists. Chunked inference does not; there are no benchmark results.

## Limitations

- GGUF v3 little-endian only; big-endian files are explicitly rejected. Tensor starts are checked, but full tensor extents are not validated against GGML type sizes.
- Split/merge preserves bytes but does **not** provide an inference tensor provider, active ranking, profile command, RAM budgeting or prefetching.
- Step 3b supports normal CPU-only generation with streaming bytes, Ctrl+C cancellation, `--stop`, `--seed`, `--max-tokens`, `--threads`, `--context-size`, and `--mlock` (the defaults are seed 42 and 32 tokens). Prompts are plain text, not a chat template. No chunked chat, GUI, SQLite, model download, bundles, benchmarks, or releases yet.
- Stage 1, Stage 2, and Steps 3a–3c passed CI on Linux and Windows; stages 4–9 remain unimplemented. Do not publish a desktop-app release from this tree.

MIT licensed; see [LICENSE](LICENSE). Dependencies: serde, serde_json, sha2 (check their transitive licenses before packaging).

Step 3a builds the MIT-licensed llama.cpp submodule at tag `b13171` (commit `88405c1afe4557e6e90e078650d94d61a3a568aa`) using CMake. Clone with `git submodule update --init --recursive` and install a C++17 compiler and CMake 3.20+. We use a small C++ `extern "C"` bridge rather than bindgen to avoid exposing llama.cpp’s changing C structs and generated-header dependencies to Rust; the bridge catches C++ exceptions and owns llama.cpp objects. CI downloads the upstream TinyStories 15M Q4 model (<100 MB) to test deterministic generation. The CLI does not download models and works offline after building.

Streaming emits raw token bytes (a Unicode code point may span tokens). Cancellation is checked between decoding steps, not during a long model load or in-flight decode. `--stop` hides its matched bytes from CLI output. Context size must fit prompt plus max tokens. GPU loading and model-specific chat templating are still unsupported.

## Local HTTP API (Step 3c)

`gguf-chunker serve model.gguf --port 8080` binds only to `127.0.0.1` (no authentication; do not proxy it to a public interface). `GET /v1/models` lists the one model. `POST /v1/completions` accepts a plain `prompt`; `POST /v1/chat/completions` accepts `model` (the GGUF filename), `messages` with text `system`, `user`, or `assistant` roles, optional `max_tokens`, `temperature`, `top_p`, `seed`, `stop` (string or list), and `stream`. For example:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"model.gguf","messages":[{"role":"user","content":"Hello"}],"max_tokens":16}'
```

With `"stream":true`, responses use SSE `chat.completion.chunk` events and `data: [DONE]`. The API intentionally rejects unsupported request fields rather than pretending to apply them. Chat requests use `tokenizer.chat_template` from the GGUF through llama.cpp when its template is supported; only models without a template use plain role labels. Unsupported templates return an error rather than silently falling back. The server loads the model once at startup and shares it under a mutex; requests generate one at a time, each with a fresh context. Ctrl+C and SIGTERM (Unix) initiate graceful shutdown and free the model after in-flight requests complete. The API is only a subset of OpenAI's API (no tool calls, multimodal input, logprobs, usage counts, or authentication). CI exercises both JSON and SSE with the tiny model. No telemetry.

Step 3d CI checks sequential requests on the same loaded model, stop filtering, and `/v1/completions` (JSON and SSE). llama.cpp at the pinned release supports only a predefined subset of chat templates, not arbitrary Jinja templates. The `stop` filter holds back potential match prefixes so sequences spanning token boundaries do not appear in responses.

Stage 4a: the manifest stores static priority scores and a `pinned` flag (defaults to false when reading older manifests). `rank` displays the deterministic order, moves a chunk before another, or pins/unpins it. These flags are not yet consumed by inference or any loader; a pin does not currently reserve RAM.

Stage 4b: `cache` uses read-only mmap, verifies chunk SHA-256, hints upcoming pages with Linux `madvise` or Windows `PrefetchVirtualMemory`, and tracks mapped bytes, hits, misses, per-chunk load times and evictions. A lease keeps its mapping alive; pinned or leased entries cannot be evicted. The budget limits total mapped file sizes, **not physical RSS**: OS page cache, llama.cpp, and KV allocations are outside this budget. Access is synchronized with one mutex. This cache does not provide tensors to inference yet.

Stage 4c: `Prefetcher` has a background thread that schedules all layer chunks for N+1 before N+2; the worker maps those chunks best-effort and records attempts/errors. A synchronous `cache.get(id)` blocks on a miss and logs the requested chunk ID even when loading fails. `flush()` waits for the queued requests; dropping the prefetcher joins its worker. No generation engine calls it yet, and expert routing/prefetch is not implemented.

Stage 4d (dense-only): `profile <chunks-dir> --model <original.gguf> --prompts <lines.txt> [--max-tokens N]` checks the source file size and SHA-256 against the split manifest, runs each nonempty prompt with normal mmap inference, and stores `profile_hits` for core/shared/layer chunks. These counts are **logically required dense generated-token passes**, not measured chunk-loader accesses or prompt-prefill counts. Dense layers all receive the same count, so static priority scores (and manual order/pins) remain unchanged. MoE profiling explicitly fails: the normal backend does not expose router decisions. Genuine per-expert frequency ranking requires Stage 5. This does not make chunked inference work.
