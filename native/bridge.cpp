#include "llama.h"
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

// C ABI: returns 0 on success; 1 for invalid input; 2 for model/context failure;
// 3 for tokenization or generation failure. Output and error buffers are caller-owned.
namespace {
using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;
using Batch = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>;
using Sampler = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;
void set_error(char * error, size_t capacity, const char * message) {
    if (!error || !capacity) return;
    const size_t n = std::strlen(message);
    const size_t count = n < capacity - 1 ? n : capacity - 1;
    std::memcpy(error, message, count);
    error[count] = '\0';
}
bool set_batch(llama_batch_ext * batch, const llama_token * tokens, int count, int position) {
    llama_batch_ext_clear(batch);
    for (int i = 0; i < count; ++i) {
        const int idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = position + i;
        if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos)) return false;
    }
    return count > 0 && llama_batch_ext_set_output_logits(batch, count - 1, true);
}
}
using TokenCallback = int (*)(const char *, size_t, void *);
struct NativeChatMessage { const char * role; const char * content; };
extern "C" void * gguf_model_open(const char * path, bool mlock, char * error, size_t error_capacity) {
    if (!path) { set_error(error, error_capacity, "missing model path"); return nullptr; }
    try {
        llama_backend_init();
        auto params = llama_model_default_params();
        params.n_gpu_layers = 0;
        params.load_mode = mlock ? LLAMA_LOAD_MODE_MMAP_MLOCK : LLAMA_LOAD_MODE_MMAP;
        auto * model = llama_model_load_from_file(path, params);
        if (!model) { set_error(error, error_capacity, "could not load GGUF model"); return nullptr; }
        if (llama_model_has_encoder(model)) {
            llama_model_free(model);
            set_error(error, error_capacity, "encoder-decoder models are not supported");
            return nullptr;
        }
        return model;
    } catch (const std::exception & e) {
        set_error(error, error_capacity, e.what()); return nullptr;
    } catch (...) {
        set_error(error, error_capacity, "unknown native error"); return nullptr;
    }
}
extern "C" void gguf_model_close(void * model) { if (model) llama_model_free(static_cast<llama_model *>(model)); }
// Returns -1 if there is no template, -2 on an unsupported template or invalid input;
// otherwise the required byte length (which can exceed capacity).
extern "C" int gguf_model_chat_template(void * ptr, const NativeChatMessage * messages, size_t count,
                                         char * output, size_t capacity) {
    if (!ptr || !messages || !output || capacity == 0 || count > INT32_MAX) return -2;
    try {
    auto * model = static_cast<llama_model *>(ptr);
    const int n = llama_model_meta_val_str(model, "tokenizer.chat_template", nullptr, 0);
    if (n < 0) return -1;
    std::vector<char> text(static_cast<size_t>(n) + 1);
    if (llama_model_meta_val_str(model, "tokenizer.chat_template", text.data(), text.size()) < 0) return -2;
    std::vector<llama_chat_message> chat;
    chat.reserve(count);
    for (size_t i = 0; i < count; ++i) chat.push_back({messages[i].role, messages[i].content});
    return llama_chat_apply_template(text.data(), chat.data(), chat.size(), true,
                                     output, static_cast<int32_t>(capacity));
    } catch (...) { return -2; }
}

extern "C" int gguf_model_generate(void * ptr, const char * prompt, uint32_t max_tokens,
                                    uint32_t seed, uint32_t threads, uint32_t context_size,
                                    float temperature, float top_p, TokenCallback callback, void * user,
                                    char * output, size_t capacity, char * error, size_t error_capacity) {
    if (!ptr || !prompt || !output || capacity == 0 || max_tokens == 0) {
        set_error(error, error_capacity, "invalid generation arguments"); return 1;
    }
    output[0] = '\0';
    try {
        auto * model = static_cast<llama_model *>(ptr);
        const auto * vocab = llama_model_get_vocab(model);
        const size_t prompt_len = std::strlen(prompt);
        if (prompt_len > static_cast<size_t>(INT32_MAX)) {
            set_error(error, error_capacity, "prompt is too long"); return 1;
        }
        const int count = llama_tokenize(vocab, prompt, static_cast<int>(prompt_len), nullptr, 0, true, false);
        if (count == INT32_MIN || count >= 0) {
            set_error(error, error_capacity, "could not tokenize prompt"); return 3;
        }
        std::vector<llama_token> tokens(static_cast<size_t>(-static_cast<int64_t>(count)));
        if (llama_tokenize(vocab, prompt, static_cast<int>(prompt_len), tokens.data(),
                           static_cast<int>(tokens.size()), true, false) != static_cast<int>(tokens.size())) {
            set_error(error, error_capacity, "tokenization failed"); return 3;
        }
        const uint64_t needed = static_cast<uint64_t>(tokens.size()) + max_tokens;
        if (tokens.empty() || needed > 32768 || (context_size != 0 && needed > context_size)) {
            set_error(error, error_capacity, "context limit exceeded (32768 tokens)"); return 1;
        }
        auto ctx_params = llama_context_default_params();
        ctx_params.n_ctx = context_size == 0 ? static_cast<uint32_t>(needed) : context_size;
        if (threads) ctx_params.n_threads = ctx_params.n_threads_batch = static_cast<int32_t>(threads);
        ctx_params.n_batch = static_cast<uint32_t>(tokens.size());
        Context ctx(llama_init_from_model(model, ctx_params), llama_free);
        if (!ctx) { set_error(error, error_capacity, "could not create inference context"); return 2; }
        Batch batch(llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
        Sampler sampler(llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
        if (!sampler) { set_error(error, error_capacity, "could not create sampler"); return 3; }
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(seed));
        if (!batch || !sampler || !set_batch(batch.get(), tokens.data(), static_cast<int>(tokens.size()), 0)) {
            set_error(error, error_capacity, "could not initialize inference batch"); return 3;
        }
        size_t written = 0;
        int position = 0;
        int batch_size = static_cast<int>(tokens.size());
        for (uint32_t i = 0; i < max_tokens; ++i) {
            if (callback && !callback(nullptr, 0, user)) break;
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                set_error(error, error_capacity, "model evaluation failed"); return 3;
            }
            position += batch_size;
            const llama_token token = llama_sampler_sample(sampler.get(), ctx.get(), -1);
            if (llama_vocab_is_eog(vocab, token)) break;
            // A piece can exceed 256 bytes; grow on the API's negative required size.
            std::vector<char> piece(256);
            int length = llama_token_to_piece(vocab, token, piece.data(), static_cast<int>(piece.size()), 0, true);
            if (length < 0 && length != INT32_MIN) {
                piece.resize(static_cast<size_t>(-static_cast<int64_t>(length)));
                length = llama_token_to_piece(vocab, token, piece.data(), static_cast<int>(piece.size()), 0, true);
            }
            if (length < 0 || static_cast<size_t>(length) >= capacity - written) {
                set_error(error, error_capacity, "output buffer too small or detokenization failed"); return 3;
            }
            std::memcpy(output + written, piece.data(), static_cast<size_t>(length));
            written += static_cast<size_t>(length);
            output[written] = '\0';
            if (callback && !callback(piece.data(), static_cast<size_t>(length), user)) break;
            if (!set_batch(batch.get(), &token, 1, position)) {
                set_error(error, error_capacity, "could not prepare next token"); return 3;
            }
            batch_size = 1;
        }
        return 0;
    } catch (const std::exception & e) {
        set_error(error, error_capacity, e.what()); return 3;
    } catch (...) {
        set_error(error, error_capacity, "unknown native error"); return 3;
    }
}

extern "C" int gguf_generate_ex(const char * path, const char * prompt, uint32_t max_tokens,
                                 uint32_t seed, uint32_t threads, uint32_t context_size, bool mlock,
                                 TokenCallback callback, void * user,
                                 char * output, size_t capacity, char * error, size_t error_capacity) {
    void * model = gguf_model_open(path, mlock, error, error_capacity);
    if (!model) return 2;
    const int result = gguf_model_generate(model, prompt, max_tokens, seed, threads, context_size,
                                            1.0f, 1.0f, callback, user, output, capacity, error, error_capacity);
    gguf_model_close(model);
    return result;
}
extern "C" int gguf_generate(const char * path, const char * prompt, uint32_t max_tokens,
                              uint32_t seed, char * output, size_t capacity,
                              char * error, size_t error_capacity) {
    return gguf_generate_ex(path, prompt, max_tokens, seed, 0, 0, false, nullptr, nullptr,
                            output, capacity, error, error_capacity);
}
