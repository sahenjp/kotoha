// No-neural build shim. It satisfies the Rust FFI boundary without requiring
// llama.cpp; opening a model always fails, so the engine cleanly degrades to
// pure Rust-Mozc conversion.
#include "llama_shim.h"

void kotoha_llama_init_backend(void) {}

KotohaLlama *kotoha_llama_open(const char *, int32_t, int32_t, int32_t) {
    return nullptr;
}

void kotoha_llama_close(KotohaLlama *) {}

int32_t kotoha_llama_tokenize(KotohaLlama *, const char *, int32_t, bool, bool,
                              int32_t *, int32_t) {
    return -1;
}

int32_t kotoha_llama_detokenize(KotohaLlama *, const int32_t *, int32_t, char *,
                                int32_t) {
    return -1;
}

int32_t kotoha_llama_token_piece(KotohaLlama *, int32_t, char *, int32_t) {
    return -1;
}

int32_t kotoha_llama_eos_token(KotohaLlama *) { return -1; }
int32_t kotoha_llama_vocab_size(KotohaLlama *) { return 0; }
uint64_t kotoha_llama_prompt_snapshot_hits(const KotohaLlama *) { return 0; }

int32_t kotoha_llama_verify_draft(KotohaLlama *, const int32_t *, int32_t,
                                  const int32_t *, int32_t, const int32_t *, int32_t,
                                  KotohaLlamaVerifyResult *) {
    return -1;
}

int32_t kotoha_llama_score_candidate(KotohaLlama *, const int32_t *, int32_t,
                                     const int32_t *, int32_t, float *) {
    return -1;
}

int32_t kotoha_llama_score_candidate_no_eos(KotohaLlama *, const int32_t *, int32_t,
                                            const int32_t *, int32_t, float *) {
    return -1;
}

int32_t kotoha_llama_generate_greedy(KotohaLlama *, const int32_t *, int32_t, int32_t,
                                     const int32_t *, int32_t, int32_t *, int32_t *) {
    return -1;
}
