#ifndef KOTOHA_LLAMA_SHIM_H
#define KOTOHA_LLAMA_SHIM_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct KotohaLlama KotohaLlama;

typedef struct KotohaLlamaVerifyResult {
    int32_t matched_all;
    int32_t mismatch_idx;
    int32_t correction_token;
    int32_t eos_after_draft;
    float sum_logprob;
    int32_t evaluated_tokens;
    int32_t cached_prefix_tokens;
} KotohaLlamaVerifyResult;

typedef struct KotohaLlamaTokenAlternative {
    int32_t token;
    float logit_gap;
} KotohaLlamaTokenAlternative;

void kotoha_llama_init_backend(void);
KotohaLlama *kotoha_llama_open(
    const char *model_path,
    int32_t n_ctx,
    int32_t n_gpu_layers,
    int32_t n_threads);
void kotoha_llama_close(KotohaLlama *ctx);

int32_t kotoha_llama_tokenize(
    KotohaLlama *ctx,
    const char *text,
    int32_t len,
    bool add_bos,
    bool parse_special,
    int32_t *out_tokens,
    int32_t max_tokens);
int32_t kotoha_llama_detokenize(
    KotohaLlama *ctx,
    const int32_t *tokens,
    int32_t n_tokens,
    char *out_buf,
    int32_t max_buf);
int32_t kotoha_llama_token_piece(
    KotohaLlama *ctx,
    int32_t token,
    char *out_buf,
    int32_t max_buf);
int32_t kotoha_llama_eos_token(KotohaLlama *ctx);
int32_t kotoha_llama_vocab_size(KotohaLlama *ctx);
uint64_t kotoha_llama_prompt_snapshot_hits(const KotohaLlama *ctx);

int32_t kotoha_llama_verify_draft(
    KotohaLlama *ctx,
    const int32_t *prompt_tokens,
    int32_t n_prompt,
    const int32_t *draft_tokens,
    int32_t n_draft,
    const int32_t *stop_tokens,
    int32_t n_stop,
    KotohaLlamaVerifyResult *out_result);

int32_t kotoha_llama_score_candidate(
    KotohaLlama *ctx,
    const int32_t *prompt_tokens,
    int32_t n_prompt,
    const int32_t *cand_tokens,
    int32_t n_cand,
    float *out_sum_logprob);

int32_t kotoha_llama_score_candidate_with_alternatives(
    KotohaLlama *ctx,
    const int32_t *prompt_tokens,
    int32_t n_prompt,
    const int32_t *cand_tokens,
    int32_t n_cand,
    float *out_sum_logprob,
    KotohaLlamaTokenAlternative *out_alternatives);

int32_t kotoha_llama_score_candidate_no_eos(
    KotohaLlama *ctx,
    const int32_t *prompt_tokens,
    int32_t n_prompt,
    const int32_t *cand_tokens,
    int32_t n_cand,
    float *out_sum_logprob);

int32_t kotoha_llama_generate_greedy(
    KotohaLlama *ctx,
    const int32_t *prompt_tokens,
    int32_t n_prompt,
    int32_t max_new_tokens,
    const int32_t *stop_tokens,
    int32_t n_stop,
    int32_t *out_tokens,
    int32_t *out_len);

#ifdef __cplusplus
}
#endif

#endif
