#include "llama_shim.h"

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <unordered_set>
#include <vector>

struct KotohaLlama {
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    const llama_vocab *vocab = nullptr;
    std::vector<llama_token> cached_tokens;
    uint32_t n_ctx = 0;
    uint32_t n_batch = 0;
    uint32_t max_outputs = 0;
};

namespace {

void quiet_log_callback(enum ggml_log_level, const char *, void *) {}

std::once_flag g_backend_once;

void init_backend_once() {
    std::call_once(g_backend_once, []() {
        llama_log_set(quiet_log_callback, nullptr);
        ggml_log_set(quiet_log_callback, nullptr);
        llama_backend_init();
    });
}

bool valid_tokens(const int32_t *tokens, int32_t n_tokens) {
    return n_tokens >= 0 && (n_tokens == 0 || tokens != nullptr);
}

std::vector<llama_token> copy_tokens(const int32_t *tokens, int32_t n_tokens) {
    std::vector<llama_token> out;
    out.reserve(static_cast<size_t>(n_tokens));
    for (int32_t i = 0; i < n_tokens; ++i) {
        out.push_back(tokens[i]);
    }
    return out;
}

size_t raw_lcp(const std::vector<llama_token> &cached, const std::vector<llama_token> &target) {
    const size_t limit = std::min(cached.size(), target.size());
    size_t i = 0;
    while (i < limit && cached[i] == target[i]) {
        ++i;
    }
    return i;
}

int clear_or_trim_cache(KotohaLlama *engine, int32_t lcp) {
    llama_memory_t mem = llama_get_memory(engine->ctx);
    if (lcp == 0) {
        llama_memory_clear(mem, false);
        return 0;
    }
    return llama_memory_seq_rm(mem, 0, lcp, -1) ? 0 : -20;
}

// Prepares sequence 0 so that exactly target[0..lcp) remains cached.  When the
// first draft/scored token must be predicted, the caller passes n_prompt so
// the final prompt token is re-evaluated and therefore has valid logits.
int prepare_prefix_cache(
    KotohaLlama *engine,
    const std::vector<llama_token> &target,
    int32_t n_prompt,
    int32_t *out_lcp) {
    int32_t lcp = static_cast<int32_t>(raw_lcp(engine->cached_tokens, target));
    if (n_prompt > 0) {
        lcp = std::min(lcp, n_prompt - 1);
    } else {
        lcp = 0;
    }

    const int rc = clear_or_trim_cache(engine, lcp);
    if (rc != 0) {
        engine->cached_tokens.clear();
        llama_memory_clear(llama_get_memory(engine->ctx), false);
        return rc;
    }
    *out_lcp = lcp;
    return 0;
}

int decode_suffix(
    KotohaLlama *engine,
    const std::vector<llama_token> &target,
    int32_t lcp,
    const std::unordered_set<int32_t> &logit_positions,
    std::vector<int32_t> &output_ordinals) {
    if (lcp < 0 || static_cast<size_t>(lcp) > target.size()) {
        return -21;
    }
    const int32_t n_suffix = static_cast<int32_t>(target.size()) - lcp;
    if (n_suffix <= 0) {
        return -22;
    }
    if (static_cast<uint32_t>(n_suffix) > engine->n_batch) {
        return -23;
    }
    if (target.size() > engine->n_ctx) {
        return -24;
    }

    llama_batch batch = llama_batch_init(n_suffix, 0, 1);
    if (batch.token == nullptr || batch.pos == nullptr || batch.seq_id == nullptr ||
        batch.n_seq_id == nullptr || batch.logits == nullptr) {
        if (batch.token != nullptr || batch.pos != nullptr || batch.seq_id != nullptr ||
            batch.n_seq_id != nullptr || batch.logits != nullptr) {
            llama_batch_free(batch);
        }
        return -25;
    }

    output_ordinals.assign(static_cast<size_t>(n_suffix), -1);
    int32_t output_count = 0;
    batch.n_tokens = n_suffix;
    batch.embd = nullptr;
    for (int32_t i = 0; i < n_suffix; ++i) {
        const int32_t global_pos = lcp + i;
        batch.token[i] = target[static_cast<size_t>(global_pos)];
        batch.pos[i] = global_pos;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        const bool wants_logits = logit_positions.count(global_pos) != 0;
        batch.logits[i] = wants_logits ? 1 : 0;
        if (wants_logits) {
            output_ordinals[static_cast<size_t>(i)] = output_count++;
        }
    }

    const int rc = llama_decode(engine->ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        engine->cached_tokens.clear();
        llama_memory_clear(llama_get_memory(engine->ctx), false);
        return -30;
    }

    engine->cached_tokens = target;
    return 0;
}

const float *logits_at_global_position(
    KotohaLlama *engine,
    int32_t lcp,
    const std::vector<int32_t> &output_ordinals,
    int32_t global_pos) {
    if (global_pos < lcp) {
        return nullptr;
    }
    const size_t batch_index = static_cast<size_t>(global_pos - lcp);
    if (batch_index >= output_ordinals.size() || output_ordinals[batch_index] < 0) {
        return nullptr;
    }
    // llama_get_logits_ith takes the original batch token index for
    // non-negative ids; output_ids then maps it to the compact output row.
    return llama_get_logits_ith(engine->ctx, static_cast<int32_t>(batch_index));
}

int32_t argmax_token(const float *logits, int32_t n_vocab) {
    int32_t best = 0;
    float best_value = -std::numeric_limits<float>::infinity();
    for (int32_t token = 0; token < n_vocab; ++token) {
        if (logits[token] > best_value) {
            best_value = logits[token];
            best = token;
        }
    }
    return best;
}

float logprob_token(const float *logits, int32_t n_vocab, int32_t token) {
    if (token < 0 || token >= n_vocab) {
        return -std::numeric_limits<float>::infinity();
    }
    float max_logit = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < n_vocab; ++i) {
        max_logit = std::max(max_logit, logits[i]);
    }
    double sum_exp = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp(static_cast<double>(logits[i] - max_logit));
    }
    return static_cast<float>(static_cast<double>(logits[token] - max_logit) - std::log(sum_exp));
}

bool is_stop_token(
    KotohaLlama *engine,
    int32_t token,
    const int32_t *stop_tokens,
    int32_t n_stop) {
    if (token == llama_vocab_eos(engine->vocab)) {
        return true;
    }
    for (int32_t i = 0; i < n_stop; ++i) {
        if (stop_tokens[i] == token) {
            return true;
        }
    }
    return false;
}

int decode_one_appended_token(KotohaLlama *engine, int32_t token) {
    if (engine->cached_tokens.size() >= engine->n_ctx) {
        return -40;
    }
    llama_batch batch = llama_batch_init(1, 0, 1);
    if (batch.token == nullptr || batch.pos == nullptr || batch.seq_id == nullptr ||
        batch.n_seq_id == nullptr || batch.logits == nullptr) {
        if (batch.token != nullptr || batch.pos != nullptr || batch.seq_id != nullptr ||
            batch.n_seq_id != nullptr || batch.logits != nullptr) {
            llama_batch_free(batch);
        }
        return -41;
    }
    batch.n_tokens = 1;
    batch.embd = nullptr;
    batch.token[0] = token;
    batch.pos[0] = static_cast<llama_pos>(engine->cached_tokens.size());
    batch.n_seq_id[0] = 1;
    batch.seq_id[0][0] = 0;
    batch.logits[0] = 1;

    const int rc = llama_decode(engine->ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        engine->cached_tokens.clear();
        llama_memory_clear(llama_get_memory(engine->ctx), false);
        return -42;
    }
    engine->cached_tokens.push_back(token);
    return 0;
}

} // namespace

void kotoha_llama_init_backend(void) {
    init_backend_once();
}

KotohaLlama *kotoha_llama_open(
    const char *model_path,
    int32_t n_ctx,
    int32_t n_gpu_layers,
    int32_t n_threads) {
    if (model_path == nullptr || n_ctx <= 0) {
        return nullptr;
    }
    init_backend_once();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = n_gpu_layers;

    llama_model *model = llama_model_load_from_file(model_path, model_params);
    if (model == nullptr) {
        return nullptr;
    }

    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx = static_cast<uint32_t>(n_ctx);
    const uint32_t batch_size = static_cast<uint32_t>(n_ctx);
    const uint32_t output_size = std::min<uint32_t>(batch_size, 256);
    context_params.n_batch = batch_size;
    context_params.n_ubatch = batch_size;
    context_params.n_seq_max = 1;
    context_params.n_outputs_max = output_size;
    context_params.n_outputs_max_per_seq = output_size;
    context_params.n_threads = n_threads;
    context_params.n_threads_batch = n_threads;
    context_params.offload_kqv = n_gpu_layers != 0;
    context_params.no_perf = true;

    llama_context *ctx = llama_init_from_model(model, context_params);
    if (ctx == nullptr) {
        llama_model_free(model);
        return nullptr;
    }

    auto *engine = new (std::nothrow) KotohaLlama();
    if (engine == nullptr) {
        llama_free(ctx);
        llama_model_free(model);
        return nullptr;
    }
    engine->model = model;
    engine->ctx = ctx;
    engine->vocab = llama_model_get_vocab(model);
    engine->n_ctx = llama_n_ctx(ctx);
    engine->n_batch = batch_size;
    engine->max_outputs = output_size;
    return engine;
}

void kotoha_llama_close(KotohaLlama *ctx) {
    if (ctx == nullptr) {
        return;
    }
    if (ctx->ctx != nullptr) {
        llama_free(ctx->ctx);
    }
    if (ctx->model != nullptr) {
        llama_model_free(ctx->model);
    }
    delete ctx;
}

int32_t kotoha_llama_tokenize(
    KotohaLlama *ctx,
    const char *text,
    int32_t len,
    bool add_bos,
    bool parse_special,
    int32_t *out_tokens,
    int32_t max_tokens) {
    if (ctx == nullptr || text == nullptr || len < 0 || max_tokens < 0 ||
        (max_tokens > 0 && out_tokens == nullptr)) {
        return INT32_MIN;
    }
    return llama_tokenize(
        ctx->vocab,
        text,
        len,
        reinterpret_cast<llama_token *>(out_tokens),
        max_tokens,
        add_bos,
        parse_special);
}

int32_t kotoha_llama_detokenize(
    KotohaLlama *ctx,
    const int32_t *tokens,
    int32_t n_tokens,
    char *out_buf,
    int32_t max_buf) {
    if (ctx == nullptr || !valid_tokens(tokens, n_tokens) || max_buf < 0 ||
        (max_buf > 0 && out_buf == nullptr)) {
        return INT32_MIN;
    }
    return llama_detokenize(
        ctx->vocab,
        reinterpret_cast<const llama_token *>(tokens),
        n_tokens,
        out_buf,
        max_buf,
        true,
        true);
}

int32_t kotoha_llama_token_piece(
    KotohaLlama *ctx,
    int32_t token,
    char *out_buf,
    int32_t max_buf) {
    if (ctx == nullptr || max_buf < 0 || (max_buf > 0 && out_buf == nullptr)) {
        return INT32_MIN;
    }
    return llama_token_to_piece(ctx->vocab, token, out_buf, max_buf, 0, true);
}

int32_t kotoha_llama_eos_token(KotohaLlama *ctx) {
    if (ctx == nullptr) {
        return -1;
    }
    return llama_vocab_eos(ctx->vocab);
}

int32_t kotoha_llama_vocab_size(KotohaLlama *ctx) {
    if (ctx == nullptr) {
        return -1;
    }
    return llama_vocab_n_tokens(ctx->vocab);
}

int32_t kotoha_llama_verify_draft(
    KotohaLlama *ctx,
    const int32_t *prompt_tokens,
    int32_t n_prompt,
    const int32_t *draft_tokens,
    int32_t n_draft,
    const int32_t *stop_tokens,
    int32_t n_stop,
    KotohaLlamaVerifyResult *out_result) {
    if (out_result == nullptr) {
        return -1;
    }
    std::memset(out_result, 0, sizeof(*out_result));
    out_result->mismatch_idx = -1;
    out_result->correction_token = -1;
    if (ctx == nullptr || !valid_tokens(prompt_tokens, n_prompt) ||
        !valid_tokens(draft_tokens, n_draft) || !valid_tokens(stop_tokens, n_stop) ||
        n_prompt <= 0 || n_draft < 0) {
        return -2;
    }
    if (static_cast<uint32_t>(n_draft + 1) > ctx->max_outputs) {
        return -26;
    }

    try {
        std::vector<llama_token> target = copy_tokens(prompt_tokens, n_prompt);
        const std::vector<llama_token> draft = copy_tokens(draft_tokens, n_draft);
        target.insert(target.end(), draft.begin(), draft.end());

        int32_t lcp = 0;
        int rc = prepare_prefix_cache(ctx, target, n_prompt, &lcp);
        if (rc != 0) {
            return rc;
        }

        const int32_t first_prediction_pos = n_prompt - 1;
        const int32_t final_prediction_pos = n_prompt + n_draft - 1;
        std::unordered_set<int32_t> logit_positions;
        for (int32_t pos = first_prediction_pos; pos <= final_prediction_pos; ++pos) {
            logit_positions.insert(pos);
        }

        std::vector<int32_t> output_ordinals;
        rc = decode_suffix(ctx, target, lcp, logit_positions, output_ordinals);
        if (rc != 0) {
            return rc;
        }

        const int32_t n_vocab = llama_vocab_n_tokens(ctx->vocab);
        bool matched_all = true;
        int32_t mismatch_idx = -1;
        int32_t correction_token = -1;
        float sum_logprob = 0.0f;

        for (int32_t j = 0; j < n_draft; ++j) {
            const int32_t pos = n_prompt - 1 + j;
            const float *logits = logits_at_global_position(ctx, lcp, output_ordinals, pos);
            if (logits == nullptr) {
                return -50;
            }
            const int32_t prediction = argmax_token(logits, n_vocab);
            if (prediction != draft[static_cast<size_t>(j)]) {
                matched_all = false;
                mismatch_idx = j;
                correction_token = prediction;
                break;
            }
            sum_logprob += logprob_token(logits, n_vocab, draft[static_cast<size_t>(j)]);
        }

        const float *final_logits =
            logits_at_global_position(ctx, lcp, output_ordinals, final_prediction_pos);
        if (final_logits == nullptr) {
            return -51;
        }
        const int32_t after_draft = argmax_token(final_logits, n_vocab);
        const bool eos_after_draft =
            is_stop_token(ctx, after_draft, stop_tokens == nullptr ? nullptr : stop_tokens, n_stop);
        if (matched_all) {
            correction_token = after_draft;
        }

        out_result->matched_all = matched_all ? 1 : 0;
        out_result->mismatch_idx = mismatch_idx;
        out_result->correction_token = correction_token;
        out_result->eos_after_draft = eos_after_draft ? 1 : 0;
        out_result->sum_logprob = sum_logprob;
        out_result->evaluated_tokens = static_cast<int32_t>(target.size()) - lcp;
        out_result->cached_prefix_tokens = lcp;
        return 0;
    } catch (...) {
        return -99;
    }
}

int32_t kotoha_llama_score_candidate(
    KotohaLlama *ctx,
    const int32_t *prompt_tokens,
    int32_t n_prompt,
    const int32_t *cand_tokens,
    int32_t n_cand,
    float *out_sum_logprob) {
    if (out_sum_logprob == nullptr) {
        return -1;
    }
    *out_sum_logprob = 0.0f;
    if (ctx == nullptr || !valid_tokens(prompt_tokens, n_prompt) ||
        !valid_tokens(cand_tokens, n_cand) || n_prompt <= 0 || n_cand < 0) {
        return -2;
    }
    if (static_cast<uint32_t>(n_cand + 1) > ctx->max_outputs) {
        return -27;
    }

    try {
        std::vector<llama_token> target = copy_tokens(prompt_tokens, n_prompt);
        const std::vector<llama_token> candidate = copy_tokens(cand_tokens, n_cand);
        target.insert(target.end(), candidate.begin(), candidate.end());

        int32_t lcp = 0;
        int rc = prepare_prefix_cache(ctx, target, n_prompt, &lcp);
        if (rc != 0) {
            return rc;
        }

        const int32_t first_prediction_pos = n_prompt - 1;
        const int32_t final_prediction_pos = n_prompt + n_cand - 1;
        std::unordered_set<int32_t> logit_positions;
        for (int32_t pos = first_prediction_pos; pos <= final_prediction_pos; ++pos) {
            logit_positions.insert(pos);
        }

        std::vector<int32_t> output_ordinals;
        rc = decode_suffix(ctx, target, lcp, logit_positions, output_ordinals);
        if (rc != 0) {
            return rc;
        }

        const int32_t n_vocab = llama_vocab_n_tokens(ctx->vocab);
        double sum = 0.0;
        for (int32_t j = 0; j < n_cand; ++j) {
            const float *logits =
                logits_at_global_position(ctx, lcp, output_ordinals, n_prompt - 1 + j);
            if (logits == nullptr) {
                return -50;
            }
            sum += logprob_token(logits, n_vocab, candidate[static_cast<size_t>(j)]);
        }
        const float *final_logits =
            logits_at_global_position(ctx, lcp, output_ordinals, final_prediction_pos);
        if (final_logits == nullptr) {
            return -51;
        }
        sum += logprob_token(final_logits, n_vocab, llama_vocab_eos(ctx->vocab));
        *out_sum_logprob = static_cast<float>(sum);
        return 0;
    } catch (...) {
        return -99;
    }
}

int32_t kotoha_llama_generate_greedy(
    KotohaLlama *ctx,
    const int32_t *prompt_tokens,
    int32_t n_prompt,
    int32_t max_new_tokens,
    const int32_t *stop_tokens,
    int32_t n_stop,
    int32_t *out_tokens,
    int32_t *out_len) {
    if (out_len == nullptr) {
        return -1;
    }
    *out_len = 0;
    if (ctx == nullptr || !valid_tokens(prompt_tokens, n_prompt) ||
        !valid_tokens(stop_tokens, n_stop) || n_prompt <= 0 || max_new_tokens < 0 ||
        (max_new_tokens > 0 && out_tokens == nullptr)) {
        return -2;
    }

    try {
        std::vector<llama_token> prompt = copy_tokens(prompt_tokens, n_prompt);
        int32_t lcp = 0;
        int rc = prepare_prefix_cache(ctx, prompt, n_prompt, &lcp);
        if (rc != 0) {
            return rc;
        }

        std::unordered_set<int32_t> logit_positions;
        logit_positions.insert(n_prompt - 1);
        std::vector<int32_t> output_ordinals;
        rc = decode_suffix(ctx, prompt, lcp, logit_positions, output_ordinals);
        if (rc != 0) {
            return rc;
        }

        const int32_t n_vocab = llama_vocab_n_tokens(ctx->vocab);
        int32_t produced = 0;
        while (produced < max_new_tokens) {
            const int32_t last_pos = static_cast<int32_t>(ctx->cached_tokens.size()) - 1;
            const float *logits = nullptr;
            if (last_pos == n_prompt - 1 && produced == 0) {
                logits = logits_at_global_position(ctx, lcp, output_ordinals, last_pos);
            } else {
                logits = llama_get_logits_ith(ctx->ctx, 0);
            }
            if (logits == nullptr) {
                return -50;
            }
            const int32_t next = argmax_token(logits, n_vocab);
            if (is_stop_token(ctx, next, stop_tokens, n_stop)) {
                break;
            }
            out_tokens[produced++] = next;
            if (produced >= max_new_tokens ||
                ctx->cached_tokens.size() >= static_cast<size_t>(ctx->n_ctx)) {
                break;
            }
            rc = decode_one_appended_token(ctx, next);
            if (rc != 0) {
                return rc;
            }
        }
        *out_len = produced;
        return 0;
    } catch (...) {
        return -99;
    }
}
