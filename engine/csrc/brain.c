// Minimal scoring interface over llama.cpp for short conversion prompts.
#include <ggml-backend.h>
#include <ggml.h>
#include <llama.h>
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#endif

#define MAX_CTX 2048
#define MAX_BATCH 768
#define MAX_SEQ 48

typedef struct {
    struct llama_model *model;
    struct llama_context *ctx;
    const struct llama_vocab *vocab;
    llama_token prompt[MAX_CTX];
    int prompt_len;
    struct llama_batch_ext *batch;
    float *last;  // Log-probabilities that follow the prompt.
    int n_vocab;
} kb;

// One distinct token prefix shared by a set of drafts.
typedef struct {
    llama_token token;
    int parent;
    int pos;
    uint64_t seqs;
} node;

static void quiet(enum ggml_log_level level, const char *text, void *data) {
    (void)level, (void)text, (void)data;
}

#ifdef _WIN32
// Each backend is a DLL. The GPU one sits in its own folder, because merely
// loading it can crash on a broken driver, and CPU mode must avoid that.
static void load_backends(bool gpu) {
    WCHAR wide[MAX_PATH];
    char path[MAX_PATH * 3 + 32];
    ggml_backend_load_all();
    if (!gpu || !GetModuleFileNameW(NULL, wide, MAX_PATH)) return;
    WideCharToMultiByte(CP_UTF8, 0, wide, -1, path, MAX_PATH * 3, NULL, NULL);
    strcpy(strrchr(path, '\\') + 1, "gpu\\ggml-vulkan.dll");
    ggml_backend_load(path);
}
#endif

void kb_close(kb *b) {
    if (!b) return;
    if (b->batch) llama_batch_ext_free(b->batch);
    if (b->ctx) llama_free(b->ctx);
    if (b->model) llama_model_free(b->model);
    free(b->last);
    free(b);
}

kb *kb_open(const char *path, int gpu_layers, int threads) {
    llama_log_set(quiet, NULL);
#ifdef _WIN32
    load_backends(gpu_layers > 0);
#endif
    llama_backend_init();
    kb *b = calloc(1, sizeof *b);
    if (!b) return NULL;
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = gpu_layers;
    b->model = llama_model_load_from_file(path, mp);
    if (!b->model) return kb_close(b), NULL;
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = MAX_CTX;
    cp.n_batch = cp.n_ubatch = cp.n_outputs_max = MAX_BATCH;
    cp.n_seq_max = MAX_SEQ + 1;
    cp.kv_unified = true;
    cp.n_threads = cp.n_threads_batch = threads;
    b->ctx = llama_init_from_model(b->model, cp);
    if (!b->ctx) return kb_close(b), NULL;
    b->vocab = llama_model_get_vocab(b->model);
    b->n_vocab = llama_vocab_n_tokens(b->vocab);
    b->last = malloc(sizeof(float) * b->n_vocab);
    b->batch = llama_batch_ext_init(b->ctx);
    if (!b->last || !b->batch) return kb_close(b), NULL;
    return b;
}

int kb_eos(const kb *b) { return llama_vocab_eos(b->vocab); }

int kb_vocab(const kb *b) { return b->n_vocab; }

int kb_tokenize(const kb *b, const char *text, int len, int32_t *out, int cap) {
    return llama_tokenize(b->vocab, text, len, out, cap, false, true);
}

int kb_piece(const kb *b, int32_t token, char *out, int cap) {
    return llama_token_to_piece(b->vocab, token, out, cap, 0, false);
}

static void log_softmax(const float *in, float *out, int n) {
    float top = in[0];
    for (int i = 1; i < n; i++) top = in[i] > top ? in[i] : top;
    double sum = 0;
    for (int i = 0; i < n; i++) sum += expf(in[i] - top);
    float z = top + (float)log(sum);
    for (int i = 0; i < n; i++) out[i] = in[i] - z;
}

static int put(kb *b, int seq, llama_token token, llama_pos pos, bool logits) {
    int k = llama_batch_ext_add_token(b->batch, seq, token);
    if (k < 0) return k;
    llama_batch_ext_set_pos(b->batch, k, &pos);
    llama_batch_ext_set_output_logits(b->batch, k, logits);
    return k;
}

static int run(kb *b) { return llama_process(b->ctx, LLAMA_PROCESS_TYPE_DECODE, b->batch); }

// Loads the prompt into sequence 0, reusing the prefix left by the last call.
int kb_prompt(kb *b, const int32_t *tokens, int n) {
    if (n < 1 || n > MAX_BATCH) return -1;
    llama_memory_t mem = llama_get_memory(b->ctx);
    for (int s = 1; s <= MAX_SEQ; s++) llama_memory_seq_rm(mem, s, -1, -1);
    int keep = 0;
    while (keep < b->prompt_len && keep < n && b->prompt[keep] == tokens[keep]) keep++;
    if (keep == n && b->prompt_len == n) return 0;
    if (keep == n) keep--;
    if (!llama_memory_seq_rm(mem, 0, keep, -1)) {
        llama_memory_clear(mem, true);
        keep = 0;
    }
    memcpy(b->prompt, tokens, sizeof(int32_t) * n);
    b->prompt_len = 0;
    llama_batch_ext_clear(b->batch);
    int rc = 0;
    for (int i = keep; i < n && !rc; i++) rc = put(b, 0, tokens[i], i, i == n - 1) < 0;
    if (!rc) rc = run(b);
    if (rc) {
        llama_memory_clear(mem, true);
        return -2;
    }
    log_softmax(llama_get_logits_ith(b->ctx, -1), b->last, b->n_vocab);
    b->prompt_len = n;
    return 0;
}

// Scores up to MAX_SEQ drafts after the prompt. Drafts lie end to end in
// `tokens`. For each token, `lp` receives its log-probability; for each token,
// `best` and `best_lp` receive the model's own choice at that position.
int kb_score(kb *b, const int32_t *tokens, const int *lens, int count, float *lp, int32_t *best, float *best_lp) {
    if (count < 1 || count > MAX_SEQ || !b->prompt_len) return -1;
    int total = 0;
    for (int s = 0; s < count; s++) total += lens[s];
    if (total < 1) return -1;
    node *nodes = malloc(sizeof(node) * total);
    int *at = malloc(sizeof(int) * total);
    float *row = malloc(sizeof(float) * b->n_vocab);
    int n = 0, rc = -3;
    if (!nodes || !at || !row) goto done;
    for (int s = 0, k = 0; s < count; s++) {
        int parent = -1;
        for (int i = 0; i < lens[s]; i++, k++) {
            int hit = -1;
            for (int j = parent + 1; j < n && hit < 0; j++)
                if (nodes[j].parent == parent && nodes[j].token == tokens[k]) hit = j;
            if (hit < 0) {
                nodes[n] = (node){tokens[k], parent, b->prompt_len + i, 0};
                hit = n++;
            }
            nodes[hit].seqs |= 1ull << s;
            at[k] = parent = hit;
        }
    }
    if (n > MAX_BATCH) goto done;
    llama_memory_t mem = llama_get_memory(b->ctx);
    for (int s = 0; s < count; s++) {
        llama_memory_seq_rm(mem, s + 1, -1, -1);
        llama_memory_seq_cp(mem, 0, s + 1, 0, b->prompt_len);
    }
    llama_batch_ext_clear(b->batch);
    rc = 0;
    for (int j = 0; j < n && !rc; j++) {
        int first = __builtin_ctzll(nodes[j].seqs);
        int k = llama_batch_ext_add_token(b->batch, first + 1, nodes[j].token);
        if (k < 0) {
            rc = -3;
            break;
        }
        for (int s = first + 1; s < count; s++)
            if (nodes[j].seqs >> s & 1) llama_batch_ext_add_seq(b->batch, k, s + 1);
        llama_batch_ext_set_pos(b->batch, k, &nodes[j].pos);
        llama_batch_ext_set_output_logits(b->batch, k, true);
    }
    if (!rc && run(b)) rc = -2;
    // Walk parents in order so each distribution is normalised once.
    for (int j = -1; j < n && !rc; j++) {
        const float *d = b->last;
        int used = 0;
        for (int k = 0; k < total && !used; k++) used = nodes[at[k]].parent == j;
        if (!used) continue;
        if (j >= 0) {
            log_softmax(llama_get_logits_ith(b->ctx, j), row, b->n_vocab);
            d = row;
        }
        int top = 0;
        for (int i = 1; i < b->n_vocab; i++) top = d[i] > d[top] ? i : top;
        for (int k = 0; k < total; k++) {
            if (nodes[at[k]].parent != j) continue;
            lp[k] = d[tokens[k]];
            best[k] = top;
            best_lp[k] = d[top];
        }
    }
    for (int s = 0; s < count; s++) llama_memory_seq_rm(mem, s + 1, -1, -1);
done:
    free(nodes), free(at), free(row);
    return rc;
}

// Extends sequence 1, which holds the prompt plus `done` tokens, by `count`
// tokens and writes the next log-probabilities. `done == 0` starts afresh.
int kb_extend(kb *b, int done, const int32_t *tokens, int count, float *out) {
    llama_memory_t mem = llama_get_memory(b->ctx);
    if (done == 0) {
        llama_memory_seq_rm(mem, 1, -1, -1);
        llama_memory_seq_cp(mem, 0, 1, 0, b->prompt_len);
        if (count == 0) {
            memcpy(out, b->last, sizeof(float) * b->n_vocab);
            return 0;
        }
    }
    if (count < 1 || count > MAX_BATCH || b->prompt_len + done + count > MAX_CTX) return -1;
    llama_batch_ext_clear(b->batch);
    for (int i = 0; i < count; i++)
        if (put(b, 1, tokens[i], b->prompt_len + done + i, i == count - 1) < 0) return -3;
    if (run(b)) return -2;
    log_softmax(llama_get_logits_ith(b->ctx, -1), out, b->n_vocab);
    return 0;
}
