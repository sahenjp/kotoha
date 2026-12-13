#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct KotohaNN KotohaNN;

typedef struct {
    int32_t vocab_size, d_model, n_layers, n_heads, d_ff;
    float rope_theta, norm_eps;
} KotohaTrunk;

typedef struct {
    KotohaTrunk lite, fwd, rev;
    int32_t span_dim, trans_rank, surf_buckets, surf_dim, pos_buckets, max_span_len;
} KotohaConfig;

// Provided by the Rust wrapper using the crate's JSON parser.
int32_t kotoha_parse_config(const char *json, int32_t standard, KotohaConfig *out);

typedef struct {
    const char *data;
    size_t size;
} KotohaText;

typedef struct {
    KotohaText surface;
    size_t start, end;
    int32_t lid, rid;
    float word_cost; // Includes prefix and suffix charges.
    uint8_t is_unknown, is_ascii;
} KotohaNode;

typedef struct {
    size_t src, dst;
    float cost;
} KotohaEdge;

typedef struct {
    KotohaText reading, context, domain;
    const KotohaNode *nodes;
    size_t n;
    const KotohaEdge *edges;
    size_t m;
} KotohaDag;

typedef struct {
    // Caller allocates n*marginal, m*marginal, k scores and k*n node IDs.
    // Each path occupies n IDs and ends with zero. BOS and EOS are omitted.
    float *node_marginals, *edge_marginals;
    double *crf_scores, *scores;
    size_t *paths;
} KotohaOutput;

int32_t kotoha_nn_detect_arch(const char *path, char *out_buf, int32_t max_buf);
KotohaNN *kotoha_nn_open(const char *path, int32_t n_threads, int32_t n_gpu_layers);
void kotoha_nn_close(KotohaNN *model);
void kotoha_nn_hash(KotohaText surface, int32_t buckets, int32_t out[2]);
// Returns the candidate count or a negative error code. Inputs are borrowed.
int32_t kotoha_nn_decode(KotohaNN *model, const KotohaDag *dag, int32_t k, KotohaOutput out);
const char *kotoha_nn_error(void);
#ifdef __cplusplus
}
#endif
