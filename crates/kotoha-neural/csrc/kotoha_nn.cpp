#include "kotoha_nn.h"
#include "llama_shim.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <ggml-cpp.h>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {
using std::string;
using std::string_view;
using std::vector;
using Ids = vector<int32_t>;
using Tensor = ggml_tensor *;
constexpr double neg_inf = -std::numeric_limits<double>::infinity();
constexpr double temperature = 1.25;
thread_local char error[256];

void require(bool ok, const string &message) {
    if (!ok)
        throw std::runtime_error(message);
}

string_view view(KotohaText text) { return {text.data, text.size}; }

int64_t key(gguf_context *file, const char *name, gguf_type type) {
    auto i = gguf_find_key(file, name);
    require(i >= 0 && gguf_get_kv_type(file, i) == type, string("invalid GGUF key: ") + name);
    return i;
}

string architecture(gguf_context *file) {
    require(file, "cannot read GGUF");
    string name = gguf_get_val_str(file, key(file, "general.architecture", GGUF_TYPE_STRING));
    require(!name.empty(), "empty architecture");
    if (name == "kotoha-lite" || name == "kotoha-standard")
        return name;
    // llama.cpp supports many architecture names, e.g. lfm2 and qwen2.
    return "llama";
}

vector<string_view> characters(string_view s) {
    vector<string_view> result;
    for (size_t i = 0; i < s.size();) {
        size_t j = i + 1;
        while (j < s.size() && (s[j] & 0xc0) == 0x80)
            ++j;
        result.push_back(s.substr(i, j - i));
        i = j;
    }
    return result;
}

vector<float> read_floats(Tensor t) {
    vector<float> result(ggml_nelements(t));
    ggml_backend_tensor_get(t, result.data(), 0, result.size() * sizeof(float));
    return result;
}

struct Layer {
    Tensor attn_norm, q, k, v, o, ffn_norm, gate, up, down;
};

struct Trunk {
    KotohaTrunk cfg;
    Tensor embedding, norm, head;
    vector<Layer> layers;
};

struct Candidate {
    vector<size_t> ids;
    string surface;
    double crf, score;
};

} // namespace

void kotoha_nn_hash(KotohaText surface, int32_t buckets, int32_t out[2]) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char b : view(surface))
        h = (h ^ b) * 1099511628211ULL;
    uint64_t x = h ^ 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x ^= x >> 31;
    out[0] = buckets > 0 ? h % buckets : 0;
    out[1] = buckets > 0 ? x % buckets : 0;
}

struct KotohaNN {
    ggml_backend_ptr backend;
    ggml_context_ptr weights;
    ggml_backend_buffer_ptr buffer;
    ggml_gallocr_ptr allocator;
    KotohaConfig cfg{};
    std::unordered_map<string, int32_t> vocab;
    Trunk lite{}, fwd{}, rev{};
    Tensor span_start, span_end, span_len, span_norm, surf, lid, rid, node_proj, unary_v, trans_u, trans_v;
    float cost_scale, conn_scale;
    vector<float> unary_scale, fusion;
    vector<float> node_cost_col;

    Tensor tensor(const string &name, int64_t width, int64_t rows = 0) {
        auto t = ggml_get_tensor(weights.get(), name.c_str());
        require(t && t->ne[0] == width && t->ne[1] == (rows ? rows : 1) && t->ne[2] == 1 && t->ne[3] == 1 &&
                    (t->type == GGML_TYPE_F32 ||
                     (rows && (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_Q8_0))),
                "invalid or missing tensor: " + name);
        return t;
    }

    Trunk load_trunk(const string &prefix, KotohaTrunk c, bool causal) {
        int d = c.d_model, ff = c.d_ff;
        require(c.vocab_size == cfg.lite.vocab_size && d > 0 && ff > 0 && c.n_heads > 0 &&
                    d % c.n_heads == 0 && d / c.n_heads % 2 == 0 && c.n_layers >= 0 && c.n_layers <= 128 &&
                    c.norm_eps > 0 && c.rope_theta > 0,
                "invalid trunk configuration");
        Trunk trunk{};
        trunk.cfg = c;
        trunk.embedding = tensor(prefix + (causal ? "embed.weight" : "token_emb.weight"), d, c.vocab_size);
        trunk.norm = tensor(prefix + "final_norm.weight", d);
        if (causal)
            trunk.head = tensor(prefix + "lm_head.weight", d, c.vocab_size);
        for (int i = 0; i < c.n_layers; ++i) {
            string p = prefix + "layers." + std::to_string(i) + ".";
            trunk.layers.push_back(
                {tensor(p + "attn_norm.weight", d), tensor(p + "attn.q_proj.weight", d, d),
                 tensor(p + "attn.k_proj.weight", d, d), tensor(p + "attn.v_proj.weight", d, d),
                 tensor(p + "attn.o_proj.weight", d, d), tensor(p + "ffn_norm.weight", d),
                 tensor(p + "ffn.gate_proj.weight", d, ff), tensor(p + "ffn.up_proj.weight", d, ff),
                 tensor(p + "ffn.down_proj.weight", ff, d)});
        }
        return trunk;
    }

    void load(const char *path, int threads, int gpu) {
        ggml_context *raw = nullptr;
        gguf_context_ptr file(gguf_init_from_file(path, {true, &raw}));
        weights.reset(raw);
        auto f = file.get();
        auto arch = architecture(f);
        require(arch != "llama" && raw, "expected a Kotoha model");
        bool standard = arch == "kotoha-standard";
        auto json = gguf_get_val_str(f, key(f, "kotoha.config", GGUF_TYPE_STRING));
        require(kotoha_parse_config(json, standard, &cfg) == 0, "invalid kotoha.config");
        auto tokens = key(f, "tokenizer.ggml.tokens", GGUF_TYPE_ARRAY);
        size_t count = gguf_get_arr_n(f, tokens);
        require(gguf_get_arr_type(f, tokens) == GGUF_TYPE_STRING && count >= 269 &&
                    count <= size_t(cfg.lite.vocab_size) && cfg.lite.vocab_size >= 269,
                "invalid tokenizer");
        for (size_t i = 0; i < count; ++i)
            vocab.emplace(gguf_get_arr_str(f, tokens, i), i);
        lite = load_trunk("lite.", cfg.lite, false);
        const int64_t d = cfg.lite.d_model, s = cfg.surf_dim, z = cfg.span_dim;
        require(s > 0 && z > 0 && cfg.max_span_len > 0 && cfg.surf_buckets > 0 && cfg.pos_buckets > 0 &&
                    cfg.trans_rank > 0,
                "invalid CRF configuration");
        span_start = tensor("lite.span_start.weight", d, z);
        span_end = tensor("lite.span_end.weight", d, z);
        span_len = tensor("lite.span_len_emb.weight", z, 1LL + cfg.max_span_len);
        span_norm = tensor("lite.span_norm.weight", z);
        surf = tensor("lite.surf_emb.weight", s, cfg.surf_buckets);
        lid = tensor("lite.lid_emb.weight", s, cfg.pos_buckets);
        rid = tensor("lite.rid_emb.weight", s, cfg.pos_buckets);
        node_proj = tensor("lite.node_proj.weight", 3 * s + 4, z);
        unary_v = tensor("lite.unary_v", z);
        trans_u = tensor("lite.trans_u.weight", 2 * s + d, cfg.trans_rank);
        trans_v = tensor("lite.trans_v.weight", 2 * s + d, cfg.trans_rank);
        auto cost = tensor("lite.cost_scale", 1);
        auto conn = tensor("lite.conn_scale", 1);
        auto unary = tensor("lite.unary_scale", 2);
        Tensor fusion_weights = nullptr;
        if (standard) {
            fwd = load_trunk("fwd.", cfg.fwd, true);
            rev = load_trunk("rev.", cfg.rev, true);
            fusion_weights = tensor("fusion.weights", 8);
        }

        // Validate every tensor, including unused ones allocated with the context.
        std::ifstream stream(path, std::ios::binary | std::ios::ate);
        const std::streamoff file_size = stream.tellg();
        const size_t data_offset = gguf_get_data_offset(f);
        require(file_size >= 0 && data_offset <= uint64_t(file_size), "invalid GGUF data offset");
        const uint64_t data_size = uint64_t(file_size) - data_offset;
        for (int64_t i = 0; i < gguf_get_n_tensors(f); ++i) {
            const size_t offset = gguf_get_tensor_offset(f, i);
            require(offset <= data_size && gguf_get_tensor_size(f, i) <= data_size - offset,
                    "GGUF tensor exceeds file size");
        }

        // Both engine types populate the same process-wide GGML registry.
        kotoha_llama_init_backend();
        if (gpu != 0)
            backend.reset(ggml_backend_init_best());
        if (!backend)
            backend.reset(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
        require(bool(backend), "no GGML backend available");
        auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
        if (set_threads && threads > 0)
            set_threads(backend.get(), threads);
        buffer.reset(ggml_backend_alloc_ctx_tensors(raw, backend.get()));
        allocator.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
        require(buffer && allocator, "cannot allocate model buffers");

        // Stream the weights so a GPU model never needs a second host copy.
        vector<char> chunk(1 << 20);
        for (int64_t i = 0; i < gguf_get_n_tensors(f); ++i) {
            Tensor t = ggml_get_tensor(raw, gguf_get_tensor_name(f, i));
            stream.seekg(data_offset + gguf_get_tensor_offset(f, i));
            for (size_t offset = 0; offset < ggml_nbytes(t);) {
                size_t n = std::min(chunk.size(), ggml_nbytes(t) - offset);
                require(bool(stream.read(chunk.data(), n)), "truncated GGUF tensor");
                ggml_backend_tensor_set(t, chunk.data(), offset, n);
                offset += n;
            }
        }
        node_cost_col.resize(z);
        if (node_proj->type == GGML_TYPE_F32) {
            auto projection = read_floats(node_proj);
            for (int64_t i = 0; i < z; ++i)
                node_cost_col[i] = projection[i * node_proj->ne[0] + 3 * s];
        } else if (node_proj->type == GGML_TYPE_F16) {
            vector<ggml_fp16_t> projection(ggml_nelements(node_proj));
            ggml_backend_tensor_get(node_proj, projection.data(), 0, ggml_nbytes(node_proj));
            for (int64_t i = 0; i < z; ++i)
                node_cost_col[i] = ggml_fp16_to_fp32(projection[i * node_proj->ne[0] + 3 * s]);
        } else {
            require(false, "unsupported Q8_0 node_proj");
        }
        cost_scale = read_floats(cost)[0];
        conn_scale = read_floats(conn)[0];
        unary_scale = read_floats(unary);
        if (standard) {
            fusion = read_floats(fusion_weights);
            for (float &v : fusion)
                v = std::max(v, 0.f) + std::log1p(std::exp(-std::abs(v)));
        }
    }

    void encode(Ids &ids, string_view ch) const {
        auto it = vocab.find(string(ch));
        if (it != vocab.end() && it->second >= 269)
            ids.push_back(it->second);
        else
            for (unsigned char b : ch)
                ids.push_back(13 + b);
    }

    Ids prompt(const KotohaDag &dag) const {
        auto it = vocab.find("[APP:" + string(view(dag.domain)) + "]");
        Ids context;
        for (auto ch : characters(view(dag.context)))
            encode(context, ch);
        Ids ids{0, it != vocab.end() && it->second >= 5 && it->second <= 12 ? it->second : 5};
        ids.insert(ids.end(), context.end() - std::min<size_t>(64, context.size()), context.end());
        ids.push_back(1);
        return ids;
    }
};

namespace {
// Every input borrows a vector that lives until run(). The allocator belongs
// to the model so repeated conversions can reuse its backend scratch buffer.
struct Graph {
    KotohaNN &model;
    ggml_context_ptr owner;
    ggml_context *ctx;
    ggml_cgraph *graph;
    vector<std::pair<Tensor, const void *>> inputs;

    Graph(KotohaNN &m, const Trunk &trunk) : model(m) {
        size_t capacity = 256 + 64 * trunk.layers.size();
        size_t bytes = capacity * ggml_tensor_overhead() + ggml_graph_overhead_custom(capacity, false);
        owner.reset(ggml_init({bytes, nullptr, true}));
        ctx = owner.get();
        require(ctx, "cannot create graph context");
        graph = ggml_new_graph_custom(ctx, capacity, false);
    }

    Tensor input(const Ids &values) {
        auto t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, values.size());
        ggml_set_input(t);
        inputs.emplace_back(t, values.data());
        return t;
    }

    Tensor floats(const vector<float> &values, int width) {
        auto t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, values.size() / width);
        ggml_set_input(t);
        inputs.emplace_back(t, values.data());
        return t;
    }

    Tensor norm(Tensor x, Tensor scale, float eps) {
        return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), scale);
    }

    Tensor transformer(const Trunk &t, const Ids &ids, const Ids &positions, const vector<float> &mask) {
        const int n = ids.size(), d = t.cfg.d_model, heads = t.cfg.n_heads, hd = d / heads;
        auto x = ggml_get_rows(ctx, t.embedding, input(ids));
        if (!t.layers.empty()) {
            auto pos = input(positions);
            auto bias = mask.empty() ? nullptr : floats(mask, n);
            for (const auto &layer : t.layers) {
                auto attn = norm(x, layer.attn_norm, t.cfg.norm_eps);
                auto project = [&](Tensor w, bool rotate) {
                    auto y = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w, attn), hd, heads, n);
                    if (rotate)
                        y = ggml_rope_ext(ctx, y, pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, n,
                                          t.cfg.rope_theta, 1, 0, 1, 0, 0);
                    return ggml_permute(ctx, y, 0, 2, 1, 3);
                };
                auto q = project(layer.q, true), k = project(layer.k, true);
                auto v = ggml_cont(ctx, ggml_transpose(ctx, project(layer.v, false)));
                auto prob =
                    ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, k, q), bias, 1.f / std::sqrt(float(hd)), 0);
                auto merged =
                    ggml_cont_2d(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, v, prob), 0, 2, 1, 3), d, n);
                x = ggml_add(ctx, x, ggml_mul_mat(ctx, layer.o, merged));
                auto ff = norm(x, layer.ffn_norm, t.cfg.norm_eps);
                auto gate = ggml_silu(ctx, ggml_mul_mat(ctx, layer.gate, ff));
                auto up = ggml_mul_mat(ctx, layer.up, ff);
                x = ggml_add(ctx, x, ggml_mul_mat(ctx, layer.down, ggml_mul(ctx, gate, up)));
            }
        }
        return norm(x, t.norm, t.cfg.norm_eps);
    }

    void run(std::initializer_list<Tensor> outputs) {
        for (auto t : outputs) {
            ggml_set_output(t);
            ggml_build_forward_expand(graph, t);
        }
        require(ggml_gallocr_alloc_graph(model.allocator.get(), graph), "cannot allocate inference graph");
        for (auto [t, data] : inputs)
            ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t));
        require(ggml_backend_graph_compute(model.backend.get(), graph) == GGML_STATUS_SUCCESS,
                "GGML inference failed");
    }
};

// Compute one potential per incoming arc, including the destination unary.
// BOS/EOS are sentinels, not scored tokens or learned transitions.
vector<double> potentials(KotohaNN &m, const KotohaDag &dag, Ids ids) {
    auto &cfg = m.cfg;
    Ids boundaries;
    for (auto ch : characters(view(dag.reading))) {
        boundaries.push_back(ids.size());
        m.encode(ids, ch);
        require(ids.size() <= 1024, "reading too long");
    }
    ids.push_back(2);
    Ids positions(ids.size());
    std::iota(positions.begin(), positions.end(), 0);
    Ids start, end, length, h1, h2, left, right;
    vector<float> scalar;
    size_t n = dag.n - 2;
    vector<float> word_costs(n);
    for (size_t i = 1; i <= n; ++i) {
        const auto &node = dag.nodes[i];
        require(node.start < node.end && node.end <= boundaries.size() && node.lid >= 0 && node.rid >= 0,
                "invalid lattice span");
        start.push_back(boundaries[node.start]);
        end.push_back(boundaries[node.end - 1]);
        length.push_back(std::min<size_t>(node.end - node.start, cfg.max_span_len));
        int32_t hash[2];
        kotoha_nn_hash(node.surface, cfg.surf_buckets, hash);
        h1.push_back(hash[0]);
        h2.push_back(hash[1]);
        left.push_back(node.lid % cfg.pos_buckets);
        right.push_back(node.rid % cfg.pos_buckets);
        word_costs[i - 1] = node.word_cost;
        scalar.insert(scalar.end(), {0.0f, node.is_unknown ? 1.0f : 0.0f,
                                     float(node.end - node.start) / 16.0f, node.is_ascii ? 1.0f : 0.0f});
    }
    Graph g(m, m.lite);
    auto c = g.ctx;
    auto hidden = g.transformer(m.lite, ids, positions, {});
    auto rows = [&](Tensor t, const Ids &indices) { return ggml_get_rows(c, t, g.input(indices)); };
    auto concat = [&](Tensor a, Tensor b) { return ggml_concat(c, a, b, 0); };
    auto first = rows(hidden, start), last = rows(hidden, end);
    auto span = ggml_add(c, ggml_mul_mat(c, m.span_start, first), ggml_mul_mat(c, m.span_end, last));
    auto z = g.norm(ggml_add(c, span, rows(m.span_len, length)), m.span_norm, cfg.lite.norm_eps);
    auto surf = ggml_add(c, rows(m.surf, h1), rows(m.surf, h2));
    auto lid = rows(m.lid, left), rid = rows(m.rid, right);
    auto features = concat(concat(surf, lid), concat(rid, g.floats(scalar, 4)));
    // F16 matmul can narrow its inputs. Add the unbounded word cost in F32 before SiLU.
    auto mm_base = ggml_mul_mat(c, m.node_proj, features);
    auto cost_col = ggml_repeat(c, g.floats(m.node_cost_col, cfg.span_dim), mm_base);
    auto node_in = ggml_add(c, mm_base, ggml_mul(c, cost_col, g.floats(word_costs, 1)));
    auto node = ggml_silu(c, node_in);
    auto dot = ggml_scale(c, ggml_sum_rows(c, ggml_mul(c, z, node)), 1.f / std::sqrt(float(cfg.span_dim)));
    auto nonlinear = ggml_sum_rows(c, ggml_mul(c, ggml_silu(c, ggml_add(c, z, node)), m.unary_v));
    auto unary = ggml_add(c, dot, ggml_scale(c, nonlinear, m.unary_scale[0]));
    // Boundary hidden states are shared across all incoming/outgoing arcs.
    auto u = ggml_mul_mat(c, m.trans_u, concat(concat(surf, last), rid));
    auto v = ggml_mul_mat(c, m.trans_v, concat(concat(surf, first), lid));
    g.run({unary, u, v});
    auto scores = read_floats(unary), us = read_floats(u), vs = read_floats(v);
    for (size_t i = 0; i < n; ++i)
        scores[i] -= word_costs[i] * m.cost_scale * m.unary_scale[1];
    vector<double> arcs(dag.m);
    const auto rank = cfg.trans_rank;
    for (size_t i = 0; i < dag.m; ++i) {
        auto e = dag.edges[i];
        require(e.src < e.dst && e.dst < dag.n && (i == 0 || dag.edges[i - 1].dst <= e.dst) &&
                    dag.nodes[e.src].end == dag.nodes[e.dst].start,
                "invalid lattice edge");
        if (e.dst > n)
            continue;
        arcs[i] = scores[e.dst - 1];
        if (e.src) {
            auto a = us.data() + (e.src - 1) * rank;
            auto b = vs.data() + (e.dst - 1) * rank;
            float product = std::inner_product(a, a + rank, b, 0.f);
            arcs[i] += product / std::sqrt(float(rank)) - e.cost * m.cost_scale * m.conn_scale;
        }
        require(std::isfinite(arcs[i]), "non-finite lattice score");
    }
    return arcs;
}

double log_add(double a, double b) {
    if (a == neg_inf || b == neg_inf)
        return std::max(a, b);
    return std::max(a, b) + std::log1p(std::exp(-std::abs(a - b)));
}

struct Step {
    double score;
    size_t parent, rank;
    string surface;
};

vector<Candidate> decode(const KotohaDag &dag, const vector<double> &arcs, size_t limit, bool unique,
                         KotohaOutput out) {
    const size_t eos = dag.n - 1;
    vector<double> alpha(dag.n, neg_inf), beta(dag.n, neg_inf), best(dag.n, neg_inf);
    vector<size_t> prev(dag.n);
    alpha[0] = best[0] = beta[eos] = 0;
    for (size_t i = 0; i < dag.m; ++i) {
        auto [a, b, cost] = dag.edges[i];
        alpha[b] = log_add(alpha[b], alpha[a] + arcs[i] / temperature);
        if (best[a] + arcs[i] > best[b]) {
            best[b] = best[a] + arcs[i];
            prev[b] = i;
        }
    }
    if (best[eos] == neg_inf)
        return {};
    const double log_z = alpha[eos];
    for (size_t i = dag.m; i-- > 0;) {
        auto [a, b, cost] = dag.edges[i];
        beta[a] = log_add(beta[a], beta[b] + arcs[i] / temperature);
    }
    // Protect the unpruned optimum even when a diffuse posterior would
    // remove all paths at the -6.5 log-mass cutoff.
    vector<bool> protect(dag.m);
    for (size_t id = eos; id; id = dag.edges[prev[id]].src)
        protect[prev[id]] = true;
    for (size_t i = 1; i < eos; ++i)
        out.node_marginals[i] = std::exp(alpha[i] + beta[i] - log_z);
    vector<vector<Step>> paths(dag.n);
    paths[0].push_back({0, 0, 0, {}});
    for (size_t i = 0; i < dag.m; ++i) {
        auto [a, b, cost] = dag.edges[i];
        double mass = alpha[a] + arcs[i] / temperature + beta[b] - log_z;
        if (a && b != eos)
            out.edge_marginals[i] = std::exp(mass);
        // An arc's probability cannot exceed either endpoint's probability.
        if (!protect[i] && mass < -6.5)
            continue;
        auto &dst = paths[b];
        for (size_t r = 0; r < paths[a].size(); ++r) {
            Step step{paths[a][r].score + arcs[i], a, r, {}};
            if (dst.size() == limit && step.score <= dst.back().score)
                break;
            // For Standard, identical prefixes ending at the same node
            // have identical possible suffixes. Keep only the best before
            // applying the cap so duplicate segmentations cannot crowd out
            // a different surface.
            if (unique) {
                step.surface = paths[a][r].surface;
                if (b != eos)
                    step.surface += view(dag.nodes[b].surface);
                auto same = std::find_if(dst.begin(), dst.end(),
                                         [&](const Step &other) { return other.surface == step.surface; });
                if (same != dst.end()) {
                    if (same->score >= step.score)
                        continue;
                    dst.erase(same);
                }
            }
            auto it = std::upper_bound(dst.begin(), dst.end(), step,
                                       [](auto &x, auto &y) { return x.score > y.score; });
            dst.insert(it, std::move(step));
            if (dst.size() > limit)
                dst.pop_back();
        }
    }
    vector<Candidate> candidates;
    for (auto &last : paths[eos]) {
        Candidate entry{{}, std::move(last.surface), last.score, last.score};
        const Step *step = &last;
        while (step->parent) {
            entry.ids.push_back(step->parent);
            step = &paths[step->parent][step->rank];
        }
        std::reverse(entry.ids.begin(), entry.ids.end());
        candidates.push_back(std::move(entry));
    }
    return candidates;
}

// All candidates in one graph share the same causal prompt. The suffixes
// restart their RoPE positions and attend only to the prompt and themselves.
vector<double> language_scores(KotohaNN &m, const Trunk &t, const Ids &prompt,
                               const vector<Candidate> &candidates, bool reverse) {
    vector<double> result(candidates.size());
    size_t first = 0;
    while (first < candidates.size()) {
        Ids ids = prompt, pos(prompt.size());
        std::iota(pos.begin(), pos.end(), 0);
        vector<size_t> offsets{ids.size()};
        for (size_t i = first; i < candidates.size(); ++i) {
            auto chars = characters(candidates[i].surface);
            if (reverse)
                std::reverse(chars.begin(), chars.end());
            Ids target;
            for (auto ch : chars)
                m.encode(target, ch);
            require(target.size() <= 1024, "candidate too long");
            if (i > first && ids.size() + target.size() > 384)
                break;
            for (size_t j = 0; j < target.size(); ++j)
                pos.push_back(prompt.size() + j);
            ids.insert(ids.end(), target.begin(), target.end());
            offsets.push_back(ids.size());
        }
        const size_t n = ids.size();
        vector<float> mask(n * n, neg_inf);
        for (size_t i = 0; i < n; ++i) {
            auto row = mask.begin() + i * n;
            std::fill_n(row, std::min(i + 1, prompt.size()), 0.f);
            if (i >= prompt.size()) {
                size_t start = *std::prev(std::upper_bound(offsets.begin(), offsets.end(), i));
                std::fill(row + start, row + i + 1, 0.f);
            }
        }
        Graph graph(m, t);
        auto hidden = graph.transformer(t, ids, pos, mask);
        // Only SEP and target rows predict labels (including EOS).
        Ids rows(n - prompt.size() + 1);
        std::iota(rows.begin(), rows.end(), prompt.size() - 1);
        auto active = ggml_get_rows(graph.ctx, hidden, graph.input(rows));
        auto logits = ggml_mul_mat(graph.ctx, t.head, active);
        graph.run({logits});
        auto data = read_floats(logits);
        auto logprob = [&](size_t row, int id) {
            auto p = data.data() + row * t.cfg.vocab_size;
            float peak = *std::max_element(p, p + t.cfg.vocab_size);
            double sum = 0;
            for (int i = 0; i < t.cfg.vocab_size; ++i)
                sum += std::exp(p[i] - peak);
            return p[id] - peak - std::log(sum);
        };
        for (size_t i = 1; i < offsets.size(); ++i) {
            double lp = 0;
            for (size_t j = offsets[i - 1]; j <= offsets[i]; ++j) {
                size_t row = j == offsets[i - 1] ? 0 : j - prompt.size();
                lp += logprob(row, j == offsets[i] ? 2 : ids[j]);
            }
            result[first++] = lp;
        }
    }
    return result;
}

void rerank(KotohaNN &m, const Ids &prompt, vector<Candidate> &entries) {
    auto fwd = language_scores(m, m.fwd, prompt, entries, false);
    auto rev = language_scores(m, m.rev, prompt, entries, true);
    const auto &w = m.fusion;
    for (size_t i = 0; i < entries.size(); ++i) {
        auto &c = entries[i];
        size_t len = std::max<size_t>(1, characters(c.surface).size());
        c.score = w[0] * c.crf + (w[1] * fwd[i] + w[2] * rev[i]) / std::pow(double(len), double(w[6]));
        require(std::isfinite(c.score), "non-finite fusion score");
    }
    std::stable_sort(entries.begin(), entries.end(), [](auto &a, auto &b) { return a.score > b.score; });
}

template <typename F> int32_t checked(F f) noexcept {
    try {
        return f();
    } catch (const std::exception &ex) {
        std::snprintf(error, sizeof(error), "%s", ex.what());
    } catch (...) {
        std::snprintf(error, sizeof(error), "unexpected native exception");
    }
    return -1;
}
} // namespace

const char *kotoha_nn_error() { return error; }

int32_t kotoha_nn_detect_arch(const char *path, char *out, int32_t capacity) {
    return checked([&] {
        require(path && out && capacity > 0, "invalid detection arguments");
        gguf_context_ptr file(gguf_init_from_file(path, {true, nullptr}));
        auto name = architecture(file.get());
        require(name.size() < size_t(capacity), "architecture buffer too small");
        std::memcpy(out, name.c_str(), name.size() + 1);
        return 0;
    });
}

KotohaNN *kotoha_nn_open(const char *path, int32_t threads, int32_t gpu) {
    std::unique_ptr<KotohaNN> model;
    int status = checked([&] {
        require(path, "null model path");
        model = std::make_unique<KotohaNN>();
        model->load(path, threads, gpu);
        return 0;
    });
    return status < 0 ? nullptr : model.release();
}

void kotoha_nn_close(KotohaNN *model) { delete model; }

int32_t kotoha_nn_decode(KotohaNN *m, const KotohaDag *dag, int32_t k, KotohaOutput out) {
    return checked([&] {
        require(m && dag && dag->n >= 2 && k >= 1 && k <= 32, "invalid decode arguments");
        if (dag->n == 2 || !dag->m)
            return 0;
        auto prompt = m->prompt(*dag);
        auto arcs = potentials(*m, *dag, prompt);
        auto entries = decode(*dag, arcs, m->fusion.empty() ? k : 24, !m->fusion.empty(), out);
        if (!m->fusion.empty())
            rerank(*m, prompt, entries);
        int n = std::min(k, int(entries.size()));
        for (int i = 0; i < n; ++i) {
            auto &candidate = entries[i];
            out.crf_scores[i] = candidate.crf;
            out.scores[i] = candidate.score;
            auto dst = out.paths + i * dag->n;
            std::copy(candidate.ids.begin(), candidate.ids.end(), dst);
            dst[candidate.ids.size()] = 0;
        }
        return n;
    });
}
