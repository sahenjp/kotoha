use super::*;
use kotoha_core::{LatticeDagEdge, LatticeDagNode};
use serde_json::json;
use std::{fs, path::PathBuf};

const VOCAB: usize = 272;

struct Fixture(PathBuf);
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn string(buf: &mut Vec<u8>, s: &str) {
    buf.extend((s.len() as u64).to_le_bytes());
    buf.extend(s.as_bytes());
}

#[derive(Default)]
struct Weights {
    count: u64,
    headers: Vec<u8>,
    data: Vec<u8>,
}

impl Weights {
    fn add(&mut self, name: &str, dims: &[usize], kind: u32, value: f32) {
        self.count += 1;
        string(&mut self.headers, name);
        self.headers.extend((dims.len() as u32).to_le_bytes());
        for &dim in dims {
            self.headers.extend((dim as u64).to_le_bytes());
        }
        self.headers.extend(kind.to_le_bytes());
        self.headers.extend((self.data.len() as u64).to_le_bytes());
        let n: usize = dims.iter().product();
        match kind {
            0 => self.data.extend(value.to_le_bytes().repeat(n)),
            1 => self.data.extend(0x3000u16.to_le_bytes().repeat(n)),
            8 => {
                assert_eq!(dims[0] % 32, 0);
                for _ in 0..n / 32 {
                    self.data.extend(0x2000u16.to_le_bytes());
                    self.data.extend([value as u8; 32]);
                }
            }
            _ => unreachable!(),
        }
        self.data.resize(self.data.len().next_multiple_of(32), 0);
    }

    fn trunk(&mut self, prefix: &str) {
        let emb = if prefix == "lite" {
            "token_emb"
        } else {
            "embed"
        };
        self.add(&format!("{prefix}.{emb}.weight"), &[32, VOCAB], 1, 0.);
        for key in ["attn_norm", "ffn_norm"] {
            self.add(&format!("{prefix}.layers.0.{key}.weight"), &[32], 0, 1.);
        }
        for key in [
            "attn.q_proj",
            "attn.k_proj",
            "attn.v_proj",
            "attn.o_proj",
            "ffn.gate_proj",
            "ffn.up_proj",
            "ffn.down_proj",
        ] {
            self.add(&format!("{prefix}.layers.0.{key}.weight"), &[32, 32], 8, 1.);
        }
        self.add(&format!("{prefix}.final_norm.weight"), &[32], 0, 1.);
        if prefix != "lite" {
            self.add(&format!("{prefix}.lm_head.weight"), &[32, VOCAB], 8, 1.);
        }
    }
}

fn fixture(arch: &str) -> Fixture {
    fixture_with_projection(arch, Projection::F32([0.; 4]))
}

enum Projection {
    F32([f32; 4]),
    F16Cost,
}

fn fixture_with_projection(arch: &str, weights: Projection) -> Fixture {
    let mut w = Weights::default();
    let trunk = json!({"vocab_size":VOCAB,"d_model":32,"d_ff":32,"n_heads":2,"n_layers":1,"rope_theta":10000.0,"norm_eps":1e-5});
    let mut config = trunk.clone();
    config.as_object_mut().unwrap().extend(json!({"span_dim":32,"trans_rank":4,"surf_dim":32,"surf_buckets":7,"pos_buckets":5,"max_span_len":4}).as_object().unwrap().clone());
    w.trunk("lite");
    for name in ["span_start", "span_end"] {
        // Isolate the constant span length embedding for the scalar reference.
        let value = if matches!(weights, Projection::F32(w) if w == [0.; 4]) {
            1.
        } else {
            0.
        };
        w.add(&format!("lite.{name}.weight"), &[32, 32], 8, value);
    }
    for name in ["lid_emb", "rid_emb", "span_len_emb"] {
        w.add(&format!("lite.{name}.weight"), &[32, 5], 1, 0.);
    }
    w.add("lite.surf_emb.weight", &[32, 7], 8, 1.);
    w.add("lite.span_norm.weight", &[32], 0, 1.);
    let projection = w.data.len();
    match weights {
        Projection::F32(scalar_weights) => {
            w.add("lite.node_proj.weight", &[100, 32], 0, 0.);
            for (i, weight) in scalar_weights.iter().enumerate() {
                let offset = projection + (96 + i) * 4;
                w.data[offset..offset + 4].copy_from_slice(&weight.to_le_bytes());
            }
            w.add("lite.unary_v", &[32], 0, 0.);
        }
        Projection::F16Cost => {
            w.add("lite.node_proj.weight", &[100, 32], 1, 0.);
            w.data[projection..].fill(0);
            // Only the final row projects word_cost, with weight 2^-8.
            let offset = projection + (31 * 100 + 96) * 2;
            w.data[offset..offset + 2].copy_from_slice(&0x1c00u16.to_le_bytes());
            w.add("lite.unary_v", &[32], 0, 0.125);
        }
    }
    w.add("lite.unary_scale", &[2], 0, 1.);
    w.add("lite.conn_scale", &[1], 0, 1.);
    w.add("lite.cost_scale", &[1], 0, 0.001);
    for name in ["trans_u", "trans_v"] {
        w.add(&format!("lite.{name}.weight"), &[96, 4], 8, 0.);
    }
    if arch == "kotoha-standard" {
        config = json!({"lite":config,"fwd":trunk,"rev":trunk,"fusion_width":8});
        w.trunk("fwd");
        w.trunk("rev");
        w.add("fusion.weights", &[8], 0, 1f32.exp_m1().ln());
    }
    let mut buf = b"GGUF".to_vec();
    buf.extend(3u32.to_le_bytes());
    buf.extend(w.count.to_le_bytes());
    buf.extend(3u64.to_le_bytes());
    for (key, value) in [
        ("general.architecture", arch),
        ("kotoha.config", &config.to_string()),
    ] {
        string(&mut buf, key);
        buf.extend(8u32.to_le_bytes());
        string(&mut buf, value);
    }
    string(&mut buf, "tokenizer.ggml.tokens");
    buf.extend(9u32.to_le_bytes());
    buf.extend(8u32.to_le_bytes());
    buf.extend((VOCAB as u64).to_le_bytes());
    for t in ["[BOS]", "[SEP]", "[EOS]", "[PAD]", "[UNK]"] {
        string(&mut buf, t)
    }
    for domain in [
        "generic", "code", "mail", "chat", "browser", "search", "terminal", "doc",
    ] {
        string(&mut buf, &format!("[APP:{domain}]"))
    }
    for i in 0..256 {
        string(&mut buf, &format!("<byte{i}>"))
    }
    for ch in ["ア", "甲", "丙"] {
        string(&mut buf, ch)
    }
    buf.extend(w.headers);
    buf.resize(buf.len().next_multiple_of(32), 0);
    buf.extend(w.data);
    let path = std::env::temp_dir().join(format!(
        "kotoha-{arch}-{}-{:?}.gguf",
        std::process::id(),
        std::thread::current().id()
    ));
    fs::write(&path, buf).unwrap();
    Fixture(path)
}

fn dag() -> LatticeDag {
    let nodes = [
        ("", 0, 0, 0),
        ("甲", 0, 1, 100),
        ("丙", 0, 2, 1100),
        ("乙", 1, 2, 200),
        ("", 2, 2, 0),
    ]
    .into_iter()
    .enumerate()
    .map(|(id, (surface, start, end, word_cost))| LatticeDagNode {
        id,
        start_char: start,
        end_char: end,
        start_byte: start * 3,
        end_byte: end * 3,
        surface: surface.into(),
        lid: 1,
        rid: 2,
        word_cost,
        prefix_cost: 0,
        suffix_cost: 0,
        is_unknown: false,
    })
    .collect();
    let edges = [(0, 1, 0), (0, 2, 0), (1, 3, 300), (2, 4, 0), (3, 4, 0)]
        .into_iter()
        .map(|(src, dst, conn_cost)| LatticeDagEdge {
            src,
            dst,
            conn_cost,
        })
        .collect();
    LatticeDag {
        reading: "あい".into(),
        char_count: 2,
        bos_id: 0,
        eos_id: 4,
        nodes,
        edges,
    }
}

#[test]
fn hash_matches_python() {
    for (text, buckets, expected) in [
        ("漢字", 262139, [69118, 15651]),
        ("hello", 262139, [28799, 44706]),
        ("", 262139, [27596, 136372]),
        ("漢字", 97, [58, 73]),
    ] {
        let mut hashes = [0; 2];
        unsafe { kotoha_nn_hash(text.into(), buckets, hashes.as_mut_ptr()) };
        assert_eq!(hashes, expected);
    }
}

#[test]
fn lite_scalar_features_match_pytorch_unary() {
    let file = fixture_with_projection("kotoha-lite", Projection::F32([0.002, 0.5, 4., 1.5]));
    let mut model = KotohaNativeEngine::open(&file.0, 1, 0).unwrap();
    let mut lattice = dag();
    lattice.nodes[1].prefix_cost = 50;
    lattice.nodes[1].is_unknown = true;
    lattice.nodes[2].surface = "abc".into();
    lattice.nodes[2].suffix_cost = 80;
    // Only one projection row contributes to dot(z_span, silu(proj)) / sqrt(32).
    // Each span embedding element is the f16 constant 0x3000 (0.125).
    let z = 0.125 / (0.125_f64.powi(2) + 1e-5).sqrt();
    let unary = |cost: f64, unknown: f64, span: f64, ascii: f64| {
        let x = 0.002 * cost + 0.5 * unknown + 4. * (span / 16.) + 1.5 * ascii;
        z * (x / (1. + (-x).exp())) / 32_f64.sqrt() - 0.001 * cost
    };
    let result = model.convert(&lattice, "", "generic", 2).unwrap();
    assert_eq!(result.candidates.len(), 2);
    for candidate in result.candidates {
        let expected = match candidate.node_ids.as_slice() {
            [1, 3] => unary(150., 1., 1., 0.) + unary(200., 0., 1., 0.) - 0.3,
            [2] => unary(1180., 0., 2., 1.),
            path => panic!("unexpected path {path:?}"),
        };
        assert!(
            (candidate.crf_score - expected).abs() < 1e-3,
            "{candidate:?} vs {expected}"
        );
    }
}

#[test]
fn large_word_cost_matches_cpu_with_f16_projection() {
    let file = fixture_with_projection("kotoha-lite", Projection::F16Cost);
    let mut lattice = dag();
    // Batch enough spans to exercise Vulkan matrix kernels instead of matvec.
    let mut eos = lattice.nodes.pop().unwrap();
    let template = lattice.nodes[2].clone();
    lattice.nodes.truncate(1);
    lattice.edges.clear();
    lattice.eos_id = 129;
    eos.id = lattice.eos_id;
    for id in 1..lattice.eos_id {
        let mut node = template.clone();
        node.id = id;
        node.surface = format!("候補{id}");
        lattice.nodes.push(node);
        lattice.edges.push(LatticeDagEdge {
            src: 0,
            dst: id,
            conn_cost: 0,
        });
        lattice.edges.push(LatticeDagEdge {
            src: id,
            dst: lattice.eos_id,
            conn_cost: 0,
        });
    }
    lattice.nodes.push(eos);
    lattice.edges.sort_by_key(|e| e.dst);
    lattice.nodes[2].word_cost = 100_000;
    lattice.nodes[2].is_unknown = true;
    let score = |ngl| {
        let mut model = KotohaNativeEngine::open(&file.0, 1, ngl).unwrap();
        let result = model.convert(&lattice, "", "generic", 2).unwrap();
        assert_eq!(result.candidates[0].node_ids, [2]);
        result.candidates[0].crf_score
    };
    let cpu = score(0);
    let best = score(99);
    let z = 0.125 / (0.125_f64.powi(2) + 1e-5).sqrt();
    let silu = |x: f64| x / (1. + (-x).exp());
    let node = silu(100_000. / 256.);
    let expected = z * node / 32_f64.sqrt() + 0.125 * (31. * silu(z) + silu(z + node)) - 100.;
    assert!((cpu - expected).abs() < 1e-2, "{cpu} vs {expected}");
    assert!((best - cpu).abs() < 1e-2, "{best} vs {cpu}");
}

#[test]
fn katakana_composition_preserves_lattice_boundaries() {
    let file = fixture("kotoha-lite");
    let mut model = KotohaNativeEngine::open(&file.0, 1, 0).unwrap();
    let mut lattice = dag();
    lattice.reading = "か\u{3099}".into();
    assert_eq!(hira_to_kata(&lattice.reading), "ガ");
    assert_eq!(
        model.convert(&lattice, "", "", 2).unwrap().candidates.len(),
        2
    );
}

#[test]
fn truncated_tensor_is_rejected_before_allocation() {
    let file = fixture("kotoha-lite");
    let len = fs::metadata(&file.0).unwrap().len();
    fs::OpenOptions::new()
        .write(true)
        .open(&file.0)
        .unwrap()
        .set_len(len - 64)
        .unwrap();
    assert!(matches!(
        KotohaNativeEngine::open(&file.0, 1, 0),
        Err(NeuralError::Native(message)) if message == "GGUF tensor exceeds file size"
    ));
}

#[test]
fn lite_viterbi_marginals_and_pruning() {
    let file = fixture("kotoha-lite");
    assert_eq!(detect_arch(&file.0).unwrap(), Architecture::Lite);
    let mut model = KotohaNativeEngine::open(&file.0, 2, 0).unwrap();
    let mut dag = dag();
    let result = model.convert(&dag, "前", "mail", 32).unwrap();
    assert_eq!(result.candidates.len(), 2);
    let best = &result.candidates[0];
    assert_eq!(best.node_ids, [1, 3]);
    assert!((best.score + 0.6).abs() < 1e-5);
    let p = 1. / (1. + (-0.5_f32 / 1.25).exp());
    assert!((result.node_marginals[1] - p).abs() < 1e-5);
    assert!((result.edge_marginals[2] - p).abs() < 1e-5);
    assert!((result.node_marginals[2] + p - 1.).abs() < 1e-5);
    dag.nodes[2].word_cost = 15000;
    assert_eq!(model.convert(&dag, "", "", 32).unwrap().candidates.len(), 1);
    dag.edges[2].src = usize::MAX;
    assert!(model.convert(&dag, "", "", 32).is_err());
}

#[test]
fn standard_reranks_using_byte_fallback_eos_and_character_length() {
    let file = fixture("kotoha-standard");
    assert_eq!(detect_arch(&file.0).unwrap(), Architecture::Standard);
    let AnyNeuralEngine::Kotoha(mut engine) =
        AnyNeuralEngine::open(LlamaEngineConfig::new(&file.0)).unwrap()
    else {
        panic!()
    };
    // A uniform LM charges one log(vocab) per label, including EOS.
    // 甲乙 has 1+3+1 labels divided by 2 chars, 丙 has 1+1 divided by 1.
    let result = engine.convert(&dag(), "文脈", "doc", 32).unwrap();
    assert_eq!(result.candidates.len(), 2);
    for (candidate, (text, crf, labels)) in result
        .candidates
        .iter()
        .zip([("丙", -1.1, 4.), ("甲乙", -0.6, 5.)])
    {
        assert_eq!(candidate.surface, text);
        assert!((candidate.crf_score - crf).abs() < 1e-5);
        assert!((candidate.score - (crf - labels * (VOCAB as f64).ln())).abs() < 1e-4);
    }
    assert_eq!(
        engine.convert(&dag(), "", "", 1).unwrap().candidates[0].surface,
        "丙"
    );
}

#[test]
fn llama_dispatch_and_invalid_model() {
    let file = fixture("qwen2");
    assert_eq!(detect_arch(&file.0).unwrap(), Architecture::Llama);
    assert!(KotohaNativeEngine::open(&file.0, 1, 0).is_err());
    fs::write(&file.0, b"GGUF").unwrap();
    assert!(detect_arch(&file.0).is_err());
}

#[test]
fn standard_preserves_distinct_surfaces_across_duplicate_paths() {
    let mut lattice = dag();
    let mut token = lattice.nodes[2].clone();
    token.word_cost = 100;
    let mut end = lattice.nodes[4].clone();
    end.id = 42;
    lattice.nodes.truncate(1);
    lattice.edges.clear();
    for id in 1..42 {
        token.id = id;
        if id == 41 {
            token.surface = "甲".into();
            token.word_cost = 200;
        }
        lattice.nodes.push(token.clone());
        lattice.edges.push(LatticeDagEdge {
            src: 0,
            dst: id,
            conn_cost: 0,
        });
    }
    lattice.eos_id = end.id;
    lattice.nodes.push(end);
    for src in 1..42 {
        lattice.edges.push(LatticeDagEdge {
            src,
            dst: 42,
            conn_cost: 0,
        });
    }
    let file = fixture("kotoha-standard");
    let mut model = KotohaNativeEngine::open(&file.0, 1, 0).unwrap();
    let result = model.convert(&lattice, "", "generic", 32).unwrap();
    assert_eq!(result.candidates.len(), 2);
    assert_eq!(result.candidates[1].surface, "甲");
}
