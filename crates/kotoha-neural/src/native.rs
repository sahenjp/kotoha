//! Native lattice scoring for the Kotoha GGUF architectures.
use crate::{LlamaEngine, LlamaEngineConfig, NeuralError, Result};
use kotoha_core::{LatticeDag, hira_to_kata};
use serde::Deserialize;
use std::{
    ffi::{CStr, CString, c_char, c_void},
    path::Path,
    ptr::NonNull,
};

#[repr(C)]
#[derive(Default, Deserialize)]
struct Trunk {
    vocab_size: i32,
    d_model: i32,
    n_layers: i32,
    n_heads: i32,
    d_ff: i32,
    rope_theta: f32,
    norm_eps: f32,
}

#[repr(C)]
#[derive(Deserialize)]
struct Config {
    #[serde(flatten)]
    lite: Trunk,
    #[serde(skip)]
    fwd: Trunk,
    #[serde(skip)]
    rev: Trunk,
    span_dim: i32,
    trans_rank: i32,
    surf_buckets: i32,
    surf_dim: i32,
    pos_buckets: i32,
    max_span_len: i32,
}

#[derive(Deserialize)]
struct Standard {
    lite: Config,
    fwd: Trunk,
    rev: Trunk,
    fusion_width: usize,
}

// Called synchronously by the GGUF loader with one NUL-terminated metadata
// string and writable space for a Config. No borrowed JSON escapes this call.
#[unsafe(no_mangle)]
unsafe extern "C" fn kotoha_parse_config(
    json: *const c_char,
    standard: i32,
    out: *mut Config,
) -> i32 {
    let bytes = unsafe { CStr::from_ptr(json) }.to_bytes();
    let config = if standard != 0 {
        let Ok(Standard {
            lite,
            fwd,
            rev,
            fusion_width: 8,
        }) = serde_json::from_slice(bytes)
        else {
            return -1;
        };
        Config { fwd, rev, ..lite }
    } else {
        let Ok(cfg) = serde_json::from_slice(bytes) else {
            return -1;
        };
        cfg
    };
    unsafe { out.write(config) };
    0
}

#[repr(C)]
struct Text {
    data: *const c_char,
    size: usize,
}

impl From<&str> for Text {
    fn from(s: &str) -> Self {
        Self {
            data: s.as_ptr().cast(),
            size: s.len(),
        }
    }
}

#[repr(C)]
struct Node {
    surface: Text,
    start: usize,
    end: usize,
    lid: i32,
    rid: i32,
    word_cost: f32,
    is_unknown: u8,
    is_ascii: u8,
}

#[repr(C)]
struct Edge {
    src: usize,
    dst: usize,
    cost: f32,
}

#[repr(C)]
struct Dag {
    reading: Text,
    context: Text,
    domain: Text,
    nodes: *const Node,
    n: usize,
    edges: *const Edge,
    m: usize,
}

#[repr(C)]
struct Output {
    node_marginals: *mut f32,
    edge_marginals: *mut f32,
    crf_scores: *mut f64,
    scores: *mut f64,
    paths: *mut usize,
}

unsafe extern "C" {
    fn kotoha_nn_detect_arch(path: *const c_char, buf: *mut c_char, len: i32) -> i32;
    fn kotoha_nn_open(path: *const c_char, threads: i32, gpu_layers: i32) -> *mut c_void;
    fn kotoha_nn_close(handle: *mut c_void);
    fn kotoha_nn_decode(handle: *mut c_void, dag: *const Dag, k: i32, out: Output) -> i32;
    fn kotoha_nn_error() -> *const c_char;
    #[cfg(test)]
    fn kotoha_nn_hash(surface: Text, buckets: i32, out: *mut i32);
}

fn native_error() -> NeuralError {
    // The native error buffer is thread-local and valid until the next call.
    NeuralError::Native(
        unsafe { CStr::from_ptr(kotoha_nn_error()) }
            .to_string_lossy()
            .into_owned(),
    )
}

fn path_string(path: &Path) -> Result<CString> {
    let s = path
        .to_str()
        .ok_or_else(|| NeuralError::InvalidPath(path.into()))?;
    CString::new(s).map_err(|_| NeuralError::NulPath(path.into()))
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Architecture {
    Lite,
    Standard,
    Llama,
}

pub fn detect_arch(path: impl AsRef<Path>) -> Result<Architecture> {
    let path = path_string(path.as_ref())?;
    let mut buffer = [0; 32];
    // Detection writes a NUL-terminated name within the supplied capacity.
    if unsafe { kotoha_nn_detect_arch(path.as_ptr(), buffer.as_mut_ptr(), buffer.len() as i32) } < 0
    {
        return Err(native_error());
    }
    match unsafe { CStr::from_ptr(buffer.as_ptr()) }.to_bytes() {
        b"kotoha-lite" => Ok(Architecture::Lite),
        b"kotoha-standard" => Ok(Architecture::Standard),
        _ => Ok(Architecture::Llama),
    }
}

pub enum AnyNeuralEngine {
    Kotoha(KotohaNativeEngine),
    Llama(Box<LlamaEngine>),
}

impl AnyNeuralEngine {
    pub fn open(config: LlamaEngineConfig) -> Result<Self> {
        match detect_arch(&config.model_path)? {
            Architecture::Llama => LlamaEngine::new(config).map(Box::new).map(Self::Llama),
            _ => KotohaNativeEngine::open(config.model_path, config.n_threads, config.n_gpu_layers)
                .map(Self::Kotoha),
        }
    }
}

pub struct KotohaNativeEngine(NonNull<c_void>);

#[derive(Debug, Clone)]
pub struct NativeCandidate {
    pub surface: String,
    pub node_ids: Vec<usize>,
    pub crf_score: f64,
    pub score: f64,
}

#[derive(Debug, Clone)]
pub struct NativeConversion {
    pub candidates: Vec<NativeCandidate>,
    /// Tempered Lite posteriors in input DAG order. Sentinel entries are zero.
    pub node_marginals: Vec<f32>,
    pub edge_marginals: Vec<f32>,
}

impl KotohaNativeEngine {
    /// Use zero GPU layers for CPU execution. Nonzero selects the best backend.
    pub fn open(path: impl AsRef<Path>, threads: i32, gpu_layers: i32) -> Result<Self> {
        let path = path_string(path.as_ref())?;
        // Ownership of a non-null model is transferred to this handle.
        NonNull::new(unsafe { kotoha_nn_open(path.as_ptr(), threads, gpu_layers) })
            .map(Self)
            .ok_or_else(native_error)
    }

    /// Decode up to 32 Lite paths, or rerank up to 24 unique surfaces with Standard.
    pub fn convert(
        &mut self,
        dag: &LatticeDag,
        context: &str,
        domain: &str,
        k: usize,
    ) -> Result<NativeConversion> {
        let n = dag.nodes.len();
        let m = dag.edges.len();
        if n < 2
            || dag.bos_id != 0
            || dag.eos_id != n - 1
            || dag.nodes[0].end_char != 0
            || dag.nodes[n - 1].start_char != dag.reading.chars().count()
            || dag.nodes.iter().enumerate().any(|(i, node)| node.id != i)
        {
            return Err(NeuralError::Native(
                "invalid lattice sentinels or IDs".into(),
            ));
        }
        // Composing a dakuten can otherwise invalidate the DAG's character offsets.
        let kata = hira_to_kata(&dag.reading);
        let reading = if kata.chars().count() == dag.reading.chars().count() {
            std::borrow::Cow::Owned(kata)
        } else {
            std::borrow::Cow::Borrowed(dag.reading.as_str())
        };
        let nodes: Vec<_> = dag
            .nodes
            .iter()
            .map(|node| Node {
                surface: node.surface.as_str().into(),
                start: node.start_char,
                end: node.end_char,
                lid: node.lid.into(),
                rid: node.rid.into(),
                word_cost: (node.word_cost + node.prefix_cost + node.suffix_cost) as f32,
                is_unknown: u8::from(node.is_unknown),
                is_ascii: u8::from(node.surface.is_ascii()),
            })
            .collect();
        let edges: Vec<_> = dag
            .edges
            .iter()
            .map(|e| Edge {
                src: e.src,
                dst: e.dst,
                cost: e.conn_cost.into(),
            })
            .collect();
        let input = Dag {
            reading: reading.as_ref().into(),
            context: context.into(),
            domain: domain.into(),
            nodes: nodes.as_ptr(),
            n,
            edges: edges.as_ptr(),
            m,
        };
        let k = k.clamp(1, 32);
        let mut node_marginals = vec![0.; n];
        let mut edge_marginals = vec![0.; m];
        let mut crf_scores = vec![0.; k];
        let mut scores = vec![0.; k];
        let mut paths = vec![0; n * k];
        let out = Output {
            node_marginals: node_marginals.as_mut_ptr(),
            edge_marginals: edge_marginals.as_mut_ptr(),
            crf_scores: crf_scores.as_mut_ptr(),
            scores: scores.as_mut_ptr(),
            paths: paths.as_mut_ptr(),
        };
        // All backing slices and strings outlive this synchronous call. &mut
        // self excludes concurrent use of the model's shared scratch buffer.
        let count = unsafe { kotoha_nn_decode(self.0.as_ptr(), &input, k as i32, out) };
        if count < 0 {
            return Err(native_error());
        }
        let mut candidates = Vec::new();
        for (i, path) in paths.chunks_exact(n).take(count as usize).enumerate() {
            let ids: Vec<_> = path.iter().copied().take_while(|&id| id != 0).collect();
            let mut surface = String::new();
            for &id in &ids {
                let node = dag
                    .nodes
                    .get(id)
                    .ok_or_else(|| NeuralError::Native("invalid path ID".into()))?;
                surface.push_str(&node.surface);
            }
            candidates.push(NativeCandidate {
                surface,
                node_ids: ids,
                crf_score: crf_scores[i],
                score: scores[i],
            });
        }
        Ok(NativeConversion {
            candidates,
            node_marginals,
            edge_marginals,
        })
    }
}

impl Drop for KotohaNativeEngine {
    fn drop(&mut self) {
        // Exactly one owner, created by kotoha_nn_open.
        unsafe { kotoha_nn_close(self.0.as_ptr()) }
    }
}

#[cfg(test)]
mod tests;
