use std::cell::OnceCell;
use std::collections::VecDeque;
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::ffi;
use crate::prompt::{PromptFormat, PromptInput};

#[derive(Debug, thiserror::Error)]
pub enum NeuralError {
    #[error("Kotoha native engine: {0}")]
    Native(String),
    #[error("model path is not valid Unicode: {0}")]
    InvalidPath(PathBuf),
    #[error("model path contains an interior NUL byte: {0}")]
    NulPath(PathBuf),
    #[error("failed to open llama model: {0}")]
    OpenModel(PathBuf),
    #[error("input is too long for the llama token API")]
    InputTooLong,
    #[error("llama tokenization failed")]
    TokenizationFailed,
    #[error("llama shim error {0}")]
    Shim(i32),
    #[error("llama vocab query failed")]
    VocabQueryFailed,
}

pub type Result<T> = std::result::Result<T, NeuralError>;

#[derive(Debug, Clone)]
pub struct LlamaEngineConfig {
    pub model_path: PathBuf,
    pub n_ctx: i32,
    pub n_gpu_layers: i32,
    pub n_threads: i32,
    pub add_special: bool,
    pub parse_special: bool,
}

impl LlamaEngineConfig {
    pub fn new(model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_path: model_path.into(),
            n_ctx: 2048,
            n_gpu_layers: 0,
            n_threads: 4,
            add_special: false,
            parse_special: true,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VerifyDraftResult {
    pub matched_all: bool,
    pub mismatch_idx: i32,
    pub correction_token: i32,
    pub eos_after_draft: bool,
    pub sum_logprob: f32,
    pub evaluated_tokens: i32,
    pub cached_prefix_tokens: i32,
}

pub struct LlamaEngine {
    handle: *mut std::ffi::c_void,
    config: LlamaEngineConfig,
    stop_tokens: [OnceCell<Arc<[i32]>>; 3],
    conversion_cache: ConversionCache,
}

const CONVERSION_CACHE_CAPACITY: usize = 512;

struct CachedConversion {
    format: PromptFormat,
    app_domain: String,
    rag: String,
    context: String,
    reading: String,
    surface: String,
}

#[derive(Default)]
struct ConversionCache {
    entries: VecDeque<CachedConversion>,
    limits: Option<(usize, usize)>,
}

impl ConversionCache {
    fn get(&mut self, input: PromptInput<'_>, format: PromptFormat) -> Option<String> {
        let index = self.entries.iter().position(|entry| {
            entry.format == format
                && entry.reading == input.reading
                && entry.context == input.context
                && entry.app_domain == input.app_domain
                && entry.rag == input.rag
        })?;
        let entry = self.entries.remove(index)?;
        let surface = entry.surface.clone();
        self.entries.push_front(entry);
        Some(surface)
    }

    fn insert(&mut self, input: PromptInput<'_>, format: PromptFormat, surface: &str) {
        if self.entries.len() == CONVERSION_CACHE_CAPACITY {
            self.entries.pop_back();
        }
        self.entries.push_front(CachedConversion {
            format,
            app_domain: input.app_domain.to_owned(),
            rag: input.rag.to_owned(),
            context: input.context.to_owned(),
            reading: input.reading.to_owned(),
            surface: surface.to_owned(),
        });
    }
}

unsafe impl Send for LlamaEngine {}

impl LlamaEngine {
    pub fn new(config: LlamaEngineConfig) -> Result<Self> {
        let path = config.model_path.clone();
        let path_str = path
            .to_str()
            .ok_or_else(|| NeuralError::InvalidPath(path.clone()))?;
        let c_path = CString::new(path_str).map_err(|_| NeuralError::NulPath(path.clone()))?;
        unsafe {
            ffi::kotoha_llama_init_backend();
        }
        let handle = unsafe {
            ffi::kotoha_llama_open(
                c_path.as_ptr(),
                config.n_ctx,
                config.n_gpu_layers,
                config.n_threads,
            )
        };
        if handle.is_null() {
            return Err(NeuralError::OpenModel(path));
        }
        Ok(Self {
            handle,
            config,
            stop_tokens: Default::default(),
            conversion_cache: ConversionCache::default(),
        })
    }

    pub fn from_model_path(path: impl AsRef<Path>) -> Result<Self> {
        Self::new(LlamaEngineConfig::new(path.as_ref().to_path_buf()))
    }

    pub fn config(&self) -> &LlamaEngineConfig {
        &self.config
    }

    /// Clears cached surfaces, for example after replacing or editing the lexicon.
    pub fn clear_conversion_cache(&mut self) {
        self.conversion_cache.entries.clear();
    }

    pub(crate) fn cached_conversion(
        &mut self,
        input: PromptInput<'_>,
        format: PromptFormat,
        max_rounds: usize,
        max_context_chars: usize,
    ) -> Option<String> {
        let limits = Some((max_rounds, max_context_chars));
        if self.conversion_cache.limits != limits {
            self.clear_conversion_cache();
            self.conversion_cache.limits = limits;
        }
        self.conversion_cache.get(input, format)
    }

    pub(crate) fn cache_conversion(
        &mut self,
        input: PromptInput<'_>,
        format: PromptFormat,
        surface: &str,
    ) {
        self.conversion_cache.insert(input, format, surface);
    }

    pub fn eos_token(&self) -> i32 {
        unsafe { ffi::kotoha_llama_eos_token(self.handle) }
    }

    pub fn vocab_size(&self) -> Result<i32> {
        let n = unsafe { ffi::kotoha_llama_vocab_size(self.handle) };
        if n <= 0 {
            Err(NeuralError::VocabQueryFailed)
        } else {
            Ok(n)
        }
    }

    /// Number of successful prompt-prefix snapshot restores since the engine opened.
    pub fn prompt_snapshot_hits(&self) -> u64 {
        unsafe { ffi::kotoha_llama_prompt_snapshot_hits(self.handle) }
    }

    pub fn tokenize(&self, text: &str) -> Result<Vec<i32>> {
        self.tokenize_with_options(text, self.config.add_special, self.config.parse_special)
    }

    pub fn tokenize_prompt(
        &self,
        input: PromptInput<'_>,
        format: PromptFormat,
    ) -> Result<Vec<i32>> {
        self.tokenize_with_options(
            &format.render(input),
            format.adds_bos(),
            self.config.parse_special,
        )
    }

    pub fn tokenize_with_options(
        &self,
        text: &str,
        add_special: bool,
        parse_special: bool,
    ) -> Result<Vec<i32>> {
        let text_len = i32::try_from(text.len()).map_err(|_| NeuralError::InputTooLong)?;
        let mut capacity = (text.len().max(8) + 8).min(i32::MAX as usize);
        loop {
            let mut out = vec![0_i32; capacity];
            let n = unsafe {
                ffi::kotoha_llama_tokenize(
                    self.handle,
                    text.as_ptr().cast(),
                    text_len,
                    add_special,
                    parse_special,
                    out.as_mut_ptr(),
                    i32::try_from(out.len()).map_err(|_| NeuralError::InputTooLong)?,
                )
            };
            if n >= 0 {
                out.truncate(n as usize);
                return Ok(out);
            }
            if n == i32::MIN {
                return Err(NeuralError::TokenizationFailed);
            }
            let needed = n.checked_neg().ok_or(NeuralError::TokenizationFailed)? as usize;
            capacity = needed.saturating_add(8);
        }
    }

    pub fn detokenize(&self, tokens: &[i32]) -> Result<String> {
        let mut capacity = tokens.len().saturating_mul(8).max(32);
        loop {
            let mut out = vec![0_u8; capacity];
            let n = unsafe {
                ffi::kotoha_llama_detokenize(
                    self.handle,
                    tokens.as_ptr(),
                    i32::try_from(tokens.len()).map_err(|_| NeuralError::InputTooLong)?,
                    out.as_mut_ptr().cast(),
                    i32::try_from(out.len()).map_err(|_| NeuralError::InputTooLong)?,
                )
            };
            if n >= 0 {
                out.truncate(n as usize);
                return Ok(String::from_utf8_lossy(&out).into_owned());
            }
            if n == i32::MIN {
                return Err(NeuralError::TokenizationFailed);
            }
            capacity = (n.checked_neg().ok_or(NeuralError::TokenizationFailed)? as usize)
                .saturating_add(8);
        }
    }

    pub fn token_piece(&self, token: i32) -> Result<String> {
        let mut capacity = 64_usize;
        loop {
            let mut out = vec![0_u8; capacity];
            let n = unsafe {
                ffi::kotoha_llama_token_piece(
                    self.handle,
                    token,
                    out.as_mut_ptr().cast(),
                    i32::try_from(out.len()).map_err(|_| NeuralError::InputTooLong)?,
                )
            };
            if n >= 0 {
                out.truncate(n as usize);
                return Ok(String::from_utf8_lossy(&out).into_owned());
            }
            if n == i32::MIN {
                return Err(NeuralError::TokenizationFailed);
            }
            capacity = (n.checked_neg().ok_or(NeuralError::TokenizationFailed)? as usize)
                .saturating_add(8);
        }
    }

    pub fn stop_tokens_for_strings(&self, stop_strings: &[&str]) -> Result<Vec<i32>> {
        let mut out = Vec::new();
        for stop in stop_strings {
            for token in self.tokenize_with_options(stop, false, true)? {
                if !out.contains(&token) {
                    out.push(token);
                }
            }
        }
        let eos = self.eos_token();
        if eos >= 0 && !out.contains(&eos) {
            out.push(eos);
        }
        Ok(out)
    }

    pub(crate) fn stop_tokens_for_prompt(&self, format: PromptFormat) -> Result<Arc<[i32]>> {
        let index = match format {
            PromptFormat::ZenzV3 => 0,
            PromptFormat::KotohaZenz => 1,
            PromptFormat::KotohaV1 => 2,
        };
        let cache = &self.stop_tokens[index];
        if let Some(tokens) = cache.get() {
            return Ok(Arc::clone(tokens));
        }
        let tokens: Arc<[i32]> = self.tokenize_prompt_stops(format)?.into();
        let _ = cache.set(Arc::clone(&tokens));
        Ok(tokens)
    }

    fn tokenize_prompt_stops(&self, format: PromptFormat) -> Result<Vec<i32>> {
        if format == PromptFormat::ZenzV3 {
            return self.stop_tokens_for_strings(format.stop_strings());
        }

        // Markers like <app: can span several tokens. Stopping on just one
        // constituent token would also terminate valid text containing it.
        let mut tokens = Vec::new();
        for stop in format.stop_strings() {
            if let [token] = self.tokenize_with_options(stop, false, true)?.as_slice()
                && !tokens.contains(token)
            {
                tokens.push(*token);
            }
        }
        let eos = self.eos_token();
        if eos >= 0 && !tokens.contains(&eos) {
            tokens.push(eos);
        }
        Ok(tokens)
    }

    pub fn verify_draft(
        &mut self,
        prompt_tokens: &[i32],
        draft_tokens: &[i32],
        stop_tokens: &[i32],
    ) -> Result<VerifyDraftResult> {
        let mut raw = ffi::KotohaLlamaVerifyResultRaw::default();
        let rc = unsafe {
            ffi::kotoha_llama_verify_draft(
                self.handle,
                prompt_tokens.as_ptr(),
                checked_len(prompt_tokens)?,
                draft_tokens.as_ptr(),
                checked_len(draft_tokens)?,
                stop_tokens.as_ptr(),
                checked_len(stop_tokens)?,
                &mut raw,
            )
        };
        check_rc(rc)?;
        Ok(VerifyDraftResult {
            matched_all: raw.matched_all != 0,
            mismatch_idx: raw.mismatch_idx,
            correction_token: raw.correction_token,
            eos_after_draft: raw.eos_after_draft != 0,
            sum_logprob: raw.sum_logprob,
            evaluated_tokens: raw.evaluated_tokens,
            cached_prefix_tokens: raw.cached_prefix_tokens,
        })
    }

    pub fn score_candidate(
        &mut self,
        prompt_tokens: &[i32],
        candidate_tokens: &[i32],
    ) -> Result<f32> {
        self.score_candidate_impl(prompt_tokens, candidate_tokens, true)
    }

    pub(crate) fn score_candidate_with_alternatives(
        &mut self,
        prompt: &[i32],
        candidate: &[i32],
    ) -> Result<(f32, Vec<ffi::TokenAlternative>)> {
        let mut score = 0.0;
        let mut alternatives = vec![ffi::TokenAlternative::default(); candidate.len()];
        let rc = unsafe {
            ffi::kotoha_llama_score_candidate_with_alternatives(
                self.handle,
                prompt.as_ptr(),
                checked_len(prompt)?,
                candidate.as_ptr(),
                checked_len(candidate)?,
                &mut score,
                alternatives.as_mut_ptr(),
            )
        };
        check_rc(rc)?;
        Ok((score, alternatives))
    }

    /// Scores candidate tokens without appending the EOS log-probability.
    ///
    /// This is the exact prefix decomposition companion to [`Self::score_candidate`]:
    /// scoring a shared prefix without EOS lets a caller add it to suffix scores
    /// that still include the final EOS term.
    pub fn score_candidate_no_eos(
        &mut self,
        prompt_tokens: &[i32],
        candidate_tokens: &[i32],
    ) -> Result<f32> {
        self.score_candidate_impl(prompt_tokens, candidate_tokens, false)
    }

    fn score_candidate_impl(
        &mut self,
        prompt_tokens: &[i32],
        candidate_tokens: &[i32],
        include_eos: bool,
    ) -> Result<f32> {
        let mut score = 0.0_f32;
        let rc = unsafe {
            if include_eos {
                ffi::kotoha_llama_score_candidate(
                    self.handle,
                    prompt_tokens.as_ptr(),
                    checked_len(prompt_tokens)?,
                    candidate_tokens.as_ptr(),
                    checked_len(candidate_tokens)?,
                    &mut score,
                )
            } else {
                ffi::kotoha_llama_score_candidate_no_eos(
                    self.handle,
                    prompt_tokens.as_ptr(),
                    checked_len(prompt_tokens)?,
                    candidate_tokens.as_ptr(),
                    checked_len(candidate_tokens)?,
                    &mut score,
                )
            }
        };
        check_rc(rc)?;
        Ok(score)
    }

    pub fn generate_greedy(
        &mut self,
        prompt_tokens: &[i32],
        max_new_tokens: usize,
        stop_tokens: &[i32],
    ) -> Result<Vec<i32>> {
        let max_new_i32 = i32::try_from(max_new_tokens).map_err(|_| NeuralError::InputTooLong)?;
        let mut out = vec![0_i32; max_new_tokens];
        let mut out_len = 0_i32;
        let rc = unsafe {
            ffi::kotoha_llama_generate_greedy(
                self.handle,
                prompt_tokens.as_ptr(),
                checked_len(prompt_tokens)?,
                max_new_i32,
                stop_tokens.as_ptr(),
                checked_len(stop_tokens)?,
                out.as_mut_ptr(),
                &mut out_len,
            )
        };
        check_rc(rc)?;
        out.truncate(out_len as usize);
        Ok(out)
    }
}

impl Drop for LlamaEngine {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                ffi::kotoha_llama_close(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

fn checked_len(tokens: &[i32]) -> Result<i32> {
    i32::try_from(tokens.len()).map_err(|_| NeuralError::InputTooLong)
}

fn check_rc(rc: i32) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(NeuralError::Shim(rc))
    }
}

#[cfg(test)]
mod tests {
    use super::{CONVERSION_CACHE_CAPACITY, ConversionCache, PromptFormat, PromptInput};

    #[test]
    fn conversion_cache_keys_include_all_prompt_fields() {
        let mut cache = ConversionCache::default();
        let format = PromptFormat::KotohaV1;
        let input = PromptInput::new("はし", "食事").with_metadata("chat", "箸");
        cache.insert(input, format, "箸");
        for different_input in [
            PromptInput {
                reading: "はじ",
                ..input
            },
            PromptInput {
                context: "川",
                ..input
            },
            PromptInput {
                app_domain: "generic",
                ..input
            },
            PromptInput {
                rag: "橋", ..input
            },
        ] {
            assert!(cache.get(different_input, format).is_none());
        }
        assert!(cache.get(input, PromptFormat::KotohaZenz).is_none());
        assert_eq!(cache.get(input, format).as_deref(), Some("箸"));
    }

    #[test]
    fn conversion_cache_evicts_the_least_recently_used_surface() {
        let mut cache = ConversionCache::default();
        let format = PromptFormat::ZenzV3;
        for index in 0..CONVERSION_CACHE_CAPACITY {
            let reading = index.to_string();
            cache.insert(PromptInput::new(&reading, ""), format, &reading);
        }

        let oldest = PromptInput::new("0", "");
        assert_eq!(cache.get(oldest, format).as_deref(), Some("0"));
        cache.insert(PromptInput::new("new", ""), format, "new");
        assert_eq!(cache.entries.len(), CONVERSION_CACHE_CAPACITY);
        assert!(cache.get(PromptInput::new("1", ""), format).is_none());
        assert_eq!(cache.get(oldest, format).as_deref(), Some("0"));
    }

    fn adjusted_prefix_lcp(cached: &[i32], target: &[i32], n_prompt: usize) -> usize {
        let raw = cached
            .iter()
            .zip(target.iter())
            .take_while(|(a, b)| a == b)
            .count();
        if n_prompt > 0 {
            raw.min(n_prompt.saturating_sub(1))
        } else {
            0
        }
    }

    #[test]
    fn prefix_cache_steps_back_one_prompt_token_when_prompt_is_fully_cached() {
        let cached = [10, 11, 12, 13];
        let target = [10, 11, 20];
        assert_eq!(adjusted_prefix_lcp(&cached, &target, 2), 1);
    }

    #[test]
    fn prefix_cache_keeps_shorter_divergent_prefix() {
        let cached = [10, 99, 12];
        let target = [10, 11, 20, 21];
        assert_eq!(adjusted_prefix_lcp(&cached, &target, 2), 1);
    }

    #[test]
    fn prefix_cache_empty_or_empty_prompt_has_no_reuse() {
        assert_eq!(adjusted_prefix_lcp(&[], &[1, 2], 2), 0);
        assert_eq!(adjusted_prefix_lcp(&[1, 2], &[1, 2], 0), 0);
    }
}
