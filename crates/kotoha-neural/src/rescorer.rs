use std::collections::HashMap;
use std::time::{Duration, Instant};

use kotoha_core::{ConvertOptions, Lattice, LatticePath, Lexicon};

use crate::engine::{LlamaEngine, Result};
use crate::prompt::{PromptFormat, PromptInput};

#[derive(Debug, Clone)]
pub struct RescoredCandidate {
    pub surface: String,
    pub lattice_cost: i64,
    /// Log-probability of the candidate tokens plus EOS.
    ///
    /// When [`RescoreResult::shared_prefix_tokens`] is nonzero, the shared
    /// prefix was scored once without an EOS term and added back to each suffix
    /// score. This is the exact chain-rule decomposition of the uncached score:
    /// suffix scoring still includes EOS after the complete candidate.
    pub neural_logprob: f32,
    pub score: f32,
}

#[derive(Debug, Clone)]
pub struct RescoreResult {
    pub candidates: Vec<RescoredCandidate>,
    pub latency: Duration,
    /// Number of tokens factored out as a common prefix across all candidates.
    pub shared_prefix_tokens: usize,
}

pub struct LatticeRescorer<'a> {
    pub engine: &'a mut LlamaEngine,
    pub lexicon: &'a dyn Lexicon,
    pub prompt_format: PromptFormat,
    /// Multiplies lattice_cost / 1000 and is subtracted from the neural logprob.
    /// Zero selects purely by neural probability.
    pub lattice_weight: f32,
}

impl<'a> LatticeRescorer<'a> {
    pub fn new(
        engine: &'a mut LlamaEngine,
        lexicon: &'a dyn Lexicon,
        prompt_format: PromptFormat,
    ) -> Self {
        Self {
            engine,
            lexicon,
            prompt_format,
            lattice_weight: 0.0,
        }
    }

    pub fn with_lattice_weight(mut self, lattice_weight: f32) -> Self {
        self.lattice_weight = lattice_weight;
        self
    }

    pub fn rescore(&mut self, reading: &str, context: &str, top_k: usize) -> Result<RescoreResult> {
        self.rescore_with_metadata(
            PromptInput::new(reading, context),
            self.prompt_format,
            top_k,
            &ConvertOptions::default(),
        )
    }

    pub fn rescore_with_metadata(
        &mut self,
        input: PromptInput<'_>,
        format: PromptFormat,
        top_k: usize,
        options: &ConvertOptions<'_>,
    ) -> Result<RescoreResult> {
        let started = Instant::now();
        let prompt_tokens = self.engine.tokenize_prompt(input, format)?;
        let paths =
            Lattice::new().convert_nbest(self.lexicon, input.reading, top_k, options.clone());
        self.rescore_paths_with_prompt(&prompt_tokens, &paths, started)
    }

    /// Scores already-built lattice paths using an already-tokenized prompt.
    ///
    /// All candidates share `prompt_tokens` as their left context. If the
    /// candidate tokenizations also share a prefix, that prefix is moved into
    /// the scoring prompt so the engine evaluates it once per query instead of
    /// once per candidate. The prefix is scored separately *without* EOS and
    /// added back; using the ordinary EOS-inclusive scorer for the prefix would
    /// incorrectly add the probability of ending after the prefix.
    pub(crate) fn rescore_paths_with_prompt(
        &mut self,
        prompt_tokens: &[i32],
        paths: &[LatticePath],
        started: Instant,
    ) -> Result<RescoreResult> {
        let mut best_cost_by_surface: HashMap<String, usize> = HashMap::new();
        let mut unique_surfaces: Vec<(String, i64)> = Vec::new();
        for path in paths {
            match best_cost_by_surface.get(&path.surface) {
                Some(&index) => {
                    unique_surfaces[index].1 = unique_surfaces[index].1.min(path.total_cost);
                }
                None => {
                    best_cost_by_surface.insert(path.surface.clone(), unique_surfaces.len());
                    unique_surfaces.push((path.surface.clone(), path.total_cost));
                }
            }
        }

        let mut tokenized = Vec::with_capacity(unique_surfaces.len());
        for (surface, lattice_cost) in unique_surfaces {
            let tokens = self.engine.tokenize_with_options(&surface, false, true)?;
            tokenized.push((surface, lattice_cost, tokens));
        }
        let token_slices = tokenized
            .iter()
            .map(|(_, _, tokens)| tokens.as_slice())
            .collect::<Vec<_>>();
        let lcp_len = compute_lcp_prefix(&token_slices);

        let shared_prefix_logprob = if lcp_len > 0 {
            self.engine
                .score_candidate_no_eos(prompt_tokens, &tokenized[0].2[..lcp_len])?
        } else {
            0.0
        };
        let mut scoring_prompt = prompt_tokens.to_vec();
        if lcp_len > 0 {
            scoring_prompt.extend_from_slice(&tokenized[0].2[..lcp_len]);
        }

        let mut candidates = Vec::with_capacity(tokenized.len());
        for (surface, lattice_cost, candidate_tokens) in tokenized {
            let suffix_logprob = self
                .engine
                .score_candidate(&scoring_prompt, &candidate_tokens[lcp_len..])?;
            let neural_logprob = shared_prefix_logprob + suffix_logprob;
            let score = neural_logprob - self.lattice_weight * (lattice_cost as f32 / 1000.0);
            candidates.push(RescoredCandidate {
                surface,
                lattice_cost,
                neural_logprob,
                score,
            });
        }
        candidates.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.lattice_cost.cmp(&b.lattice_cost))
                .then_with(|| a.surface.cmp(&b.surface))
        });
        Ok(RescoreResult {
            candidates,
            latency: started.elapsed(),
            shared_prefix_tokens: lcp_len,
        })
    }
}

/// Returns the common token prefix length, clamped so every candidate keeps at
/// least one token in its scored suffix.
///
/// The clamp matters when one candidate is an exact prefix of another (or all
/// candidates are identical): leaving one token in place avoids relying on any
/// special empty-suffix behavior while still removing almost all duplicate work.
fn compute_lcp_prefix(candidates: &[&[i32]]) -> usize {
    if candidates.len() < 2 {
        return 0;
    }
    let min_len = candidates
        .iter()
        .map(|tokens| tokens.len())
        .min()
        .unwrap_or(0);
    if min_len <= 1 {
        return 0;
    }
    let first = candidates[0];
    let common = (0..min_len)
        .position(|index| {
            candidates[1..]
                .iter()
                .any(|tokens| tokens[index] != first[index])
        })
        .unwrap_or(min_len);
    common.min(min_len - 1)
}

#[cfg(test)]
mod tests {
    use super::compute_lcp_prefix;

    #[test]
    fn blend_formula_is_neural_minus_scaled_lattice_cost() {
        let neural_logprob = -2.0_f32;
        let lattice_cost = 1500_i64;
        let lattice_weight = 0.5_f32;
        let score = neural_logprob - lattice_weight * (lattice_cost as f32 / 1000.0);
        assert_eq!(score, -2.75);
    }

    #[test]
    fn lcp_prefix_is_zero_for_zero_or_one_candidate() {
        assert_eq!(compute_lcp_prefix(&[]), 0);
        assert_eq!(compute_lcp_prefix(&[&[1, 2, 3]]), 0);
    }

    #[test]
    fn lcp_prefix_uses_identical_prefix_but_leaves_one_suffix_token() {
        assert_eq!(compute_lcp_prefix(&[&[1, 2, 3, 9], &[1, 2, 3, 8]]), 3);
        assert_eq!(compute_lcp_prefix(&[&[1, 2, 3], &[1, 2, 3]]), 2);
    }

    #[test]
    fn lcp_prefix_handles_candidate_that_is_prefix_of_another() {
        assert_eq!(compute_lcp_prefix(&[&[1, 2], &[1, 2, 3, 4]]), 1);
        assert_eq!(compute_lcp_prefix(&[&[1, 2, 3, 4], &[1, 2]]), 1);
    }

    #[test]
    fn lcp_prefix_is_zero_for_empty_or_single_token_candidates() {
        assert_eq!(compute_lcp_prefix(&[&[], &[1, 2]]), 0);
        assert_eq!(compute_lcp_prefix(&[&[1], &[1, 2, 3]]), 0);
    }

    #[test]
    fn lcp_prefix_is_zero_for_disjoint_candidates() {
        assert_eq!(compute_lcp_prefix(&[&[1, 2, 3], &[4, 2, 3]]), 0);
        assert_eq!(compute_lcp_prefix(&[&[1, 2], &[1, 3], &[1, 4]]), 1);
    }
}
