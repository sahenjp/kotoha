use std::collections::HashMap;
use std::time::{Duration, Instant};

use kotoha_core::{ConvertOptions, Lattice, Lexicon};

use crate::engine::{LlamaEngine, Result};
use crate::prompt::{PromptFormat, PromptInput};

#[derive(Debug, Clone)]
pub struct RescoredCandidate {
    pub surface: String,
    pub lattice_cost: i64,
    pub neural_logprob: f32,
    pub score: f32,
}

#[derive(Debug, Clone)]
pub struct RescoreResult {
    pub candidates: Vec<RescoredCandidate>,
    pub latency: Duration,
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

        let mut best_cost_by_surface: HashMap<String, i64> = HashMap::new();
        for path in paths {
            best_cost_by_surface
                .entry(path.surface)
                .and_modify(|cost| *cost = (*cost).min(path.total_cost))
                .or_insert(path.total_cost);
        }

        let mut candidates = Vec::with_capacity(best_cost_by_surface.len());
        for (surface, lattice_cost) in best_cost_by_surface {
            let candidate_tokens = self.engine.tokenize_with_options(&surface, false, true)?;
            let neural_logprob = self
                .engine
                .score_candidate(&prompt_tokens, &candidate_tokens)?;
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
        })
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn blend_formula_is_neural_minus_scaled_lattice_cost() {
        let neural_logprob = -2.0_f32;
        let lattice_cost = 1500_i64;
        let lattice_weight = 0.5_f32;
        let score = neural_logprob - lattice_weight * (lattice_cost as f32 / 1000.0);
        assert_eq!(score, -2.75);
    }
}
