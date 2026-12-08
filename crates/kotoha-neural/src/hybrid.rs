use std::time::{Duration, Instant};

use kotoha_core::{ConvertOptions, Lattice, Lexicon};

use crate::engine::{LlamaEngine, Result, VerifyDraftResult};
use crate::prompt::{PromptFormat, PromptInput};
use crate::rescorer::{LatticeRescorer, RescoreResult};

/// Result of the one-pass hybrid conversion pipeline.
#[derive(Debug, Clone)]
pub struct HybridConversion {
    pub surface: String,
    /// True when one neural verification pass proved that the lattice top-1 is
    /// also the neural greedy completion and that decoding stops immediately after it.
    pub fast_path: bool,
    pub verified: Option<VerifyDraftResult>,
    pub rescored: Option<RescoreResult>,
    pub latency: Duration,
}

/// Hybrid converter: verify Mozc's top-1 in one pass, and only rescore the
/// lattice when the neural model disagrees or would continue past the draft.
///
/// Note on the fast path: the one-pass agreement shortcut is a speed-first
/// heuristic. It is strictly equivalent to running the full `rescore` pipeline
/// only when `lattice_weight == 0.0` and the neural argmax continuation after
/// the draft is exactly the EOS/stop token; lattice-cost tie-breaking and any
/// nonzero lattice weight can reorder candidates in ways a single greedy
/// verification pass cannot observe.
pub struct HybridConverter<'a> {
    pub engine: &'a mut LlamaEngine,
    pub lexicon: &'a dyn Lexicon,
    pub prompt_format: PromptFormat,
    /// Multiplies lattice_cost / 1000 and is subtracted from the neural logprob
    /// on the ambiguous rescoring path.
    pub lattice_weight: f32,
}

impl<'a> HybridConverter<'a> {
    pub fn new(
        engine: &'a mut LlamaEngine,
        lexicon: &'a dyn Lexicon,
        prompt_format: PromptFormat,
    ) -> Self {
        Self {
            engine,
            lexicon,
            prompt_format,
            lattice_weight: 0.35,
        }
    }

    pub fn with_lattice_weight(mut self, lattice_weight: f32) -> Self {
        self.lattice_weight = lattice_weight;
        self
    }

    pub fn convert(
        &mut self,
        reading: &str,
        context: &str,
        top_k: usize,
    ) -> Result<HybridConversion> {
        self.convert_with_metadata(
            PromptInput::new(reading, context),
            self.prompt_format,
            top_k,
            &ConvertOptions::default(),
        )
    }

    pub fn convert_with_metadata(
        &mut self,
        input: PromptInput<'_>,
        format: PromptFormat,
        top_k: usize,
        options: &ConvertOptions<'_>,
    ) -> Result<HybridConversion> {
        let started = Instant::now();
        let prompt_tokens = self.engine.tokenize_prompt(input, format)?;
        let paths =
            Lattice::new().convert_nbest(self.lexicon, input.reading, top_k, options.clone());
        // Pick the first non-empty candidate surface as the draft, skipping
        // empty leading candidates that would tokenize to nothing.
        let Some(draft) = paths.iter().find(|path| !path.surface.is_empty()) else {
            return Ok(HybridConversion {
                surface: String::new(),
                fast_path: false,
                verified: None,
                rescored: None,
                latency: started.elapsed(),
            });
        };

        // When the lattice only produced a single unique non-empty surface,
        // neither verification nor rescoring can change the outcome: there is
        // no alternative surface for the neural stage to prefer. Return it
        // immediately without spending any neural pass.
        let unique_count = paths
            .iter()
            .filter(|path| !path.surface.is_empty())
            .map(|path| path.surface.as_str())
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        if unique_count <= 1 {
            return Ok(HybridConversion {
                surface: draft.surface.clone(),
                fast_path: false,
                verified: None,
                rescored: None,
                latency: started.elapsed(),
            });
        }

        let draft_tokens = self
            .engine
            .tokenize_with_options(&draft.surface, false, true)?;
        let stop_tokens = self.engine.stop_tokens_for_prompt(format)?;
        // Verification can fail for over-long drafts (e.g. the draft plus the
        // prompt exceeds the context window). Fall back to lattice rescoring
        // instead of aborting; if rescoring also fails, its error propagates
        // as a clean `NeuralError`.
        let verified = self
            .engine
            .verify_draft(&prompt_tokens, &draft_tokens, &stop_tokens)
            .ok();

        if let Some(verified) = verified
            && verified.matched_all
            && verified.eos_after_draft
        {
            return Ok(HybridConversion {
                surface: draft.surface.clone(),
                fast_path: true,
                verified: Some(verified),
                rescored: None,
                latency: started.elapsed(),
            });
        }

        let mut rescorer = LatticeRescorer::new(&mut *self.engine, self.lexicon, format)
            .with_lattice_weight(self.lattice_weight);
        let rescored =
            rescorer.rescore_paths_with_prompt(&prompt_tokens, &paths, Instant::now())?;
        let surface = rescored
            .candidates
            .first()
            .map_or_else(String::new, |candidate| candidate.surface.clone());
        Ok(HybridConversion {
            surface,
            fast_path: false,
            verified,
            rescored: Some(rescored),
            latency: started.elapsed(),
        })
    }
}
