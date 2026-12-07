use std::time::{Duration, Instant};

use kotoha_core::{ConvertOptions, Lattice, Lexicon};

use crate::engine::{LlamaEngine, Result};
use crate::prompt::{PromptFormat, PromptInput};

#[derive(Debug, Clone)]
pub struct SpeculativeConversion {
    pub surface: String,
    pub rounds: usize,
    pub verify_calls: usize,
    pub used_oov_fallback: bool,
    pub exhausted_rounds: bool,
    pub total_evaluated_tokens: usize,
    pub max_cached_prefix_tokens: usize,
    pub latency: Duration,
}

pub struct SpeculativeConverter<'a> {
    pub engine: &'a mut LlamaEngine,
    pub lexicon: &'a dyn Lexicon,
    pub prompt_format: PromptFormat,
    pub max_rounds: usize,
}

impl<'a> SpeculativeConverter<'a> {
    pub fn new(
        engine: &'a mut LlamaEngine,
        lexicon: &'a dyn Lexicon,
        prompt_format: PromptFormat,
    ) -> Self {
        Self {
            engine,
            lexicon,
            prompt_format,
            max_rounds: 4,
        }
    }

    pub fn with_max_rounds(mut self, max_rounds: usize) -> Self {
        self.max_rounds = max_rounds.max(1);
        self
    }

    pub fn convert(&mut self, reading: &str, context: &str) -> Result<SpeculativeConversion> {
        self.convert_with_metadata(
            PromptInput::new(reading, context),
            self.prompt_format,
            &ConvertOptions::default(),
        )
    }

    pub fn convert_with_metadata(
        &mut self,
        input: PromptInput<'_>,
        format: PromptFormat,
        options: &ConvertOptions<'_>,
    ) -> Result<SpeculativeConversion> {
        let started = Instant::now();
        let prompt_tokens = self.engine.tokenize_prompt(input, format)?;
        let stop_tokens = self.engine.stop_tokens_for_prompt(format)?;
        let completion_budget = completion_budget(input.reading);
        let kotoha = format == PromptFormat::KotohaV1;

        let mut prefix_constraint = options.prefix_constraint.map(str::to_owned);
        let mut verify_calls = 0_usize;
        let mut total_evaluated_tokens = 0_usize;
        let mut max_cached_prefix_tokens = 0_usize;
        let mut rounds = 0_usize;

        for round in 0..self.max_rounds {
            rounds = round + 1;
            let paths = Lattice::new().convert_nbest(
                self.lexicon,
                input.reading,
                1,
                ConvertOptions {
                    prefix_constraint: prefix_constraint.as_deref(),
                    ..options.clone()
                },
            );

            let Some(draft) = paths.first().filter(|draft| !draft.surface.is_empty()) else {
                let surface = self.neural_completion(
                    &prompt_tokens,
                    prefix_constraint.as_deref().unwrap_or_default(),
                    completion_budget,
                    &stop_tokens,
                    format,
                )?;
                return Ok(SpeculativeConversion {
                    surface,
                    rounds,
                    verify_calls,
                    used_oov_fallback: true,
                    exhausted_rounds: false,
                    total_evaluated_tokens,
                    max_cached_prefix_tokens,
                    latency: started.elapsed(),
                });
            };

            let mut draft_tokens =
                self.engine
                    .tokenize_with_options(&draft.surface, false, true)?;
            if kotoha {
                draft_tokens.truncate(completion_budget);
            }
            let verified = self
                .engine
                .verify_draft(&prompt_tokens, &draft_tokens, &stop_tokens)?;
            verify_calls += 1;
            total_evaluated_tokens += verified.evaluated_tokens.max(0) as usize;
            max_cached_prefix_tokens =
                max_cached_prefix_tokens.max(verified.cached_prefix_tokens.max(0) as usize);

            let accepted_token_count = if verified.matched_all {
                draft_tokens.len()
            } else {
                verified.mismatch_idx.max(0) as usize
            };
            let mut accepted_text = if !kotoha && accepted_token_count == draft_tokens.len() {
                draft.surface.clone()
            } else {
                self.engine
                    .detokenize(&draft_tokens[..accepted_token_count])?
            };

            if (kotoha
                && (format.truncate_at_stop(&mut accepted_text)
                    || accepted_token_count == completion_budget))
                || (verified.matched_all && verified.eos_after_draft)
                || is_terminal_token(
                    verified.correction_token,
                    &stop_tokens,
                    self.engine.eos_token(),
                )
            {
                return Ok(SpeculativeConversion {
                    surface: accepted_text,
                    rounds,
                    verify_calls,
                    used_oov_fallback: false,
                    exhausted_rounds: false,
                    total_evaluated_tokens,
                    max_cached_prefix_tokens,
                    latency: started.elapsed(),
                });
            }

            let next_prefix = if kotoha {
                let mut accepted_tokens = draft_tokens[..accepted_token_count].to_vec();
                accepted_tokens.push(verified.correction_token);
                let mut text = self.engine.detokenize(&accepted_tokens)?;
                let stopped = format.truncate_at_stop(&mut text)
                    || accepted_tokens.len() == completion_budget;
                // A token can end mid-character, or be impossible to recover
                // by re-tokenizing its text. Continue from the verified IDs.
                let needs_token_prefix = !stopped
                    && self.engine.tokenize_with_options(&text, false, true)? != accepted_tokens;
                if stopped || needs_token_prefix {
                    let surface = if needs_token_prefix {
                        self.complete_tokens(
                            &prompt_tokens,
                            accepted_tokens,
                            completion_budget,
                            &stop_tokens,
                            format,
                        )?
                    } else {
                        text
                    };
                    return Ok(SpeculativeConversion {
                        surface,
                        rounds,
                        verify_calls,
                        used_oov_fallback: needs_token_prefix,
                        exhausted_rounds: false,
                        total_evaluated_tokens,
                        max_cached_prefix_tokens,
                        latency: started.elapsed(),
                    });
                }
                text
            } else {
                accepted_text.push_str(&self.engine.detokenize(&[verified.correction_token])?);
                accepted_text
            };
            if prefix_constraint.as_deref() == Some(next_prefix.as_str()) {
                let surface = self.neural_completion(
                    &prompt_tokens,
                    &next_prefix,
                    completion_budget,
                    &stop_tokens,
                    format,
                )?;
                return Ok(SpeculativeConversion {
                    surface,
                    rounds,
                    verify_calls,
                    used_oov_fallback: true,
                    exhausted_rounds: false,
                    total_evaluated_tokens,
                    max_cached_prefix_tokens,
                    latency: started.elapsed(),
                });
            }
            prefix_constraint = Some(next_prefix);
        }

        let prefix = prefix_constraint.unwrap_or_default();
        let surface = self.neural_completion(
            &prompt_tokens,
            &prefix,
            completion_budget,
            &stop_tokens,
            format,
        )?;
        Ok(SpeculativeConversion {
            surface,
            rounds,
            verify_calls,
            used_oov_fallback: false,
            exhausted_rounds: true,
            total_evaluated_tokens,
            max_cached_prefix_tokens,
            latency: started.elapsed(),
        })
    }

    fn neural_completion(
        &mut self,
        prompt_tokens: &[i32],
        prefix: &str,
        max_new_tokens: usize,
        stop_tokens: &[i32],
        format: PromptFormat,
    ) -> Result<String> {
        let prefix_tokens = if prefix.is_empty() {
            Vec::new()
        } else {
            self.engine.tokenize_with_options(prefix, false, true)?
        };
        if format == PromptFormat::KotohaV1 {
            return self.complete_tokens(
                prompt_tokens,
                prefix_tokens,
                max_new_tokens,
                stop_tokens,
                format,
            );
        }
        let mut seed = prompt_tokens.to_vec();
        seed.extend_from_slice(&prefix_tokens);
        let generated = self
            .engine
            .generate_greedy(&seed, max_new_tokens, stop_tokens)?;
        let mut surface = prefix.to_string();
        surface.push_str(&self.engine.detokenize(&generated)?);
        Ok(surface)
    }

    fn complete_tokens(
        &mut self,
        prompt_tokens: &[i32],
        mut prefix_tokens: Vec<i32>,
        budget: usize,
        stop_tokens: &[i32],
        format: PromptFormat,
    ) -> Result<String> {
        let remaining = budget.saturating_sub(prefix_tokens.len());
        if remaining > 0 {
            let mut seed = prompt_tokens.to_vec();
            seed.extend_from_slice(&prefix_tokens);
            prefix_tokens.extend(self.engine.generate_greedy(&seed, remaining, stop_tokens)?);
        }
        let mut surface = self.engine.detokenize(&prefix_tokens)?;
        format.truncate_at_stop(&mut surface);
        Ok(surface)
    }
}

pub fn completion_budget(reading: &str) -> usize {
    (reading.chars().count() * 2).max(16)
}

pub(crate) fn is_terminal_token(token: i32, stop_tokens: &[i32], eos_token: i32) -> bool {
    token < 0 || stop_tokens.contains(&token) || token == eos_token
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completion_budget_is_twice_reading_length_with_floor() {
        assert_eq!(completion_budget(""), 16);
        assert_eq!(completion_budget("きょう"), 16);
        assert_eq!(completion_budget("きしゃのきしゃがきしゃできしゃした"), 34);
    }

    #[test]
    fn terminal_tokens_include_negative_eos_and_explicit_stops() {
        assert!(is_terminal_token(-1, &[], 3));
        assert!(is_terminal_token(3, &[], 3));
        assert!(is_terminal_token(120, &[120], 3));
        assert!(!is_terminal_token(577, &[120], 3));
    }
}
