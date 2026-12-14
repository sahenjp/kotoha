use std::time::{Duration, Instant};

use kotoha_core::{ConvertOptions, Lattice, LatticePath, Lexicon};

use crate::engine::{LlamaEngine, Result};
use crate::ffi::TokenAlternative;
use crate::guard::{is_kana, sanitize_with_context, should_bypass_neural};
use crate::prompt::{PromptFormat, PromptInput};
use crate::rescorer::LatticeRescorer;

/// Total prompt+output token budget for Zenz-family GPT-2 models, below the
/// empirically measured context cliff where unrelated earlier text leaks out.
pub(crate) const ZENZ_SAFE_WINDOW_TOKENS: usize = 176;
/// Maximum characters of left context fed to Zenz-family models, matching
/// Zenzai's trained left-context regime.
pub(crate) const ZENZ_MAX_CONTEXT_CHARS: usize = 48;
pub(crate) const ZENZ_MAX_CHUNK_CHARS: usize = 48;
const MIN_PUNCTUATION_CHUNK_CHARS: usize = 12;
const EXACT_DYNAMIC_ENTRY_FAST_PATH_MAX_COST: i16 = 2500;
const MAX_ALTERNATIVE_BRANCHES: usize = 3;
const MAX_ALTERNATIVE_LOGIT_GAP: f32 = 2.0;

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

impl SpeculativeConversion {
    fn without_inference(surface: String, started: Instant) -> Self {
        Self {
            surface,
            rounds: 0,
            verify_calls: 0,
            used_oov_fallback: false,
            exhausted_rounds: false,
            total_evaluated_tokens: 0,
            max_cached_prefix_tokens: 0,
            latency: started.elapsed(),
        }
    }
}

pub struct SpeculativeConverter<'a> {
    pub engine: &'a mut LlamaEngine,
    pub lexicon: &'a dyn Lexicon,
    pub prompt_format: PromptFormat,
    pub max_rounds: usize,
    pub max_context_chars: usize,
    cache_enabled: bool,
    search_alternatives: bool,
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
            max_context_chars: ZENZ_MAX_CONTEXT_CHARS,
            cache_enabled: true,
            search_alternatives: false,
        }
    }

    pub fn with_max_rounds(mut self, max_rounds: usize) -> Self {
        self.max_rounds = max_rounds.max(1);
        self
    }

    /// Caps the left context fed to the model (default 48, maximum 120).
    pub fn with_max_context_chars(mut self, max_context_chars: usize) -> Self {
        self.max_context_chars = max_context_chars.min(120);
        self
    }

    /// Disables caching for lexicons that embed variable entries outside ConvertOptions.
    pub fn without_conversion_cache(mut self) -> Self {
        self.cache_enabled = false;
        self
    }

    /// Tries up to three near-tie token continuations per unconstrained chunk.
    /// Ranks valid surfaces, including the Mozc draft, by log-probability with EOS.
    pub fn with_alternative_search(mut self, enabled: bool) -> Self {
        self.search_alternatives = enabled;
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
        let unconstrained =
            options.prefix_constraint.is_none() && options.forced_boundaries.is_empty();
        // The shared surface cache is keyed for greedy speculative conversion.
        let cacheable = self.cache_enabled
            && !self.search_alternatives
            && unconstrained
            && options.max_nbest == usize::MAX
            && options.dynamic_entries.is_empty()
            && options
                .history_boosts
                .is_none_or(|boosts| boosts.is_empty());
        if cacheable
            && let Some(surface) = self.engine.cached_conversion(
                input,
                format,
                self.max_rounds,
                self.max_context_chars,
            )
        {
            return Ok(SpeculativeConversion::without_inference(surface, started));
        }

        let draft =
            self.lattice_draft(input.reading, effective_prefix_constraint(options), options);
        if has_exact_high_priority_dynamic_entry(input.reading, options)
            && let Some(initial_draft) = draft.as_ref()
        {
            return Ok(SpeculativeConversion::without_inference(
                initial_draft.surface.clone(),
                started,
            ));
        }
        let lattice_surface = draft.as_ref().map_or("", |path| path.surface.as_str());
        let mut conversion = if unconstrained
            && should_bypass_neural(input.reading, input.context, lattice_surface)
        {
            SpeculativeConversion::without_inference(
                draft.map_or_else(|| input.reading.to_owned(), |path| path.surface),
                started,
            )
        } else {
            let (prepared_input, prompt_tokens) = self.prepare_prompt(input, format)?;
            let mut conversion = self.convert_after_window_check(
                prepared_input,
                format,
                options,
                draft.as_ref(),
                prompt_tokens,
            )?;
            conversion.surface = self.guarded_surface(
                prepared_input,
                format,
                options,
                draft.as_ref(),
                &conversion.surface,
            );
            // Check a disputed clause in one teacher-forced pass. Never generate
            // an alternative continuation or discard explicit user context.
            if !self.search_alternatives
                && !conversion.exhausted_rounds
                && let Some((reading, candidate)) =
                    disputed_clause(input, lattice_surface, &conversion.surface, options)
                && self
                    .lattice_draft(reading, None, options)
                    .is_some_and(|p| p.surface == candidate)
            {
                let prompt = self
                    .engine
                    .tokenize_prompt(PromptInput::new(reading, ""), format)?;
                let tokens = self.engine.tokenize_with_options(candidate, false, true)?;
                if !tokens.is_empty() && prompt.len() + tokens.len() < ZENZ_SAFE_WINDOW_TOKENS {
                    let stops = self.engine.stop_tokens_for_prompt(format)?;
                    let check = self.engine.verify_draft(&prompt, &tokens, &stops)?;
                    conversion.verify_calls += 1;
                    conversion.total_evaluated_tokens += check.evaluated_tokens.max(0) as usize;
                    conversion.max_cached_prefix_tokens = conversion
                        .max_cached_prefix_tokens
                        .max(check.cached_prefix_tokens.max(0) as usize);
                    if check.matched_all && check.eos_after_draft {
                        conversion.surface = lattice_surface.to_owned();
                    }
                }
            }
            conversion.surface = restore_generated_spelling(
                input.reading,
                lattice_surface,
                conversion.surface,
                options,
            );
            conversion
        };
        if cacheable {
            self.engine
                .cache_conversion(input, format, &conversion.surface);
        }
        conversion.latency = started.elapsed();
        Ok(conversion)
    }

    fn lattice_draft(
        &self,
        reading: &str,
        prefix_constraint: Option<&str>,
        options: &ConvertOptions<'_>,
    ) -> Option<LatticePath> {
        Lattice::new()
            .convert_nbest(
                self.lexicon,
                reading,
                1,
                ConvertOptions {
                    prefix_constraint,
                    ..options.clone()
                },
            )
            .pop()
    }

    fn guarded_surface(
        &mut self,
        input: PromptInput<'_>,
        format: PromptFormat,
        options: &ConvertOptions<'_>,
        draft: Option<&LatticePath>,
        raw_surface: &str,
    ) -> String {
        let lattice_surface = draft.map_or("", |path| path.surface.as_str());
        let Some(surface) =
            sanitize_with_context(input.reading, lattice_surface, raw_surface, input.context)
        else {
            return lattice_surface.to_owned();
        };
        let Some(draft) = draft else { return surface };
        match surface_fidelity(self.lexicon, input.reading, options, draft, &surface) {
            Fidelity::Accept => surface,
            Fidelity::KeepDraft => lattice_surface.to_owned(),
            Fidelity::Rescore => LatticeRescorer::new(self.engine, self.lexicon, format)
                .rescore_with_metadata(input, format, 12, options)
                .ok()
                .and_then(|result| {
                    result.candidates.iter().find_map(|candidate| {
                        sanitize_with_context(
                            input.reading,
                            lattice_surface,
                            &candidate.surface,
                            input.context,
                        )
                    })
                })
                .unwrap_or_else(|| lattice_surface.to_owned()),
        }
    }

    fn prepare_prompt<'input>(
        &self,
        mut input: PromptInput<'input>,
        format: PromptFormat,
    ) -> Result<(PromptInput<'input>, Vec<i32>)> {
        let zenz_window = uses_zenz_window(format);
        if zenz_window {
            input.context = trim_context_suffix_chars(input.context, self.max_context_chars);
        }
        let mut tokens = self.engine.tokenize_prompt(input, format)?;
        let est_out = estimated_output_tokens(input.reading);
        if zenz_window
            && !input.context.is_empty()
            && tokens.len() + est_out > ZENZ_SAFE_WINDOW_TOKENS
        {
            let trimmed_context = self.trim_context_to_safe_window(input, format, est_out)?;
            if trimmed_context != input.context {
                input.context = trimmed_context;
                tokens = self.engine.tokenize_prompt(input, format)?;
            }
        }
        Ok((input, tokens))
    }

    fn convert_after_window_check(
        &mut self,
        input: PromptInput<'_>,
        format: PromptFormat,
        options: &ConvertOptions<'_>,
        draft: Option<&LatticePath>,
        prompt_tokens: Vec<i32>,
    ) -> Result<SpeculativeConversion> {
        if uses_zenz_window(format)
            && prompt_tokens.len() + estimated_output_tokens(input.reading)
                > ZENZ_SAFE_WINDOW_TOKENS
        {
            let empty_ctx_prompt_tokens = if input.context.is_empty() {
                prompt_tokens.len()
            } else {
                let empty_context_input = PromptInput {
                    context: "",
                    ..input
                };
                self.engine
                    .tokenize_prompt(empty_context_input, format)?
                    .len()
            };
            if should_convert_in_chunks(input, format, options, empty_ctx_prompt_tokens) {
                let chunks = split_reading_chunks(
                    input.reading,
                    ZENZ_MAX_CHUNK_CHARS,
                    self.lexicon,
                    options,
                );
                let chunks = self.subdivide_chunks_to_safe_window(&chunks, input, format)?;
                if chunks.len() > 1 {
                    return self.convert_chunked(input, format, options, &chunks);
                }
            }
        }
        self.convert_single_chunk_with_prompt(input, format, options, draft, &prompt_tokens)
    }

    fn convert_chunked(
        &mut self,
        input: PromptInput<'_>,
        format: PromptFormat,
        options: &ConvertOptions<'_>,
        chunks: &[&str],
    ) -> Result<SpeculativeConversion> {
        let started = Instant::now();
        let mut surface = String::new();
        let mut rounds = 0_usize;
        let mut verify_calls = 0_usize;
        let mut used_oov_fallback = false;
        let mut exhausted_rounds = false;
        let mut total_evaluated_tokens = 0_usize;
        let mut max_cached_prefix_tokens = 0_usize;
        let mut latency = Duration::ZERO;

        let mut chunk_byte_start = 0_usize;
        for &chunk in chunks {
            let chunk_byte_end = chunk_byte_start + chunk.len();
            let forced_boundaries = options
                .forced_boundaries
                .iter()
                .copied()
                .filter(|boundary| *boundary > chunk_byte_start && *boundary < chunk_byte_end)
                .map(|boundary| boundary - chunk_byte_start)
                .collect::<Vec<_>>();
            let chunk_options = ConvertOptions {
                prefix_constraint: effective_prefix_constraint(options),
                forced_boundaries: &forced_boundaries,
                history_boosts: options.history_boosts,
                dynamic_entries: options.dynamic_entries.clone(),
                max_nbest: options.max_nbest,
            };
            let context = format!("{}{}", input.context, surface);
            let chunk_input = PromptInput {
                reading: chunk,
                context: &context,
                app_domain: input.app_domain,
                rag: input.rag,
            };
            let result = self.convert_single_chunk(chunk_input, format, &chunk_options)?;
            surface.push_str(&result.surface);
            rounds += result.rounds;
            verify_calls += result.verify_calls;
            used_oov_fallback |= result.used_oov_fallback;
            exhausted_rounds |= result.exhausted_rounds;
            total_evaluated_tokens += result.total_evaluated_tokens;
            max_cached_prefix_tokens =
                max_cached_prefix_tokens.max(result.max_cached_prefix_tokens);
            latency += result.latency;
            chunk_byte_start = chunk_byte_end;
        }

        if latency.is_zero() {
            latency = started.elapsed();
        }
        Ok(SpeculativeConversion {
            surface,
            rounds,
            verify_calls,
            used_oov_fallback,
            exhausted_rounds,
            total_evaluated_tokens,
            max_cached_prefix_tokens,
            latency,
        })
    }

    fn convert_single_chunk(
        &mut self,
        input: PromptInput<'_>,
        format: PromptFormat,
        options: &ConvertOptions<'_>,
    ) -> Result<SpeculativeConversion> {
        let draft =
            self.lattice_draft(input.reading, effective_prefix_constraint(options), options);
        let (input, prompt_tokens) = self.prepare_prompt(input, format)?;
        let mut conversion = self.convert_single_chunk_with_prompt(
            input,
            format,
            options,
            draft.as_ref(),
            &prompt_tokens,
        )?;
        conversion.surface =
            self.guarded_surface(input, format, options, draft.as_ref(), &conversion.surface);
        Ok(conversion)
    }

    fn convert_single_chunk_with_prompt(
        &mut self,
        input: PromptInput<'_>,
        format: PromptFormat,
        options: &ConvertOptions<'_>,
        initial_draft: Option<&LatticePath>,
        prompt_tokens: &[i32],
    ) -> Result<SpeculativeConversion> {
        let mut greedy =
            self.convert_greedy_chunk(input, format, options, initial_draft, prompt_tokens)?;
        if self.search_alternatives
            && options.prefix_constraint.is_none()
            && options.forced_boundaries.is_empty()
            && let Some(surface) = self.search_chunk(
                input,
                format,
                options,
                initial_draft,
                prompt_tokens,
                &greedy.surface,
            )?
        {
            greedy.surface = surface;
        }
        Ok(greedy)
    }

    fn search_chunk(
        &mut self,
        input: PromptInput<'_>,
        format: PromptFormat,
        options: &ConvertOptions<'_>,
        draft: Option<&LatticePath>,
        prompt: &[i32],
        greedy: &str,
    ) -> Result<Option<String>> {
        let draft_surface = draft.map_or("", |path| path.surface.as_str());
        let sanitize = |surface: &str| {
            sanitize_with_context(input.reading, draft_surface, surface, input.context)
        };
        let Some(baseline) = sanitize(greedy) else {
            return Ok(None);
        };
        let budget =
            capped_completion_budget(input.reading, prompt.len(), uses_zenz_window(format))
                .min((self.engine.config().n_ctx as usize).saturating_sub(prompt.len()))
                .min(255); // The shim scores up to 256 logit rows, including the EOS row.
        let baseline_tokens = self.engine.tokenize_with_options(&baseline, false, true)?;
        if baseline_tokens.is_empty() || baseline_tokens.len() > budget {
            return Ok(None);
        }
        let stop_tokens = self.engine.stop_tokens_for_prompt(format)?;
        let eos_token = self.engine.eos_token();
        let (mut best_score, alternatives) = self
            .engine
            .score_candidate_with_alternatives(prompt, &baseline_tokens)?;
        if !best_score.is_finite() {
            return Ok(None);
        }

        let mut candidates = vec![draft_surface.to_owned()];
        for (index, alternative) in ambiguous_positions(&alternatives, &stop_tokens, eos_token) {
            let mut tokens = baseline_tokens[..index].to_vec();
            tokens.push(alternative.token);
            let mut seed = prompt.to_vec();
            seed.extend_from_slice(&tokens);
            // One extra prediction distinguishes reaching the budget from stopping there.
            let remaining = budget - tokens.len();
            let suffix = self
                .engine
                .generate_greedy(&seed, remaining + 1, &stop_tokens)?;
            let terminated = suffix.len() <= remaining;
            tokens.extend(suffix);
            let mut surface = self.engine.detokenize(&tokens)?;
            if format.truncate_at_stop(&mut surface) || terminated {
                candidates.push(surface);
            }
        }

        let mut best_surface = None;
        let mut scored = vec![baseline];
        for candidate in candidates {
            let Some(surface) = sanitize(&candidate) else {
                continue;
            };
            if scored.contains(&surface)
                || draft.is_some_and(|draft| {
                    !matches!(
                        surface_fidelity(self.lexicon, input.reading, options, draft, &surface),
                        Fidelity::Accept
                    )
                })
            {
                continue;
            }
            let tokens = self.engine.tokenize_with_options(&surface, false, true)?;
            if tokens.is_empty() || tokens.len() > budget {
                continue;
            }
            let score = self.engine.score_candidate(prompt, &tokens)?;
            if score.is_finite() && score > best_score {
                best_score = score;
                best_surface = Some(surface.clone());
            }
            scored.push(surface);
        }
        Ok(best_surface)
    }

    fn convert_greedy_chunk(
        &mut self,
        input: PromptInput<'_>,
        format: PromptFormat,
        options: &ConvertOptions<'_>,
        initial_draft: Option<&LatticePath>,
        prompt_tokens: &[i32],
    ) -> Result<SpeculativeConversion> {
        let started = Instant::now();
        let zenz_window = uses_zenz_window(format);

        let stop_tokens = self.engine.stop_tokens_for_prompt(format)?;
        let completion_budget =
            capped_completion_budget(input.reading, prompt_tokens.len(), zenz_window);

        let mut prefix_constraint = effective_prefix_constraint(options).map(str::to_owned);
        let mut verify_calls = 0_usize;
        let mut total_evaluated_tokens = 0_usize;
        let mut max_cached_prefix_tokens = 0_usize;
        let mut rounds = 0_usize;

        for round in 0..self.max_rounds {
            rounds = round + 1;
            let round_draft;
            let draft = if round == 0 {
                initial_draft
            } else {
                round_draft =
                    self.lattice_draft(input.reading, prefix_constraint.as_deref(), options);
                round_draft.as_ref()
            };

            let Some(draft) = draft.filter(|draft| !draft.surface.is_empty()) else {
                let surface = self.neural_completion(
                    prompt_tokens,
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
            draft_tokens.truncate(completion_budget);
            let verified = self
                .engine
                .verify_draft(prompt_tokens, &draft_tokens, &stop_tokens)?;
            verify_calls += 1;
            total_evaluated_tokens += verified.evaluated_tokens.max(0) as usize;
            max_cached_prefix_tokens =
                max_cached_prefix_tokens.max(verified.cached_prefix_tokens.max(0) as usize);

            let accepted_token_count = if verified.matched_all {
                draft_tokens.len()
            } else {
                verified.mismatch_idx.max(0) as usize
            }
            .min(draft_tokens.len());
            let mut accepted_text = self
                .engine
                .detokenize(&draft_tokens[..accepted_token_count])?;
            let stopped_in_accepted_text = format.truncate_at_stop(&mut accepted_text);

            if stopped_in_accepted_text
                || accepted_token_count >= completion_budget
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

            let mut accepted_tokens = draft_tokens[..accepted_token_count].to_vec();
            accepted_tokens.push(verified.correction_token);
            let mut text = self.engine.detokenize(&accepted_tokens)?;
            let stopped =
                format.truncate_at_stop(&mut text) || accepted_tokens.len() >= completion_budget;
            // A token can end mid-character, or be impossible to recover
            // by re-tokenizing its text. Continue from the verified IDs.
            let needs_token_prefix = !stopped
                && (text.contains('\u{FFFD}')
                    || self.engine.tokenize_with_options(&text, false, true)? != accepted_tokens);
            if stopped || needs_token_prefix {
                let surface = if needs_token_prefix {
                    self.complete_tokens(
                        prompt_tokens,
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
            let next_prefix = text;
            if prefix_constraint.as_deref() == Some(next_prefix.as_str()) {
                let surface = self.neural_completion(
                    prompt_tokens,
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
            prompt_tokens,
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

    fn trim_context_to_safe_window<'input>(
        &self,
        input: PromptInput<'input>,
        format: PromptFormat,
        output_tokens: usize,
    ) -> Result<&'input str> {
        let context_chars = input.context.chars().count();
        let mut low = 0_usize;
        let mut high = context_chars;
        while low < high {
            let mid = low + (high - low).div_ceil(2);
            let candidate = trim_context_suffix_chars(input.context, mid);
            let candidate_input = PromptInput {
                context: candidate,
                ..input
            };
            let prompt_len = self.engine.tokenize_prompt(candidate_input, format)?.len();
            if prompt_len + output_tokens <= ZENZ_SAFE_WINDOW_TOKENS {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        Ok(trim_context_suffix_chars(input.context, low))
    }

    fn subdivide_chunks_to_safe_window<'chunk>(
        &mut self,
        chunks: &[&'chunk str],
        input: PromptInput<'_>,
        format: PromptFormat,
    ) -> Result<Vec<&'chunk str>> {
        let mut subdivided = Vec::new();
        for &chunk in chunks {
            let engine = &*self.engine;
            let mut fits = |candidate: &str| -> Result<bool> {
                let candidate_input = PromptInput {
                    reading: candidate,
                    context: "",
                    app_domain: input.app_domain,
                    rag: input.rag,
                };
                Ok(engine.tokenize_prompt(candidate_input, format)?.len()
                    + estimated_output_tokens(candidate)
                    <= ZENZ_SAFE_WINDOW_TOKENS)
            };
            subdivide_chunk_until_fit(chunk, &mut fits, &mut subdivided)?;
        }
        Ok(subdivided)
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
        self.complete_tokens(
            prompt_tokens,
            prefix_tokens,
            max_new_tokens,
            stop_tokens,
            format,
        )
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

fn ambiguous_positions<'a>(
    alternatives: &'a [TokenAlternative],
    stop_tokens: &[i32],
    eos_token: i32,
) -> impl Iterator<Item = (usize, &'a TokenAlternative)> {
    let mut eligible = alternatives
        .iter()
        .enumerate()
        .filter(|(_, alternative)| {
            alternative.logit_gap.is_finite()
                && alternative.logit_gap <= MAX_ALTERNATIVE_LOGIT_GAP
                && !is_terminal_token(alternative.token, stop_tokens, eos_token)
        })
        .collect::<Vec<_>>();
    eligible.sort_by(|(_, left), (_, right)| left.logit_gap.total_cmp(&right.logit_gap));
    eligible.into_iter().take(MAX_ALTERNATIVE_BRANCHES)
}

fn disputed_clause<'a>(
    input: PromptInput<'a>,
    draft: &'a str,
    surface: &str,
    options: &ConvertOptions<'_>,
) -> Option<(&'a str, &'a str)> {
    if draft == surface
        || !input.context.is_empty()
        || !matches!(input.app_domain, "" | "generic")
        || !input.rag.is_empty()
        || options.prefix_constraint.is_some()
        || !options.forced_boundaries.is_empty()
        || !options.dynamic_entries.is_empty()
        || options.history_boosts.is_some_and(|b| !b.is_empty())
    {
        return None;
    }
    // Only a literal list marker or short, unchanged kana introduction may
    // be removed. Require exact agreement everywhere after the clause.
    let prefix = if input.reading.starts_with('・') {
        "・"
    } else {
        let (intro, _) = input.reading.split_once('、')?;
        if intro.chars().count() > 4 || !intro.chars().all(is_kana) {
            return None;
        }
        &input.reading[..intro.len() + '、'.len_utf8()]
    };
    fn split(text: &str) -> (&str, &str) {
        text.split_at(text.find(['、', '。']).unwrap_or(text.len()))
    }
    let (reading, tail) = split(input.reading.strip_prefix(prefix)?);
    let (candidate, suffix) = split(draft.strip_prefix(prefix)?);
    let (current, rest) = split(surface.strip_prefix(prefix)?);
    if suffix != rest
        || tail.chars().next() != suffix.chars().next()
        || !(6..=24).contains(&reading.chars().count())
        || !reading.chars().all(is_kana)
        || candidate.is_empty()
        || current.is_empty()
        || candidate.chars().count().abs_diff(current.chars().count()) > 1
    {
        return None;
    }
    Some((reading, candidate))
}

// Keep explicit Latin input and digits intact. Only restore a code when the
// draft agrees on its position, spelling and entire alphanumeric token.
fn restore_generated_spelling(
    reading: &str,
    draft: &str,
    mut surface: String,
    options: &ConvertOptions<'_>,
) -> String {
    if options.prefix_constraint.is_some()
        || !options.forced_boundaries.is_empty()
        || !options.dynamic_entries.is_empty()
        || options.history_boosts.is_some_and(|b| !b.is_empty())
        || reading.chars().any(|c| {
            c.is_ascii_alphanumeric() || matches!(c, '０'..='９' | 'Ａ'..='Ｚ' | 'ａ'..='ｚ')
        })
    {
        return surface;
    }
    for (start, _) in draft.match_indices(|c: char| c.is_ascii_uppercase()) {
        if draft[..start].ends_with(|c: char| c.is_ascii_alphanumeric()) {
            continue;
        }
        let code = draft[start..]
            .split(|c: char| !c.is_ascii_alphanumeric())
            .next()
            .unwrap();
        let letters = code.bytes().take_while(u8::is_ascii_uppercase).count();
        if letters < 2
            || letters == code.len()
            || !code[letters..].bytes().all(|b| b.is_ascii_digit())
        {
            continue;
        }
        let end = start + code.len();
        if surface.starts_with(&draft[..start])
            && let Some(token) = surface.get(start..end)
            && token.eq_ignore_ascii_case(code)
            && !surface[end..].starts_with(|c: char| c.is_ascii_alphanumeric())
        {
            surface[start..end].make_ascii_uppercase();
        }
    }
    align_date_width(surface)
}

fn align_date_width(surface: String) -> String {
    if !surface.contains('月') || !surface.contains(|c| ('０'..='９').contains(&c)) {
        return surface;
    }
    // Match contiguous [year]month/day fields. Leave unrelated numbers alone.
    let digit = |c: char| c.is_ascii_digit() || ('０'..='９').contains(&c);
    let mut result = String::new();
    let mut copied = 0;
    for (month, _) in surface.match_indices('月') {
        let before = &surface[..month];
        let after = &surface[month + '月'.len_utf8()..];
        let prefix = before.trim_end_matches(digit);
        let suffix = after.trim_start_matches(digit);
        if prefix == before || suffix == after || !suffix.starts_with('日') {
            continue;
        }
        let start = prefix
            .strip_suffix('年')
            .map(|s| s.trim_end_matches(digit).len())
            .unwrap_or(prefix.len());
        let end = surface.len() - suffix.len();
        let date = &surface[start..end];
        let wide = date
            .chars()
            .find(|&c| digit(c))
            .is_some_and(|c| !c.is_ascii());
        result.push_str(&surface[copied..start]);
        result.extend(date.chars().map(|c| match c {
            '0'..='9' if wide => char::from_u32(c as u32 + 0xfee0).unwrap(),
            '０'..='９' if !wide => char::from_u32(c as u32 - 0xfee0).unwrap(),
            _ => c,
        }));
        copied = end;
    }
    result.push_str(&surface[copied..]);
    result
}

// Treat a new number inside a known word as a segmentation error only
// when the same reading still produces that word elsewhere in the sentence.
fn splits_repeated_word(reading: &str, draft: &LatticePath, path: &LatticePath) -> bool {
    for number in &path.nodes {
        if !number
            .surface
            .chars()
            .all(|c| c.is_ascii_digit() || ('０'..='９').contains(&c))
        {
            continue;
        }
        let Some(word) = draft
            .nodes
            .iter()
            .find(|word| !word.is_unknown && word.start < number.start && number.end <= word.end)
        else {
            continue;
        };
        let kana = &reading[word.start..word.end];
        if kana.chars().all(is_kana)
            && path.nodes.iter().any(|other| {
                other.start != word.start
                    && other.surface == word.surface
                    && &reading[other.start..other.end] == kana
            })
        {
            return true;
        }
    }
    false
}

enum Fidelity {
    Accept,
    Rescore,
    KeepDraft,
}

fn surface_fidelity(
    lexicon: &dyn Lexicon,
    reading: &str,
    options: &ConvertOptions<'_>,
    draft: &LatticePath,
    surface: &str,
) -> Fidelity {
    if surface == draft.surface || surface.bytes().any(|byte| byte.is_ascii_alphabetic()) {
        return Fidelity::Accept;
    }
    let paths = Lattice::new().convert_nbest(
        lexicon,
        reading,
        1,
        ConvertOptions {
            prefix_constraint: Some(surface),
            ..options.clone()
        },
    );
    let reading_chars = reading.chars().count();
    let unfaithful = if let Some(path) = paths.first().filter(|path| path.surface == surface) {
        if splits_repeated_word(reading, draft, path) {
            return Fidelity::KeepDraft;
        }
        let max_allowed_delta = 4_800 + 250 * reading_chars.saturating_sub(10) as i64;
        !path.nodes.iter().any(|node| node.is_unknown)
            && path.total_cost > draft.total_cost + max_allowed_delta
    } else {
        let surface_chars = surface.chars().count();
        (surface.chars().all(is_kana) && surface_chars != reading_chars)
            || surface_chars * 10 < draft.surface.chars().count() * 8
    };
    if unfaithful {
        Fidelity::Rescore
    } else {
        Fidelity::Accept
    }
}

fn uses_zenz_window(format: PromptFormat) -> bool {
    matches!(format, PromptFormat::ZenzV3 | PromptFormat::KotohaZenz)
}

fn effective_prefix_constraint<'a>(options: &ConvertOptions<'a>) -> Option<&'a str> {
    options
        .prefix_constraint
        .filter(|prefix| !prefix.is_empty())
}

fn has_exact_high_priority_dynamic_entry(reading: &str, options: &ConvertOptions<'_>) -> bool {
    options.dynamic_entries.iter().any(|entry| {
        let history_boosted = options.history_boosts.is_some_and(|boosts| {
            boosts.iter().any(|((boost_reading, boost_surface), _)| {
                boost_reading == &entry.reading && boost_surface == &entry.surface
            })
        });
        entry.reading == reading
            && entry.cost <= EXACT_DYNAMIC_ENTRY_FAST_PATH_MAX_COST
            && (entry.cost >= 0 || !history_boosted)
    })
}

fn should_convert_in_chunks(
    input: PromptInput<'_>,
    format: PromptFormat,
    options: &ConvertOptions<'_>,
    empty_ctx_prompt_tokens: usize,
) -> bool {
    uses_zenz_window(format)
        && effective_prefix_constraint(options).is_none()
        && input.reading.chars().count() > 1
        && empty_ctx_prompt_tokens + estimated_output_tokens(input.reading)
            > ZENZ_SAFE_WINDOW_TOKENS
}

fn capped_completion_budget(reading: &str, prompt_tokens: usize, zenz_window: bool) -> usize {
    let budget = completion_budget(reading);
    if zenz_window {
        budget.min(ZENZ_SAFE_WINDOW_TOKENS.saturating_sub(prompt_tokens).max(1))
    } else {
        budget
    }
}

fn subdivide_chunk_until_fit<'a, F>(
    chunk: &'a str,
    fits: &mut F,
    output: &mut Vec<&'a str>,
) -> Result<()>
where
    F: FnMut(&str) -> Result<bool>,
{
    let char_count = chunk.chars().count();
    if char_count <= 1 || fits(chunk)? {
        output.push(chunk);
        return Ok(());
    }

    let split = byte_index_after_chars(chunk, char_count / 2);
    if split == 0 || split >= chunk.len() {
        output.push(chunk);
        return Ok(());
    }
    subdivide_chunk_until_fit(&chunk[..split], fits, output)?;
    subdivide_chunk_until_fit(&chunk[split..], fits, output)
}

pub fn completion_budget(reading: &str) -> usize {
    (reading.chars().count() * 2).max(16)
}

fn estimated_output_tokens(reading: &str) -> usize {
    (reading.chars().count() * 6 / 5).max(16)
}

pub(crate) fn is_terminal_token(token: i32, stop_tokens: &[i32], eos_token: i32) -> bool {
    token < 0 || stop_tokens.contains(&token) || token == eos_token
}

pub(crate) fn trim_context_suffix_chars(context: &str, max_chars: usize) -> &str {
    if max_chars == 0 {
        return "";
    }
    let start = context
        .char_indices()
        .rev()
        .nth(max_chars - 1)
        .map_or(0, |(index, _)| index);
    &context[start..]
}

pub(crate) fn split_reading_chunks<'a>(
    reading: &'a str,
    max_chars: usize,
    lexicon: &dyn Lexicon,
    options: &ConvertOptions<'_>,
) -> Vec<&'a str> {
    if reading.is_empty() {
        return vec![reading];
    }
    let max_chars = max_chars.max(1);
    let mut chunks = Vec::new();
    let mut start = 0_usize;
    let mut remaining_chars = reading.chars().count();
    while start < reading.len() {
        let span = &reading[start..];
        if remaining_chars <= max_chars {
            chunks.push(span);
            break;
        }
        let boundary = punctuation_chunk_boundary(span, max_chars)
            .or_else(|| lattice_chunk_boundary(span, max_chars, lexicon, options))
            .unwrap_or_else(|| byte_index_after_chars(span, max_chars));
        let boundary = if boundary == 0 || boundary > span.len() {
            byte_index_after_chars(span, 1)
        } else {
            boundary
        };
        let chunk = &span[..boundary];
        chunks.push(chunk);
        remaining_chars = remaining_chars.saturating_sub(chunk.chars().count());
        start += boundary;
    }
    chunks
}

fn punctuation_chunk_boundary(span: &str, max_chars: usize) -> Option<usize> {
    let mut boundary = None;
    for (char_index, (byte_index, ch)) in span.char_indices().enumerate() {
        if char_index >= max_chars {
            break;
        }
        if matches!(
            ch,
            '。' | '！' | '？' | '、' | '）' | '」' | '』' | ',' | '.'
        ) && char_index + 1 >= MIN_PUNCTUATION_CHUNK_CHARS
        {
            boundary = Some(byte_index + ch.len_utf8());
        }
    }
    boundary
}

fn lattice_chunk_boundary(
    span: &str,
    max_chars: usize,
    lexicon: &dyn Lexicon,
    options: &ConvertOptions<'_>,
) -> Option<usize> {
    let lookahead_end = byte_index_after_chars(span, max_chars.saturating_add(16));
    let lattice_span = &span[..lookahead_end];
    let lattice_options = ConvertOptions {
        prefix_constraint: None,
        forced_boundaries: &[],
        history_boosts: options.history_boosts,
        dynamic_entries: options.dynamic_entries.clone(),
        max_nbest: options.max_nbest,
    };
    let path = Lattice::new()
        .convert_nbest(lexicon, lattice_span, 1, lattice_options)
        .into_iter()
        .next()?;
    let mut boundary = 0_usize;
    let mut chars = 0_usize;
    for node in path.nodes {
        if node.start != boundary || node.end <= node.start {
            break;
        }
        let segment_chars = span[node.start..node.end].chars().count();
        if chars + segment_chars > max_chars {
            break;
        }
        boundary = node.end;
        chars += segment_chars;
        if chars == max_chars {
            break;
        }
    }
    (boundary > 0).then_some(boundary)
}

fn byte_index_after_chars(text: &str, chars: usize) -> usize {
    text.char_indices()
        .nth(chars)
        .map_or(text.len(), |(index, _)| index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kotoha_core::{DynamicEntry, HistoryBoosts, MemoryLexicon};

    #[test]
    fn isolates_only_the_disputed_clause_after_literal_punctuation() {
        let options = ConvertOptions::default();
        let input = PromptInput::new("では、ぎいんのふたいほとっけん", "");
        assert_eq!(
            disputed_clause(
                input,
                "では、議員の不逮捕特権",
                "では、議院の不逮捕特権",
                &options
            ),
            Some(("ぎいんのふたいほとっけん", "議員の不逮捕特権"))
        );
        for (app_domain, allowed) in [("generic", true), ("chat", false)] {
            assert_eq!(
                disputed_clause(
                    PromptInput {
                        app_domain,
                        ..input
                    },
                    "では、議員の不逮捕特権",
                    "では、議院の不逮捕特権",
                    &options,
                )
                .is_some(),
                allowed
            );
        }
        let input = PromptInput::new("・ぶんせきしひょうか、かだいをさがす。", "");
        let draft = "・分析し評価、課題を探す。";
        assert_eq!(
            disputed_clause(input, draft, "・分析指標化、課題を探す。", &options),
            Some(("ぶんせきしひょうか", "分析し評価"))
        );
        for surface in [
            draft,
            "・分析指標化、課題を捜す。",
            "分析指標化、課題を探す。",
        ] {
            assert_eq!(disputed_clause(input, draft, surface, &options), None);
        }
    }

    #[test]
    fn clause_check_preserves_context_constraints_and_history() {
        let check = |context: &str, options: &ConvertOptions<'_>| {
            disputed_clause(
                PromptInput::new("では、ぎいんのふたいほとっけん", context),
                "では、議員の不逮捕特権",
                "では、議院の不逮捕特権",
                options,
            )
            .is_some()
        };
        let boosts = HistoryBoosts::from([(("ぎいん".to_owned(), "議院".to_owned()), -500)]);
        assert!(!check("国会", &ConvertOptions::default()));
        assert!(!check(
            "",
            &ConvertOptions {
                history_boosts: Some(&boosts),
                ..Default::default()
            }
        ));
        assert!(!check(
            "",
            &ConvertOptions {
                prefix_constraint: Some("では、議院"),
                ..Default::default()
            }
        ));
        assert!(!check(
            "",
            &ConvertOptions {
                forced_boundaries: &[3],
                ..Default::default()
            }
        ));
    }

    #[test]
    fn aligns_generated_date_fields_without_changing_other_numbers() {
        assert_eq!(
            restore_generated_spelling(
                "にがつみっかとしがついつか",
                "",
                "２月3日と4月５日".into(),
                &ConvertOptions::default()
            ),
            "２月３日と4月5日"
        );
        assert_eq!(
            restore_generated_spelling(
                "らいねん",
                "",
                "翌年2月３日、４人".into(),
                &ConvertOptions::default()
            ),
            "翌年2月3日、４人"
        );
        assert_eq!(
            restore_generated_spelling(
                "ことし",
                "",
                "２０２５年4月1日、5時".into(),
                &ConvertOptions::default()
            ),
            "２０２５年４月１日、5時"
        );
        assert_eq!(
            restore_generated_spelling(
                "２がつ3にち",
                "",
                "２月3日".into(),
                &ConvertOptions::default()
            ),
            "２月3日"
        );
    }

    #[test]
    fn restores_only_matching_generated_alphanumeric_codes() {
        let constrained = ConvertOptions {
            prefix_constraint: Some("Usb"),
            ..Default::default()
        };
        assert_eq!(
            restore_generated_spelling("ゆーえすびーすりー", "USB3", "Usb3".into(), &constrained),
            "Usb3"
        );
        assert_eq!(
            restore_generated_spelling(
                "きかくゆーえすびーすりーをつかおう",
                "規格USB3を使う",
                "規格Usb3を使おう".into(),
                &ConvertOptions::default()
            ),
            "規格USB3を使おう"
        );
        for (reading, draft, candidate) in [
            ("Usb3", "USB3", "Usb3"),
            ("かな", "USB3", "Usb32"),
            ("かな", "USB3", "Usb3a"),
            ("かな", "USB3", "Usb4"),
            ("かな", "iOS3", "Ios3"),
            ("かな", "別のUSB3", "他のUsb3"),
        ] {
            assert_eq!(
                restore_generated_spelling(
                    reading,
                    draft,
                    candidate.into(),
                    &ConvertOptions::default()
                ),
                candidate
            );
        }
    }

    #[test]
    fn alternative_search_prioritizes_near_ties_with_a_strict_branch_limit() {
        let alternatives = [
            (10, 2.0),
            (11, 0.5),
            (12, 0.25),
            (13, 0.5),
            (14, 0.0), // prompt stop
            (15, 0.0), // EOS
            (16, f32::NAN),
            (17, 2.1),
        ]
        .map(|(token, logit_gap)| TokenAlternative { token, logit_gap });
        let positions: Vec<_> = ambiguous_positions(&alternatives, &[14], 15)
            .map(|(position, alternative)| (position, alternative.token))
            .collect();
        assert_eq!(positions, [(2, 12), (1, 11), (3, 13)]);
        let positions: Vec<_> = ambiguous_positions(&alternatives[4..], &[14], 15).collect();
        assert!(positions.is_empty());
    }

    #[test]
    fn numeric_split_requires_a_repeated_word_with_the_same_reading() {
        let mut lexicon = MemoryLexicon::new();
        lexicon.insert("こうさん", "降参", 1, 1, 10);
        lexicon.insert("こう", "高", 1, 1, 50);
        lexicon.insert("さん", "3", 1, 1, 50);
        lexicon.insert("と", "と", 1, 1, 10);
        let options = ConvertOptions::default();
        let check = |reading: &str, surface: &str| {
            let draft = Lattice::new()
                .convert_nbest(&lexicon, reading, 1, options.clone())
                .pop()
                .unwrap();
            surface_fidelity(&lexicon, reading, &options, &draft, surface)
        };
        assert!(matches!(
            check("こうさんとこうさん", "高3と降参"),
            Fidelity::KeepDraft
        ));
        assert!(matches!(check("こうさん", "高3"), Fidelity::Accept));
    }

    #[test]
    fn reading_fidelity_rejects_truncation_and_costly_splits() {
        let mut lexicon = MemoryLexicon::new();
        let options = ConvertOptions::default();
        let reading = "はしをつかう";
        lexicon.insert(reading, "橋を使う", 1, 1, 10);
        lexicon.insert(reading, "箸を使う", 1, 1, 595);
        lexicon.insert(reading, "は紙を使う", 1, 1, 5564);
        let lattice = Lattice::new();
        let draft = lattice
            .convert_nbest(&lexicon, reading, 1, options.clone())
            .pop()
            .unwrap();
        assert!(matches!(
            surface_fidelity(&lexicon, reading, &options, &draft, "箸を使う"),
            Fidelity::Accept
        ));
        assert!(matches!(
            surface_fidelity(&lexicon, reading, &options, &draft, "は紙を使う"),
            Fidelity::Rescore
        ));

        for (reading, draft_surface, truncated) in [
            (
                "すももももももものうち",
                "すももももももものうち",
                "すもももももものうち",
            ),
            (
                "きしゃのきしゃがきしゃできしゃした",
                "記者の記者が記者で帰社した",
                "記者の記者が帰社した",
            ),
        ] {
            lexicon.insert(reading, draft_surface, 1, 1, 10);
            let draft = lattice
                .convert_nbest(&lexicon, reading, 1, options.clone())
                .pop()
                .unwrap();
            assert!(matches!(
                surface_fidelity(&lexicon, reading, &options, &draft, truncated),
                Fidelity::Rescore
            ));
        }
    }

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

    #[test]
    fn trim_context_suffix_chars_preserves_utf8_boundaries_and_rightmost_text() {
        let context = "ab日本語c";
        assert_eq!(trim_context_suffix_chars(context, 0), "");
        assert_eq!(trim_context_suffix_chars(context, 2), "語c");
        assert_eq!(trim_context_suffix_chars(context, 4), "日本語c");
        assert_eq!(trim_context_suffix_chars(context, 99), context);
    }

    #[test]
    fn split_reading_chunks_returns_a_single_short_chunk() {
        let lexicon = MemoryLexicon::new();
        assert_eq!(
            split_reading_chunks("きょうは", 55, &lexicon, &ConvertOptions::default()),
            vec!["きょうは"]
        );
    }

    #[test]
    fn split_reading_chunks_prefers_the_rightmost_clause_punctuation() {
        let lexicon = MemoryLexicon::new();
        let reading = "あいうえお、かきくけこ。さしすせそたちつてと";
        let chunks = split_reading_chunks(reading, 12, &lexicon, &ConvertOptions::default());
        assert_eq!(chunks[0], "あいうえお、かきくけこ。");
        assert_eq!(chunks.concat(), reading);
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 12));
    }

    #[test]
    fn split_reading_chunks_uses_lattice_segment_boundaries_without_punctuation() {
        let mut lexicon = MemoryLexicon::new();
        for reading in ["あいう", "かきく", "さしす", "たちつ", "なにぬ"] {
            lexicon.insert(reading, reading, 1, 1, 1);
        }
        let reading = "あいうかきくさしすたちつなにぬ";
        let chunks = split_reading_chunks(reading, 5, &lexicon, &ConvertOptions::default());
        assert_eq!(chunks[0], "あいう");
        assert_eq!(chunks.concat(), reading);
        assert!(chunks.iter().all(|chunk| !chunk.is_empty()));
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 5));
    }

    #[test]
    fn split_reading_chunks_falls_back_to_utf8_char_boundaries() {
        let lexicon = MemoryLexicon::new();
        let reading = "😀😀😀😀😀😀😀";
        let chunks = split_reading_chunks(reading, 3, &lexicon, &ConvertOptions::default());
        assert_eq!(chunks.concat(), reading);
        assert!(chunks.iter().all(|chunk| !chunk.is_empty()));
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 3));
    }

    #[test]
    fn empty_prefix_constraint_does_not_suppress_chunking_decision() {
        let reading = "𠮷".repeat(ZENZ_MAX_CHUNK_CHARS);
        let input = PromptInput::new(&reading, "");
        let empty_ctx_prompt_tokens =
            ZENZ_SAFE_WINDOW_TOKENS - estimated_output_tokens(&reading) + 1;
        let mut options = ConvertOptions::default();

        let without_prefix = should_convert_in_chunks(
            input,
            PromptFormat::ZenzV3,
            &options,
            empty_ctx_prompt_tokens,
        );
        options.prefix_constraint = Some("");
        let with_empty_prefix = should_convert_in_chunks(
            input,
            PromptFormat::ZenzV3,
            &options,
            empty_ctx_prompt_tokens,
        );
        options.prefix_constraint = Some("既");
        let with_prefix = should_convert_in_chunks(
            input,
            PromptFormat::ZenzV3,
            &options,
            empty_ctx_prompt_tokens,
        );

        assert!(without_prefix);
        assert_eq!(with_empty_prefix, without_prefix);
        assert!(!with_prefix);
    }

    #[test]
    fn zenz_completion_budget_never_overshoots_the_safe_window() {
        let near_full = ZENZ_SAFE_WINDOW_TOKENS - 3;
        assert_eq!(capped_completion_budget("あ", near_full, true), 3);
        assert!(
            near_full + capped_completion_budget("あ", near_full, true) <= ZENZ_SAFE_WINDOW_TOKENS
        );
        assert_eq!(
            capped_completion_budget("あ", ZENZ_SAFE_WINDOW_TOKENS, true),
            1
        );
        assert_eq!(capped_completion_budget("あ", usize::MAX, true), 1);
        assert_eq!(capped_completion_budget("あ", 237, false), 16);
    }

    #[test]
    fn exact_high_priority_dynamic_entry_requires_exact_reading_and_low_cost() {
        let mut options = ConvertOptions::default();
        options.dynamic_entries.push(DynamicEntry {
            reading: "てえてえ".to_owned(),
            surface: "てぇてぇ".to_owned(),
            lid: 1,
            rid: 1,
            cost: 2500,
        });

        assert!(has_exact_high_priority_dynamic_entry("てえてえ", &options));
        assert!(!has_exact_high_priority_dynamic_entry("てえて", &options));
        assert!(!has_exact_high_priority_dynamic_entry(
            "てえてええ",
            &options
        ));

        options.dynamic_entries[0].cost = 2501;
        assert!(!has_exact_high_priority_dynamic_entry("てえてえ", &options));
        options.dynamic_entries[0].cost = -2_000;
        assert!(has_exact_high_priority_dynamic_entry("てえてえ", &options));

        let boosts = HistoryBoosts::from([(("てえてえ".to_owned(), "てぇてぇ".to_owned()), -500)]);
        options.history_boosts = Some(&boosts);
        options.dynamic_entries[0].cost = 2500;
        assert!(has_exact_high_priority_dynamic_entry("てえてえ", &options));
        options.dynamic_entries[0].cost = -2_000;
        assert!(!has_exact_high_priority_dynamic_entry("てえてえ", &options));
    }

    #[test]
    fn exact_high_priority_dynamic_entry_skips_neural_inference() {
        let model = std::env::var_os("KOTOHA_TEST_GGUF")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::PathBuf::from("/usr/lib/mozkey-ibg/models/zenz-v3.2-small-Q5_K_M.gguf")
            });
        if !model.is_file() {
            eprintln!(
                "SKIP exact_high_priority_dynamic_entry_skips_neural_inference: missing model"
            );
            return;
        }

        let mut engine = LlamaEngine::new(crate::engine::LlamaEngineConfig::new(model))
            .expect("open llama model");
        let lexicon = MemoryLexicon::new();
        let reading = "てえてえ";
        let mut options = ConvertOptions::default();
        options.dynamic_entries.push(DynamicEntry {
            reading: reading.to_owned(),
            surface: "てぇてぇ".to_owned(),
            lid: 1,
            rid: 1,
            cost: 2500,
        });

        let conversion = SpeculativeConverter::new(&mut engine, &lexicon, PromptFormat::ZenzV3)
            .convert_with_metadata(
                PromptInput::new(reading, ""),
                PromptFormat::ZenzV3,
                &options,
            )
            .expect("dynamic-entry conversion");

        println!(
            "BENCH dynamic_fast_path_us={:.3} surface={:?}",
            conversion.latency.as_secs_f64() * 1_000_000.0,
            conversion.surface
        );
        assert_eq!(conversion.surface, "てぇてぇ");
        assert_eq!(conversion.rounds, 0);
        assert_eq!(conversion.verify_calls, 0);
        assert_eq!(conversion.total_evaluated_tokens, 0);
        assert!(!conversion.used_oov_fallback);
    }

    #[test]
    fn dynamic_entries_can_define_a_chunk_boundary_within_max_chars() {
        let lexicon = MemoryLexicon::new();
        let reading = "abcdxyz";
        let plain = split_reading_chunks(reading, 5, &lexicon, &ConvertOptions::default());
        let mut options = ConvertOptions::default();
        options.dynamic_entries.push(DynamicEntry {
            reading: "abcd".to_owned(),
            surface: "ABCD".to_owned(),
            lid: 1,
            rid: 1,
            cost: -10_000,
        });
        let dynamic = split_reading_chunks(reading, 5, &lexicon, &options);

        assert_eq!(dynamic[0], "abcd");
        assert_ne!(plain[0], dynamic[0]);
        assert_eq!(dynamic.concat(), reading);
    }

    #[test]
    fn subdivision_halves_multibyte_text_with_progress_and_exact_concatenation() {
        let reading = "𠮷".repeat(9);
        let mut fits = |chunk: &str| -> Result<bool> { Ok(chunk.chars().count() <= 2) };
        let mut chunks = Vec::new();

        subdivide_chunk_until_fit(&reading, &mut fits, &mut chunks).unwrap();

        assert_eq!(chunks.concat(), reading);
        assert!(chunks.iter().all(|chunk| !chunk.is_empty()));
        assert_eq!(
            chunks
                .iter()
                .map(|chunk| chunk.chars().count())
                .collect::<Vec<_>>(),
            vec![2, 2, 2, 1, 2]
        );
    }

    #[test]
    fn zenz_left_context_is_capped_to_the_trained_regime() {
        assert_eq!(ZENZ_MAX_CONTEXT_CHARS, 48);
        assert_eq!(ZENZ_SAFE_WINDOW_TOKENS, 176);
        assert_eq!(ZENZ_MAX_CHUNK_CHARS, 48);
        let long_context = "あ".repeat(200);
        let capped = trim_context_suffix_chars(&long_context, ZENZ_MAX_CONTEXT_CHARS);
        assert_eq!(capped.chars().count(), ZENZ_MAX_CONTEXT_CHARS);
        assert_eq!(capped, &long_context[long_context.len() - 48 * 3..]);
        let short = "みぎがわ";
        assert_eq!(
            trim_context_suffix_chars(short, ZENZ_MAX_CONTEXT_CHARS),
            short
        );
    }

    #[test]
    fn estimated_output_tokens_uses_the_conservative_kana_ratio() {
        assert_eq!(estimated_output_tokens(""), 16);
        assert_eq!(estimated_output_tokens("きょう"), 16);
        assert_eq!(estimated_output_tokens(&"あ".repeat(55)), 66);
    }
}
