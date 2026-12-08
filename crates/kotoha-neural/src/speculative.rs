use std::time::{Duration, Instant};

use kotoha_core::{ConvertOptions, Lattice, Lexicon};

use crate::engine::{LlamaEngine, Result};
use crate::prompt::{PromptFormat, PromptInput};

pub(crate) const ZENZ_SAFE_WINDOW_TOKENS: usize = 240;
pub(crate) const ZENZ_MAX_CHUNK_CHARS: usize = 55;
const MIN_PUNCTUATION_CHUNK_CHARS: usize = 12;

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
        if self.should_convert_in_chunks(input, format, options)? {
            let chunks = split_reading_chunks(input.reading, ZENZ_MAX_CHUNK_CHARS, self.lexicon);
            if chunks.len() > 1 {
                return self.convert_chunked(input, format, options, &chunks);
            }
        }
        self.convert_single_chunk(input, format, options)
    }

    fn should_convert_in_chunks(
        &mut self,
        input: PromptInput<'_>,
        format: PromptFormat,
        options: &ConvertOptions<'_>,
    ) -> Result<bool> {
        if !matches!(format, PromptFormat::ZenzV3 | PromptFormat::KotohaZenz)
            || options.prefix_constraint.is_some()
            || input.reading.chars().count() <= ZENZ_MAX_CHUNK_CHARS
        {
            return Ok(false);
        }
        let empty_context_input = PromptInput {
            context: "",
            ..input
        };
        let empty_ctx_prompt_tokens = self
            .engine
            .tokenize_prompt(empty_context_input, format)?
            .len();
        Ok(
            empty_ctx_prompt_tokens + estimated_output_tokens(input.reading)
                > ZENZ_SAFE_WINDOW_TOKENS,
        )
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
                prefix_constraint: options.prefix_constraint,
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
        let started = Instant::now();
        let zenz_window = matches!(format, PromptFormat::ZenzV3 | PromptFormat::KotohaZenz);
        let est_out = estimated_output_tokens(input.reading);
        let mut prompt_tokens = self.engine.tokenize_prompt(input, format)?;

        if zenz_window
            && prompt_tokens.len() + est_out > ZENZ_SAFE_WINDOW_TOKENS
            && !input.context.is_empty()
        {
            let trimmed_context = self.trim_context_to_safe_window(input, format, est_out)?;
            if trimmed_context != input.context {
                let trimmed_input = PromptInput {
                    context: &trimmed_context,
                    ..input
                };
                prompt_tokens = self.engine.tokenize_prompt(trimmed_input, format)?;
            }
        }

        let stop_tokens = self.engine.stop_tokens_for_prompt(format)?;
        let mut completion_budget = completion_budget(input.reading);
        if zenz_window {
            completion_budget = completion_budget.min(
                ZENZ_SAFE_WINDOW_TOKENS
                    .saturating_sub(prompt_tokens.len())
                    .max(8),
            );
        }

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
            draft_tokens.truncate(completion_budget);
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
                strip_trailing_replacement_chars(&mut accepted_text);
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
                let mut surface = if needs_token_prefix {
                    self.complete_tokens(
                        &prompt_tokens,
                        accepted_tokens,
                        completion_budget,
                        &stop_tokens,
                        format,
                    )?
                } else {
                    strip_trailing_replacement_chars(&mut text);
                    text
                };
                strip_trailing_replacement_chars(&mut surface);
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

    fn trim_context_to_safe_window(
        &mut self,
        input: PromptInput<'_>,
        format: PromptFormat,
        output_tokens: usize,
    ) -> Result<String> {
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
        Ok(trim_context_suffix_chars(input.context, low).to_owned())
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
        strip_trailing_replacement_chars(&mut surface);
        Ok(surface)
    }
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

pub(crate) fn strip_trailing_replacement_chars(text: &mut String) {
    while text.ends_with('\u{FFFD}') {
        text.pop();
    }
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
) -> Vec<&'a str> {
    if reading.is_empty() {
        return vec![reading];
    }
    let max_chars = max_chars.max(1);
    let mut chunks = Vec::new();
    let mut start = 0_usize;
    while start < reading.len() {
        let span = &reading[start..];
        if span.chars().count() <= max_chars {
            chunks.push(span);
            break;
        }
        let boundary = punctuation_chunk_boundary(span, max_chars)
            .or_else(|| lattice_chunk_boundary(span, max_chars, lexicon))
            .unwrap_or_else(|| byte_index_after_chars(span, max_chars));
        let boundary = if boundary == 0 || boundary > span.len() {
            byte_index_after_chars(span, 1)
        } else {
            boundary
        };
        chunks.push(&span[..boundary]);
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

fn lattice_chunk_boundary(span: &str, max_chars: usize, lexicon: &dyn Lexicon) -> Option<usize> {
    let path = Lattice::new()
        .convert_nbest(lexicon, span, 1, ConvertOptions::default())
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
    use kotoha_core::MemoryLexicon;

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
    fn strip_trailing_replacement_chars_only_removes_the_suffix() {
        let mut text = "壱\u{FFFD}弐\u{FFFD}\u{FFFD}".to_owned();
        strip_trailing_replacement_chars(&mut text);
        assert_eq!(text, "壱\u{FFFD}弐");
        let mut clean = "壱弐".to_owned();
        strip_trailing_replacement_chars(&mut clean);
        assert_eq!(clean, "壱弐");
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
            split_reading_chunks("きょうは", 55, &lexicon),
            vec!["きょうは"]
        );
    }

    #[test]
    fn split_reading_chunks_prefers_the_rightmost_clause_punctuation() {
        let lexicon = MemoryLexicon::new();
        let reading = "あいうえお、かきくけこ。さしすせそたちつてと";
        let chunks = split_reading_chunks(reading, 12, &lexicon);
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
        let chunks = split_reading_chunks(reading, 5, &lexicon);
        assert_eq!(chunks[0], "あいう");
        assert_eq!(chunks.concat(), reading);
        assert!(chunks.iter().all(|chunk| !chunk.is_empty()));
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 5));
    }

    #[test]
    fn split_reading_chunks_falls_back_to_utf8_char_boundaries() {
        let lexicon = MemoryLexicon::new();
        let reading = "😀😀😀😀😀😀😀";
        let chunks = split_reading_chunks(reading, 3, &lexicon);
        assert_eq!(chunks.concat(), reading);
        assert!(chunks.iter().all(|chunk| !chunk.is_empty()));
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 3));
    }

    #[test]
    fn estimated_output_tokens_uses_the_conservative_kana_ratio() {
        assert_eq!(estimated_output_tokens(""), 16);
        assert_eq!(estimated_output_tokens("きょう"), 16);
        assert_eq!(estimated_output_tokens(&"あ".repeat(55)), 66);
    }
}
