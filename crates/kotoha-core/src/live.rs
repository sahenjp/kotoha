//! Live composition and explicit candidate selection.

use crate::lattice::{ConvertOptions, DynamicEntry, Lattice};
use crate::lexicon::Lexicon;
use crate::romaji::{
    Composition, RomajiOptions, hira_to_kata, kata_to_hira, romaji_to_hiragana_with_options,
};
use crate::segmenter::{
    BoundaryInference, DEFAULT_ALTERNATIVES, Segment, SegmentCandidates, align_surface_segments,
    collect_candidates,
};
use crate::typo::{
    exact_lookup_exists, generate_typo_correction_candidates_with_baseline,
    is_known_romaji_typo_correction,
};
use serde::Serialize;
use std::ops::Range;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum SessionMode {
    #[default]
    Direct,
    LiveComposing,
    Selecting,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SessionView {
    pub revision: u64,
    pub mode: SessionMode,
    pub raw_ascii: String,
    pub reading: String,
    pub pending_romaji: String,
    pub segments: Vec<Segment>,
    pub focused_segment: usize,
    pub candidates: Vec<String>,
    pub display_text: String,
    pub cursor_char: usize,
    #[serde(default)]
    pub tab_completion: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CommitResult {
    pub text: String,
    pub reading: String,
    pub was_corrected: bool,
}

/// Fine-grained input behavior toggles applied to live composition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionOptions {
    pub romaji: RomajiOptions,
    /// Backspace deletes one committed hiragana unit instead of only one raw letter.
    pub hiragana_backspace: bool,
    /// Use kototok-informed bunsetsu boundaries in addition to dictionary POS rules.
    pub enable_kototok_segmentation: bool,
    /// Append dictionary-backed corrections for common one-key Japanese typos.
    pub enable_typo_correction: bool,
    /// Allow the embedding predictor to feed lightweight completion UI state.
    pub enable_embedding_prediction: bool,
}

impl Default for SessionOptions {
    fn default() -> Self {
        Self {
            romaji: RomajiOptions::default(),
            hiragana_backspace: true,
            enable_kototok_segmentation: true,
            enable_typo_correction: true,
            enable_embedding_prediction: true,
        }
    }
}

#[derive(Debug, Clone)]
struct InputRun {
    text: String,
    ascii: bool,
    literal: bool,
    raw: Option<String>,
}

fn push_input_run(
    input: &mut Vec<InputRun>,
    text: &str,
    ascii: bool,
    literal: bool,
    raw: Option<String>,
) {
    if text.is_empty() {
        return;
    }
    let can_merge = input.last().is_some_and(|last| {
        last.ascii == ascii && last.literal == literal && last.raw.is_none() && raw.is_none()
    });
    if can_merge {
        let last = input.last_mut().expect("checked above");
        last.text.push_str(text);
        if let (Some(left), Some(right)) = (&mut last.raw, raw) {
            left.push_str(&right);
        }
    } else {
        input.push(InputRun {
            text: text.to_owned(),
            ascii,
            literal,
            raw,
        });
    }
}

#[derive(Debug)]
struct Choice {
    group: SegmentCandidates,
    selected: usize,
}

impl Choice {
    fn surface(&self) -> &str {
        self.group
            .candidates
            .get(self.selected)
            .map(String::as_str)
            .unwrap_or(&self.group.segment.surface)
    }

    fn range(&self) -> Range<usize> {
        self.group.segment.start..self.group.segment.end
    }

    fn retain(&mut self, surface: &str) {
        self.selected = self
            .group
            .candidates
            .iter()
            .position(|candidate| candidate == surface)
            .unwrap_or_else(|| {
                self.group.candidates.push(surface.to_owned());
                self.group.candidates.len() - 1
            });
    }
}

fn single_pure_hiragana(reading: &str) -> Option<char> {
    let mut chars = reading.chars();
    let ch = chars.next()?;
    (chars.next().is_none() && ('\u{3041}'..='\u{3096}').contains(&ch)).then_some(ch)
}

pub fn is_live_kana(ch: char) -> bool {
    matches!(ch, 'ぁ'..='ゖ' | 'ァ'..='ヺ' | 'ー')
}

pub fn short_live_kana_reading(reading: &str) -> bool {
    (1..=3).contains(&reading.chars().filter(|&ch| is_live_kana(ch)).count())
}

fn short_live_split_reading(reading: &str, tail_reading: &str) -> bool {
    let count = reading
        .chars()
        .chain(tail_reading.chars())
        .filter(|&ch| is_live_kana(ch))
        .count();
    (1..=3).contains(&count)
}

fn promote_short_kana_literals(choices: &mut [Choice]) {
    for choice in choices {
        let literal = choice.group.segment.reading.clone();
        if let Some(position) = choice
            .group
            .candidates
            .iter()
            .position(|candidate| candidate == &literal)
        {
            let literal = choice.group.candidates.remove(position);
            choice.group.candidates.insert(0, literal);
        } else {
            choice.group.candidates.insert(0, literal);
        }
        choice.selected = 0;
    }
}

fn selecting_converts_single_kana(ch: char) -> bool {
    matches!(ch, 'き' | 'ち' | 'ひ' | 'み' | 'め' | 'ゆ' | 'て')
}

fn select_natural_single_kana(choices: &mut [Choice], whole_reading: &str) {
    if single_pure_hiragana(whole_reading).is_none() || choices.len() != 1 {
        return;
    }
    let choice = &mut choices[0];
    let reading = choice.group.segment.reading.clone();
    let Some(ch) = single_pure_hiragana(&reading) else {
        return;
    };
    if selecting_converts_single_kana(ch) {
        if let Some(position) = choice
            .group
            .candidates
            .iter()
            .position(|candidate| candidate != &reading)
        {
            choice.selected = position;
        }
    } else if let Some(position) = choice
        .group
        .candidates
        .iter()
        .position(|candidate| candidate == &reading)
    {
        choice.selected = position;
    }
}

fn reconstruct_kana_raw(kept_kana: &str, orig_raw: &str) -> Option<String> {
    if orig_raw.is_empty()
        || !orig_raw.bytes().all(|b| b.is_ascii_lowercase())
        || kept_kana.chars().count() != 1
    {
        return None;
    }
    let candidate = if orig_raw.starts_with("sh") {
        "shi"
    } else if orig_raw.starts_with("ch") {
        "chi"
    } else if orig_raw.starts_with("ts") {
        "tsu"
    } else if orig_raw.starts_with("wh") {
        "u"
    } else if orig_raw.starts_with("th") {
        "te"
    } else if orig_raw.starts_with("dh") {
        "de"
    } else if orig_raw.starts_with('j') {
        "ji"
    } else if orig_raw.starts_with('f') {
        "fu"
    } else if orig_raw.starts_with('v') {
        "vu"
    } else {
        match orig_raw.as_bytes()[0] {
            b'k' => "ki",
            b'g' => "gi",
            b's' => "si",
            b'z' => "zi",
            b't' => "ti",
            b'd' => "di",
            b'n' => "ni",
            b'h' => "hi",
            b'b' => "bi",
            b'p' => "pi",
            b'm' => "mi",
            b'r' => "ri",
            b'y' => "i",
            b'w' => "u",
            _ => return None,
        }
    };
    let check = romaji_to_hiragana_with_options(
        candidate,
        RomajiOptions {
            auto_english_mix: false,
            ..RomajiOptions::default()
        },
    );
    (check == kept_kana).then(|| candidate.to_owned())
}

fn input_for_reading_range(composition: &Composition, start: usize, end: usize) -> Vec<InputRun> {
    if start >= end {
        return Vec::new();
    }

    let mut input = Vec::new();
    for (piece, raw, full_raw) in composition.input_units_with_origin(start..end) {
        let text = &composition.reading[piece.clone()];
        let english = composition
            .english_ranges
            .iter()
            .any(|range| piece.start < range.end && range.start < piece.end);
        if english {
            push_input_run(&mut input, text, true, true, Some(text.to_owned()));
        } else {
            let raw = raw.or_else(|| full_raw.and_then(|orig| reconstruct_kana_raw(text, orig)));
            push_input_run(&mut input, text, false, true, raw);
        }
    }
    input
}

fn extend_input_runs(input: &mut Vec<InputRun>, runs: Vec<InputRun>) {
    for run in runs {
        push_input_run(input, &run.text, run.ascii, run.literal, run.raw);
    }
}

fn ascii_text_is_preserved(text: &str, options: RomajiOptions) -> bool {
    let mut composition = Composition::default();
    composition.push_ascii_with_options(text, true, false, options);
    composition.reading == text && composition.pending_romaji.is_empty()
}

fn compose_runs(input: &[InputRun], flush: bool, options: RomajiOptions) -> Composition {
    let mut composition = Composition::default();
    for (index, run) in input.iter().enumerate() {
        if run.ascii {
            if run.literal {
                let start = composition.reading.len();
                composition.raw_ascii.push_str(&run.text);
                composition.push_kana(&run.text);
                composition
                    .english_ranges
                    .push(start..composition.reading.len());
            } else {
                composition.push_ascii_with_options(
                    &run.text,
                    index + 1 == input.len(),
                    flush,
                    options,
                );
            }
        } else {
            composition.push_kana_with_raw(&run.text, run.raw.as_deref());
        }
    }
    composition
}

fn build_segments(
    lexicon: &dyn Lexicon,
    composition: &Composition,
    manual_cuts: Option<&[usize]>,
    use_kototok: bool,
    enable_typo_correction: bool,
) -> Vec<Choice> {
    let mut cuts: Vec<_> = composition
        .english_ranges
        .iter()
        .flat_map(|range| [range.start, range.end])
        .collect();
    cuts.extend_from_slice(manual_cuts.unwrap_or_default());
    let options = ConvertOptions {
        forced_boundaries: &cuts,
        max_nbest: DEFAULT_ALTERNATIVES,
        ..ConvertOptions::default()
    };
    let reading = &composition.reading;
    if reading.is_empty() {
        Vec::new()
    } else {
        Lattice
            .convert_nbest(lexicon, reading, 1, options.clone())
            .first()
            .map(|path| {
                let has_unknown = path.nodes.iter().any(|node| node.is_unknown);
                let mut choices: Vec<_> = collect_candidates(
                    lexicon,
                    reading,
                    path,
                    options.clone(),
                    manual_cuts.unwrap_or(&cuts),
                    BoundaryInference {
                        infer_boundaries: manual_cuts.is_none(),
                        use_kototok,
                    },
                    |range| composition.raw_for(range),
                )
                .into_iter()
                .map(|group| Choice { group, selected: 0 })
                .collect();
                if enable_typo_correction {
                    append_typo_correction_candidates(
                        lexicon,
                        reading,
                        composition.raw_for(0..reading.len()).as_deref(),
                        path.total_cost,
                        has_unknown,
                        options.clone(),
                        &mut choices,
                    );
                }
                choices
            })
            .unwrap_or_default()
    }
}

fn append_typo_correction_candidates(
    lexicon: &dyn Lexicon,
    reading: &str,
    raw_ascii: Option<&str>,
    original_cost: i64,
    original_has_unknown: bool,
    options: ConvertOptions<'_>,
    choices: &mut Vec<Choice>,
) {
    if choices.is_empty() {
        return;
    }
    let corrections = generate_typo_correction_candidates_with_baseline(
        lexicon,
        reading,
        raw_ascii,
        4,
        Some((original_cost, original_has_unknown)),
    );
    if corrections.is_empty() {
        return;
    }
    // Learned fragments can be cheaper than a whole word. Keep clean
    // homophones in order and avoid collapsing ordinary sentences.
    let original_is_exact_word = exact_lookup_exists(lexicon, reading);
    let strong_correction = corrections.iter().any(|(corrected_reading, _, cost)| {
        let statistically_better = original_has_unknown || cost + 1_000 < original_cost;
        is_known_romaji_typo_correction(raw_ascii, corrected_reading)
            || (exact_lookup_exists(lexicon, corrected_reading) || reading.chars().count() <= 8)
                && (!original_is_exact_word || statistically_better)
    });

    if choices.len() != 1 {
        if !strong_correction || !options.forced_boundaries.is_empty() {
            return;
        }
        let original_surface: String = choices.iter().map(Choice::surface).collect();
        let mut candidates = vec![original_surface.clone()];
        for surface in Lattice
            .convert_nbest(lexicon, reading, DEFAULT_ALTERNATIVES, options)
            .into_iter()
            .map(|path| path.surface)
        {
            push_unique_live_candidate(&mut candidates, surface);
        }
        let hira = kata_to_hira(reading);
        push_unique_live_candidate(&mut candidates, hira.clone());
        push_unique_live_candidate(&mut candidates, hira_to_kata(&hira));
        if let Some(raw) = raw_ascii {
            push_unique_live_candidate(&mut candidates, raw.to_owned());
        }
        insert_priority_corrections(&mut candidates, &corrections);
        *choices = vec![Choice {
            group: SegmentCandidates {
                segment: Segment {
                    start: 0,
                    end: reading.len(),
                    reading: reading.to_owned(),
                    surface: original_surface,
                },
                candidates,
            },
            selected: 0,
        }];
        return;
    }

    let choice = &mut choices[0];
    if strong_correction {
        insert_priority_corrections(&mut choice.group.candidates, &corrections);
    } else {
        for (_, surface, _) in &corrections {
            push_unique_live_candidate(&mut choice.group.candidates, surface.clone());
        }
    }
}

fn push_unique_live_candidate(candidates: &mut Vec<String>, surface: String) {
    if !surface.is_empty() && !candidates.iter().any(|item| item == &surface) {
        candidates.push(surface);
    }
}

/// Places statistically strong corrections inside the nine-candidate popup
/// without disturbing the original top candidate. Corrections that already
/// have a visible rank stay there; buried ones move just behind the original.
fn insert_priority_corrections(
    candidates: &mut Vec<String>,
    corrections: &[(String, String, i64)],
) {
    let mut insert_at = 1.min(candidates.len());
    for (_, surface, _) in corrections {
        if surface.is_empty() {
            continue;
        }
        if let Some(existing) = candidates.iter().position(|item| item == surface) {
            if existing < 9 {
                continue;
            }
            candidates.remove(existing);
        }
        candidates.insert(insert_at.min(candidates.len()), surface.clone());
        insert_at += 1;
    }
}

#[derive(Debug, Default)]
pub struct LiveSession {
    options: SessionOptions,
    revision: u64,
    mode: SessionMode,
    input: Vec<InputRun>,
    tail_input: Vec<InputRun>,
    composition: Composition,
    tail_composition: Composition,
    segments: Vec<Choice>,
    tail_segments: Vec<Choice>,
    focus: usize,
    draft: String,
    unified_surface: String,
    neural_surface: Option<String>,
    pre_short_literal_candidates: Option<Vec<Vec<String>>>,
    tab_completion: Option<String>,
}

impl LiveSession {
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a session with explicit input behavior toggles.
    pub fn with_options(options: SessionOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }

    /// Active input behavior toggles.
    pub fn options(&self) -> SessionOptions {
        self.options
    }

    /// Replaces input behavior toggles. The new rules apply to the next edit.
    pub fn set_options(&mut self, options: SessionOptions) {
        self.options = options;
    }

    /// Sets the completion shown for a `Tab` key press.
    pub fn set_tab_completion(&mut self, completion: Option<String>) {
        let completion = completion.filter(|value| !value.is_empty());
        if self.tab_completion != completion {
            self.tab_completion = completion;
            self.advance_revision();
        }
    }

    /// Accepts a completion into the active composition.
    ///
    /// The supplied conversion options may carry caller history and dynamic
    /// entries. A temporary exact dynamic entry is added as a fallback so the
    /// accepted text stays stable even when it is not yet present in the main
    /// dictionary. Returns `false` without editing the session when the
    /// completion cannot be aligned to a reading.
    pub fn accept_tab_completion(
        &mut self,
        lexicon: &dyn Lexicon,
        options: ConvertOptions<'_>,
        completion_reading: Option<&str>,
        completion_surface: &str,
    ) -> bool {
        if completion_surface.is_empty() {
            return false;
        }
        let mut display = self.active_surface();
        display.push_str(&self.composition.pending_romaji);
        display.push_str(&self.tail_surface());
        if display.ends_with(completion_surface)
            || completion_surface
                .strip_prefix(&display)
                .is_some_and(|suffix| display.ends_with(suffix))
        {
            return false;
        }
        let target_reading = match completion_reading {
            Some(reading) if !reading.is_empty() => reading.to_owned(),
            Some(_) => return false,
            None if !self.composition.reading.is_empty() => self.composition.reading.clone(),
            None => return false,
        };

        let mut conversion_options = options;
        if !conversion_options
            .dynamic_entries
            .iter()
            .any(|entry| entry.reading == target_reading && entry.surface == completion_surface)
        {
            conversion_options.dynamic_entries.push(DynamicEntry {
                reading: target_reading.clone(),
                surface: completion_surface.to_owned(),
                lid: 0,
                rid: 0,
                cost: i16::MIN,
            });
        }
        let Some(aligned) = align_surface_segments(
            lexicon,
            &target_reading,
            completion_surface,
            conversion_options,
            |_| None,
        ) else {
            return false;
        };

        self.input.clear();
        push_input_run(&mut self.input, &target_reading, false, true, None);
        self.mode = SessionMode::LiveComposing;
        self.focus = 0;
        self.refresh_draft(lexicon);
        self.segments = aligned
            .into_iter()
            .map(|group| Choice { group, selected: 0 })
            .collect();
        self.focus = self.focus.min(self.segments.len().saturating_sub(1));
        self.neural_surface = None;
        self.pre_short_literal_candidates = None;
        self.draft = self.full_active_surface();
        if !self.tail_input.is_empty() {
            self.unified_surface = self.full_active_surface();
        }
        self.tab_completion = None;
        self.advance_revision();
        true
    }

    pub fn view(&self) -> SessionView {
        let editing_mid_preedit = !self.tail_input.is_empty();
        let pending = &self.composition.pending_romaji;

        let mut raw_ascii = self.composition.raw_ascii.clone();
        let mut reading = self.composition.reading.clone();
        if editing_mid_preedit {
            raw_ascii.push_str(&self.tail_composition.raw_ascii);
            reading.push_str(&self.tail_composition.reading);
        }

        // Show raw reading while editing mid-preedit so the caret moves
        // 1:1 with characters without split-conversion artifacts.
        let (display_text, cursor_char, mut segments) = if editing_mid_preedit {
            let left = self.composition.reading.as_str();
            let right = self.tail_composition.reading.as_str();
            let mut text = String::with_capacity(left.len() + pending.len() + right.len());
            text.push_str(left);
            text.push_str(pending);
            text.push_str(right);
            let cursor = left.chars().count() + pending.chars().count();
            let segment = Segment {
                start: 0,
                end: reading.len(),
                reading: reading.clone(),
                surface: reading.clone(),
            };
            (text, cursor, vec![segment])
        } else {
            let mut text = self.active_surface();
            text.push_str(pending);
            let cursor = text.chars().count();
            let segments = self
                .segments
                .iter()
                .map(|choice| Segment {
                    surface: choice.surface().to_owned(),
                    ..choice.group.segment.clone()
                })
                .collect();
            (text, cursor, segments)
        };

        if !pending.is_empty()
            && let Some(surface) = &self.neural_surface
        {
            segments = vec![Segment {
                start: 0,
                end: reading.len(),
                reading: reading.clone(),
                surface: surface.clone(),
            }];
        }

        SessionView {
            revision: self.revision,
            mode: self.mode,
            raw_ascii,
            reading,
            pending_romaji: pending.clone(),
            segments,
            focused_segment: self.focus,
            candidates: self
                .segments
                .get(self.focus)
                .map(|choice| choice.group.candidates.clone())
                .unwrap_or_default(),
            cursor_char,
            display_text,
            tab_completion: self.tab_completion.clone(),
        }
    }

    pub fn push_ascii(&mut self, ch: char, lexicon: &dyn Lexicon) -> SessionView {
        let mut buffer = [0; 4];
        self.push(ch.encode_utf8(&mut buffer), ch.is_ascii(), lexicon)
    }

    pub fn push_kana(&mut self, text: &str, lexicon: &dyn Lexicon) -> SessionView {
        self.push(text, false, lexicon)
    }

    fn push(&mut self, text: &str, ascii: bool, lexicon: &dyn Lexicon) -> SessionView {
        if !text.is_empty() {
            let recompose_literal = ascii
                && self.input.last().is_some_and(|last| {
                    last.ascii && last.literal && {
                        let mut retyped = last.text.clone();
                        retyped.push_str(text);
                        ascii_text_is_preserved(&retyped, self.options.romaji)
                    }
                });
            if recompose_literal && let Some(last) = self.input.last_mut() {
                last.literal = false;
                last.raw = None;
                last.text.push_str(text);
            } else if let Some(last) = self
                .input
                .last_mut()
                .filter(|last| last.ascii == ascii && !last.literal)
            {
                last.text.push_str(text);
            } else {
                self.input.push(InputRun {
                    text: text.to_owned(),
                    ascii,
                    literal: false,
                    raw: None,
                });
            }
            self.edit_input(lexicon, ascii);
        }
        self.view()
    }

    pub fn backspace(&mut self, lexicon: &dyn Lexicon) -> SessionView {
        if !self.options.hiragana_backspace {
            let input = &mut self.input;
            if let Some(last) = input.last_mut() {
                last.text.pop();
                if last.text.is_empty() {
                    input.pop();
                }
            } else {
                return self.view();
            }
            self.edit_input(lexicon, !self.composition.pending_romaji.is_empty());
            return self.view();
        }
        if !self.composition.pending_romaji.is_empty() {
            if let Some(last) = self.input.last_mut() {
                last.text.pop();
                if last.text.is_empty() {
                    self.input.pop();
                }
            }
        } else if !self.composition.reading.is_empty() {
            let new_len = self
                .composition
                .reading
                .char_indices()
                .next_back()
                .map_or(0, |(index, _)| index);
            if !self.rewrite_backspace_as_raw_edit(new_len) {
                self.rebuild_input_for_reading_prefix(new_len);
            }
        } else {
            return self.view();
        }
        self.edit_input(lexicon, !self.composition.pending_romaji.is_empty());
        self.view()
    }

    fn rewrite_backspace_as_raw_edit(&mut self, new_len: usize) -> bool {
        let old_len = self.composition.reading.len();
        let deleted = &self.composition.reading[new_len..old_len];
        let raw_len = if deleted.is_ascii() {
            deleted.len()
        } else {
            match self.composition.raw_for(new_len..old_len) {
                Some(raw) => raw.len(),
                None => return false,
            }
        };
        let mut input = self.input.clone();
        let Some(last) = input.last_mut() else {
            return false;
        };
        if !last.ascii || last.literal || last.text.len() < raw_len {
            return false;
        }
        last.text.truncate(last.text.len() - raw_len);
        if last.text.is_empty() {
            input.pop();
        }
        let recomposed = compose_runs(&input, false, self.options.romaji);
        if recomposed.reading == self.composition.reading[..new_len]
            && recomposed.pending_romaji.is_empty()
        {
            self.input = input;
            true
        } else {
            false
        }
    }

    fn rebuild_input_for_reading_prefix(&mut self, new_len: usize) {
        self.input = input_for_reading_range(&self.composition, 0, new_len);
    }

    pub fn move_cursor(&mut self, delta: isize, lexicon: &dyn Lexicon) -> SessionView {
        if self.mode != SessionMode::LiveComposing || delta == 0 {
            return self.view();
        }
        let can_move = if delta < 0 {
            !self.composition.reading.is_empty()
        } else {
            !self.tail_input.is_empty()
        };
        if !can_move {
            return self.view();
        }

        if !self.composition.pending_romaji.is_empty() {
            self.refresh_draft(lexicon);
        }
        if delta < 0 {
            self.move_cursor_left(delta.unsigned_abs());
        } else {
            self.move_cursor_right(delta.unsigned_abs());
        }
        self.edit(lexicon);
        self.view()
    }

    fn move_cursor_left(&mut self, count: usize) {
        let reading = &self.composition.reading;
        let mut cut = reading.len();
        for _ in 0..count {
            if cut == 0 {
                break;
            }
            cut = reading[..cut]
                .char_indices()
                .next_back()
                .map_or(0, |(index, _)| index);
        }
        if cut == reading.len() {
            return;
        }

        let end = reading.len();
        let moved = input_for_reading_range(&self.composition, cut, end);
        self.input = input_for_reading_range(&self.composition, 0, cut);
        let mut tail = moved;
        extend_input_runs(&mut tail, std::mem::take(&mut self.tail_input));
        self.tail_input = tail;
    }

    fn move_cursor_right(&mut self, count: usize) {
        let reading = &self.tail_composition.reading;
        let mut cut = 0;
        for _ in 0..count {
            if cut >= reading.len() {
                break;
            }
            cut += reading[cut..]
                .chars()
                .next()
                .expect("nonempty suffix")
                .len_utf8();
        }
        if cut == 0 {
            return;
        }

        let end = reading.len();
        let moved = input_for_reading_range(&self.tail_composition, 0, cut);
        self.tail_input = input_for_reading_range(&self.tail_composition, cut, end);
        extend_input_runs(&mut self.input, moved);
    }

    pub fn cursor_home(&mut self, lexicon: &dyn Lexicon) -> SessionView {
        self.move_cursor(isize::MIN, lexicon)
    }

    pub fn cursor_end(&mut self, lexicon: &dyn Lexicon) -> SessionView {
        self.move_cursor(isize::MAX, lexicon)
    }

    pub fn delete_forward(&mut self, lexicon: &dyn Lexicon) -> SessionView {
        if self.mode != SessionMode::LiveComposing || self.tail_input.is_empty() {
            return self.view();
        }
        let reading = &self.tail_composition.reading;
        let Some(first) = reading.chars().next() else {
            return self.view();
        };
        let start = first.len_utf8();
        let end = reading.len();
        self.tail_input = input_for_reading_range(&self.tail_composition, start, end);
        self.edit(lexicon);
        self.view()
    }

    pub fn convert(&mut self, lexicon: &dyn Lexicon) -> SessionView {
        if self.mode == SessionMode::Selecting {
            return self.next_candidate();
        }
        self.enter_selection(lexicon);
        self.view()
    }

    pub fn next_candidate(&mut self) -> SessionView {
        self.move_candidate(true);
        self.view()
    }

    pub fn prev_candidate(&mut self) -> SessionView {
        self.move_candidate(false);
        self.view()
    }

    pub fn next_segment(&mut self) -> SessionView {
        if self.mode == SessionMode::Selecting && self.focus + 1 < self.segments.len() {
            self.focus += 1;
        }
        self.view()
    }

    pub fn prev_segment(&mut self) -> SessionView {
        if self.mode == SessionMode::Selecting {
            self.focus = self.focus.saturating_sub(1);
        }
        self.view()
    }

    /// Moves the focused segment's right edge by Unicode scalar values.
    /// Neighboring segments retain their boundaries outside the edited range.
    pub fn resize_segment(&mut self, delta_chars: isize, lexicon: &dyn Lexicon) -> SessionView {
        self.enter_selection(lexicon);
        let Some(focused) = self.segments.get(self.focus) else {
            return self.view();
        };
        let range = focused.range();
        let reading = &self.composition.reading;
        let ends: Vec<_> = reading[range.start..]
            .char_indices()
            .map(|(offset, _)| range.start + offset)
            .chain(std::iter::once(reading.len()))
            .collect();
        let current = ends
            .binary_search(&range.end)
            .expect("valid segment boundary");
        let target = current
            .saturating_add_signed(delta_chars)
            .clamp(1, ends.len() - 1);
        let new_end = ends[target];
        if new_end == range.end {
            return self.view();
        }

        let focused_start = range.start;
        let old_choices = std::mem::take(&mut self.segments);
        let mut cuts: Vec<_> = old_choices[..self.focus]
            .iter()
            .map(|choice| choice.range().end)
            .collect();
        cuts.push(new_end);
        cuts.extend(
            old_choices[self.focus + 1..]
                .iter()
                .map(|choice| choice.range().end)
                .filter(|&end| end > new_end),
        );
        self.rebuild_segments(lexicon, Some(&cuts));
        for choice in &mut self.segments {
            let range = choice.range();
            if let Some(previous) = old_choices.iter().find(|old| {
                old.range() == range && (range.end <= focused_start || old.selected != 0)
            }) {
                choice.retain(previous.surface());
            }
        }
        self.neural_surface = None;
        self.advance_revision();
        self.view()
    }

    pub fn commit(&mut self) -> CommitResult {
        let pending =
            romaji_to_hiragana_with_options(&self.composition.pending_romaji, self.options.romaji);
        let editing_mid_preedit = !self.tail_input.is_empty();
        let mut text = if editing_mid_preedit {
            self.unified_surface.clone()
        } else {
            self.active_surface()
        };
        let was_corrected = !editing_mid_preedit && text != self.draft;
        if !editing_mid_preedit {
            text.push_str(&pending);
        }

        let mut reading = std::mem::take(&mut self.composition.reading);
        reading.push_str(&pending);
        if editing_mid_preedit {
            reading.push_str(&self.tail_composition.reading);
            let tail = std::mem::take(&mut self.tail_input);
            extend_input_runs(&mut self.input, tail);
        }
        self.advance_revision();
        *self = Self {
            revision: self.revision,
            ..Self::with_options(self.options)
        };
        CommitResult {
            text,
            reading,
            was_corrected,
        }
    }

    /// Applies an up-to-date whole-composition preview. Segment boundaries
    /// and focus stay in reading coordinates, even when the surface changes
    /// length. A subsequent candidate choice operates on those same segments.
    pub fn apply_neural_result(&mut self, revision: u64, neural_surface: String) -> bool {
        if revision != self.revision
            || self.mode == SessionMode::Direct
            || !self.tail_input.is_empty()
        {
            return false;
        }
        if self.active_surface() == self.draft {
            self.draft.clone_from(&neural_surface);
        }
        self.neural_surface = Some(neural_surface);
        true
    }

    /// Replaces the lattice segmentation with independently editable segments
    /// produced from a neural surface. Unlike a whole-sentence preview, the
    /// aligned surface becomes the native segment text, so segment movement,
    /// resizing, and per-segment candidates keep operating on the AI output.
    pub fn apply_aligned_neural_segments(
        &mut self,
        revision: u64,
        segments: Vec<SegmentCandidates>,
    ) -> bool {
        if revision != self.revision
            || self.mode == SessionMode::Direct
            || segments.is_empty()
            || !self.tail_input.is_empty()
        {
            return false;
        }
        let active_was_draft = self.active_surface() == self.draft;
        self.segments = segments
            .into_iter()
            .map(|group| Choice { group, selected: 0 })
            .collect();
        self.focus = self.focus.min(self.segments.len().saturating_sub(1));
        self.neural_surface = None;
        self.pre_short_literal_candidates = None;
        if active_was_draft {
            self.draft = self.active_surface();
        }
        true
    }

    fn edit(&mut self, lexicon: &dyn Lexicon) {
        self.edit_input(lexicon, false);
    }

    fn edit_input(&mut self, lexicon: &dyn Lexicon, romaji_edit: bool) {
        let preserve_prefix =
            romaji_edit && self.mode == SessionMode::LiveComposing && self.tail_input.is_empty();
        self.tab_completion = None;
        self.mode = if self.input.is_empty() && self.tail_input.is_empty() {
            SessionMode::Direct
        } else {
            SessionMode::LiveComposing
        };
        self.focus = 0;
        let next = compose_runs(&self.input, false, self.options.romaji);
        // A pending consonant can also resolve a preceding n or doubled consonant.
        // Preserve the converted prefix and display any newly resolved kana.
        if preserve_prefix
            && !next.pending_romaji.is_empty()
            && let Some(extra) = next.reading.strip_prefix(&self.composition.reading)
        {
            if !extra.is_empty() {
                let mut stable = self.active_surface();
                stable.push_str(extra);
                self.draft.clone_from(&stable);
                self.neural_surface = Some(stable);
            }
            let changed = self.composition.reading != next.reading;
            self.composition = next;
            if changed {
                self.rebuild_segments(lexicon, None);
            }
        } else {
            self.composition = next;
            self.refresh_segments(lexicon);
        }
        self.advance_revision();
    }

    fn merge_tail_into_input(&mut self, lexicon: &dyn Lexicon) {
        if self.tail_input.is_empty() {
            return;
        }
        let tail = std::mem::take(&mut self.tail_input);
        extend_input_runs(&mut self.input, tail);
        self.edit(lexicon);
    }

    fn enter_selection(&mut self, lexicon: &dyn Lexicon) {
        self.merge_tail_into_input(lexicon);
        if self.mode == SessionMode::LiveComposing {
            if !self.composition.pending_romaji.is_empty() {
                self.refresh_draft(lexicon);
            }
            self.mode = SessionMode::Selecting;
            if short_live_kana_reading(&self.composition.reading)
                && let Some(candidates) = self.pre_short_literal_candidates.take()
            {
                for (choice, candidates) in self.segments.iter_mut().zip(candidates) {
                    choice.group.candidates = candidates;
                    choice.selected = 0;
                }
            }
            select_natural_single_kana(&mut self.segments, &self.composition.reading);
            self.draft = self.full_active_surface();
            self.advance_revision();
        }
    }

    fn refresh_draft(&mut self, lexicon: &dyn Lexicon) {
        self.composition = compose_runs(&self.input, true, self.options.romaji);
        self.refresh_segments(lexicon);
    }

    fn refresh_segments(&mut self, lexicon: &dyn Lexicon) {
        self.tail_composition = compose_runs(&self.tail_input, true, self.options.romaji);
        self.neural_surface = None;
        self.rebuild_segments(lexicon, None);
        self.rebuild_tail_segments(lexicon);
        self.draft = self.full_active_surface();
        self.unified_surface = if self.tail_input.is_empty() {
            String::new()
        } else {
            let mut merged = self.input.clone();
            extend_input_runs(&mut merged, self.tail_input.clone());
            let composition = compose_runs(&merged, false, self.options.romaji);
            let mut segments = build_segments(
                lexicon,
                &composition,
                None,
                self.options.enable_kototok_segmentation,
                self.options.enable_typo_correction,
            );
            if self.mode == SessionMode::LiveComposing
                && short_live_kana_reading(&composition.reading)
            {
                promote_short_kana_literals(&mut segments);
            }
            segments.iter().map(Choice::surface).collect()
        };
    }

    fn rebuild_segments(&mut self, lexicon: &dyn Lexicon, manual_cuts: Option<&[usize]>) {
        self.segments = build_segments(
            lexicon,
            &self.composition,
            manual_cuts,
            self.options.enable_kototok_segmentation,
            self.options.enable_typo_correction,
        );
        if self.mode == SessionMode::LiveComposing
            && short_live_split_reading(&self.composition.reading, &self.tail_composition.reading)
        {
            self.pre_short_literal_candidates = Some(
                self.segments
                    .iter()
                    .map(|choice| choice.group.candidates.clone())
                    .collect(),
            );
            promote_short_kana_literals(&mut self.segments);
        } else {
            self.pre_short_literal_candidates = None;
        }
        self.focus = self.focus.min(self.segments.len().saturating_sub(1));
    }

    fn rebuild_tail_segments(&mut self, lexicon: &dyn Lexicon) {
        self.tail_segments = build_segments(
            lexicon,
            &self.tail_composition,
            None,
            self.options.enable_kototok_segmentation,
            self.options.enable_typo_correction,
        );
        if self.mode == SessionMode::LiveComposing
            && short_live_split_reading(&self.composition.reading, &self.tail_composition.reading)
        {
            promote_short_kana_literals(&mut self.tail_segments);
        }
    }

    fn move_candidate(&mut self, forward: bool) {
        if self.mode == SessionMode::Selecting
            && let Some(choice) = self.segments.get_mut(self.focus)
        {
            let count = choice.group.candidates.len();
            if count == 0 {
                return;
            }
            let old = choice.selected;
            choice.selected = if forward {
                (old + 1) % count
            } else {
                (old + count - 1) % count
            };
            if choice.selected != old || self.neural_surface.is_some() {
                self.neural_surface = None;
                self.advance_revision();
            }
        }
    }

    fn active_surface(&self) -> String {
        self.neural_surface
            .clone()
            .unwrap_or_else(|| self.segments.iter().map(Choice::surface).collect())
    }

    fn tail_surface(&self) -> String {
        self.tail_segments.iter().map(Choice::surface).collect()
    }

    fn full_active_surface(&self) -> String {
        let mut surface = self.active_surface();
        surface.push_str(&self.tail_surface());
        surface
    }

    fn advance_revision(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }
}
