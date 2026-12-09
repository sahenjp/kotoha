//! Live composition and explicit candidate selection.

use crate::lattice::{ConvertOptions, Lattice};
use crate::lexicon::Lexicon;
use crate::romaji::{Composition, romaji_to_hiragana};
use crate::segmenter::{DEFAULT_ALTERNATIVES, Segment, SegmentCandidates, collect_candidates};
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
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CommitResult {
    pub text: String,
    pub reading: String,
    pub was_corrected: bool,
}

#[derive(Debug)]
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
        last.ascii == ascii
            && last.literal == literal
            && matches!((&last.raw, &raw), (Some(_), Some(_)) | (None, None))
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
        &self.group.candidates[self.selected]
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

#[derive(Debug, Default)]
pub struct LiveSession {
    revision: u64,
    mode: SessionMode,
    input: Vec<InputRun>,
    composition: Composition,
    segments: Vec<Choice>,
    focus: usize,
    draft: String,
    neural_surface: Option<String>,
}

impl LiveSession {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn view(&self) -> SessionView {
        let mut display_text = self.active_surface();
        display_text.push_str(&self.composition.pending_romaji);

        SessionView {
            revision: self.revision,
            mode: self.mode,
            raw_ascii: self.composition.raw_ascii.clone(),
            reading: self.composition.reading.clone(),
            pending_romaji: self.composition.pending_romaji.clone(),
            segments: self
                .segments
                .iter()
                .map(|choice| Segment {
                    surface: choice.surface().to_owned(),
                    ..choice.group.segment.clone()
                })
                .collect(),
            focused_segment: self.focus,
            candidates: self
                .segments
                .get(self.focus)
                .map(|choice| choice.group.candidates.clone())
                .unwrap_or_default(),
            display_text,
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
            if let Some(last) = self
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
            self.edit(lexicon);
        }
        self.view()
    }

    pub fn backspace(&mut self, lexicon: &dyn Lexicon) -> SessionView {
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
            self.rebuild_input_for_reading_prefix(new_len);
        } else {
            return self.view();
        }
        self.edit(lexicon);
        self.view()
    }

    fn rebuild_input_for_reading_prefix(&mut self, new_len: usize) {
        let new_reading = self.composition.reading[..new_len].to_owned();
        if new_reading.is_empty() {
            self.input.clear();
            return;
        }

        let mut input = Vec::new();
        let mut cursor = 0_usize;
        for range in &self.composition.english_ranges {
            if range.start >= new_len {
                break;
            }
            let start = range.start;
            let end = range.end.min(new_len);
            if start > cursor {
                let raw = self.composition.raw_for(cursor..start);
                push_input_run(&mut input, &new_reading[cursor..start], false, true, raw);
            }
            if end > start {
                let text = &new_reading[start..end];
                push_input_run(&mut input, text, true, true, Some(text.to_owned()));
            }
            cursor = cursor.max(end);
        }
        if cursor < new_len {
            let raw = self.composition.raw_for(cursor..new_len);
            push_input_run(&mut input, &new_reading[cursor..new_len], false, true, raw);
        }
        self.input = input;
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
        let pending = romaji_to_hiragana(&self.composition.pending_romaji);
        let mut text = self.active_surface();
        let was_corrected = text != self.draft;
        text.push_str(&pending);

        let mut reading = std::mem::take(&mut self.composition.reading);
        reading.push_str(&pending);
        self.advance_revision();
        *self = Self {
            revision: self.revision,
            ..Self::default()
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
        if revision != self.revision || self.mode == SessionMode::Direct {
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
        if revision != self.revision || self.mode == SessionMode::Direct || segments.is_empty() {
            return false;
        }
        let active_was_draft = self.active_surface() == self.draft;
        self.segments = segments
            .into_iter()
            .map(|group| Choice { group, selected: 0 })
            .collect();
        self.focus = self.focus.min(self.segments.len().saturating_sub(1));
        self.neural_surface = None;
        if active_was_draft {
            self.draft = self.active_surface();
        }
        true
    }

    fn edit(&mut self, lexicon: &dyn Lexicon) {
        self.mode = if self.input.is_empty() {
            SessionMode::Direct
        } else {
            SessionMode::LiveComposing
        };
        self.focus = 0;
        self.refresh_draft(lexicon, false);
        self.advance_revision();
    }

    fn enter_selection(&mut self, lexicon: &dyn Lexicon) {
        if self.mode == SessionMode::LiveComposing {
            if !self.composition.pending_romaji.is_empty() {
                self.refresh_draft(lexicon, true);
            }
            self.mode = SessionMode::Selecting;
            self.advance_revision();
        }
    }

    fn refresh_draft(&mut self, lexicon: &dyn Lexicon, flush: bool) {
        self.composition = Composition::default();
        for (index, run) in self.input.iter().enumerate() {
            if run.ascii {
                if run.literal {
                    let start = self.composition.reading.len();
                    self.composition.raw_ascii.push_str(&run.text);
                    self.composition.push_kana(&run.text);
                    self.composition
                        .english_ranges
                        .push(start..self.composition.reading.len());
                } else {
                    self.composition
                        .push_ascii(&run.text, index + 1 == self.input.len(), flush);
                }
            } else {
                if let Some(raw) = &run.raw {
                    self.composition.raw_ascii.push_str(raw);
                }
                self.composition.push_kana(&run.text);
            }
        }
        self.neural_surface = None;
        self.rebuild_segments(lexicon, None);
        self.draft = self.active_surface();
    }

    fn rebuild_segments(&mut self, lexicon: &dyn Lexicon, manual_cuts: Option<&[usize]>) {
        let mut cuts: Vec<_> = self
            .composition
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
        let reading = &self.composition.reading;
        self.segments = if reading.is_empty() {
            Vec::new()
        } else {
            Lattice
                .convert_nbest(lexicon, reading, 1, options.clone())
                .first()
                .map(|path| {
                    collect_candidates(
                        lexicon,
                        reading,
                        path,
                        options.clone(),
                        manual_cuts.unwrap_or(&cuts),
                        manual_cuts.is_none(),
                        |range| self.composition.raw_for(range),
                    )
                    .into_iter()
                    .map(|group| Choice { group, selected: 0 })
                    .collect()
                })
                .unwrap_or_default()
        };
        self.focus = self.focus.min(self.segments.len().saturating_sub(1));
    }

    fn move_candidate(&mut self, forward: bool) {
        if self.mode == SessionMode::Selecting
            && let Some(choice) = self.segments.get_mut(self.focus)
        {
            let count = choice.group.candidates.len();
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

    fn advance_revision(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }
}
