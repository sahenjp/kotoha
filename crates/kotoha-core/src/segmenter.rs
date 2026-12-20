//! Bunsetsu boundaries and ranked candidates for independently edited segments.

use crate::lattice::{Context, ConvertOptions, Lattice, LatticeNode, LatticePath};
use crate::lexicon::Lexicon;
use crate::romaji::{RomajiOptions, hira_to_kata, kata_to_hira, romaji_to_hiragana_with_options};
use kototok_core::{PreTokenizerConfig, ScriptClass, classify_char, pretokenize};
use serde::Serialize;
use std::collections::HashSet;
use std::ops::Range;

pub(crate) const DEFAULT_ALTERNATIVES: usize = 24;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Segment {
    pub start: usize,
    pub end: usize,
    pub reading: String,
    pub surface: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SegmentCandidates {
    pub segment: Segment,
    pub candidates: Vec<String>,
}

/// Groups a conversion path into segments. Forced offsets are reading bytes.
pub fn segment_path(
    lexicon: &dyn Lexicon,
    reading: &str,
    path: &LatticePath,
    forced_boundaries: &[usize],
) -> Vec<Segment> {
    groups(lexicon, &path.nodes, forced_boundaries, true, true)
        .map(|range| make_segment(reading, &path.nodes[range]))
        .collect()
}

/// Ranks each segment's alternatives in the context of its neighbors in
/// `path`. The chosen path, script variants, and aligned ASCII are retained.
/// Unless `max_nbest` is set, each segment queries up to 24 lattice paths.
pub fn segment_candidates(
    lexicon: &dyn Lexicon,
    reading: &str,
    path: &LatticePath,
    options: ConvertOptions<'_>,
    raw_for: impl Fn(Range<usize>) -> Option<String>,
) -> Vec<SegmentCandidates> {
    collect_candidates(
        lexicon,
        reading,
        path,
        options.clone(),
        options.forced_boundaries,
        BoundaryInference {
            infer_boundaries: true,
            use_kototok: true,
        },
        raw_for,
    )
}

/// Returns whether a kototok-informed boundary occurs before each node.
///
/// The pretokenizer sees the concatenated conversion surface, while this
/// function projects its token starts back onto lattice-node boundaries. A
/// hiragana start is deliberately not enough for a split: particles,
/// auxiliaries, and okurigana then stay attached to their bunsetsu head.
pub fn kototok_bunsetsu_splits(nodes: &[LatticeNode]) -> Vec<bool> {
    let mut splits = vec![false; nodes.len()];
    if nodes.len() < 2 {
        return splits;
    }

    let mut full_surface = String::new();
    let mut node_offsets = Vec::with_capacity(nodes.len());
    for node in nodes {
        node_offsets.push(full_surface.len());
        full_surface.push_str(&node.surface);
    }
    let token_starts: HashSet<_> = pretokenize(&full_surface, &PreTokenizerConfig::default())
        .into_iter()
        .map(|token| token.start)
        .collect();

    for index in 1..nodes.len() {
        if !token_starts.contains(&node_offsets[index]) {
            continue;
        }
        let Some(right_first) = nodes[index].surface.chars().next() else {
            continue;
        };
        let right_class = classify_char(right_first);
        let content_head = matches!(
            right_class,
            ScriptClass::Kanji
                | ScriptClass::Katakana
                | ScriptClass::AsciiIdent
                | ScriptClass::AsciiDigit
                | ScriptClass::FullwidthAlnum
                | ScriptClass::OtherLetter
        );
        let after_punctuation = nodes[index - 1]
            .surface
            .chars()
            .next_back()
            .is_some_and(|ch| matches!(ch, '、' | '。' | '！' | '？' | ',' | '.'));
        let opening_bracket = matches!(right_first, '「' | '『' | '（' | '(');
        splits[index] = content_head || after_punctuation || opening_bracket;
    }
    splits
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct BoundaryInference {
    pub(crate) infer_boundaries: bool,
    pub(crate) use_kototok: bool,
}

pub(crate) fn collect_candidates(
    lexicon: &dyn Lexicon,
    reading: &str,
    path: &LatticePath,
    options: ConvertOptions<'_>,
    cuts: &[usize],
    boundaries: BoundaryInference,
    raw_for: impl Fn(Range<usize>) -> Option<String>,
) -> Vec<SegmentCandidates> {
    let limit = if options.max_nbest == usize::MAX {
        DEFAULT_ALTERNATIVES
    } else {
        options.max_nbest
    };
    let mut group_ranges: Vec<_> = groups(
        lexicon,
        &path.nodes,
        cuts,
        boundaries.infer_boundaries,
        boundaries.use_kototok,
    )
    .collect();
    if cuts.is_empty() && group_ranges.len() > 1 && has_builtin_candidates(reading) {
        group_ranges.clear();
        group_ranges.push(0..path.nodes.len());
    }
    group_ranges
        .into_iter()
        .map(|range| {
            let segment = make_segment(reading, &path.nodes[range.clone()]);
            let context = Context {
                left_rid: range
                    .start
                    .checked_sub(1)
                    .map(|index| path.nodes[index].rid),
                right_lid: path.nodes.get(range.end).map(|node| node.lid),
            };
            let inner_cuts: Vec<_> = options
                .forced_boundaries
                .iter()
                .copied()
                .filter(|&cut| segment.start < cut && cut < segment.end)
                .map(|cut| cut - segment.start)
                .collect();
            let alternatives = Lattice.convert_with_context(
                lexicon,
                &segment.reading,
                limit,
                ConvertOptions {
                    prefix_constraint: if segment.start == 0 {
                        options.prefix_constraint
                    } else {
                        None
                    },
                    forced_boundaries: &inner_cuts,
                    ..options.clone()
                },
                context,
            );
            let mut candidates = vec![segment.surface.clone()];
            let hira = kata_to_hira(&segment.reading);
            let kata = hira_to_kata(&hira);
            for surface in alternatives
                .into_iter()
                .map(|path| path.surface)
                .chain([hira, kata])
                .chain(raw_for(segment.start..segment.end))
            {
                push_unique_candidate(&mut candidates, surface);
            }
            push_romaji_kana_candidates(
                lexicon,
                &mut candidates,
                &segment,
                &options,
                limit,
                context,
            );
            insert_builtin_candidates(&mut candidates, &segment.reading);
            SegmentCandidates {
                segment,
                candidates,
            }
        })
        .collect()
}

/// Aligns a neural whole-composition surface onto reading-byte segment ranges.
///
/// The constrained lattice path is preferred because it is exact and carries
/// dictionary POS context. If the surface is outside the dictionary, AsymScript
/// chunks are aligned monotonically with their trailing kana as anchors. A
/// `None` result means the caller must keep the whole-sentence fallback.
pub fn align_surface_segments(
    lexicon: &dyn Lexicon,
    reading: &str,
    surface: &str,
    options: ConvertOptions<'_>,
    raw_for: impl Fn(Range<usize>) -> Option<String>,
) -> Option<Vec<SegmentCandidates>> {
    if reading.is_empty() || surface.is_empty() {
        return None;
    }

    let constrained = Lattice.convert_nbest(
        lexicon,
        reading,
        1,
        ConvertOptions {
            prefix_constraint: Some(surface),
            ..options.clone()
        },
    );
    if let Some(path) = constrained.first().filter(|path| path.surface == surface) {
        return Some(collect_candidates(
            lexicon,
            reading,
            path,
            options.clone(),
            options.forced_boundaries,
            BoundaryInference {
                infer_boundaries: true,
                use_kototok: true,
            },
            raw_for,
        ));
    }

    let chunks = asymscript_bunsetsu_chunks(surface);
    if chunks.len() < 2 {
        return None;
    }
    let ranges = align_chunk_ranges(lexicon, reading, &chunks)?;
    if ranges.len() != chunks.len()
        || ranges.first().is_some_and(|range| range.start != 0)
        || ranges
            .last()
            .is_some_and(|range| range.end != reading.len())
        || ranges.windows(2).any(|pair| pair[0].end != pair[1].start)
        || ranges.iter().any(|range| {
            range.is_empty()
                || !reading.is_char_boundary(range.start)
                || !reading.is_char_boundary(range.end)
        })
    {
        return None;
    }

    let limit = if options.max_nbest == usize::MAX {
        DEFAULT_ALTERNATIVES
    } else {
        options.max_nbest
    };
    let mut segments = Vec::with_capacity(chunks.len());
    for (range, chunk_surface) in ranges.into_iter().zip(chunks) {
        let segment = Segment {
            start: range.start,
            end: range.end,
            reading: reading[range.clone()].to_owned(),
            surface: chunk_surface.clone(),
        };
        let alternatives = Lattice.convert_with_context(
            lexicon,
            &segment.reading,
            limit,
            ConvertOptions {
                prefix_constraint: None,
                forced_boundaries: &[],
                ..options.clone()
            },
            Context::default(),
        );
        let hira = kata_to_hira(&segment.reading);
        let kata = hira_to_kata(&hira);
        let mut candidates = vec![chunk_surface];
        for surface in alternatives
            .into_iter()
            .map(|path| path.surface)
            .chain([hira, kata])
            .chain(raw_for(range.clone()))
        {
            push_unique_candidate(&mut candidates, surface);
        }
        push_romaji_kana_candidates(
            lexicon,
            &mut candidates,
            &segment,
            &options,
            limit,
            Context::default(),
        );
        insert_builtin_candidates(&mut candidates, &segment.reading);
        segments.push(SegmentCandidates {
            segment,
            candidates,
        });
    }
    Some(segments)
}

fn push_unique_candidate(candidates: &mut Vec<String>, surface: String) {
    if !candidates.contains(&surface) {
        candidates.push(surface);
    }
}

const BUILTIN_CANDIDATES: &[(&str, &[&str])] = &[
    ("・", &["・", "/", "／"]),
    (
        "きごう",
        &[
            "記号", "※", "→", "←", "↑", "↓", "♥", "★", "☆", "、", "。", "！", "？", "・", "…",
            "「", "」", "『", "』", "（", "）", "【", "】", "〜", "～", "−", "＋", "×", "÷", "±",
            "≠", "≒", "∞", "℃", "％", "＃", "＆", "＠", "〒", "♪", "✓", "⚠",
        ],
    ),
    (
        "えもじ",
        &[
            "絵文字",
            "😀",
            "😊",
            "😂",
            "😍",
            "😭",
            "👍",
            "🙏",
            "🎉",
            "😃",
            "😄",
            "😁",
            "😆",
            "🤣",
            "😘",
            "😢",
            "😡",
            "😅",
            "😴",
            "🥺",
            "😎",
            "🤔",
            "👎",
            "👏",
            "🙌",
            "🤝",
            "💪",
            "💯",
            "🔥",
            "✨",
            "❤️",
            "💔",
            "🌸",
            "🍀",
        ],
    ),
    (
        "はーと",
        &[
            "♥",
            "❤️",
            "❤",
            "💕",
            "💖",
            "💗",
            "💓",
            "💞",
            "💘",
            "💝",
            "ハート",
        ],
    ),
    (
        "やじるし",
        &[
            "→", "←", "↑", "↓", "↔", "↕", "⇒", "⇐", "⇑", "⇓", "➡️", "⬅️", "⬆️", "⬇️", "矢印",
        ],
    ),
    (
        "ほし",
        &["★", "☆", "✩", "✪", "✦", "✧", "✰", "⭐", "🌟", "💫", "星"],
    ),
    (
        "えがお",
        &["😀", "😃", "😄", "😊", "☺️", "☺", "🙂", "😉", "😍", "笑顔"],
    ),
    (
        "かおもじ",
        &[
            "顔文字",
            "＼(^o^)／",
            "(^^)",
            "(*^^*)",
            "(^o^)",
            "(´・ω・`)",
            "(;_;)",
            "m(_ _)m",
            "(T_T)",
            "(ﾟдﾟ)",
            "(^_^;)",
            "orz",
        ],
    ),
    (
        "ぎりしゃ",
        &[
            "α",
            "β",
            "γ",
            "δ",
            "ε",
            "ζ",
            "η",
            "θ",
            "ι",
            "κ",
            "λ",
            "μ",
            "ν",
            "ξ",
            "ο",
            "π",
            "ρ",
            "σ",
            "τ",
            "υ",
            "φ",
            "χ",
            "ψ",
            "ω",
            "Α",
            "Β",
            "Γ",
            "Δ",
            "Σ",
            "Ω",
            "ギリシャ",
        ],
    ),
    (
        "すうがく",
        &[
            "＋", "−", "×", "÷", "±", "∓", "＝", "≠", "≒", "＜", "＞", "≦", "≧", "∞", "∫", "∬",
            "∮", "∑", "∏", "√", "∂", "∇", "π", "Ω", "数学",
        ],
    ),
    (
        "まるすうじ",
        &[
            "①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧", "⑨", "⑩", "⑪", "⑫", "⑬", "⑭", "⑮", "⑯", "⑰",
            "⑱", "⑲", "⑳",
        ],
    ),
    (
        "ろーますうじ",
        &[
            "Ⅰ", "Ⅱ", "Ⅲ", "Ⅳ", "Ⅴ", "Ⅵ", "Ⅶ", "Ⅷ", "Ⅸ", "Ⅹ", "Ⅺ", "Ⅻ", "ⅰ", "ⅱ", "ⅲ", "ⅳ", "ⅴ",
            "ⅵ", "ⅶ", "ⅷ", "ⅸ", "ⅹ", "ⅺ", "ⅻ",
        ],
    ),
    (
        "たんい",
        &[
            "℃", "°C", "°F", "°", "′", "″", "㎝", "㎜", "㎞", "㎡", "㎥", "㏄", "ℓ", "㎎", "g",
            "kg", "mg", "cm", "mm", "km", "m", "L", "％", "‰", "単位",
        ],
    ),
    (
        "かっこ",
        &[
            "()", "（）", "「」", "『』", "【】", "〔〕", "〈〉", "《》", "［］", "[]", "｛｝",
            "{}", "«»", "括弧",
        ],
    ),
    (
        "てんき",
        &[
            "☀", "☀️", "☁", "☁️", "☂", "☔", "☔️", "☃", "⛄", "⛅", "⛈", "⛈️", "🌂", "🌈", "🌤",
            "🌥", "🌦", "🌧", "🌨", "🌩", "🌪", "❄", "❄️", "天気",
        ],
    ),
];

fn direct_builtin_candidates(reading: &str) -> Option<&'static [&'static str]> {
    BUILTIN_CANDIDATES
        .iter()
        .find(|(key, _)| *key == reading)
        .map(|(_, candidates)| *candidates)
}

fn builtin_candidates(reading: &str) -> &'static [&'static str] {
    if let Some(candidates) = direct_builtin_candidates(reading) {
        return candidates;
    }
    if reading
        .chars()
        .any(|ch| matches!(ch, '\u{30a1}'..='\u{30f6}' | 'ヽ' | 'ヾ' | 'ヷ'..='ヺ'))
    {
        let normalized = kata_to_hira(reading);
        return direct_builtin_candidates(&normalized).unwrap_or(&[]);
    }
    &[]
}

fn has_builtin_candidates(reading: &str) -> bool {
    !builtin_candidates(reading).is_empty()
}

fn insert_builtin_candidates(candidates: &mut Vec<String>, reading: &str) {
    let builtins = builtin_candidates(reading);
    if builtins.is_empty() {
        return;
    }
    let mut insert_at = 1.min(candidates.len());
    for &surface in builtins {
        if candidates
            .first()
            .is_some_and(|candidate| candidate == surface)
        {
            continue;
        }
        if let Some(existing) = candidates.iter().position(|candidate| candidate == surface) {
            candidates.remove(existing);
        }
        candidates.insert(insert_at.min(candidates.len()), surface.to_owned());
        insert_at += 1;
    }
}

/// Adds the non-English reading of an ASCII segment's romaji so English-shaped
/// words stay convertible: `ime` also offers `IME`, いめ, and イメ.
///
/// Only readings that keep ASCII bytes are touched, so pure kana segments keep
/// exactly the candidates they had before.
fn push_romaji_kana_candidates(
    lexicon: &dyn Lexicon,
    candidates: &mut Vec<String>,
    segment: &Segment,
    options: &ConvertOptions<'_>,
    limit: usize,
    context: Context,
) {
    let reading = segment.reading.as_str();
    if !reading.bytes().any(|byte| byte.is_ascii_alphabetic())
        || crate::romaji::is_based_number_literal(reading)
    {
        return;
    }
    // An all-lowercase word is also a plausible acronym: `ime` -> `IME`.
    if reading.bytes().all(|byte| byte.is_ascii_lowercase()) {
        push_unique_candidate(candidates, reading.to_ascii_uppercase());
    }
    let kana = romaji_to_hiragana_with_options(
        reading,
        RomajiOptions {
            auto_english_mix: false,
            ..RomajiOptions::default()
        },
    );
    if kana.is_empty() || kana == reading || kana.bytes().all(|byte| byte.is_ascii()) {
        return;
    }
    // A pure kana reading is also a dictionary lookup that may find kanji.
    if !kana.bytes().any(|byte| byte.is_ascii_alphabetic()) {
        for path in Lattice.convert_with_context(
            lexicon,
            &kana,
            limit,
            ConvertOptions {
                prefix_constraint: None,
                forced_boundaries: &[],
                ..options.clone()
            },
            context,
        ) {
            push_unique_candidate(candidates, path.surface);
        }
    }
    push_unique_candidate(candidates, kana.clone());
    push_unique_candidate(candidates, hira_to_kata(&kana));
}

fn make_segment(reading: &str, nodes: &[LatticeNode]) -> Segment {
    let start = nodes[0].start;
    let end = nodes[nodes.len() - 1].end;
    Segment {
        start,
        end,
        reading: reading[start..end].to_owned(),
        surface: nodes.iter().map(|node| node.surface.as_str()).collect(),
    }
}

fn groups<'a>(
    lexicon: &'a dyn Lexicon,
    nodes: &'a [LatticeNode],
    cuts: &'a [usize],
    infer_boundaries: bool,
    use_kototok: bool,
) -> impl Iterator<Item = Range<usize>> + 'a {
    let kototok_splits = if use_kototok {
        kototok_bunsetsu_splits(nodes)
    } else {
        vec![false; nodes.len()]
    };
    let mut start = 0;
    nodes
        .windows(2)
        .enumerate()
        .filter_map(move |(index, pair)| {
            let boundary = index + 1;
            (cuts.contains(&pair[1].start)
                || infer_boundaries
                    && (lexicon.is_segment_boundary(pair[0].rid, pair[1].lid)
                        || kototok_splits[boundary]))
                .then_some(boundary)
        })
        .chain((!nodes.is_empty()).then_some(nodes.len()))
        .map(move |end| {
            let range = start..end;
            start = end;
            range
        })
}

fn asymscript_bunsetsu_chunks(surface: &str) -> Vec<String> {
    let mut chunks: Vec<String> = Vec::new();
    for token in pretokenize(surface, &PreTokenizerConfig::default()) {
        let text = &surface[token.start..token.end];
        let hiragana_only = !text.is_empty()
            && text
                .chars()
                .all(|ch| classify_char(ch) == ScriptClass::Hiragana);
        let can_attach = chunks.last().is_some_and(|previous| {
            !previous
                .chars()
                .next_back()
                .is_some_and(|ch| matches!(ch, '、' | '。' | '！' | '？' | ',' | '.'))
        });
        if hiragana_only && can_attach {
            chunks
                .last_mut()
                .expect("can_attach implies a previous chunk")
                .push_str(text);
        } else {
            chunks.push(text.to_owned());
        }
    }
    chunks
}

fn trailing_kana_anchor(chunk: &str) -> String {
    let suffix: String = chunk
        .chars()
        .rev()
        .take_while(|&ch| {
            matches!(
                classify_char(ch),
                ScriptClass::Hiragana | ScriptClass::Katakana | ScriptClass::ProlongedMark
            )
        })
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    kata_to_hira(&suffix)
}

fn align_chunk_ranges(
    lexicon: &dyn Lexicon,
    reading: &str,
    chunks: &[String],
) -> Option<Vec<Range<usize>>> {
    let mut ranges = Vec::with_capacity(chunks.len());
    let mut failures = HashSet::new();
    search_chunk_ranges(lexicon, reading, chunks, 0, 0, &mut ranges, &mut failures)
        .then_some(ranges)
}

fn search_chunk_ranges(
    lexicon: &dyn Lexicon,
    reading: &str,
    chunks: &[String],
    index: usize,
    cursor: usize,
    ranges: &mut Vec<Range<usize>>,
    failures: &mut HashSet<(usize, usize)>,
) -> bool {
    if index + 1 == chunks.len() {
        if cursor < reading.len() && reading.is_char_boundary(cursor) {
            ranges.push(cursor..reading.len());
            return true;
        }
        return false;
    }
    if !failures.insert((index, cursor)) {
        return false;
    }

    let remaining = chunks.len() - index - 1;
    for end in candidate_chunk_ends(lexicon, reading, cursor, &chunks[index]) {
        if reading[end..].chars().count() < remaining {
            continue;
        }
        ranges.push(cursor..end);
        if search_chunk_ranges(lexicon, reading, chunks, index + 1, end, ranges, failures) {
            return true;
        }
        ranges.pop();
    }
    false
}

fn candidate_chunk_ends(
    lexicon: &dyn Lexicon,
    reading: &str,
    cursor: usize,
    chunk: &str,
) -> Vec<usize> {
    let mut exact_dictionary_ends = HashSet::new();
    let mut dictionary_prefix_len = 0_usize;
    lexicon.visit_prefix_matches(&reading[cursor..], &mut |len, entry| {
        if len == 0 || !reading.is_char_boundary(cursor + len) {
            return;
        }
        if entry.surface == chunk {
            exact_dictionary_ends.insert(cursor + len);
        }
        if !entry.surface.is_empty() && chunk.starts_with(entry.surface) {
            dictionary_prefix_len = dictionary_prefix_len.max(len);
        }
    });
    let anchor = trailing_kana_anchor(chunk);

    let mut ends = Vec::new();
    for (offset, ch) in reading[cursor..].char_indices() {
        let end = cursor + offset + ch.len_utf8();
        let piece = &reading[cursor..end];
        let dictionary_exact = exact_dictionary_ends.contains(&end);
        let kana_anchor =
            !anchor.is_empty() && piece.ends_with(&anchor) && end - cursor >= dictionary_prefix_len;
        if dictionary_exact || kana_anchor {
            ends.push(end);
        }
    }
    ends
}
