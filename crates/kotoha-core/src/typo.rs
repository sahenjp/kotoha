//! Typo-tolerant romaji normalization and dictionary-backed kana correction.

use crate::lattice::{ConvertOptions, Lattice};
use crate::lexicon::Lexicon;
use crate::romaji::romaji_to_hiragana;
use std::collections::HashSet;

const MAX_ROMAJI_VARIANTS: usize = 6;
const MAX_GENERATED_ROMAJI: usize = 32;
const MAX_KANA_NEIGHBORS: usize = 96;
const SIGNIFICANT_COST_MARGIN: i64 = 1_000;

/// Generates the normal conversion followed by a few plausible typo-corrected
/// readings. Returned readings are hiragana/ASCII in the same form produced by
/// the romaji composer, so callers can feed them directly to the lattice.
pub fn normalize_romaji_typos(raw_ascii: &str) -> Vec<String> {
    let exact = romaji_to_hiragana(raw_ascii);
    let mut output = vec![exact];
    if raw_ascii.is_empty() || !raw_ascii.is_ascii() || raw_ascii.len() > 48 {
        return output;
    }

    let lower = raw_ascii.to_ascii_lowercase();
    for (inputs, corrections) in COMMON_PHRASE_TYPOS {
        if inputs.contains(&lower.as_str()) {
            for correction in *corrections {
                push_unique_string(&mut output, (*correction).to_owned());
            }
            break;
        }
    }

    let mut variants = Vec::new();
    let mut seen = HashSet::from([lower.clone()]);
    let mut push_variant = |variant: String, variants: &mut Vec<String>| {
        if variants.len() < MAX_GENERATED_ROMAJI && seen.insert(variant.clone()) {
            variants.push(variant);
        }
    };

    for (pattern, replacement) in [
        ("nnci", "n'nichi"),
        ("nnti", "n'niti"),
        ("ci", "chi"),
        ("si", "shi"),
        ("syo", "sho"),
        ("sho", "syo"),
        ("hu", "fu"),
        ("zi", "ji"),
    ] {
        if let Some(position) = lower.find(pattern) {
            let mut variant = lower.clone();
            variant.replace_range(position..position + pattern.len(), replacement);
            push_variant(variant, &mut variants);
        }
    }

    let bytes = lower.as_bytes();
    if bytes.len() > 2 && bytes[0] == bytes[1] && bytes[0].is_ascii_alphabetic() {
        push_variant(lower[1..].to_owned(), &mut variants);
    }
    for index in 1..bytes.len().saturating_sub(1) {
        if bytes[index] == bytes[index + 1]
            && bytes[index].is_ascii_alphabetic()
            && bytes[index] != b'n'
        {
            let mut variant = lower.clone();
            variant.remove(index);
            push_variant(variant, &mut variants);
        }
    }
    for index in 0..bytes.len().saturating_sub(1) {
        if bytes[index] == b'n' && bytes[index + 1] == b'n' {
            let mut variant = lower.clone();
            variant.insert(index + 1, '\'');
            push_variant(variant, &mut variants);
            break;
        }
    }

    let mut transpositions = Vec::new();
    for index in 0..bytes.len().saturating_sub(1) {
        if bytes[index] == bytes[index + 1]
            || !bytes[index].is_ascii_alphabetic()
            || !bytes[index + 1].is_ascii_alphabetic()
        {
            continue;
        }
        let variant = lower.clone();
        let mut bytes_variant = variant.into_bytes();
        bytes_variant.swap(index, index + 1);
        if let Ok(variant) = String::from_utf8(bytes_variant)
            && seen.insert(variant.clone())
        {
            if lower.len() <= 4 {
                push_unique_string(&mut output, variant.clone());
            }
            transpositions.push(variant);
        }
    }
    variants.extend(transpositions);

    let mut scored: Vec<_> = variants
        .into_iter()
        .map(|variant| {
            let reading = romaji_to_hiragana(&variant);
            let ascii_left = reading
                .bytes()
                .filter(|byte| byte.is_ascii_alphabetic())
                .count();
            (ascii_left, variant, reading)
        })
        .collect();
    scored.sort_by(
        |(left_ascii, left_variant, _), (right_ascii, right_variant, _)| {
            left_ascii
                .cmp(right_ascii)
                .then_with(|| left_variant.cmp(right_variant))
        },
    );
    for (_, _, reading) in scored {
        push_unique_string(&mut output, reading);
        if output.len() >= MAX_ROMAJI_VARIANTS {
            break;
        }
    }
    output.truncate(MAX_ROMAJI_VARIANTS);
    output
}

fn push_unique_string(values: &mut Vec<String>, value: String) {
    if !values.contains(&value) {
        values.push(value);
    }
}

const COMMON_PHRASE_TYPOS: &[(&[&str], &[&str])] = &[
    (
        &[
            "konnciha",
            "konnitiha",
            "konnichiha",
            "konnitiwa",
            "konnichiwa",
            "konitiha",
        ],
        &["こんにちは"],
    ),
    (&["kkonnitiha"], &["こんいちは", "こんにちは"]),
    (&["arigtaou", "arigatuo", "arigatoo"], &["ありがとう"]),
    (&["gozaimau", "gozaimsau"], &["ございます"]),
    (&["ohyaou", "ohayuo", "ohayoo"], &["おはよう"]),
    (
        &["yorosiku", "yoroshku", "yorisiku", "yorokusi"],
        &["よろしく"],
    ),
    (
        &["otsukaresama", "otukaresama"],
        &["お疲れ様", "おつかれさま"],
    ),
];

/// Returns dictionary-backed single-edit corrections as
/// `(corrected_reading, converted_surface, lattice_cost)` tuples.
pub fn generate_kana_typo_candidates(
    lexicon: &dyn Lexicon,
    reading: &str,
    max_candidates: usize,
) -> Vec<(String, String, i64)> {
    generate_kana_typo_candidates_with_baseline(lexicon, reading, max_candidates, None)
}

pub(crate) fn generate_kana_typo_candidates_with_baseline(
    lexicon: &dyn Lexicon,
    reading: &str,
    max_candidates: usize,
    baseline: Option<(i64, bool)>,
) -> Vec<(String, String, i64)> {
    let char_count = reading.chars().count();
    if max_candidates == 0
        || !(2..=16).contains(&char_count)
        || !reading.chars().all(is_hiragana_char)
    {
        return Vec::new();
    }

    let neighbors = generate_kana_neighbors(reading);
    if neighbors.is_empty() {
        return Vec::new();
    }

    let (original_cost, original_has_unknown) = baseline.unwrap_or_else(|| {
        let original_path = Lattice
            .convert_nbest(lexicon, reading, 1, ConvertOptions::default())
            .into_iter()
            .next();
        (
            original_path
                .as_ref()
                .map_or(i64::MAX / 4, |path| path.total_cost),
            original_path
                .as_ref()
                .is_none_or(|path| path.nodes.iter().any(|node| node.is_unknown)),
        )
    });

    let mut exact_hits = Vec::new();
    let mut segmented = Vec::new();
    for candidate in neighbors {
        if exact_lookup_exists(lexicon, &candidate) {
            exact_hits.push((candidate, true));
        } else {
            segmented.push((candidate, false));
        }
    }

    let evaluation_budget = (max_candidates.saturating_mul(4)).clamp(4, 24);
    let ordered = exact_hits
        .into_iter()
        .chain(segmented)
        .take(evaluation_budget);
    let mut corrections = Vec::new();
    for (candidate_reading, exact_hit) in ordered {
        let Some(path) = Lattice
            .convert_nbest(lexicon, &candidate_reading, 1, ConvertOptions::default())
            .into_iter()
            .next()
        else {
            continue;
        };
        if path.nodes.iter().any(|node| node.is_unknown) {
            continue;
        }
        let significantly_better = path.total_cost + SIGNIFICANT_COST_MARGIN < original_cost;
        if !(exact_hit || original_has_unknown || significantly_better) {
            continue;
        }
        corrections.push((candidate_reading, path.surface, path.total_cost));
        if corrections.len() >= max_candidates {
            break;
        }
    }

    corrections.sort_by(|left, right| {
        left.2
            .cmp(&right.2)
            .then_with(|| left.0.cmp(&right.0))
            .then_with(|| left.1.cmp(&right.1))
    });
    corrections.truncate(max_candidates);
    corrections
}

/// Returns typo corrections considering both the composed kana reading and the
/// original romaji keys. The romaji path is what reaches transposed or missing
/// letters before they become kana (`arigtaou` -> `ありがとう`); the kana path
/// covers small-kana, dakuten, and ordering mistakes after composition.
pub(crate) fn generate_typo_correction_candidates_with_baseline(
    lexicon: &dyn Lexicon,
    reading: &str,
    raw_ascii: Option<&str>,
    max_candidates: usize,
    baseline: Option<(i64, bool)>,
) -> Vec<(String, String, i64)> {
    let mut corrections =
        generate_kana_typo_candidates_with_baseline(lexicon, reading, max_candidates, baseline);
    if max_candidates == 0 {
        return corrections;
    }

    let Some(raw_ascii) = raw_ascii else {
        corrections.truncate(max_candidates);
        return corrections;
    };
    if raw_ascii.is_empty() || !raw_ascii.is_ascii() || raw_ascii.len() > 48 {
        corrections.truncate(max_candidates);
        return corrections;
    }

    let (original_cost, original_has_unknown) = baseline.unwrap_or_else(|| {
        let original_path = Lattice
            .convert_nbest(lexicon, reading, 1, ConvertOptions::default())
            .into_iter()
            .next();
        (
            original_path
                .as_ref()
                .map_or(i64::MAX / 4, |path| path.total_cost),
            original_path
                .as_ref()
                .is_none_or(|path| path.nodes.iter().any(|node| node.is_unknown)),
        )
    });

    for corrected_reading in normalize_romaji_typos(raw_ascii).into_iter().skip(1) {
        if corrected_reading == reading
            || corrected_reading.chars().count() > 16
            || !corrected_reading.chars().all(is_hiragana_char)
            || corrections
                .iter()
                .any(|(existing_reading, _, _)| existing_reading == &corrected_reading)
        {
            continue;
        }
        let Some(path) = Lattice
            .convert_nbest(lexicon, &corrected_reading, 1, ConvertOptions::default())
            .into_iter()
            .next()
        else {
            continue;
        };
        if path.nodes.iter().any(|node| node.is_unknown) {
            continue;
        }
        let significantly_better = path.total_cost + SIGNIFICANT_COST_MARGIN < original_cost;
        let known = is_known_romaji_typo_correction(Some(raw_ascii), &corrected_reading);
        if !(known || original_has_unknown || significantly_better) {
            continue;
        }
        if !path.surface.is_empty()
            && !corrections
                .iter()
                .any(|(_, existing_surface, _)| existing_surface == &path.surface)
        {
            corrections.push((corrected_reading, path.surface, path.total_cost));
        }
    }

    // A learned fragment can make a split path cheaper than an exact word
    // even for the corrected reading. Keep the word's own spelling available.
    if !exact_lookup_exists(lexicon, reading) {
        let mut words = Vec::new();
        for (candidate, _, _) in &corrections {
            lexicon.visit_prefix_matches(candidate, &mut |len, entry| {
                if len == candidate.len() && !entry.surface.is_empty() {
                    words.push((
                        candidate.clone(),
                        entry.surface.to_owned(),
                        i64::from(entry.cost),
                    ));
                }
            });
        }
        words.sort_by_key(|item| item.2);
        words.truncate(3);
        for word in words {
            if !corrections.iter().any(|item| item.1 == word.1) {
                corrections.push(word);
            }
        }
    }
    corrections.sort_by_key(|(candidate, _, cost)| {
        (
            !is_known_romaji_typo_correction(Some(raw_ascii), candidate),
            *cost,
        )
    });
    corrections.truncate(max_candidates);
    corrections
}

/// Whether this corrected reading comes from an explicit high-confidence
/// romaji typo rule rather than a speculative adjacent-key rewrite.
pub(crate) fn is_known_romaji_typo_correction(
    raw_ascii: Option<&str>,
    corrected_reading: &str,
) -> bool {
    let Some(raw_ascii) = raw_ascii else {
        return false;
    };
    COMMON_PHRASE_TYPOS.iter().any(|(inputs, corrections)| {
        inputs
            .iter()
            .any(|input| input.eq_ignore_ascii_case(raw_ascii))
            && corrections.contains(&corrected_reading)
    })
}

pub(crate) fn exact_lookup_exists(lexicon: &dyn Lexicon, reading: &str) -> bool {
    let byte_len = reading.len();
    let mut found = false;
    lexicon.visit_prefix_matches(reading, &mut |len, entry| {
        if len == byte_len && !entry.surface.is_empty() {
            found = true;
        }
    });
    found
}

fn generate_kana_neighbors(reading: &str) -> Vec<String> {
    let chars: Vec<char> = reading.chars().collect();
    let mut seen = HashSet::from([reading.to_owned()]);
    let mut output = Vec::new();
    let mut push = |candidate: String, output: &mut Vec<String>| {
        if output.len() < MAX_KANA_NEIGHBORS && seen.insert(candidate.clone()) {
            output.push(candidate);
        }
    };

    for index in 0..chars.len() {
        for replacement in dakuten_variants(chars[index]) {
            if *replacement == chars[index] {
                continue;
            }
            let mut candidate = chars.clone();
            candidate[index] = *replacement;
            push(candidate.into_iter().collect(), &mut output);
        }
    }

    for index in 0..chars.len().saturating_sub(1) {
        if chars[index] == chars[index + 1] {
            continue;
        }
        let mut candidate = chars.clone();
        candidate.swap(index, index + 1);
        push(candidate.into_iter().collect(), &mut output);
    }

    for index in 0..chars.len() {
        for replacement in small_kana_variants(chars[index]) {
            if *replacement == chars[index] {
                continue;
            }
            let mut candidate = chars.clone();
            candidate[index] = *replacement;
            push(candidate.into_iter().collect(), &mut output);
        }
    }

    for index in 1..chars.len() {
        if accepts_small_tsu_before(chars[index]) {
            let mut candidate = chars.clone();
            candidate.insert(index, 'っ');
            push(candidate.into_iter().collect(), &mut output);
        }
    }
    for index in 0..chars.len() {
        if matches!(chars[index], 'っ' | 'ゃ' | 'ゅ' | 'ょ') {
            let mut candidate = chars.clone();
            candidate.remove(index);
            push(candidate.into_iter().collect(), &mut output);
        }
    }
    output
}

fn is_hiragana_char(ch: char) -> bool {
    ('\u{3041}'..='\u{3096}').contains(&ch)
}

fn accepts_small_tsu_before(ch: char) -> bool {
    matches!(
        ch,
        'か' | 'き'
            | 'く'
            | 'け'
            | 'こ'
            | 'が'
            | 'ぎ'
            | 'ぐ'
            | 'げ'
            | 'ご'
            | 'さ'
            | 'し'
            | 'す'
            | 'せ'
            | 'そ'
            | 'ざ'
            | 'じ'
            | 'ず'
            | 'ぜ'
            | 'ぞ'
            | 'た'
            | 'ち'
            | 'つ'
            | 'て'
            | 'と'
            | 'だ'
            | 'ぢ'
            | 'づ'
            | 'で'
            | 'ど'
            | 'は'
            | 'ひ'
            | 'ふ'
            | 'へ'
            | 'ほ'
            | 'ば'
            | 'び'
            | 'ぶ'
            | 'べ'
            | 'ぼ'
            | 'ぱ'
            | 'ぴ'
            | 'ぷ'
            | 'ぺ'
            | 'ぽ'
            | 'ま'
            | 'み'
            | 'む'
            | 'め'
            | 'も'
            | 'や'
            | 'ゆ'
            | 'よ'
            | 'ら'
            | 'り'
            | 'る'
            | 'れ'
            | 'ろ'
    )
}

fn dakuten_variants(ch: char) -> &'static [char] {
    match ch {
        'か' | 'が' => &['か', 'が'],
        'き' | 'ぎ' => &['き', 'ぎ'],
        'く' | 'ぐ' => &['く', 'ぐ'],
        'け' | 'げ' => &['け', 'げ'],
        'こ' | 'ご' => &['こ', 'ご'],
        'さ' | 'ざ' => &['さ', 'ざ'],
        'し' | 'じ' => &['し', 'じ'],
        'す' | 'ず' => &['す', 'ず'],
        'せ' | 'ぜ' => &['せ', 'ぜ'],
        'そ' | 'ぞ' => &['そ', 'ぞ'],
        'た' | 'だ' => &['た', 'だ'],
        'ち' | 'ぢ' => &['ち', 'ぢ'],
        'つ' | 'づ' => &['つ', 'づ'],
        'て' | 'で' => &['て', 'で'],
        'と' | 'ど' => &['と', 'ど'],
        'は' | 'ば' | 'ぱ' => &['は', 'ば', 'ぱ'],
        'ひ' | 'び' | 'ぴ' => &['ひ', 'び', 'ぴ'],
        'ふ' | 'ぶ' | 'ぷ' => &['ふ', 'ぶ', 'ぷ'],
        'へ' | 'べ' | 'ぺ' => &['へ', 'べ', 'ぺ'],
        'ほ' | 'ぼ' | 'ぽ' => &['ほ', 'ぼ', 'ぽ'],
        'う' | 'ゔ' => &['う', 'ゔ'],
        _ => &[],
    }
}

fn small_kana_variants(ch: char) -> &'static [char] {
    match ch {
        'つ' | 'っ' => &['つ', 'っ'],
        'や' | 'ゃ' => &['や', 'ゃ'],
        'ゆ' | 'ゅ' => &['ゆ', 'ゅ'],
        'よ' | 'ょ' => &['よ', 'ょ'],
        'あ' | 'ぁ' => &['あ', 'ぁ'],
        'い' | 'ぃ' => &['い', 'ぃ'],
        'う' | 'ぅ' => &['う', 'ぅ'],
        'え' | 'ぇ' => &['え', 'ぇ'],
        'お' | 'ぉ' => &['お', 'ぉ'],
        _ => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexicon::MemoryLexicon;
    use std::hint::black_box;
    use std::time::Instant;

    #[test]
    fn romaji_typos_keep_exact_first_and_include_common_corrections() {
        for (raw, expected) in [
            ("konnciha", "こんにちは"),
            ("konnitiha", "こんにちは"),
            ("arigtaou", "ありがとう"),
            ("ohyaou", "おはよう"),
            ("yorosiku", "よろしく"),
        ] {
            let variants = normalize_romaji_typos(raw);
            assert_eq!(variants[0], romaji_to_hiragana(raw));
            assert!(
                variants.iter().any(|variant| variant == expected),
                "{raw}: {variants:?} must contain {expected}"
            );
            assert!(variants.len() <= MAX_ROMAJI_VARIANTS);
        }

        let variants = normalize_romaji_typos("kkonnitiha");
        assert!(variants.contains(&"こんいちは".to_owned()));
        assert!(variants.contains(&"こんにちは".to_owned()));
        let variants = normalize_romaji_typos("teh");
        assert!(variants.len() <= MAX_ROMAJI_VARIANTS);
        assert!(variants.contains(&"the".to_owned()), "{variants:?}");
        let variants = normalize_romaji_typos("ta");
        assert!(variants.contains(&"at".to_owned()), "{variants:?}");
    }

    #[test]
    fn kana_typo_candidates_find_dakuten_transposition_and_small_kana_corrections() {
        let mut lexicon = MemoryLexicon::new();
        for (reading, surface) in [
            ("ありがとう", "有難う"),
            ("よろしく", "宜しく"),
            ("やっぱり", "やっぱり"),
            ("いっぱい", "一杯"),
            ("きょう", "今日"),
            ("しゃしん", "写真"),
            ("ちゅう", "中"),
        ] {
            lexicon.insert(reading, surface, 1, 1, 0);
        }

        let corrections = generate_kana_typo_candidates(&lexicon, "ありがうと", 4);
        assert!(
            corrections
                .iter()
                .any(|(reading, surface, _)| reading == "ありがとう" && surface == "有難う"),
            "{corrections:?}"
        );
        let corrections = generate_kana_typo_candidates(&lexicon, "よろくし", 4);
        assert!(corrections.iter().any(|item| item.0 == "よろしく"));
        let corrections = generate_kana_typo_candidates(&lexicon, "やぱり", 4);
        assert!(corrections.iter().any(|item| item.0 == "やっぱり"));
        let corrections = generate_kana_typo_candidates(&lexicon, "いつぱい", 4);
        assert!(corrections.iter().any(|item| item.0 == "いっぱい"));
        let corrections = generate_kana_typo_candidates(&lexicon, "きよう", 4);
        assert!(corrections.iter().any(|item| item.0 == "きょう"));
        let corrections = generate_kana_typo_candidates(&lexicon, "しやしん", 4);
        assert!(corrections.iter().any(|item| item.0 == "しゃしん"));
        let corrections = generate_kana_typo_candidates(&lexicon, "ちゆう", 4);
        assert!(corrections.iter().any(|item| item.0 == "ちゅう"));
    }

    #[test]
    fn kana_typo_candidates_reject_non_dictionary_noise_and_stay_fast() {
        let mut lexicon = MemoryLexicon::new();
        lexicon.insert("やっぱり", "やっぱり", 1, 1, 0);
        assert!(generate_kana_typo_candidates(&lexicon, "abcdef", 4).is_empty());
        assert!(generate_kana_typo_candidates(&lexicon, "あ", 4).is_empty());
        assert!(generate_kana_typo_candidates(&lexicon, "x".repeat(17).as_str(), 4).is_empty());

        for _ in 0..10 {
            black_box(generate_kana_typo_candidates(&lexicon, "やぱり", 4));
        }
        let started = Instant::now();
        const ITERATIONS: usize = 1_000;
        for _ in 0..ITERATIONS {
            black_box(generate_kana_typo_candidates(
                black_box(&lexicon),
                black_box("やぱり"),
                4,
            ));
        }
        let elapsed = started.elapsed().as_secs_f64() * 1_000_000.0 / ITERATIONS as f64;
        eprintln!("TYPO_KANA_AVG_US {elapsed:.3}");
        assert!(elapsed < 500.0, "typo regression: {elapsed:.3} us");
    }
}
