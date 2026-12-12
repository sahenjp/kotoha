use std::borrow::Cow;

fn predominantly_japanese(text: &str, total: usize) -> bool {
    let japanese = text
        .chars()
        .filter(|ch| {
            ('\u{3040}'..='\u{30ff}').contains(ch)
                || ('\u{3400}'..='\u{9fff}').contains(ch)
                || ('\u{f900}'..='\u{faff}').contains(ch)
                || is_kana(*ch)
        })
        .count();
    japanese * 2 >= total
}

fn trailing_punctuation_class(ch: char) -> Option<u8> {
    match ch {
        '!' | '！' => Some(0),
        '?' | '？' => Some(1),
        ',' | '、' | '，' => Some(2),
        '.' | '。' | '．' => Some(3),
        _ => None,
    }
}

fn strip_trailing_sentence_punctuation(text: &str) -> &str {
    text.trim_end_matches(|ch| trailing_punctuation_class(ch).is_some())
}

fn sanitize_trailing_punctuation<'a>(reading: &str, surface: &'a str) -> Cow<'a, str> {
    let base = surface.trim_end_matches(|ch: char| {
        ch.is_whitespace() || trailing_punctuation_class(ch).is_some()
    });
    let reading = reading.trim_end();
    let reading_suffix = &reading[strip_trailing_sentence_punctuation(reading).len()..];
    if reading_suffix.is_empty() {
        return Cow::Borrowed(base);
    }

    let suffix = &surface[base.len()..];
    let is_unrequested = |ch| {
        trailing_punctuation_class(ch).is_some_and(|class| {
            !reading_suffix
                .chars()
                .any(|expected| trailing_punctuation_class(expected) == Some(class))
        })
    };
    if suffix.chars().any(is_unrequested) {
        let mut cleaned = base.to_owned();
        cleaned.extend(
            suffix
                .chars()
                .filter(|&ch| !ch.is_whitespace() && !is_unrequested(ch)),
        );
        Cow::Owned(cleaned)
    } else {
        Cow::Borrowed(surface)
    }
}

const PROTECTED_AIZUCHI_AND_PARTICLES: &[&str] = &[
    "はい",
    "いいえ",
    "いえ",
    "うん",
    "ううん",
    "そう",
    "こう",
    "どう",
    "ああ",
    "まあ",
    "ねえ",
    "ほら",
    "あの",
    "その",
    "この",
    "どの",
    "これ",
    "それ",
    "あれ",
    "どれ",
    "ここ",
    "そこ",
    "どこ",
    "ほんと",
    "あと",
    "も",
    "に",
    "は",
    "が",
    "を",
    "で",
    "と",
    "の",
    "へ",
    "や",
    "か",
    "な",
    "よ",
    "ね",
    "わ",
    "だ",
    "た",
];

// Longer expressions are only protected for context-free neural bypass.
const PROTECTED_KANA_WORDS: &[&[&str]] = &[
    PROTECTED_AIZUCHI_AND_PARTICLES,
    &[
        "おはよう",
        "こんにちは",
        "こんばんは",
        "ありがとう",
        "ありがとうございます",
        "おやすみなさい",
        "すみません",
        "ごめんなさい",
        "ただいま",
        "おかえり",
        "ごちそうさまでした",
        "よろしく",
        "だめ",
        "なるほど",
        "なるほどね",
        "わかりました",
    ],
];

pub(crate) fn is_kana(ch: char) -> bool {
    matches!(
        ch,
        '\u{3041}'..='\u{3096}'
            | '\u{3099}'..='\u{309f}'
            | '\u{30a1}'..='\u{30fa}'
            | '\u{30fc}'..='\u{30ff}'
            | '\u{ff66}'..='\u{ff9f}'
    )
}

/// Returns whether a lattice draft can be used without tokenizing a neural prompt.
pub fn should_bypass_neural(reading: &str, context: &str, lattice_draft: &str) -> bool {
    let Some(first_kana) = reading.chars().find(|ch| is_kana(*ch)) else {
        return true;
    };
    if !context.trim().is_empty() {
        return false;
    }
    if first_kana.len_utf8() == reading.len() && lattice_draft == reading {
        return true;
    }
    let base_reading = strip_trailing_sentence_punctuation(reading);
    strip_trailing_sentence_punctuation(lattice_draft) == base_reading
        && PROTECTED_KANA_WORDS
            .iter()
            .any(|words| words.contains(&base_reading))
}

/// Rejects corrupt or implausible neural output and removes trailing punctuation
/// that the reading did not request.
pub fn sanitize_neural_surface(
    reading: &str,
    lattice_draft: &str,
    candidate: &str,
) -> Option<String> {
    if candidate
        .chars()
        .any(|ch| ch == '\u{FFFD}' || ('\u{E000}'..='\u{F8FF}').contains(&ch) || ch.is_control())
    {
        return None;
    }

    let surface = sanitize_trailing_punctuation(reading, candidate.trim());
    if surface.is_empty() {
        return None;
    }

    let reading_chars = reading.chars().count();
    let reading_is_pure_kana = reading.chars().all(is_kana);
    let base_reading = strip_trailing_sentence_punctuation(reading);
    let base_lattice = strip_trailing_sentence_punctuation(lattice_draft);
    let base_surface = strip_trailing_sentence_punctuation(&surface);
    if PROTECTED_AIZUCHI_AND_PARTICLES.contains(&base_reading)
        && base_lattice == base_reading
        && base_surface != base_lattice
    {
        return None;
    }
    if matches!(base_reading, "まじ" | "まじで")
        && matches!(base_lattice, "マジ" | "まじ" | "マジで" | "まじで")
        && base_surface.contains("本気")
    {
        return None;
    }
    if reading_is_pure_kana && reading_chars == 1 && surface.as_ref() != reading {
        return None;
    }
    if reading_is_pure_kana
        && reading_chars <= 3
        && !lattice_draft.chars().any(|ch| ch.is_ascii_alphabetic())
        && surface
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch.is_ascii_whitespace())
    {
        return None;
    }
    if reading.ends_with("えん")
        && reading.chars().next().is_some_and(|ch| ch.is_ascii_digit())
        && surface.to_ascii_lowercase().ends_with("yen")
    {
        return None;
    }
    if reading_chars >= 3 && predominantly_japanese(reading, reading_chars) {
        let surface_chars = surface.chars().count();
        let lattice_chars = lattice_draft.chars().count();
        if surface_chars > reading_chars.saturating_add(4)
            && surface_chars
                > lattice_chars
                    .saturating_mul(2)
                    .max(reading_chars.saturating_add(4))
        {
            return None;
        }
        if reading_chars >= 6
            && surface_chars * 4 < reading_chars
            && !surface.chars().any(|ch| ch.is_ascii_alphanumeric())
        {
            return None;
        }
    }
    if has_repetition_loop(&surface, reading) {
        return None;
    }
    Some(surface.into_owned())
}

fn has_repetition_loop(surface: &str, reading: &str) -> bool {
    let chars: Vec<_> = surface.char_indices().collect();
    for width in 3..=chars.len() / 2 {
        // Count matching characters across two copies of the same phrase.
        let mut matching = 0;
        for right in width..chars.len() {
            if chars[right - width].1 != chars[right].1 {
                matching = 0;
                continue;
            }
            matching += 1;
            if matching >= width * 2 {
                return true;
            }
            if width >= 4 && matching >= width {
                let start = chars[right + 1 - width * 2].0;
                let end = chars
                    .get(right + 1)
                    .map_or(surface.len(), |&(offset, _)| offset);
                if !reading.contains(&surface[start..end]) {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::sanitize_neural_surface;

    #[test]
    fn rejects_accidental_consecutive_repetition() {
        let reading = "きがきくねぇたべました";
        let draft = "気が利くねぇ食べました";
        for surface in [
            "気が利くねぇ食べました食べました食べました",
            "気が利くねぇ食べました食べました",
            "気が利くねぇましたましたました",
        ] {
            assert_eq!(sanitize_neural_surface(reading, draft, surface), None);
        }

        for surface in ["おめでとうおめでとう", "どきどきどき"] {
            assert_eq!(
                sanitize_neural_surface(surface, surface, surface).as_deref(),
                Some(surface)
            );
        }
    }
}
