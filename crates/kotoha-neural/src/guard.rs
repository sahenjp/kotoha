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

/// Reject prompt echoes rather than guessing where a new conversion starts.
/// The reading and lattice may themselves repeat a word from the context.
pub fn sanitize_with_context(
    reading: &str,
    lattice_draft: &str,
    candidate: &str,
    context: &str,
) -> Option<String> {
    let surface = sanitize_neural_surface(reading, lattice_draft, candidate)?;
    let context = context.trim_end();
    if context.is_empty() || surface == reading || surface == lattice_draft {
        return Some(surface);
    }
    // Only suffixes short enough to fit in the output can overlap it.
    for (start, _) in context
        .char_indices()
        .rev()
        .take_while(|(i, _)| context.len() - i <= surface.len())
    {
        let prefix = &context[start..];
        let Some(rest) = surface.strip_prefix(prefix) else {
            continue;
        };
        let rest = rest.trim_start();
        if !rest.is_empty() && (rest == reading || rest == lattice_draft) {
            return None;
        }
        // A lone matching character is common across Japanese word boundaries.
        if prefix.chars().nth(1).is_some()
            && !reading.starts_with(prefix)
            && !lattice_draft.starts_with(prefix)
            && !kotoha_core::kata_to_hira(reading).starts_with(&kotoha_core::kata_to_hira(prefix))
        {
            return None;
        }
    }
    Some(surface)
}

const LEAKED_TAGS: &[&str] = &[
    "<|end_of_text|>",
    "<|im_end|>",
    "</s>",
    "<s>",
    "<app:",
    "</app>",
    "<rag:",
    "</rag>",
    "<ctx>",
    "</ctx>",
    "<in>",
    "</in>",
    "<out>",
    "</out>",
    "<br>",
    "<br/>",
    "<br />",
    "</br>",
];

fn contains_leaked_tag(reading: &str, lattice_draft: &str, candidate: &str) -> bool {
    let lowered = candidate.to_ascii_lowercase();
    let reading_lower = reading.to_ascii_lowercase();
    let draft_lower = lattice_draft.to_ascii_lowercase();
    LEAKED_TAGS.iter().any(|tag| {
        lowered.contains(tag) && !reading_lower.contains(tag) && !draft_lower.contains(tag)
    })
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
        || contains_leaked_tag(reading, lattice_draft, candidate)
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
    use super::{sanitize_neural_surface, sanitize_with_context};

    #[test]
    fn rejects_echoed_context_but_preserves_repeated_readings() {
        for (context, output) in [
            ("昨日は今日", "今日雨"),
            ("昨日は今日 ", "今日 飴"),
            ("昨日は", "は雨"),
            ("昨日は今日", "今日"),
            ("前の文。", "文。雨"),
        ] {
            assert_eq!(sanitize_with_context("あめ", "雨", output, context), None);
        }
        for (reading, draft, output, context) in [
            ("きょう", "今日", "今日", "昨日も今日"),
            ("きょうは", "今日は", "今日ハ", "昨日も今日"),
            ("あめです", "雨です", "あめデス", "あめ"),
            ("あめ", "雨", "飴", "飴"),
            ("あめ", "雨", "アメ", "前もアメ"),
        ] {
            assert_eq!(
                sanitize_with_context(reading, draft, output, context).as_deref(),
                Some(output)
            );
        }
    }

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

    #[test]
    fn rejects_leaked_prompt_and_html_tags() {
        for surface in [
            "雨</ctx>",
            "今日は<br>雨",
            "今日は<BR/>雨",
            "今日は<br />雨",
            "雨</in>",
            "雨</out>",
            "雨</app>",
            "雨</rag>",
            "雨<ctx>次",
            "雨<app:chat>",
            "雨<|im_end|>",
        ] {
            assert_eq!(
                sanitize_neural_surface("あめ", "雨", surface),
                None,
                "must reject leaked tag in {surface:?}"
            );
        }
        assert_eq!(
            sanitize_neural_surface("<br>", "<br>", "<br>").as_deref(),
            Some("<br>")
        );
    }
}
