//! Romaji composition, English spans, and kana and width transformations.

use std::ops::Range;

const TECH_WORDS: &[&str] = &[
    "api",
    "arch",
    "async",
    "await",
    "bool",
    "branch",
    "build",
    "bun",
    "cargo",
    "class",
    "cli",
    "client",
    "commit",
    "config",
    "const",
    "cpu",
    "css",
    "debug",
    "diff",
    "docker",
    "enum",
    "err",
    "error",
    "false",
    "fcitx",
    "fixme",
    "fn",
    "git",
    "github",
    "gpu",
    "hello",
    "html",
    "http",
    "https",
    "ime",
    "impl",
    "info",
    "iphone",
    "javascript",
    "json",
    "kotoha",
    "let",
    "linux",
    "llm",
    "log",
    "mac",
    "main",
    "match",
    "merge",
    "mozc",
    "mut",
    "ng",
    "none",
    "npm",
    "null",
    "ok",
    "os",
    "pc",
    "print",
    "pub",
    "pull",
    "push",
    "python",
    "ram",
    "rebase",
    "release",
    "return",
    "rust",
    "server",
    "some",
    "sql",
    "ssh",
    "ssd",
    "str",
    "string",
    "struct",
    "test",
    "todo",
    "toml",
    "trait",
    "true",
    "type",
    "typescript",
    "url",
    "usb",
    "use",
    "uv",
    "ux",
    "vram",
    "warn",
    "wayland",
    "win",
    "world",
    "yaml",
    "zenz",
    "zenzai",
];

const JAPANESE_FOLLOWERS: &[&str] = &[
    "kudasai",
    "shimashita",
    "shimasu",
    "mashita",
    "deshita",
    "dekimasu",
    "shite",
    "shita",
    "desu",
    "masu",
    "suru",
    "kara",
    "made",
    "node",
    "nara",
    "demo",
    "dake",
    "hodo",
    "gurai",
    "kurai",
    "de",
    "wo",
    "ga",
    "ni",
    "ha",
    "wa",
    "no",
    "to",
    "mo",
    "ya",
    "ne",
    "yo",
    "zo",
    "ze",
    "na",
    "shi",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RomajiOptions {
    /// Keep `.` and `,` literal between digits (`3.14`, `1,000`).
    pub numeric_punctuation: bool,
    /// Keep laughter-style `ww`/`www` runs literal instead of interpreting them.
    pub www_literal: bool,
    /// Treat `m` before `b`/`p` as ん (`namba`, `sempai`).
    pub mb_mp_n: bool,
    /// Preserve detected English/code spans inside mixed input.
    pub auto_english_mix: bool,
}

impl Default for RomajiOptions {
    fn default() -> Self {
        Self {
            numeric_punctuation: true,
            www_literal: true,
            mb_mp_n: true,
            auto_english_mix: true,
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct EnglishDetector;

impl EnglishDetector {
    /// Tests a complete ASCII token for common code and English patterns.
    pub fn is_english(&self, token: &str) -> bool {
        if token.is_empty() || !token.is_ascii() {
            return false;
        }
        if is_address_or_path(token) {
            return true;
        }
        if !token
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'\''))
        {
            return false;
        }

        let letters = token.bytes().filter(u8::is_ascii_alphabetic);
        if token.contains('_') && letters.clone().next().is_some() {
            return true;
        }
        if letters.clone().filter(u8::is_ascii_uppercase).count() >= 2
            && !letters.clone().any(|byte| byte.is_ascii_lowercase())
        {
            return true;
        }
        if has_acronym_lowercase_boundary(token)
            || token
                .as_bytes()
                .windows(2)
                .any(|pair| pair[0].is_ascii_lowercase() && pair[1].is_ascii_uppercase())
        {
            return true;
        }
        let lower = token.to_ascii_lowercase();
        TECH_WORDS.contains(&lower.as_str())
            || ["str", "spl", "spr", "scr", "thr", "chr"]
                .iter()
                .any(|cluster| lower.starts_with(cluster))
    }

    fn english_prefix_len(&self, word: &str) -> usize {
        if TECH_WORDS.contains(&word.to_ascii_lowercase().as_str()) {
            return word.len();
        }
        let english = self.is_english(word);
        if let Some(len) = mixed_word_prefix_len(word)
            && (!english || starts_complete_japanese_follower(&word[len..]))
        {
            return len;
        }
        if english { word.len() } else { 0 }
    }

    /// Returns the byte ranges to preserve as ASCII within mixed input.
    pub fn spans(&self, raw: &str) -> Vec<Range<usize>> {
        let mut spans = Vec::new();
        for (start, token) in chunks(raw, |ch| {
            ch.is_ascii_graphic() && !matches!(ch, ',' | '<' | '>' | '"')
        }) {
            // Avoid treating a partial name as a path with a Japanese suffix.
            if is_romaji_name(token.trim_end_matches(['.', ';', '!'])) {
                continue;
            }
            // A separator after a code token belongs to the ASCII prefix.
            // Split before path detection, which would consume e.g. API/no.
            if let Some((head, suffix)) = token.rsplit_once(['-', '/', ':', '.', '_'])
                && self.is_english(head)
                && !is_address_or_path(head)
                && (suffix.is_empty()
                    || (starts_japanese_follower(suffix) && is_valid_romaji(suffix)))
            {
                spans.push(start..start + token.len() - suffix.len());
                continue;
            }
            let address = token.trim_end_matches(['.', ';', '!']);
            let (address, leading) = match address.as_bytes().first() {
                Some(b'[') if address.ends_with(']') => (&address[1..address.len() - 1], 1),
                Some(b'(') if address.ends_with(')') => (&address[1..address.len() - 1], 1),
                _ => (address, 0),
            };
            if let Some(len) = mixed_address_prefix_len(address) {
                spans.push(start + leading..start + leading + len);
                continue;
            }
            if is_address_or_path(address) {
                spans.push(start + leading..start + leading + address.len());
                continue;
            }
            for (offset, word) in chunks(token, |ch| {
                ch.is_ascii_alphanumeric() || matches!(ch, '_' | '\'')
            }) {
                let lower = word.bytes().take_while(u8::is_ascii_lowercase).count();
                let upper = word[lower..]
                    .bytes()
                    .take_while(u8::is_ascii_uppercase)
                    .count();
                let (offset, word, len) = if upper >= 2
                    && complete_romaji_segment(&word[..lower])
                    && (lower + upper == word.len()
                        || valid_mixed_japanese_suffix(&word[lower + upper..]))
                {
                    (offset + lower, &word[lower..], upper)
                } else {
                    (offset, word, self.english_prefix_len(word))
                };
                if len != 0 {
                    let begin = start + offset;
                    let mut end = begin + len;
                    if raw[end..].starts_with(['-', ':', '.']) {
                        end += 1;
                    }
                    spans.push(begin..end);
                    if len < word.len()
                        && let Some(japanese_len) = japanese_ascii_tail_split(&word[len..])
                    {
                        let tail_begin = begin + len + japanese_len;
                        spans.push(tail_begin..begin + word.len());
                    }
                }
            }
        }
        spans
    }
}

fn chunks(text: &str, accepts: impl Fn(char) -> bool) -> impl Iterator<Item = (usize, &str)> {
    let mut cursor = 0;
    std::iter::from_fn(move || {
        let start = cursor + text[cursor..].find(&accepts)?;
        let end = text[start..]
            .find(|ch| !accepts(ch))
            .map_or(text.len(), |len| start + len);
        cursor = end;
        Some((start, &text[start..end]))
    })
}

fn mixed_word_prefix_len(word: &str) -> Option<usize> {
    if word.len() < 2 || !word.is_ascii() || !word.bytes().any(|b| b.is_ascii_lowercase()) {
        return None;
    }
    // A later particle (or a pending final n) must not absorb kana into
    // the identifier, e.g. IME + no + henkan.
    let acronym = word.bytes().take_while(u8::is_ascii_uppercase).count();
    if acronym >= 2
        && starts_complete_japanese_follower(&word[acronym..])
        && valid_mixed_japanese_suffix(&word[acronym..])
    {
        return Some(acronym);
    }
    known_prefix_len(word).or_else(|| structured_prefix_len(word))
}

fn structured_prefix_len(word: &str) -> Option<usize> {
    (2..word.len()).rev().find(|&cut| {
        let (prefix, suffix) = word.split_at(cut);
        is_structured_prefix(prefix)
            && starts_japanese_follower(suffix)
            && valid_mixed_japanese_suffix(suffix)
    })
}

fn is_structured_prefix(prefix: &str) -> bool {
    if prefix.len() < 2 || !prefix.is_ascii() {
        return false;
    }
    let letters = prefix.bytes().filter(u8::is_ascii_alphabetic);
    if prefix.contains('_') && letters.clone().next().is_some() {
        return true;
    }
    if letters.clone().filter(u8::is_ascii_uppercase).count() >= 2
        && !letters.clone().any(|byte| byte.is_ascii_lowercase())
    {
        return true;
    }
    has_acronym_lowercase_boundary(prefix)
        || prefix
            .as_bytes()
            .windows(2)
            .any(|pair| pair[0].is_ascii_lowercase() && pair[1].is_ascii_uppercase())
}

fn has_acronym_lowercase_boundary(text: &str) -> bool {
    text.as_bytes().windows(3).any(|window| {
        window[0].is_ascii_uppercase()
            && window[1].is_ascii_uppercase()
            && window[2].is_ascii_lowercase()
    })
}

fn known_prefix_len(word: &str) -> Option<usize> {
    let lower = word.to_ascii_lowercase();
    TECH_WORDS
        .iter()
        .filter_map(|prefix| {
            let suffix = lower.strip_prefix(prefix)?;
            (!suffix.is_empty()
                && starts_japanese_follower(suffix)
                && valid_mixed_japanese_suffix(suffix)
                && unambiguous_consonant_boundary(prefix, suffix))
            .then_some(prefix.len())
        })
        .max()
}

fn japanese_ascii_tail_split(suffix: &str) -> Option<usize> {
    let bytes = suffix.as_bytes();
    let digit_len = bytes
        .iter()
        .rev()
        .take_while(|byte| byte.is_ascii_digit())
        .count();
    let uppercase_len = bytes[..bytes.len() - digit_len]
        .iter()
        .rev()
        .take_while(|byte| byte.is_ascii_uppercase())
        .count();
    let tail_len = digit_len + uppercase_len;
    if uppercase_len == 0 || tail_len == suffix.len() {
        return None;
    }
    let split = suffix.len() - tail_len;
    let japanese = &suffix[..split];
    (japanese.bytes().all(|byte| byte.is_ascii_lowercase())
        && starts_complete_japanese_follower(japanese)
        && is_valid_romaji(japanese))
    .then_some(split)
}

fn valid_mixed_japanese_suffix(suffix: &str) -> bool {
    is_valid_romaji(suffix) || japanese_ascii_tail_split(suffix).is_some()
}

fn starts_japanese_follower(suffix: &str) -> bool {
    let lower = suffix.to_ascii_lowercase();
    JAPANESE_FOLLOWERS
        .iter()
        .any(|follower| lower.starts_with(follower) || follower.starts_with(&lower))
}

fn starts_complete_japanese_follower(suffix: &str) -> bool {
    let lower = suffix.to_ascii_lowercase();
    JAPANESE_FOLLOWERS
        .iter()
        .any(|follower| lower.starts_with(follower))
}

fn unambiguous_consonant_boundary(prefix: &str, suffix: &str) -> bool {
    let Some(&last) = prefix.as_bytes().last() else {
        return false;
    };
    let Some(&first) = suffix.as_bytes().first() else {
        return false;
    };
    if matches!(last, b'a' | b'i' | b'u' | b'e' | b'o') {
        return false;
    }
    if matches!(first, b'a' | b'i' | b'u' | b'e' | b'o' | b'y') {
        return false;
    }
    if last == first {
        return false;
    }
    !(last == b't' && suffix.starts_with("ch"))
}

fn mixed_address_prefix_len(address: &str) -> Option<usize> {
    (1..address.len()).rev().find(|&cut| {
        let (prefix, suffix) = address.split_at(cut);
        is_address_or_path(prefix)
            && starts_complete_japanese_follower(suffix)
            && is_valid_romaji(suffix)
    })
}

fn is_valid_romaji(text: &str) -> bool {
    if text.is_empty()
        || !text
            .bytes()
            .all(|byte| byte.is_ascii_alphabetic() || byte == b'\'')
    {
        return false;
    }
    let lower = text.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut memo = vec![None; bytes.len() + 1];
    valid_romaji_from(bytes, 0, &mut memo)
}

fn valid_romaji_from(bytes: &[u8], offset: usize, memo: &mut [Option<bool>]) -> bool {
    if offset == bytes.len() {
        return true;
    }
    if let Some(valid) = memo[offset] {
        return valid;
    }
    let tail = &bytes[offset..];
    let mut valid = (1..=tail.len().min(4)).any(|len| {
        syllable(&tail[..len]).is_some_and(|kana| !kana.is_empty())
            && valid_romaji_from(bytes, offset + len, memo)
    });
    if !valid && let [b'n', next, ..] = tail {
        valid = !matches!(next, b'a' | b'i' | b'u' | b'e' | b'o' | b'y')
            && valid_romaji_from(bytes, offset + 1, memo);
    }
    if !valid && let [b'm', b'b' | b'p', ..] = tail {
        valid = valid_romaji_from(bytes, offset + 1, memo);
    }
    if !valid && let [first, second, ..] = tail {
        let doubled = first == second
            && matches!(first, b'b'..=b'd' | b'f'..=b'h' | b'j'..=b'm' | b'p'..=b't' | b'v' | b'x'..=b'z');
        valid = (doubled || tail.starts_with(b"tch")) && valid_romaji_from(bytes, offset + 1, memo);
    }
    if !valid {
        valid = tail == b"n" || unfinished(tail);
    }
    memo[offset] = Some(valid);
    valid
}

fn complete_romaji_segment(segment: &str) -> bool {
    segment.len() >= 2
        && segment.ends_with(['a', 'i', 'u', 'e', 'o', 'n'])
        && segment.bytes().all(|b| b.is_ascii_lowercase())
        && !TECH_WORDS.contains(&segment)
        && is_valid_romaji(segment)
}

fn is_romaji_name(token: &str) -> bool {
    token.contains('/') && token.split('/').all(complete_romaji_segment)
}

fn is_address_or_path(token: &str) -> bool {
    if let Some((scheme, _)) = token.split_once("://") {
        return !scheme.is_empty()
            && scheme
                .bytes()
                .next()
                .is_some_and(|byte| byte.is_ascii_alphabetic())
            && scheme
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'-' | b'.'));
    }
    if token.starts_with("www.")
        || token
            .split_once('@')
            .is_some_and(|(user, host)| !user.is_empty() && host.contains('.'))
    {
        return true;
    }
    if token.starts_with("./")
        || token.starts_with("../")
        || token.starts_with("~/")
        || token.as_bytes().get(1..3) == Some(b":\\")
    {
        return true;
    }
    if let Some((head, tail)) = token.split_once(['/', '\\']) {
        return !is_romaji_name(token)
            && !tail.is_empty()
            && !head.contains([',', '[', ']'])
            && (head != "z" || tail.contains(['/', '.']));
    }
    token.rsplit_once('.').is_some_and(|(name, extension)| {
        !name.is_empty()
            && matches!(
                extension,
                "com"
                    | "org"
                    | "net"
                    | "jp"
                    | "io"
                    | "dev"
                    | "rs"
                    | "py"
                    | "js"
                    | "ts"
                    | "toml"
                    | "json"
                    | "md"
                    | "txt"
                    | "html"
                    | "css"
                    | "cpp"
            )
    })
}

#[derive(Debug)]
struct Piece {
    reading: Range<usize>,
    raw: Option<Range<usize>>,
    raw_visible: bool,
}

#[derive(Debug, Default)]
pub(crate) struct Composition {
    pub(crate) reading: String,
    pub(crate) raw_ascii: String,
    pub(crate) pending_romaji: String,
    pieces: Vec<Piece>,
    pub(crate) english_ranges: Vec<Range<usize>>,
}

impl Composition {
    pub(crate) fn push_ascii_with_options(
        &mut self,
        raw: &str,
        final_run: bool,
        flush: bool,
        options: RomajiOptions,
    ) {
        let base = self.raw_ascii.len();
        self.raw_ascii.push_str(raw);
        let mut cursor = 0;
        let spans = if options.auto_english_mix {
            EnglishDetector.spans(raw)
        } else {
            Vec::new()
        };
        for english in spans {
            self.push_romaji(&raw[cursor..english.start], base + cursor, true, options);
            let start = self.reading.len();
            self.emit(
                &raw[english.clone()],
                Some(base + english.start..base + english.end),
            );
            self.english_ranges.push(start..self.reading.len());
            cursor = english.end;
        }
        self.push_romaji(&raw[cursor..], base + cursor, flush || !final_run, options);
    }

    fn push_romaji(&mut self, raw: &str, base: usize, flush: bool, options: RomajiOptions) {
        let pending = romanize_with_options(raw, flush, options, |range, kana| {
            self.emit(kana, Some(base + range.start..base + range.end));
        });
        self.pending_romaji.push_str(pending);
    }

    pub(crate) fn push_kana(&mut self, text: &str) {
        self.emit(text, None);
    }

    pub(crate) fn push_kana_with_raw(&mut self, text: &str, raw: Option<&str>) {
        let range = raw.map(|raw| {
            let start = self.raw_ascii.len();
            self.raw_ascii.push_str(raw);
            start..self.raw_ascii.len()
        });
        self.emit_with_visibility(text, range, false);
    }

    pub(crate) fn input_units(&self, range: Range<usize>) -> Vec<(Range<usize>, Option<String>)> {
        self.pieces
            .iter()
            .filter_map(|piece| {
                let start = piece.reading.start.max(range.start);
                let end = piece.reading.end.min(range.end);
                if start >= end {
                    return None;
                }
                let raw = if start == piece.reading.start && end == piece.reading.end {
                    piece.raw.clone().map(|raw| self.raw_ascii[raw].to_owned())
                } else {
                    None
                };
                Some((start..end, raw))
            })
            .collect()
    }

    fn emit(&mut self, text: &str, raw: Option<Range<usize>>) {
        self.emit_with_visibility(text, raw, true);
    }

    fn emit_with_visibility(&mut self, text: &str, raw: Option<Range<usize>>, raw_visible: bool) {
        let start = self.reading.len();
        self.reading.push_str(text);
        self.pieces.push(Piece {
            reading: start..self.reading.len(),
            raw,
            raw_visible,
        });
    }

    /// Only returns raw keystrokes when the range covers complete composition
    /// units. A cut inside きゃ, for example, has no independent romaji span.
    pub(crate) fn raw_for(&self, range: Range<usize>) -> Option<String> {
        let first = self
            .pieces
            .partition_point(|piece| piece.reading.end <= range.start);
        let mut position = range.start;
        let mut result = String::new();
        for piece in &self.pieces[first..] {
            if piece.reading.start >= range.end {
                break;
            }
            if piece.reading.start != position
                || piece.reading.end > range.end
                || !piece.raw_visible
            {
                return None;
            }
            result.push_str(&self.raw_ascii[piece.raw.clone()?]);
            position = piece.reading.end;
        }
        (position == range.end && !result.is_empty()).then_some(result)
    }
}

/// Converts a complete romaji string, flushing a trailing `n`.
/// Preserve detected uppercase identifiers. Use `LiveSession` for incremental
/// input and detection of lowercase English words.
pub fn romaji_to_hiragana(raw: &str) -> String {
    romaji_to_hiragana_with_options(raw, RomajiOptions::default())
}

/// Converts a complete romaji string with explicit input behavior options.
pub fn romaji_to_hiragana_with_options(raw: &str, options: RomajiOptions) -> String {
    if options.auto_english_mix
        && (raw.bytes().any(|byte| byte.is_ascii_uppercase())
            || (raw.contains(['/', '\\', '.', '_']) && !raw.starts_with("z/")))
    {
        let mut composition = Composition::default();
        composition.push_ascii_with_options(raw, true, true, options);
        return composition.reading;
    }
    let mut result = String::with_capacity(raw.len());
    romanize_with_options(raw, true, options, |_, kana| result.push_str(kana));
    result
}

fn between_japanese_segments(before: &str, after: &str) -> bool {
    let japanese = |ch: char| matches!(ch, 'ぁ'..='ゖ' | 'ァ'..='ヺ' | 'ー' | '一'..='鿿');
    let boundary = |ch: char| !ch.is_ascii_alphabetic();
    (before.ends_with(japanese)
        || complete_romaji_segment(before.rsplit(boundary).next().unwrap_or_default()))
        && (after.starts_with(japanese)
            || complete_romaji_segment(after.split(boundary).next().unwrap_or_default()))
}

fn romanize_with_options(
    raw: &str,
    flush: bool,
    options: RomajiOptions,
    mut emit: impl FnMut(Range<usize>, &str),
) -> &str {
    let lower = raw.to_ascii_lowercase();
    let mut offset = 0;
    while offset < raw.len() {
        let tail = &lower.as_bytes()[offset..];
        if tail[0] == b'/' && between_japanese_segments(&raw[..offset], &raw[offset + 1..]) {
            emit(offset..offset + 1, "・");
            offset += 1;
            continue;
        }
        if options.numeric_punctuation
            && matches!(tail[0], b'.' | b',')
            && offset > 0
            && raw.as_bytes()[offset - 1].is_ascii_digit()
            && tail.get(1).is_some_and(u8::is_ascii_digit)
        {
            emit(offset..offset + 1, &raw[offset..offset + 1]);
            offset += 1;
            continue;
        }
        if options.www_literal && tail.len() >= 2 && tail[0] == b'w' && tail[1] == b'w' {
            let len = tail.iter().take_while(|&&byte| byte == b'w').count();
            emit(offset..offset + len, &raw[offset..offset + len]);
            offset += len;
            continue;
        }
        let matched = (1..=tail.len().min(4))
            .rev()
            .find_map(|len| syllable(&tail[..len]).map(|kana| (len, kana)));
        let unit = if let Some(unit) = matched {
            Some(unit)
        } else if let [b'n', next, ..] = tail {
            (!matches!(next, b'a' | b'i' | b'u' | b'e' | b'o' | b'y')).then_some((1, "ん"))
        } else if options.mb_mp_n
            && let [b'm', b'b' | b'p', ..] = tail
        {
            Some((1, "ん"))
        } else if let [first, second, ..] = tail {
            let doubled = first == second
                && matches!(first, b'b'..=b'd' | b'f'..=b'h' | b'j'..=b'm' | b'p'..=b't' | b'v' | b'x'..=b'z');
            (doubled || tail.starts_with(b"tch")).then_some((1, "っ"))
        } else if tail == b"n" && flush {
            Some((1, "ん"))
        } else {
            None
        };
        if let Some((len, kana)) = unit {
            emit(offset..offset + len, kana);
            offset += len;
        } else if !flush && unfinished(tail) {
            break;
        } else {
            let len = raw[offset..]
                .chars()
                .next()
                .expect("nonempty input")
                .len_utf8();
            emit(offset..offset + len, &raw[offset..offset + len]);
            offset += len;
        }
    }
    &raw[offset..]
}

fn syllable(bytes: &[u8]) -> Option<&'static str> {
    let special = match bytes {
        b"," => "、",
        b"." => "。",
        b"!" => "！",
        b"?" => "？",
        b"-" => "ー",
        b"~" => "〜",
        b"[" => "「",
        b"]" => "」",
        b"z/" => "・",
        b"z." => "…",
        b"z," => "‥",
        b"zh" => "←",
        b"zj" => "↓",
        b"zk" => "↑",
        b"zl" => "→",
        b"z-" => "〜",
        b"z[" => "『",
        b"z]" => "』",
        b"nn" | b"n'" | b"xn" => "ん",
        b"ltu" | b"xtu" | b"ltsu" | b"xtsu" => "っ",
        b"lya" | b"xya" => "ゃ",
        b"lyi" | b"xyi" => "ぃ",
        b"lyu" | b"xyu" => "ゅ",
        b"lye" | b"xye" => "ぇ",
        b"lyo" | b"xyo" => "ょ",
        b"lwa" | b"xwa" => "ゎ",
        b"lka" | b"xka" => "ヵ",
        b"lke" | b"xke" => "ヶ",
        b"t'i" => "てぃ",
        b"d'i" => "でぃ",
        b"t'yu" => "てゅ",
        b"d'yu" => "でゅ",
        b"t'u" => "とぅ",
        b"d'u" => "どぅ",
        b"hwyu" => "ふゅ",
        b"wyi" => "ゐ",
        b"wye" => "ゑ",
        _ => return kana_row(bytes),
    };
    Some(special)
}

fn kana_row(bytes: &[u8]) -> Option<&'static str> {
    let (&vowel, consonants) = bytes.split_last()?;
    let index = match vowel {
        b'a' => 0,
        b'i' => 1,
        b'u' => 2,
        b'e' => 3,
        b'o' => 4,
        _ => return None,
    };
    let row = match consonants {
        b"" => ["あ", "い", "う", "え", "お"],
        b"k" => ["か", "き", "く", "け", "こ"],
        b"g" => ["が", "ぎ", "ぐ", "げ", "ご"],
        b"s" => ["さ", "し", "す", "せ", "そ"],
        b"z" => ["ざ", "じ", "ず", "ぜ", "ぞ"],
        b"t" => ["た", "ち", "つ", "て", "と"],
        b"d" => ["だ", "ぢ", "づ", "で", "ど"],
        b"n" => ["な", "に", "ぬ", "ね", "の"],
        b"h" => ["は", "ひ", "ふ", "へ", "ほ"],
        b"b" => ["ば", "び", "ぶ", "べ", "ぼ"],
        b"p" => ["ぱ", "ぴ", "ぷ", "ぺ", "ぽ"],
        b"m" => ["ま", "み", "む", "め", "も"],
        b"r" => ["ら", "り", "る", "れ", "ろ"],
        b"y" => ["や", "", "ゆ", "いぇ", "よ"],
        b"w" => ["わ", "うぃ", "う", "うぇ", "を"],
        b"l" | b"x" => ["ぁ", "ぃ", "ぅ", "ぇ", "ぉ"],
        b"c" => ["か", "し", "く", "せ", "こ"],
        b"q" => ["くぁ", "くぃ", "く", "くぇ", "くぉ"],
        b"f" => ["ふぁ", "ふぃ", "ふ", "ふぇ", "ふぉ"],
        b"v" => ["ゔぁ", "ゔぃ", "ゔ", "ゔぇ", "ゔぉ"],
        b"j" => ["じゃ", "じ", "じゅ", "じぇ", "じょ"],
        b"ky" => ["きゃ", "きぃ", "きゅ", "きぇ", "きょ"],
        b"gy" => ["ぎゃ", "ぎぃ", "ぎゅ", "ぎぇ", "ぎょ"],
        b"sy" => ["しゃ", "しぃ", "しゅ", "しぇ", "しょ"],
        b"sh" => ["しゃ", "し", "しゅ", "しぇ", "しょ"],
        b"zy" | b"jy" => ["じゃ", "じぃ", "じゅ", "じぇ", "じょ"],
        b"ty" | b"cy" => ["ちゃ", "ちぃ", "ちゅ", "ちぇ", "ちょ"],
        b"ch" => ["ちゃ", "ち", "ちゅ", "ちぇ", "ちょ"],
        b"dy" => ["ぢゃ", "ぢぃ", "ぢゅ", "ぢぇ", "ぢょ"],
        b"ny" => ["にゃ", "にぃ", "にゅ", "にぇ", "にょ"],
        b"hy" => ["ひゃ", "ひぃ", "ひゅ", "ひぇ", "ひょ"],
        b"by" => ["びゃ", "びぃ", "びゅ", "びぇ", "びょ"],
        b"py" => ["ぴゃ", "ぴぃ", "ぴゅ", "ぴぇ", "ぴょ"],
        b"my" => ["みゃ", "みぃ", "みゅ", "みぇ", "みょ"],
        b"ry" => ["りゃ", "りぃ", "りゅ", "りぇ", "りょ"],
        b"fy" => ["ふゃ", "", "ふゅ", "", "ふょ"],
        b"vy" => ["ゔゃ", "ゔぃ", "ゔゅ", "ゔぇ", "ゔょ"],
        b"ts" => ["つぁ", "つぃ", "つ", "つぇ", "つぉ"],
        b"th" => ["てゃ", "てぃ", "てゅ", "てぇ", "てょ"],
        b"dh" => ["でゃ", "でぃ", "でゅ", "でぇ", "でょ"],
        b"tw" => ["とぁ", "とぃ", "とぅ", "とぇ", "とぉ"],
        b"dw" => ["どぁ", "どぃ", "どぅ", "どぇ", "どぉ"],
        b"kw" => ["くぁ", "くぃ", "くぅ", "くぇ", "くぉ"],
        b"gw" => ["ぐぁ", "ぐぃ", "ぐぅ", "ぐぇ", "ぐぉ"],
        b"sw" => ["すぁ", "すぃ", "すぅ", "すぇ", "すぉ"],
        b"zw" => ["ずぁ", "ずぃ", "ずぅ", "ずぇ", "ずぉ"],
        b"hw" => ["ふぁ", "ふぃ", "", "ふぇ", "ふぉ"],
        b"wh" => ["うぁ", "うぃ", "う", "うぇ", "うぉ"],
        _ => return None,
    };
    let kana = row[index];
    (!kana.is_empty()).then_some(kana)
}

fn unfinished(bytes: &[u8]) -> bool {
    // Every productive consonant prefix can be completed by a vowel, except
    // for the longer aliases and a partially typed tcha.
    let mut completion = [0; 4];
    if bytes.len() >= completion.len() {
        return false;
    }
    completion[..bytes.len()].copy_from_slice(bytes);
    b"aiueo".iter().any(|&vowel| {
        completion[bytes.len()] = vowel;
        syllable(&completion[..=bytes.len()]).is_some()
    }) || matches!(
        bytes,
        b"lt" | b"xt" | b"lts" | b"xts" | b"t'y" | b"d'y" | b"tch" | b"tc" | b"hwy"
    )
}

pub fn hira_to_kata(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        let mapped = match ch {
            '\u{3041}'..='\u{3096}' | 'ゝ' | 'ゞ' => shift(ch, 0x60),
            other => other,
        };
        if let Some(voiced) = chars
            .peek()
            .filter(|&&ch| matches!(ch, '\u{3099}' | '\u{309a}'))
            .and_then(|&mark| compose_mark(mapped, mark))
        {
            chars.next();
            result.push(voiced);
        } else {
            result.push(mapped);
        }
    }
    result
}

pub fn kata_to_hira(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\u{30a1}'..='\u{30f6}' | 'ヽ' | 'ヾ' => result.push(shift(ch, -0x60)),
            'ヷ' | 'ヸ' | 'ヹ' | 'ヺ' => {
                result.push(shift(ch, -0x68));
                result.push('\u{3099}');
            }
            other => result.push(other),
        }
    }
    result
}

const HALF_KANA: [char; 63] = [
    '。', '「', '」', '、', '・', 'ヲ', 'ァ', 'ィ', 'ゥ', 'ェ', 'ォ', 'ャ', 'ュ', 'ョ', 'ッ', 'ー',
    'ア', 'イ', 'ウ', 'エ', 'オ', 'カ', 'キ', 'ク', 'ケ', 'コ', 'サ', 'シ', 'ス', 'セ', 'ソ', 'タ',
    'チ', 'ツ', 'テ', 'ト', 'ナ', 'ニ', 'ヌ', 'ネ', 'ノ', 'ハ', 'ヒ', 'フ', 'ヘ', 'ホ', 'マ', 'ミ',
    'ム', 'メ', 'モ', 'ヤ', 'ユ', 'ヨ', 'ラ', 'リ', 'ル', 'レ', 'ロ', 'ワ', 'ン', '゛', '゜',
];

fn shift(ch: char, amount: i32) -> char {
    char::from_u32(
        (ch as u32)
            .checked_add_signed(amount)
            .expect("valid offset"),
    )
    .expect("valid character mapping")
}

fn compose_mark(kana: char, mark: char) -> Option<char> {
    let result = match mark {
        '\u{3099}' | 'ﾞ' => match kana {
            'ウ' => 'ヴ',
            'ワ' => 'ヷ',
            'ヰ' => 'ヸ',
            'ヱ' => 'ヹ',
            'ヲ' => 'ヺ',
            'ヽ' => 'ヾ',
            'カ' | 'キ' | 'ク' | 'ケ' | 'コ' | 'サ' | 'シ' | 'ス' | 'セ' | 'ソ' | 'タ' | 'チ'
            | 'ツ' | 'テ' | 'ト' | 'ハ' | 'ヒ' | 'フ' | 'ヘ' | 'ホ' => shift(kana, 1),
            _ => return None,
        },
        '\u{309a}' | 'ﾟ' if matches!(kana, 'ハ' | 'ヒ' | 'フ' | 'ヘ' | 'ホ') => {
            shift(kana, 2)
        }
        _ => return None,
    };
    Some(result)
}

pub fn to_fullwidth(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            ' ' => result.push('　'),
            '!'..='~' => result.push(shift(ch, 0xfee0)),
            '｡'..='ﾟ' => {
                let kana = HALF_KANA[ch as usize - '｡' as usize];
                if let Some(voiced) = chars.peek().and_then(|&mark| compose_mark(kana, mark)) {
                    chars.next();
                    result.push(voiced);
                } else {
                    result.push(kana);
                }
            }
            other => result.push(other),
        }
    }
    result
}

pub fn to_halfwidth(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '　' => result.push(' '),
            '！'..='～' => result.push(shift(ch, -0xfee0)),
            '\u{3099}' => result.push('ﾞ'),
            '\u{309a}' => result.push('ﾟ'),
            'ヴ' => result.push_str("ｳﾞ"),
            'ヷ' => result.push_str("ﾜﾞ"),
            'ヺ' => result.push_str("ｦﾞ"),
            _ => {
                if let Some(index) = HALF_KANA.iter().position(|&kana| kana == ch) {
                    result.push(shift('｡', index as i32));
                } else if let Some((base, mark)) = decompose_mark(ch)
                    && let Some(index) = HALF_KANA.iter().position(|&kana| kana == base)
                {
                    result.push(shift('｡', index as i32));
                    result.push(mark);
                } else {
                    result.push(ch);
                }
            }
        }
    }
    result
}

fn decompose_mark(ch: char) -> Option<(char, char)> {
    if !matches!(ch, 'ガ'..='ポ') {
        return None;
    }
    for (offset, mark) in [(1, 'ﾞ'), (2, 'ﾟ')] {
        let base = shift(ch, -offset);
        if compose_mark(base, mark) == Some(ch) {
            return Some((base, mark));
        }
    }
    None
}
