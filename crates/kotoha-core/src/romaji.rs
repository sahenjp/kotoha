//! Romaji composition, English spans, and kana and width transformations.

use std::ops::Range;

const TECH_WORDS: &[&str] = &[
    "account",
    "amazon",
    "android",
    "api",
    "apple",
    "arch",
    "async",
    "await",
    "aws",
    "bing",
    "bool",
    "branch",
    "build",
    "bun",
    "camera",
    "cargo",
    "chatgpt",
    "checkout",
    "chrome",
    "class",
    "claude",
    "cli",
    "client",
    "codex",
    "coffee",
    "commit",
    "config",
    "const",
    "copilot",
    "cpu",
    "css",
    "csv",
    "debug",
    "design",
    "diff",
    "discord",
    "dm",
    "dns",
    "docker",
    "email",
    "enum",
    "err",
    "error",
    "evernote",
    "excel",
    "facebook",
    "false",
    "fcitx",
    "firefox",
    "fixme",
    "fn",
    "game",
    "gemini",
    "gif",
    "git",
    "github",
    "gitlab",
    "gmail",
    "google",
    "gpu",
    "headphones",
    "hello",
    "html",
    "http",
    "https",
    "ime",
    "impl",
    "info",
    "instagram",
    "intel",
    "ios",
    "iphone",
    "issue",
    "java",
    "javascript",
    "jpg",
    "json",
    "kernel",
    "kotoha",
    "let",
    "line",
    "link",
    "linkedin",
    "linux",
    "llm",
    "log",
    "login",
    "mac",
    "macos",
    "mail",
    "main",
    "match",
    "meeting",
    "merge",
    "microsoft",
    "model",
    "monitor",
    "mouse",
    "mozc",
    "mp4",
    "music",
    "mut",
    "netflix",
    "ng",
    "nodejs",
    "none",
    "notion",
    "npm",
    "null",
    "nvidia",
    "office",
    "ok",
    "online",
    "openai",
    "os",
    "pc",
    "pdf",
    "pixel",
    "playstation",
    "png",
    "pr",
    "print",
    "pub",
    "pull",
    "push",
    "python",
    "qr",
    "railway",
    "ram",
    "react",
    "rebase",
    "reddit",
    "release",
    "return",
    "router",
    "rust",
    "safari",
    "screen",
    "script",
    "search",
    "server",
    "slack",
    "sns",
    "some",
    "sound",
    "spotify",
    "spring",
    "sql",
    "sqlite",
    "ssd",
    "ssh",
    "steam",
    "str",
    "stream",
    "string",
    "struct",
    "svg",
    "switch",
    "teams",
    "test",
    "thread",
    "tiktok",
    "todo",
    "toml",
    "trait",
    "true",
    "tv",
    "twitch",
    "twitter",
    "type",
    "typescript",
    "ubuntu",
    "unity",
    "update",
    "url",
    "usb",
    "use",
    "uv",
    "ux",
    "video",
    "vim",
    "vpn",
    "vr",
    "vram",
    "vscode",
    "warn",
    "watch",
    "wayland",
    "web",
    "whatsapp",
    "wifi",
    "wiki",
    "win",
    "windows",
    "word",
    "workspace",
    "world",
    "write",
    "wsl",
    "xml",
    "yahoo",
    "yaml",
    "youtube",
    "zenz",
    "zenzai",
    "zip",
    "zoom",
];

const VOWEL_ENGLISH_SUBWORDS: &[&str] = &[
    "apple", "auto", "azure", "base", "bridge", "byte", "cache", "case", "chrome", "claude",
    "code", "coffee", "cookie", "core", "create", "date", "decode", "delete", "device", "drive",
    "encode", "engine", "exclude", "false", "file", "frame", "game", "gemini", "google", "guide",
    "hello", "home", "image", "include", "issue", "java", "line", "locale", "make", "merge",
    "mode", "module", "mono", "name", "node", "none", "online", "openai", "page", "parse", "phone",
    "pipe", "queue", "range", "rebase", "release", "route", "rule", "safari", "save", "schema",
    "scope", "service", "share", "site", "size", "some", "source", "space", "sqlite", "stage",
    "state", "store", "style", "table", "take", "theme", "time", "title", "trace", "true", "tube",
    "type", "ubuntu", "unicode", "update", "use", "value", "video", "vue", "wifi", "write",
    "youtube",
];

const JAPANESE_PREFIX_ENDINGS: &[&str] = &[
    "shimasita",
    "simasita",
    "shimasu",
    "simasu",
    "shita",
    "sita",
    "kara",
    "made",
    "node",
    "nara",
    "desu",
    "masu",
    "site",
    "ha",
    "ga",
    "wo",
    "ni",
    "de",
    "to",
    "no",
    "mo",
    "he",
];

const JAPANESE_FOLLOWERS: &[&str] = &[
    "kudasai",
    "shimashita",
    "shimasita",
    "simashita",
    "simasita",
    "shimasu",
    "simasu",
    "mashita",
    "deshita",
    "dekimasu",
    "shite",
    "shita",
    "site",
    "sita",
    "si",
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
    "bakari",
    "datte",
    "mitai",
    "tachi",
    "tati",
    "zutsu",
    "zutu",
    "tsutsu",
    "tutu",
    "sae",
    "koso",
    "yori",
    "kakunin",
    "koushin",
    "konpairu",
    "komitto",
    "sakusei",
    "sakujo",
    "settei",
    "henkan",
    "henkou",
    "hiraku",
    "ugokasu",
    "kidou",
    "tsukau",
    "tukau",
    "tsukatte",
    "tukatte",
    "tsukatta",
    "tukatta",
    "tsukuru",
    "tukuru",
    "tsukeru",
    "tukeru",
    "kaite",
    "kaita",
    "kaku",
    "yomu",
    "miru",
    "dasu",
    "ireru",
    "okuru",
    "naru",
    "kuru",
    "iku",
    "iru",
    "aru",
    "toru",
    "deru",
    "sika",
    "siru",
    "sya",
    "syu",
    "syo",
    "tya",
    "tyu",
    "tyo",
    "zya",
    "zyu",
    "zyo",
    "he",
    "ka",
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

/// Verdict for the byte at the scanning cursor inside an ASCII word.
enum Head {
    /// Romanize `skip` bytes, then keep `len` bytes as an ASCII span.
    Span(usize, usize),
    /// No span starts here, but a later byte may still start one.
    Japanese,
    /// The rest of the word is Japanese romaji.
    Stop,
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
        if is_digit_uppercase_token(token) {
            return true;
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
            || is_capitalized_non_romaji_english(token, &lower)
    }

    fn english_prefix_len(&self, word: &str) -> usize {
        if TECH_WORDS.contains(&word.to_ascii_lowercase().as_str()) {
            return word.len();
        }
        let english = self.is_english(word);
        if let Some(len) = mixed_word_prefix_len(word, english)
            && (!english || starts_complete_japanese_follower(&word[len..]))
        {
            return len;
        }
        if english {
            if let Some(len) = cluster_japanese_cut(word) {
                return len;
            }
            if let Some(len) = capitalized_unlisted_prefix_len(word) {
                return len;
            }
            return word.len();
        }
        if let Some(len) = lowercase_span_before_japanese(word) {
            return len;
        }
        if let Some(len) = capitalized_unlisted_prefix_len(word) {
            return len;
        }
        0
    }

    /// Returns the ASCII span that starts at the beginning of `word`, with the
    /// number of leading Japanese bytes to romanize first.
    fn ascii_head(&self, word: &str, at_start: bool) -> Head {
        let lower = word.bytes().take_while(u8::is_ascii_lowercase).count();
        let upper = word[lower..]
            .bytes()
            .take_while(u8::is_ascii_uppercase)
            .count();
        let known = known_prefix_len(word);
        // Match the full product name before splitting an acronym (VSCode)
        // or consuming its initial lowercase letter as kana (iPhone).
        if known.is_none()
            && (upper != 0 || word.bytes().any(|b| b.is_ascii_digit()))
            && let Some((skip, len)) = japanese_then_english(word, at_start)
            && is_product_token(&word[skip..skip + len])
        {
            return Head::Span(skip, len);
        }
        // A tech word followed by Japanese owns the head, so `apinoURL` reads as
        // `api` + `の` + `URL` instead of collapsing the prefix into kana.
        if known.is_none() {
            if upper >= 2
                && complete_romaji_segment(&word[..lower])
                && !VOWEL_ENGLISH_SUBWORDS.contains(&&word[..lower])
                && (lower + upper == word.len()
                    || valid_mixed_japanese_suffix(&word[lower + upper..])
                    || word[lower + upper..]
                        .bytes()
                        .all(|byte| byte.is_ascii_digit()))
            {
                return Head::Span(lower, upper);
            }
            if let Some((skip, len)) = self.japanese_uppercase_split(word, lower) {
                return if len == 0 {
                    Head::Stop
                } else {
                    Head::Span(skip, len)
                };
            }
            // A Japanese prefix followed by English belongs to the Japanese branch.
            if japanese_then_english(word, at_start).is_some() {
                return Head::Japanese;
            }
        }
        match self.english_prefix_len(word) {
            0 => Head::Japanese,
            len => Head::Span(0, len),
        }
    }

    /// Splits a Japanese romaji prefix from a capitalized English tail, as
    /// `(skip, len)`. A zero `len` means the tail is not English at all.
    fn japanese_uppercase_split(&self, word: &str, lower: usize) -> Option<(usize, usize)> {
        if lower < 5
            || !word
                .as_bytes()
                .get(lower)
                .is_some_and(u8::is_ascii_uppercase)
        {
            return None;
        }
        let prefix = &word[..lower];
        if !complete_romaji_segment(prefix)
            || japanese_prefix_ending_len(prefix).is_none()
            || VOWEL_ENGLISH_SUBWORDS.contains(&prefix)
        {
            return None;
        }

        let suffix = &word[lower..];
        if lower + 1 == word.len() {
            return Some((lower, 1));
        }
        let len = self.english_prefix_len(suffix);
        (len != 0 || !suffix.bytes().skip(1).any(|byte| byte.is_ascii_uppercase()))
            .then_some((lower, len))
    }

    /// Returns the byte ranges to preserve as ASCII within mixed input.
    pub fn spans(&self, raw: &str) -> Vec<Range<usize>> {
        let mut spans = Vec::new();
        for (start, token) in chunks(raw, |ch| {
            ch.is_ascii_graphic() && !matches!(ch, ',' | '<' | '>' | '"')
        }) {
            // Avoid treating a partial name as a path with a Japanese suffix.
            if is_romaji_name_with_partial(token.trim_end_matches(['.', ';', '!', '?']), true) {
                continue;
            }
            // A hyphen never separates romaji from romaji: `ime-ji` is いめーじ
            // and `git-flow` is an ASCII compound.
            if let Some(japanese) = hyphenated_word(token) {
                if !japanese {
                    spans.push(start..start + token.len());
                }
                continue;
            }
            let address = token.trim_end_matches(['.', ';', '!']);
            let (address, leading) = match address.as_bytes().first() {
                Some(b'[') if address.ends_with(']') => (&address[1..address.len() - 1], 1),
                Some(b'(') if address.ends_with(')') => (&address[1..address.len() - 1], 1),
                _ => (address, 0),
            };
            // Punctuation or digits wrapped around a hyphenated word belong to
            // the surroundings: `ime-ji.` is いめーじ。 and `ime-ji123` is
            // いめーじ123. Addresses and paths keep their own handling below.
            if !is_address_or_path(address) {
                let trim = |ch: char| !ch.is_ascii_alphanumeric() && ch != '-';
                let core_start = token.len() - token.trim_start_matches(trim).len();
                let core = token.trim_matches(trim);
                // Trailing digits are a separate token unless the core is an
                // extension or a path of its own.
                let word_part = if core.contains(['.', '/']) {
                    core
                } else {
                    core.trim_end_matches(|ch: char| ch.is_ascii_digit())
                };
                if let Some(japanese) = hyphenated_word(word_part) {
                    if !japanese {
                        spans.push(start + core_start..start + core_start + word_part.len());
                    }
                    continue;
                }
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
                self.word_spans(&mut spans, raw, start + offset, word);
            }
        }
        spans
    }

    /// Walks `word` from left to right, keeping ASCII spans and leaving
    /// Japanese romaji to the kana composer.
    fn word_spans(&self, spans: &mut Vec<Range<usize>>, raw: &str, base: usize, word: &str) {
        let mut cursor = 0;
        let mut after_span = false;
        while cursor < word.len() {
            let rest = &word[cursor..];
            if cursor == 0
                && let Some(len) = based_number_literal_len(rest)
            {
                spans.push(base..base + len);
                break;
            }
            let at_start = !after_span;
            let split = match self.ascii_head(rest, at_start) {
                Head::Span(skip, len) if cursor == 0 || skip != 0 => Some((skip, len)),
                // The rest of the word is Japanese romaji, e.g. `korehaAnata`.
                Head::Stop => break,
                // Once the head is Japanese, don't reinterpret syllables inside
                // a kana word as tech names. Keep scanning after ASCII heads
                // so a particle can still connect two English words.
                Head::Japanese
                    if cursor == 0
                        && !word.bytes().any(|b| b.is_ascii_uppercase())
                        && is_kana_reading(word, true)
                        && japanese_then_english(word, true).is_none() =>
                {
                    break;
                }
                _ => japanese_then_english(rest, at_start),
            };
            let Some((skip, len)) = split else {
                if !rest
                    .bytes()
                    .any(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
                {
                    break;
                }
                cursor += 1;
                continue;
            };
            let begin = base + cursor + skip;
            let mut end = begin + len;
            if end == base + word.len() && raw[end..].starts_with(['-', ':', '.']) {
                end += 1;
            }
            spans.push(begin..end);
            cursor += skip + len;
            after_span = true;
        }
    }
}

pub(crate) fn hex_literal_len(text: &str) -> Option<usize> {
    let rest = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X"))?;
    let digits = rest
        .bytes()
        .take_while(|byte| byte.is_ascii_hexdigit())
        .count();
    (digits > 0 && rest.as_bytes().get(digits).is_none_or(|b| !b.is_ascii_alphanumeric()))
        .then_some(2 + digits)
}

pub(crate) fn is_based_number_literal(word: &str) -> bool {
    based_number_literal_len(word).is_some()
}

fn based_number_literal_len(word: &str) -> Option<usize> {
    if let Some(rest) = word.strip_prefix("0x").or_else(|| word.strip_prefix("0X")) {
        let digits = rest
            .bytes()
            .take_while(|byte| byte.is_ascii_hexdigit())
            .count();
        if digits > 0 && digits == rest.len() {
            return Some(2 + digits);
        }
    }
    if let Some(rest) = word.strip_prefix("0b").or_else(|| word.strip_prefix("0B")) {
        let digits = rest
            .bytes()
            .take_while(|byte| matches!(byte, b'0' | b'1'))
            .count();
        if digits > 0 && digits == rest.len() {
            return Some(2 + digits);
        }
    }
    None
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

/// Classifies a lowercase hyphenated token. `Some(true)` means every part is
/// romaji and the tail is not an English word, so the token is one Japanese
/// word typed with a chōonpu (`ime-ji` -> いめーじ, `api-ru` -> あぴーる).
/// `Some(false)` means the token is an ASCII compound that stays literal
/// (`git-flow`, `kotoha-core`, `api-cli`). `None` leaves the token to the
/// other detectors, e.g. `git-no` -> `git-の`.
fn hyphenated_word(token: &str) -> Option<bool> {
    if !token.contains('-')
        || !token
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte == b'-')
    {
        return None;
    }
    // A trailing chōonpu closes the word (`ime-ji-` -> いめーじー) instead of
    // leaving an empty final part, which would make the token ASCII.
    let trimmed = token.strip_suffix('-').unwrap_or(token);
    let mut parts = 0;
    let mut tail = "";
    let mut romaji = true;
    let mut segments = trimmed.split('-').peekable();
    while let Some(part) = segments.next() {
        if part.is_empty() {
            return None;
        }
        parts += 1;
        tail = part;
        // Once the last part has produced kana, a pending consonant must
        // not turn the whole word back into ASCII (ime-ji -> ime-jiw).
        romaji &= is_kana_reading(
            part,
            parts > 1 && segments.peek().is_none() && !TECH_WORDS.contains(&part),
        );
    }
    if parts < 2 {
        return None;
    }
    let english_tail = VOWEL_ENGLISH_SUBWORDS.contains(&tail);
    if romaji {
        return Some(!english_tail);
    }
    (!is_kana_reading(tail, false) || english_tail).then_some(false)
}

/// Tests that `text` turns into kana on its own, leaving no literal ASCII, so
/// `ime` and `ru` read as Japanese while `git` (`ぎt`) and `flow` do not.
fn is_kana_reading(text: &str, allow_pending: bool) -> bool {
    if text.is_empty()
        || !text
            .bytes()
            .all(|byte| byte.is_ascii_alphabetic() || byte == b'\'')
    {
        return false;
    }
    composes_without_literals(text, allow_pending)
}

fn composes_without_literals(text: &str, allow_pending: bool) -> bool {
    let mut literal = false;
    let pending =
        romanize_with_options(text, !allow_pending, RomajiOptions::default(), |_, kana| {
            literal |= kana.is_ascii();
        });
    !literal && pending.len() < text.len()
}

fn mixed_word_prefix_len(word: &str, require_complete_follower: bool) -> Option<usize> {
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
    known_prefix_len(word).or_else(|| structured_prefix_len(word, require_complete_follower))
}

fn structured_prefix_len(word: &str, require_complete_follower: bool) -> Option<usize> {
    (2..word.len()).rev().find(|&cut| {
        let (prefix, suffix) = word.split_at(cut);
        let bytes = word.as_bytes();
        if cut >= 2
            && bytes[cut - 2].is_ascii_lowercase()
            && bytes[cut - 1].is_ascii_uppercase()
            && bytes[cut].is_ascii_lowercase()
        {
            return false;
        }
        if require_complete_follower && !starts_complete_japanese_follower(suffix) {
            return false;
        }
        if prefix
            .as_bytes()
            .last()
            .is_some_and(|byte| matches!(byte, b'a' | b'i' | b'u' | b'e' | b'o'))
            && !suffix.starts_with('w')
            && !ends_with_vowel_english_subword(prefix)
        {
            return false;
        }
        is_structured_prefix(prefix)
            && !contains_embedded_japanese_follower(prefix)
            && starts_japanese_follower(suffix)
            && valid_mixed_japanese_suffix(suffix)
    })
}

fn ends_with_vowel_english_subword(prefix: &str) -> bool {
    let bytes = prefix.as_bytes();
    let mut start = prefix.rfind('_').map_or(0, |separator| separator + 1);
    for (index, byte) in bytes.iter().enumerate().skip(start) {
        if byte.is_ascii_uppercase() {
            start = index;
        }
    }
    let subword = prefix[start..].to_ascii_lowercase();
    VOWEL_ENGLISH_SUBWORDS.contains(&subword.as_str())
}

fn contains_embedded_japanese_follower(prefix: &str) -> bool {
    let bytes = prefix.as_bytes();
    (1..prefix.len()).any(|start| {
        if !bytes[start].is_ascii_lowercase() {
            return false;
        }
        JAPANESE_FOLLOWERS.iter().any(|follower| {
            let end = start + follower.len();
            end < prefix.len()
                && prefix[start..end].eq_ignore_ascii_case(follower)
                && bytes[end].is_ascii_uppercase()
                && EnglishDetector.is_english(&prefix[..start])
        })
    })
}

fn is_structured_prefix(prefix: &str) -> bool {
    if prefix.len() < 2 || !prefix.is_ascii() {
        return false;
    }
    if is_digit_uppercase_token(prefix) {
        return true;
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

fn is_digit_uppercase_token(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.iter().any(u8::is_ascii_digit)
        && bytes.iter().any(u8::is_ascii_uppercase)
        && !bytes.iter().any(u8::is_ascii_lowercase)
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
            let remainder = lower.strip_prefix(prefix)?;
            let digits = remainder.bytes().take_while(u8::is_ascii_digit).count();
            let len = prefix.len() + digits;
            let suffix = &word[len..];
            if digits > 0 && suffix.is_empty() && !JAPANESE_LIKE_TECH_WORDS.contains(prefix) {
                return Some(len);
            }
            if suffix.is_empty()
                || !starts_japanese_follower(suffix)
                || !unambiguous_consonant_boundary(&word[..len], suffix)
            {
                return None;
            }
            // A tech word that reads as ordinary Japanese romaji never splits
            // off a romaji suffix: `bunshi` is ぶんし, not `bunし`.
            if JAPANESE_LIKE_TECH_WORDS.contains(prefix) {
                return None;
            }
            // A complete follower is enough when the tech word cannot be read
            // as Japanese romaji, so `pythondewrite` splits but `maintenance`
            // and `sometime` never do.
            let splits = valid_mixed_japanese_suffix(suffix)
                || (!is_valid_romaji(prefix) && starts_complete_japanese_follower(suffix));
            splits.then_some(len)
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
    is_valid_romaji(suffix)
        || japanese_ascii_tail_split(suffix).is_some()
        || mixed_japanese_ascii_spans(suffix).is_some()
}

fn mixed_japanese_ascii_spans(suffix: &str) -> Option<Vec<Range<usize>>> {
    let bytes = suffix.as_bytes();
    let mut position = 0;
    let mut spans = Vec::new();
    while position < suffix.len() {
        if !bytes[position].is_ascii_lowercase() {
            return None;
        }
        let japanese_start = position;
        while position < suffix.len() && bytes[position].is_ascii_lowercase() {
            position += 1;
        }
        let lowercase = &suffix[japanese_start..position];
        if let Some((japanese_len, tech_len)) = lowercase_japanese_tech_split(lowercase) {
            let japanese_end = japanese_start + japanese_len;
            let tech_end = japanese_end + tech_len;
            spans.push(japanese_end..tech_end);
            position = tech_end;
            continue;
        }
        if !is_valid_romaji(lowercase) {
            return None;
        }
        if position == suffix.len() {
            if spans.is_empty() && !starts_complete_japanese_follower(lowercase) {
                return None;
            }
            return Some(spans);
        }
        if !fully_composes_as_romaji(lowercase) || !starts_complete_japanese_follower(lowercase) {
            return None;
        }

        let english_len = chained_english_prefix_len(&suffix[position..])?;
        spans.push(position..position + english_len);
        position += english_len;
    }
    Some(spans)
}

fn fully_composes_as_romaji(text: &str) -> bool {
    !text.is_empty()
        && text
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte == b'\'')
        && composes_without_literals(text, false)
}

fn bounded_chainable_tech_prefix_len(text: &str) -> Option<usize> {
    let tech_len = chainable_tech_prefix_len(text)?;
    let tech = &text[..tech_len];
    let after = &text[tech_len..];
    (after.is_empty()
        || (starts_japanese_follower(after)
            && unambiguous_consonant_boundary(tech, after)
            && (valid_mixed_japanese_suffix(after)
                || (starts_complete_japanese_follower(after) && !is_valid_romaji(tech)))))
    .then_some(tech_len)
}

fn all_same_byte(text: &str) -> bool {
    let Some(&first) = text.as_bytes().first() else {
        return false;
    };
    text.bytes().all(|byte| byte == first)
}

fn is_capitalized_non_romaji_english(token: &str, lower: &str) -> bool {
    let bytes = token.as_bytes();
    bytes.len() >= 4
        && bytes.len() <= 32
        && bytes[0].is_ascii_uppercase()
        && bytes[1..].iter().all(u8::is_ascii_lowercase)
        && !all_same_byte(lower)
        && !is_valid_romaji(lower)
}

fn capitalized_unlisted_prefix_len(word: &str) -> Option<usize> {
    let bytes = word.as_bytes();
    if bytes.len() < 4
        || !bytes[0].is_ascii_uppercase()
        || !bytes[1].is_ascii_lowercase()
        || !bytes[1..].iter().all(u8::is_ascii_lowercase)
    {
        return None;
    }
    let lower = word.to_ascii_lowercase();
    lowercase_span_before_japanese(&lower)
}

fn japanese_prefix_ending_len(japanese: &str) -> Option<usize> {
    JAPANESE_PREFIX_ENDINGS.iter().find_map(|ending| {
        let stem = japanese.strip_suffix(ending)?;
        (stem.is_empty() || fully_composes_as_romaji(stem)).then_some(ending.len())
    })
}

fn is_compound_particle(pair: &str) -> bool {
    matches!(
        pair,
        "demo"
            | "nimo"
            | "tomo"
            | "niha"
            | "deha"
            | "toha"
            | "noha"
            | "noga"
            | "nowo"
            | "noni"
            | "node"
            | "noto"
            | "nomo"
            | "heha"
            | "hemo"
            | "heno"
    )
}

fn lowercase_english_prefix_len(text: &str, prev_japanese: Option<&str>) -> Option<usize> {
    let len = lowercase_span_before_japanese(text)?;
    // Look past a leading particle or Japanese clause once. Recursively checking
    // every possible split causes repeated particles to multiply keystroke work.
    let particle_before_english = JAPANESE_PREFIX_ENDINGS.iter().any(|ending| {
        if len <= ending.len() || !text.starts_with(ending) {
            return false;
        }
        if let Some(prev) = prev_japanese
            && ending.len() == 2
            && let Some(prev_ending_len) = japanese_prefix_ending_len(prev)
            && prev_ending_len == 2
        {
            let prev_tail = &prev[prev.len() - 2..];
            let pair = [prev_tail, ending].concat();
            let repeated_run = prev.len() >= 4 && &prev[prev.len() - 4..prev.len() - 2] == *ending;
            if !is_compound_particle(&pair) && !(prev_tail == *ending && repeated_run) {
                return false;
            }
        }
        let after_ending = &text[ending.len()..];
        bounded_chainable_tech_prefix_len(after_ending).is_some()
            || lowercase_span_before_japanese(after_ending).is_some()
            || lowercase_english_tail_len(after_ending).is_some()
    });
    if particle_before_english {
        return None;
    }
    let clause_before_english = (5..len).any(|cut| {
        let prefix = &text[..cut];
        let rest = &text[cut..];
        complete_romaji_segment(prefix)
            && japanese_prefix_ending_len(prefix).is_some()
            && !VOWEL_ENGLISH_SUBWORDS.contains(&prefix)
            && (bounded_chainable_tech_prefix_len(rest).is_some()
                || lowercase_span_before_japanese(rest).is_some()
                || lowercase_english_tail_len(rest).is_some())
    });
    (!clause_before_english).then_some(len)
}

/// Rejects a chopped-off English ending (`generato` + `rdekensaku` or
/// `rwotsukau`) where 1-2 non-`s` consonants precede a complete Japanese suffix.
fn is_chopped_tail_before_japanese(text: &str) -> bool {
    !text.starts_with('s')
        && (1..=2.min(text.len().saturating_sub(2))).any(|cut| {
            text[..cut]
                .bytes()
                .all(|byte| !matches!(byte, b'a' | b'i' | b'u' | b'e' | b'o'))
                && starts_complete_japanese_follower(&text[cut..])
                && fully_composes_as_romaji(&text[cut..])
        })
}

fn lowercase_english_tail_len(text: &str) -> Option<usize> {
    if text.len() < 3 || text.len() > 32 || !text.bytes().all(|byte| byte.is_ascii_lowercase()) {
        return None;
    }
    if all_same_byte(text) || is_valid_romaji(text) {
        return None;
    }
    let has_vowel = text
        .bytes()
        .any(|byte| matches!(byte, b'a' | b'i' | b'u' | b'e' | b'o'));
    if text.len() == 3 && has_vowel {
        return None;
    }
    if is_chopped_tail_before_japanese(text) {
        return None;
    }
    let particle_before_english = JAPANESE_PREFIX_ENDINGS.iter().any(|ending| {
        text.len() > ending.len()
            && text.starts_with(ending)
            && (bounded_chainable_tech_prefix_len(&text[ending.len()..]).is_some()
                || lowercase_span_before_japanese(&text[ending.len()..]).is_some())
    });
    (!particle_before_english).then_some(text.len())
}

fn lowercase_span_before_japanese(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let has_cwo_digraph = ["swo", "two", "dwo", "kwo", "gwo", "zwo"]
        .iter()
        .any(|digraph| text.contains(digraph));
    if !bytes.first().is_some_and(u8::is_ascii_lowercase)
        || (!has_cwo_digraph && is_valid_romaji(text))
        || is_chopped_tail_before_japanese(text)
    {
        return None;
    }
    // Limit speculative matches to short unlisted words during live typing.
    let lowercase_len = bytes
        .iter()
        .take(32)
        .take_while(|byte| byte.is_ascii_lowercase())
        .count();
    (3..=lowercase_len).find(|&len| {
        let candidate = &text[..len];
        let after = &text[len..];
        if after.is_empty()
            || all_same_byte(candidate)
            || !starts_complete_japanese_follower(after)
            || fully_composes_as_romaji(candidate)
        {
            return false;
        }
        let has_vowel = candidate
            .bytes()
            .any(|byte| matches!(byte, b'a' | b'i' | b'u' | b'e' | b'o'));
        if len == 3 {
            if has_vowel || is_valid_romaji(candidate) {
                return false;
            }
        } else if !has_vowel && is_valid_romaji(candidate) {
            return false;
        }
        // Avoid splitting an unlisted vowel-ending English word at a bare
        // particle-like ending (`exclude` -> `exclu`+`de`, `online` -> `onli`+`ne`)
        // or before a doubled follower (`upgradedekensaku` -> `upgra`+`dedekensaku`).
        if candidate
            .as_bytes()
            .last()
            .is_some_and(|byte| matches!(byte, b'a' | b'i' | b'u' | b'e' | b'o'))
            && !TECH_WORDS.contains(&candidate)
            && !VOWEL_ENGLISH_SUBWORDS.contains(&candidate)
            && !after.starts_with("wo")
            && (after.len() <= 2
                || after == "site"
                || (after.len() > 2
                    && matches!(&after[..2], "de" | "ne" | "no" | "to")
                    && starts_complete_japanese_follower(&after[2..])))
        {
            return false;
        }
        if after.len() > 2
            && !after.starts_with("yori")
            && matches!(&after[..2], "wa" | "ne" | "yo" | "zo" | "ze")
        {
            return false;
        }
        if ["swo", "two", "dwo", "kwo", "gwo", "zwo"]
            .iter()
            .any(|digraph| after.contains(digraph))
        {
            return false;
        }
        let complete_suffix = if after.bytes().all(|byte| byte.is_ascii_lowercase()) {
            fully_composes_as_romaji(after)
        } else {
            after.as_bytes().last().is_some_and(|byte| {
                byte.is_ascii_uppercase()
                    || byte.is_ascii_digit()
                    || matches!(byte, b'a' | b'i' | b'u' | b'e' | b'o' | b'n')
            }) && valid_mixed_japanese_suffix(after)
        };
        complete_suffix && unambiguous_consonant_boundary(candidate, after)
    })
}

/// Returns the ASCII span inside `rest` that follows a Japanese romaji prefix,
/// as `(skip, len)` byte offsets relative to `rest`.
fn japanese_then_english(rest: &str, at_start: bool) -> Option<(usize, usize)> {
    let mut direct_match: Option<(usize, usize)> = None;
    let mut tail_match: Option<(usize, usize)> = None;
    for japanese_len in 1..rest.len() {
        let japanese = &rest[..japanese_len];
        if !japanese.ends_with(['a', 'i', 'u', 'e', 'o', 'n'])
            || !japanese.bytes().all(|byte| byte.is_ascii_lowercase())
            || !is_valid_romaji(japanese)
            || VOWEL_ENGLISH_SUBWORDS.contains(&japanese)
        {
            continue;
        }
        let ends_with_ending = japanese_prefix_ending_len(japanese).is_some();
        let follower_boundary = !at_start && starts_complete_japanese_follower(japanese);
        let next = rest.as_bytes()[japanese_len];
        let direct_n_base = japanese_len >= 4
            && japanese.ends_with('n')
            && next.is_ascii_alphabetic()
            && fully_composes_as_romaji(japanese);
        let direct_word_boundary =
            direct_n_base && !matches!(next, b'a' | b'i' | b'u' | b'e' | b'o' | b'y');
        let direct_vowel_y_boundary =
            direct_n_base && matches!(next, b'a' | b'i' | b'u' | b'e' | b'o' | b'y');
        if !(ends_with_ending
            || follower_boundary
            || direct_word_boundary
            || direct_vowel_y_boundary)
        {
            continue;
        }

        let remainder = &rest[japanese_len..];
        let allow_known_tech = |tech_len: usize| {
            let tech = &remainder[..tech_len];
            if tech == "ng" && japanese.ends_with('i') {
                return false;
            }
            if direct_vowel_y_boundary && (tech_len < 3 || JAPANESE_LIKE_TECH_WORDS.contains(&tech))
            {
                return false;
            }
            if at_start && japanese_len <= 2 && fully_composes_as_romaji(tech) {
                return false;
            }
            true
        };

        let allow_unlisted_here = !at_start || japanese_len >= 4;
        let strong_len = bounded_chainable_tech_prefix_len(remainder)
            .filter(|&len| allow_known_tech(len))
            .or_else(|| {
                if !allow_unlisted_here || (direct_vowel_y_boundary && is_valid_romaji(rest)) {
                    None
                } else {
                    lowercase_english_prefix_len(remainder, Some(japanese))
                }
            })
            .or_else(|| {
                (!direct_vowel_y_boundary)
                    .then(|| ascii_tail_len(remainder))
                    .flatten()
            });
        if let Some(english_len) = strong_len {
            if ends_with_ending || follower_boundary {
                if let Some((prev_skip, prev_len)) = direct_match
                    && japanese_len < prev_skip + prev_len
                {
                    continue;
                }
                return Some((japanese_len, english_len));
            }
            direct_match.get_or_insert((japanese_len, english_len));
            continue;
        }

        if allow_unlisted_here
            && (ends_with_ending || follower_boundary)
            && let Some(english_len) = lowercase_english_tail_len(remainder)
        {
            let should_update = match tail_match {
                None => true,
                Some((prev_skip, _)) => {
                    let delta = japanese_len - prev_skip;
                    delta >= 4
                        || (delta == 2
                            && prev_skip >= 2
                            && is_compound_particle(&rest[prev_skip - 2..japanese_len]))
                }
            };
            if should_update {
                tail_match = Some((japanese_len, english_len));
            }
        }
    }
    direct_match.or(tail_match)
}

/// Length of the ASCII tail that starts with an uppercase acronym, a
/// capitalized English/tech word, or a mixed-case identifier.
fn ascii_tail_len(text: &str) -> Option<usize> {
    if !text.as_bytes().first().is_some_and(u8::is_ascii_uppercase) {
        return None;
    }
    let detector_len = EnglishDetector.english_prefix_len(text);
    if detector_len != 0 {
        return Some(detector_len);
    }
    if let Some(len) = uppercase_ascii_tail_len(text) {
        return Some(len);
    }
    capitalized_tech_prefix_len(text)
}

fn uppercase_ascii_tail_len(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let upper = bytes
        .iter()
        .take_while(|byte| byte.is_ascii_uppercase())
        .count();
    if upper == 0 {
        return None;
    }
    let digits = bytes[upper..]
        .iter()
        .take_while(|byte| byte.is_ascii_digit())
        .count();
    let len = upper + digits;
    if upper >= 2 || len == text.len() {
        return Some(len);
    }
    // A lone capital is only an acronym when Japanese romaji follows it.
    let after = &text[len..];
    (upper == 1 && starts_japanese_follower(after) && valid_mixed_japanese_suffix(after))
        .then_some(len)
}

/// Lowercase words that only `is_english` accepts through a consonant cluster
/// still end before a Japanese follower, e.g. `scrollwo` and `chromede`.
fn cluster_japanese_cut(word: &str) -> Option<usize> {
    if !word.bytes().all(|byte| byte.is_ascii_lowercase()) {
        return None;
    }
    let lower = word.to_ascii_lowercase();
    if !["str", "spl", "spr", "scr", "thr", "chr"]
        .iter()
        .any(|cluster| lower.starts_with(cluster))
    {
        return None;
    }
    (3..word.len()).rev().find(|&cut| {
        let (prefix, suffix) = word.split_at(cut);
        starts_complete_japanese_follower(suffix)
            && valid_mixed_japanese_suffix(suffix)
            && unambiguous_consonant_boundary(prefix, suffix)
    })
}

fn lowercase_japanese_tech_split(text: &str) -> Option<(usize, usize)> {
    (1..text.len()).find_map(|japanese_len| {
        let japanese = &text[..japanese_len];
        if !japanese.ends_with(['a', 'i', 'u', 'e', 'o', 'n'])
            || !starts_complete_japanese_follower(japanese)
            || !is_valid_romaji(japanese)
        {
            return None;
        }
        let remainder = &text[japanese_len..];
        let tech_len = chainable_tech_prefix_len(remainder)?;
        let tech = &remainder[..tech_len];
        let after = &remainder[tech_len..];
        (after.is_empty()
            || (starts_japanese_follower(after)
                && valid_mixed_japanese_suffix(after)
                && (after.starts_with("wo") || unambiguous_consonant_boundary(tech, after))))
        .then_some((japanese_len, tech_len))
    })
}

/// Tech words that are also common Japanese romaji, so they only split off a
/// following Japanese particle in unambiguous positions.
const JAPANESE_LIKE_TECH_WORDS: &[&str] = &[
    "main", "kotoha", "some", "none", "todo", "use", "log", "let", "win", "ok", "fn", "in", "no",
    "to", "bun",
];

fn is_product_token(token: &str) -> bool {
    let stem = token.trim_end_matches(|ch: char| ch.is_ascii_digit());
    let lower = token.to_ascii_lowercase();
    (token.len() != stem.len() && TECH_WORDS.contains(&&lower[..stem.len()]))
        || (token.bytes().any(|b| b.is_ascii_lowercase()) && TECH_WORDS.contains(&lower.as_str()))
}

fn chainable_tech_prefix_len(text: &str) -> Option<usize> {
    TECH_WORDS
        .iter()
        .filter_map(|tech| {
            if !text.get(..tech.len())?.eq_ignore_ascii_case(tech) {
                return None;
            }
            let after = &text[tech.len()..];
            let digits = after.bytes().take_while(u8::is_ascii_digit).count();
            (!JAPANESE_LIKE_TECH_WORDS.contains(tech) || after.starts_with("wo"))
                .then_some(tech.len() + digits)
        })
        .max()
}

fn chained_english_prefix_len(text: &str) -> Option<usize> {
    let detector_len = EnglishDetector.english_prefix_len(text);
    if detector_len != 0 {
        return Some(detector_len);
    }
    if let Some(len) = capitalized_tech_prefix_len(text) {
        return Some(len);
    }
    let bytes = text.as_bytes();
    if !bytes.first().is_some_and(u8::is_ascii_uppercase) {
        return None;
    }
    let acronym_len = bytes
        .iter()
        .take_while(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit())
        .count();
    if acronym_len == text.len() {
        return Some(acronym_len);
    }
    let suffix = &text[acronym_len..];
    (suffix
        .bytes()
        .next()
        .is_some_and(|byte| byte.is_ascii_lowercase())
        && starts_japanese_follower(suffix)
        && valid_mixed_japanese_suffix(suffix))
    .then_some(acronym_len)
}

fn capitalized_tech_prefix_len(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    if bytes.len() < 2 || !bytes[0].is_ascii_uppercase() || !bytes[1].is_ascii_lowercase() {
        return None;
    }
    let lower = text.to_ascii_lowercase();
    if let Some(len) = TECH_WORDS
        .iter()
        .filter_map(|prefix| {
            let suffix = lower.strip_prefix(prefix)?;
            (starts_japanese_follower(suffix) && valid_mixed_japanese_suffix(suffix))
                .then_some(prefix.len())
        })
        .max()
    {
        return Some(len);
    }
    TECH_WORDS
        .iter()
        .any(|prefix| prefix.starts_with(&lower))
        .then_some(text.len())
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
    let last = last.to_ascii_lowercase();
    let first = first.to_ascii_lowercase();
    let prefix_lower = prefix.to_ascii_lowercase();
    let known_non_japanese = TECH_WORDS.contains(&prefix_lower.as_str())
        && !JAPANESE_LIKE_TECH_WORDS.contains(&prefix_lower.as_str());
    if matches!(last, b'a' | b'i' | b'u' | b'e' | b'o') {
        return suffix.starts_with("wo")
            || (known_non_japanese && starts_complete_japanese_follower(suffix))
            || ((matches!(prefix_lower.as_str(), "api" | "cli" | "cpu" | "gpu" | "ime")
                || !is_valid_romaji(&prefix_lower))
                && (starts_complete_japanese_follower(suffix)
                    || starts_japanese_follower(suffix)));
    }
    if first == b'y' {
        // Keep `rusty` and `pushy` whole while allowing the `より` postposition.
        return suffix.to_ascii_lowercase().starts_with("yori")
            && !JAPANESE_LIKE_TECH_WORDS.contains(&prefix_lower.as_str());
    }
    if matches!(first, b'a' | b'i' | b'u' | b'e' | b'o') {
        return false;
    }
    if last == first {
        let stem = &prefix_lower[..prefix_lower.len() - 1];
        let known_long = known_non_japanese && prefix_lower.len() >= 4;
        let impossible_sokuon = !stem.is_empty()
            && (!fully_composes_as_romaji(stem) || (last != b'n' && stem.ends_with('n')));
        if !known_long && !impossible_sokuon {
            return false;
        }
    }
    if last == b't' && suffix.to_ascii_lowercase().starts_with("ch") {
        // `t` + `ch` is っ + ち, so the prefix does not end here.
        return false;
    }
    if last == b't' && first == b's' && !known_non_japanese {
        // `t` + `s` forms つ/つぁ…, so don't slice a romaji word like `kagitsuru`.
        let stem = &prefix_lower[..prefix_lower.len() - 1];
        if stem.is_empty() || fully_composes_as_romaji(stem) {
            return false;
        }
    }
    // `c`/`s` + `h` is a single kana, so `mac`+`hi` is まち and `os`+`ha` is
    // おしゃ rather than a tech prefix with a Japanese follower. An uppercase
    // suffix keeps its mixed-case acronym split, e.g. `OShaLinux`, and non-romaji
    // stems like `windows`+`ha` cannot form a native digraph.
    if matches!(last, b'c' | b's')
        && first == b'h'
        && suffix.bytes().all(|byte| byte.is_ascii_lowercase())
    {
        let stem = &prefix_lower[..prefix_lower.len() - 1];
        if stem.is_empty() || fully_composes_as_romaji(stem) {
            return false;
        }
    }
    true
}

fn mixed_address_prefix_len(address: &str) -> Option<usize> {
    // A complete path component such as /eiga is not /ei + the particle ga.
    if let Some((_, name)) = address.rsplit_once('/')
        && complete_romaji_segment(name)
    {
        return None;
    }
    (1..address.len()).rev().find(|&cut| {
        let (prefix, suffix) = address.split_at(cut);
        is_address_or_path(prefix)
            && is_valid_romaji(suffix)
            && !cuts_inside_uppercase_acronym_lowercase_run(address, cut)
            && (starts_complete_japanese_follower(suffix)
                || uppercase_acronym_romaji_boundary(address, cut)
                || (is_extension_path(prefix) && starts_japanese_follower(suffix)))
    })
}

fn uppercase_acronym_romaji_boundary(address: &str, cut: usize) -> bool {
    let bytes = address.as_bytes();
    let start = address[..cut]
        .rfind(['/', '\\'])
        .map_or(0, |separator| separator + 1);
    let segment = &bytes[start..cut];
    segment.first().is_some_and(u8::is_ascii_uppercase)
        && segment
            .iter()
            .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit())
        && bytes[cut].is_ascii_lowercase()
        && address.len() - cut >= 2
}

fn cuts_inside_uppercase_acronym_lowercase_run(address: &str, cut: usize) -> bool {
    let bytes = address.as_bytes();
    let start = address[..cut]
        .rfind(['/', '\\', '.'])
        .map_or(0, |separator| separator + 1);
    let segment = &bytes[start..cut];
    if !segment.first().is_some_and(u8::is_ascii_uppercase) {
        return false;
    }
    let acronym_len = segment
        .iter()
        .take_while(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit())
        .count();
    cut > start + acronym_len
        && bytes[cut - 1].is_ascii_lowercase()
        && bytes[cut].is_ascii_lowercase()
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
        let followed_by_sokuon = tail.get(2).is_some_and(|&third| {
            (*next != b'n' && *next == third) || tail[1..].starts_with(b"tch")
        });
        valid = !matches!(next, b'a' | b'i' | b'u' | b'e' | b'o' | b'y')
            && !followed_by_sokuon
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
    is_romaji_name_with_partial(token, false)
}

fn is_romaji_name_with_partial(token: &str, allow_trailing_partial: bool) -> bool {
    // Validate the whole reading so doubled consonants, long vowels and
    // quotes can cross a z/ shortcut. Reject ordinary slashes and extensions
    // before composing, since the composer also accepts path punctuation.
    if token.contains("z/") || (token.contains('-') && token.contains(['[', ']'])) {
        if token.split("z/").any(|part| {
            TECH_WORDS.contains(&part)
                || !part
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || matches!(b, b'-' | b'[' | b']' | b'\''))
        }) {
            return false;
        }
        return composes_without_literals(token, true);
    }
    if !token.contains('/') || token.contains("//") {
        return false;
    }
    let mut parts = token.split('/').peekable();
    let mut non_empty = 0;
    while let Some(part) = parts.next() {
        if part.is_empty() {
            continue;
        }
        non_empty += 1;
        // Allow committed-plus-pending trailing romaji only during top-level
        // span checks so path prefixes like `foo/bar` in `foo/barwo` still match.
        let is_trailing_pending = parts.peek().is_none()
            && !TECH_WORDS.contains(&part)
            && (is_pending_romaji(part)
                || (allow_trailing_partial
                    && part.bytes().all(|b| b.is_ascii_lowercase())
                    && is_valid_romaji(part)));
        let is_single_vowel = part.len() == 1
            && matches!(part, "a" | "i" | "u" | "e" | "o")
            && parts.peek().is_some_and(|next| next.is_empty());
        if !complete_romaji_segment(part) && !is_trailing_pending && !is_single_vowel {
            return false;
        }
    }
    non_empty > 0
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
        return token.bytes().any(|byte| byte.is_ascii_alphanumeric())
            && !is_romaji_name(token)
            && !tail.is_empty()
            && !head.contains([',', '[', ']'])
            && (head != "z" || tail.contains(['/', '.']));
    }
    is_extension_path(token)
}

fn is_extension_path(token: &str) -> bool {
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

    pub(crate) fn input_units_with_origin(
        &self,
        range: Range<usize>,
    ) -> Vec<(Range<usize>, Option<String>, Option<&str>)> {
        self.pieces
            .iter()
            .filter_map(|piece| {
                let start = piece.reading.start.max(range.start);
                let end = piece.reading.end.min(range.end);
                if start >= end {
                    return None;
                }
                let full_raw = piece.raw.clone().map(|raw| &self.raw_ascii[raw]);
                let raw = if start == piece.reading.start && end == piece.reading.end {
                    full_raw.map(str::to_owned)
                } else {
                    None
                };
                Some((start..end, raw, full_raw))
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
/// Applies English-mix detection when `auto_english_mix` is enabled.
pub fn romaji_to_hiragana(raw: &str) -> String {
    romaji_to_hiragana_with_options(raw, RomajiOptions::default())
}

/// Converts a complete romaji string with explicit input behavior options.
pub fn romaji_to_hiragana_with_options(raw: &str, options: RomajiOptions) -> String {
    if options.auto_english_mix && !raw.starts_with("z/") {
        let mut composition = Composition::default();
        composition.push_ascii_with_options(raw, true, true, options);
        return composition.reading;
    }
    let mut result = String::with_capacity(raw.len());
    romanize_with_options(raw, true, options, |_, kana| result.push_str(kana));
    result
}

fn slash_as_nakaguro(before: &str, after: &str) -> bool {
    if before.as_bytes().last().is_some_and(u8::is_ascii_digit)
        && after.as_bytes().first().is_some_and(u8::is_ascii_digit)
    {
        return false;
    }
    let Some(last) = before.chars().next_back() else {
        return true;
    };
    let japanese_or_punct = matches!(
        last,
        'ぁ'..='ゖ'
            | 'ァ'..='ヺ'
            | 'ー'
            | '一'..='鿿'
            | '、'
            | '。'
            | '・'
            | '「'
            | '」'
            | '『'
            | '』'
            | '！'
            | '？'
            | '/'
            | '['
            | ']'
            | ','
            | '.'
            | '-'
            | '~'
            | '!'
            | '?'
    ) || last.is_whitespace();
    if japanese_or_punct {
        return true;
    }
    let boundary = |ch: char| !ch.is_ascii_alphabetic();
    let tail = before.rsplit(boundary).next().unwrap_or_default();
    !tail.is_empty()
        && tail.bytes().all(|b| b.is_ascii_lowercase())
        && fully_composes_as_romaji(tail)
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
        if tail[0] == b'/' && slash_as_nakaguro(&raw[..offset], &raw[offset + 1..]) {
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

/// Whether the entire input would remain pending during incremental typing.
pub fn is_pending_romaji(raw: &str) -> bool {
    !raw.is_empty()
        && raw.is_ascii()
        && romanize_with_options(raw, false, RomajiOptions::default(), |_, _| {}) == raw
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
