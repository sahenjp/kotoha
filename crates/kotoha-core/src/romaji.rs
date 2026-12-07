//! Romaji composition, English spans, and kana and width transformations.

use std::ops::Range;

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
        if token
            .as_bytes()
            .windows(2)
            .any(|pair| pair[0].is_ascii_lowercase() && pair[1].is_ascii_uppercase())
        {
            return true;
        }
        let lower = token.to_ascii_lowercase();
        matches!(
            lower.as_str(),
            "str"
                | "git"
                | "rust"
                | "http"
                | "https"
                | "async"
                | "await"
                | "cargo"
                | "docker"
                | "sql"
                | "fn"
                | "let"
                | "pub"
                | "const"
                | "struct"
                | "trait"
                | "impl"
                | "enum"
                | "use"
                | "match"
                | "return"
                | "mut"
                | "type"
                | "bool"
                | "false"
                | "true"
                | "null"
                | "json"
                | "python"
                | "javascript"
                | "typescript"
                | "string"
                | "hello"
                | "world"
                | "test"
                | "print"
                | "main"
                | "class"
        ) || ["str", "spl", "spr", "scr", "thr", "chr"]
            .iter()
            .any(|cluster| lower.starts_with(cluster))
    }

    /// Returns the byte ranges to preserve as ASCII within mixed input.
    pub fn spans(&self, raw: &str) -> Vec<Range<usize>> {
        let mut spans = Vec::new();
        for (start, token) in chunks(raw, |ch| {
            ch.is_ascii_graphic() && !matches!(ch, ',' | '<' | '>' | '"')
        }) {
            let address = token.trim_end_matches(['.', ';', '!']);
            let (address, leading) = match address.as_bytes().first() {
                Some(b'[') if address.ends_with(']') => (&address[1..address.len() - 1], 1),
                Some(b'(') if address.ends_with(')') => (&address[1..address.len() - 1], 1),
                _ => (address, 0),
            };
            if is_address_or_path(address) {
                spans.push(start + leading..start + leading + address.len());
                continue;
            }
            for (offset, word) in chunks(token, |ch| {
                ch.is_ascii_alphanumeric() || matches!(ch, '_' | '\'')
            }) {
                if self.is_english(word) {
                    let begin = start + offset;
                    spans.push(begin..begin + word.len());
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
        return !tail.is_empty()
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
    pub(crate) fn push_ascii(&mut self, raw: &str, final_run: bool, flush: bool) {
        let base = self.raw_ascii.len();
        self.raw_ascii.push_str(raw);
        let mut cursor = 0;
        for english in EnglishDetector.spans(raw) {
            self.push_romaji(&raw[cursor..english.start], base + cursor, true);
            let start = self.reading.len();
            self.emit(
                &raw[english.clone()],
                Some(base + english.start..base + english.end),
            );
            self.english_ranges.push(start..self.reading.len());
            cursor = english.end;
        }
        self.push_romaji(&raw[cursor..], base + cursor, flush || !final_run);
    }

    fn push_romaji(&mut self, raw: &str, base: usize, flush: bool) {
        let pending = romanize(raw, flush, |range, kana| {
            self.emit(kana, Some(base + range.start..base + range.end));
        });
        self.pending_romaji.push_str(pending);
    }

    pub(crate) fn push_kana(&mut self, text: &str) {
        self.emit(text, None);
    }

    fn emit(&mut self, text: &str, raw: Option<Range<usize>>) {
        let start = self.reading.len();
        self.reading.push_str(text);
        self.pieces.push(Piece {
            reading: start..self.reading.len(),
            raw,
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
            if piece.reading.start != position || piece.reading.end > range.end {
                return None;
            }
            result.push_str(&self.raw_ascii[piece.raw.clone()?]);
            position = piece.reading.end;
        }
        (position == range.end && !result.is_empty()).then_some(result)
    }
}

/// Converts a complete romaji string, flushing a trailing `n`.
/// Use `LiveSession` for incremental input and English detection.
pub fn romaji_to_hiragana(raw: &str) -> String {
    let mut result = String::with_capacity(raw.len());
    romanize(raw, true, |_, kana| result.push_str(kana));
    result
}

fn romanize(raw: &str, flush: bool, mut emit: impl FnMut(Range<usize>, &str)) -> &str {
    let lower = raw.to_ascii_lowercase();
    let mut offset = 0;
    while offset < raw.len() {
        let tail = &lower.as_bytes()[offset..];
        let matched = (1..=tail.len().min(4))
            .rev()
            .find_map(|len| syllable(&tail[..len]).map(|kana| (len, kana)));
        let unit = if let Some(unit) = matched {
            Some(unit)
        } else if let [b'n', next, ..] = tail {
            (!matches!(next, b'a' | b'i' | b'u' | b'e' | b'o' | b'y')).then_some((1, "ん"))
        } else if let [first, second, ..] = tail {
            let doubled = first == second
                && matches!(first, b'b'..=b'd' | b'f'..=b'h' | b'j'..=b'm' | b'p'..=b't' | b'v'..=b'z');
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
