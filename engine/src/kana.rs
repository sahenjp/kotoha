//! Romaji input and kana helpers.

/// `keys kana` lines.
const TABLE: &str = include_str!("romaji.txt");

#[derive(Debug, PartialEq)]
pub enum Step {
    Wait,
    Emit { used: usize, kana: String },
}

fn rows() -> impl Iterator<Item = (&'static [u8], &'static str)> {
    TABLE.lines().filter_map(|l| l.split_once(' ')).map(|(k, v)| (k.as_bytes(), v))
}

/// Converts the first complete unit of `keys`, longest match first.
/// `last` means no more keys are coming, which flushes a trailing `n`.
pub fn step(keys: &[u8], last: bool) -> Step {
    let Some(&first) = keys.first() else { return Step::Wait };
    if !last && rows().any(|(k, _)| k.len() > keys.len() && k.starts_with(keys)) {
        return Step::Wait;
    }
    let emit = |used, kana: &str| Step::Emit { used, kana: kana.to_owned() };
    if let Some((k, v)) = rows().filter(|(k, _)| keys.starts_with(k)).max_by_key(|(k, _)| k.len()) {
        return emit(k.len(), v);
    }
    let consonant = first.is_ascii_lowercase() && !b"aiueo".contains(&first);
    match keys.get(1) {
        _ if first == b'n' => emit(1, "ん"),
        Some(&c) if consonant && (c == first || (first, c) == (b't', b'c')) => emit(1, "っ"),
        _ => emit(1, &char::from(first).to_string()),
    }
}

/// Converts a whole key sequence, leaving unfinished keys as typed.
pub fn spell(keys: &str, last: bool) -> String {
    let (k, mut at, mut out) = (keys.as_bytes(), 0, String::new());
    while at < k.len() {
        match step(&k[at..], last) {
            Step::Wait => {
                out.push_str(&keys[at..]);
                break;
            }
            Step::Emit { used, kana } => {
                out.push_str(&kana);
                at += used;
            }
        }
    }
    out
}

pub fn kata(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            'ぁ'..='ゖ' | 'ゝ' | 'ゞ' => char::from_u32(c as u32 + 0x60).unwrap(),
            _ => c,
        })
        .collect()
}

pub fn hira(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            'ァ'..='ヶ' | 'ヽ' | 'ヾ' => char::from_u32(c as u32 - 0x60).unwrap(),
            _ => c,
        })
        .collect()
}

pub fn half_kata(s: &str) -> String {
    const FULL: &str = "ァアィイゥウェエォオカガキギクグケゲコゴサザシジスズセゼソゾタダチヂッツヅテデトドナニヌネノハバパヒビピフブプヘベペホボポマミムメモャヤュユョヨラリルレロワヲンヴー。「」、・";
    const HALF: &str = "ｧ ｱ ｨ ｲ ｩ ｳ ｪ ｴ ｫ ｵ ｶ ｶﾞ ｷ ｷﾞ ｸ ｸﾞ ｹ ｹﾞ ｺ ｺﾞ ｻ ｻﾞ ｼ ｼﾞ ｽ ｽﾞ ｾ ｾﾞ ｿ ｿﾞ ﾀ ﾀﾞ ﾁ ﾁﾞ ｯ ﾂ ﾂﾞ ﾃ ﾃﾞ ﾄ ﾄﾞ ﾅ ﾆ ﾇ ﾈ ﾉ ﾊ ﾊﾞ ﾊﾟ ﾋ ﾋﾞ ﾋﾟ ﾌ ﾌﾞ ﾌﾟ ﾍ ﾍﾞ ﾍﾟ ﾎ ﾎﾞ ﾎﾟ ﾏ ﾐ ﾑ ﾒ ﾓ ｬ ﾔ ｭ ﾕ ｮ ﾖ ﾗ ﾘ ﾙ ﾚ ﾛ ﾜ ｦ ﾝ ｳﾞ ｰ ｡ ｢ ｣ ､ ･";
    let mut out = String::new();
    for c in kata(s).chars() {
        match FULL.chars().position(|f| f == c) {
            Some(i) => out.push_str(HALF.split(' ').nth(i).unwrap()),
            None => out.push(c),
        }
    }
    out
}

pub fn wide(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            ' ' => '　',
            '!'..='~' => char::from_u32(c as u32 + 0xfee0).unwrap(),
            _ => c,
        })
        .collect()
}

pub fn is_kana(c: char) -> bool {
    matches!(c, 'ぁ'..='ゖ' | 'ァ'..='ヶ' | 'ー' | 'ゝ' | 'ゞ')
}

pub fn is_kanji(c: char) -> bool {
    matches!(c, '一'..='鿿' | '㐀'..='䶿' | '々' | '〆' | '豈'..='﫿')
}

const PUNCT: &str = "、。「」！？〜・…（）『』‥←↓↑→　";

/// Dictionary key code for a reading character; 0 when it cannot be a key.
pub fn code(c: char) -> u8 {
    match c {
        'ぁ'..='ゖ' => (c as u32 - 0x3041) as u8 + 1,
        'ー' => 90,
        'ゝ' => 91,
        'ゞ' => 92,
        '!'..='~' => (c as u32 - 0x21) as u8 + 128,
        _ => PUNCT.chars().position(|p| p == c).map_or(0, |i| i as u8 + 100),
    }
}

pub fn encode(s: &str) -> Vec<u8> {
    s.chars().map(code).collect()
}

pub fn decode(k: &[u8]) -> String {
    k.iter()
        .filter_map(|&b| match b {
            1..=86 => char::from_u32(0x3040 + b as u32),
            90 => Some('ー'),
            91 => Some('ゝ'),
            92 => Some('ゞ'),
            100..=127 => PUNCT.chars().nth(b as usize - 100),
            128..=221 => Some((b - 128 + 0x21) as char),
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn romaji() {
        for (keys, last, want) in [
            ("kyouhaiitenki", false, "きょうはいいてんき"),
            ("toukyouto", false, "とうきょうと"),
            ("fairu", false, "ふぁいる"),
            ("hon", false, "ほn"),
            ("hon", true, "ほん"),
            ("honnya", false, "ほんや"),
            ("hon'ya", false, "ほんや"),
            ("kinyou", false, "きにょう"),
            ("kantan", true, "かんたん"),
            ("kitte", false, "きって"),
            ("matcha", false, "まっちゃ"),
            ("zasshi", false, "ざっし"),
            ("xtu", false, "っ"),
            ("kak", false, "かk"),
            ("kyouhak", true, "きょうはk"),
            ("1ko", false, "1こ"),
            ("a-,.", false, "あー、。"),
            ("[a]", false, "「あ」"),
        ] {
            assert_eq!(spell(keys, last), want, "{keys}");
        }
    }
}
