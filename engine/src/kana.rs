//! Kana helpers and the binding to the Blood romaji engine.

unsafe extern "C" {
    fn kotoha_kana_step(keys: *const u8, len: usize, last: u32, out: *mut u8, cap: usize) -> u32;
}

pub enum Step {
    Wait,
    Emit { used: usize, kana: String },
}

/// Converts the first complete unit of `keys`. `last` flushes a trailing `n`.
pub fn step(keys: &[u8], last: bool) -> Step {
    let mut out = [0u8; 32];
    // SAFETY: both slices are valid for the call and do not overlap.
    let r = unsafe {
        kotoha_kana_step(keys.as_ptr(), keys.len(), last as u32, out.as_mut_ptr(), out.len())
    };
    let (used, len) = ((r >> 8) as usize, (r & 255) as usize);
    match std::str::from_utf8(&out[..len]) {
        Ok(s) if used > 0 && len > 0 => Step::Emit { used, kana: s.to_owned() },
        _ => Step::Wait,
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
