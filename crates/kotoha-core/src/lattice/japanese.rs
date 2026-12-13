//! Reading-local features. Costs are independent of the predecessor, so a
//! shared Viterbi transition for a given POS remains exact.
use crate::{EntryRef, Lexicon};

// Mozc OSS id.def. Probe an actual entry before using the POS layout: a
// custom Lexicon can have a completely different numbering and cost scale.
const VERBAL_NOUN: u16 = 1841;
const GIVEN_NAME: u16 = 1922;
pub(super) const NOUN: u16 = 1851;
pub(super) const NUMBER: u16 = 2044;
pub(super) const COUNTER: u16 = 2011;

pub(super) fn mozc(lexicon: &dyn Lexicon) -> bool {
    let mut found = false;
    lexicon.visit_prefix_matches("にち", &mut |_, entry| {
        found |= entry.surface == "日" && entry.lid == COUNTER && entry.rid == COUNTER;
    });
    found
}

pub(super) fn adjustment(left: &str, key: &str, right: &str, entry: EntryRef<'_>) -> i64 {
    let word = entry.surface;
    // In Japanese prose prefer kana for spelled-out loanwords, leaving
    // acronyms and standalone conversion unchanged.
    if (!left.is_empty() || !right.is_empty())
        && word.len() >= 4
        && word.bytes().all(|b| b.is_ascii_alphabetic())
        && word.bytes().any(|b| b.is_ascii_lowercase())
        && key.starts_with(|c| matches!(c, 'ぁ'..='ゖ'))
    {
        return 2200;
    }
    // 半濁音 normally follows a moraic nasal or a geminate. Prefer an
    // exact katakana loanword over a speculative unvoiced surname elsewhere.
    if !left.is_empty()
        && !left.ends_with(['っ', 'ん'])
        && key.starts_with(['ぱ', 'ぴ', 'ぷ', 'ぺ', 'ぽ'])
        && key.len() >= 9
        && word == crate::hira_to_kata(key)
    {
        return -3000;
    }
    // 一昨 is a bound temporal prefix (一昨年, 一昨夜, 一昨日).
    if word == "一昨"
        && !["ねん", "や", "じつ", "ばん", "しゅう", "げつ"]
            .iter()
            .any(|s| right.starts_with(s))
    {
        return 3500;
    }
    if left.is_empty()
        && key.len() == 3
        && !right.is_empty()
        && !right.starts_with(['ー', 'ぁ', 'ぃ', 'ぅ', 'ぇ', 'ぉ', 'ゃ', 'ゅ', 'ょ'])
    {
        // Continuous conversion regularly starts in the middle of a phrase.
        // A particle or auxiliary here need not begin a sentence.
        if word == key && matches!(key, "の" | "に" | "は" | "を" | "が" | "も" | "た" | "な")
        {
            return -1600;
        }
    }
    if entry.lid == NUMBER && key.len() <= 6 && !right.is_empty() {
        return if right.starts_with("じゅう") {
            1100
        } else {
            0
        };
    }
    if entry.lid == NOUN && word.starts_with('一') && word.len() >= 9 && right.starts_with('に') {
        // Prefer lexicalized compounds over a numeral plus counters.
        return -1000;
    }
    if entry.lid == GIVEN_NAME
        && [
            "さくひん",
            "かんとく",
            "きょうじゅ",
            "しゅえん",
            "せんしゅ",
            "ちょ",
        ]
        .iter()
        .any(|k| right.starts_with(k))
    {
        return -450;
    }
    // The spelling of a given name is underdetermined by its reading.
    // Compress the frequency tail before case particles, preserving order.
    if entry.lid == GIVEN_NAME
        && !left.is_empty()
        && right.starts_with(['を', 'が', 'は', 'に', 'の'])
        && entry.cost > 4800
        && word.len() >= 6
    {
        return -i64::from((entry.cost - 4800).min(1800)) * 2 / 3;
    }
    if entry.lid == NOUN
        && word.len() >= 9
        && key.len() >= 15
        && word.chars().all(|c| ('一'..='龯').contains(&c))
    {
        return -200;
    }
    if left.ends_with('・')
        && word
            .chars()
            .next()
            .is_some_and(|c| ('ァ'..='ヶ').contains(&c))
    {
        return -550;
    }
    if entry.lid == VERBAL_NOUN
        && word.len() > 6
        && word.ends_with(['き', 'げ', 'い', 'え', 'し'])
        && ["じん", "しゃ", "にん"]
            .iter()
            .any(|k| right.starts_with(k))
    {
        // Okurigana are frequently dropped in occupational compounds.
        return 120;
    }
    if entry.cost > 0 && (3..=12).contains(&word.len()) {
        usage(left, word, right)
    } else {
        0
    }
}

pub(super) fn loanword(s: &str, after_dot: bool, mut emit: impl FnMut(usize, String, i64)) {
    let mut marked = false;
    let mut len = 0;
    for (i, c) in s.chars().enumerate() {
        if !matches!(c, 'ぁ'..='ゖ' | 'ー')
            || c == 'を'
            || (i >= 3 && matches!(c, 'が' | 'は' | 'で' | 'に' | 'の' | 'と' | 'も' | 'や'))
        {
            break;
        }
        if i >= 12 || (i >= 5 && !marked) {
            return;
        }
        marked |= matches!(c, 'ー' | 'ゔ' | 'ぁ' | 'ぃ' | 'ぇ' | 'ぉ');
        len += c.len_utf8();
    }
    if len >= 9 && marked && (after_dot || len / 3 <= 7) {
        emit(
            len,
            crate::hira_to_kata(&s[..len]),
            if after_dot { 5400 } else { 11500 } + 650 * (len / 3) as i64,
        );
    }
}

// Homophones with the same POS have identical matrix costs. Use case
// frames and productive affixes as local evidence. Work on the reading:
// neither left nor right requires a committed surface or an extra DP state.
fn usage(left: &str, word: &str, right: &str) -> i64 {
    let before = |keys: &[&str]| keys.iter().any(|&k| left.ends_with(k));
    let after = |keys: &[&str]| keys.iter().any(|&k| right.starts_with(k));
    // Keep each collocation class and its weight on one line.
    #[rustfmt::skip]
    let bonus = match word {
        // Particle and predicate combinations.
        "自信" if after(&["がな", "があ", "をも", "をな", "をうしな", "にみち", "をつけ"]) => 1550,
        "見当" if after(&["がつ", "をつけ", "はずれ", "もちが"]) => 2500,
        "信任" if after(&["をえ", "をうけ", "をと", "をあつ", "とうひょう", "あん"]) => 1100,
        "度" if after(&["をこえ", "をこす", "をすぎ", "をはず", "がすぎ"]) => 900,
        "性格" if after(&["がよ", "がわる", "のひと", "であ", "をし", "てき"]) => 1000,
        "司会" if after(&["をつと", "しゃ", "をたんとう", "しんこう", "をまか"]) => 1300,
        "務め" | "務める" if left.ends_with('を') => 1100,
        "努め" | "努める" if left.ends_with('に') => 1100,
        "勤め" | "勤める" if before(&["しゃに", "こうに", "てんに", "いんに", "やくしょに"]) => 1600,
        "継ぐ" | "継い" | "継ぎ" | "奪取" if left.ends_with('を') => 1100,
        "改称" | "移る" | "存する" if left.ends_with('に') => 1600,
        "欠け" | "欠ける" if before(&["せいに", "しんに", "かんに", "りょくに", "さに"]) => 1400,
        "もっ" if right.starts_with('て') && before(&["にちを", "かいを", "がつを", "そうを", "ねんを", "じを", "これを", "ほんじつを", "きょうを"]) => 1100,
        "鳴る" | "鳴っ" | "鳴り" if before(&["おとが", "べるが", "おんが", "でんわが", "おんせいが", "あらーむが", "かねが"]) => 1600,
        "跡" if after(&["をつぐ", "をつい", "をたど", "をおう", "をのこ", "をけす", "がのこ"]) => 1200,
        "死" if after(&["により", "によっ", "をとげ", "をいた", "をむか", "をのりこ"]) => 1000,
        "亡くなっ" if after(&["たひ", "たとし", "たあと", "たのは", "たかた", "たひと"]) => 700,
        "初め" if before(&["つきの", "がつの", "ねんの", "げつの", "せいきの", "しゅうの"]) => 900,
        // Noun modifiers and case selection.
        "追及" if before(&["せきにんを", "せきにんの", "ふせいを", "ぎわくを", "よざいを"]) => 1400,
        "追究" if before(&["しんりを", "げんいんを", "ほんしつを", "なぞを"]) => 1400,
        "追求" if before(&["りえきを", "りそうを", "こうふくを", "かちを"]) => 1400,
        "専攻" if before(&["がくを", "ごを", "れきしを", "おんがくを", "びじゅつを", "だいがくで"]) => 1300,
        "盗用" if before(&["ぶんを", "がぞうを", "きじを", "こーどを", "あいであを", "しゃしんを", "さくひんを"]) => 1300,
        "公演" if before(&["かん", "ほーる", "ありーな", "どーむ", "げきじょう", "らいぶ", "つあー"]) => 1200,
        "輩出" if before(&["がく", "こう", "こうが", "がくが", "さいを", "せんしゅを", "しゃを"]) => 1150,
        "政界" | "海外" if after(&["しんしゅつ", "いり", "にしんしゅつ", "からいんたい", "ふっき"]) => 2100,
        "要員" if before(&["さぎょう", "せんとう", "うんよう", "かんし", "うんてん", "せいび", "きゅうじょ"]) => 1600,
        "慣行" if after(&["にしたが", "をあらた", "をやめ", "をみなお", "をはいし"]) => 1600,
        "開設" if before(&["こうざを", "さいとを", "じむしょを", "ぺーじを", "まどぐちを", "なかに", "しないに"]) => 1300,
        "弱冠" if super::numbers::age(right) => 4000,
        // Productive technical compounds and suffixes.
        "板" if before(&["めん", "あんてい", "かくさん", "はんしゃ", "きんぞく", "こう", "せつぞく", "ぼうおん", "でんこう"]) => 1200,
        "間" if !left.is_empty() && after(&["で", "には", "をむす", "をつな", "におけ", "のこう", "のかんけい"]) => 950,
        "下部" | "上部" if before(&["へき", "ほんたい", "めん", "そうち", "ぞう", "ぶつ", "しゃたい"]) => 900,
        "兵" if after(&["がっこう", "たい", "し", "りょく", "きょく", "だん", "えい"]) => 750,
        "糖分" | "塩分" if after(&["のせっしゅ", "のかじょう", "をと", "をひか", "をふく", "をへら"]) => 950,
        "酸化" | "塩化" | "硫化" | "ヨウ化" | "フッ化" | "臭化" | "窒化" if after(&["ぎん", "すいそ", "どう", "てつ", "きん", "なとりうむ", "かりうむ", "あえん", "まぐねしうむ", "かるしうむ"]) => 3600,
        "性" if after(&["べつ", "さべつ", "いしき", "きょういく", "きのう", "はんざい", "こうどう"]) => 1100,
        "直交" if after(&["ざひょう", "へいめん", "ぎょうれつ", "へんかん", "きてい", "せいぶん"]) => 1400,
        "点" if before(&["にんいの", "ひとつの", "とくていの", "ちゅういすべき", "もんだいの"]) => 700,
        "多" if after(&["へんすう", "もくてき", "げんご", "きのう", "じげん", "ようそ", "じゅう"]) => 750,
        "関数" if before(&["すう", "ふくそ", "せいげん", "たいすう", "びぶん", "しすう", "せんけい"]) => 1700,
        "酒類" if after(&["はんばい", "せいぞう", "ちょうみりょう", "しょうひ", "ていきょう", "のめんきょ"]) => 2500,
        "征服" if before(&["せかい", "ちきゅう", "うちゅう", "たいりく", "ていこく"]) => 1200,
        "機体" if after(&["のじゅう", "のせっけい", "のひこう", "のぜん", "のこうぞう", "のそんしょう"]) => 1400,
        "過熱" if after(&["をおさ", "をぼうし", "をふせ", "ぎみ", "かん", "ほご"]) => 1400,
        "本機" if after(&["のせいのう", "をせいぞう", "をきょうか", "のそうさ", "とくゆう", "をしよう", "のしかく"]) => 1200,
        "軌道" if after(&["こうじ", "じょう", "へいよう", "しゅうせい", "をえが", "にの"]) => 1200,
        "架け" | "架ける" if before(&["はしを", "きょうを", "きょうに", "かわに", "はしに"]) && after(&["なお", "かえ", "わた", "る", "た"]) => 3000,
        "負わ" | "負う" | "負っ" if before(&["せきにんを", "ぎむを", "けがを", "きずを", "ふたんを", "さいむを"]) => 1000,
        "法定" if after(&["のぎむ", "きじゅん", "りそく", "そうぞく", "だいり", "じかん", "きげん"]) => 1000,
        "橋" if before(&["てっ", "ほどう", "つり", "だい", "へいよう", "れんらく", "りっきょう", "すいどう"]) => 800,
        "非難" if before(&["」と", "」などと", "』と", "せいふを", "せきにんを"]) => 950,
        "打ち取っ" | "打ち取る" if before(&["ごろに", "ふらいに", "だしゃを", "らいなーに"]) => 1100,
        "振れ" if before(&["じくが", "はりが", "ふりこが", "さゆうに", "じょうげに"]) => 3000,
        "姓" if after(&["をなの", "をかえ", "をえら", "をせんたく", "をもちい", "のへんこう"]) => 2200,
        _ => 0,
    };
    -bonus
}

// A spelled-out initialism followed by a digit is a much stronger signal
// than e.g. あい on its own. Keep a small fixed buffer until both are seen.
pub(super) fn initialism(s: &str) -> Option<(usize, String)> {
    const LETTERS: [(&str, u8); 26] = [
        ("えー", b'A'),
        ("びー", b'B'),
        ("しー", b'C'),
        ("でぃー", b'D'),
        ("いー", b'E'),
        ("えふ", b'F'),
        ("じー", b'G'),
        ("えいち", b'H'),
        ("あい", b'I'),
        ("じぇー", b'J'),
        ("けー", b'K'),
        ("える", b'L'),
        ("えむ", b'M'),
        ("えぬ", b'N'),
        ("おー", b'O'),
        ("ぴー", b'P'),
        ("きゅー", b'Q'),
        ("あーる", b'R'),
        ("えす", b'S'),
        ("てぃー", b'T'),
        ("ゆー", b'U'),
        ("ぶい", b'V'),
        ("だぶりゅー", b'W'),
        ("えっくす", b'X'),
        ("わい", b'Y'),
        ("ぜっと", b'Z'),
    ];
    const DIGITS: [&str; 10] = [
        "ぜろ",
        "わん",
        "つー",
        "すりー",
        "ふぉー",
        "ふぁいぶ",
        "しっくす",
        "せぶん",
        "えいと",
        "ないん",
    ];
    let mut bytes = [0; 8];
    let mut tail = s;
    let mut n = 0;
    while n < 7
        && let Some(&(key, b)) = LETTERS.iter().find(|(key, _)| tail.starts_with(key))
    {
        bytes[n] = b;
        n += 1;
        tail = &tail[key.len()..];
    }
    if n < 2 {
        return None;
    }
    let d = DIGITS.iter().position(|key| tail.starts_with(key))?;
    bytes[n] = b'0' + d as u8;
    Some((
        s.len() - tail.len() + DIGITS[d].len(),
        std::str::from_utf8(&bytes[..=n]).ok()?.to_owned(),
    ))
}
