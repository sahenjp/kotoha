//! Candidate lists for one phrase.

use crate::{
    dict::Dict,
    kana,
    lattice::{Hint, Lattice, Seg},
};

#[derive(Clone, Debug)]
pub struct Cand {
    pub text: String,
    pub note: &'static str,
    /// Words behind a dictionary candidate, relative to the phrase.
    pub words: Vec<Seg>,
}

const MAX: usize = 90;

struct List(Vec<Cand>);

impl List {
    fn add(&mut self, text: String, note: &'static str, words: Vec<Seg>) {
        if !text.is_empty() && self.0.len() < MAX && self.0.iter().all(|c| c.text != text) {
            self.0.push(Cand { text, note, words });
        }
    }
}

/// Lists conversions of `reading`. `keys` is what was typed, if it is known.
pub fn list(dict: &Dict, reading: &str, left: u16, hints: &[Hint], keys: &str) -> Vec<Cand> {
    let mut l = List(vec![]);
    if let Some(w) = english(dict, reading, keys) {
        l.add(w, "英語", vec![]);
    }
    let paths = Lattice::new(dict, reading, left, hints).nbest(30);
    let floor = paths.first().map_or(0, |p| p.cost);
    for p in paths.iter().filter(|p| p.cost < floor + 5000) {
        let text = p.text();
        if !mixed(&text) {
            l.add(text.clone(), note(&text), p.words.clone());
        }
    }
    let top: Vec<String> = l.0.iter().take(4).map(|c| c.text.clone()).collect();
    let numbers = number(&top);
    let dates = dates(reading, today());
    for (at, (text, note)) in (1..).zip(numbers).chain((3..).zip(dates)) {
        l.0.retain(|c| c.text != text);
        l.0.insert(at.min(l.0.len()), Cand { text, note, words: vec![] });
    }
    let whole = |t: &str| vec![Seg { start: 0, end: reading.chars().count(), surface: t.to_owned() }];
    if l.0.len() < 9 {
        l.add(reading.to_owned(), "ひらがな", whole(reading));
        l.add(kana::kata(reading), "カタカナ", whole(&kana::kata(reading)));
    }
    if let Some(k) = dict.find(&kana::encode(reading)) {
        for e in dict.entries_of(k) {
            let s = dict.surface(e);
            l.add(s.to_owned(), note(s), whole(s));
        }
    }
    l.add(reading.to_owned(), "ひらがな", whole(reading));
    l.add(kana::kata(reading), "カタカナ", whole(&kana::kata(reading)));
    l.add(kana::half_kata(reading), "半角カナ", vec![]);
    if !keys.is_empty() {
        let proper = dict.latin(keys).unwrap_or(keys);
        l.add(proper.to_owned(), "英字", vec![]);
        l.add(keys.to_owned(), "英字", vec![]);
        l.add(kana::wide(keys), "全角英字", vec![]);
    }
    l.0
}

/// Recognises an English word whose keys do not spell kana.
pub fn english(dict: &Dict, reading: &str, keys: &str) -> Option<String> {
    let broken = reading.chars().any(|c| c.is_ascii_lowercase());
    (broken && keys.len() >= 3).then(|| dict.latin(keys)).flatten().map(str::to_owned)
}

/// Finds spellings such as 3百円 that combine two number systems.
fn mixed(s: &str) -> bool {
    let c: Vec<char> = s.chars().collect();
    c.windows(2).any(|w| w[0].is_ascii_digit() && "一二三四五六七八九十百千".contains(w[1]))
}

fn note(s: &str) -> &'static str {
    let all = |f: fn(char) -> bool| s.chars().all(f);
    if all(|c| matches!(c, 'ぁ'..='ゖ' | 'ー')) {
        "ひらがな"
    } else if all(|c| matches!(c, 'ァ'..='ヶ' | 'ー')) {
        "カタカナ"
    } else if all(|c| c.is_ascii()) {
        "英字"
    } else if !s.chars().any(|c| c.is_alphanumeric()) {
        "記号"
    } else {
        ""
    }
}

/// Value and character count of the kanji or ASCII number that starts `s`.
fn parse(s: &str) -> Option<(u64, usize)> {
    let digits: String = s.chars().take_while(char::is_ascii_digit).collect();
    if !digits.is_empty() {
        return Some((digits.parse().ok()?, digits.len()));
    }
    let (mut total, mut section, mut digit, mut n) = (0u64, 0u64, None::<u64>, 0);
    for c in s.chars() {
        if let Some(d) = "〇一二三四五六七八九".chars().position(|k| k == c) {
            // Positional notation such as 二〇二六.
            digit = Some(digit.unwrap_or(0).checked_mul(10)? + d as u64);
        } else if let Some(p) = "十百千".chars().position(|k| k == c) {
            section += digit.take().unwrap_or(1).checked_mul(10u64.pow(p as u32 + 1))?;
        } else if let Some(p) = "万億兆".chars().position(|k| k == c) {
            let v = section + digit.take().unwrap_or(0);
            if v == 0 {
                break;
            }
            total += v.checked_mul(10u64.pow(4 * (p as u32 + 1)))?;
            section = 0;
        } else {
            break;
        }
        n += 1;
    }
    (n > 0).then_some((total + section + digit.unwrap_or(0), n))
}

fn number(texts: &[String]) -> Vec<(String, &'static str)> {
    let mut out: Vec<(String, &'static str)> = vec![];
    for t in texts {
        let Some((v, n)) = parse(t) else { continue };
        let rest: String = t.chars().skip(n).collect();
        // Fixed expressions such as 一番 or 十分 are words, not quantities.
        if n == 1 && !rest.is_empty() && !t.starts_with(|c: char| c.is_ascii_digit()) && rest.chars().count() > 2 {
            continue;
        }
        out.push((format!("{v}{rest}"), "数字"));
        if v >= 1000 {
            let s = v.to_string();
            let mut grouped = String::new();
            for (i, c) in s.chars().enumerate() {
                if i > 0 && (s.len() - i) % 3 == 0 {
                    grouped.push(',');
                }
                grouped.push(c);
            }
            out.push((grouped + &rest, "桁区切り"));
        }
        out.push((kana::wide(&v.to_string()) + &rest, "全角数字"));
        break;
    }
    out
}

#[derive(Clone, Copy)]
struct Now {
    days: i64,
    hour: i64,
    minute: i64,
}

#[cfg(unix)]
fn today() -> Now {
    // SAFETY: `tm` is plain data that localtime_r fills in.
    let tm = unsafe {
        let t = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&t, &mut tm);
        tm
    };
    let days = days_from_civil(tm.tm_year as i64 + 1900, tm.tm_mon as i64 + 1, tm.tm_mday as i64);
    Now { days, hour: tm.tm_hour as i64, minute: tm.tm_min as i64 }
}

#[cfg(windows)]
fn today() -> Now {
    unsafe extern "system" {
        fn GetLocalTime(out: *mut [u16; 8]);
    }
    let mut t = [0u16; 8];
    // SAFETY: SYSTEMTIME is eight 16-bit fields.
    unsafe { GetLocalTime(&mut t) };
    let [year, month, _, day, hour, minute, ..] = t.map(i64::from);
    Now { days: days_from_civil(year, month, day), hour, minute }
}

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * ((m + 9) % 12) + 2) / 5 + d - 1;
    era * 146097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719468
}

fn civil(days: i64) -> (i64, i64, i64) {
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + (m <= 2) as i64, m, doy - (153 * mp + 2) / 5 + 1)
}

fn dates(reading: &str, now: Now) -> Vec<(String, &'static str)> {
    let shift = match reading {
        "きょう" | "ほんじつ" => 0,
        "あした" | "あす" => 1,
        "あさって" => 2,
        "きのう" => -1,
        "おととい" => -2,
        "いま" | "じこく" => {
            let (h, m) = (now.hour, now.minute);
            return vec![(format!("{h}:{m:02}"), "時刻"), (format!("{h}時{m}分"), "時刻")];
        }
        "ことし" => {
            let y = civil(now.days).0;
            return vec![(format!("{y}年"), "年"), (format!("令和{}年", y - 2018), "年")];
        }
        _ => return vec![],
    };
    let (y, m, d) = civil(now.days + shift);
    let week = "木金土日月火水".chars().nth((now.days + shift).rem_euclid(7) as usize).unwrap();
    vec![
        (format!("{m}月{d}日"), "日付"),
        (format!("{y}/{m:02}/{d:02}"), "日付"),
        (format!("{y}-{m:02}-{d:02}"), "日付"),
        (format!("{y}年{m}月{d}日({week})"), "日付"),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers() {
        assert_eq!(parse("三百点"), Some((300, 2)));
        assert_eq!(parse("一万二千"), Some((12000, 4)));
        assert_eq!(parse("二〇二六年"), Some((2026, 4)));
        assert_eq!(parse("1500円"), Some((1500, 4)));
        assert_eq!(parse("万歳"), None);
        let n = number(&["千五百円".into()]);
        assert_eq!(n[0].0, "1500円");
        assert_eq!(n[1].0, "1,500円");
        assert!(number(&["一生懸命".into()]).is_empty());
    }

    #[test]
    fn calendar() {
        let days = days_from_civil(2026, 12, 31);
        assert_eq!(civil(days), (2026, 12, 31));
        let d = dates("あした", Now { days, hour: 0, minute: 0 });
        assert_eq!(d[1].0, "2027/01/01");
        assert_eq!(d[3].0, "2027年1月1日(金)");
        assert!(dates("あい", Now { days, hour: 0, minute: 0 }).is_empty());
    }
}
