//! Productive readings that need not have a dictionary entry for each value.

#[derive(Clone, Copy)]
struct Part {
    value: u16,
    counter: &'static str,
    len: usize,
}

const DIGITS: [&str; 10] = ["〇", "一", "二", "三", "四", "五", "六", "七", "八", "九"];

fn digit(s: &str) -> Option<(u16, &str)> {
    let (word, value) = match s.chars().next()? {
        'い' => ("いち", 1),
        'に' => ("に", 2),
        'さ' => ("さん", 3),
        'よ' if s.starts_with("よねん") => ("よ", 4),
        'よ' => ("よん", 4),
        'ご' => ("ご", 5),
        'ろ' => ("ろく", 6),
        'な' => ("なな", 7),
        'は' => ("はち", 8),
        'き' => ("きゅう", 9),
        'し' if s.starts_with("しち") => ("しち", 7),
        'し' if s.starts_with("しがつ") => ("し", 4),
        'く' if s.starts_with("くがつ") || s.starts_with("くにち") => ("く", 9),
        _ => return None,
    };
    Some((value, s.strip_prefix(word)?))
}

// Descending powers prevent accepting sequences such as 二十三十.
fn number(mut s: &str) -> Option<(u16, &str)> {
    let mut total = 0;
    for (power, unit) in [(1000, "せん"), (100, "ひゃく"), (10, "じゅう")] {
        let (d, tail) = digit(s).unwrap_or((1, s));
        if let Some(rest) = tail.strip_prefix(unit) {
            total += d * power;
            s = rest;
        } else if let Some((_, value, rest)) = [
            (1000, 3000, s.strip_prefix("さんぜん")),
            (1000, 8000, s.strip_prefix("はっせん")),
            (100, 300, s.strip_prefix("さんびゃく")),
            (100, 600, s.strip_prefix("ろっぴゃく")),
            (100, 800, s.strip_prefix("はっぴゃく")),
        ]
        .into_iter()
        .find(|(p, _, r)| *p == power && r.is_some())
        {
            total += value;
            s = rest?;
        }
    }
    // In 三十日 the に belongs to the counter, not the ones place.
    if !s.starts_with("にち")
        && let Some((d, rest)) = digit(s)
    {
        total += d;
        s = rest;
    }
    (total > 0).then_some((total, s))
}

fn decimal(s: &str) -> Option<(u16, &str)> {
    let mut value = 0;
    let mut len = 0;
    for c in s.chars().take(5) {
        let d = match c {
            '0'..='9' => c as u16 - '0' as u16,
            '０'..='９' => c as u16 - '０' as u16,
            _ => break,
        };
        // Never strip significant leading zeroes or truncate a number.
        if (value == 0 && d == 0) || value >= 1000 {
            return None;
        }
        value = value * 10 + d;
        len += c.len_utf8();
    }
    (len > 0).then_some((value, &s[len..]))
}

fn part(s: &str) -> Option<Part> {
    let (value, tail) = if s.starts_with(is_digit) {
        decimal(s)?
    } else {
        number(s)?
    };
    let (unit, counter) = match tail.chars().next()? {
        '年' => ("年", "年"),
        '月' if value <= 12 => ("月", "月"),
        '日' if value <= 31 => ("日", "日"),
        '点' => ("点", "点"),
        'ね' => ("ねん", "年"),
        'が' if value <= 12 => ("がつ", "月"),
        'に' if value <= 31 => ("にち", "日"),
        'て' => ("てん", "点"),
        'ば' if tail.starts_with("ばんがい") => ("ばんがい", "番街"),
        'ば' => ("ばん", "番"),
        'じ' if tail.starts_with("じかん") => ("じかん", "時間"),
        'さ' => ("さい", "歳"),
        _ => return None,
    };
    Some(Part {
        value,
        counter,
        len: s.len() - tail.strip_prefix(unit)?.len(),
    })
}

fn day(s: &str) -> Option<Part> {
    let (word, value) = [
        ("ついたち", 1),
        ("ふつか", 2),
        ("みっか", 3),
        ("よっか", 4),
        ("いつか", 5),
        ("むいか", 6),
        ("なのか", 7),
        ("ようか", 8),
        ("ここのか", 9),
        ("とおか", 10),
        ("じゅうよっか", 14),
        ("はつか", 20),
        ("にじゅうよっか", 24),
    ]
    .into_iter()
    .find(|(word, _)| s.starts_with(word))?;
    Some(Part {
        value,
        counter: "日",
        len: word.len(),
    })
}

fn kanji(value: u16, year: bool, out: &mut String) {
    let positional = year && value >= 1000;
    for (power, unit) in [(1000, "千"), (100, "百"), (10, "十"), (1, "")] {
        let d = usize::from(value / power % 10);
        if positional || (d > 0 && (d != 1 || power == 1)) {
            out.push_str(DIGITS[d]);
        }
        if !positional && d > 0 {
            out.push_str(unit);
        }
    }
}

/// Keep a whole date in one style. Emitting independent width alternatives
/// for each component would consume the beam with mixed-width permutations.
pub(super) fn variants(s: &str, mut emit: impl FnMut(usize, String, i64)) {
    let Some(first) = part(s) else { return };
    let mut parts = [first; 3];
    let mut count = 1;
    let mut len = first.len;
    if first.counter == "年"
        && let Some(month) = part(&s[len..]).filter(|p| p.counter == "月")
    {
        parts[count] = month;
        count += 1;
        len += month.len;
    }
    if parts[count - 1].counter == "月"
        && let Some(day) = day(&s[len..]).or_else(|| part(&s[len..]).filter(|p| p.counter == "日"))
    {
        parts[count] = day;
        count += 1;
        len += day.len;
    }
    let mut ascii = String::new();
    let mut traditional = String::new();
    for p in &parts[..count] {
        ascii.push_str(&p.value.to_string());
        ascii.push_str(p.counter);
        kanji(p.value, p.counter == "年", &mut traditional);
        traditional.push_str(p.counter);
    }
    let cost = if count > 1 {
        3400
    } else if first.value >= 10 {
        2800
    } else {
        4500
    };
    let wide = crate::to_fullwidth(&ascii);
    let prefer_wide = s.starts_with(|c| matches!(c, '０'..='９'));
    emit(len, wide, cost + if prefer_wide { 0 } else { 3200 });
    emit(len, traditional, cost + 1600);
    emit(len, ascii, cost + if prefer_wide { 3200 } else { 0 });
}

pub(super) fn age(s: &str) -> bool {
    part(s).is_some_and(|p| p.counter == "歳" && p.value < 50)
}

pub(super) fn is_digit(c: char) -> bool {
    matches!(c,'0'..='9'|'０'..='９')
}
