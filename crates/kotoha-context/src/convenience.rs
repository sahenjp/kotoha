//! Date, time, UUID, era, dice and inline arithmetic conversion candidates.

use std::fmt::Write;
use std::time::{SystemTime, UNIX_EPOCH};

use kotoha_core::DynamicEntry;
use rusqlite::Connection;

use crate::history::normalize_reading;

const WEEKDAYS: [&str; 7] = ["日", "月", "火", "水", "木", "金", "土"];
const FORTUNES: [&str; 7] = ["大吉", "中吉", "小吉", "吉", "末吉", "凶", "大凶"];

pub fn convenience_candidates(reading: &str) -> Vec<DynamicEntry> {
    let key = convenience_key(reading);
    let candidates = match key.as_str() {
        "uuid" => random_uuid().map(|uuid| vec![(uuid, 1200)]),
        "guid" => random_uuid().map(|uuid| {
            vec![
                (uuid.clone(), 1200),
                (uuid.to_ascii_uppercase(), 1300),
                (format!("{{{uuid}}}"), 1400),
            ]
        }),
        _ if is_static_datetime_key(&key) => {
            current_epoch().and_then(|epoch| date_candidates(&key, epoch))
        }
        _ => current_epoch()
            .and_then(|epoch| dynamic_candidates(&key, epoch))
            .or_else(|| {
                calculate(&key).map(|result| {
                    if key.ends_with(['=', '＝']) {
                        let equation = format!("{key}{result}");
                        vec![(result, 1200), (equation, 1250)]
                    } else {
                        vec![(result, 1200)]
                    }
                })
            }),
    };
    candidates
        .unwrap_or_default()
        .into_iter()
        .map(|(surface, cost)| DynamicEntry {
            reading: reading.to_owned(),
            surface,
            lid: 0,
            rid: 0,
            cost,
        })
        .collect()
}

pub(crate) fn is_legacy_datetime_reading(reading: &str) -> bool {
    matches!(
        normalize_reading(reading).as_str(),
        "いま" | "きょう" | "あした" | "きのう" | "ことし" | "らいねん" | "きょねん"
    )
}

/// Generated values should never turn into persistent history suggestions.
pub fn is_generated_conversion(reading: &str, surface: &str) -> bool {
    let key = convenience_key(reading);
    let surface = surface.trim();
    match key.as_str() {
        "なう"
        | "いま"
        | "きょう"
        | "あした"
        | "きのう"
        | "あさって"
        | "おととい"
        | "ことし"
        | "らいねん"
        | "きょねん"
        | "おととし"
        | "さらいねん"
        | "こんげつ"
        | "らいげつ"
        | "せんげつ"
        | "こんしゅう"
        | "らいしゅう"
        | "せんしゅう"
        | "たいむすたんぷ"
        | "unix"
        | "iso"
        | "epoch" => {
            surface.starts_with(|ch: char| ch.is_ascii_digit())
                || surface.starts_with("なう(")
                || starts_japanese_era(surface)
        }
        "ようび" | "きょうのようび" => WEEKDAYS.iter().any(|weekday| {
            surface == format!("{weekday}曜日")
                || surface == format!("({weekday})")
                || surface == *weekday
        }),
        "われき" => starts_japanese_era(surface),
        "せいれき" => {
            surface.starts_with(|ch: char| ch.is_ascii_digit())
                || surface
                    .strip_prefix("西暦")
                    .is_some_and(|rest| rest.starts_with(|ch: char| ch.is_ascii_digit()))
        }
        "おみくじ" => {
            FORTUNES.contains(&surface)
                || surface.starts_with("今日の運勢: ")
                || surface.starts_with("おみくじ(")
        }
        "uuid" | "guid" => is_uuid_surface(surface),
        _ => {
            if let Some((_, unit)) = parse_relative_key(&key) {
                return match unit {
                    RelativeUnit::DaysLater | RelativeUnit::DaysAgo => {
                        surface.contains('/')
                            || surface.contains('-')
                            || (surface.contains('(') && surface.contains('日'))
                            || (surface.contains('年')
                                && surface.contains('月')
                                && surface.contains('日'))
                    }
                    RelativeUnit::MinutesLater
                    | RelativeUnit::MinutesAgo
                    | RelativeUnit::HoursLater
                    | RelativeUnit::HoursAgo => surface.contains(':'),
                };
            }
            if is_era_conversion_key(&key) {
                let ascii_year_key = key.strip_suffix("ねん").is_some_and(|year| {
                    year.len() == 4 && year.bytes().all(|byte| byte.is_ascii_digit())
                });
                if ascii_year_key {
                    return starts_japanese_era(surface);
                }
                return (surface.ends_with('年')
                    && surface.starts_with(|ch: char| ch.is_ascii_digit()))
                    || (!surface.is_empty() && surface.bytes().all(|byte| byte.is_ascii_digit()));
            }
            if based_number_value(&key).is_some() {
                return !surface.is_empty() && surface.bytes().all(|byte| byte.is_ascii_digit());
            }
            if let Some((count, sides)) = parse_dice(&key) {
                if surface
                    .parse::<u64>()
                    .is_ok_and(|total| valid_dice_total(total, count, sides))
                {
                    return true;
                }
                if dice_detail_surface(surface, count, sides).is_some() {
                    return true;
                }
                return surface
                    .strip_prefix(&format!("{count}d{sides}: "))
                    .is_some_and(|detail| dice_detail_surface(detail, count, sides).is_some());
            }
            (surface.parse::<f64>().is_ok() && calculate(&key).is_some())
                || (key.ends_with(['=', '＝'])
                    && surface
                        .strip_prefix(&key)
                        .is_some_and(|suffix| calculate(&key).as_deref() == Some(suffix)))
        }
    }
}

fn convenience_key(reading: &str) -> String {
    normalize_reading(reading)
        .chars()
        .map(|ch| match ch {
            '\u{ff01}'..='\u{ff5e}' => char::from_u32(u32::from(ch) - 0xfee0).unwrap_or(ch),
            ch => ch,
        })
        .collect::<String>()
        .to_lowercase()
}

fn current_epoch() -> Option<i64> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|elapsed| i64::try_from(elapsed.as_secs()).ok())
}

fn is_static_datetime_key(key: &str) -> bool {
    matches!(
        key,
        "なう"
            | "いま"
            | "きょう"
            | "あした"
            | "きのう"
            | "あさって"
            | "おととい"
            | "ことし"
            | "らいねん"
            | "きょねん"
            | "おととし"
            | "さらいねん"
            | "こんげつ"
            | "らいげつ"
            | "せんげつ"
            | "こんしゅう"
            | "らいしゅう"
            | "せんしゅう"
            | "ようび"
            | "きょうのようび"
            | "われき"
            | "せいれき"
            | "おみくじ"
            | "たいむすたんぷ"
            | "unix"
            | "iso"
            | "epoch"
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LocalDateTime {
    year: i32,
    month: i32,
    day: i32,
    hour: i32,
    minute: i32,
    second: i32,
}

impl LocalDateTime {
    fn shifted_days(self, days: i64) -> Self {
        let serial = days_from_civil(self.year, self.month, self.day) + days;
        let (year, month, day) = civil_from_days(serial);
        Self {
            year,
            month,
            day,
            ..self
        }
    }

    fn shifted_years(self, years: i32) -> Self {
        let year = self.year + years;
        let day = self.day.min(days_in_month(year, self.month));
        Self { year, day, ..self }
    }

    fn weekday_index(&self) -> usize {
        ((days_from_civil(self.year, self.month, self.day) + 4).rem_euclid(7)) as usize
    }

    fn weekday(&self) -> &'static str {
        WEEKDAYS[self.weekday_index()]
    }

    fn slash_date(&self) -> String {
        slash_date(self.year, self.month, self.day)
    }

    fn iso_date(&self) -> String {
        iso_date(self.year, self.month, self.day)
    }

    fn jp_date(&self) -> String {
        jp_date(self.year, self.month, self.day)
    }

    fn clock(&self) -> String {
        format!("{:02}:{:02}:{:02}", self.hour, self.minute, self.second)
    }

    fn short_clock(&self) -> String {
        format!("{:02}:{:02}", self.hour, self.minute)
    }
}

fn local_datetime(epoch: i64, fixed_jst: bool) -> Option<LocalDateTime> {
    let zone = if fixed_jst { "+9 hours" } else { "localtime" };
    let db = Connection::open_in_memory().ok()?;
    // SQLite's platform localtime shim supplies the local calendar fields. All
    // further arithmetic uses proleptic calendar math so relative dates do not
    // depend on daylight-saving transitions.
    let local: String = db
        .query_row(
            "SELECT strftime('%Y %m %d %H %M %S', ?1, 'unixepoch', ?2)",
            (epoch, zone),
            |row| row.get(0),
        )
        .ok()?;
    let mut fields = local.split_ascii_whitespace();
    let mut number = || fields.next()?.parse::<i32>().ok();
    Some(LocalDateTime {
        year: number()?,
        month: number()?,
        day: number()?,
        hour: number()?,
        minute: number()?,
        second: number()?,
    })
}

fn days_from_civil(year: i32, month: i32, day: i32) -> i64 {
    let adjusted_year = i64::from(if month <= 2 { year - 1 } else { year });
    let era = adjusted_year.div_euclid(400);
    let year_of_era = adjusted_year.rem_euclid(400);
    let month_prime = (i64::from(month) + 9).rem_euclid(12);
    let day_of_year = (153 * month_prime + 2) / 5 + i64::from(day) - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

fn civil_from_days(serial: i64) -> (i32, i32, i32) {
    let serial = serial + 719_468;
    let era = serial.div_euclid(146_097);
    let day_of_era = serial.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let mut year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_prime + 2) / 5 + 1;
    let month = month_prime + if month_prime < 10 { 3 } else { -9 };
    if month <= 2 {
        year += 1;
    }
    (year as i32, month as i32, day as i32)
}

fn leap_year(year: i32) -> bool {
    year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
}

fn days_in_month(year: i32, month: i32) -> i32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap_year(year) => 29,
        2 => 28,
        _ => 0,
    }
}

fn add_months(year: i32, month: i32, delta: i32) -> (i32, i32) {
    let zero_based = i64::from(year) * 12 + i64::from(month - 1) + i64::from(delta);
    (
        zero_based.div_euclid(12) as i32,
        zero_based.rem_euclid(12) as i32 + 1,
    )
}

fn era_number(name: &str, start_year: i32, year: i32) -> String {
    let number = year - start_year + 1;
    if number == 1 {
        format!("{name}元年")
    } else {
        format!("{name}{number}年")
    }
}

fn japanese_era_year(year: i32) -> Option<String> {
    if year >= 2019 {
        Some(era_number("令和", 2019, year))
    } else if year >= 1989 {
        Some(era_number("平成", 1989, year))
    } else if year >= 1926 {
        Some(era_number("昭和", 1926, year))
    } else {
        None
    }
}

fn japanese_era_date(year: i32, month: i32, day: i32) -> Option<String> {
    let date = (year, month, day);
    if date >= (2019, 5, 1) {
        Some(era_number("令和", 2019, year))
    } else if date >= (1989, 1, 8) {
        Some(era_number("平成", 1989, year))
    } else if date >= (1926, 12, 25) {
        Some(era_number("昭和", 1926, year))
    } else {
        None
    }
}

fn starts_japanese_era(surface: &str) -> bool {
    surface.starts_with("令和") || surface.starts_with("平成") || surface.starts_with("昭和")
}

fn slash_date(year: i32, month: i32, day: i32) -> String {
    format!("{year:04}/{month:02}/{day:02}")
}

fn iso_date(year: i32, month: i32, day: i32) -> String {
    format!("{year:04}-{month:02}-{day:02}")
}

fn jp_date(year: i32, month: i32, day: i32) -> String {
    format!("{year}年{month}月{day}日")
}

fn date_candidates(key: &str, epoch: i64) -> Option<Vec<(String, i16)>> {
    let fixed_jst = matches!(key, "たいむすたんぷ" | "unix" | "iso" | "epoch");
    let now = local_datetime(epoch, fixed_jst)?;
    let era = japanese_era_date(now.year, now.month, now.day);
    let slash_date = now.slash_date();
    let iso_date = now.iso_date();
    let clock = now.clock();
    let now_label = format!("なう({slash_date} {clock})");
    let jp_date = now.jp_date();
    let weekday = now.weekday();

    Some(match key {
        "なう" => vec![
            (now_label, 1200),
            (format!("{slash_date} {clock}"), 1400),
            (format!("{iso_date} {clock}"), 1600),
        ],
        "いま" => vec![
            (now.short_clock(), 7000),
            (clock, 7100),
            (now_label, 7200),
            (format!("{}時{}分", now.hour, now.minute), 7300),
        ],
        "きょう" => {
            let mut candidates = vec![(slash_date, 7000), (format!("{jp_date}({weekday})"), 7100)];
            if let Some(era) = era {
                candidates.push((format!("{era}{}月{}日", now.month, now.day), 7200));
            }
            candidates.push((iso_date, 7300));
            candidates
        }
        "あした" | "きのう" | "あさって" | "おととい" => {
            let days = match key {
                "おととい" => -2,
                "きのう" => -1,
                "あした" => 1,
                "あさって" => 2,
                _ => 0,
            };
            date_entries(now.shifted_days(days), 7000)
        }
        "ことし" | "らいねん" | "きょねん" | "おととし" | "さらいねん" => {
            let years = match key {
                "おととし" => -2,
                "きょねん" => -1,
                "らいねん" => 1,
                "さらいねん" => 2,
                _ => 0,
            };
            let date = now.shifted_years(years);
            year_entries(date.year, 7000)
        }
        "こんげつ" | "らいげつ" | "せんげつ" => {
            let months = match key {
                "せんげつ" => -1,
                "らいげつ" => 1,
                _ => 0,
            };
            let (year, month) = add_months(now.year, now.month, months);
            month_entries(year, month)
        }
        "こんしゅう" | "らいしゅう" | "せんしゅう" => {
            let weeks = match key {
                "せんしゅう" => -1,
                "らいしゅう" => 1,
                _ => 0,
            };
            week_entries(now, weeks)
        }
        "ようび" | "きょうのようび" => vec![
            (format!("{weekday}曜日"), 7000),
            (format!("({weekday})"), 7100),
            (weekday.to_owned(), 7200),
        ],
        "われき" => {
            let era = japanese_era_year(now.year)?;
            vec![
                (era.clone(), 7000),
                (format!("{era}（{}年）", now.year), 7100),
            ]
        }
        "せいれき" => vec![
            (format!("{}年", now.year), 7000),
            (now.year.to_string(), 7100),
            (format!("西暦{}年", now.year), 7200),
        ],
        "おみくじ" => fortune_entries(now),
        "iso" => vec![
            (format!("{iso_date}T{clock}+09:00"), 1200),
            (iso_date, 1400),
        ],
        "epoch" => vec![
            (epoch.to_string(), 1200),
            (epoch.saturating_mul(1000).to_string(), 1400),
        ],
        "たいむすたんぷ" | "unix" => vec![
            (format!("{iso_date}T{clock}+09:00"), 1200),
            (epoch.to_string(), 1400),
        ],
        _ => return None,
    })
}

fn year_entries(year: i32, base_cost: i16) -> Vec<(String, i16)> {
    let mut candidates = vec![(format!("{year}年"), base_cost)];
    if let Some(era) = japanese_era_year(year) {
        candidates.push((era, base_cost + 100));
    }
    candidates
}

fn date_entries(date: LocalDateTime, base_cost: i16) -> Vec<(String, i16)> {
    vec![
        (date.slash_date(), base_cost),
        (
            format!("{}月{}日({})", date.month, date.day, date.weekday()),
            base_cost + 100,
        ),
        (date.jp_date(), base_cost + 200),
        (date.iso_date(), base_cost + 300),
    ]
}

fn month_entries(year: i32, month: i32) -> Vec<(String, i16)> {
    let mut candidates = vec![
        (format!("{year}年{month}月"), 7000),
        (format!("{year:04}/{month:02}"), 7100),
    ];
    if let Some(era) = japanese_era_year(year) {
        candidates.push((format!("{era}{month}月"), 7200));
    }
    candidates.push((format!("{year:04}-{month:02}"), 7300));
    candidates
}

fn week_entries(now: LocalDateTime, week_offset: i64) -> Vec<(String, i16)> {
    let serial = days_from_civil(now.year, now.month, now.day);
    let monday_index = (now.weekday_index() + 6) % 7;
    let start_serial = serial - monday_index as i64 + week_offset * 7;
    let end_serial = start_serial + 6;
    let (start_year, start_month, start_day) = civil_from_days(start_serial);
    let (end_year, end_month, end_day) = civil_from_days(end_serial);
    let start = LocalDateTime {
        year: start_year,
        month: start_month,
        day: start_day,
        ..now
    };
    let end = LocalDateTime {
        year: end_year,
        month: end_month,
        day: end_day,
        ..now
    };
    vec![
        (
            format!(
                "{}月{}日({})〜{}月{}日({})",
                start.month,
                start.day,
                start.weekday(),
                end.month,
                end.day,
                end.weekday()
            ),
            7000,
        ),
        (
            format!(
                "{}({})〜{}({})",
                jp_date(start.year, start.month, start.day),
                start.weekday(),
                jp_date(end.year, end.month, end.day),
                end.weekday()
            ),
            7100,
        ),
        (
            format!(
                "{}-{}",
                slash_date(start.year, start.month, start.day),
                slash_date(end.year, end.month, end.day)
            ),
            7200,
        ),
    ]
}

fn fortune_entries(now: LocalDateTime) -> Vec<(String, i16)> {
    let date = now.iso_date();
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in date.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let fortune = FORTUNES[(hash as usize) % FORTUNES.len()];
    vec![
        (fortune.to_owned(), 1200),
        (format!("今日の運勢: {fortune}"), 1300),
        (format!("おみくじ({date}): {fortune}"), 1400),
    ]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RelativeUnit {
    DaysLater,
    DaysAgo,
    MinutesLater,
    MinutesAgo,
    HoursLater,
    HoursAgo,
}

fn parse_relative_key(key: &str) -> Option<(u64, RelativeUnit)> {
    for (suffix, unit) in [
        ("にちご", RelativeUnit::DaysLater),
        ("にちまえ", RelativeUnit::DaysAgo),
        ("ふんご", RelativeUnit::MinutesLater),
        ("ぷんご", RelativeUnit::MinutesLater),
        ("ふんまえ", RelativeUnit::MinutesAgo),
        ("ぷんまえ", RelativeUnit::MinutesAgo),
        ("じかんご", RelativeUnit::HoursLater),
        ("じかんまえ", RelativeUnit::HoursAgo),
    ] {
        if let Some(number) = key.strip_suffix(suffix) {
            let value = parse_ascii_u64(number)?;
            return (value <= 100_000).then_some((value, unit));
        }
    }
    None
}

fn parse_ascii_u64(text: &str) -> Option<u64> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

fn dynamic_candidates(key: &str, epoch: i64) -> Option<Vec<(String, i16)>> {
    if let Some((value, unit)) = parse_relative_key(key) {
        let shifted = match unit {
            RelativeUnit::DaysLater => local_datetime(epoch, false)?.shifted_days(value as i64),
            RelativeUnit::DaysAgo => local_datetime(epoch, false)?.shifted_days(-(value as i64)),
            RelativeUnit::MinutesLater => {
                let delta = i64::try_from(value).ok()?.checked_mul(60)?;
                local_datetime(epoch.checked_add(delta)?, false)?
            }
            RelativeUnit::MinutesAgo => {
                let delta = i64::try_from(value).ok()?.checked_mul(60)?;
                local_datetime(epoch.checked_sub(delta)?, false)?
            }
            RelativeUnit::HoursLater => {
                let delta = i64::try_from(value).ok()?.checked_mul(3600)?;
                local_datetime(epoch.checked_add(delta)?, false)?
            }
            RelativeUnit::HoursAgo => {
                let delta = i64::try_from(value).ok()?.checked_mul(3600)?;
                local_datetime(epoch.checked_sub(delta)?, false)?
            }
        };
        return Some(match unit {
            RelativeUnit::DaysLater | RelativeUnit::DaysAgo => date_entries(shifted, 1200),
            RelativeUnit::MinutesLater
            | RelativeUnit::MinutesAgo
            | RelativeUnit::HoursLater
            | RelativeUnit::HoursAgo => vec![
                (shifted.short_clock(), 1200),
                (shifted.clock(), 1300),
                (
                    format!(
                        "{}月{}日({}) {}",
                        shifted.month,
                        shifted.day,
                        shifted.weekday(),
                        shifted.short_clock()
                    ),
                    1400,
                ),
                (
                    format!("{} {}", shifted.slash_date(), shifted.short_clock()),
                    1500,
                ),
            ],
        });
    }
    if let Some(candidates) = era_conversion_candidates(key) {
        return Some(candidates);
    }
    if let Some(value) = based_number_value(key) {
        return Some(vec![(value.to_string(), 7000)]);
    }
    if let Some((count, sides)) = parse_dice(key) {
        return dice_candidates(count, sides);
    }
    None
}

fn era_conversion_candidates(key: &str) -> Option<Vec<(String, i16)>> {
    if let Some(year_text) = key.strip_suffix("ねん") {
        if year_text.len() == 4 && year_text.bytes().all(|byte| byte.is_ascii_digit()) {
            let year: i32 = year_text.parse().ok()?;
            let era = japanese_era_year(year)?;
            return Some(vec![(era, 1200)]);
        }
        for (prefix, start_year, end_year) in [
            ("れいわ", 2019, None),
            ("へいせい", 1989, Some(2019)),
            ("しょうわ", 1926, Some(1989)),
        ] {
            let Some(number_text) = year_text.strip_prefix(prefix) else {
                continue;
            };
            if number_text == "がん" {
                return Some(vec![
                    (format!("{start_year}年"), 1200),
                    (start_year.to_string(), 1300),
                ]);
            }
            let number: i32 = parse_ascii_u64(number_text)?.try_into().ok()?;
            if number == 0 || number > 100 {
                return None;
            }
            let year = start_year + number - 1;
            if end_year.is_some_and(|end| year > end) {
                return None;
            }
            return Some(vec![(format!("{year}年"), 1200), (year.to_string(), 1300)]);
        }
    }
    None
}

fn is_era_conversion_key(key: &str) -> bool {
    era_conversion_candidates(key).is_some()
}

fn based_number_value(key: &str) -> Option<u64> {
    if let Some(hex) = key.strip_prefix("0x") {
        if hex.is_empty() || hex.len() > 16 || !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return None;
        }
        return u64::from_str_radix(hex, 16).ok();
    }
    if let Some(binary) = key.strip_prefix("0b") {
        if binary.is_empty()
            || binary.len() > 64
            || !binary.bytes().all(|byte| matches!(byte, b'0' | b'1'))
        {
            return None;
        }
        return u64::from_str_radix(binary, 2).ok();
    }
    None
}

fn parse_dice(key: &str) -> Option<(u64, u64)> {
    let (count, sides) = key.split_once('d')?;
    let count = parse_ascii_u64(count)?;
    let sides = parse_ascii_u64(sides)?;
    ((1..=20).contains(&count) && (2..=1000).contains(&sides)).then_some((count, sides))
}

fn dice_candidates(count: u64, sides: u64) -> Option<Vec<(String, i16)>> {
    let rolls = random_u64s(usize::try_from(count).ok()?)?
        .into_iter()
        .map(|value| value % sides + 1)
        .collect::<Vec<_>>();
    let total: u64 = rolls.iter().sum();
    let detail = if rolls.len() == 1 {
        total.to_string()
    } else {
        format!(
            "{}={total}",
            rolls
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join("+")
        )
    };
    let mut candidates = vec![(total.to_string(), 1200)];
    if detail != candidates[0].0 {
        candidates.push((detail.clone(), 1300));
    }
    candidates.push((format!("{count}d{sides}: {detail}"), 1400));
    Some(candidates)
}

fn valid_dice_total(total: u64, count: u64, sides: u64) -> bool {
    (count..=count * sides).contains(&total)
}

fn dice_detail_surface(surface: &str, count: u64, sides: u64) -> Option<u64> {
    if count == 1 {
        let total = surface.parse().ok()?;
        return valid_dice_total(total, count, sides).then_some(total);
    }
    let (dice, total) = surface.split_once('=')?;
    let mut pieces = 0_u64;
    let mut sum = 0_u64;
    for piece in dice.split('+') {
        pieces += 1;
        let roll: u64 = piece.parse().ok()?;
        if !(1..=sides).contains(&roll) {
            return None;
        }
        sum = sum.checked_add(roll)?;
    }
    (pieces == count && total.parse::<u64>().ok()? == sum).then_some(sum)
}

fn is_uuid_surface(surface: &str) -> bool {
    let surface = surface
        .strip_prefix('{')
        .and_then(|rest| rest.strip_suffix('}'))
        .unwrap_or(surface);
    surface.len() == 36
        && surface
            .bytes()
            .enumerate()
            .all(|(index, byte)| match index {
                8 | 13 | 18 | 23 => byte == b'-',
                _ => byte.is_ascii_hexdigit(),
            })
}

fn random_bytes(length: usize) -> Option<Vec<u8>> {
    let db = Connection::open_in_memory().ok()?;
    db.query_row("SELECT randomblob(?1)", [length], |row| row.get(0))
        .ok()
}

fn random_u64s(count: usize) -> Option<Vec<u64>> {
    let bytes = random_bytes(count.checked_mul(8)?)?;
    (bytes.len() == count * 8).then(|| {
        bytes
            .chunks_exact(8)
            .map(|chunk| u64::from_le_bytes(chunk.try_into().expect("eight bytes")))
            .collect()
    })
}

fn random_uuid() -> Option<String> {
    let bytes = random_bytes(16)?;
    let mut bytes: [u8; 16] = bytes.try_into().ok()?;
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let mut uuid = String::with_capacity(36);
    for (index, byte) in bytes.iter().enumerate() {
        if matches!(index, 4 | 6 | 8 | 10) {
            uuid.push('-');
        }
        write!(uuid, "{byte:02x}").ok()?;
    }
    Some(uuid)
}

fn calculate(input: &str) -> Option<String> {
    if input.len() > 1024 {
        return None;
    }
    let normalized: String = input
        .chars()
        .map(|ch| match ch {
            '０'..='９' | '（' | '）' | '＝' | '＋' | '－' | '＊' | '／' | '．' | '＾' => {
                char::from_u32(u32::from(ch) - 0xfee0).unwrap_or(ch)
            }
            '×' => '*',
            '÷' => '/',
            '−' => '-',
            ch if ch.is_whitespace() => ' ',
            ch => ch,
        })
        .collect();
    let normalized = normalized.trim();
    let expression = normalized
        .strip_prefix('=')
        .or_else(|| normalized.strip_suffix('='))?;
    let mut parser = Parser(expression.as_bytes());
    let result = parser.expression(0, 0)?;
    if parser.peek().is_some() {
        return None;
    }
    if result == 0.0 {
        return Some("0".to_owned());
    }
    if result.fract() == 0.0 {
        return Some(result.to_string());
    }
    // Keep common decimal arithmetic readable despite binary rounding noise.
    Some(format!("{result:.14e}").parse::<f64>().ok()?.to_string())
}

struct Parser<'a>(&'a [u8]);

impl Parser<'_> {
    fn peek(&mut self) -> Option<u8> {
        while let [b' ', rest @ ..] = self.0 {
            self.0 = rest;
        }
        self.0.first().copied()
    }

    fn expression(&mut self, min_binding: u8, depth: usize) -> Option<f64> {
        if depth > 64 {
            return None;
        }
        let mut left = match self.peek()? {
            sign @ (b'+' | b'-') => {
                self.0 = &self.0[1..];
                let value = self.expression(5, depth + 1)?;
                if sign == b'-' { -value } else { value }
            }
            b'(' => {
                self.0 = &self.0[1..];
                let value = self.expression(0, depth + 1)?;
                if self.peek()? != b')' {
                    return None;
                }
                self.0 = &self.0[1..];
                value
            }
            _ => self.number()?,
        };
        while let Some(operator) = self.peek() {
            let (left_binding, right_binding) = match operator {
                b'+' | b'-' => (1, 2),
                b'*' | b'/' => (3, 4),
                b'^' => (6, 6),
                _ => break,
            };
            if left_binding < min_binding {
                break;
            }
            self.0 = &self.0[1..];
            let right = self.expression(right_binding, depth + 1)?;
            left = match operator {
                b'+' => left + right,
                b'-' => left - right,
                b'*' => left * right,
                b'/' if right != 0.0 => left / right,
                b'^' => left.powf(right),
                _ => return None,
            };
            if !left.is_finite() {
                return None;
            }
        }
        Some(left)
    }

    fn number(&mut self) -> Option<f64> {
        let length = self
            .0
            .iter()
            .take_while(|byte| byte.is_ascii_digit() || **byte == b'.')
            .count();
        let (number, rest) = self.0.split_at(length);
        self.0 = rest;
        let number = std::str::from_utf8(number).ok()?.parse::<f64>().ok()?;
        number.is_finite().then_some(number)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trailing_equals_offers_result_and_equation_without_learning_either() {
        let entries = convenience_candidates("1+2=");
        assert_eq!(entries.len(), 2);
        assert_eq!((entries[0].surface.as_str(), entries[0].cost), ("3", 1200));
        assert_eq!(
            (entries[1].surface.as_str(), entries[1].cost),
            ("1+2=3", 1250)
        );
        for entry in entries {
            assert!(is_generated_conversion(&entry.reading, &entry.surface));
        }
        assert!(!is_generated_conversion("1+2=", "1+2=4"));
        assert_eq!(convenience_candidates("=1+2").len(), 1);
    }

    #[test]
    fn calculator_handles_precedence_unicode_and_invalid_input() {
        for (input, expected) in [
            ("=12*34", "408"),
            ("=(10+5)/3", "5"),
            ("12+34=", "46"),
            ("2^10=", "1024"),
            ("=-2^2", "-4"),
            ("=2^3^2", "512"),
            ("＝（１０＋５）÷３", "5"),
            ("=0.1+0.2", "0.3"),
        ] {
            assert_eq!(convenience_candidates(input)[0].surface, expected);
        }
        for invalid in [
            "=3/0", "=1+", "=(2", "=1 2", "=2..3", "=2^1024", "==", "1+1",
        ] {
            assert!(convenience_candidates(invalid).is_empty(), "{invalid}");
        }
        assert!(calculate(&format!("={}1{}", "(".repeat(66), ")".repeat(66))).is_none());
    }

    #[test]
    fn timestamps_use_japan_time_and_uuid_has_v4_bits() {
        let timestamp = date_candidates("unix", 0).unwrap();
        assert_eq!(timestamp[0].0, "1970-01-01T09:00:00+09:00");
        assert_eq!(timestamp[1].0, "0");
        let iso = date_candidates("iso", 0).unwrap();
        assert_eq!(iso[0].0, "1970-01-01T09:00:00+09:00");
        let epoch = date_candidates("epoch", 1_234).unwrap();
        assert_eq!(epoch[0].0, "1234");
        assert_eq!(epoch[1].0, "1234000");
        let uuid = convenience_candidates("UUID")[0].surface.clone();
        assert_eq!(uuid.len(), 36);
        assert_eq!(&uuid[14..15], "4");
        assert!("89ab".contains(&uuid[19..20]));
        assert_ne!(convenience_candidates("uuid")[0].surface, uuid);
        assert!(is_generated_conversion(
            "guid",
            &convenience_candidates("guid")[0].surface
        ));
    }

    #[test]
    fn local_date_formats_and_relative_days_are_consistent() {
        let epoch = 1_797_000_000;
        let now = date_candidates("なう", epoch).unwrap();
        let today = date_candidates("きょう", epoch).unwrap();
        let tomorrow = date_candidates("あした", epoch).unwrap();
        assert_eq!(now[0].1, 1200);
        assert!(now[0].0.starts_with(&format!("なう({} ", today[0].0)));
        assert!(today[2].0.starts_with("令和"));
        assert_ne!(today[0].0, tomorrow[0].0);
    }

    #[test]
    fn calendar_keys_offer_months_weeks_weekdays_and_eras() {
        let epoch = 1_797_000_000;
        for key in ["こんげつ", "らいげつ", "せんげつ"] {
            let rows = date_candidates(key, epoch).unwrap();
            assert!(rows[0].0.ends_with('月'), "{key}: {rows:?}");
            assert!(rows.iter().any(|row| row.0.starts_with("令和")));
        }
        assert_eq!(date_candidates("おととし", epoch).unwrap()[0].1, 7000);
        assert!(
            date_candidates("さらいねん", epoch).unwrap()[0]
                .0
                .ends_with('年')
        );
        for key in ["こんしゅう", "らいしゅう", "せんしゅう"] {
            assert!(date_candidates(key, epoch).unwrap()[0].0.contains('〜'));
        }
        assert!(
            date_candidates("ようび", epoch).unwrap()[0]
                .0
                .ends_with("曜日")
        );
        assert!(
            date_candidates("われき", epoch).unwrap()[0]
                .0
                .starts_with("令和")
        );
        assert!(
            date_candidates("せいれき", epoch).unwrap()[0]
                .0
                .ends_with('年')
        );
    }

    #[test]
    fn dynamic_relative_datetime_keys_use_ascii_or_fullwidth_digits() {
        let epoch = 1_797_000_000;
        let later = dynamic_candidates("3にちご", epoch).unwrap();
        let before = dynamic_candidates(&convenience_key("３にちまえ"), epoch).unwrap();
        assert_ne!(later[0].0, before[0].0);
        assert!(later[0].0.starts_with('2'));
        let minutes = dynamic_candidates(&convenience_key("３０ふんご"), epoch).unwrap();
        assert!(minutes[0].0.len() == 5 && minutes[0].0.contains(':'));
        let hours = dynamic_candidates("2じかんご", epoch).unwrap();
        assert!(hours[0].0.len() == 5 && hours[0].0.contains(':'));
        for entry in convenience_candidates("３にちご") {
            assert!(is_generated_conversion(&entry.reading, &entry.surface));
        }
    }

    #[test]
    fn era_conversion_handles_seireki_reiwa_heisei_and_showa() {
        assert_eq!(
            era_conversion_candidates("2026ねん").unwrap()[0].0,
            "令和8年"
        );
        assert_eq!(
            era_conversion_candidates("2019ねん").unwrap()[0].0,
            "令和元年"
        );
        assert_eq!(
            era_conversion_candidates("れいわ8ねん").unwrap()[0].0,
            "2026年"
        );
        assert_eq!(
            era_conversion_candidates("へいせい31ねん").unwrap()[0].0,
            "2019年"
        );
        assert_eq!(
            era_conversion_candidates("しょうわ64ねん").unwrap()[0].0,
            "1989年"
        );
        assert!(era_conversion_candidates("へいせい32ねん").is_none());
        assert!(era_conversion_candidates("２０２６ねん").is_none());
        for entry in convenience_candidates("2026ねん") {
            assert!(is_generated_conversion(&entry.reading, &entry.surface));
        }
    }

    #[test]
    fn fullwidth_era_conversion_is_normalized() {
        let entries = convenience_candidates("２０２６ねん");
        assert_eq!(entries[0].surface, "令和8年");
    }

    #[test]
    fn hex_binary_dice_and_omikuji_are_generated_but_not_learned() {
        assert_eq!(convenience_candidates("0xff")[0].surface, "255");
        assert_eq!(convenience_candidates("０ｘ１０")[0].surface, "16");
        assert_eq!(convenience_candidates("0b1010")[0].surface, "10");
        assert!(is_generated_conversion("0xff", "255"));

        let dice = convenience_candidates("2d6");
        assert_eq!(dice.len(), 3);
        let total: u64 = dice[0].surface.parse().unwrap();
        assert!((2..=12).contains(&total));
        for entry in dice {
            assert!(is_generated_conversion(&entry.reading, &entry.surface));
        }
        assert!(!is_generated_conversion("2d6", "1"));
        assert!(!is_generated_conversion("2d6", "13"));
        assert!(!is_generated_conversion("2d6", "0+2=2"));
        assert!(!is_generated_conversion("2d6", "7+6=13"));
        assert!(is_generated_conversion("2d6", "6+6=12"));
        assert!(is_generated_conversion("2d6", "2d6: 6+6=12"));
        assert!(!is_generated_conversion("2d6", "2d6: 7+6=13"));

        let first = convenience_candidates("おみくじ")[0].surface.clone();
        assert_eq!(first, convenience_candidates("おみくじ")[0].surface);
        assert!(FORTUNES.contains(&first.as_str()));
        assert!(is_generated_conversion("おみくじ", &first));
        assert!(!is_generated_conversion("おみくじ", "御籤"));
    }

    #[test]
    fn generated_detection_preserves_normal_words_for_shared_readings() {
        assert!(!is_generated_conversion("こんげつ", "今月"));
        assert!(!is_generated_conversion("せいれき", "西暦"));
        assert!(!is_generated_conversion("ようび", "曜日"));
        assert!(!is_generated_conversion("きょう", "今日"));
        assert!(!is_generated_conversion("3にちご", "3日後"));
        assert!(!is_generated_conversion("3にちまえ", "3日前"));
        assert!(!is_generated_conversion("1じかんご", "1時間後"));
        assert!(!is_generated_conversion("10ふんご", "10分後"));
        assert!(!is_generated_conversion("10ぷんご", "10分後"));
        assert!(!is_generated_conversion("2026ねん", "2026年"));
        assert!(is_generated_conversion("2026ねん", "令和8年"));
        assert!(is_generated_conversion("れいわ8ねん", "2026年"));
        assert!(!convenience_candidates("10ぷんご").is_empty());
        assert!(!convenience_candidates("10ぷんまえ").is_empty());
    }

    #[test]
    fn civil_date_math_round_trips_and_weekdays_match_known_dates() {
        for (year, month, day, weekday) in [
            (1970, 1, 1, "木"),
            (2026, 12, 11, "金"),
            (2024, 2, 29, "木"),
        ] {
            let serial = days_from_civil(year, month, day);
            assert_eq!(civil_from_days(serial), (year, month, day));
            let date = LocalDateTime {
                year,
                month,
                day,
                hour: 0,
                minute: 0,
                second: 0,
            };
            assert_eq!(date.weekday(), weekday);
        }
    }
}
