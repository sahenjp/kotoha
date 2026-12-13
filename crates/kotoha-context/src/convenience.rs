//! Date, time, UUID and inline arithmetic conversion candidates.

use std::fmt::Write;
use std::time::{SystemTime, UNIX_EPOCH};

use kotoha_core::DynamicEntry;
use rusqlite::Connection;

use crate::history::normalize_reading;

pub fn convenience_candidates(reading: &str) -> Vec<DynamicEntry> {
    let key = normalize_reading(reading).to_ascii_lowercase();
    let candidates = match key.as_str() {
        "uuid" => random_uuid().map(|uuid| vec![(uuid, 1200)]),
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
        | "たいむすたんぷ"
        | "unix" => {
            let epoch = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .ok()
                .and_then(|elapsed| i64::try_from(elapsed.as_secs()).ok());
            epoch.and_then(|epoch| date_candidates(&key, epoch))
        }
        _ => calculate(&key).map(|result| {
            if key.ends_with(['=', '＝']) {
                let equation = format!("{key}{result}");
                vec![(result, 1200), (equation, 1250)]
            } else {
                vec![(result, 1200)]
            }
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
pub(crate) fn is_generated_conversion(reading: &str, surface: &str) -> bool {
    let surface = surface.trim();
    match normalize_reading(reading).to_ascii_lowercase().as_str() {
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
        | "たいむすたんぷ"
        | "unix" => {
            surface.starts_with(|ch: char| ch.is_ascii_digit())
                || surface.starts_with("なう(")
                || surface.starts_with("令和")
        }
        "uuid" => {
            surface.len() == 36
                && surface
                    .bytes()
                    .enumerate()
                    .all(|(index, byte)| match index {
                        8 | 13 | 18 | 23 => byte == b'-',
                        _ => byte.is_ascii_hexdigit(),
                    })
        }
        key => {
            (surface.parse::<f64>().is_ok() && calculate(key).is_some())
                || (key.ends_with(['=', '＝'])
                    && surface
                        .strip_prefix(key)
                        .is_some_and(|suffix| calculate(key).as_deref() == Some(suffix)))
        }
    }
}

fn date_candidates(key: &str, epoch: i64) -> Option<Vec<(String, i16)>> {
    let (days, years) = match key {
        "おととい" => (-2, 0),
        "きのう" => (-1, 0),
        "あした" => (1, 0),
        "あさって" => (2, 0),
        "きょねん" => (0, -1),
        "らいねん" => (0, 1),
        _ => (0, 0),
    };
    let is_timestamp = matches!(key, "たいむすたんぷ" | "unix");
    let zone = if is_timestamp {
        "+9 hours"
    } else {
        "localtime"
    };
    let db = Connection::open_in_memory().ok()?;
    // SQLite's platform localtime shim gives the calendar day before applying
    // relative dates, so a daylight saving change can't shift the day.
    let local: String = db
        .query_row(
            "SELECT strftime('%Y %m %d %H %M %S %w', ?1, 'unixepoch', ?2, ?3)",
            (epoch, zone, format!("{days:+} days")),
            |row| row.get(0),
        )
        .ok()?;
    let mut fields = local.split_ascii_whitespace().map(str::parse::<i32>);
    let mut number = || fields.next()?.ok();
    let (year, month, day, hour, minute, second, weekday) = (
        number()? + years,
        number()?,
        number()?,
        number()?,
        number()?,
        number()?,
        number()?,
    );
    let weekday = ["日", "月", "火", "水", "木", "金", "土"].get(usize::try_from(weekday).ok()?)?;
    let era = match (year, month, day) {
        (2019, 5..=12, _) => Some("令和元年".to_owned()),
        (2020.., _, _) => Some(format!("令和{}年", year - 2018)),
        _ => None,
    };
    let slash_date = format!("{year:04}/{month:02}/{day:02}");
    let iso_date = format!("{year:04}-{month:02}-{day:02}");
    let clock = format!("{hour:02}:{minute:02}:{second:02}");
    let now = format!("なう({slash_date} {clock})");
    let jp_date = format!("{year}年{month}月{day}日");

    Some(match key {
        "なう" => vec![
            (now, 1200),
            (format!("{slash_date} {clock}"), 1400),
            (format!("{iso_date} {clock}"), 1600),
        ],
        "いま" => vec![
            (format!("{hour:02}:{minute:02}"), 7000),
            (clock, 7100),
            (now, 7200),
            (format!("{hour}時{minute}分"), 7300),
        ],
        "きょう" => {
            let mut candidates = vec![(slash_date, 7000), (format!("{jp_date}({weekday})"), 7100)];
            if let Some(era) = era {
                candidates.push((format!("{era}{month}月{day}日"), 7200));
            }
            candidates.push((iso_date, 7300));
            candidates
        }
        "あした" | "きのう" | "あさって" | "おととい" => vec![
            (slash_date, 7000),
            (format!("{month}月{day}日({weekday})"), 7100),
            (jp_date, 7200),
        ],
        "ことし" | "らいねん" | "きょねん" => {
            let mut candidates = vec![(format!("{year}年"), 7000)];
            if year == 2019 {
                candidates.push(("令和元年".to_owned(), 7100));
            } else if let Some(era) = era {
                candidates.push((era, 7100));
            }
            candidates
        }
        "たいむすたんぷ" | "unix" => vec![
            (format!("{iso_date}T{clock}+09:00"), 1200),
            (epoch.to_string(), 1400),
        ],
        _ => return None,
    })
}

fn random_uuid() -> Option<String> {
    let db = Connection::open_in_memory().ok()?;
    let bytes: Vec<u8> = db
        .query_row("SELECT randomblob(16)", [], |row| row.get(0))
        .ok()?;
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
        let uuid = convenience_candidates("UUID")[0].surface.clone();
        assert_eq!(uuid.len(), 36);
        assert_eq!(&uuid[14..15], "4");
        assert!("89ab".contains(&uuid[19..20]));
        assert_ne!(convenience_candidates("uuid")[0].surface, uuid);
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
}
