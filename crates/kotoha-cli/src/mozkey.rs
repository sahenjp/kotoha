use std::borrow::Cow;
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use kotoha_context::{AppDomain, HistoryDb};
use serde::Serialize;

#[derive(Default, Serialize)]
pub struct ImportSummary {
    imported: usize,
    skipped: usize,
}

pub fn import(input: &Path, history_db: &Path) -> Result<ImportSummary, Box<dyn Error>> {
    let input = BufReader::new(File::open(input)?);
    let mut db = HistoryDb::open(history_db)?;
    let mut summary = ImportSummary::default();
    for line in input.lines() {
        let line = line?;
        if let Some((reading, surface)) = parse_row(&line) {
            // Mozkey logs supply no app domain or preceding text.
            db.record_commit(&reading, &surface, AppDomain::General, "", true)?;
            summary.imported += 1;
        } else {
            summary.skipped += 1;
        }
    }
    Ok(summary)
}

pub(crate) fn parse_row(line: &str) -> Option<(Cow<'_, str>, Cow<'_, str>)> {
    if line.trim().is_empty() || line.trim_start().starts_with('#') {
        return None;
    }
    let fields: Vec<_> = line.split('\t').collect();
    let (reading, surface) = match fields.as_slice() {
        ["v2", "accepted", reading, _, surface] | ["v2", "accepted", reading, _, surface, _] => {
            (*reading, *surface)
        }
        ["accepted", reading, _, surface]
        | ["accepted", reading, _, surface, _]
        | [reading, surface] => (*reading, *surface),
        _ => return None,
    };
    let reading = unescape(reading);
    let surface = unescape(surface);
    (!reading.trim().is_empty() && !surface.trim().is_empty()).then_some((reading, surface))
}

fn unescape(field: &str) -> Cow<'_, str> {
    if !field.contains('\\') {
        return Cow::Borrowed(field);
    }
    let mut text = String::with_capacity(field.len());
    let mut chars = field.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            let escape = match chars.peek() {
                Some('t') => '\t',
                Some('r') => '\r',
                Some('n') => '\n',
                Some('\\') => '\\',
                _ => {
                    text.push(ch);
                    continue;
                }
            };
            chars.next();
            text.push(escape);
        } else {
            text.push(ch);
        }
    }
    Cow::Owned(text)
}
