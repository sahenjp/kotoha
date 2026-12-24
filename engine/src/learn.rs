//! Personal memory: explicit word choices and committed phrases.
//!
//! Only a choice the user made by hand changes conversion. It applies in full
//! when the same input or context returns. Carrying one choice into unrelated
//! sentences lowered accuracy on real history, so that takes repeated agreement.

use crate::lattice::Hint;
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    io::Write,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

const MAX_LINES: usize = 30_000;
const MAX_WORD: usize = 16;

#[derive(Clone, Debug)]
struct Choice {
    surface: String,
    /// Text just before the word; empty when unknown.
    before: String,
    count: u32,
    time: u64,
}

#[derive(Clone, Debug)]
struct Phrase {
    surface: String,
    count: u32,
    time: u64,
}

#[derive(Default)]
pub struct Memory {
    words: HashMap<String, Vec<Choice>>,
    phrases: BTreeMap<String, Vec<Phrase>>,
    file: Option<PathBuf>,
    lines: usize,
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn tail(s: &str) -> String {
    let n = s.chars().count();
    s.chars().skip(n.saturating_sub(2)).collect()
}

/// Options that create files only their owner can read. On Windows the profile
/// directory already restricts access.
fn private() -> fs::OpenOptions {
    let mut o = fs::OpenOptions::new();
    o.create(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    o
}

fn clean(s: &str) -> bool {
    !s.is_empty() && !s.contains(['\t', '\n', '\r'])
}

impl Memory {
    pub fn open(file: Option<PathBuf>) -> Self {
        let mut m = Self::default();
        if let Some(text) = file.as_ref().and_then(|f| fs::read_to_string(f).ok()) {
            for l in text.lines() {
                m.lines += 1;
                if let [t, kind, reading, surface, before] = l.split('\t').collect::<Vec<_>>()[..] {
                    m.apply(t.parse().unwrap_or(0), kind, reading, surface, before);
                }
            }
        }
        m.file = file;
        if m.lines > MAX_LINES {
            m.compact();
        }
        m
    }

    fn apply(&mut self, time: u64, kind: &str, reading: &str, surface: &str, before: &str) {
        match kind {
            "word" => {
                let v = self.words.entry(reading.into()).or_default();
                let same = |c: &Choice| c.surface == surface && c.before == before;
                let count = v.iter().find(|c| same(c)).map_or(0, |c| c.count) + 1;
                v.retain(|c| !same(c));
                v.push(Choice { surface: surface.into(), before: before.into(), count, time });
            }
            "phrase" => {
                let v = self.phrases.entry(reading.into()).or_default();
                match v.iter_mut().find(|p| p.surface == surface) {
                    Some(p) => {
                        p.count += 1;
                        p.time = time;
                    }
                    None => v.push(Phrase { surface: surface.into(), count: 1, time }),
                }
            }
            "forget" => {
                if let Some(v) = self.words.get_mut(reading) {
                    v.retain(|c| c.surface != surface);
                }
                if let Some(v) = self.phrases.get_mut(reading) {
                    v.retain(|p| p.surface != surface);
                }
            }
            _ => {}
        }
    }

    fn record(&mut self, kind: &str, reading: &str, surface: &str, before: &str) {
        if !clean(reading) || !clean(surface) || before.contains(['\t', '\n', '\r']) {
            return;
        }
        let t = now();
        self.apply(t, kind, reading, surface, before);
        self.lines += 1;
        if let Some(f) = &self.file {
            if let Ok(mut f) = private().append(true).open(f) {
                // One write per line keeps concurrent sessions from interleaving.
                let _ = f.write_all(format!("{t}\t{kind}\t{reading}\t{surface}\t{before}\n").as_bytes());
            }
        }
    }

    /// Remembers that the user picked `surface` over the engine's suggestion.
    pub fn choose(&mut self, reading: &str, surface: &str, before: &str) {
        self.record("word", reading, surface, &tail(before));
    }

    pub fn commit(&mut self, reading: &str, surface: &str) {
        if reading.chars().count() >= 3 {
            self.record("phrase", reading, surface, "");
        }
    }

    pub fn forget(&mut self, reading: &str, surface: &str) {
        self.record("forget", reading, surface, "");
    }

    pub fn knows(&self, reading: &str, surface: &str) -> bool {
        self.words.get(reading).is_some_and(|v| v.iter().any(|c| c.surface == surface))
    }

    /// Preferences that apply inside `reading` when it follows `context`.
    pub fn hints(&self, reading: &str, context: &str) -> Vec<Hint> {
        let at: Vec<usize> = reading.char_indices().map(|(i, _)| i).chain([reading.len()]).collect();
        let n = at.len() - 1;
        let mut out = vec![];
        if self.words.is_empty() {
            return out;
        }
        for start in 0..n {
            for end in start + 1..=n.min(start + MAX_WORD) {
                let Some(v) = self.words.get(&reading[at[start]..at[end]]) else { continue };
                let Some(last) = v.last() else { continue };
                // Inside the composition the previous word is not settled yet,
                // so only a choice at the start can match its context.
                let here = (start == 0).then(|| tail(context));
                let same = v.iter().rev().find(|c| here.as_ref().is_some_and(|h| !h.is_empty() && *h == c.before));
                let settled = || v.iter().all(|c| c.surface == last.surface) && v.iter().map(|c| c.count).sum::<u32>() >= 2;
                let (c, bonus, nats) = match same {
                    Some(c) => (c, -4000, 8.0),
                    None if end - start == n => (last, -4000, 8.0),
                    None if end - start == 1 => continue,
                    None if settled() => (last, -3000, 1.0),
                    // Enough to list the word, cancelled out in the final score.
                    None => (last, -1500, -0.75),
                };
                out.push(Hint { start, end, surface: c.surface.clone(), bonus, nats });
            }
        }
        out
    }

    /// Best past phrases that extend `reading`, as reading and text.
    pub fn predict(&self, reading: &str, limit: usize) -> Vec<(String, String)> {
        if reading.chars().count() < 2 {
            return vec![];
        }
        let t = now();
        let score = |p: &Phrase| {
            let days = t.saturating_sub(p.time) as f64 / 86400.0;
            p.count as f64 / (1.0 + days / 14.0)
        };
        let mut found: Vec<_> = self
            .phrases
            .range(reading.to_owned()..)
            .take_while(|(k, _)| k.starts_with(reading))
            .take(2000)
            .filter(|(k, _)| k.len() > reading.len())
            .flat_map(|(k, v)| v.iter().filter(|p| p.count >= 2).map(move |p| (score(p), k, p)))
            .collect();
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        found.into_iter().take(limit).map(|(_, k, p)| (k.clone(), p.surface.clone())).collect()
    }

    /// Rewrites the log with one line per surviving record.
    fn compact(&mut self) {
        let Some(file) = &self.file else { return };
        let mut lines: Vec<(u64, String)> = vec![];
        for (r, v) in &self.words {
            for c in v {
                let l = format!("{}\tword\t{r}\t{}\t{}\n", c.time, c.surface, c.before);
                lines.extend((0..c.count.min(3)).map(|_| (c.time, l.clone())));
            }
        }
        for (r, v) in &self.phrases {
            for p in v {
                let l = format!("{}\tphrase\t{r}\t{}\t\n", p.time, p.surface);
                lines.extend((0..p.count.min(5)).map(|_| (p.time, l.clone())));
            }
        }
        lines.sort();
        lines.drain(..lines.len().saturating_sub(MAX_LINES * 2 / 3));
        let tmp = file.with_extension("tmp");
        let body: String = lines.iter().map(|l| l.1.as_str()).collect();
        let written = private()
            .write(true)
            .truncate(true)
            .open(&tmp)
            .and_then(|mut f| f.write_all(body.as_bytes()))
            .and_then(|()| fs::rename(&tmp, file));
        if written.is_ok() {
            self.lines = lines.len();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choices_need_an_explicit_pick() {
        let mut m = Memory::default();
        m.commit("きしゃの", "汽車の");
        assert!(m.hints("きしゃの", "").is_empty());
        m.choose("きしゃ", "貴社", "");
        let h = m.hints("きしゃの", "");
        assert_eq!((h.len(), h[0].surface.as_str()), (1, "貴社"));
        m.choose("きしゃ", "記者", "");
        assert_eq!(m.hints("きしゃの", "")[0].surface, "記者");
        m.forget("きしゃ", "記者");
        assert_eq!(m.hints("きしゃの", "")[0].surface, "貴社");
    }

    #[test]
    fn matching_context_outranks_the_latest_choice() {
        let mut m = Memory::default();
        m.choose("あう", "合う", "気が");
        m.choose("あう", "会う", "友に");
        let h = m.hints("あう", "君とは気が");
        assert_eq!((h[0].surface.as_str(), h[0].nats), ("合う", 8.0));
    }

    #[test]
    fn one_choice_does_not_spread() {
        let mut m = Memory::default();
        m.choose("はやい", "速い", "");
        assert_eq!(m.hints("はやい", "")[0].nats, 8.0);
        assert!(m.hints("はやいじかん", "")[0].nats < 0.0);
        m.choose("はやい", "速い", "足が");
        assert_eq!(m.hints("はやいじかん", "")[0].nats, 1.0);
        m.choose("はやい", "早い", "朝が");
        assert!(m.hints("はやいじかん", "")[0].nats < 0.0);
    }

    #[test]
    fn single_kana_choices_stay_local() {
        let mut m = Memory::default();
        m.choose("ぞ", "ゾ", "だ");
        assert!(m.hints("いくぞ", "").is_empty());
    }

    #[test]
    fn prediction_needs_repetition() {
        let mut m = Memory::default();
        m.commit("おつかれさまです", "お疲れ様です");
        assert!(m.predict("おつ", 1).is_empty());
        m.commit("おつかれさまです", "お疲れ様です");
        assert_eq!(m.predict("おつ", 1)[0].1, "お疲れ様です");
        assert!(m.predict("おつかれさまです", 1).is_empty());
    }

    #[test]
    fn log_round_trip() {
        let dir = std::env::temp_dir().join(format!("kotoha-learn-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let f = dir.join("memory.tsv");
        let mut m = Memory::open(Some(f.clone()));
        m.choose("かみ", "髪", "長い");
        m.record("word", "a\tb", "x", "");
        let m = Memory::open(Some(f));
        assert!(m.knows("かみ", "髪"));
        assert_eq!(m.lines, 1);
        fs::remove_dir_all(dir).unwrap();
    }
}
