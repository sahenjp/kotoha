//! Input session: turns key presses into preedit, candidates, and commits.

use crate::{
    candidates::{self, Cand},
    dict::Dict,
    kana::{self, Step},
    lattice::{Hint, Lattice, Path, Seg},
    learn::Memory,
    worker::{Job, Reply, Worker},
};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key {
    Char(char),
    Space,
    Enter,
    Escape,
    Backspace,
    Delete,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    PageUp,
    PageDown,
    Tab,
    /// Convert key (変換).
    Henkan,
    /// Non-convert key (無変換).
    Muhenkan,
    F(u8),
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Mods {
    pub shift: bool,
    pub ctrl: bool,
    pub other: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub live: bool,
    pub predict: bool,
    pub learn: bool,
    pub neural: bool,
    pub page: usize,
    pub wide_space: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self { live: true, predict: true, learn: true, neural: true, page: 9, wide_space: false }
    }
}

/// State shared by every input field.
pub struct Engine {
    pub dict: Dict,
    pub memory: Memory,
    pub worker: Worker,
    pub config: Config,
}

#[derive(Clone, Debug)]
struct Unit {
    keys: String,
    kana: String,
    latin: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    Plain,
    Focus,
    Pending,
}

#[derive(Clone, Debug)]
struct Phrase {
    start: usize,
    end: usize,
    cands: Vec<Cand>,
    pick: usize,
    /// The text shown before the user touched this phrase.
    first: String,
    touched: bool,
}

impl Phrase {
    fn text(&self) -> &str {
        self.cands.get(self.pick).map_or(&self.first, |c| &c.text)
    }
}

#[derive(Default)]
struct Select {
    phrases: Vec<Phrase>,
    focus: usize,
    /// The window stays closed until the user asks for alternatives.
    open: bool,
}

/// A key held back until the model answers or `HOLD` runs out. The host keeps
/// running meanwhile: blocking it makes compositors drop the commit as stale.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Held {
    Commit,
    Convert,
}

/// A request to order the first `count` candidates of phrase `focus`.
struct Ranking {
    id: u64,
    since: Instant,
    focus: usize,
    count: usize,
}

struct Undo {
    text: String,
    units: Vec<Unit>,
}

/// What the front end must do and draw after a key.
#[derive(Default, Debug)]
pub struct View {
    pub commit: String,
    /// Characters before the cursor to delete ahead of `commit`.
    pub delete: usize,
    pub spans: Vec<(String, Style)>,
    /// Cursor position in characters.
    pub caret: usize,
    pub cands: Vec<(String, &'static str)>,
    pub pick: usize,
    /// Zero-based index of the first listed candidate, and the full count.
    pub offset: usize,
    pub total: usize,
    pub hint: String,
}

#[derive(Default)]
pub struct Session {
    units: Vec<Unit>,
    caret: usize,
    pending: String,
    latin: bool,
    live: Option<Path>,
    /// Converted text on screen. It covers a prefix of `locked_for` and changes
    /// only when a later phrase starts or typing pauses.
    locked: Vec<Seg>,
    locked_for: String,
    /// Closed phrases seen after the previous key; two agreeing keys lock them.
    closing: String,
    /// The last locked phrase is a word plus a particle, so it is likely complete.
    whole: bool,
    paused: bool,
    /// Whether `live` came from the model.
    refined: bool,
    select: Option<Select>,
    waiting: Option<u64>,
    ranking: Option<Ranking>,
    held: Option<Held>,
    context: String,
    hint: Option<(String, String)>,
    undo: Option<Undo>,
    /// The application confirmed that the undoable text sits before the cursor.
    undoable: bool,
    commit: String,
    delete: usize,
    /// Sensitive fields get no learning and no prediction.
    pub private: bool,
}

/// How long Enter or Space may hold for a model reply that is on its way.
pub const HOLD: Duration = Duration::from_millis(50);
/// A gap in typing after which the phrase being typed is converted on screen.
pub const PAUSE: Duration = Duration::from_millis(220);
/// Later than this, reordering a visible list would confuse the reader.
const RANK_LIMIT: Duration = Duration::from_millis(150);
const RANKED: usize = 16;
const PARTICLES: &str =
    "で を が は の に と も へ から まで や だ です って とか じゃ なら より だけ しか";

fn chars(s: &str) -> usize {
    s.chars().count()
}

/// Counts kana without small ya, yu and yo, so きょ stays one unit.
fn moras(s: &str) -> usize {
    s.chars().filter(|c| !matches!(c, 'ゃ' | 'ゅ' | 'ょ')).count()
}

fn slice(s: &str, start: usize, end: usize) -> String {
    s.chars().skip(start).take(end - start).collect()
}

impl Session {
    pub fn listing(&self) -> bool {
        self.select.as_ref().is_some_and(|s| s.open)
    }

    pub fn active(&self) -> bool {
        !self.units.is_empty() || !self.pending.is_empty()
    }

    /// Text before the cursor in the application, when the front end knows it.
    pub fn set_context(&mut self, text: &str) {
        self.undoable = self.undo.as_ref().is_some_and(|u| text.ends_with(&u.text));
        if !self.active() {
            let line = text.rsplit('\n').next().unwrap_or("");
            self.context = slice(line, chars(line).saturating_sub(60), chars(line));
        }
    }

    pub fn forget_context(&mut self) {
        self.context.clear();
        self.undo = None;
    }

    pub fn reset(&mut self) {
        let (context, private) = (std::mem::take(&mut self.context), self.private);
        *self = Self { context, private, ..Self::default() };
    }

    fn reading(&self) -> String {
        self.units.iter().map(|u| u.kana.as_str()).collect()
    }

    fn keys(&self) -> String {
        self.units.iter().map(|u| u.keys.as_str()).chain([self.pending.as_str()]).collect()
    }

    /// Handles a key. `false` leaves it to the application.
    pub fn key(&mut self, e: &mut Engine, key: Key, m: Mods) -> bool {
        self.commit.clear();
        self.delete = 0;
        self.release(e);
        if m.other {
            return self.active();
        }
        if !self.active() {
            return self.idle(e, key, m);
        }
        self.undo = None;
        if self.select.is_some() {
            self.selecting(e, key, m)
        } else {
            self.composing(e, key, m)
        }
    }

    fn idle(&mut self, e: &mut Engine, key: Key, m: Mods) -> bool {
        match key {
            Key::Backspace if m.ctrl => match self.undo.take().filter(|_| self.undoable) {
                Some(u) => {
                    self.delete = chars(&u.text);
                    let keep = chars(&self.context).saturating_sub(self.delete);
                    self.context = slice(&self.context, 0, keep);
                    self.units = u.units;
                    self.caret = self.units.len();
                    self.refresh(e);
                    self.tick(e);
                    true
                }
                None => false,
            },
            Key::Space if !m.ctrl => {
                if m.shift == e.config.wide_space {
                    return false;
                }
                self.emit("　".into());
                true
            }
            Key::Char(c) if !m.ctrl => {
                self.undo = None;
                self.insert(e, c);
                true
            }
            _ => {
                if !matches!(key, Key::Char(_)) {
                    self.undo = None;
                }
                false
            }
        }
    }

    fn composing(&mut self, e: &mut Engine, key: Key, m: Mods) -> bool {
        if m.ctrl {
            match key {
                Key::Char('h') => return self.composing(e, Key::Backspace, Mods::default()),
                Key::Char('m' | 'j') => return self.composing(e, Key::Enter, Mods::default()),
                Key::Char('u') => return self.composing(e, Key::F(6), Mods::default()),
                Key::Char('i') => return self.composing(e, Key::F(7), Mods::default()),
                Key::Char('o') => return self.composing(e, Key::F(8), Mods::default()),
                Key::Char('p') => return self.composing(e, Key::F(9), Mods::default()),
                Key::Char('t') => return self.composing(e, Key::F(10), Mods::default()),
                _ => return true,
            }
        }
        match key {
            Key::Char(c) => self.insert(e, c),
            Key::Backspace => {
                if self.pending.pop().is_none() {
                    self.erase();
                }
                self.after_edit(e);
            }
            Key::Delete => {
                self.settle();
                if self.caret < self.units.len() {
                    self.units.remove(self.caret);
                }
                self.after_edit(e);
            }
            Key::Left | Key::Right | Key::Home | Key::End => {
                self.settle();
                self.caret = match key {
                    Key::Left => self.caret.saturating_sub(1),
                    Key::Right => (self.caret + 1).min(self.units.len()),
                    Key::Home => 0,
                    _ => self.units.len(),
                };
                self.refresh(e);
            }
            Key::Enter => {
                let before = self.reading();
                self.settle();
                if self.reading() != before {
                    self.refresh(e);
                }
                self.hold(e, Held::Commit);
            }
            Key::Escape => self.reset(),
            Key::Space | Key::Henkan | Key::Down => self.convert(e),
            Key::Up => self.convert(e),
            Key::Tab => match self.hint.take() {
                Some(h) => self.accept(h),
                None => self.convert(e),
            },
            Key::Muhenkan => self.shape(e, 7),
            Key::F(n @ 6..=10) => self.shape(e, n),
            Key::PageUp | Key::PageDown | Key::F(_) => {}
        }
        true
    }

    fn selecting(&mut self, e: &mut Engine, key: Key, m: Mods) -> bool {
        let page = e.config.page;
        if m.ctrl {
            match key {
                Key::Delete => self.forget(e),
                Key::Char('n') => self.step(1),
                Key::Char('p') => self.step(-1),
                Key::Char('f') => self.focus(e, 1),
                Key::Char('b') => self.focus(e, -1),
                Key::Char('h' | 'g') => self.back(e),
                Key::Char('m' | 'j') => self.finish(e),
                _ => {}
            }
            return true;
        }
        match key {
            Key::Space if m.shift => self.step(-1),
            Key::Tab if m.shift => self.step(-1),
            Key::Space | Key::Henkan | Key::Down | Key::Tab => self.step(1),
            Key::Up => self.step(-1),
            Key::PageDown => self.step(page as isize),
            Key::PageUp => self.step(-(page as isize)),
            Key::Left if m.shift => self.resize(e, -1),
            Key::Right if m.shift => self.resize(e, 1),
            Key::Left => self.focus(e, -1),
            Key::Right => self.focus(e, 1),
            Key::Home => self.focus(e, isize::MIN / 2),
            Key::End => self.focus(e, isize::MAX / 2),
            Key::Enter => self.finish(e),
            Key::Escape | Key::Backspace => self.back(e),
            Key::Muhenkan => self.shape(e, 7),
            Key::F(n @ 6..=10) => self.shape(e, n),
            Key::Char(c @ '1'..='9') if self.select.as_ref().is_some_and(|s| s.open) => {
                self.pick(e, c as usize - '1' as usize);
            }
            Key::Char(c) => {
                self.finish(e);
                self.insert(e, c);
            }
            Key::Delete | Key::F(_) => {}
        }
        true
    }

    /// Runs `what` now, or once the outstanding reply is in.
    fn hold(&mut self, e: &mut Engine, what: Held) {
        self.poll(e, Duration::ZERO);
        self.held = Some(what);
        if self.waiting.is_none() {
            self.release(e);
        }
    }

    /// How long the host should wait before calling `tick`, if at all.
    pub fn wait(&self) -> Option<Duration> {
        match self.held {
            Some(_) => Some(HOLD),
            None => (self.active() && self.select.is_none() && !self.paused).then_some(PAUSE),
        }
    }

    /// Handles the end of `wait`. Returns whether the view changed.
    pub fn tick(&mut self, e: &mut Engine) -> bool {
        if self.release(e) {
            return true;
        }
        if !self.active() || self.select.is_some() || self.paused {
            return false;
        }
        let before = self.display(e);
        self.paused = true;
        self.lock(e);
        if e.config.predict && !self.private && self.caret == self.units.len() && self.pending.is_empty() {
            self.hint = e.memory.predict(&self.reading());
        }
        self.hint.is_some() || before != self.display(e)
    }

    /// Moves converted text onto the screen: all of it in a pause, otherwise
    /// only phrases that later input has closed and that extend what is shown.
    fn lock(&mut self, e: &Engine) {
        let reading = self.reading();
        let common = reading.chars().zip(self.locked_for.chars()).take_while(|(a, b)| a == b).count();
        while self.locked.last().is_some_and(|s| s.end > common) {
            self.locked.pop();
        }
        let segs = self.result(e);
        // One kana may still turn out to belong to the phrase before it.
        let short = segs.last().is_some_and(|s| s.end - s.start < 2) as usize;
        let closed = segs.iter().rev().nth(short).map_or(0, |s| s.start);
        if self.paused {
            // One more kana is too little to overturn a finished phrase on screen,
            // as when 今日は would briefly turn into 向背.
            let done = self.locked.last().map_or(0, |s| s.end);
            let join = |v: &[Seg]| v.iter().map(|s| s.surface.as_str()).collect::<String>();
            let keeps = join(&segs).starts_with(&join(&self.locked));
            if keeps || !self.whole || chars(&reading) > done + 1 {
                self.locked = segs;
                let last = self.locked.last().map_or(0, |s| s.start);
                let words = self.live.iter().flat_map(|l| &l.words).filter(|w| w.start >= last).count();
                self.whole = words >= 2;
            }
        } else {
            // Kana that merely stayed kana is not a visible decision to protect.
            if self.locked.iter().all(|s| s.surface == slice(&reading, s.start, s.end)) {
                self.locked.clear();
            }
            let done = self.locked.last().map_or(0, |s| s.end);
            let text = |v: &[Seg], end: usize| -> String {
                v.iter().filter(|s| s.end <= end).map(|s| s.surface.as_str()).collect()
            };
            let aligned = done == 0 || segs.iter().any(|s| s.end == done);
            let now = text(&segs, closed);
            let agreed = !self.closing.is_empty() && now.starts_with(&self.closing);
            if closed > done && agreed && aligned && text(&segs, done) == text(&self.locked, done) {
                let mut length = 0;
                let limit = self.closing.len();
                self.locked = segs
                    .into_iter()
                    .take_while(|s| {
                        length += s.surface.len();
                        length <= limit
                    })
                    .collect();
            }
            self.closing = now;
        }
        self.locked_for = reading;
    }

    /// Text on screen while typing: settled phrases, then plain kana.
    fn display(&self, e: &Engine) -> String {
        let reading = self.reading();
        if !e.config.live || self.caret < self.units.len() {
            return reading;
        }
        let done = self.locked.last().map_or(0, |s| s.end);
        let head: String = self.locked.iter().map(|s| s.surface.as_str()).collect();
        head + &slice(&reading, done, chars(&reading).max(done))
    }

    /// Carries out a held key with the best text so far. Returns whether there was one.
    pub fn release(&mut self, e: &mut Engine) -> bool {
        match self.held.take() {
            Some(Held::Commit) => self.finish(e),
            Some(Held::Convert) => self.open(e),
            None => return false,
        }
        true
    }

    // Editing

    fn insert(&mut self, e: &mut Engine, c: char) {
        let digit_before = self.pending.is_empty()
            && self.caret > 0
            && self.units[self.caret - 1].kana.ends_with(|c: char| c.is_ascii_digit());
        if c.is_ascii_uppercase() {
            self.settle();
            self.latin = true;
        } else if self.latin && c.is_ascii_lowercase() && self.acronym() >= 2 {
            // An acronym such as API ends where lowercase romaji resumes.
            self.latin = false;
        } else if self.latin && !c.is_ascii_alphanumeric() && !matches!(c, '_' | '+' | '#' | '\'') {
            self.latin = false;
        }
        if self.latin || !c.is_ascii() || digit_before && matches!(c, '.' | ',' | '-' | '/' | ':' | '%') {
            self.settle();
            self.push(c.to_string(), c.to_string(), self.latin);
            self.leave_latin(&e.dict);
        } else {
            self.pending.push(c);
            self.spell(false);
        }
        self.refresh(e);
    }

    /// Length of the uppercase run before the caret.
    fn acronym(&self) -> usize {
        let run: Vec<_> = self.units[..self.caret].iter().rev().take_while(|u| u.latin).collect();
        let upper = run.iter().all(|u| u.kana.chars().all(|c| c.is_ascii_uppercase()));
        if upper { run.len() } else { 0 }
    }

    /// Resumes kana after a known word, as in `Rustde`.
    fn leave_latin(&mut self, dict: &Dict) {
        let run = self.units[..self.caret].iter().rev().take_while(|u| u.latin).count();
        let from = self.caret - run;
        let text: String = self.units[from..self.caret].iter().map(|u| u.kana.as_str()).collect();
        if run < 4 || dict.latin(&text).is_some() {
            return;
        }
        for at in (3..run).rev() {
            let kana = kana::spell(&text[at..], false);
            if dict.latin(&text[..at]).is_some() && PARTICLES.split(' ').any(|p| p == kana) {
                self.units.drain(from + at..self.caret);
                self.caret = from + at;
                self.latin = false;
                self.pending = text[at..].to_owned();
                self.spell(false);
                return;
            }
        }
    }

    fn push(&mut self, keys: String, kana: String, latin: bool) {
        self.units.insert(self.caret, Unit { keys, kana, latin });
        self.caret += 1;
    }

    fn spell(&mut self, last: bool) {
        while !self.pending.is_empty() {
            let Step::Emit { used, kana } = kana::step(self.pending.as_bytes(), last) else { break };
            let keys: String = self.pending.drain(..used).collect();
            self.push(keys, kana, false);
        }
    }

    /// Turns unfinished keys into text, so `hon` reads ほん.
    fn settle(&mut self) {
        self.spell(true);
        let rest = std::mem::take(&mut self.pending);
        for c in rest.chars() {
            self.push(c.to_string(), c.to_string(), false);
        }
    }

    fn erase(&mut self) {
        if self.caret == 0 {
            return;
        }
        let u = &mut self.units[self.caret - 1];
        u.kana.pop();
        if u.kana.is_empty() {
            self.units.remove(self.caret - 1);
            self.caret -= 1;
        } else {
            u.keys = u.kana.clone();
        }
    }

    fn after_edit(&mut self, e: &mut Engine) {
        self.latin = self.latin && self.caret > 0 && self.units[self.caret - 1].latin;
        if self.active() {
            self.refresh(e);
        } else {
            self.reset();
        }
    }

    // Live conversion

    fn hints(&self, e: &Engine, reading: &str) -> Vec<Hint> {
        if self.private || !e.config.learn { vec![] } else { e.memory.hints(reading, &self.context) }
    }

    fn refresh(&mut self, e: &mut Engine) {
        self.waiting = None;
        self.hint = None;
        self.paused = false;
        let reading = self.reading();
        if reading.is_empty() {
            self.live = None;
            self.locked.clear();
            return;
        }
        let hints = self.hints(e, &reading);
        // Hold on to words the model already settled, so text does not flicker.
        let mut sticky = hints.clone();
        if let Some(old) = self.live.take().filter(|_| self.refined) {
            let n = old.words.len().saturating_sub(1);
            sticky.extend(old.words[..n].iter().filter(|w| w.end <= chars(&reading)).map(|w| Hint {
                start: w.start,
                end: w.end,
                surface: w.surface.clone(),
                bonus: -1500,
                nats: 0.0,
            }));
            let same = |w: &Hint| w.nats != 0.0 || self.spans_same(&old, w);
            sticky.retain(same);
        }
        let l = Lattice::new(&e.dict, &reading, e.dict.left_id(&self.context), &sticky);
        self.live = l.nbest(1).pop();
        self.refined = false;
        if e.config.neural && chars(&reading) >= 2 {
            self.waiting = e.worker.send(&self.context, &reading, Job::Convert(hints));
        }
        self.lock(e);
    }

    fn spans_same(&self, old: &Path, h: &Hint) -> bool {
        old.words.iter().any(|w| w.start == h.start && w.end == h.end)
            && old.segs.last().is_none_or(|s| h.end <= s.start || old.segs.len() == 1)
    }

    /// Collects a finished model reply. Returns whether the view changed.
    pub fn poll(&mut self, e: &mut Engine, wait: Duration) -> bool {
        if self.ranking.is_some() {
            return self.reorder(e);
        }
        let Some(id) = self.waiting else { return false };
        let Some(reply) = e.worker.take(id, wait) else { return false };
        self.waiting = None;
        let before = self.display(e);
        if self.refine(reply) {
            self.lock(e);
        }
        self.release(e) || before != self.display(e)
    }

    fn refine(&mut self, reply: Reply) -> bool {
        let Reply::Paths(paths) = reply else { return false };
        let Some(best) = paths.into_iter().next() else { return false };
        if self.select.is_some() || best.segs.last().map(|s| s.end) != Some(chars(&self.reading())) {
            return false;
        }
        let changed = self.live.as_ref().is_none_or(|l| l.text() != best.text());
        self.live = Some(best);
        self.refined = true;
        changed
    }

    /// The full conversion, which is what a commit produces.
    fn result(&self, e: &Engine) -> Vec<Seg> {
        let reading = self.reading();
        let n = chars(&reading);
        let raw = vec![Seg { start: 0, end: n, surface: reading.clone() }];
        if !e.config.live || self.caret < self.units.len() {
            return raw;
        }
        if let Some(w) = candidates::english(&e.dict, &reading, &self.keys()).filter(|_| self.pending.is_empty()) {
            return vec![Seg { start: 0, end: n, surface: w }];
        }
        match &self.live {
            Some(p) if moras(&reading) >= 2 => {
                let mut segs = p.segs.clone();
                // A lone trailing kana is usually an unfinished word.
                if let Some(s) = segs.last_mut().filter(|s| s.end - s.start == 1 && s.start > 0) {
                    s.surface = slice(&reading, s.start, s.end);
                }
                segs
            }
            _ => raw,
        }
    }

    // Selection

    fn phrase(&self, e: &Engine, seg: &Seg, before: &str) -> Phrase {
        let reading = self.reading();
        let part = slice(&reading, seg.start, seg.end);
        let whole = seg.start == 0 && seg.end == chars(&reading);
        let keys = if whole { self.keys() } else { self.keys_of(seg.start, seg.end) };
        let context = format!("{}{before}", self.context);
        let hints = if self.private || !e.config.learn { vec![] } else { e.memory.hints(&part, &context) };
        let mut cands = candidates::list(&e.dict, &part, e.dict.left_id(&context), &hints, &keys);
        // What the user saw while typing stays the first candidate.
        match cands.iter().position(|c| c.text == seg.surface) {
            Some(i) => cands[..=i].rotate_right(1),
            None => cands.insert(0, Cand { text: seg.surface.clone(), note: "", words: vec![] }),
        }
        Phrase { start: seg.start, end: seg.end, cands, pick: 0, first: seg.surface.clone(), touched: false }
    }

    fn keys_of(&self, start: usize, end: usize) -> String {
        let (mut at, mut out) = (0, String::new());
        for u in &self.units {
            let next = at + chars(&u.kana);
            if at >= start && next <= end {
                out.push_str(&u.keys);
            }
            at = next;
        }
        out
    }

    fn convert(&mut self, e: &mut Engine) {
        let before = self.reading();
        self.settle();
        self.latin = false;
        self.caret = self.units.len();
        if self.reading() != before || self.live.is_none() {
            self.refresh(e);
        }
        self.hint = None;
        self.hold(e, Held::Convert);
    }

    fn open(&mut self, e: &mut Engine) {
        self.waiting = None;
        let segs = match (&self.live, e.config.live) {
            (_, true) => self.result(e),
            (Some(p), _) => p.segs.clone(),
            _ => vec![],
        };
        // Typing shows a trailing kana unconverted; conversion should not.
        let segs = match &self.live {
            Some(p) if segs.len() == p.segs.len() => p.segs.clone(),
            _ => segs,
        };
        if segs.is_empty() {
            return;
        }
        let mut s = Select { open: true, ..Select::default() };
        let mut text = String::new();
        for seg in &segs {
            s.phrases.push(self.phrase(e, seg, &text));
            text.push_str(&seg.surface);
        }
        self.select = Some(s);
        self.rank(e);
    }

    /// Reorders the focused phrase by how well each candidate fits the sentence.
    fn rank(&mut self, e: &mut Engine) {
        if !e.config.neural {
            return;
        }
        let (reading, context) = (self.reading(), self.context.clone());
        self.ranking = None;
        let Some(s) = &mut self.select else { return };
        let i = s.focus;
        let left: String = s.phrases[..i].iter().map(|p| p.text()).collect();
        let right: String = s.phrases[i + 1..].iter().map(|p| p.text()).collect();
        let p = &mut s.phrases[i];
        if p.touched || p.cands.len() < 3 {
            return;
        }
        // Only dictionary readings compete; kana and width variants keep their place.
        let n = p.cands.iter().take(RANKED).take_while(|c| !c.words.is_empty() || c.text == p.first).count();
        let texts = p.cands[..n].iter().map(|c| format!("{left}{}{right}", c.text)).collect();
        self.ranking = e
            .worker
            .send(&context, &reading, Job::Rank(texts))
            .map(|id| Ranking { id, since: Instant::now(), focus: i, count: n });
    }

    /// Applies ranking scores if the user has not moved on. Returns whether the view changed.
    fn reorder(&mut self, e: &Engine) -> bool {
        let Some(r) = self.ranking.take() else { return false };
        let Some(Reply::Scores(scores)) = e.worker.take(r.id, Duration::ZERO) else {
            self.ranking = Some(r);
            return false;
        };
        let reading = self.reading();
        let Some(s) = self.select.as_mut().filter(|s| s.focus == r.focus) else { return false };
        let (p, n) = (&mut s.phrases[r.focus], r.count);
        if scores.len() != n || p.touched || p.cands.len() < n || r.since.elapsed() > RANK_LIMIT {
            return false;
        }
        let first = p.cands[0].text.clone();
        let known: Vec<bool> = {
            let part = slice(&reading, p.start, p.end);
            p.cands[..n].iter().map(|c| e.memory.knows(&part, &c.text)).collect()
        };
        let mut order: Vec<usize> = (0..n).collect();
        let rank = |i: usize| {
            // The lattice order still counts a little, as does an earlier choice.
            scores[i] - 0.25 * i as f32 + if known[i] { 8.0 } else { 0.0 } + if p.cands[i].text == first { 1e6 } else { 0.0 }
        };
        order.sort_by(|&a, &b| rank(b).total_cmp(&rank(a)));
        let sorted: Vec<Cand> = order.iter().map(|&i| p.cands[i].clone()).collect();
        let changed = order.iter().enumerate().any(|(a, &b)| a != b);
        p.cands[..n].clone_from_slice(&sorted);
        changed
    }

    fn step(&mut self, by: isize) {
        let Some(s) = &mut self.select else { return };
        s.open = true;
        let p = &mut s.phrases[s.focus];
        let n = p.cands.len() as isize;
        let next = p.pick as isize + by;
        p.pick = if by.abs() > 1 { next.clamp(0, n - 1) } else { next.rem_euclid(n) } as usize;
        p.touched = true;
    }

    fn pick(&mut self, e: &mut Engine, row: usize) {
        let Some(s) = &mut self.select else { return };
        let p = &mut s.phrases[s.focus];
        let i = p.pick / e.config.page * e.config.page + row;
        if row >= e.config.page || i >= p.cands.len() {
            return;
        }
        p.pick = i;
        p.touched = true;
        if s.focus + 1 == s.phrases.len() {
            self.finish(e);
        } else {
            self.focus(e, 1);
        }
    }

    fn focus(&mut self, e: &mut Engine, by: isize) {
        let Some(s) = &mut self.select else { return };
        let n = s.phrases.len() as isize;
        let next = s.focus as isize + by;
        s.focus = if by.abs() > 1 { next.clamp(0, n - 1) } else { next.rem_euclid(n) } as usize;
        s.open = true;
        self.rank(e);
    }

    fn resize(&mut self, e: &mut Engine, by: isize) {
        let reading = self.reading();
        let n = chars(&reading);
        let Some(s) = &self.select else { return };
        let (start, end) = (s.phrases[s.focus].start, s.phrases[s.focus].end as isize + by);
        if end <= start as isize || end > n as isize {
            return;
        }
        let (focus, end) = (s.focus, end as usize);
        let before: String = s.phrases[..focus].iter().map(|p| p.text()).collect();
        let best = |from: usize, to: usize, context: &str| -> Vec<Seg> {
            let part = slice(&reading, from, to);
            let hints = if e.config.learn { e.memory.hints(&part, context) } else { vec![] };
            let l = Lattice::new(&e.dict, &part, e.dict.left_id(context), &hints);
            let mut v = l.nbest(1).pop().map_or(vec![], |p| p.segs);
            for s in &mut v {
                s.start += from;
                s.end += from;
            }
            v
        };
        let context = format!("{}{before}", self.context);
        let head: String = best(start, end, &context).iter().map(|s| s.surface.as_str()).collect();
        let head = Seg { start, end, surface: head };
        let mut made = vec![self.phrase(e, &head, &before)];
        let mut text = format!("{before}{}", head.surface);
        if end < n {
            for seg in best(end, n, &format!("{}{text}", self.context)) {
                made.push(self.phrase(e, &seg, &text));
                text.push_str(&seg.surface);
            }
        }
        // Moving a boundary is itself a correction worth remembering.
        made[0].touched = true;
        if let Some(s) = &mut self.select {
            s.phrases.truncate(focus);
            s.phrases.extend(made);
            s.open = true;
        }
    }

    /// F6 to F10: hiragana, katakana, half katakana, full and half Latin.
    fn shape(&mut self, e: &mut Engine, n: u8) {
        if self.select.is_none() {
            self.settle();
            self.latin = false;
            self.hint = None;
            self.waiting = None;
            self.caret = self.units.len();
            let all = self.reading();
            let seg = Seg { start: 0, end: chars(&all), surface: all };
            let whole = self.phrase(e, &seg, "");
            self.select = Some(Select { phrases: vec![whole], focus: 0, open: false });
        }
        let reading = self.reading();
        let Some(s) = &self.select else { return };
        let (i, p) = (s.focus, &s.phrases[s.focus]);
        let part = slice(&reading, p.start, p.end);
        let keys = self.keys_of(p.start, p.end);
        let cycle = |s: &str| match () {
            _ if p.text() == s => s.to_uppercase(),
            _ if p.text() == s.to_uppercase() && chars(s) > 1 => slice(s, 0, 1).to_uppercase() + &slice(s, 1, chars(s)),
            _ => s.to_owned(),
        };
        let text = match n {
            6 => part,
            7 => kana::kata(&part),
            8 => kana::half_kata(&part),
            9 => kana::wide(&keys),
            _ => cycle(&keys),
        };
        let Some(s) = &mut self.select else { return };
        let p = &mut s.phrases[i];
        p.pick = p.cands.iter().position(|c| c.text == text).unwrap_or_else(|| {
            p.cands.push(Cand { text, note: "", words: vec![] });
            p.cands.len() - 1
        });
        p.touched = true;
        s.open = false;
    }

    fn accept(&mut self, (reading, surface): (String, String)) {
        self.units = reading.chars().map(|c| Unit { keys: c.into(), kana: c.into(), latin: false }).collect();
        self.pending.clear();
        self.caret = self.units.len();
        self.waiting = None;
        let end = self.units.len();
        let cand = Cand { text: surface.clone(), note: "", words: vec![] };
        let p = Phrase { start: 0, end, cands: vec![cand], pick: 0, first: surface, touched: false };
        self.select = Some(Select { phrases: vec![p], focus: 0, open: false });
    }

    fn back(&mut self, e: &mut Engine) {
        self.select = None;
        self.refresh(e);
        self.tick(e);
    }

    fn forget(&mut self, e: &mut Engine) {
        let reading = self.reading();
        let Some(s) = &mut self.select else { return };
        let p = &mut s.phrases[s.focus];
        let part = slice(&reading, p.start, p.end);
        let c = p.cands[p.pick].clone();
        e.memory.forget(&part, &c.text);
        for w in &c.words {
            e.memory.forget(&slice(&part, w.start, w.end), &w.surface);
        }
        e.memory.forget(&reading, &c.text);
    }

    // Committing

    fn finish(&mut self, e: &mut Engine) {
        let reading = self.reading();
        let remember = e.config.learn && !self.private;
        let text = match self.select.take() {
            Some(s) => {
                let mut out = String::new();
                for p in &s.phrases {
                    if remember && p.touched {
                        let part = slice(&reading, p.start, p.end);
                        self.teach(e, p, &part, &out);
                    }
                    out.push_str(p.text());
                }
                out
            }
            None if self.paused => self.display(e),
            None => self.result(e).iter().map(|s| s.surface.as_str()).collect(),
        };
        let typed: bool = reading.chars().all(|c| kana::is_kana(c) || matches!(c, '、' | '。' | '！' | '？'));
        if remember && typed && chars(&reading) <= 40 {
            e.memory.commit(&reading, &text);
        }
        let units = std::mem::take(&mut self.units);
        self.reset();
        self.emit(text.clone());
        self.undo = Some(Undo { text, units });
    }

    fn teach(&self, e: &mut Engine, p: &Phrase, reading: &str, before: &str) {
        let text = p.text().to_owned();
        let context = format!("{}{before}", self.context);
        let Some(c) = p.cands.get(p.pick) else { return };
        if c.words.is_empty() && !matches!(c.note, "ひらがな" | "カタカナ") {
            // Dates, digits and typed Latin depend on the moment, not the reading.
            if text != p.first {
                return;
            }
        }
        // Learn content words so the choice carries over to other particles.
        let mut taught = false;
        for (i, w) in c.words.iter().enumerate() {
            let part = slice(reading, w.start, w.end);
            if w.surface != part && w.end - w.start >= 2 && c.words.len() > 1 {
                let lead: String = c.words[..i].iter().map(|w| w.surface.as_str()).collect();
                e.memory.choose(&part, &w.surface, &format!("{context}{lead}"));
                taught = true;
            }
        }
        if !taught {
            e.memory.choose(reading, &text, &context);
        }
    }

    fn emit(&mut self, text: String) {
        self.context.push_str(&text);
        let n = chars(&self.context);
        self.context = slice(&self.context, n.saturating_sub(60), n);
        self.commit.push_str(&text);
    }

    /// Commits whatever is shown, for focus changes and shortcuts.
    pub fn flush(&mut self, e: &mut Engine) {
        self.commit.clear();
        if self.active() {
            self.settle();
            self.held = None;
            self.poll(e, Duration::ZERO);
            self.finish(e);
        }
        self.undo = None;
    }

    /// Describes the current state. The commit and deletion are handed over once,
    /// so a later redraw cannot repeat them.
    pub fn view(&mut self, e: &Engine) -> View {
        let commit = std::mem::take(&mut self.commit);
        let mut v = View { commit, delete: std::mem::take(&mut self.delete), ..View::default() };
        if let Some(s) = &self.select {
            for (i, p) in s.phrases.iter().enumerate() {
                if i == s.focus {
                    v.caret = v.spans.iter().map(|x| chars(&x.0)).sum();
                }
                v.spans.push((p.text().to_owned(), if i == s.focus { Style::Focus } else { Style::Plain }));
            }
            let p = &s.phrases[s.focus];
            if s.open {
                v.offset = p.pick / e.config.page * e.config.page;
                v.total = p.cands.len();
                v.pick = p.pick - v.offset;
                v.cands =
                    p.cands.iter().skip(v.offset).take(e.config.page).map(|c| (c.text.clone(), c.note)).collect();
            }
            return v;
        }
        if !self.active() {
            return v;
        }
        if self.caret == self.units.len() {
            v.spans = vec![(self.display(e), Style::Plain)];
            v.spans.push((self.pending.clone(), Style::Pending));
            v.caret = v.spans.iter().map(|x| chars(&x.0)).sum();
        } else {
            let head: String = self.units[..self.caret].iter().map(|u| u.kana.as_str()).collect();
            let rest: String = self.units[self.caret..].iter().map(|u| u.kana.as_str()).collect();
            v.caret = chars(&head) + chars(&self.pending);
            v.spans = vec![(head, Style::Plain), (self.pending.clone(), Style::Pending), (rest, Style::Plain)];
        }
        v.spans.retain(|s| !s.0.is_empty());
        if let Some((_, h)) = &self.hint {
            v.hint = h.clone();
        }
        v
    }
}
