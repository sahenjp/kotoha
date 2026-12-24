//! Rescoring and lattice-constrained decoding with a small language model.

use crate::{
    kana,
    lattice::{Hint, Lattice, Path, Spell},
};
use std::{ffi::CString, os::raw::c_char, os::raw::c_int, os::raw::c_void, path};

unsafe extern "C" {
    fn kb_open(path: *const c_char, gpu_layers: c_int, threads: c_int) -> *mut c_void;
    fn kb_close(b: *mut c_void);
    fn kb_eos(b: *const c_void) -> c_int;
    fn kb_vocab(b: *const c_void) -> c_int;
    fn kb_tokenize(b: *const c_void, text: *const c_char, len: c_int, out: *mut i32, cap: c_int) -> c_int;
    fn kb_piece(b: *const c_void, token: i32, out: *mut c_char, cap: c_int) -> c_int;
    fn kb_prompt(b: *mut c_void, tokens: *const i32, n: c_int) -> c_int;
    fn kb_score(
        b: *mut c_void,
        tokens: *const i32,
        lens: *const c_int,
        count: c_int,
        lp: *mut f32,
        best: *mut i32,
        best_lp: *mut f32,
    ) -> c_int;
    fn kb_extend(b: *mut c_void, done: c_int, tokens: *const i32, count: c_int, out: *mut f32) -> c_int;
}

const CONTEXT_CHARS: usize = 40;
const MAX_DRAFTS: usize = 48;

/// Trade-off between the language model and the lattice.
#[derive(Clone, Copy)]
pub struct Tuning {
    /// Weight of the lattice cost, in nats per 500 cost units.
    pub lattice: f32,
    pub drafts: usize,
    pub branches: usize,
}

impl Default for Tuning {
    fn default() -> Self {
        Self { lattice: 0.25, drafts: 8, branches: 3 }
    }
}

pub struct Brain {
    raw: *mut c_void,
    eos: i32,
    vocab: usize,
    pub tuning: Tuning,
}

// SAFETY: the context is only reached through `&mut self`.
unsafe impl Send for Brain {}

impl Drop for Brain {
    fn drop(&mut self) {
        // SAFETY: `raw` came from `kb_open` and is closed once.
        unsafe { kb_close(self.raw) }
    }
}

struct Scored {
    tokens: Vec<i32>,
    lp: Vec<f32>,
    best: Vec<i32>,
    best_lp: Vec<f32>,
}

impl Scored {
    fn total(&self) -> f32 {
        self.lp.iter().sum()
    }
}

impl Brain {
    pub fn open(model: &path::Path, gpu: bool, threads: usize) -> Option<Self> {
        let p = CString::new(model.to_str()?).ok()?;
        // SAFETY: `p` is a valid C string for the call.
        let raw = unsafe { kb_open(p.as_ptr(), if gpu { 99 } else { 0 }, threads as c_int) };
        if raw.is_null() {
            return None;
        }
        // SAFETY: `raw` is a live handle.
        let (eos, vocab) = unsafe { (kb_eos(raw), kb_vocab(raw) as usize) };
        Some(Self { raw, eos, vocab, tuning: Tuning::default() })
    }

    fn tokenize(&self, s: &str) -> Vec<i32> {
        let mut out = vec![0; s.len() + 8];
        // SAFETY: the capacity passed matches `out`.
        let n = unsafe {
            kb_tokenize(self.raw, s.as_ptr().cast(), s.len() as c_int, out.as_mut_ptr(), out.len() as c_int)
        };
        out.truncate(n.max(0) as usize);
        out
    }

    fn piece(&self, t: i32) -> Vec<u8> {
        let mut out = [0u8; 64];
        // SAFETY: the capacity passed matches `out`.
        let n = unsafe { kb_piece(self.raw, t, out.as_mut_ptr().cast(), 64) };
        out[..n.clamp(0, 64) as usize].to_vec()
    }

    fn load(&mut self, context: &str, reading: &str) -> bool {
        let skip = context.chars().count().saturating_sub(CONTEXT_CHARS);
        let context: String = context.chars().skip(skip).filter(|c| !c.is_control()).collect();
        let prompt = self.tokenize(&format!("\u{ee02}{context}\u{ee00}{}\u{ee01}", kana::kata(reading)));
        // SAFETY: pointer and length describe `prompt`.
        unsafe { kb_prompt(self.raw, prompt.as_ptr(), prompt.len() as c_int) == 0 }
    }

    fn score(&mut self, drafts: Vec<Vec<i32>>) -> Option<Vec<Scored>> {
        let lens: Vec<c_int> = drafts.iter().map(|d| d.len() as c_int).collect();
        let flat: Vec<i32> = drafts.concat();
        let (mut lp, mut best, mut best_lp) = (vec![0.0; flat.len()], vec![0; flat.len()], vec![0.0; flat.len()]);
        // SAFETY: every output buffer holds one element per token in `flat`.
        let rc = unsafe {
            kb_score(
                self.raw,
                flat.as_ptr(),
                lens.as_ptr(),
                lens.len() as c_int,
                lp.as_mut_ptr(),
                best.as_mut_ptr(),
                best_lp.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return None;
        }
        let mut at = 0;
        Some(
            drafts
                .into_iter()
                .map(|tokens| {
                    let r = at..at + tokens.len();
                    at = r.end;
                    Scored { tokens, lp: lp[r.clone()].into(), best: best[r.clone()].into(), best_lp: best_lp[r].into() }
                })
                .collect(),
        )
    }

    /// Continues `head` greedily, never leaving what the reading can spell.
    fn complete(&mut self, lattice: &Lattice, head: &[i32]) -> Option<(String, f32)> {
        let mut text: Vec<u8> = head.iter().flat_map(|&t| self.piece(t)).collect();
        let mut spell: Spell = lattice.spell(&text)?;
        let mut row = vec![0.0f32; self.vocab];
        let (mut done, mut feed, mut total) = (0usize, head.to_vec(), 0.0);
        for _ in 0..120 {
            // SAFETY: `row` holds one float per vocabulary entry.
            let rc = unsafe {
                kb_extend(self.raw, done as c_int, feed.as_ptr(), feed.len() as c_int, row.as_mut_ptr())
            };
            if rc != 0 {
                return None;
            }
            done += feed.len();
            let mut pick = None;
            for _ in 0..24 {
                let (t, p) = row.iter().enumerate().fold((0, f32::MIN), |a, (i, &p)| if p > a.1 { (i, p) } else { a });
                if t as i32 == self.eos {
                    if lattice.complete(&spell) {
                        return Some((String::from_utf8(text).ok()?, total + p));
                    }
                } else {
                    let piece = self.piece(t as i32);
                    if let Some(next) = (!piece.is_empty()).then(|| lattice.feed(&spell, &piece)).flatten() {
                        pick = Some((t as i32, p, piece, next));
                        break;
                    }
                }
                row[t] = f32::MIN;
            }
            let (t, p, piece, next) = pick?;
            total += p;
            text.extend(piece);
            spell = next;
            feed = vec![t];
        }
        None
    }

    /// Orders conversions of `reading` by the combined model and lattice score.
    pub fn convert(
        &mut self,
        lattice: &Lattice,
        context: &str,
        reading: &str,
        hints: &[Hint],
    ) -> Option<Vec<(f32, Path)>> {
        let mut paths = lattice.nbest(self.tuning.drafts.min(MAX_DRAFTS));
        if !self.load(context, reading) {
            return None;
        }
        let drafts = paths.iter().map(|p| self.draft(&p.text())).collect();
        let scored = self.score(drafts)?;
        let mut lps: Vec<f32> = scored.iter().map(Scored::total).collect();

        // Points where the model preferred something no draft proposed.
        let mut forks: Vec<(f32, Vec<i32>)> = vec![];
        for s in &scored {
            let mut sum = 0.0;
            for i in 0..s.tokens.len() {
                if s.best[i] != s.tokens[i] && s.best[i] != self.eos {
                    let mut head = s.tokens[..i].to_vec();
                    head.push(s.best[i]);
                    let known = scored.iter().any(|o| o.tokens.starts_with(&head));
                    if !known && !forks.iter().any(|f| f.1 == head) {
                        forks.push((sum + s.best_lp[i], head));
                    }
                }
                sum += s.lp[i];
            }
        }
        forks.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut branches = 0;
        for (bound, head) in forks {
            let top = lps.iter().copied().fold(f32::MIN, f32::max);
            if branches == self.tuning.branches || bound < top {
                break;
            }
            let head_lp = bound;
            if let Some((text, tail)) = self.complete(lattice, &head) {
                branches += 1;
                if paths.iter().all(|p| p.text() != text) {
                    if let Some(p) = lattice.align(&text) {
                        paths.push(p);
                        lps.push(head_lp + tail);
                    }
                }
            }
        }
        let w = self.tuning.lattice / 500.0;
        let mut out: Vec<(f32, Path)> =
            paths.into_iter().zip(lps).map(|(p, lp)| (w * p.cost as f32 - lp - p.followed(hints), p)).collect();
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        Some(out)
    }

    /// Scores whole sentences after `context`; higher is better.
    pub fn rank(&mut self, context: &str, reading: &str, texts: &[String]) -> Option<Vec<f32>> {
        if texts.is_empty() || texts.len() > MAX_DRAFTS || !self.load(context, reading) {
            return None;
        }
        let drafts = texts.iter().map(|t| self.draft(t)).collect();
        Some(self.score(drafts)?.iter().map(Scored::total).collect())
    }

    fn draft(&self, text: &str) -> Vec<i32> {
        let mut t = self.tokenize(text);
        t.push(self.eos);
        t
    }
}
