//! Word lattice over a reading: best path, n-best list, and forced alignment.

use crate::{
    dict::{Dict, Entry},
    kana,
};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap, HashSet},
};

const INF: i32 = i32::MAX / 4;
const NONE: u32 = u32::MAX;
const MAX_KEY: usize = 40;

/// A preference for reading `start..end` as `surface`; negative bonus attracts.
#[derive(Clone, Debug)]
pub struct Hint {
    pub start: usize,
    pub end: usize,
    pub surface: String,
    pub bonus: i32,
    /// Extra weight against the language model, in nats.
    pub nats: f32,
}

#[derive(Clone, Copy)]
enum Surf {
    Dict(Entry),
    Own(u32),
}

struct Node {
    start: u16,
    end: u16,
    lid: u16,
    rid: u16,
    cost: i32,
    total: i32,
    prev: u32,
    surf: Surf,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Seg {
    pub start: usize,
    pub end: usize,
    pub surface: String,
}

#[derive(Clone, Debug)]
pub struct Path {
    pub cost: i32,
    pub segs: Vec<Seg>,
    pub words: Vec<Seg>,
    pub rid: u16,
}

impl Path {
    pub fn text(&self) -> String {
        self.segs.iter().map(|s| s.surface.as_str()).collect()
    }

    /// Total weight of the hints this path follows.
    pub fn followed(&self, hints: &[Hint]) -> f32 {
        let follows = |h: &&Hint| {
            let inside = self.words.iter().filter(|w| w.start >= h.start && w.end <= h.end);
            let ends = |at: usize| self.words.iter().any(|w| w.start == at || w.end == at);
            ends(h.start) && ends(h.end) && inside.map(|w| w.surface.as_str()).collect::<String>() == h.surface
        };
        hints.iter().filter(follows).map(|h| h.nats).sum()
    }
}

// The kernel follows the System V convention on every platform.
#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" {
    fn kotoha_relax_avx2(cost: *const i32, rid: *const i32, n: usize, row: *const u16) -> u64;
}

fn relax_scalar(cost: &[i32], rid: &[i32], row: &[u16]) -> (i32, usize) {
    let mut best = (i32::MAX, 0);
    for (i, (&c, &r)) in cost.iter().zip(rid).enumerate() {
        let t = c + row[r as usize] as i32;
        if t < best.0 {
            best = (t, i);
        }
    }
    best
}

/// Returns the cheapest predecessor as `(cost, index)`.
fn relax(cost: &[i32], rid: &[i32], row: &[u16]) -> (i32, usize) {
    assert_eq!(cost.len(), rid.len());
    #[cfg(target_arch = "x86_64")]
    if cost.len() >= 8 && std::is_x86_feature_detected!("avx2") {
        debug_assert!(rid.iter().all(|&r| (r as usize) < row.len()));
        // SAFETY: AVX2 is present, lengths match, every rid indexes `row`, and
        // the matrix keeps one spare element for the final 32-bit gather.
        let r = unsafe { kotoha_relax_avx2(cost.as_ptr(), rid.as_ptr(), cost.len(), row.as_ptr()) };
        return (r as u32 as i32, (r >> 32) as usize);
    }
    relax_scalar(cost, rid, row)
}

/// Every way the bytes fed so far can be spelled from the reading.
#[derive(Clone, Default)]
pub struct Spell {
    /// Words in progress with the number of surface bytes already matched.
    open: Vec<(u32, u16)>,
    /// Reading positions where a word just ended.
    at: Vec<usize>,
}

#[derive(Default)]
struct Ends {
    cost: Vec<i32>,
    rid: Vec<i32>,
    node: Vec<u32>,
}

pub struct Lattice<'d> {
    dict: &'d Dict,
    chars: Vec<char>,
    nodes: Vec<Node>,
    own: Vec<String>,
    ends: Vec<Ends>,
    starts: Vec<Vec<u32>>,
    left: u16,
}

impl<'d> Lattice<'d> {
    /// Builds and solves the lattice. `left` is the right id of the preceding word, 0 for none.
    pub fn new(dict: &'d Dict, reading: &str, left: u16, hints: &[Hint]) -> Self {
        let chars: Vec<char> = reading.chars().collect();
        let n = chars.len();
        let mut l = Self {
            dict,
            nodes: Vec::with_capacity(n * 64),
            own: vec![],
            ends: (0..=n).map(|_| Ends::default()).collect(),
            starts: vec![vec![]; n],
            chars,
            left,
        };
        let keys: Vec<u8> = l.chars.iter().map(|&c| kana::code(c)).collect();
        for p in 0..n {
            l.add_words(p, &keys);
            l.add_fallback(p);
            l.apply_hints(p, hints);
        }
        l.solve();
        l
    }

    fn push(&mut self, start: usize, end: usize, ids: (u16, u16), cost: i32, surf: Surf) {
        let id = self.nodes.len() as u32;
        self.starts[start].push(id);
        self.nodes.push(Node {
            start: start as u16,
            end: end as u16,
            lid: ids.0,
            rid: ids.1,
            cost,
            total: INF,
            prev: NONE,
            surf,
        });
    }

    fn push_own(&mut self, start: usize, end: usize, id: u16, cost: i32, s: String) {
        self.own.push(s);
        let o = self.own.len() as u32 - 1;
        self.push(start, end, (id, id), cost, Surf::Own(o));
    }

    fn add_words(&mut self, p: usize, keys: &[u8]) {
        let dict = self.dict;
        dict.prefixes(&keys[p..keys.len().min(p + MAX_KEY)], |n, k| {
            for e in dict.entries_of(k) {
                self.push(p, p + n, (e.lid, e.rid), e.cost as i32, Surf::Dict(*e));
            }
        });
    }

    fn add_fallback(&mut self, p: usize) {
        let ids = self.dict.ids;
        let rest = self.chars[p..].to_vec();
        let before = p.checked_sub(1).map(|q| self.chars[q]);
        let digit: fn(&char) -> bool = |c| c.is_ascii_digit() || matches!(c, '.' | ',');
        let alpha: fn(&char) -> bool = |c| c.is_ascii() && !c.is_ascii_digit();
        let c = rest[0];
        if c.is_ascii() {
            for (f, id, cost) in [(digit, ids.digit, 2000), (alpha, ids.proper, 3000)] {
                let n = rest.iter().take_while(|c| f(c)).count();
                if n > 0 && before.is_none_or(|b| !f(&b)) {
                    let s = rest[..n].iter().collect();
                    self.push_own(p, p + n, id, cost, s);
                }
            }
        }
        let cost = if kana::is_kana(c) { 11000 } else { 4000 };
        self.push_own(p, p + 1, ids.general, cost, c.to_string());
    }

    fn apply_hints(&mut self, p: usize, hints: &[Hint]) {
        let n = self.chars.len();
        for h in hints.iter().filter(|h| h.start == p && h.end <= n) {
            let mut hit = false;
            for i in self.starts[p].clone() {
                if self.nodes[i as usize].end as usize == h.end && self.surface(i) == h.surface {
                    self.nodes[i as usize].cost += h.bonus;
                    hit = true;
                }
            }
            if !hit {
                self.push_own(p, h.end, self.dict.ids.general, 6000 + h.bonus, h.surface.clone());
            }
        }
    }

    fn surface(&self, node: u32) -> &str {
        match &self.nodes[node as usize].surf {
            Surf::Dict(e) => self.dict.surface(e),
            Surf::Own(i) => &self.own[*i as usize],
        }
    }

    fn solve(&mut self) {
        let start = &mut self.ends[0];
        start.cost.push(0);
        start.rid.push(self.left as i32);
        start.node.push(NONE);
        let mut memo: HashMap<u16, (i32, u32)> = HashMap::new();
        for p in 0..self.chars.len() {
            if self.ends[p].cost.is_empty() {
                continue;
            }
            memo.clear();
            for &i in &self.starts[p] {
                let lid = self.nodes[i as usize].lid;
                let (c, prev) = *memo.entry(lid).or_insert_with(|| {
                    let e = &self.ends[p];
                    let (c, k) = relax(&e.cost, &e.rid, self.dict.row(lid));
                    let edge = if p == 0 { self.dict.prefix_cost(lid) } else { 0 };
                    (c + edge, e.node[k])
                });
                let node = &mut self.nodes[i as usize];
                node.total = c + node.cost;
                node.prev = prev;
                let e = &mut self.ends[node.end as usize];
                e.cost.push(node.total);
                e.rid.push(node.rid as i32);
                e.node.push(i);
            }
        }
    }

    fn finish(&self, rid: u16) -> i32 {
        self.dict.conn(rid, 0) + self.dict.suffix_cost(rid)
    }

    fn path(&self, cost: i32, ids: &[u32]) -> Path {
        let words: Vec<Seg> = ids
            .iter()
            .map(|&i| {
                let n = &self.nodes[i as usize];
                Seg { start: n.start as usize, end: n.end as usize, surface: self.surface(i).to_owned() }
            })
            .collect();
        let mut segs: Vec<Seg> = vec![];
        let mut prev: Option<&Node> = None;
        for (w, &i) in words.iter().zip(ids) {
            let n = &self.nodes[i as usize];
            match (segs.last_mut(), prev) {
                (Some(s), Some(p)) if !self.dict.boundary(p.rid, n.lid) => {
                    s.end = w.end;
                    s.surface.push_str(&w.surface);
                }
                _ => segs.push(w.clone()),
            }
            prev = Some(n);
        }
        Path { cost, segs, words, rid: prev.map_or(self.left, |n| n.rid) }
    }

    /// Lists up to `k` paths with distinct text, cheapest first.
    pub fn nbest(&self, k: usize) -> Vec<Path> {
        struct Tail {
            node: u32,
            cost: i32,
            next: u32,
        }
        let mut tails: Vec<Tail> = vec![];
        let mut heap = BinaryHeap::new();
        let last = &self.ends[self.chars.len()];
        for (j, &i) in last.node.iter().enumerate().filter(|(_, i)| **i != NONE) {
            let g = self.finish(last.rid[j] as u16);
            tails.push(Tail { node: i, cost: g, next: NONE });
            heap.push(Reverse((last.cost[j] + g, tails.len() as u32 - 1)));
        }
        let (mut out, mut seen, mut pops) = (vec![], HashSet::new(), 0);
        while let Some(Reverse((f, t))) = heap.pop() {
            pops += 1;
            if out.len() == k || pops > 400 * k {
                break;
            }
            let (node, g) = (tails[t as usize].node, tails[t as usize].cost);
            let n = &self.nodes[node as usize];
            if n.start == 0 {
                let mut ids = vec![];
                let mut at = t;
                while at != NONE {
                    ids.push(tails[at as usize].node);
                    at = tails[at as usize].next;
                }
                let p = self.path(f, &ids);
                if seen.insert(p.text()) {
                    out.push(p);
                }
                continue;
            }
            let e = &self.ends[n.start as usize];
            let row = self.dict.row(n.lid);
            // The best predecessor bounds the rest; drop hopeless ones early.
            for (j, &i) in e.node.iter().enumerate() {
                let g2 = g + n.cost + row[e.rid[j] as usize] as i32;
                let f2 = g2 + e.cost[j];
                if f2 < f + 12000 {
                    tails.push(Tail { node: i, cost: g2, next: t });
                    heap.push(Reverse((f2, tails.len() as u32 - 1)));
                }
            }
        }
        if out.is_empty() && k > 0 {
            out.extend(self.best());
        }
        out
    }

    /// Follows the stored predecessors of the cheapest full path.
    fn best(&self) -> Option<Path> {
        let last = &self.ends[self.chars.len()];
        let total = |j: usize| last.cost[j] + self.finish(last.rid[j] as u16);
        let j = (0..last.node.len()).filter(|&j| last.node[j] != NONE).min_by_key(|&j| total(j))?;
        let mut ids = vec![last.node[j]];
        while let Some(&i) = ids.last().filter(|&&i| self.nodes[i as usize].prev != NONE) {
            ids.push(self.nodes[i as usize].prev);
        }
        ids.reverse();
        Some(self.path(total(j), &ids))
    }

    /// Starts a spelling check with `text` already fed.
    pub fn spell(&self, text: &[u8]) -> Option<Spell> {
        self.feed(&Spell { open: vec![], at: vec![0] }, text)
    }

    /// Extends a spelling by raw bytes; `None` when the reading cannot follow.
    pub fn feed(&self, from: &Spell, bytes: &[u8]) -> Option<Spell> {
        let mut cur = from.clone();
        for &b in bytes {
            let mut next = Spell::default();
            let fresh = cur.at.iter().filter(|&&p| p < self.chars.len()).flat_map(|&p| &self.starts[p]);
            for (i, m) in cur.open.iter().copied().chain(fresh.map(|&i| (i, 0))) {
                let s = self.surface(i).as_bytes();
                if s.get(m as usize) != Some(&b) {
                    continue;
                }
                if m as usize + 1 < s.len() {
                    next.open.push((i, m + 1));
                } else {
                    let end = self.nodes[i as usize].end as usize;
                    if !next.at.contains(&end) {
                        next.at.push(end);
                    }
                }
            }
            if next.open.is_empty() && next.at.is_empty() {
                return None;
            }
            cur = next;
        }
        Some(cur)
    }

    pub fn complete(&self, s: &Spell) -> bool {
        s.at.contains(&self.chars.len())
    }

    /// Finds the cheapest path that spells exactly `text`, if the reading allows it.
    pub fn align(&self, text: &str) -> Option<Path> {
        struct State {
            node: u32,
            rid: u16,
            cost: i32,
            prev: u32,
        }
        let n = self.chars.len();
        let mut states = vec![State { node: NONE, rid: self.left, cost: 0, prev: NONE }];
        let mut at: Vec<HashMap<usize, Vec<u32>>> = vec![HashMap::new(); n + 1];
        at[0].insert(0, vec![0]);
        for p in 0..n {
            let here = std::mem::take(&mut at[p]);
            for (off, prevs) in here {
                for &i in &self.starts[p] {
                    let node = &self.nodes[i as usize];
                    let s = self.surface(i);
                    if !text[off..].starts_with(s) {
                        continue;
                    }
                    let row = self.dict.row(node.lid);
                    let (c, prev) =
                        prevs.iter().map(|&q| (states[q as usize].cost + row[states[q as usize].rid as usize] as i32, q)).min().unwrap();
                    let edge = if p == 0 { self.dict.prefix_cost(node.lid) } else { 0 };
                    states.push(State { node: i, rid: node.rid, cost: c + edge + node.cost, prev });
                    at[node.end as usize].entry(off + s.len()).or_default().push(states.len() as u32 - 1);
                }
            }
        }
        let ends = at[n].get(&text.len())?;
        let (cost, mut s) = ends.iter().map(|&s| (states[s as usize].cost + self.finish(states[s as usize].rid), s)).min()?;
        let mut ids = vec![];
        while states[s as usize].node != NONE {
            ids.push(states[s as usize].node);
            s = states[s as usize].prev;
        }
        ids.reverse();
        Some(self.path(cost, &ids))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assembly_matches_scalar() {
        let mut x = 7u64;
        let mut rnd = |m: u64| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) % m
        };
        for n in (1..70).chain([255, 256, 1000]) {
            for spread in [3, 40000] {
                let row: Vec<u16> = (0..501).map(|_| rnd(spread.min(65536)) as u16).collect();
                let rid: Vec<i32> = (0..n).map(|_| rnd(500) as i32).collect();
                let cost: Vec<i32> = (0..n).map(|_| rnd(spread) as i32 - 9).collect();
                assert_eq!(relax(&cost, &rid, &row), relax_scalar(&cost, &rid, &row), "n={n}");
            }
        }
    }
}
