//! Exact shortest paths over dictionary entries and unknown tokens.

use crate::lexicon::Lexicon;
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

const UNKNOWN_BASE_COST: i64 = 40_000;
const UNKNOWN_CHAR_COST: i64 = 10_000;
const SINGLE_KANA_LITERAL_COST: i64 = 0;
const SINGLE_KANA_DIGIT_PENALTY: i64 = 12_000;
const SINGLE_KANA_NON_LITERAL_PENALTY: i64 = 2_000;

fn single_pure_hiragana(reading: &str) -> Option<char> {
    let mut chars = reading.chars();
    let ch = chars.next()?;
    (chars.next().is_none() && ('\u{3041}'..='\u{3096}').contains(&ch)).then_some(ch)
}

fn protects_single_kana_literal(ch: char) -> bool {
    matches!(
        ch,
        'あ' | 'い'
            | 'う'
            | 'え'
            | 'お'
            | 'か'
            | 'が'
            | 'く'
            | 'ぐ'
            | 'け'
            | 'げ'
            | 'こ'
            | 'ご'
            | 'さ'
            | 'ざ'
            | 'し'
            | 'じ'
            | 'す'
            | 'ず'
            | 'せ'
            | 'ぜ'
            | 'そ'
            | 'ぞ'
            | 'た'
            | 'だ'
            | 'つ'
            | 'て'
            | 'で'
            | 'と'
            | 'ど'
            | 'な'
            | 'に'
            | 'ぬ'
            | 'ね'
            | 'の'
            | 'は'
            | 'ば'
            | 'ぱ'
            | 'び'
            | 'ぴ'
            | 'ふ'
            | 'ぶ'
            | 'ぷ'
            | 'へ'
            | 'べ'
            | 'ぺ'
            | 'ほ'
            | 'ぼ'
            | 'ぽ'
            | 'ま'
            | 'む'
            | 'も'
            | 'や'
            | 'ら'
            | 'り'
            | 'る'
            | 'れ'
            | 'ろ'
            | 'わ'
            | 'を'
            | 'ん'
            | 'ぎ'
            | 'ぁ'
            | 'ぃ'
            | 'ぅ'
            | 'ぇ'
            | 'ぉ'
            | 'ゃ'
            | 'ゅ'
            | 'ょ'
            | 'っ'
    )
}

pub type HistoryBoosts = HashMap<(String, String), i32>;

#[derive(Debug, Clone)]
pub struct ConvertOptions<'a> {
    /// Accepts surfaces that start with this prefix, including a shorter
    /// surface that is still compatible at the end of the reading.
    pub prefix_constraint: Option<&'a str>,
    /// Mandatory UTF-8 byte offsets. Invalid offsets yield no paths.
    pub forced_boundaries: &'a [usize],
    /// Per-entry adjustments to the word cost. Negative values favor an entry.
    pub history_boosts: Option<&'a HistoryBoosts>,
    /// Runtime entries injected into the lattice without recompiling the dictionary.
    pub dynamic_entries: Vec<DynamicEntry>,
    pub max_nbest: usize,
}

impl Default for ConvertOptions<'_> {
    fn default() -> Self {
        Self {
            prefix_constraint: None,
            forced_boundaries: &[],
            history_boosts: None,
            dynamic_entries: Vec::new(),
            max_nbest: usize::MAX,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DynamicEntry {
    pub reading: String,
    pub surface: String,
    pub lid: u16,
    pub rid: u16,
    pub cost: i16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LatticeNode {
    pub start: usize,
    pub end: usize,
    pub surface: String,
    pub lid: u16,
    pub rid: u16,
    /// Includes the optional history adjustment.
    pub word_cost: i64,
    pub is_unknown: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LatticePath {
    pub surface: String,
    pub nodes: Vec<LatticeNode>,
    pub total_cost: i64,
}

#[derive(Debug, Default)]
pub struct Lattice;

impl Lattice {
    pub fn new() -> Self {
        Self
    }

    /// Returns up to `n` distinct surfaces in nondecreasing total cost.
    /// An incompatible prefix yields an empty result so the caller can reject
    /// the draft or retry without the constraint.
    pub fn convert_nbest(
        &self,
        lexicon: &dyn Lexicon,
        reading: &str,
        n: usize,
        options: ConvertOptions<'_>,
    ) -> Vec<LatticePath> {
        self.convert_with_context(lexicon, reading, n, options, Context::default())
    }

    pub(crate) fn convert_with_context(
        &self,
        lexicon: &dyn Lexicon,
        reading: &str,
        n: usize,
        options: ConvertOptions<'_>,
        context: Context,
    ) -> Vec<LatticePath> {
        let limit = n.min(options.max_nbest);
        if limit == 0
            || options
                .forced_boundaries
                .iter()
                .any(|&offset| !reading.is_char_boundary(offset))
        {
            return Vec::new();
        }
        let search = Search::build(lexicon, reading, options, context, limit > 1);
        if limit == 1 {
            return search.best_path().into_iter().collect();
        }
        search.nbest(limit)
    }
}

#[derive(Default, Clone, Copy)]
pub(crate) struct Context {
    pub(crate) left_rid: Option<u16>,
    pub(crate) right_lid: Option<u16>,
}

#[derive(Clone)]
struct Node<'a> {
    start: usize,
    end: usize,
    surface: Cow<'a, str>,
    lid: u16,
    rid: u16,
    word_cost: i64,
    is_unknown: bool,
}

impl Node<'_> {
    fn sentinel(offset: usize, lid: u16, rid: u16) -> Self {
        Self {
            start: offset,
            end: offset,
            surface: Cow::Borrowed(""),
            lid,
            rid,
            word_cost: 0,
            is_unknown: false,
        }
    }

    fn to_public(&self) -> LatticeNode {
        LatticeNode {
            start: self.start,
            end: self.end,
            surface: self.surface.as_ref().to_owned(),
            lid: self.lid,
            rid: self.rid,
            word_cost: self.word_cost,
            is_unknown: self.is_unknown,
        }
    }
}

#[derive(Clone, Copy)]
struct Incoming {
    prev: usize,
    cost: i64,
}

// Each state is a dictionary node paired with the number of matched prefix
// bytes. Equal states have identical legal continuations and edge costs.
struct State<'a> {
    node: Node<'a>,
    prefix_len: usize,
    best_cost: i64,
    best_prev: usize,
    incoming: Vec<Incoming>,
}

struct Search<'a> {
    states: Vec<State<'a>>,
    eos: Option<usize>,
    keep_incoming: bool,
}

impl<'a> Search<'a> {
    fn build(
        lexicon: &'a dyn Lexicon,
        reading: &'a str,
        options: ConvertOptions<'_>,
        context: Context,
        keep_incoming: bool,
    ) -> Self {
        let bos = State {
            node: Node::sentinel(0, 0, context.left_rid.unwrap_or(0)),
            prefix_len: 0,
            best_cost: 0,
            best_prev: 0,
            incoming: Vec::new(),
        };
        let prefix = options.prefix_constraint.unwrap_or_default();
        let mut search = Self {
            states: vec![bos],
            eos: None,
            keep_incoming,
        };
        let mut ending_at = vec![Vec::new(); reading.len() + 1];
        ending_at[0].push(0);

        let mut boundaries = options.forced_boundaries.to_vec();
        boundaries.sort_unstable();
        boundaries.dedup();
        let mut cuts = boundaries
            .into_iter()
            .skip_while(|&offset| offset == 0)
            .peekable();
        let mut run_ends = RunEnds::default();
        let mut active_progress = HashMap::new();
        let single_kana =
            single_pure_hiragana(reading).filter(|&ch| protects_single_kana_literal(ch));
        for (index, (start, ch)) in reading.char_indices().enumerate() {
            if cuts.peek() == Some(&start) {
                cuts.next();
            }
            if ending_at[start].is_empty() {
                continue;
            }
            let cut = cuts.peek().copied().unwrap_or(reading.len());
            let mut add = |mut node: Node<'a>| {
                let node_reading = &reading[node.start..node.end];
                if let Some(boosts) = options.history_boosts.filter(|boosts| !boosts.is_empty()) {
                    let key = (node_reading.to_owned(), node.surface.as_ref().to_owned());
                    node.word_cost += i64::from(boosts.get(&key).copied().unwrap_or_default());
                }
                if single_kana.is_some() && node.start == 0 && node.end == reading.len() {
                    let explicitly_overridden = options
                        .history_boosts
                        .and_then(|boosts| {
                            boosts.get(&(node_reading.to_owned(), node.surface.as_ref().to_owned()))
                        })
                        .is_some()
                        || options.dynamic_entries.iter().any(|entry| {
                            entry.reading == node_reading && entry.surface == node.surface.as_ref()
                        });
                    if !explicitly_overridden && node.surface.as_ref() != reading {
                        if !node.surface.is_empty()
                            && node.surface.bytes().all(|byte| byte.is_ascii_digit())
                        {
                            node.word_cost += SINGLE_KANA_DIGIT_PENALTY;
                        } else {
                            node.word_cost += SINGLE_KANA_NON_LITERAL_PENALTY;
                        }
                    }
                }
                let first = search.states.len();
                active_progress.clear();
                let prefix_cost = if start == 0 && context.left_rid.is_none() {
                    i64::from(lexicon.boundary_prefix_cost(node.lid))
                } else {
                    0
                };
                for &prev in &ending_at[start] {
                    let before = &search.states[prev];
                    if let Some(progress) =
                        advance_prefix(prefix, before.prefix_len, node.surface.as_ref())
                    {
                        let cost = i64::from(lexicon.connection_cost(before.node.rid, node.lid))
                            + node.word_cost
                            + prefix_cost;
                        let index = if prefix.is_empty() {
                            first
                        } else {
                            *active_progress
                                .entry(progress)
                                .or_insert(search.states.len())
                        };
                        search.connect(index, node.clone(), progress, Incoming { prev, cost });
                    }
                }
                ending_at[node.end].extend(first..search.states.len());
            };

            if single_kana.is_some() && start == 0 {
                add(Node {
                    start: 0,
                    end: reading.len(),
                    surface: Cow::Borrowed(reading),
                    lid: 0,
                    rid: 0,
                    word_cost: SINGLE_KANA_LITERAL_COST,
                    is_unknown: false,
                });
            }

            lexicon.visit_prefix_matches(&reading[start..cut], &mut |len, entry| {
                if len != 0 && len <= cut - start && reading.is_char_boundary(start + len) {
                    add(Node {
                        start,
                        end: start + len,
                        surface: Cow::Borrowed(entry.surface),
                        lid: entry.lid,
                        rid: entry.rid,
                        word_cost: i64::from(entry.cost),
                        is_unknown: false,
                    });
                }
            });

            for entry in &options.dynamic_entries {
                if !entry.reading.is_empty() && reading[start..].starts_with(&entry.reading) {
                    let end = start + entry.reading.len();
                    if end <= cut {
                        add(Node {
                            start,
                            end,
                            surface: Cow::Owned(entry.surface.clone()),
                            lid: entry.lid,
                            rid: entry.rid,
                            word_cost: i64::from(entry.cost),
                            is_unknown: false,
                        });
                    }
                }
            }

            let char_end = start + ch.len_utf8();
            add(unknown(reading, start, char_end, 1));
            for (end, next_index) in run_ends
                .at(&reading[..cut], index, start, ch)
                .into_iter()
                .flatten()
            {
                if end > char_end {
                    add(unknown(reading, start, end, next_index - index));
                }
            }
        }

        let end = reading.len();
        let eos = Node::sentinel(end, context.right_lid.unwrap_or(0), 0);
        let first = search.states.len();
        for &prev in &ending_at[end] {
            let before = &search.states[prev];
            // A shorter surface is legal when all its bytes matched the prefix.
            let suffix_cost = if prev != 0 && context.right_lid.is_none() {
                i64::from(lexicon.boundary_suffix_cost(before.node.rid))
            } else {
                0
            };
            let cost = i64::from(lexicon.connection_cost(before.node.rid, eos.lid)) + suffix_cost;
            search.connect(first, eos.clone(), prefix.len(), Incoming { prev, cost });
        }
        search.eos = (first < search.states.len()).then_some(first);
        search
    }

    fn connect(&mut self, index: usize, node: Node<'a>, prefix_len: usize, edge: Incoming) {
        let cost = self.states[edge.prev].best_cost + edge.cost;
        if let Some(state) = self.states.get_mut(index) {
            if cost < state.best_cost {
                state.best_cost = cost;
                state.best_prev = edge.prev;
            }
            if self.keep_incoming {
                state.incoming.push(edge);
            }
        } else {
            let incoming = if self.keep_incoming {
                vec![edge]
            } else {
                Vec::new()
            };
            self.states.push(State {
                node,
                prefix_len,
                best_cost: cost,
                best_prev: edge.prev,
                incoming,
            });
        }
    }

    fn best_path(&self) -> Option<LatticePath> {
        let eos = self.eos?;
        let mut current = self.states[eos].best_prev;
        let mut nodes = Vec::new();
        while current != 0 {
            nodes.push(self.states[current].node.to_public());
            current = self.states[current].best_prev;
        }
        nodes.reverse();
        let surface = nodes.iter().map(|node| node.surface.as_str()).collect();
        Some(LatticePath {
            surface,
            nodes,
            total_cost: self.states[eos].best_cost,
        })
    }

    fn nbest(&self, limit: usize) -> Vec<LatticePath> {
        let Some(eos) = self.eos else {
            return Vec::new();
        };
        let mut found = Vec::new();
        let mut visited = vec![HashSet::new(); self.states.len()];
        let mut agenda = BinaryHeap::new();
        let mut traces = vec![Trace { next: None }];
        agenda.push((
            Reverse((self.states[eos].best_cost, false, eos, 0)),
            String::new(),
        ));

        while let Some((Reverse((estimate, off_best, current, trace)), surface)) = agenda.pop() {
            // At this state the heuristic is constant. The cheapest suffix
            // with this surface dominates any later copy of the same suffix.
            if current == 0 {
                if visited[0].contains(&surface) {
                    continue;
                }
                let mut nodes = Vec::new();
                let mut cursor = traces[trace].next;
                while let Some((state, index)) = cursor {
                    if state != eos {
                        nodes.push(self.states[state].node.to_public());
                    }
                    cursor = traces[index].next;
                }
                visited[0].insert(surface.clone());
                found.push(LatticePath {
                    surface,
                    nodes,
                    total_cost: estimate,
                });
                if found.len() == limit {
                    break;
                }
                continue;
            }
            if !visited[current].insert(surface.clone()) {
                continue;
            }

            let state = &self.states[current];
            let suffix_cost = estimate - state.best_cost;
            let next_trace = traces.len();
            traces.push(Trace {
                next: Some((current, trace)),
            });
            let mut next_surface = String::with_capacity(state.node.surface.len() + surface.len());
            next_surface.push_str(state.node.surface.as_ref());
            next_surface.push_str(&surface);
            for edge in &state.incoming {
                let rank = suffix_cost + edge.cost + self.states[edge.prev].best_cost;
                // Follow the Viterbi predecessor first on equal scores so
                // the top path stays stable when callers change N.
                let off_best = off_best || edge.prev != state.best_prev;
                agenda.push((
                    Reverse((rank, off_best, edge.prev, next_trace)),
                    next_surface.clone(),
                ));
            }
        }
        found
    }
}

struct Trace {
    next: Option<(usize, usize)>,
}

fn advance_prefix(prefix: &str, progress: usize, surface: &str) -> Option<usize> {
    let needed = &prefix[progress..];
    if needed.starts_with(surface) {
        Some(progress + surface.len())
    } else if surface.starts_with(needed) {
        Some(prefix.len())
    } else {
        None
    }
}

fn unknown(reading: &str, start: usize, end: usize, chars: usize) -> Node<'_> {
    Node {
        start,
        end,
        surface: Cow::Borrowed(&reading[start..end]),
        lid: 0,
        rid: 0,
        // Charging per run favors grouping unknown text, while charging per
        // character keeps that run from swallowing cheaper known words.
        word_cost: UNKNOWN_BASE_COST + UNKNOWN_CHAR_COST * chars as i64,
        is_unknown: true,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Run {
    Hiragana,
    Katakana,
    Ascii,
    Other,
}

fn run(ch: char) -> Run {
    match ch {
        '\u{3041}'..='\u{309f}' => Run::Hiragana,
        '\u{30a1}'..='\u{30ff}' | '\u{ff66}'..='\u{ff9f}' => Run::Katakana,
        ch if ch.is_ascii_graphic() => Run::Ascii,
        _ => Run::Other,
    }
}

type RunEnd = (usize, usize);

#[derive(Default)]
struct RunEnds {
    class: RunEnd,
    digits: RunEnd,
}

impl RunEnds {
    fn at(&mut self, reading: &str, index: usize, start: usize, ch: char) -> [Option<RunEnd>; 2] {
        let class = run(ch);
        if class == Run::Other {
            return [None, None];
        }
        if start >= self.class.0 {
            self.class = find_end(reading, index, start, |other| run(other) == class);
        }
        let digits = if ch.is_ascii_digit() {
            if start >= self.digits.0 {
                self.digits = find_end(reading, index, start, |other| other.is_ascii_digit());
            }
            (self.digits != self.class).then_some(self.digits)
        } else {
            None
        };
        [Some(self.class), digits]
    }
}

fn find_end(
    reading: &str,
    mut index: usize,
    start: usize,
    accepts: impl Fn(char) -> bool,
) -> RunEnd {
    for (offset, ch) in reading[start..].char_indices() {
        if !accepts(ch) {
            return (start + offset, index);
        }
        index += 1;
    }
    (reading.len(), index)
}
