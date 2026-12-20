//! Exact shortest paths over dictionary entries and unknown tokens.

mod dag;
pub use dag::{LatticeDag, LatticeDagEdge, LatticeDagNode};
mod japanese;
mod numbers;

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
    /// Includes lexical priors and the optional history adjustment.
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
        search.nbest(limit, lexicon)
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
    end_char: usize,
    surface: Cow<'a, str>,
    lid: u16,
    rid: u16,
    word_cost: i64,
    is_unknown: bool,
}

impl Node<'_> {
    fn sentinel(offset: usize, offset_char: usize, lid: u16, rid: u16) -> Self {
        Self {
            start: offset,
            end: offset,
            end_char: offset_char,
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
    // Unconstrained A* can reconstruct edges lazily at the few nodes it visits.
    all_at: Vec<Vec<usize>>,
}

impl<'a> Search<'a> {
    fn build(
        lexicon: &'a dyn Lexicon,
        reading: &'a str,
        options: ConvertOptions<'_>,
        context: Context,
        keep_incoming: bool,
    ) -> Self {
        let char_count = reading.chars().count();
        let mut byte_to_char = vec![usize::MAX; reading.len() + 1];
        byte_to_char[0] = 0;
        for (char_index, (byte_index, ch)) in reading.char_indices().enumerate() {
            byte_to_char[byte_index] = char_index;
            byte_to_char[byte_index + ch.len_utf8()] = char_index + 1;
        }

        let bos = State {
            node: Node::sentinel(0, 0, 0, context.left_rid.unwrap_or(0)),
            prefix_len: 0,
            best_cost: 0,
            best_prev: 0,
            incoming: Vec::new(),
        };
        let prefix = options.prefix_constraint.unwrap_or_default();
        let mut states = Vec::with_capacity(char_count.saturating_mul(16).saturating_add(2));
        states.push(bos);
        let mut search = Self {
            states,
            eos: None,
            keep_incoming,
            all_at: if keep_incoming && prefix.is_empty() {
                let mut all = vec![Vec::new(); reading.len() + 1];
                all[0].push(0);
                all
            } else {
                Vec::new()
            },
        };
        let mut ending_at = vec![Vec::new(); char_count + 1];
        ending_at[0].push(0);

        let mut boundaries = options.forced_boundaries.to_vec();
        boundaries.sort_unstable();
        boundaries.dedup();
        let mut cuts = boundaries
            .into_iter()
            .skip_while(|&offset| offset == 0)
            .peekable();
        let mut run_ends = RunEnds::default();
        let mozc = !reading.is_empty() && japanese::mozc(lexicon);
        let has_loanwords = reading.contains(['ー', 'ゔ', 'ぁ', 'ぃ', 'ぇ', 'ぉ']);
        let mut active_progress = HashMap::new();
        const TRANSITION_TABLE_SIZE: usize = 256;
        let mut transition_slots = vec![0_u32; TRANSITION_TABLE_SIZE];
        let mut transition_data = vec![(0_u16, 0_i64, 0_usize); TRANSITION_TABLE_SIZE];
        let mut transition_stamp = 0_u32;
        // Direct-mapped hint only. A collision falls back to the full RID scan.
        let mut last_rid = [0usize; 512];
        let boost_lookup: Option<HashMap<(&str, &str), i32>> = options
            .history_boosts
            .filter(|boosts| !boosts.is_empty())
            .map(|boosts| {
                boosts
                    .iter()
                    .map(|((reading, surface), boost)| {
                        ((reading.as_str(), surface.as_str()), *boost)
                    })
                    .collect()
            });
        let single_kana =
            single_pure_hiragana(reading).filter(|&ch| protects_single_kana_literal(ch));
        for (index, (start, ch)) in reading.char_indices().enumerate() {
            transition_stamp = transition_stamp.wrapping_add(1);
            if transition_stamp == 0 {
                transition_slots.fill(0);
                transition_stamp = 1;
            }
            if cuts.peek() == Some(&start) {
                cuts.next();
            }
            if ending_at[index].is_empty() {
                continue;
            }
            let cut = cuts.peek().copied().unwrap_or(reading.len());
            let mut add = |mut node: Node<'a>| {
                let node_reading = &reading[node.start..node.end];
                if let Some(boosts) = &boost_lookup {
                    node.word_cost += i64::from(
                        boosts
                            .get(&(node_reading, node.surface.as_ref()))
                            .copied()
                            .unwrap_or_default(),
                    );
                }
                if single_kana.is_some() && node.start == 0 && node.end == reading.len() {
                    let explicitly_overridden = boost_lookup.as_ref().is_some_and(|boosts| {
                        boosts.contains_key(&(node_reading, node.surface.as_ref()))
                    }) || options.dynamic_entries.iter().any(|entry| {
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
                let prefix_cost = if start == 0 && context.left_rid.is_none() {
                    i64::from(lexicon.boundary_prefix_cost(node.lid))
                } else {
                    0
                };

                if prefix.is_empty() {
                    let hash = (node.lid as usize)
                        .wrapping_mul(0x9e37_79b9)
                        .wrapping_add(transition_stamp as usize)
                        & (TRANSITION_TABLE_SIZE - 1);
                    let mut slot = hash;
                    let mut cached = None;
                    let mut empty_slot = None;
                    for _ in 0..TRANSITION_TABLE_SIZE {
                        if transition_slots[slot] != transition_stamp {
                            empty_slot = Some(slot);
                            break;
                        }
                        if transition_data[slot].0 == node.lid {
                            let (_, cost, prev) = transition_data[slot];
                            cached = Some((cost, prev));
                            break;
                        }
                        slot = (slot + 1) & (TRANSITION_TABLE_SIZE - 1);
                    }
                    let (base_cost, best_prev) = if let Some(cached) = cached {
                        cached
                    } else {
                        let mut best_base = None;
                        for &prev in &ending_at[index] {
                            let before = &search.states[prev];
                            let total_cost = before.best_cost
                                + i64::from(lexicon.connection_cost(before.node.rid, node.lid))
                                + prefix_cost;
                            if best_base.is_none_or(|(best_cost, _)| total_cost < best_cost) {
                                best_base = Some((total_cost, prev));
                            }
                        }
                        if let (Some(slot), Some((cost, prev))) = (empty_slot, best_base) {
                            transition_slots[slot] = transition_stamp;
                            transition_data[slot] = (node.lid, cost, prev);
                        }
                        match best_base {
                            Some(best_base) => best_base,
                            None => return,
                        }
                    };
                    let best_cost = base_cost + node.word_cost;
                    let end_char = node.end_char;
                    let bucket = &mut ending_at[end_char];
                    // Equal RIDs have identical continuations. Keep just the
                    // cheapest one in the forward pass, even for N-best.
                    let slot = (node.rid as usize ^ end_char.wrapping_mul(31)) & 511;
                    let pos = last_rid[slot];
                    let same = |&i: &usize| search.states[i].node.rid == node.rid;
                    let old = if bucket.get(pos).is_some_and(same) {
                        Some(pos)
                    } else {
                        bucket.iter().position(same)
                    };
                    let state = State {
                        node,
                        prefix_len: 0,
                        best_cost,
                        best_prev,
                        incoming: Vec::new(),
                    };
                    if search.keep_incoming {
                        search.all_at[state.node.end].push(first);
                    }
                    if let Some(pos) = old {
                        let previous = bucket[pos];
                        if best_cost >= search.states[previous].best_cost {
                            if search.keep_incoming {
                                search.states.push(state);
                            }
                            return;
                        }
                        // Preserve insertion order on ties with other RIDs.
                        bucket.remove(pos);
                        if !search.keep_incoming {
                            search.states[previous] = state;
                            last_rid[slot] = bucket.len();
                            bucket.push(previous);
                            return;
                        }
                    }
                    last_rid[slot] = bucket.len();
                    bucket.push(first);
                    search.states.push(state);
                    return;
                }

                active_progress.clear();
                for &prev in &ending_at[index] {
                    let before = &search.states[prev];
                    if let Some(progress) =
                        advance_prefix(prefix, before.prefix_len, node.surface.as_ref())
                    {
                        let cost = i64::from(lexicon.connection_cost(before.node.rid, node.lid))
                            + node.word_cost
                            + prefix_cost;
                        let position = *active_progress
                            .entry(progress)
                            .or_insert(search.states.len());
                        search.connect(position, node.clone(), progress, Incoming { prev, cost });
                    }
                }
                ending_at[node.end_char].extend(first..search.states.len());
            };

            if single_kana.is_some() && start == 0 {
                add(Node {
                    start: 0,
                    end: reading.len(),
                    end_char: char_count,
                    surface: Cow::Borrowed(reading),
                    lid: 0,
                    rid: 0,
                    word_cost: SINGLE_KANA_LITERAL_COST,
                    is_unknown: false,
                });
            }

            lexicon.visit_prefix_matches(&reading[start..cut], &mut |len, entry| {
                if len != 0 && len <= cut - start && reading.is_char_boundary(start + len) {
                    let end = start + len;
                    add(Node {
                        start,
                        end,
                        end_char: byte_to_char[end],
                        surface: Cow::Borrowed(entry.surface),
                        lid: entry.lid,
                        rid: entry.rid,
                        word_cost: i64::from(entry.cost)
                            + if mozc {
                                japanese::adjustment(
                                    &reading[..start],
                                    &reading[start..end],
                                    &reading[end..cut],
                                    entry,
                                )
                            } else {
                                0
                            },
                        is_unknown: false,
                    });
                }
            });

            let suffix = &reading[start..cut];
            if mozc
                && start > 0
                && suffix.len() >= 6
                && let Some(base) = unvoice(ch)
            {
                let mut key = String::with_capacity(suffix.len());
                key.push(base);
                key.push_str(&suffix[ch.len_utf8()..]);
                lexicon.visit_prefix_matches(&key, &mut |len, entry| {
                    if len >= 6
                        && len <= suffix.len()
                        && suffix.is_char_boundary(len)
                        && (434..2060).contains(&entry.lid)
                    {
                        add(Node {
                            start,
                            end: start + len,
                            end_char: byte_to_char[start + len],
                            surface: Cow::Borrowed(entry.surface),
                            lid: entry.lid,
                            rid: entry.rid,
                            word_cost: i64::from(entry.cost) + 2000,
                            is_unknown: false,
                        });
                    }
                });
            }
            let mut variant = |len: usize, surface: String, lid, rid, word_cost, is_unknown| {
                add(Node {
                    start,
                    end: start + len,
                    end_char: byte_to_char[start + len],
                    surface: Cow::Owned(surface),
                    lid,
                    rid,
                    word_cost,
                    is_unknown,
                });
            };
            if ch == '0'
                && (start == 0
                    || !reading[..start]
                        .chars()
                        .next_back()
                        .is_some_and(|prev| prev.is_ascii_alphanumeric()))
                && let Some(len) = crate::romaji::hex_literal_len(suffix)
                && len <= cut - start
            {
                let (lid, rid) = if mozc {
                    (japanese::NUMBER, japanese::COUNTER)
                } else {
                    (0, 0)
                };
                variant(len, suffix[..len].to_owned(), lid, rid, 1_800, false);
            }
            if mozc {
                if matches!(
                    ch,
                    'い' | 'に'
                        | 'さ'
                        | 'し'
                        | 'よ'
                        | 'ご'
                        | 'ろ'
                        | 'な'
                        | 'は'
                        | 'き'
                        | 'く'
                        | 'じ'
                        | 'ひ'
                        | 'せ'
                ) || (numbers::is_digit(ch) && !reading[..start].ends_with(numbers::is_digit))
                {
                    let allow_standalone = numbers::allows_standalone(&reading[..start]);
                    numbers::variants_with_standalone(
                        suffix,
                        allow_standalone,
                        |len, surface, cost| {
                            variant(
                                len,
                                surface,
                                japanese::NUMBER,
                                japanese::COUNTER,
                                cost,
                                false,
                            )
                        },
                    );
                }
                if suffix.len() >= 18
                    && let Some((len, name)) = japanese::initialism(suffix)
                {
                    variant(
                        len,
                        crate::to_fullwidth(&name),
                        japanese::NOUN,
                        japanese::NOUN,
                        10500,
                        false,
                    );
                    variant(len, name, japanese::NOUN, japanese::NOUN, 8300, false);
                }
                if has_loanwords
                    && (start == 0
                        || reading[..start].ends_with([
                            '・', '「', '（', '、', 'の', 'は', 'を', 'が', 'と', 'に',
                        ]))
                {
                    japanese::loanword(
                        suffix,
                        reading[..start].ends_with('・'),
                        |len, surface, cost| {
                            variant(len, surface, japanese::NOUN, japanese::NOUN, cost, true)
                        },
                    );
                }
                if matches!(ch, '（' | '）' | '［' | '］' | '｛' | '｝') {
                    lexicon.visit_prefix_matches(
                        &crate::to_halfwidth(&reading[start..start + ch.len_utf8()]),
                        &mut |_, entry| {
                            if entry.surface.is_ascii() {
                                variant(
                                    ch.len_utf8(),
                                    ch.to_string(),
                                    entry.lid,
                                    entry.rid,
                                    i64::from(entry.cost),
                                    false,
                                );
                            }
                        },
                    );
                }
            }
            for entry in &options.dynamic_entries {
                if !entry.reading.is_empty() && reading[start..].starts_with(&entry.reading) {
                    let end = start + entry.reading.len();
                    if end <= cut {
                        add(Node {
                            start,
                            end,
                            end_char: byte_to_char[end],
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
            add(unknown(reading, start, char_end, 1, index + 1));
            for (end, next_index) in run_ends
                .at(&reading[..cut], index, start, ch)
                .into_iter()
                .flatten()
            {
                if end > char_end {
                    add(unknown(reading, start, end, next_index - index, next_index));
                }
            }
        }

        let end = reading.len();
        let eos = Node::sentinel(end, char_count, context.right_lid.unwrap_or(0), 0);
        let first = search.states.len();
        // EOS also needs the alternative surfaces with the same final RID.
        let finals = search
            .all_at
            .get_mut(end)
            .unwrap_or(&mut ending_at[char_count]);
        for prev in std::mem::take(finals) {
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

    fn nbest(mut self, limit: usize, lexicon: &dyn Lexicon) -> Vec<LatticePath> {
        let Some(eos) = self.eos else {
            return Vec::new();
        };
        let mut found = Vec::new();
        let mut visited = HashSet::new();
        let mut ranked = vec![false; self.states.len()];
        let mut agenda = BinaryHeap::new();
        let mut traces = vec![Trace {
            state: eos,
            next: 0,
            surface: std::rc::Rc::from(""),
        }];
        agenda.push(Reverse((self.states[eos].best_cost, false, eos, 0, 0)));

        while let Some(Reverse((estimate, off_best, current, trace, sibling))) = agenda.pop() {
            let tail = &traces[trace];
            // Only the next-best sibling is queued. This avoids cloning a
            // suffix and pushing every homophone for each partial path.
            if trace != 0 {
                let edges = &self.states[tail.state].incoming;
                if let Some(next) = edges.get(sibling + 1) {
                    let rank = estimate + next.cost - edges[sibling].cost;
                    agenda.push(Reverse((rank, true, next.prev, trace, sibling + 1)));
                }
            }
            if !visited.insert((current, tail.surface.clone())) {
                continue;
            }
            if current == 0 {
                let mut nodes = Vec::new();
                let mut cursor = trace;
                while traces[cursor].state != eos {
                    nodes.push(self.states[traces[cursor].state].node.to_public());
                    cursor = traces[cursor].next;
                }
                found.push(LatticePath {
                    surface: tail.surface.to_string(),
                    nodes,
                    total_cost: estimate,
                });
                if found.len() == limit {
                    break;
                }
                continue;
            }

            let state = &self.states[current];
            let next_trace = traces.len();
            let mut surface = String::with_capacity(state.node.surface.len() + tail.surface.len());
            surface.push_str(&state.node.surface);
            surface.push_str(&tail.surface);
            traces.push(Trace {
                state: current,
                next: trace,
                surface: surface.into(),
            });
            // Rank incoming edges only on the first expansion. At a fixed
            // node all prefix/word costs are constant across predecessors.
            if !self.all_at.is_empty() && current != eos && state.incoming.is_empty() {
                let edges = self.all_at[state.node.start]
                    .iter()
                    .map(|&prev| Incoming {
                        prev,
                        cost: i64::from(
                            lexicon.connection_cost(self.states[prev].node.rid, state.node.lid),
                        ),
                    })
                    .collect();
                self.states[current].incoming = edges;
            }
            if !ranked[current] {
                ranked[current] = true;
                let mut edges = std::mem::take(&mut self.states[current].incoming);
                let best = self.states[current].best_prev;
                for edge in &mut edges {
                    edge.cost += self.states[edge.prev].best_cost;
                }
                edges.sort_unstable_by_key(|edge| (edge.cost, edge.prev != best, edge.prev));
                let min = edges[0].cost;
                for edge in &mut edges {
                    edge.cost -= min;
                }
                self.states[current].incoming = edges;
            }
            agenda.push(Reverse((
                estimate,
                off_best,
                self.states[current].best_prev,
                next_trace,
                0,
            )));
        }
        found
    }
}

struct Trace {
    state: usize,
    next: usize,
    surface: std::rc::Rc<str>,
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

fn unknown(reading: &str, start: usize, end: usize, chars: usize, end_char: usize) -> Node<'_> {
    Node {
        start,
        end,
        end_char,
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

fn unvoice(ch: char) -> Option<char> {
    match ch {
        'ゔ' => Some('う'),
        'が' | 'ぎ' | 'ぐ' | 'げ' | 'ご' | 'ざ' | 'じ' | 'ず' | 'ぜ' | 'ぞ' | 'だ' | 'ぢ'
        | 'づ' | 'で' | 'ど' | 'ば' | 'び' | 'ぶ' | 'べ' | 'ぼ' => {
            char::from_u32(ch as u32 - 1)
        }
        'ぱ' | 'ぴ' | 'ぷ' | 'ぺ' | 'ぽ' => char::from_u32(ch as u32 - 2),
        _ => None,
    }
}
