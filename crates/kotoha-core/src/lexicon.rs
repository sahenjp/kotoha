//! Dictionary lookup and connection costs used by the conversion engine.

use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntryRef<'a> {
    pub surface: &'a str,
    pub lid: u16,
    pub rid: u16,
    pub cost: i16,
}

pub trait Lexicon: PrefixLookup {
    /// Visits entries whose reading is a nonempty prefix of `reading`.
    /// The callback receives the length of that prefix in UTF-8 bytes.
    fn for_each_prefix_match<'a, F>(&'a self, reading: &str, f: F)
    where
        Self: Sized,
        F: FnMut(usize, EntryRef<'a>);

    fn connection_cost(&self, left_rid: u16, right_lid: u16) -> i32;

    fn boundary_prefix_cost(&self, _lid: u16) -> i32 {
        0
    }

    fn boundary_suffix_cost(&self, _rid: u16) -> i32 {
        0
    }

    fn is_segment_boundary(&self, left_rid: u16, right_lid: u16) -> bool;
}

// The blanket implementation keeps dictionary adapters generic while allowing
// callers to pass different implementations to a session through dyn Lexicon.
#[doc(hidden)]
pub trait PrefixLookup {
    fn visit_prefix_matches<'a>(&'a self, reading: &str, f: &mut dyn FnMut(usize, EntryRef<'a>));
}

impl<T: Lexicon> PrefixLookup for T {
    fn visit_prefix_matches<'a>(&'a self, reading: &str, f: &mut dyn FnMut(usize, EntryRef<'a>)) {
        self.for_each_prefix_match(reading, f);
    }
}

#[derive(Debug)]
struct Entry {
    surface: String,
    lid: u16,
    rid: u16,
    cost: i16,
}

/// A small dictionary for tests and callers that already have entries in memory.
#[derive(Debug, Default)]
pub struct MemoryLexicon {
    entries: HashMap<String, Vec<Entry>>,
    longest_reading: usize,
    connections: HashMap<(u16, u16), i32>,
    prefixes: HashMap<u16, i32>,
    suffixes: HashMap<u16, i32>,
    boundaries: HashSet<(u16, u16)>,
}

impl MemoryLexicon {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds an entry and returns whether its reading was nonempty.
    pub fn insert(
        &mut self,
        reading: impl Into<String>,
        surface: impl Into<String>,
        lid: u16,
        rid: u16,
        cost: i16,
    ) -> bool {
        let reading = reading.into();
        if reading.is_empty() {
            return false;
        }
        self.longest_reading = self.longest_reading.max(reading.len());
        self.entries.entry(reading).or_default().push(Entry {
            surface: surface.into(),
            lid,
            rid,
            cost,
        });
        true
    }

    pub fn set_connection_cost(&mut self, left_rid: u16, right_lid: u16, cost: i32) {
        self.connections.insert((left_rid, right_lid), cost);
    }

    pub fn set_boundary_prefix_cost(&mut self, lid: u16, cost: i32) {
        self.prefixes.insert(lid, cost);
    }

    pub fn set_boundary_suffix_cost(&mut self, rid: u16, cost: i32) {
        self.suffixes.insert(rid, cost);
    }

    pub fn set_segment_boundary(&mut self, left_rid: u16, right_lid: u16, is_boundary: bool) {
        if is_boundary {
            self.boundaries.insert((left_rid, right_lid));
        } else {
            self.boundaries.remove(&(left_rid, right_lid));
        }
    }
}

impl Lexicon for MemoryLexicon {
    fn for_each_prefix_match<'a, F>(&'a self, reading: &str, mut f: F)
    where
        F: FnMut(usize, EntryRef<'a>),
    {
        for (start, ch) in reading.char_indices() {
            let end = start + ch.len_utf8();
            if end > self.longest_reading {
                break;
            }
            if let Some(entries) = self.entries.get(&reading[..end]) {
                for entry in entries {
                    f(
                        end,
                        EntryRef {
                            surface: &entry.surface,
                            lid: entry.lid,
                            rid: entry.rid,
                            cost: entry.cost,
                        },
                    );
                }
            }
        }
    }

    fn connection_cost(&self, left_rid: u16, right_lid: u16) -> i32 {
        self.connections
            .get(&(left_rid, right_lid))
            .copied()
            .unwrap_or_default()
    }

    fn boundary_prefix_cost(&self, lid: u16) -> i32 {
        self.prefixes.get(&lid).copied().unwrap_or_default()
    }

    fn boundary_suffix_cost(&self, rid: u16) -> i32 {
        self.suffixes.get(&rid).copied().unwrap_or_default()
    }

    fn is_segment_boundary(&self, left_rid: u16, right_lid: u16) -> bool {
        self.boundaries.contains(&(left_rid, right_lid))
    }
}
