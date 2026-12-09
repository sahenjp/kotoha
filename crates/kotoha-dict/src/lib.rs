mod compile;
mod format;
mod pattern;

use std::collections::VecDeque;
use std::fs::File;
use std::path::Path;

use bytemuck::{Pod, Zeroable};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};

pub use compile::{CompileStats, InputEntry, compile_from_entries, compile_mozc_dir};
use format::{
    PACKED_ENTRY_SIZE, TRIE_EDGE_SIZE, TRIE_NODE_SIZE, get_bit, read_i16, read_u16, read_u32,
    slice_at, validate_header,
};

#[derive(Debug, thiserror::Error)]
pub enum DictError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid dictionary magic")]
    InvalidMagic,
    #[error("unsupported dictionary version {0}")]
    UnsupportedVersion(u16),
    #[error("invalid dictionary header size {0}")]
    InvalidHeaderSize(u16),
    #[error("invalid dictionary header")]
    InvalidHeader,
    #[error("truncated dictionary: buffer is {actual} bytes, header expects {expected} bytes")]
    Truncated { actual: u64, expected: u64 },
    #[error("dictionary section {0} is out of bounds")]
    SectionOutOfBounds(&'static str),
    #[error("dictionary section {section} has length {actual}, expected {expected}")]
    SectionLengthMismatch {
        section: &'static str,
        actual: u64,
        expected: u64,
    },
    #[error("dictionary section {0} is not 8-byte aligned")]
    SectionAlignment(&'static str),
    #[error("dictionary sections overlap or are out of order")]
    SectionOrdering,
    #[error("dictionary format arithmetic overflow")]
    InvalidFormatArithmetic,
    #[error("invalid dictionary data: {0}")]
    InvalidData(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntryRef<'a> {
    pub surface: &'a str,
    pub lid: u16,
    pub rid: u16,
    pub cost: i16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixPrediction {
    pub reading: String,
    pub surface: String,
    pub cost: i16,
}

enum Backing {
    Mmap(Mmap),
    Bytes(Vec<u8>),
}

impl Backing {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Mmap(mmap) => mmap.as_ref(),
            Self::Bytes(bytes) => bytes.as_slice(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct NodeView {
    child_start: u32,
    child_len: u32,
    entry_start: u32,
    entry_len: u32,
}

#[derive(Debug, Clone, Copy)]
struct EdgeView {
    key: u32,
    child: u32,
}

pub struct CompiledDict {
    backing: Backing,
    header: format::Header,
}

impl CompiledDict {
    pub fn open(path: &Path) -> Result<Self, DictError> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        let header = validate_header(mmap.as_ref())?;
        Ok(Self {
            backing: Backing::Mmap(mmap),
            header,
        })
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, DictError> {
        let header = validate_header(&bytes)?;
        Ok(Self {
            backing: Backing::Bytes(bytes),
            header,
        })
    }

    fn bytes(&self) -> &[u8] {
        self.backing.as_bytes()
    }

    pub fn for_each_prefix_match<'a, F>(&'a self, reading: &str, mut f: F)
    where
        F: FnMut(usize, EntryRef<'a>),
    {
        let mut node_index = 0_usize;
        for (byte_index, ch) in reading.char_indices() {
            let Some(node) = self.node(node_index) else {
                return;
            };
            let Some(child_index) = self.find_child(node, u32::from(ch)) else {
                return;
            };
            node_index = child_index;
            let Some(node) = self.node(node_index) else {
                return;
            };
            let byte_end = byte_index + ch.len_utf8();
            self.for_each_entry_at_node(node, |entry| f(byte_end, entry));
        }
    }

    pub fn exact_lookup<'a>(&'a self, reading: &str) -> Vec<EntryRef<'a>> {
        let mut node_index = 0_usize;
        for ch in reading.chars() {
            let Some(node) = self.node(node_index) else {
                return Vec::new();
            };
            let Some(child_index) = self.find_child(node, u32::from(ch)) else {
                return Vec::new();
            };
            node_index = child_index;
        }
        let mut out = Vec::new();
        if let Some(node) = self.node(node_index) {
            self.for_each_entry_at_node(node, |entry| out.push(entry));
        }
        out
    }

    pub fn predict_prefix(
        &self,
        prefix: &str,
        max_results: usize,
        max_nodes: usize,
    ) -> Vec<PrefixPrediction> {
        if prefix.is_empty() || max_results == 0 || max_nodes == 0 {
            return Vec::new();
        }
        let mut node_index = 0_usize;
        for ch in prefix.chars() {
            let Some(node) = self.node(node_index) else {
                return Vec::new();
            };
            let Some(child_index) = self.find_child(node, u32::from(ch)) else {
                return Vec::new();
            };
            node_index = child_index;
        }
        let Some(prefix_node) = self.node(node_index) else {
            return Vec::new();
        };
        let Some(child_start) = usize::try_from(prefix_node.child_start).ok() else {
            return Vec::new();
        };
        let Some(child_len) = usize::try_from(prefix_node.child_len).ok() else {
            return Vec::new();
        };
        let Some(child_end) = child_start.checked_add(child_len) else {
            return Vec::new();
        };
        if child_end > self.header.trie_edge_count as usize {
            return Vec::new();
        }

        let prefix_chars = prefix.chars().count();
        let mut queue = VecDeque::new();
        for edge_index in child_start..child_end {
            let Some(edge) = self.edge(edge_index) else {
                continue;
            };
            let Some(ch) = char::from_u32(edge.key) else {
                continue;
            };
            let Ok(child) = usize::try_from(edge.child) else {
                continue;
            };
            let mut reading = prefix.to_owned();
            reading.push(ch);
            queue.push_back((child, reading));
        }

        let mut predictions = Vec::new();
        let mut visited = 0_usize;
        while let Some((index, reading)) = queue.pop_front() {
            if visited >= max_nodes {
                break;
            }
            visited += 1;
            let Some(node) = self.node(index) else {
                continue;
            };
            if reading.chars().count() <= prefix_chars + 18 {
                self.for_each_entry_at_node(node, |entry| {
                    if !entry.surface.is_empty() && !is_pure_punctuation_or_symbol(entry.surface) {
                        predictions.push(PrefixPrediction {
                            reading: reading.clone(),
                            surface: entry.surface.to_owned(),
                            cost: entry.cost,
                        });
                    }
                });
            }
            let Some(start) = usize::try_from(node.child_start).ok() else {
                continue;
            };
            let Some(len) = usize::try_from(node.child_len).ok() else {
                continue;
            };
            let Some(end) = start.checked_add(len) else {
                continue;
            };
            if end > self.header.trie_edge_count as usize {
                continue;
            }
            for edge_index in start..end {
                let Some(edge) = self.edge(edge_index) else {
                    continue;
                };
                let Some(ch) = char::from_u32(edge.key) else {
                    continue;
                };
                let Ok(child) = usize::try_from(edge.child) else {
                    continue;
                };
                let mut child_reading = reading.clone();
                child_reading.push(ch);
                queue.push_back((child, child_reading));
            }
        }

        predictions.sort_by(|left, right| {
            left.cost
                .cmp(&right.cost)
                .then_with(|| {
                    left.reading
                        .chars()
                        .count()
                        .cmp(&right.reading.chars().count())
                })
                .then_with(|| left.reading.cmp(&right.reading))
                .then_with(|| left.surface.cmp(&right.surface))
        });
        let mut deduped = Vec::new();
        for prediction in predictions {
            if deduped
                .iter()
                .any(|existing: &PrefixPrediction| existing.surface == prediction.surface)
            {
                continue;
            }
            deduped.push(prediction);
            if deduped.len() == max_results {
                break;
            }
        }
        deduped
    }

    pub fn connection_cost(&self, left_rid: u16, right_lid: u16) -> i32 {
        let pos_size = self.pos_size();
        if usize::from(left_rid) >= pos_size || usize::from(right_lid) >= pos_size {
            return i32::MAX;
        }
        let Some(index) = usize::from(left_rid)
            .checked_mul(pos_size)
            .and_then(|row| row.checked_add(usize::from(right_lid)))
        else {
            return i32::MAX;
        };
        let Some(offset) = usize::try_from(self.header.connection_offset)
            .ok()
            .and_then(|base| base.checked_add(index.checked_mul(2)?))
        else {
            return i32::MAX;
        };
        read_i16(self.bytes(), offset).map_or(i32::MAX, i32::from)
    }

    pub fn boundary_prefix_cost(&self, lid: u16) -> i32 {
        self.boundary_cost(lid, self.header.boundary_prefix_offset)
    }

    pub fn boundary_suffix_cost(&self, rid: u16) -> i32 {
        self.boundary_cost(rid, self.header.boundary_suffix_offset)
    }

    pub fn is_segment_boundary(&self, left_rid: u16, right_lid: u16) -> bool {
        let pos_size = self.pos_size();
        if usize::from(left_rid) >= pos_size || usize::from(right_lid) >= pos_size {
            return true;
        }
        let Some(index) = usize::from(left_rid)
            .checked_mul(pos_size)
            .and_then(|row| row.checked_add(usize::from(right_lid)))
        else {
            return true;
        };
        let Some(start) = usize::try_from(self.header.segmenter_offset).ok() else {
            return true;
        };
        let Some(len) = usize::try_from(self.header.segmenter_len).ok() else {
            return true;
        };
        let Some(bits) = slice_at(self.bytes(), start, len) else {
            return true;
        };
        get_bit(bits, index).unwrap_or(true)
    }

    pub fn pos_size(&self) -> usize {
        self.header.pos_size as usize
    }

    pub fn entry_count(&self) -> usize {
        self.header.entry_count as usize
    }

    fn boundary_cost(&self, id: u16, section_offset: u64) -> i32 {
        if usize::from(id) >= self.pos_size() {
            return 0;
        }
        let Some(offset) = usize::try_from(section_offset)
            .ok()
            .and_then(|base| base.checked_add(usize::from(id) * 2))
        else {
            return 0;
        };
        read_i16(self.bytes(), offset).map_or(0, i32::from)
    }

    fn node(&self, index: usize) -> Option<NodeView> {
        if index >= self.header.trie_node_count as usize {
            return None;
        }
        let base = usize::try_from(self.header.trie_nodes_offset).ok()?;
        let offset = base.checked_add(index.checked_mul(TRIE_NODE_SIZE)?)?;
        let bytes = self.bytes();
        Some(NodeView {
            child_start: read_u32(bytes, offset)?,
            child_len: read_u32(bytes, offset.checked_add(4)?)?,
            entry_start: read_u32(bytes, offset.checked_add(8)?)?,
            entry_len: read_u32(bytes, offset.checked_add(12)?)?,
        })
    }

    fn edge(&self, index: usize) -> Option<EdgeView> {
        if index >= self.header.trie_edge_count as usize {
            return None;
        }
        let base = usize::try_from(self.header.trie_edges_offset).ok()?;
        let offset = base.checked_add(index.checked_mul(TRIE_EDGE_SIZE)?)?;
        let bytes = self.bytes();
        Some(EdgeView {
            key: read_u32(bytes, offset)?,
            child: read_u32(bytes, offset.checked_add(4)?)?,
        })
    }

    fn find_child(&self, node: NodeView, key: u32) -> Option<usize> {
        let child_start = usize::try_from(node.child_start).ok()?;
        let child_len = usize::try_from(node.child_len).ok()?;
        if child_start.checked_add(child_len)? > self.header.trie_edge_count as usize {
            return None;
        }
        let mut low = 0_usize;
        let mut high = child_len;
        while low < high {
            let middle = low + (high - low) / 2;
            let edge = self.edge(child_start + middle)?;
            if key < edge.key {
                high = middle;
            } else if key > edge.key {
                low = middle + 1;
            } else {
                return usize::try_from(edge.child).ok();
            }
        }
        None
    }

    fn for_each_entry_at_node<'a, F>(&'a self, node: NodeView, mut f: F)
    where
        F: FnMut(EntryRef<'a>),
    {
        let Some(entry_start) = usize::try_from(node.entry_start).ok() else {
            return;
        };
        let Some(entry_len) = usize::try_from(node.entry_len).ok() else {
            return;
        };
        let Some(entry_end) = entry_start.checked_add(entry_len) else {
            return;
        };
        if entry_end > self.header.entry_count as usize {
            return;
        }
        for index in entry_start..entry_end {
            if let Some(entry) = self.entry(index) {
                f(entry);
            }
        }
    }

    fn entry(&self, index: usize) -> Option<EntryRef<'_>> {
        let base = usize::try_from(self.header.entries_offset).ok()?;
        let offset = base.checked_add(index.checked_mul(PACKED_ENTRY_SIZE)?)?;
        let bytes = self.bytes();
        let surface_off = usize::try_from(read_u32(bytes, offset)?).ok()?;
        let surface_len = usize::from(read_u16(bytes, offset.checked_add(4)?)?);
        let lid = read_u16(bytes, offset.checked_add(6)?)?;
        let rid = read_u16(bytes, offset.checked_add(8)?)?;
        let cost = read_i16(bytes, offset.checked_add(10)?)?;
        let surfaces_base = usize::try_from(self.header.surfaces_offset).ok()?;
        let surface_start = surfaces_base.checked_add(surface_off)?;
        let surface_bytes = slice_at(bytes, surface_start, surface_len)?;
        let surface = std::str::from_utf8(surface_bytes).unwrap_or("");
        Some(EntryRef {
            surface,
            lid,
            rid,
            cost,
        })
    }
}

fn is_pure_punctuation_or_symbol(surface: &str) -> bool {
    surface.chars().all(|ch| {
        !ch.is_alphanumeric()
            && !('\u{3040}'..='\u{30ff}').contains(&ch)
            && !('\u{3400}'..='\u{9fff}').contains(&ch)
    })
}

pub type DictionaryMap = Mmap;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct DictionaryHeader {
    pub magic: [u8; 8],
    pub version: u16,
    pub flags: u16,
    pub entry_count: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DictionaryEntry {
    pub reading: String,
    pub surface: String,
    pub cost: i16,
}

impl DictionaryEntry {
    pub fn new(reading: impl Into<String>, surface: impl Into<String>, cost: i16) -> Self {
        Self {
            reading: reading.into(),
            surface: surface.into(),
            cost,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum DictionaryError {
    #[error("dictionary entry is missing a reading")]
    MissingReading,
}

#[derive(Debug, Default)]
pub struct InMemoryDictionary {
    entries: Vec<DictionaryEntry>,
}

impl InMemoryDictionary {
    pub fn add_entry(&mut self, entry: DictionaryEntry) -> Result<(), DictionaryError> {
        if entry.reading.is_empty() {
            return Err(DictionaryError::MissingReading);
        }
        self.entries.push(entry);
        Ok(())
    }

    pub fn lookup(&self, reading: &str) -> impl Iterator<Item = &DictionaryEntry> {
        self.entries
            .iter()
            .filter(move |entry| entry.reading == reading)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn compiled_dict_is_send_and_sync() {
        assert_send_sync::<CompiledDict>();
    }

    #[test]
    fn in_memory_lookups_match_reading() {
        let mut dictionary = InMemoryDictionary::default();
        dictionary
            .add_entry(DictionaryEntry::new("こんにちは", "今日は", 100))
            .expect("valid entry");

        let matches: Vec<_> = dictionary.lookup("こんにちは").collect();
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].surface, "今日は");
    }

    #[test]
    fn in_memory_empty_reading_is_rejected() {
        let mut dictionary = InMemoryDictionary::default();
        let result = dictionary.add_entry(DictionaryEntry::new("", "surface", 0));
        assert!(matches!(result, Err(DictionaryError::MissingReading)));
    }
    fn prediction_fixture() -> CompiledDict {
        let entries = vec![
            InputEntry::new("よろし", "喜", 0, 0, 10),
            InputEntry::new("よろしく", "宜しく", 0, 0, 2_000),
            InputEntry::new(
                "よろしくおねがいします",
                "よろしくお願いします",
                0,
                0,
                1_000,
            ),
            InputEntry::new("よろしくきごう", "※", 0, 0, 100),
        ];
        let pos_size = 1;
        let zeros = vec![0; pos_size];
        let matrix = vec![0; pos_size * pos_size];
        let segmenter = vec![true; pos_size * pos_size];
        let bytes = compile_from_entries(&entries, pos_size, &matrix, &zeros, &zeros, &segmenter)
            .expect("fixture compiles");
        CompiledDict::from_bytes(bytes).expect("fixture opens")
    }

    #[test]
    fn prefix_predictions_are_strictly_longer_and_cost_sorted() {
        let dict = prediction_fixture();
        let predictions = dict.predict_prefix("よろし", 8, 384);
        let surfaces: Vec<_> = predictions
            .iter()
            .map(|prediction| prediction.surface.as_str())
            .collect();
        assert_eq!(surfaces, ["よろしくお願いします", "宜しく"]);
        assert!(
            predictions
                .iter()
                .all(|prediction| prediction.reading.len() > "よろし".len())
        );
        assert!(
            !surfaces.contains(&"喜"),
            "exact prefix matches are excluded"
        );
        assert!(!surfaces.contains(&"※"), "pure symbols are excluded");
    }

    #[test]
    fn prefix_predictions_respect_limits_and_empty_inputs() {
        let dict = prediction_fixture();
        assert_eq!(dict.predict_prefix("よろし", 1, 384).len(), 1);
        assert!(dict.predict_prefix("", 4, 384).is_empty());
        assert!(dict.predict_prefix("よろし", 0, 384).is_empty());
        assert!(dict.predict_prefix("よろし", 4, 0).is_empty());
        let one_node = dict.predict_prefix("よろし", 8, 1);
        assert_eq!(
            one_node
                .iter()
                .map(|prediction| prediction.surface.as_str())
                .collect::<Vec<_>>(),
            ["宜しく"]
        );
        assert!(dict.predict_prefix("存在しない", 4, 384).is_empty());
    }
}
