mod compile;
mod format;
mod pattern;
mod sudachi;

use std::collections::VecDeque;
use std::fs::File;
use std::path::Path;

use bytemuck::{Pod, Zeroable};
#[cfg(unix)]
use memmap2::Advice;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};

pub use compile::{
    CompileStats, InputEntry, compile_from_entries, compile_mozc_and_sudachi_dir, compile_mozc_dir,
};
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
    trie_nodes_offset: usize,
    trie_edges_offset: usize,
    entries_offset: usize,
    surfaces_offset: usize,
    surfaces_len: usize,
    connection_offset: usize,
    boundary_prefix_offset: usize,
    boundary_suffix_offset: usize,
    segmenter_offset: usize,
    segmenter_len: usize,
    pos_size: usize,
    entry_count: usize,
    trie_node_count: usize,
    trie_edge_count: usize,
}

impl CompiledDict {
    pub fn open(path: &Path) -> Result<Self, DictError> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        #[cfg(unix)]
        let _ = mmap.advise(Advice::WillNeed);
        let header = validate_header(mmap.as_ref())?;
        let dict = Self::from_validated(Backing::Mmap(mmap), &header)?;
        #[cfg(unix)]
        dict.warm_hot_pages();
        Ok(dict)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, DictError> {
        let header = validate_header(&bytes)?;
        Self::from_validated(Backing::Bytes(bytes), &header)
    }

    fn from_validated(backing: Backing, header: &format::Header) -> Result<Self, DictError> {
        fn usize_field(value: u64) -> Result<usize, DictError> {
            usize::try_from(value).map_err(|_| DictError::InvalidFormatArithmetic)
        }

        let dict = Self {
            backing,
            trie_nodes_offset: usize_field(header.trie_nodes_offset)?,
            trie_edges_offset: usize_field(header.trie_edges_offset)?,
            entries_offset: usize_field(header.entries_offset)?,
            surfaces_offset: usize_field(header.surfaces_offset)?,
            surfaces_len: usize_field(header.surfaces_len)?,
            connection_offset: usize_field(header.connection_offset)?,
            boundary_prefix_offset: usize_field(header.boundary_prefix_offset)?,
            boundary_suffix_offset: usize_field(header.boundary_suffix_offset)?,
            segmenter_offset: usize_field(header.segmenter_offset)?,
            segmenter_len: usize_field(header.segmenter_len)?,
            pos_size: header.pos_size as usize,
            entry_count: header.entry_count as usize,
            trie_node_count: header.trie_node_count as usize,
            trie_edge_count: header.trie_edge_count as usize,
        };
        dict.validate_computed_sections()?;
        Ok(dict)
    }

    fn validate_computed_sections(&self) -> Result<(), DictError> {
        let len = self.bytes().len();
        let sections = [
            (
                "trie_nodes",
                self.trie_nodes_offset,
                self.trie_node_count
                    .checked_mul(TRIE_NODE_SIZE)
                    .ok_or(DictError::InvalidFormatArithmetic)?,
            ),
            (
                "trie_edges",
                self.trie_edges_offset,
                self.trie_edge_count
                    .checked_mul(TRIE_EDGE_SIZE)
                    .ok_or(DictError::InvalidFormatArithmetic)?,
            ),
            (
                "entries",
                self.entries_offset,
                self.entry_count
                    .checked_mul(PACKED_ENTRY_SIZE)
                    .ok_or(DictError::InvalidFormatArithmetic)?,
            ),
            ("surfaces", self.surfaces_offset, self.surfaces_len),
            (
                "connection",
                self.connection_offset,
                self.pos_size
                    .checked_mul(self.pos_size)
                    .and_then(|square| square.checked_mul(2))
                    .ok_or(DictError::InvalidFormatArithmetic)?,
            ),
            (
                "boundary_prefix",
                self.boundary_prefix_offset,
                self.pos_size
                    .checked_mul(2)
                    .ok_or(DictError::InvalidFormatArithmetic)?,
            ),
            (
                "boundary_suffix",
                self.boundary_suffix_offset,
                self.pos_size
                    .checked_mul(2)
                    .ok_or(DictError::InvalidFormatArithmetic)?,
            ),
            ("segmenter", self.segmenter_offset, self.segmenter_len),
        ];
        for (name, offset, section_len) in sections {
            let Some(end) = offset.checked_add(section_len) else {
                return Err(DictError::InvalidFormatArithmetic);
            };
            if end > len {
                return Err(DictError::SectionOutOfBounds(name));
            }
        }
        Ok(())
    }

    #[cfg(unix)]
    fn warm_hot_pages(&self) {
        fn touch_section(bytes: &[u8], offset: usize, len: usize) {
            let Some(end) = offset.checked_add(len).filter(|&end| end <= bytes.len()) else {
                return;
            };
            let mut cursor = offset;
            while cursor < end {
                std::hint::black_box(bytes[cursor]);
                let Some(next) = cursor.checked_add(4096) else {
                    break;
                };
                cursor = next;
            }
            if end > offset {
                std::hint::black_box(bytes[end - 1]);
            }
        }

        let Some(pos_square) = self.pos_size.checked_mul(self.pos_size) else {
            return;
        };
        let sections = [
            (
                self.trie_nodes_offset,
                self.trie_node_count.saturating_mul(TRIE_NODE_SIZE),
            ),
            (
                self.trie_edges_offset,
                self.trie_edge_count.saturating_mul(TRIE_EDGE_SIZE),
            ),
            (self.connection_offset, pos_square.saturating_mul(2)),
            (self.boundary_prefix_offset, self.pos_size.saturating_mul(2)),
            (self.boundary_suffix_offset, self.pos_size.saturating_mul(2)),
            (self.segmenter_offset, self.segmenter_len),
        ];
        let bytes = self.bytes();
        for (offset, len) in sections {
            touch_section(bytes, offset, len);
        }
    }

    fn bytes(&self) -> &[u8] {
        self.backing.as_bytes()
    }

    pub fn for_each_prefix_match<'a, F>(&'a self, reading: &str, mut f: F)
    where
        F: FnMut(usize, EntryRef<'a>),
    {
        let Some(mut node) = self.node(0) else { return };
        for (byte_index, ch) in reading.char_indices() {
            let Some(child_index) = self.find_child(node, u32::from(ch)) else {
                return;
            };
            let Some(child) = self.node(child_index) else {
                return;
            };
            node = child;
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
        if child_end > self.trie_edge_count {
            return Vec::new();
        }

        let prefix_chars = prefix.chars().count();
        let max_depth = prefix_chars.saturating_add(18);
        let mut queue = VecDeque::new();
        for edge_index in child_start..child_end {
            // In FIFO BFS, children beyond `max_nodes` total can never be visited.
            if queue.len() >= max_nodes {
                break;
            }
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
            let reading_chars = reading.chars().count();
            if reading_chars <= max_depth {
                self.for_each_entry_at_node(node, |entry| {
                    if !entry.surface.is_empty() {
                        predictions.push(PrefixPrediction {
                            reading: reading.clone(),
                            surface: entry.surface.to_owned(),
                            cost: entry.cost,
                        });
                    }
                });
            }
            if reading_chars >= max_depth || visited.saturating_add(queue.len()) >= max_nodes {
                continue;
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
            if end > self.trie_edge_count {
                continue;
            }
            for edge_index in start..end {
                if visited.saturating_add(queue.len()) >= max_nodes {
                    break;
                }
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
        let pos_size = self.pos_size;
        if usize::from(left_rid) >= pos_size || usize::from(right_lid) >= pos_size {
            return i32::MAX;
        }
        let index = usize::from(left_rid) * pos_size + usize::from(right_lid);
        let offset = self.connection_offset + index * 2;
        let bytes = self.bytes();
        i32::from(i16::from_le_bytes([bytes[offset], bytes[offset + 1]]))
    }

    pub fn boundary_prefix_cost(&self, lid: u16) -> i32 {
        self.boundary_cost(lid, self.boundary_prefix_offset)
    }

    pub fn boundary_suffix_cost(&self, rid: u16) -> i32 {
        self.boundary_cost(rid, self.boundary_suffix_offset)
    }

    pub fn is_segment_boundary(&self, left_rid: u16, right_lid: u16) -> bool {
        let pos_size = self.pos_size;
        if usize::from(left_rid) >= pos_size || usize::from(right_lid) >= pos_size {
            return true;
        }
        let index = usize::from(left_rid) * pos_size + usize::from(right_lid);
        let Some(bits) = slice_at(self.bytes(), self.segmenter_offset, self.segmenter_len) else {
            return true;
        };
        get_bit(bits, index).unwrap_or(true)
    }

    pub fn pos_size(&self) -> usize {
        self.pos_size
    }

    pub fn entry_count(&self) -> usize {
        self.entry_count
    }

    fn boundary_cost(&self, id: u16, section_offset: usize) -> i32 {
        if usize::from(id) >= self.pos_size {
            return 0;
        }
        let offset = section_offset + usize::from(id) * 2;
        let bytes = self.bytes();
        i32::from(i16::from_le_bytes([bytes[offset], bytes[offset + 1]]))
    }

    fn node(&self, index: usize) -> Option<NodeView> {
        if index >= self.trie_node_count {
            return None;
        }
        let offset = self.trie_nodes_offset + index * TRIE_NODE_SIZE;
        let bytes = self.bytes();
        Some(NodeView {
            child_start: read_u32(bytes, offset)?,
            child_len: read_u32(bytes, offset + 4)?,
            entry_start: read_u32(bytes, offset + 8)?,
            entry_len: read_u32(bytes, offset + 12)?,
        })
    }

    fn edge(&self, index: usize) -> Option<EdgeView> {
        if index >= self.trie_edge_count {
            return None;
        }
        let offset = self.trie_edges_offset + index * TRIE_EDGE_SIZE;
        let bytes = self.bytes();
        Some(EdgeView {
            key: read_u32(bytes, offset)?,
            child: read_u32(bytes, offset + 4)?,
        })
    }

    fn find_child(&self, node: NodeView, key: u32) -> Option<usize> {
        let child_start = usize::try_from(node.child_start).ok()?;
        let child_len = usize::try_from(node.child_len).ok()?;
        if child_start.checked_add(child_len)? > self.trie_edge_count {
            return None;
        }
        if child_len <= 12 {
            for offset in 0..child_len {
                let edge = self.edge(child_start + offset)?;
                if key == edge.key {
                    return usize::try_from(edge.child).ok();
                }
                if key < edge.key {
                    break;
                }
            }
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
        if entry_end > self.entry_count || entry_len == 0 {
            return;
        }
        // Header validation bounds both sections. Check the entry range
        // once per trie node, then decode fixed-size records.
        let bytes = self.bytes();
        let begin = self.entries_offset + entry_start * PACKED_ENTRY_SIZE;
        let end = self.entries_offset + entry_end * PACKED_ENTRY_SIZE;
        let section = &bytes[self.surfaces_offset..self.surfaces_offset + self.surfaces_len];
        // SAFETY: validate_header checks UTF-8 across this entire section.
        // str::get below also checks individual offsets and character boundaries.
        let surfaces = unsafe { std::str::from_utf8_unchecked(section) };
        for raw in bytes[begin..end].as_chunks::<PACKED_ENTRY_SIZE>().0 {
            let start = read_u32(raw, 0).unwrap() as usize;
            let len = usize::from(read_u16(raw, 4).unwrap());
            let Some(surface) = surfaces.get(start..start.saturating_add(len)) else {
                continue;
            };
            f(EntryRef {
                surface,
                lid: read_u16(raw, 6).unwrap(),
                rid: read_u16(raw, 8).unwrap(),
                cost: read_i16(raw, 10).unwrap(),
            });
        }
    }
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
            InputEntry::new("よろしくえもじ", "😊", 0, 0, 50),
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
        assert_eq!(surfaces, ["😊", "※", "よろしくお願いします", "宜しく"]);
        assert!(
            predictions
                .iter()
                .all(|prediction| prediction.reading.len() > "よろし".len())
        );
        assert!(
            !surfaces.contains(&"喜"),
            "exact prefix matches are excluded"
        );
        assert!(surfaces.contains(&"※"), "pure symbols are included");
        assert!(surfaces.contains(&"😊"), "emoji are included");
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

    #[test]
    fn prefix_predictions_cap_bfs_queue_to_max_nodes() {
        let mut entries = Vec::new();
        for ch in 'あ'..='ん' {
            entries.push(InputEntry::new(
                format!("か{ch}"),
                format!("候補{ch}"),
                0,
                0,
                10,
            ));
            entries.push(InputEntry::new(
                format!("か{ch}い"),
                format!("深{ch}"),
                0,
                0,
                1,
            ));
        }
        let pos_size = 1;
        let zeros = vec![0; pos_size];
        let matrix = vec![0; pos_size * pos_size];
        let segmenter = vec![true; pos_size * pos_size];
        let bytes = compile_from_entries(&entries, pos_size, &matrix, &zeros, &zeros, &segmenter)
            .expect("wide fixture compiles");
        let dict = CompiledDict::from_bytes(bytes).expect("wide fixture opens");
        let predictions = dict.predict_prefix("か", 100, 3);
        assert_eq!(predictions.len(), 3);
        assert!(predictions.iter().all(|p| p.reading.chars().count() == 2));
    }
}
