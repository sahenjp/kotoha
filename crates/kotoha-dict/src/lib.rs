use bytemuck::{Pod, Zeroable};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};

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

    #[test]
    fn lookups_match_reading() {
        let mut dictionary = InMemoryDictionary::default();
        dictionary
            .add_entry(DictionaryEntry::new("こんにちは", "今日は", 100))
            .expect("valid entry");

        let matches: Vec<_> = dictionary.lookup("こんにちは").collect();
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].surface, "今日は");
    }

    #[test]
    fn empty_reading_is_rejected() {
        let mut dictionary = InMemoryDictionary::default();
        let result = dictionary.add_entry(DictionaryEntry::new("", "surface", 0));
        assert!(matches!(result, Err(DictionaryError::MissingReading)));
    }
}
