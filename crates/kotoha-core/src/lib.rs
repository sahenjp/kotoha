pub mod embedding;
pub mod lattice;
pub mod lexicon;
pub mod live;
pub mod romaji;
pub mod segmenter;
pub mod typo;

pub use embedding::{EMBED_DIM, EmbeddingPredictor, PredictedCompletion};
pub use lattice::{
    ConvertOptions, DynamicEntry, HistoryBoosts, Lattice, LatticeDag, LatticeDagEdge,
    LatticeDagNode, LatticeNode, LatticePath,
};
pub use lexicon::{EntryRef, Lexicon, MemoryLexicon};
pub use live::{CommitResult, LiveSession, SessionMode, SessionOptions, SessionView};
pub use romaji::{
    EnglishDetector, RomajiOptions, hira_to_kata, kata_to_hira, romaji_to_hiragana,
    romaji_to_hiragana_with_options, to_fullwidth, to_halfwidth,
};

pub use segmenter::{
    Segment, SegmentCandidates, align_surface_segments, segment_candidates, segment_path,
};
pub use typo::{generate_kana_typo_candidates, normalize_romaji_typos};

use kotoha_dict::InMemoryDictionary;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversionCandidate {
    pub reading: String,
    pub surface: String,
    pub cost: i16,
}

pub struct Converter {
    dictionary: InMemoryDictionary,
}

impl Converter {
    pub fn new(dictionary: InMemoryDictionary) -> Self {
        Self { dictionary }
    }

    pub fn convert(&self, reading: &str) -> Vec<ConversionCandidate> {
        let mut candidates: Vec<_> = self
            .dictionary
            .lookup(reading)
            .map(|entry| ConversionCandidate {
                reading: entry.reading.clone(),
                surface: entry.surface.clone(),
                cost: entry.cost,
            })
            .collect();
        candidates.sort_by_key(|candidate| candidate.cost);
        candidates
    }

    pub fn convert_json(&self, reading: &str) -> serde_json::Result<String> {
        serde_json::to_string(&self.convert(reading))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kotoha_dict::DictionaryEntry;

    #[test]
    fn converts_entries_to_sorted_candidates() {
        let mut dictionary = InMemoryDictionary::default();
        dictionary
            .add_entry(DictionaryEntry::new("きょう", "京", 200))
            .expect("valid entry");
        dictionary
            .add_entry(DictionaryEntry::new("きょう", "今日", 100))
            .expect("valid entry");

        let converter = Converter::new(dictionary);
        let candidates = converter.convert("きょう");
        assert_eq!(candidates[0].surface, "今日");
        assert_eq!(candidates[1].surface, "京");
    }

    #[test]
    fn conversion_can_be_serialized() {
        let converter = Converter::new(InMemoryDictionary::default());
        assert_eq!(converter.convert_json("ない").expect("valid json"), "[]");
    }
}
