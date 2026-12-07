//! Multi-tier context resolution for the hybrid conversion pipeline.
//!
//! The Rust-Mozc lattice and `libllama` verifier know nothing about the user;
//! this module is the only place where personal history and the active
//! application domain enter a conversion.
//!
//! Two rules keep the neural stage from undoing what the user taught:
//!
//! 1. **Verified spans are authoritative.** A history pair the interference
//!    guard accepted — `カナエ -> 佳苗` inside `かなえさんに`, but not inside
//!    `ゆめをかなえる` — is remembered as a byte range of the reading together
//!    with its surface. The pipeline renders those ranges from history and asks
//!    the model for everything else, so the model can never overwrite them.
//! 2. **Suppressed matches never reach the model.** `zenz-v3` was not trained
//!    on `<app:domain>` or `<ctx_rag>` markers, and it happily rewrites a
//!    proper noun back to the dictionary homophone. A suppressed match
//!    therefore produces no span, no dynamic entry and no prompt change: the
//!    speculative run stays byte-identical to a cold one.

use kotoha_context::history::{classify_match, normalize_reading};
use kotoha_context::{AppDomain, ContextError, HistoryDb, HistoryMatch, domain_dynamic_entries};
use kotoha_core::{DynamicEntry, HistoryBoosts};
use serde::Deserialize;

/// Hints requested from the history store per conversion.
const HINT_LIMIT: usize = 8;

/// One `reading -> surface` pair the caller remembers for this input.
#[derive(Debug, Clone, Deserialize)]
pub struct HistoryPair {
    pub reading: String,
    pub surface: String,
}

/// A history surface the interference guard accepted, and where it sits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedSpan {
    /// Byte offset of the first byte of the matched reading.
    pub start: usize,
    /// Byte offset one past the last byte of the matched reading.
    pub end: usize,
    /// Surface the user committed for that range.
    pub surface: String,
    /// History score that ranked the match.
    pub score: i32,
}

/// Everything the context tiers contribute to one conversion.
#[derive(Debug, Clone, Default)]
pub struct ContextHints {
    /// Curated domain entries merged with accepted history entries.
    pub dynamic_entries: Vec<DynamicEntry>,
    /// Word-cost adjustments for dictionary entries that already exist.
    pub history_boosts: HistoryBoosts,
    /// Accepted history spans, sorted by position and non-overlapping.
    pub spans: Vec<VerifiedSpan>,
}

impl ContextHints {
    /// Resolves the context tiers for one reading.
    ///
    /// `history` is seeded as corrections (`was_corrected = true`), so a pair
    /// the caller sent today outranks anything remembered earlier, and
    /// `app_domain` accepts the tags produced by the bench harness
    /// (`generic` falls back to [`AppDomain::General`]).
    ///
    /// The pairs are seeded *without* a commit-time context key. Their only
    /// context is `left_context`, which is also the current window the query
    /// scores affinity against; storing it would make every candidate a perfect
    /// affinity match and `rescues` would override the interference guard, so
    /// `ゆめをかなえる` would gain `佳苗`. With an empty key affinity stays `0`
    /// and [`classify_match`] alone decides.
    pub fn resolve(
        reading: &str,
        left_context: &str,
        app_domain: &str,
        history: &[HistoryPair],
    ) -> Result<Self, ContextError> {
        let domain = AppDomain::from_tag(app_domain);
        let target = normalize_reading(reading);
        let mut db = HistoryDb::open_in_memory()?;
        for pair in history {
            if pair.reading.trim().is_empty() || pair.surface.trim().is_empty() {
                continue;
            }
            db.record_commit(&pair.reading, &pair.surface, domain, "", true)?;
        }
        let hits = db.query_for_reading(&target, left_context, domain, HINT_LIMIT)?;
        let spans = verified_spans(&target, &hits.matches);
        let mut dynamic_entries = domain_dynamic_entries(domain);
        for entry in hits.dynamic_entries {
            match dynamic_entries.iter_mut().find(|existing| {
                existing.reading == entry.reading && existing.surface == entry.surface
            }) {
                Some(existing) => {
                    if entry.cost < existing.cost {
                        *existing = entry;
                    }
                }
                None => dynamic_entries.push(entry),
            }
        }
        Ok(Self {
            dynamic_entries,
            history_boosts: hits.history_boosts,
            spans,
        })
    }
}

/// Keeps the best-scoring accepted occurrences, dropping overlaps.
///
/// Two history surfaces can cover the same reading range when the user stored
/// the same person under two spellings; the higher score wins and the loser is
/// dropped so the reading is never rendered twice.
fn verified_spans(target: &str, matches: &[HistoryMatch]) -> Vec<VerifiedSpan> {
    let mut pooled: Vec<VerifiedSpan> = Vec::new();
    for hit in matches {
        if hit.reading.is_empty() {
            continue;
        }
        let Some(start) = accepted_occurrence(target, &hit.reading) else {
            continue;
        };
        pooled.push(VerifiedSpan {
            start,
            end: start + hit.reading.len(),
            surface: hit.surface.clone(),
            score: hit.score,
        });
    }
    pooled.sort_by(|left, right| {
        right
            .score
            .cmp(&left.score)
            .then_with(|| left.start.cmp(&right.start))
    });
    let mut spans: Vec<VerifiedSpan> = Vec::new();
    for span in pooled {
        let overlaps = spans
            .iter()
            .any(|kept| span.start < kept.end && kept.start < span.end);
        if !overlaps {
            spans.push(span);
        }
    }
    spans.sort_by_key(|span| span.start);
    spans
}

/// First occurrence of `needle` whose surroundings make it a word.
fn accepted_occurrence(target: &str, needle: &str) -> Option<usize> {
    target
        .match_indices(needle)
        .map(|(start, _)| start)
        .find(|&start| classify_match(target, start, start + needle.len()).is_accepted())
}

#[cfg(test)]
mod tests {
    use super::*;
    use kotoha_context::MatchKind;

    fn pair(reading: &str, surface: &str) -> HistoryPair {
        HistoryPair {
            reading: reading.to_owned(),
            surface: surface.to_owned(),
        }
    }

    #[test]
    fn accepted_history_becomes_a_span_at_its_reading_offset() {
        let hints = ContextHints::resolve(
            "カナエサンニヨロシク",
            "お世話になった",
            "generic",
            &[pair("カナエ", "佳苗")],
        )
        .expect("resolve");
        assert_eq!(hints.spans.len(), 1);
        assert_eq!(hints.spans[0].start, 0);
        assert_eq!(hints.spans[0].end, "かなえ".len());
        assert_eq!(hints.spans[0].surface, "佳苗");
    }

    #[test]
    fn inflected_verb_stem_is_suppressed_and_yields_no_span() {
        let hints = ContextHints::resolve(
            "ユメヲカナエル",
            "いつか必ず",
            "generic",
            &[pair("カナエ", "佳苗")],
        )
        .expect("resolve");
        assert!(hints.spans.is_empty());
        assert!(hints.dynamic_entries.is_empty());
        assert!(hints.history_boosts.is_empty());
    }

    #[test]
    fn date_correction_survives_as_a_multi_character_span() {
        let hints = ContextHints::resolve(
            "イチガツツイタチニツクヨウニタノム",
            "年賀状は",
            "generic",
            &[pair("イチガツツイタチ", "1月1日")],
        )
        .expect("resolve");
        assert_eq!(hints.spans.len(), 1);
        assert_eq!(hints.spans[0].surface, "1月1日");
        assert_eq!(hints.spans[0].end, "いちがつついたち".len());
    }

    #[test]
    fn domain_entries_follow_the_app_domain_and_generic_stays_cold() {
        let code = ContextHints::resolve("ギットデ", "", "code", &[]).expect("resolve");
        assert!(
            code.dynamic_entries
                .iter()
                .any(|entry| entry.surface == "Git")
        );
        assert!(code.spans.is_empty());
        for cold in ["generic", "browser", ""] {
            let hints = ContextHints::resolve("ギットデ", "", cold, &[]).expect("resolve");
            assert!(hints.dynamic_entries.is_empty(), "{cold}");
            assert!(hints.spans.is_empty(), "{cold}");
        }
    }

    #[test]
    fn overlapping_surfaces_keep_only_the_higher_score() {
        let target = "かなえ";
        let matches = vec![
            HistoryMatch {
                reading: "かなえ".to_owned(),
                surface: "佳苗".to_owned(),
                score: 40,
                kind: MatchKind::Exact,
                affinity: 0,
            },
            HistoryMatch {
                reading: "かなえ".to_owned(),
                surface: "香苗".to_owned(),
                score: 12,
                kind: MatchKind::Exact,
                affinity: 0,
            },
        ];
        let spans = verified_spans(target, &matches);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].surface, "佳苗");
    }

    #[test]
    fn empty_history_and_empty_reading_stay_cold() {
        let hints = ContextHints::resolve("", "", "chat", &[]).expect("resolve");
        assert!(hints.spans.is_empty());
        let hints = ContextHints::resolve("かなえ", "", "chat", &[pair("", "佳苗")]).expect("resolve");
        assert!(hints.spans.is_empty());
    }
}
