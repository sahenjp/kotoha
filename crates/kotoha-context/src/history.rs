//! Personal history and correction memory backed by SQLite.
//!
//! The store answers one question: "given the reading the user is typing right
//! now and the text around it, which remembered surfaces deserve a boost?"
//!
//! Two properties matter more than recall:
//!
//! 1. **Corrections win.** A surface the user explicitly corrected is stored
//!    with a higher weight, a higher score and a cheaper dynamic entry.
//! 2. **No interference.** A remembered proper noun must never hijack a verb
//!    stem. `カナエ -> 佳苗` fires for `かなえさんにれんらく` but must stay out
//!    of `ゆめをかなえる`; `アライ -> 荒井` fires for `あらいさん` but not for
//!    `ふくをあらい`. [`classify_match`] implements that judgement and
//!    [`HistoryDb::query_for_reading`] applies it per occurrence.

use std::collections::HashSet;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use kotoha_core::{DynamicEntry, HistoryBoosts, kata_to_hira};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};

use crate::{AppDomain, ContextError};

/// Separator used when persisting context tokens in one column.
const TOKEN_SEPARATOR: &str = "\u{1f}";
/// Number of trailing context tokens kept for affinity scoring.
const MAX_CONTEXT_TOKENS: usize = 8;
/// Affinity needed to override the interference guard.
const RESCUE_AFFINITY: i32 = 2;
/// Default number of hints surfaced to the converter.
const DEFAULT_MATCH_LIMIT: usize = 8;

const PRAGMAS: &str = "
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;
";

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS history_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reading_hira TEXT NOT NULL,
    surface TEXT NOT NULL,
    app_domain TEXT NOT NULL,
    context_key TEXT NOT NULL DEFAULT '',
    commit_count INTEGER NOT NULL DEFAULT 1,
    correction_count INTEGER NOT NULL DEFAULT 0,
    priority_weight INTEGER NOT NULL DEFAULT 1,
    first_seen_epoch INTEGER NOT NULL,
    last_seen_epoch INTEGER NOT NULL,
    UNIQUE (reading_hira, surface, app_domain)
);
CREATE INDEX IF NOT EXISTS idx_history_reading ON history_entries (reading_hira);
CREATE INDEX IF NOT EXISTS idx_history_weight
    ON history_entries (priority_weight DESC, commit_count DESC);
CREATE TABLE IF NOT EXISTS correction_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reading_hira TEXT NOT NULL,
    surface TEXT NOT NULL,
    app_domain TEXT NOT NULL,
    context_key TEXT NOT NULL DEFAULT '',
    created_epoch INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_correction_reading ON correction_events (reading_hira);
CREATE TABLE IF NOT EXISTS word_bigrams (
    prev_surface TEXT NOT NULL,
    next_reading TEXT NOT NULL,
    next_surface TEXT NOT NULL,
    domain TEXT NOT NULL,
    count INTEGER NOT NULL,
    last_used INTEGER NOT NULL,
    PRIMARY KEY (prev_surface, next_reading, next_surface, domain)
);
CREATE INDEX IF NOT EXISTS idx_bigrams_next_entry ON word_bigrams (next_reading, next_surface);
";

const UPSERT_ENTRY: &str = "
INSERT INTO history_entries (
    reading_hira, surface, app_domain, context_key,
    commit_count, correction_count, priority_weight,
    first_seen_epoch, last_seen_epoch
) VALUES (?1, ?2, ?3, ?4, 1, ?5, 1 + 2 * ?5, ?6, ?6)
ON CONFLICT (reading_hira, surface, app_domain) DO UPDATE SET
    commit_count = history_entries.commit_count + 1,
    correction_count = history_entries.correction_count + excluded.correction_count,
    priority_weight = 1 + 2 * (
        history_entries.correction_count + excluded.correction_count
    ),
    context_key = CASE
        WHEN excluded.context_key <> '' THEN excluded.context_key
        ELSE history_entries.context_key
    END,
    last_seen_epoch = excluded.last_seen_epoch
";

const INSERT_CORRECTION_EVENT: &str = "
INSERT INTO correction_events (
    reading_hira, surface, app_domain, context_key, created_epoch
) VALUES (?1, ?2, ?3, ?4, ?5)
";

const UPSERT_BIGRAM: &str = "
INSERT INTO word_bigrams (prev_surface, next_reading, next_surface, domain, count, last_used)
VALUES (?1, ?2, ?3, ?4, 1, ?5)
ON CONFLICT (prev_surface, next_reading, next_surface, domain) DO UPDATE SET
    count = word_bigrams.count + 1,
    last_used = excluded.last_used
";

const SELECT_CANDIDATES: &str = "
SELECT reading_hira, surface, app_domain, context_key,
       commit_count, correction_count, priority_weight
FROM history_entries
WHERE instr(?1, reading_hira) > 0
ORDER BY priority_weight DESC, correction_count DESC, commit_count DESC, last_seen_epoch DESC
LIMIT ?2
";

const SELECT_PREFIX_PREDICTIONS: &str = "
SELECT reading_hira, surface, app_domain, context_key,
       commit_count, correction_count, priority_weight
FROM history_entries
WHERE reading_hira > ?1 AND reading_hira < ?2
ORDER BY priority_weight DESC, commit_count DESC, last_seen_epoch DESC
LIMIT ?3
";

/// A single RAG hint handed to the neural/context layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RagHint {
    /// Normalized hiragana reading that matched.
    pub reading: String,
    /// Remembered surface.
    pub surface: String,
    /// Relative confidence: corrections, repetition, domain and context lift it.
    pub score: i32,
    /// Source tier; always `"history"` for entries produced by this module.
    pub source: String,
}

/// A phrase completion or next-word prediction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PredictionCandidate {
    /// Complete normalized hiragana reading of the prediction.
    pub reading: String,
    /// Surface presented to the user.
    pub surface: String,
    /// Confidence score; higher wins.
    pub score: i32,
    /// Prediction tier (`"history"`, `"bigram"` or `"builtin"`).
    pub source: &'static str,
}

/// How a stored reading was found inside the reading currently being typed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MatchKind {
    /// The whole reading equals the stored reading.
    Exact,
    /// Followed by an honorific such as `さん`, so it is a name.
    NominalSuffix,
    /// Followed by a particle, punctuation, ASCII or kanji: a clean word edge.
    ParticleBoundary,
    /// Followed by a verb ending (`る`, `ます`, ...): a verb stem, not a name.
    InflectionStem,
    /// Preceded by a case particle and nothing follows: likely a verb stem.
    AfterParticleStem,
    /// Buried inside a longer kana run on both sides.
    EmbeddedStem,
    /// The guard fired but remembered context supports the surface.
    ContextRescue,
}

impl MatchKind {
    /// Whether this judgement allows the surface into the lattice.
    pub fn is_accepted(self) -> bool {
        matches!(
            self,
            Self::Exact | Self::NominalSuffix | Self::ParticleBoundary | Self::ContextRescue
        )
    }
}

/// One accepted (or rescued) history hit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryMatch {
    /// Normalized hiragana reading.
    pub reading: String,
    /// Remembered surface.
    pub surface: String,
    /// Confidence score; higher wins.
    pub score: i32,
    /// Judgement that accepted the hit.
    pub kind: MatchKind,
    /// Number of shared context tokens with the current left context.
    pub affinity: i32,
}

/// Everything the converter needs from one lookup.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HistoryQueryResult {
    /// Runtime lattice entries; negative cost shortcuts the dictionary.
    pub dynamic_entries: Vec<DynamicEntry>,
    /// Per `(reading, surface)` word cost adjustments.
    pub history_boosts: HistoryBoosts,
    /// Compact hints for the neural layer.
    pub rag_hints: Vec<RagHint>,
    /// Accepted hits in descending score order.
    pub matches: Vec<HistoryMatch>,
    /// Number of candidates rejected by the interference guard.
    pub suppressed: usize,
}

/// A learned conversion and its usage counts in one application domain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LearnedEntry {
    pub reading: String,
    pub surface: String,
    pub domain: AppDomain,
    pub commit_count: i64,
    pub correction_count: i64,
    pub last_used: i64,
}

/// SQLite-backed personal history.
pub struct HistoryDb {
    conn: Connection,
}

/// One row of `history_entries` as read back for scoring.
struct Candidate {
    reading: String,
    surface: String,
    domain: AppDomain,
    context_key: String,
    commit_count: i64,
    correction_count: i64,
    priority_weight: i64,
}

impl HistoryDb {
    /// Opens (or creates) the history database at `path` in WAL mode.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ContextError> {
        let conn = Connection::open(path.as_ref())?;
        Self::initialize(conn, true)
    }

    /// In-memory database used by tests and ephemeral sessions.
    pub fn open_in_memory() -> Result<Self, ContextError> {
        let conn = Connection::open_in_memory()?;
        Self::initialize(conn, false)
    }

    fn initialize(conn: Connection, wal: bool) -> Result<Self, ContextError> {
        conn.busy_timeout(Duration::from_millis(500))?;
        if wal {
            conn.execute_batch(PRAGMAS)?;
        }
        conn.execute_batch(SCHEMA)?;
        Ok(Self { conn })
    }

    /// Records a committed conversion.
    ///
    /// `left_context` is the text that preceded the commit; only its content
    /// tokens are retained for affinity scoring. Corrections raise the stored
    /// priority so the next lookup prefers the corrected surface.
    pub fn record_commit(
        &mut self,
        reading: &str,
        surface: &str,
        app_domain: AppDomain,
        left_context: &str,
        was_corrected: bool,
    ) -> Result<(), ContextError> {
        self.record_commit_after(
            None,
            reading,
            surface,
            app_domain,
            left_context,
            was_corrected,
        )
    }

    pub(crate) fn record_commit_after(
        &mut self,
        previous_surface: Option<&str>,
        reading: &str,
        surface: &str,
        app_domain: AppDomain,
        left_context: &str,
        was_corrected: bool,
    ) -> Result<(), ContextError> {
        let reading_hira = normalize_reading(reading);
        let surface = surface.trim();
        if reading_hira.is_empty() || surface.is_empty() {
            return Ok(());
        }
        if !was_corrected && skip_uncorrected_commit(&reading_hira, surface) {
            return Ok(());
        }
        let context_key = context_tokens(left_context).join(TOKEN_SEPARATOR);
        let correction = i64::from(was_corrected);
        let now = epoch_seconds();
        let tx = self.conn.transaction()?;
        tx.execute(
            UPSERT_ENTRY,
            params![
                reading_hira,
                surface,
                app_domain.as_tag(),
                context_key,
                correction,
                now
            ],
        )?;
        if was_corrected {
            tx.execute(
                INSERT_CORRECTION_EVENT,
                params![reading_hira, surface, app_domain.as_tag(), context_key, now],
            )?;
        }
        if let Some(previous) = previous_surface
            .map(str::trim)
            .filter(|prev| !prev.is_empty())
        {
            tx.execute(
                UPSERT_BIGRAM,
                params![previous, reading_hira, surface, app_domain.as_tag(), now],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Looks up remembered surfaces for the reading being typed.
    ///
    /// A stored reading matches when it occurs as a substring, so
    /// `カナエ -> 佳苗` fires inside `かなえさんにれんらく` and
    /// `イチガツツイタチ -> 1月1日` fires inside `いちがつついたちに`.
    /// Every occurrence is checked by [`classify_match`]; a hit only survives
    /// when the surrounding kana make it a word rather than a verb stem.
    pub fn query_for_reading(
        &self,
        reading_hira: &str,
        left_context: &str,
        app_domain: AppDomain,
        limit: usize,
    ) -> Result<HistoryQueryResult, ContextError> {
        let target = normalize_reading(reading_hira);
        let tokens = context_tokens(left_context);
        let mut result = HistoryQueryResult::default();
        let limit = if limit == 0 {
            DEFAULT_MATCH_LIMIT
        } else {
            limit
        };
        if target.is_empty() {
            return Ok(result);
        }

        let candidates = self.candidates(&target, limit)?;
        let mut accepted = Vec::new();
        for candidate in candidates {
            if candidate.reading.is_empty()
                || (candidate.correction_count == 0
                    && (candidate.reading.chars().count() <= 1
                        || is_protected_aizuchi_mismatch(&candidate.reading, &candidate.surface)))
            {
                continue;
            }
            let affinity = affinity_score(&candidate.context_key, &tokens);
            // Boosts and neural hints have no position. A single safe match
            // cannot authorize a rewrite inside another word in the same input.
            let mut accepted_kind = None;
            let mut saw_guard = false;
            let mut embedded = false;
            for (start, _) in target.char_indices() {
                if !target[start..].starts_with(&candidate.reading) {
                    continue;
                }
                let kind = classify_match(&target, start, start + candidate.reading.len());
                if kind.is_accepted() {
                    accepted_kind.get_or_insert(kind);
                } else {
                    saw_guard = true;
                    embedded |= kind == MatchKind::EmbeddedStem;
                }
                if embedded || (saw_guard && accepted_kind.is_some()) {
                    break;
                }
            }
            if embedded || (saw_guard && accepted_kind.is_some()) {
                result.suppressed += 1;
                continue;
            }
            let verdict = accepted_kind.or_else(|| {
                (candidate.reading.chars().count() > 1
                    && saw_guard
                    && rescues(affinity, candidate.correction_count))
                .then_some(MatchKind::ContextRescue)
            });
            let Some(kind) = verdict else {
                if saw_guard {
                    result.suppressed += 1;
                }
                continue;
            };
            let rag_eligible = candidate.correction_count > 0 || candidate.commit_count >= 5;
            accepted.push((
                HistoryMatch {
                    score: score_match(&candidate, app_domain, affinity),
                    reading: candidate.reading,
                    surface: candidate.surface,
                    kind,
                    affinity,
                },
                rag_eligible,
            ));
        }

        // The same surface can be stored once per domain; keep the best score.
        let mut deduped: Vec<(HistoryMatch, bool)> = Vec::new();
        for hit in accepted {
            match deduped
                .iter_mut()
                .find(|other| other.0.surface == hit.0.surface)
            {
                Some(existing) if hit.0.score > existing.0.score => *existing = hit,
                Some(_) => {}
                None => deduped.push(hit),
            }
        }
        deduped.sort_by(|left, right| {
            right
                .0
                .score
                .cmp(&left.0.score)
                .then_with(|| left.0.surface.cmp(&right.0.surface))
        });
        deduped.truncate(limit);

        for (hit, rag_eligible) in deduped {
            result.dynamic_entries.push(DynamicEntry {
                reading: hit.reading.clone(),
                surface: hit.surface.clone(),
                lid: 0,
                rid: 0,
                cost: dynamic_cost(hit.score),
            });
            result
                .history_boosts
                .insert((hit.reading.clone(), hit.surface.clone()), boost(hit.score));
            if rag_eligible {
                result.rag_hints.push(RagHint {
                    reading: hit.reading.clone(),
                    surface: hit.surface.clone(),
                    score: hit.score,
                    source: "history".to_owned(),
                });
            }
            result.matches.push(hit);
        }
        Ok(result)
    }

    /// Finds strictly longer remembered phrases beginning with `prefix`.
    ///
    /// The SQLite range scan uses `idx_history_reading`; exact prefix matches
    /// and hiragana-only non-conversions are deliberately excluded.
    pub fn predict_prefix(
        &self,
        prefix: &str,
        left_context: &str,
        app_domain: AppDomain,
        limit: usize,
    ) -> Result<Vec<PredictionCandidate>, ContextError> {
        let prefix = normalize_reading(prefix);
        if prefix.chars().count() < 2 || limit == 0 {
            return Ok(Vec::new());
        }
        let upper = prefix_upper_bound(&prefix);
        let fetch = i64::try_from(limit.saturating_mul(4).max(16)).unwrap_or(i64::MAX);
        let mut stmt = self.conn.prepare(SELECT_PREFIX_PREDICTIONS)?;
        let rows = stmt.query_map(params![prefix, upper, fetch], |row| {
            let domain: String = row.get(2)?;
            Ok(Candidate {
                reading: row.get(0)?,
                surface: row.get(1)?,
                domain: AppDomain::from_tag(&domain),
                context_key: row.get(3)?,
                commit_count: row.get(4)?,
                correction_count: row.get(5)?,
                priority_weight: row.get(6)?,
            })
        })?;
        let tokens = context_tokens(left_context);
        let mut predictions = Vec::new();
        for row in rows {
            let candidate = row?;
            if !candidate.reading.starts_with(&prefix)
                || candidate.reading == prefix
                || candidate.surface == candidate.reading
            {
                continue;
            }
            let affinity = affinity_score(&candidate.context_key, &tokens);
            predictions.push(PredictionCandidate {
                score: score_match(&candidate, app_domain, affinity),
                reading: candidate.reading,
                surface: candidate.surface,
                source: "history",
            });
        }
        predictions.sort_by(|left, right| {
            right
                .score
                .cmp(&left.score)
                .then_with(|| left.surface.cmp(&right.surface))
        });
        let mut deduped = Vec::new();
        for prediction in predictions {
            match deduped
                .iter_mut()
                .find(|existing: &&mut PredictionCandidate| existing.surface == prediction.surface)
            {
                Some(existing) if prediction.score > existing.score => *existing = prediction,
                Some(_) => {}
                None => deduped.push(prediction),
            }
        }
        deduped.sort_by(|left, right| {
            right
                .score
                .cmp(&left.score)
                .then_with(|| left.surface.cmp(&right.surface))
        });
        deduped.truncate(limit);
        Ok(deduped)
    }

    /// Records one usage of a next word following the previous committed surface.
    pub fn record_bigram(
        &mut self,
        prev_surface: &str,
        next_reading: &str,
        next_surface: &str,
        domain: AppDomain,
    ) -> Result<(), ContextError> {
        let previous = prev_surface.trim();
        let reading = normalize_reading(next_reading);
        let surface = next_surface.trim();
        if previous.is_empty() || reading.is_empty() || surface.is_empty() {
            return Ok(());
        }
        self.conn.execute(
            UPSERT_BIGRAM,
            params![previous, reading, surface, domain.as_tag(), epoch_seconds()],
        )?;
        Ok(())
    }

    /// Finds next words for a previous surface, using an optional literal reading prefix.
    pub fn predict_next_words(
        &self,
        prev_surface: &str,
        reading_prefix: &str,
        domain: AppDomain,
        limit: usize,
    ) -> Result<Vec<PredictionCandidate>, ContextError> {
        let previous = prev_surface.trim();
        if previous.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let mut statement = self.conn.prepare(
            "SELECT next_reading, next_surface,
                    4 * MIN(SUM(count), 64) + MAX(CASE domain WHEN ?3 THEN 8 WHEN 'general' THEN 1 ELSE 0 END)
                        AS score
             FROM word_bigrams
             WHERE prev_surface = ?1 AND (?2 = '' OR instr(next_reading, ?2) = 1)
             GROUP BY next_reading, next_surface
             ORDER BY score DESC, MAX(last_used) DESC, next_surface, next_reading",
        )?;
        let rows = statement.query_map(
            params![previous, normalize_reading(reading_prefix), domain.as_tag()],
            |row| {
                Ok(PredictionCandidate {
                    reading: row.get(0)?,
                    surface: row.get(1)?,
                    score: row.get(2)?,
                    source: "bigram",
                })
            },
        )?;
        let mut predictions = Vec::new();
        let mut seen = HashSet::new();
        for row in rows {
            let candidate = row?;
            if seen.insert(candidate.surface.clone()) {
                predictions.push(candidate);
                if predictions.len() == limit {
                    break;
                }
            }
        }
        Ok(predictions)
    }

    /// Lists learned entries filtered by a literal reading or surface substring.
    pub fn list_entries(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<LearnedEntry>, ContextError> {
        let mut statement = self.conn.prepare(
            "SELECT reading_hira, surface, app_domain, commit_count, correction_count, last_seen_epoch
             FROM history_entries
             WHERE ?1 = '' OR instr(lower(reading_hira), ?1) > 0 OR instr(lower(surface), ?2) > 0
             ORDER BY last_seen_epoch DESC, id DESC
             LIMIT ?3",
        )?;
        let rows = statement.query_map(
            params![
                normalize_reading(query).to_ascii_lowercase(),
                query.trim().to_ascii_lowercase(),
                i64::try_from(limit).unwrap_or(i64::MAX),
            ],
            |row| {
                let domain: String = row.get(2)?;
                Ok(LearnedEntry {
                    reading: row.get(0)?,
                    surface: row.get(1)?,
                    domain: AppDomain::from_tag(&domain),
                    commit_count: row.get(3)?,
                    correction_count: row.get(4)?,
                    last_used: row.get(5)?,
                })
            },
        )?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// Removes a learned pair, its corrections and its next-word occurrences in every domain.
    pub fn delete_entry(&mut self, reading: &str, surface: &str) -> Result<bool, ContextError> {
        let reading = normalize_reading(reading);
        let surface = surface.trim();
        let tx = self.conn.transaction()?;
        let entry = tx.execute(
            "DELETE FROM history_entries WHERE reading_hira = ?1 AND surface = ?2",
            params![reading, surface],
        )?;
        let corrections = tx.execute(
            "DELETE FROM correction_events WHERE reading_hira = ?1 AND surface = ?2",
            params![reading, surface],
        )?;
        let bigrams = tx.execute(
            "DELETE FROM word_bigrams
             WHERE (next_reading = ?1 AND next_surface = ?2)
                OR (?3 > 0 AND prev_surface = ?2
                    AND NOT EXISTS (SELECT 1 FROM history_entries WHERE surface = ?2))",
            params![reading, surface, entry],
        )?;
        tx.commit()?;
        Ok(entry + corrections + bigrams > 0)
    }

    /// Clears learned entries, corrections and next-word history. Returns the number of entries.
    pub fn clear_all(&mut self) -> Result<usize, ContextError> {
        let tx = self.conn.transaction()?;
        let entries = tx.execute("DELETE FROM history_entries", [])?;
        tx.execute("DELETE FROM correction_events", [])?;
        tx.execute("DELETE FROM word_bigrams", [])?;
        tx.commit()?;
        Ok(entries)
    }

    fn candidates(&self, target: &str, limit: usize) -> Result<Vec<Candidate>, ContextError> {
        let fetch = i64::try_from(limit.saturating_mul(8).max(64)).unwrap_or(i64::MAX);
        let mut stmt = self.conn.prepare(SELECT_CANDIDATES)?;
        let rows = stmt.query_map(params![target, fetch], |row| {
            let domain: String = row.get(2)?;
            Ok(Candidate {
                reading: row.get(0)?,
                surface: row.get(1)?,
                domain: AppDomain::from_tag(&domain),
                context_key: row.get(3)?,
                commit_count: row.get(4)?,
                correction_count: row.get(5)?,
                priority_weight: row.get(6)?,
            })
        })?;
        let mut candidates = Vec::new();
        for row in rows {
            candidates.push(row?);
        }
        Ok(candidates)
    }

    /// Number of stored `(reading, surface, domain)` rows.
    pub fn entry_count(&self) -> Result<i64, ContextError> {
        Ok(self
            .conn
            .query_row("SELECT COUNT(*) FROM history_entries", [], |row| row.get(0))?)
    }

    /// Number of corrections recorded for a pair, summed over domains.
    pub fn correction_count(&self, reading: &str, surface: &str) -> Result<i64, ContextError> {
        Ok(self.conn.query_row(
            "SELECT COALESCE(SUM(correction_count), 0) FROM history_entries
             WHERE reading_hira = ?1 AND surface = ?2",
            params![normalize_reading(reading), surface.trim()],
            |row| row.get(0),
        )?)
    }

    /// Number of raw correction events for a pair.
    pub fn correction_events(&self, reading: &str, surface: &str) -> Result<i64, ContextError> {
        Ok(self.conn.query_row(
            "SELECT COUNT(*) FROM correction_events
             WHERE reading_hira = ?1 AND surface = ?2",
            params![normalize_reading(reading), surface.trim()],
            |row| row.get(0),
        )?)
    }
}

fn prefix_upper_bound(prefix: &str) -> String {
    let mut out = prefix.to_owned();
    let Some(last) = out.pop() else {
        return out;
    };
    let mut code = last as u32 + 1;
    while code <= 0x10ffff {
        if let Some(ch) = char::from_u32(code) {
            out.push(ch);
            return out;
        }
        code += 1;
    }
    out.push('\u{10ffff}');
    out
}

fn rescues(affinity: i32, correction_count: i64) -> bool {
    affinity >= RESCUE_AFFINITY || (affinity >= 1 && correction_count > 0)
}

fn score_match(candidate: &Candidate, app_domain: AppDomain, affinity: i32) -> i32 {
    let commits = i32::try_from(candidate.commit_count.min(64)).unwrap_or(64);
    let corrections = i32::try_from(candidate.correction_count.min(32)).unwrap_or(32);
    let priority = i32::try_from(candidate.priority_weight.min(128)).unwrap_or(128);
    let mut score = 4 * commits + 12 * corrections + priority;
    if candidate.domain == app_domain {
        score += 8;
    }
    if candidate.domain == AppDomain::General {
        score += 1;
    }
    score + 3 * affinity.min(10)
}

/// Strong negative cost so a remembered OOV surface beats the unknown token.
fn dynamic_cost(score: i32) -> i16 {
    let magnitude = 9_000 + 220 * score.clamp(0, 60);
    -i16::try_from(magnitude.min(28_000)).unwrap_or(i16::MAX)
}

/// Word-cost adjustment for a dictionary entry that already exists.
fn boost(score: i32) -> i32 {
    -(300 * score.clamp(1, 40))
}

fn epoch_seconds() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| i64::try_from(elapsed.as_secs()).unwrap_or(i64::MAX))
        .unwrap_or_default()
}

/// `カナエ` and `かなえ` must resolve to the same history key.
pub fn normalize_reading(reading: &str) -> String {
    kata_to_hira(reading.trim())
}

fn strip_trailing_sentence_punctuation(mut text: &str) -> &str {
    while let Some(ch) = text.chars().next_back() {
        if !matches!(ch, '。' | '！' | '？' | '、' | '.' | '!' | '?' | ',') {
            break;
        }
        text = &text[..text.len() - ch.len_utf8()];
    }
    text
}

const PROTECTED_AIZUCHI: &[&str] = &[
    "はい",
    "いいえ",
    "いえ",
    "うん",
    "ううん",
    "そう",
    "これ",
    "それ",
    "あれ",
    "どれ",
    "あと",
    "ほんと",
    "まじ",
    "まじで",
];

fn is_protected_aizuchi_mismatch(reading_hira: &str, surface: &str) -> bool {
    PROTECTED_AIZUCHI.contains(&strip_trailing_sentence_punctuation(reading_hira))
        && surface != reading_hira
}

fn has_japanese_letter(text: &str) -> bool {
    text.chars()
        .any(|ch| is_hiragana(ch) || is_katakana(ch) || is_kanji(ch))
}

fn skip_uncorrected_commit(reading_hira: &str, surface: &str) -> bool {
    (!has_japanese_letter(reading_hira) && !has_japanese_letter(surface))
        || reading_hira.chars().count() <= 1
        || surface == reading_hira
        || is_protected_aizuchi_mismatch(reading_hira, surface)
}

fn is_hiragana(ch: char) -> bool {
    matches!(ch, '\u{3041}'..='\u{309f}')
}

fn is_katakana(ch: char) -> bool {
    matches!(ch, '\u{30a1}'..='\u{30ff}' | '\u{ff66}'..='\u{ff9f}')
}

fn is_kanji(ch: char) -> bool {
    matches!(
        ch,
        '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}' | '\u{f900}'..='\u{faff}'
    )
}

/// Particles that break a kana run: the left word ends before them.
const PARTICLES: &[char] = &['は', 'が', 'を', 'に', 'で', 'と', 'も', 'の', 'へ', 'や'];

/// Case particles that make a following kana token look like a verb stem.
const CASE_PARTICLES: &[char] = &['を', 'が', 'は', 'に', 'で', 'へ', 'と', 'も'];

fn is_particle(ch: char) -> bool {
    PARTICLES.contains(&ch)
}

fn is_glue(ch: char) -> bool {
    (is_hiragana(ch) || is_katakana(ch)) && !is_particle(ch)
}

fn trailing_glue_len(prefix: &str) -> usize {
    prefix.chars().rev().take_while(|&ch| is_glue(ch)).count()
}

fn leading_glue_len(tail: &str) -> usize {
    tail.chars().take_while(|&ch| is_glue(ch)).count()
}

const NOMINAL_SUFFIXES: &[&str] = &["さん", "さま", "ちゃん", "くん", "氏", "様", "殿", "君"];

/// Verb endings that turn a kana stem into a verb.
const INFLECTION_SUFFIXES: &[&str] = &[
    "ませんでした",
    "ましょう",
    "ません",
    "ました",
    "ます",
    "ながら",
    "なかった",
    "なくて",
    "ない",
    "られる",
    "れる",
    "させる",
    "せる",
    "そう",
    "たい",
    "たく",
    "たかった",
    "ています",
    "ている",
    "って",
    "て",
    "で",
    "た",
    "る",
    "う",
    "よう",
    "ろ",
    "ずに",
    "ず",
    "けれ",
    "れば",
    "り",
    "んだ",
    "んです",
];

fn starts_with_any(tail: &str, candidates: &[&str]) -> bool {
    candidates
        .iter()
        .any(|candidate| tail.starts_with(candidate))
}

/// Decides whether a stored reading that occurs at `start..end` of `target` is
/// a standalone word or an artifact of a longer inflected verb.
///
/// The rules, in order:
///
/// 1. The stored reading covers the whole target -> `Exact`.
/// 2. An honorific follows (`かなえさん`) -> `NominalSuffix`.
/// 3. A verb ending follows (`かなえる`, `あらいます`) -> `InflectionStem`.
/// 4. Kana glue touches either side (`～かなえ`, `かなえ～`) -> `EmbeddedStem`.
/// 5. A case particle precedes and no kana follows (`ふくをあらい`) ->
///    `AfterParticleStem`.
/// 6. Otherwise the edge is a particle, punctuation, ASCII or kanji ->
///    `ParticleBoundary`.
pub fn classify_match(target: &str, start: usize, end: usize) -> MatchKind {
    if start > end || end > target.len() {
        return MatchKind::EmbeddedStem;
    }
    if !target.is_char_boundary(start) || !target.is_char_boundary(end) {
        return MatchKind::EmbeddedStem;
    }
    let matched = &target[start..end];
    if matched.is_empty() {
        return MatchKind::EmbeddedStem;
    }
    if target.trim() == matched {
        return MatchKind::Exact;
    }
    if matched.chars().count() == 1 {
        // A single character is never a reliable word boundary inside a
        // longer reading: it would hijack the first character of unrelated
        // words. One-char entries only ever fire on `Exact`.
        return MatchKind::EmbeddedStem;
    }
    let head = target[..start].chars().next_back();
    let tail = &target[end..];
    let before_glue = trailing_glue_len(&target[..start]);
    let after_glue = leading_glue_len(tail);

    if starts_with_any(tail, NOMINAL_SUFFIXES) {
        return MatchKind::NominalSuffix;
    }
    if starts_with_any(tail, INFLECTION_SUFFIXES) {
        return MatchKind::InflectionStem;
    }
    if before_glue > 0 || after_glue > 0 {
        return MatchKind::EmbeddedStem;
    }
    if after_glue == 0
        && let Some(ch) = head
        && CASE_PARTICLES.contains(&ch)
    {
        return MatchKind::AfterParticleStem;
    }
    MatchKind::ParticleBoundary
}

const STOPWORDS: &[&str] = &[
    "です",
    "ます",
    "ました",
    "ません",
    "から",
    "まで",
    "こと",
    "ので",
    "して",
    "してる",
    "という",
    "ください",
    "それ",
    "これ",
    "あれ",
    "さん",
    "さま",
    "ちゃん",
    "くん",
    "たち",
];

fn is_content_char(ch: char) -> bool {
    is_kanji(ch)
        || is_katakana(ch)
        || ch.is_ascii_alphanumeric()
        || (is_hiragana(ch) && !is_particle(ch))
}

/// Extracts at most [`MAX_CONTEXT_TOKENS`] content tokens from surrounding text.
///
/// Particles separate tokens, so `ゆめをかなえる` yields `ゆめ` and `かなえる`
/// rather than one blob, and single-character particles never become tokens.
pub fn context_tokens(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut run = String::new();
    for ch in text.chars() {
        if is_content_char(ch) {
            run.push(ch);
        } else {
            flush_token(&mut run, &mut tokens);
        }
    }
    flush_token(&mut run, &mut tokens);
    let len = tokens.len();
    if len > MAX_CONTEXT_TOKENS {
        tokens.split_off(len - MAX_CONTEXT_TOKENS)
    } else {
        tokens
    }
}

/// Honorifics carry no vocabulary of their own, so `かなえさん` keys as `かなえ`.
fn strip_honorific(token: &str) -> &str {
    for suffix in NOMINAL_SUFFIXES {
        if let Some(stem) = token.strip_suffix(suffix)
            && stem.chars().count() >= 2
        {
            return stem;
        }
    }
    token
}

fn flush_token(run: &mut String, out: &mut Vec<String>) {
    if run.is_empty() {
        return;
    }
    let raw = std::mem::take(run);
    let token = strip_honorific(&raw);
    if token.chars().count() < 2 {
        return;
    }
    if STOPWORDS.contains(&token) {
        return;
    }
    out.push(token.to_owned());
}

fn affinity_score(context_key: &str, tokens: &[String]) -> i32 {
    if context_key.is_empty() || tokens.is_empty() {
        return 0;
    }
    context_key
        .split(TOKEN_SEPARATOR)
        .filter(|stored| !stored.is_empty())
        .filter(|stored| tokens.iter().any(|token| token == stored))
        .count()
        .try_into()
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(label: &str) -> std::path::PathBuf {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.as_nanos())
            .unwrap_or_default();
        std::env::temp_dir().join(format!(
            "kotoha-context-{label}-{}-{unique}.sqlite",
            std::process::id()
        ))
    }

    fn cleanup(path: &Path) {
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(path.with_extension("sqlite-wal"));
        let _ = std::fs::remove_file(path.with_extension("sqlite-shm"));
    }

    fn db_with_name() -> HistoryDb {
        let mut db = HistoryDb::open_in_memory().expect("memory db");
        db.record_commit("カナエ", "佳苗", AppDomain::Chat, "", true)
            .expect("record");
        db
    }

    #[test]
    fn migrates_legacy_history_and_manages_bigram_data() {
        let path = temp_path("bigrams");
        let old_schema = SCHEMA
            .split_once("CREATE TABLE IF NOT EXISTS word_bigrams")
            .unwrap()
            .0;
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch(old_schema).unwrap();
        conn.execute(
            UPSERT_ENTRY,
            params!["ちょうじょう", "頂上", "chat", "", 1, 10],
        )
        .unwrap();
        drop(conn);

        let mut db = HistoryDb::open(&path).unwrap();
        let entries = db.list_entries("チョウ", 10).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].surface, "頂上");
        assert_eq!(entries[0].domain, AppDomain::Chat);
        assert_eq!(entries[0].correction_count, 1);
        for (reading, surface, domain) in [
            ("チョウジョウ", "頂上", AppDomain::Chat),
            ("ちょうじょう", "頂上", AppDomain::General),
            ("てっぺん", "頂上", AppDomain::General),
            ("ちょうさ", "調査", AppDomain::Code),
        ] {
            db.record_bigram("富士", reading, surface, domain).unwrap();
        }
        let predictions = db
            .predict_next_words("富士", "チョウ", AppDomain::Chat, 10)
            .unwrap();
        assert_eq!(predictions.len(), 2);
        assert_eq!(predictions[0].surface, "頂上");
        assert_eq!(predictions[0].score, 16);
        assert_eq!(predictions[0].source, "bigram");
        assert_eq!(
            db.predict_next_words("富士", "", AppDomain::Chat, 10)
                .unwrap()
                .len(),
            2
        );
        assert!(db.delete_entry("チョウジョウ", "頂上").unwrap());
        assert!(!db.delete_entry("チョウジョウ", "頂上").unwrap());
        assert_eq!(
            db.predict_next_words("富士", "ちょう", AppDomain::Chat, 10)
                .unwrap()
                .len(),
            1
        );
        db.record_commit("ちょうさ", "調査", AppDomain::Code, "", true)
            .unwrap();
        assert_eq!(db.correction_events("ちょうさ", "調査").unwrap(), 1);
        assert_eq!(db.clear_all().unwrap(), 1);
        assert_eq!(db.correction_events("ちょうさ", "調査").unwrap(), 0);
        assert!(
            db.predict_next_words("富士", "", AppDomain::Chat, 10)
                .unwrap()
                .is_empty()
        );
        drop(db);
        cleanup(&path);
    }

    #[test]
    fn normalization_accepts_katakana_and_hiragana() {
        assert_eq!(normalize_reading("カナエ"), "かなえ");
        assert_eq!(normalize_reading(" かなえ "), "かなえ");
        assert_eq!(normalize_reading("イチガツツイタチ"), "いちがつついたち");
    }

    #[test]
    fn record_commit_rolls_back_when_the_correction_event_fails() {
        let mut db = HistoryDb::open_in_memory().expect("memory db");
        db.conn
            .execute_batch(
                "CREATE TRIGGER reject_correction BEFORE INSERT ON correction_events
                 BEGIN SELECT RAISE(ABORT, 'correction rejected'); END;",
            )
            .expect("create trigger");

        assert!(
            db.record_commit("かなえ", "佳苗", AppDomain::Chat, "", true)
                .is_err()
        );
        let hits = db
            .query_for_reading("かなえ", "", AppDomain::Chat, 4)
            .expect("query");
        assert!(hits.matches.is_empty());
    }

    #[test]
    fn exact_and_inflected_name_trigger() {
        let db = db_with_name();
        let hit = db
            .query_for_reading("かなえさんにれんらく", "", AppDomain::Chat, 4)
            .expect("query");
        assert_eq!(hit.dynamic_entries.len(), 1);
        assert_eq!(hit.dynamic_entries[0].surface, "佳苗");
        assert_eq!(hit.dynamic_entries[0].reading, "かなえ");
        assert!(hit.dynamic_entries[0].cost < 0);
        assert_eq!(hit.matches[0].kind, MatchKind::NominalSuffix);
        assert_eq!(hit.rag_hints[0].source, "history");
        assert!(
            hit.history_boosts
                .contains_key(&("かなえ".to_owned(), "佳苗".to_owned()))
        );
    }

    #[test]
    fn whole_reading_match_is_exact() {
        let db = db_with_name();
        let hit = db
            .query_for_reading("カナエ", "", AppDomain::Chat, 4)
            .expect("query");
        assert_eq!(hit.matches[0].kind, MatchKind::Exact);
    }

    #[test]
    fn verb_stem_never_triggers_proper_noun() {
        let db = db_with_name();
        for reading in ["ゆめをかなえる", "ゆめをかなえました", "ゆめをかなえ"]
        {
            let hit = db
                .query_for_reading(reading, "", AppDomain::Chat, 4)
                .expect("query");
            assert!(
                hit.dynamic_entries.is_empty(),
                "{reading} must not inject 佳苗"
            );
            assert!(hit.rag_hints.is_empty(), "{reading} leaked a hint");
            assert!(hit.history_boosts.is_empty(), "{reading} leaked a boost");
            assert_eq!(hit.suppressed, 1, "{reading} should be suppressed");
        }
    }

    #[test]
    fn surname_never_triggers_inside_verb() {
        let mut db = HistoryDb::open_in_memory().expect("memory db");
        db.record_commit("アライ", "荒井", AppDomain::Chat, "", false)
            .expect("record");
        for reading in ["ふくをあらい", "ふくをあらいます", "ふくをあらいました"]
        {
            let hit = db
                .query_for_reading(reading, "", AppDomain::Chat, 4)
                .expect("query");
            assert!(
                hit.dynamic_entries.is_empty(),
                "{reading} must not inject 荒井"
            );
        }
        let accepted = db
            .query_for_reading("あらいさん", "", AppDomain::Chat, 4)
            .expect("query");
        assert_eq!(accepted.dynamic_entries[0].surface, "荒井");
    }

    #[test]
    fn date_reading_matches_inside_longer_input() {
        let mut db = HistoryDb::open_in_memory().expect("memory db");
        db.record_commit("イチガツツイタチ", "1月1日", AppDomain::General, "", true)
            .expect("record");
        for reading in [
            "いちがつついたち",
            "いちがつついたちに",
            "いちがつついたちの",
        ] {
            let hit = db
                .query_for_reading(reading, "", AppDomain::General, 4)
                .expect("query");
            assert_eq!(
                hit.dynamic_entries[0].surface, "1月1日",
                "{reading} should surface the date"
            );
        }
    }

    #[test]
    fn embedded_kana_run_is_suppressed() {
        let db = db_with_name();
        let hit = db
            .query_for_reading("ああかなえいい", "", AppDomain::Chat, 4)
            .expect("query");
        assert!(hit.dynamic_entries.is_empty());
        assert_eq!(hit.suppressed, 1);
    }

    #[test]
    fn mixed_boundaries_do_not_apply_a_global_history_boost() {
        let mut db = HistoryDb::open_in_memory().unwrap();
        for (reading, surface, input) in [
            ("ほう", "砲", "ほうにほうほう"),
            ("かなえ", "佳苗", "かなえにゆめをかなえ"),
            ("かなえ", "佳苗", "ゆめをかなえ、かなえさん"),
        ] {
            db.record_commit(reading, surface, AppDomain::Chat, "検査", true)
                .unwrap();
            let hits = db
                .query_for_reading(input, "検査", AppDomain::Chat, 4)
                .unwrap();
            assert!(hits.dynamic_entries.is_empty(), "{input}");
            assert!(hits.history_boosts.is_empty(), "{input}");
            assert!(hits.rag_hints.is_empty(), "{input}");
        }
    }

    #[test]
    fn embedded_kana_edge_is_never_context_rescued() {
        let mut db = HistoryDb::open_in_memory().expect("memory db");
        db.record_commit("ほう", "砲", AppDomain::Chat, "検査", true)
            .expect("record");

        let embedded = db
            .query_for_reading("ひほう", "検査", AppDomain::Chat, 4)
            .expect("embedded query");
        assert!(embedded.dynamic_entries.is_empty());
        assert!(embedded.matches.is_empty());
        assert_eq!(embedded.suppressed, 1);

        let exact = db
            .query_for_reading("ほう", "検査", AppDomain::Chat, 4)
            .expect("exact query");
        assert_eq!(exact.matches[0].kind, MatchKind::Exact);
        assert_eq!(exact.dynamic_entries[0].surface, "砲");
    }

    #[test]
    fn context_affinity_rescues_a_guarded_match() {
        let mut db = HistoryDb::open_in_memory().expect("memory db");
        // Learned name usage in a chat about the person `かなえ`.
        db.record_commit(
            "かなえ",
            "佳苗",
            AppDomain::Chat,
            "れんらくをしたかなえ",
            true,
        )
        .expect("record");
        let rescued = db
            .query_for_reading("かなえをゆめ", "れんらく", AppDomain::Chat, 4)
            .expect("query");
        // `かを` follows, which is a particle edge, so this is accepted anyway;
        // the affinity path is exercised by the guarded forms below.
        assert!(!rescued.dynamic_entries.is_empty());

        let guard_hit = db
            .query_for_reading("ゆめをかなえ", "れんらく", AppDomain::Chat, 4)
            .expect("query");
        assert_eq!(guard_hit.matches[0].kind, MatchKind::ContextRescue);
        assert!(guard_hit.matches[0].affinity >= 1);

        let plain = db
            .query_for_reading("ゆめをかなえ", "ちがうはなし", AppDomain::Chat, 4)
            .expect("query");
        assert!(plain.dynamic_entries.is_empty());
    }

    #[test]
    fn single_char_entry_is_never_context_rescued() {
        let mut db = HistoryDb::open_in_memory().expect("memory db");
        db.record_commit("あ", "仮名", AppDomain::Code, "RustのDocker", true)
            .expect("record");

        let exact = db
            .query_for_reading("あ", "RustのDocker", AppDomain::Code, 4)
            .expect("exact query");
        assert_eq!(exact.matches[0].kind, MatchKind::Exact);

        let guarded = db
            .query_for_reading("あした", "RustのDocker", AppDomain::Code, 4)
            .expect("guarded query");
        assert!(guarded.dynamic_entries.is_empty());
        assert!(guarded.matches.is_empty());
        assert_eq!(guarded.suppressed, 1);
    }

    #[test]
    fn correction_priority_outranks_plain_commits() {
        let mut db = HistoryDb::open_in_memory().expect("memory db");
        db.record_commit("カナエ", "加苗", AppDomain::Chat, "", false)
            .expect("record");
        db.record_commit("カナエ", "佳苗", AppDomain::Chat, "", true)
            .expect("record");
        let hit = db
            .query_for_reading("かなえさん", "", AppDomain::Chat, 4)
            .expect("query");
        assert_eq!(hit.matches[0].surface, "佳苗");
        assert!(hit.matches[0].score > hit.matches[1].score);
        assert_eq!(db.correction_count("カナエ", "佳苗").expect("count"), 1);
        assert_eq!(db.correction_events("カナエ", "佳苗").expect("events"), 1);
        assert_eq!(db.correction_count("カナエ", "加苗").expect("count"), 0);
    }

    #[test]
    fn repeated_commits_raise_the_score() {
        let mut db = HistoryDb::open_in_memory().expect("memory db");
        db.record_commit("かなえ", "佳苗", AppDomain::Chat, "", false)
            .expect("record");
        let once = db
            .query_for_reading("かなえ", "", AppDomain::Chat, 1)
            .expect("query");
        db.record_commit("かなえ", "佳苗", AppDomain::Chat, "", false)
            .expect("record");
        let twice = db
            .query_for_reading("かなえ", "", AppDomain::Chat, 1)
            .expect("query");
        assert!(twice.matches[0].score > once.matches[0].score);
        assert_eq!(db.entry_count().expect("count"), 1);
    }

    #[test]
    fn domain_match_adds_weight() {
        let mut db = HistoryDb::open_in_memory().expect("memory db");
        db.record_commit("きゃつ", "チャット", AppDomain::Chat, "", false)
            .expect("record");
        let chat = db
            .query_for_reading("きゃつを", "", AppDomain::Chat, 1)
            .expect("query");
        let code = db
            .query_for_reading("きゃつを", "", AppDomain::Code, 1)
            .expect("query");
        assert!(chat.matches[0].score > code.matches[0].score);
    }

    #[test]
    fn persistence_roundtrip_on_disk() {
        let path = temp_path("persist");
        cleanup(&path);
        {
            let mut db = HistoryDb::open(&path).expect("open");
            db.record_commit("カナエ", "佳苗", AppDomain::Chat, "れんらく", true)
                .expect("record");
            assert_eq!(db.entry_count().expect("count"), 1);
        }
        {
            let db = HistoryDb::open(&path).expect("reopen");
            let hit = db
                .query_for_reading("かなえさんにれんらく", "れんらく", AppDomain::Chat, 4)
                .expect("query");
            assert_eq!(hit.dynamic_entries[0].surface, "佳苗");
            assert_eq!(db.correction_count("カナエ", "佳苗").expect("count"), 1);
        }
        cleanup(&path);
    }

    #[test]
    fn empty_inputs_are_ignored() {
        let mut db = HistoryDb::open_in_memory().expect("memory db");
        db.record_commit("", "佳苗", AppDomain::Chat, "", false)
            .expect("record");
        db.record_commit("かなえ", "   ", AppDomain::Chat, "", false)
            .expect("record");
        assert_eq!(db.entry_count().expect("count"), 0);
        assert!(
            db.query_for_reading("", "", AppDomain::Chat, 4)
                .expect("query")
                .dynamic_entries
                .is_empty()
        );
    }

    #[test]
    fn context_tokens_skip_particles_and_stopwords() {
        assert_eq!(context_tokens("ゆめをかなえる"), vec!["ゆめ", "かなえる"]);
        assert_eq!(
            context_tokens("れんらくはかなえさんに"),
            vec!["れんらく", "かなえ"]
        );
        assert_eq!(context_tokens(""), Vec::<String>::new());
        assert_eq!(context_tokens("これです"), Vec::<String>::new());
        assert_eq!(context_tokens("RustのDocker"), vec!["Rust", "Docker"]);
    }

    #[test]
    fn match_classification_matrix() {
        let cases = [
            ("かなえ", 0, 9, MatchKind::Exact),
            ("かなえさんに", 0, 9, MatchKind::NominalSuffix),
            ("ゆめをかなえる", 9, 18, MatchKind::InflectionStem),
            ("ふくをあらい", 9, 18, MatchKind::AfterParticleStem),
            ("ああかなえいい", 6, 15, MatchKind::EmbeddedStem),
            ("ひほう", 3, 9, MatchKind::EmbeddedStem),
            ("ほうけん", 0, 6, MatchKind::EmbeddedStem),
            ("いちがつついたちに", 0, 24, MatchKind::ParticleBoundary),
        ];
        for (target, start, end, expected) in cases {
            assert_eq!(classify_match(target, start, end), expected, "{target}");
        }
    }

    #[test]
    fn single_char_entry_never_hijacks_longer_words() {
        assert_eq!(classify_match("あ", 0, 3), MatchKind::Exact);
        assert_eq!(classify_match("あした", 0, 3), MatchKind::EmbeddedStem);
        assert_eq!(
            classify_match("おはようあ", 12, 15),
            MatchKind::EmbeddedStem
        );
    }

    #[test]
    fn dynamic_cost_and_boost_stay_negative() {
        assert!(dynamic_cost(0) < 0);
        assert!(dynamic_cost(60) < 0);
        assert!(dynamic_cost(i32::MAX) < 0);
        for score in [0, 1, 10, 60, 1_000] {
            assert!(boost(score) < 0, "score {score}");
        }
    }
    #[test]
    fn prefix_prediction_uses_strictly_longer_history_entries() {
        let mut db = HistoryDb::open_in_memory().expect("memory db");
        db.record_commit(
            "よろしくおねがいします",
            "よろしくお願いします",
            AppDomain::Mail,
            "",
            false,
        )
        .expect("record sentence");
        db.record_commit("よろしく", "宜しく", AppDomain::Mail, "", false)
            .expect("record exact");
        db.record_commit("よろしい", "よろしい", AppDomain::Mail, "", false)
            .expect("record hiragana");

        let predictions = db
            .predict_prefix("よろし", "", AppDomain::Mail, 8)
            .expect("predict");
        assert_eq!(predictions.len(), 2);
        assert_eq!(predictions[0].surface, "よろしくお願いします");
        assert_eq!(predictions[0].reading, "よろしくおねがいします");
        assert_eq!(predictions[0].source, "history");
        assert!(
            db.predict_prefix("よろしく", "", AppDomain::Mail, 8)
                .expect("exact-prefix predict")
                .iter()
                .all(|prediction| prediction.surface != "宜しく")
        );
        assert!(
            db.predict_prefix("よ", "", AppDomain::Mail, 8)
                .expect("short predict")
                .is_empty()
        );
        assert!(
            db.predict_prefix("よろし", "", AppDomain::Mail, 0)
                .expect("zero predict")
                .is_empty()
        );
    }

    #[test]
    fn prefix_prediction_prefers_matching_domain_and_deduplicates_surface() {
        let mut db = HistoryDb::open_in_memory().expect("memory db");
        for _ in 0..2 {
            db.record_commit(
                "よろしくおねがいします",
                "よろしくお願いします",
                AppDomain::Chat,
                "",
                false,
            )
            .expect("record chat");
        }
        db.record_commit(
            "よろしくおねがいします",
            "よろしくお願いします",
            AppDomain::General,
            "",
            false,
        )
        .expect("record general");

        let predictions = db
            .predict_prefix("よろし", "", AppDomain::Chat, 8)
            .expect("predict");
        assert_eq!(predictions.len(), 1, "same surface is deduplicated");
        assert_eq!(predictions[0].surface, "よろしくお願いします");
    }

    #[test]
    fn uncorrected_trivial_commits_are_not_persisted() {
        let mut db = HistoryDb::open_in_memory().expect("memory db");
        for (reading, surface) in [
            ("に", "2"),
            ("はい。", "配。"),
            ("。", "。"),
            ("?", "?"),
            ("」", "」"),
            ("r", "r"),
            ("なんか", "なんか"),
        ] {
            db.record_commit(reading, surface, AppDomain::Chat, "", false)
                .expect("record skipped");
        }
        assert_eq!(db.entry_count().expect("count"), 0);

        db.record_commit("に", "2", AppDomain::Chat, "", true)
            .expect("corrected record");
        assert_eq!(db.entry_count().expect("count"), 1);
        assert_eq!(db.correction_count("に", "2").expect("corrections"), 1);
        let hit = db
            .query_for_reading("に", "", AppDomain::Chat, 4)
            .expect("query");
        assert_eq!(hit.matches[0].surface, "2");
    }

    #[test]
    fn stale_uncorrected_single_kana_and_aizuchi_rows_are_ignored() {
        let mut db = HistoryDb::open_in_memory().expect("memory db");
        db.conn
            .execute_batch(
                "INSERT INTO history_entries (
                    reading_hira, surface, app_domain, context_key,
                    commit_count, correction_count, priority_weight,
                    first_seen_epoch, last_seen_epoch
                 ) VALUES
                    ('に', '2', 'chat', '', 3, 0, 1, 1, 1),
                    ('はい。', '配。', 'chat', '', 3, 0, 1, 1, 1);",
            )
            .expect("seed stale rows");

        for (reading, surface, corrected) in [("かなえ", "佳苗", true), ("アライ", "荒井", false)]
        {
            db.record_commit(reading, surface, AppDomain::Chat, "", corrected)
                .expect("record");
        }

        assert!(
            db.query_for_reading("に", "", AppDomain::Chat, 4)
                .expect("single-kana query")
                .matches
                .is_empty()
        );
        assert!(
            db.query_for_reading("はい。", "", AppDomain::Chat, 4)
                .expect("aizuchi query")
                .matches
                .iter()
                .all(|hit| hit.surface != "配。")
        );
        let name = db
            .query_for_reading("かなえ", "", AppDomain::Chat, 4)
            .expect("name query");
        assert_eq!(name.matches[0].surface, "佳苗");
        let arai = db
            .query_for_reading("あらい", "", AppDomain::Chat, 4)
            .expect("surname query");
        assert_eq!(arai.matches[0].surface, "荒井");
        assert!(
            arai.rag_hints.is_empty(),
            "one uncorrected commit must not enter the neural prompt"
        );

        for _ in 0..4 {
            db.record_commit("アライ", "荒井", AppDomain::Chat, "", false)
                .expect("repeat record");
        }
        let arai = db
            .query_for_reading("あらい", "", AppDomain::Chat, 4)
            .expect("repeated surname query");
        assert_eq!(arai.rag_hints[0].surface, "荒井");
    }
}
