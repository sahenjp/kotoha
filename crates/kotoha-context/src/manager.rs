//! Unified context manager: the single entry point for conversion hints.
//!
//! [`ContextManager`] merges session context, personal history, application
//! vocabulary, dictionaries and opt-in clipboard terms into one [`ContextSnapshot`].
//!
//! A sensitive focus short-circuits everything: no hint is emitted and nothing
//! is remembered, so a password field can never leak into the dictionary.

use std::path::{Path, PathBuf};
use std::time::Instant;

use kotoha_core::{DynamicEntry, HistoryBoosts};

use crate::app_domain::{AppDomain, AppDomainDetector, domain_dynamic_entries};
use crate::clipboard::{ClipboardContext, ClipboardProvider, PrivacyGuard};
use crate::convenience::{is_generated_conversion, is_legacy_datetime_reading};
use crate::history::{
    HistoryDb, HistoryQueryResult, PredictionCandidate, RagHint, normalize_reading,
};
use crate::user_dict::USER_ENTRY_COST;
use crate::{
    ContextError, LOUISE_COPYPASTA, ModelAliasRegistry, SpecialDictOptions, UserDict,
    UserDictError, convenience_candidates,
};

/// Rolling context window kept for affinity scoring and `<ctx_rag>` hints.
pub const DEFAULT_MAX_CONTEXT_CHARS: usize = 512;
/// Hints surfaced per snapshot.
pub const DEFAULT_HINT_LIMIT: usize = 8;

/// Everything the conversion pipeline needs to know about the current focus.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ContextSnapshot {
    /// Active application domain.
    pub app_domain: AppDomain,
    /// Text preceding the caret, already truncated to the session window.
    pub left_context: String,
    /// Runtime lattice entries from dictionaries, utilities and contextual sources.
    pub dynamic_entries: Vec<DynamicEntry>,
    /// Word-cost adjustments for dictionary entries that already exist.
    pub history_boosts: HistoryBoosts,
    /// Compact hints for the neural layer.
    pub rag_hints: Vec<RagHint>,
    /// Opt-in clipboard vocabulary.
    pub clipboard_terms: Vec<String>,
    /// Set when the focused field looked like a password or secret store.
    pub is_sensitive: bool,
}

impl ContextSnapshot {
    /// Renders a compact, single-line prefix for the neural layer.
    ///
    /// Empty when there is nothing to say, and empty — never redacted but
    /// generated — for sensitive focus, so no hint can leak by accident.
    pub fn format_rag_prefix(&self) -> String {
        if self.is_sensitive {
            return String::new();
        }
        let mut out = String::new();
        if !self.rag_hints.is_empty() {
            out.push_str("<ctx_rag domain=\"");
            out.push_str(self.app_domain.as_tag());
            out.push_str("\">");
            for (index, hint) in self.rag_hints.iter().enumerate() {
                if index > 0 {
                    out.push('|');
                }
                out.push_str(&hint.reading);
                out.push('→');
                out.push_str(&hint.surface);
            }
            out.push_str("</ctx_rag>");
        }
        if !self.clipboard_terms.is_empty() {
            out.push_str("<ctx_clip>");
            for (index, term) in self.clipboard_terms.iter().enumerate() {
                if index > 0 {
                    out.push('|');
                }
                out.push_str(term);
            }
            out.push_str("</ctx_clip>");
        }
        out
    }
}

/// Orchestrates every context tier for one input session.
pub struct ContextManager {
    history: HistoryDb,
    history_enabled: bool,
    enable_auto_learning: bool,
    previous_surface: Option<String>,
    user_dict: UserDict,
    special_dict_options: SpecialDictOptions,
    enable_convenience_conversions: bool,
    enable_legacy_datetime_readings: bool,
    enable_ai_model_aliases: bool,
    model_aliases: ModelAliasRegistry,
    clipboard: ClipboardContext,
    left_context: String,
    max_context_chars: usize,
    app_domain: AppDomain,
    program: String,
    window_title: Option<String>,
    surrounding: String,
    is_sensitive: bool,
}

/// High-precision sentence completions. Readings are normalized hiragana;
/// an absent domain means the phrase is appropriate everywhere.
const BUILTIN_PREDICTIONS: &[(&str, &str, Option<AppDomain>)] = &[
    ("おはようございます", "おはようございます", None),
    ("こんにちは", "こんにちは", None),
    ("こんばんは", "こんばんは", None),
    ("おやすみなさい", "おやすみなさい", None),
    ("ありがとうございます", "ありがとうございます", None),
    ("ありがとうございました", "ありがとうございました", None),
    ("すみません", "すみません", None),
    ("はじめまして", "はじめまして", None),
    ("よろしくおねがいします", "よろしくお願いします", None),
    (
        "よろしくおねがいいたします",
        "よろしくお願いいたします",
        None,
    ),
    ("おつかれさまです", "お疲れ様です", None),
    ("おつかれさまでした", "お疲れ様でした", None),
    ("だいじょうぶです", "大丈夫です", None),
    ("もんだいありません", "問題ありません", None),
    ("かくにんしました", "確認しました", None),
    ("しょうちいたしました", "承知いたしました", None),
    ("りょうかいしました", "了解しました", None),
    ("もうしわけありません", "申し訳ありません", None),
    ("もうしわけございません", "申し訳ございません", None),
    ("しつれいいたします", "失礼いたします", None),
    ("おせわになります", "お世話になります", None),
    (
        "おせわになっております",
        "お世話になっております",
        Some(AppDomain::Mail),
    ),
    (
        "ごかくにんよろしくおねがいいたします",
        "ご確認よろしくお願いいたします",
        Some(AppDomain::Mail),
    ),
    (
        "おへんじおまちしております",
        "お返事お待ちしております",
        Some(AppDomain::Mail),
    ),
    (
        "ありがとうございます",
        "ありがとうございます！",
        Some(AppDomain::Chat),
    ),
    ("おつかれさまです", "お疲れ様です！", Some(AppDomain::Chat)),
    ("りょうかいです", "了解です！", Some(AppDomain::Chat)),
    ("しゅうせいしました", "修正しました", Some(AppDomain::Code)),
    (
        "れびゅーおねがいします",
        "レビューお願いします",
        Some(AppDomain::Code),
    ),
    ("かくにんしました", "確認しました", Some(AppDomain::Code)),
    ("よろしければ", "よろしければ", None),
];

impl ContextManager {
    /// Builds a manager around an existing database.
    pub fn new(history: HistoryDb) -> Self {
        Self {
            history,
            history_enabled: true,
            enable_auto_learning: true,
            previous_surface: None,
            user_dict: UserDict::default(),
            special_dict_options: SpecialDictOptions::default(),
            enable_convenience_conversions: true,
            enable_legacy_datetime_readings: false,
            enable_ai_model_aliases: false,
            model_aliases: ModelAliasRegistry::default(),
            clipboard: ClipboardContext::new(),
            left_context: String::new(),
            max_context_chars: DEFAULT_MAX_CONTEXT_CHARS,
            app_domain: AppDomain::General,
            program: String::new(),
            window_title: None,
            surrounding: String::new(),
            is_sensitive: false,
        }
    }

    /// Opens (or creates) the history database at `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ContextError> {
        Ok(Self::new(HistoryDb::open(path)?))
    }

    /// Manager with an in-memory history, for tests and ephemeral sessions.
    pub fn in_memory() -> Result<Self, ContextError> {
        Ok(Self::new(HistoryDb::open_in_memory()?))
    }

    /// Updates the focused application, window and surrounding text.
    ///
    /// A password field, a password manager program or sensitive surrounding
    /// text marks the session sensitive until the focus changes again.
    pub fn set_focus(
        &mut self,
        program: &str,
        window_title: Option<&str>,
        surrounding_left: Option<&str>,
        is_password_field: bool,
    ) {
        if self.program != program {
            // A different application owns the focus now: text committed in
            // the previous app must never bleed into this one.
            self.left_context.clear();
        }
        if self.program != program
            || self.window_title.as_deref() != window_title
            || is_password_field
            || surrounding_left
                .filter(|left| !left.is_empty())
                .is_some_and(|left| {
                    self.previous_surface.as_ref().is_some_and(|previous| {
                        !left.trim_end_matches([' ', '\t']).ends_with(previous)
                    })
                })
        {
            self.previous_surface = None;
        }
        self.app_domain = AppDomainDetector::classify(program, window_title);
        self.program = program.to_owned();
        self.window_title = window_title.map(str::to_owned);
        self.surrounding = surrounding_left.unwrap_or_default().to_owned();
        self.is_sensitive =
            PrivacyGuard::is_sensitive(program, is_password_field, self.surrounding.as_str());
        if self.is_sensitive {
            self.previous_surface = None;
        }
    }

    /// Re-evaluates the privacy verdict for the current focus without changing
    /// the surrounding text.
    pub fn refresh_privacy(&mut self, is_password_field: bool) {
        self.is_sensitive = PrivacyGuard::is_sensitive(
            self.program.as_str(),
            is_password_field,
            self.surrounding.as_str(),
        );
        if self.is_sensitive {
            self.previous_surface = None;
        }
    }

    /// Exact, opt-in conversions. Frontends can also look up the original
    /// keystrokes when romaji composition changes an ASCII command.
    pub fn special_candidates(&self, reading: &str) -> Vec<DynamicEntry> {
        if self.is_sensitive || reading.is_empty() {
            return Vec::new();
        }
        let mut entries = self.special_dict_options.lookup_candidates(reading);
        if self.enable_convenience_conversions
            && (self.enable_legacy_datetime_readings || !is_legacy_datetime_reading(reading))
        {
            entries.extend(convenience_candidates(reading));
        }
        entries
    }

    /// Builds the merged snapshot for `reading`.
    pub fn build_snapshot(&mut self, reading: &str) -> Result<ContextSnapshot, ContextError> {
        self.build_snapshot_with_special(reading, self.special_candidates(reading))
    }

    /// Use the same generated values in the lattice and in the candidate popup.
    pub fn build_snapshot_with_special(
        &mut self,
        reading: &str,
        special: impl IntoIterator<Item = DynamicEntry>,
    ) -> Result<ContextSnapshot, ContextError> {
        // A sensitive focus yields no history, domain entries, clipboard or left context.
        if self.is_sensitive {
            return Ok(ContextSnapshot {
                is_sensitive: true,
                app_domain: self.app_domain,
                ..ContextSnapshot::default()
            });
        }
        let left_context = self.combined_context();
        let mut hits = if self.history_enabled {
            self.history.query_for_reading(
                reading,
                &left_context,
                self.app_domain,
                DEFAULT_HINT_LIMIT,
            )?
        } else {
            HistoryQueryResult::default()
        };
        let mut dynamic_entries = domain_dynamic_entries(self.app_domain);
        self.user_dict.reload_if_changed();
        let personal = self.user_dict.dynamic_entries_for(reading);
        let has_personal_entry =
            |reading: &str| personal.iter().any(|entry| entry.reading == reading);
        for entry in &mut hits.dynamic_entries {
            if has_personal_entry(&entry.reading) {
                entry.cost = USER_ENTRY_COST + 1;
            }
        }
        hits.history_boosts
            .retain(|(reading, _), _| !has_personal_entry(reading));
        hits.rag_hints
            .retain(|hint| !has_personal_entry(&hint.reading));
        let models = if self.enable_ai_model_aliases {
            self.model_aliases.reload_if_changed();
            self.model_aliases.lookup_candidates(reading)
        } else {
            Vec::new()
        };
        for entry in hits
            .dynamic_entries
            .into_iter()
            .chain(personal)
            .chain(special)
            .chain(models)
        {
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
        Ok(ContextSnapshot {
            app_domain: self.app_domain,
            left_context,
            dynamic_entries,
            history_boosts: hits.history_boosts,
            rag_hints: hits.rag_hints,
            clipboard_terms: self.clipboard.extract_terms(Instant::now()),
            is_sensitive: false,
        })
    }

    /// Predicts strictly longer phrases and sentences beginning with `prefix`.
    ///
    /// Personal history wins over the curated table; sensitive focus returns
    /// nothing, just like every other context feature.
    pub fn predict_prefix(&self, prefix: &str, limit: usize) -> Vec<PredictionCandidate> {
        let normalized = normalize_reading(prefix);
        if self.is_sensitive || normalized.chars().count() < 2 || limit == 0 {
            return Vec::new();
        }
        let mut predictions = Vec::new();
        if self.history_enabled
            && let Ok(mut learned) = self.history.predict_prefix(
                &normalized,
                &self.combined_context(),
                self.app_domain,
                limit,
            )
        {
            for prediction in &mut learned {
                prediction.score += 1_000;
            }
            predictions.extend(learned);
        }
        for mut prediction in self.predict_next_words(&normalized, limit) {
            if prediction.reading != normalized {
                prediction.score += 2_000;
                predictions.push(prediction);
            }
        }
        for &(reading, surface, domain) in BUILTIN_PREDICTIONS {
            if !reading.starts_with(&normalized) || reading == normalized {
                continue;
            }
            let extra = reading
                .chars()
                .count()
                .saturating_sub(normalized.chars().count()) as i32;
            let mut score = 120_i32.saturating_sub(extra.min(80));
            if domain == Some(self.app_domain) {
                score += 40;
            }
            if domain.is_none() {
                score += 4;
            }
            predictions.push(PredictionCandidate {
                reading: reading.to_owned(),
                surface: surface.to_owned(),
                score,
                source: "builtin",
            });
        }
        predictions.sort_by(|left, right| {
            right
                .score
                .cmp(&left.score)
                .then_with(|| left.reading.len().cmp(&right.reading.len()))
                .then_with(|| left.surface.cmp(&right.surface))
        });
        let mut deduped: Vec<PredictionCandidate> = Vec::new();
        for prediction in predictions {
            match deduped
                .iter_mut()
                .find(|existing| existing.surface == prediction.surface)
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
                .then_with(|| left.reading.len().cmp(&right.reading.len()))
                .then_with(|| left.surface.cmp(&right.surface))
        });
        deduped.truncate(limit);
        deduped
    }

    /// Predicts continuations of the previous commit. An empty prefix returns all matches.
    pub fn predict_next_words(&self, prefix: &str, limit: usize) -> Vec<PredictionCandidate> {
        if self.is_sensitive || !self.history_enabled {
            return Vec::new();
        }
        self.previous_surface
            .as_deref()
            .map_or_else(Vec::new, |previous| {
                self.history
                    .predict_next_words(previous, prefix, self.app_domain, limit)
                    .unwrap_or_default()
            })
    }

    /// Records a committed conversion and extends the rolling buffer.
    ///
    /// A sensitive focus is a strict no-op: nothing reaches SQLite and nothing
    /// reaches the session buffer.
    pub fn record_commit(
        &mut self,
        reading: &str,
        surface: &str,
        was_corrected: bool,
    ) -> Result<(), ContextError> {
        if self.is_sensitive {
            return Ok(());
        }
        let context_before = self.combined_context();
        // Learning a switch-controlled rewrite would keep offering it after the
        // option is disabled and could outrank the ordinary word on the next use.
        let optional_rewrite = self.special_dict_options != SpecialDictOptions::default()
            && self
                .special_dict_options
                .lookup_candidates(reading)
                .iter()
                .any(|entry| entry.surface == surface);
        if optional_rewrite
            || surface == LOUISE_COPYPASTA
            || is_generated_conversion(reading, surface)
        {
            self.previous_surface = None;
        } else {
            if self.history_enabled && self.enable_auto_learning {
                self.history.record_commit_after(
                    self.previous_surface.as_deref(),
                    reading,
                    surface,
                    self.app_domain,
                    &context_before,
                    was_corrected,
                )?;
                let surface = surface.trim();
                if !surface.is_empty() && !reading.trim().is_empty() {
                    self.previous_surface = (!surface.ends_with(['。', '！', '？', '.', '!', '?'])
                        && surface.chars().count() <= self.max_context_chars)
                        .then(|| surface.to_owned());
                }
            }
            if !self.program.is_empty() {
                self.append_context(surface);
            }
        }
        Ok(())
    }

    /// Enables or disables personal history lookup and persistence.
    pub fn set_history_enabled(&mut self, enabled: bool) {
        self.history_enabled = enabled;
        if !enabled {
            self.previous_surface = None;
        }
    }

    /// Toggles learning from new commits. Existing history obeys `set_history_enabled`.
    pub fn set_auto_learning_enabled(&mut self, enabled: bool) {
        self.enable_auto_learning = enabled;
        if !enabled {
            self.previous_surface = None;
        }
    }

    /// Installs a user dictionary, which the manager will check for external edits.
    pub fn set_user_dict(&mut self, dict: UserDict) {
        self.user_dict = dict;
    }

    /// Loads a user dictionary without replacing the current dictionary on error.
    pub fn load_user_dict(&mut self, path: &Path) -> Result<(), UserDictError> {
        self.set_user_dict(UserDict::load(path)?);
        Ok(())
    }

    pub fn user_dict(&self) -> &UserDict {
        &self.user_dict
    }

    pub fn user_dict_mut(&mut self) -> &mut UserDict {
        &mut self.user_dict
    }

    pub fn set_special_dict_options(&mut self, options: SpecialDictOptions) {
        self.special_dict_options = options;
    }

    pub fn set_convenience_conversions_enabled(&mut self, enabled: bool) {
        self.enable_convenience_conversions = enabled;
    }

    /// Enables the readings also supplied by frontends with their own date lexicon.
    pub fn set_datetime_candidates_enabled(&mut self, enabled: bool) {
        self.enable_legacy_datetime_readings = enabled;
    }

    /// Configures the built-in model aliases, optional cache and periodic catalog refresh.
    pub fn configure_model_aliases(
        &mut self,
        enabled: bool,
        path: Option<PathBuf>,
        auto_refresh: bool,
    ) {
        self.enable_ai_model_aliases = enabled;
        self.model_aliases = if enabled {
            path.map_or_else(ModelAliasRegistry::default, |path| {
                ModelAliasRegistry::with_cache(path, auto_refresh)
            })
        } else {
            ModelAliasRegistry::default()
        };
    }

    /// Whether personal history lookup and persistence are enabled.
    pub fn history_enabled(&self) -> bool {
        self.history_enabled
    }

    /// History database.
    pub fn history(&self) -> &HistoryDb {
        &self.history
    }

    /// Mutable history database, e.g. for maintenance.
    pub fn history_mut(&mut self) -> &mut HistoryDb {
        &mut self.history
    }

    /// Clipboard context.
    pub fn clipboard(&self) -> &ClipboardContext {
        &self.clipboard
    }

    /// Mutable clipboard context.
    pub fn clipboard_mut(&mut self) -> &mut ClipboardContext {
        &mut self.clipboard
    }

    /// Opts clipboard biasing in or out. Disabling wipes buffered items.
    pub fn set_clipboard_enabled(&mut self, enabled: bool) {
        self.clipboard.set_enabled(enabled);
    }

    /// Reads the clipboard through `provider` when the context is enabled.
    pub fn ingest_clipboard(
        &mut self,
        provider: &dyn ClipboardProvider,
        source_program: &str,
    ) -> bool {
        if self.is_sensitive {
            return false;
        }
        self.clipboard
            .ingest_from_provider(provider, source_program, Instant::now())
    }

    /// Active application domain.
    pub fn app_domain(&self) -> AppDomain {
        self.app_domain
    }

    /// Whether the focused field is treated as sensitive.
    pub fn is_sensitive(&self) -> bool {
        self.is_sensitive
    }

    /// Current rolling session context.
    pub fn left_context(&self) -> &str {
        &self.left_context
    }

    /// Window title captured by the last [`ContextManager::set_focus`].
    pub fn window_title(&self) -> Option<&str> {
        self.window_title.as_deref()
    }

    /// Program captured by the last [`ContextManager::set_focus`].
    pub fn program(&self) -> &str {
        &self.program
    }

    /// Size of the rolling window in characters.
    pub fn max_context_chars(&self) -> usize {
        self.max_context_chars
    }

    /// Resizes the rolling window; existing content is truncated immediately.
    pub fn set_max_context_chars(&mut self, max_context_chars: usize) {
        self.max_context_chars = max_context_chars.max(1);
        self.truncate_left_context();
    }

    /// Clears the rolling buffer without touching the database.
    pub fn clear_context(&mut self) {
        self.left_context.clear();
        self.previous_surface = None;
    }

    fn append_context(&mut self, text: &str) {
        self.left_context.push_str(text);
        self.truncate_left_context();
    }

    fn truncate_left_context(&mut self) {
        self.left_context = truncate_tail(&self.left_context, self.max_context_chars);
    }

    fn combined_context(&self) -> String {
        // The surrounding text reported by the focused application is the
        // ground truth at the caret; prepending the rolling buffer only
        // duplicated recent commits and glued stale earlier messages.
        let source = if !self.surrounding.is_empty() {
            self.surrounding.as_str()
        } else {
            self.left_context.as_str()
        };
        truncate_tail(active_line_tail(source), self.max_context_chars)
    }
}

/// Keeps only the active line/paragraph tail of `text`.
///
/// Multi-line surrounding text (a chat log, a document) must not feed whole
/// earlier lines into the prompt: only the line being edited matters. When
/// the text ends with a newline the user started a brand new line, so there
/// is no usable context at all.
fn active_line_tail(text: &str) -> &str {
    if !text.contains('\n') {
        return text;
    }
    text.rsplit('\n').next().unwrap_or("")
}

/// Keeps the last `max_chars` characters of `text` on a char boundary.
pub fn truncate_tail(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_owned();
    }
    text.chars().skip(count - max_chars).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manager_learns_next_words_without_crossing_focus_or_learning_boundaries() {
        let mut manager = ContextManager::in_memory().unwrap();
        manager.set_focus("discord", Some("#general"), None, false);
        manager.record_commit("ふじ", "富士", false).unwrap();
        manager.set_focus("discord", Some("#general"), Some(""), false);
        manager
            .record_commit("ちょうじょう", "頂上", false)
            .unwrap();
        manager.record_commit("ふじ", "富士", false).unwrap();
        assert_eq!(manager.predict_next_words("", 3)[0].surface, "頂上");
        assert_eq!(manager.predict_prefix("ちょう", 3)[0].source, "bigram");
        manager.set_focus("discord", Some("#other"), None, false);
        assert!(manager.predict_next_words("", 3).is_empty());

        manager.set_auto_learning_enabled(false);
        manager.record_commit("ふじ", "富士", false).unwrap();
        manager.record_commit("けしき", "景色", true).unwrap();
        assert!(
            manager
                .history()
                .list_entries("景色", 10)
                .unwrap()
                .is_empty()
        );
        manager.set_auto_learning_enabled(true);
        manager.record_commit("ふじ", "富士", false).unwrap();
        assert_eq!(manager.predict_next_words("", 3)[0].surface, "頂上");

        manager.refresh_privacy(true);
        assert!(manager.predict_next_words("", 3).is_empty());
        manager.record_commit("ひみつ", "秘密", true).unwrap();
        assert!(
            manager
                .history()
                .list_entries("秘密", 10)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn snapshot_combines_dictionaries_and_convenience_with_feature_toggles() {
        let mut manager = ContextManager::in_memory().unwrap();
        for reading in ["あやねる", "SOL"] {
            assert!(
                manager
                    .build_snapshot(reading)
                    .unwrap()
                    .dynamic_entries
                    .is_empty()
            );
        }
        manager.set_special_dict_options(SpecialDictOptions {
            seiyuu_aliases: true,
            ..Default::default()
        });
        manager.configure_model_aliases(true, None, false);
        assert_eq!(
            manager
                .user_dict_mut()
                .import_mozc_tsv("あおい\t碧衣\t人名"),
            1
        );
        assert!(
            manager
                .build_snapshot("あおいさん")
                .unwrap()
                .dynamic_entries
                .iter()
                .any(|entry| entry.surface == "碧衣" && entry.cost == -4000)
        );
        assert!(
            manager
                .build_snapshot("あやねる")
                .unwrap()
                .dynamic_entries
                .iter()
                .any(|entry| entry.surface == "佐倉綾音")
        );
        assert!(
            manager
                .build_snapshot("SOL")
                .unwrap()
                .dynamic_entries
                .iter()
                .any(|entry| entry.surface == "ChatGPT 6.2 Sol")
        );
        assert!(
            manager
                .build_snapshot("きょう")
                .unwrap()
                .dynamic_entries
                .iter()
                .all(|entry| !entry.surface.contains('/'))
        );
        manager.set_datetime_candidates_enabled(true);
        assert!(
            manager
                .build_snapshot("きょう")
                .unwrap()
                .dynamic_entries
                .iter()
                .any(|entry| entry.surface.contains('/'))
        );
        assert!(
            manager
                .build_snapshot("=12*34")
                .unwrap()
                .dynamic_entries
                .iter()
                .any(|entry| entry.surface == "408")
        );
        manager
            .record_commit("なう", "なう(2026/12/11 20:58:36)", true)
            .unwrap();
        assert!(
            manager
                .history()
                .list_entries("なう", 10)
                .unwrap()
                .is_empty()
        );
        manager.set_convenience_conversions_enabled(false);
        manager.configure_model_aliases(false, None, false);
        assert!(
            manager
                .build_snapshot("なう")
                .unwrap()
                .dynamic_entries
                .is_empty()
        );
        assert!(
            manager
                .build_snapshot("SOL")
                .unwrap()
                .dynamic_entries
                .is_empty()
        );
        manager.set_focus("", None, None, true);
        assert!(
            manager
                .build_snapshot("あおい")
                .unwrap()
                .dynamic_entries
                .is_empty()
        );
    }

    #[test]
    fn truncation_keeps_the_tail_on_char_boundaries() {
        assert_eq!(truncate_tail("あいうえお", 3), "うえお");
        assert_eq!(truncate_tail("abc", 10), "abc");
        assert_eq!(truncate_tail("", 1), "");
        assert_eq!(truncate_tail("あいう", 0), "");
    }

    #[test]
    fn combined_context_uses_only_the_active_line_of_surrounding() {
        let mut manager = ContextManager::in_memory().expect("memory manager");
        manager.set_focus(
            "kitty",
            Some("zsh"),
            Some("ぜんぜんべつのばなし\nRustで"),
            false,
        );
        assert_eq!(manager.combined_context(), "Rustで");

        manager.set_focus("kitty", Some("zsh"), Some("べつのばなし\n"), false);
        assert_eq!(manager.combined_context(), "", "fresh line has no context");

        manager.set_focus("kitty", Some("zsh"), Some("いまのぎょう"), false);
        assert_eq!(manager.combined_context(), "いまのぎょう");
    }

    #[test]
    fn combined_context_falls_back_to_the_rolling_buffer_tail() {
        let mut manager = ContextManager::in_memory().expect("memory manager");
        manager.set_focus("kitty", Some("zsh"), Some(""), false);
        manager
            .record_commit("カナエ", "佳苗", false)
            .expect("record");
        assert_eq!(manager.combined_context(), "佳苗");
    }

    #[test]
    fn switching_applications_clears_the_rolling_buffer() {
        let mut manager = ContextManager::in_memory().expect("memory manager");
        manager.set_focus("discord", Some("#general"), Some(""), false);
        manager
            .record_commit("カナエ", "佳苗", false)
            .expect("record");
        assert_eq!(manager.left_context(), "佳苗");

        manager.set_focus("kitty", Some("zsh"), Some(""), false);
        assert_eq!(manager.left_context(), "");

        // Same app refocus keeps the buffer.
        manager
            .record_commit("カナエ", "佳苗", false)
            .expect("record");
        manager.set_focus("kitty", Some("zsh"), Some(""), false);
        assert_eq!(manager.left_context(), "佳苗");
    }

    #[test]
    fn first_program_focus_clears_prefocus_rolling_buffer() {
        let mut manager = ContextManager::in_memory().expect("memory manager");
        manager.left_context = "佳苗".to_owned();
        manager.set_focus("firefox", Some("example"), Some(""), false);
        assert_eq!(manager.left_context(), "");
    }

    #[test]
    fn rag_prefix_is_empty_without_hints() {
        let snapshot = ContextSnapshot::default();
        assert_eq!(snapshot.format_rag_prefix(), "");
    }

    #[test]
    fn rag_prefix_never_leaks_for_sensitive_focus() {
        let snapshot = ContextSnapshot {
            is_sensitive: true,
            rag_hints: vec![RagHint {
                reading: "かなえ".to_owned(),
                surface: "佳苗".to_owned(),
                score: 10,
                source: "history".to_owned(),
            }],
            clipboard_terms: vec!["SecretTerm".to_owned()],
            ..ContextSnapshot::default()
        };
        assert_eq!(snapshot.format_rag_prefix(), "");
    }

    #[test]
    fn rag_prefix_renders_domain_and_terms() {
        let snapshot = ContextSnapshot {
            app_domain: AppDomain::Code,
            rag_hints: vec![RagHint {
                reading: "かなえ".to_owned(),
                surface: "佳苗".to_owned(),
                score: 10,
                source: "history".to_owned(),
            }],
            clipboard_terms: vec!["ContextManager".to_owned()],
            ..ContextSnapshot::default()
        };
        assert_eq!(
            snapshot.format_rag_prefix(),
            "<ctx_rag domain=\"code\">かなえ→佳苗</ctx_rag><ctx_clip>ContextManager</ctx_clip>"
        );
    }
    #[test]
    fn predict_prefix_combines_history_and_builtin_phrases() {
        let mut manager = ContextManager::in_memory().expect("memory manager");
        manager.set_focus("thunderbird", Some("mail"), Some(""), false);
        manager
            .record_commit(
                "よろしくおねがいいたします",
                "よろしくお願いいたします",
                false,
            )
            .expect("record learned");

        let predictions = manager.predict_prefix("よろし", 8);
        assert!(!predictions.is_empty());
        assert_eq!(predictions[0].surface, "よろしくお願いいたします");
        assert_eq!(predictions[0].source, "history");
        assert!(
            predictions
                .iter()
                .any(|prediction| prediction.surface == "よろしくお願いします")
        );
        assert!(
            predictions
                .iter()
                .all(|prediction| prediction.reading != "よろし")
        );
    }

    #[test]
    fn history_toggle_disables_learning_and_prediction_but_keeps_builtin_phrases() {
        let mut manager = ContextManager::in_memory().expect("memory manager");
        manager.set_focus("thunderbird", Some("mail"), Some(""), false);
        manager.set_history_enabled(false);
        manager
            .record_commit("がくしゅうご", "学習語", false)
            .expect("record while disabled");
        assert!(
            manager
                .predict_prefix("がくし", 8)
                .iter()
                .all(|prediction| prediction.surface != "学習語")
        );

        manager.set_history_enabled(true);
        manager
            .record_commit("がくしゅうご", "学習語", false)
            .expect("record while enabled");
        assert!(
            manager
                .predict_prefix("がくし", 8)
                .iter()
                .any(|prediction| prediction.surface == "学習語")
        );
    }

    #[test]
    fn predict_prefix_is_suppressed_for_sensitive_focus() {
        let mut manager = ContextManager::in_memory().expect("memory manager");
        manager.set_focus("firefox", Some("login"), Some(""), true);
        assert!(manager.predict_prefix("よろし", 8).is_empty());
    }

    #[test]
    fn generated_guid_and_dice_do_not_pollute_context_while_normal_dates_learn() {
        let mut manager = ContextManager::in_memory().expect("memory manager");
        manager.set_focus("editor", Some("doc"), Some(""), false);
        let guid = "550e8400-e29b-41d4-a716-446655440000";
        manager.record_commit("guid", guid, false).unwrap();
        manager.record_commit("2d6", "3+4=7", false).unwrap();
        manager.record_commit("わたし", "私", false).unwrap();
        assert!(!manager.combined_context().contains("550e8400"));
        assert!(!manager.combined_context().contains("3+4=7"));

        manager.record_commit("3にちご", "3日後", false).unwrap();
        manager.record_commit("2026ねん", "2026年", false).unwrap();
        assert!(
            manager
                .predict_prefix("3にち", 8)
                .iter()
                .any(|p| p.surface == "3日後")
        );
        assert!(
            manager
                .predict_prefix("2026", 8)
                .iter()
                .any(|p| p.surface == "2026年")
        );
    }
}
