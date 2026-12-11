#![deny(unsafe_code)]
//! Kotoha's multi-tier local context engine.
//!
//! The engine fuses several sources of context into a single snapshot
//! that the conversion pipeline can consume without knowing where a hint came
//! from:
//!
//! - [`history`]: a SQLite personal history and correction memory with an
//!   interference guard so a proper noun stored for `かなえ` never fires inside
//!   the verb `ゆめをかなえる`.
//! - [`app_domain`]: the active application domain (code, terminal, chat,
//!   browser, mail, doc) with curated domain-specific lexicon boosts.
//! - [`clipboard`]: an opt-in, RAM-only clipboard vocabulary biaser guarded by
//!   a privacy filter that never touches disk.
//! - [`manager`]: the rolling session buffer and the unified
//!   [`manager::ContextSnapshot`].
//!
//! Personal data stays local and sensitive inputs short-circuit conversion hints.
//! Only the public model catalog can be refreshed over the network.

pub mod app_domain;
mod atomic_file;
pub mod clipboard;
pub mod convenience;
pub mod history;
pub mod manager;
pub mod model_aliases;
mod proc;
pub mod special_dict;
pub mod user_dict;

pub use app_domain::{
    AppDomain, AppDomainDetector, detect_hyprland_active_window, domain_dynamic_entries,
};
pub use clipboard::{
    ClipboardContext, ClipboardItem, ClipboardProvider, PrivacyGuard, SystemClipboardProvider,
    WlPasteProvider,
};
pub use convenience::convenience_candidates;
pub use history::{
    HistoryDb, HistoryMatch, HistoryQueryResult, LearnedEntry, MatchKind, PredictionCandidate,
    RagHint,
};
pub use manager::{ContextManager, ContextSnapshot};
pub use model_aliases::{
    ModelAliasRegistry, ModelAliasSnapshot, refresh_from_openrouter,
    spawn_background_refresh_if_stale,
};
pub use special_dict::{LOUISE_COPYPASTA, SpecialDictOptions, auto_correct_otaku_prose};
pub use user_dict::{UserDict, UserDictEntry, UserDictError};

/// Errors surfaced by the context engine.
#[derive(Debug, thiserror::Error)]
pub enum ContextError {
    /// The embedded history database rejected an operation.
    #[error("history database error: {0}")]
    Sqlite(#[from] rusqlite::Error),
}

pub fn crate_name() -> &'static str {
    "kotoha-context"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crate_name_smoke_test() {
        assert_eq!(crate_name(), "kotoha-context");
    }
}
