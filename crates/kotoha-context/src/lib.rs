#![deny(unsafe_code)]
//! Kotoha's multi-tier local context engine.
//!
//! The engine fuses four independent sources of context into a single snapshot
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
//! Everything is local: no network access, no telemetry, and sensitive inputs
//! short-circuit to a zero-leak snapshot.

pub mod app_domain;
pub mod clipboard;
pub mod history;
pub mod manager;
mod proc;

pub use app_domain::{
    AppDomain, AppDomainDetector, detect_hyprland_active_window, domain_dynamic_entries,
};
pub use clipboard::{
    ClipboardContext, ClipboardItem, ClipboardProvider, PrivacyGuard, SystemClipboardProvider,
    WlPasteProvider,
};
pub use history::{HistoryDb, HistoryMatch, HistoryQueryResult, MatchKind, RagHint};
pub use manager::{ContextManager, ContextSnapshot};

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
