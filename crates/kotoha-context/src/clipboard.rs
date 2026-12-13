//! Opt-in clipboard vocabulary biaser with an ironclad privacy guard.
//!
//! Clipboard content is the most dangerous context source an IME can read, so
//! this module is built around three invariants:
//!
//! - **Off by default.** Nothing is read until [`ClipboardContext::set_enabled`]
//!   is called explicitly.
//! - **RAM only.** Items live in a `VecDeque` with a TTL; there is no path, no
//!   file handle and no serialization. Disabling the context drops every item.
//! - **Filtered.** [`PrivacyGuard`] rejects password-manager programs, password
//!   fields, API keys, JWTs, PEM blocks, card numbers and long high-entropy
//!   tokens before anything reaches the buffer.

use std::collections::HashMap;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

use crate::proc::run_capture;

/// Decides whether a clipboard payload may be used at all.
pub struct PrivacyGuard;

const PASSWORD_MANAGERS: &[&str] = &[
    "1password",
    "bitwarden",
    "keepass",
    "keepassxc",
    "pass",
    "gopass",
    "enpass",
    "dashlane",
    "lastpass",
    "gnome-keyring",
    "keeper",
    "protonpass",
];

/// Vendor prefixes of long-lived API credentials, compared case-insensitively.
const SECRET_PREFIXES: &[&str] = &[
    "sk-",
    "ghp_",
    "gho_",
    "github_pat_",
    "xoxb-",
    "xoxp-",
    "akia",
    "aiza",
];

/// Characters that end a token in prose.
const TOKEN_DELIMITERS: &[char] = &[
    '"', '\'', '`', ',', ';', ':', '(', ')', '[', ']', '{', '}', '<', '>', '。', '、', '「', '」',
    '»', '«', '…',
];

impl PrivacyGuard {
    /// Returns `true` when the payload must never be stored.
    ///
    /// `is_password_field` is a hard block: a focused password entry disables
    /// clipboard biasing regardless of the text.
    pub fn is_sensitive(program: &str, is_password_field: bool, text: &str) -> bool {
        is_password_field || Self::is_password_manager(program) || Self::text_is_sensitive(text)
    }

    /// Returns `true` for password manager programs.
    pub fn is_password_manager(program: &str) -> bool {
        let base = program
            .rsplit('/')
            .next()
            .unwrap_or(program)
            .to_ascii_lowercase();
        let base = base.strip_suffix(".exe").unwrap_or(&base);
        !base.is_empty()
            && PASSWORD_MANAGERS
                .iter()
                .any(|name| matches_program(base, name))
    }

    /// Returns `true` when `text` looks like a secret.
    pub fn text_is_sensitive(text: &str) -> bool {
        if text.trim().is_empty() {
            return false;
        }
        if text.contains("-----BEGIN") {
            return true;
        }
        if has_jwt(text) || has_card_number_outside_urls(text) {
            return true;
        }
        text.split_whitespace().any(token_is_secret) || text.split(['=', '&']).any(token_is_secret)
    }
}

fn matches_program(base: &str, name: &str) -> bool {
    if base == name {
        return true;
    }
    if base
        .split(['.', '-', '_', ' ', '/'])
        .any(|segment| segment == name)
    {
        return true;
    }
    match base.strip_prefix(name) {
        Some(rest) => name.len() >= 4 && rest.starts_with(' '),
        None => false,
    }
}

/// `eyJ...` plus at least two dots is a JWT, which is always a credential.
fn has_jwt(text: &str) -> bool {
    let mut search = text;
    while let Some(index) = search.find("eyJ") {
        let rest = &search[index..];
        if rest.matches('.').count() >= 2 {
            return true;
        }
        search = &rest[3..];
    }
    false
}

/// Detects 13-19 digit runs, tolerating single spaces, dots or hyphens.
fn has_card_number(text: &str) -> bool {
    let mut digits = 0usize;
    let mut pending_separator = false;
    let mut active = false;
    for ch in text.chars() {
        if ch.is_ascii_digit() {
            digits = (digits + 1).min(20);
            pending_separator = false;
            active = true;
        } else if active && !pending_separator && matches!(ch, ' ' | '-' | '.') {
            pending_separator = true;
        } else {
            if active && (13..=19).contains(&digits) {
                return true;
            }
            digits = 0;
            pending_separator = false;
            active = false;
        }
    }
    active && (13..=19).contains(&digits)
}

/// True when `raw` is a normal HTTP(S) URL token rather than a bare secret.
fn is_url_token(raw: &str) -> bool {
    let token = raw.trim_matches(TOKEN_DELIMITERS).trim();
    token
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("http://"))
        || token
            .get(..8)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https://"))
}

fn starts_with_secret_prefix(token: &str) -> bool {
    let lowered = token
        .trim_matches(TOKEN_DELIMITERS)
        .trim()
        .to_ascii_lowercase();
    SECRET_PREFIXES
        .iter()
        .any(|prefix| lowered.starts_with(prefix))
}

/// Masks URL tokens before scanning digit runs. URL path IDs (for example
/// snowflake IDs) are not credit cards, while digit groups outside URLs keep
/// their original whitespace separators.
fn has_card_number_outside_urls(text: &str) -> bool {
    let mut scrubbed = String::with_capacity(text.len());
    let mut token_start = None;
    for (index, ch) in text.char_indices() {
        if ch.is_whitespace() {
            if let Some(start) = token_start.take() {
                push_token_unless_url(&text[start..index], &mut scrubbed);
            }
            scrubbed.push(ch);
        } else if token_start.is_none() {
            token_start = Some(index);
        }
    }
    if let Some(start) = token_start {
        push_token_unless_url(&text[start..], &mut scrubbed);
    }
    has_card_number(&scrubbed)
}

fn push_token_unless_url(token: &str, out: &mut String) {
    if is_url_token(token) {
        out.push('/');
    } else {
        out.push_str(token);
    }
}

fn token_is_secret(raw: &str) -> bool {
    let token = raw.trim_matches(TOKEN_DELIMITERS);
    if token.is_empty() {
        return false;
    }
    if starts_with_secret_prefix(token) {
        return true;
    }
    if is_url_token(token) {
        return token.split(['=', '&', '/']).any(starts_with_secret_prefix);
    }
    is_high_entropy_token(token)
}

fn is_high_entropy_token(token: &str) -> bool {
    if !token.is_ascii() {
        return false;
    }
    let chars: Vec<char> = token.chars().collect();
    if chars.len() < 24 || chars.len() > 256 {
        return false;
    }
    let has_digit = chars.iter().any(char::is_ascii_digit);
    let has_upper = chars.iter().any(char::is_ascii_uppercase);
    let has_lower = chars.iter().any(char::is_ascii_lowercase);
    if !(has_digit || (has_upper && has_lower)) {
        return false;
    }
    // Natural words repeat letters and land near 3.5 bits; random tokens do not.
    shannon_entropy(&chars) >= 3.5
}

fn shannon_entropy(chars: &[char]) -> f64 {
    let mut counts: HashMap<char, usize> = HashMap::new();
    for ch in chars {
        *counts.entry(*ch).or_insert(0) += 1;
    }
    let len = chars.len() as f64;
    counts
        .values()
        .map(|&count| {
            let probability = count as f64 / len;
            -probability * probability.log2()
        })
        .sum()
}

/// One aggregated clipboard payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipboardItem {
    /// Trimmed clipboard text, truncated to [`ClipboardContext::MAX_TEXT_CHARS`].
    pub text: String,
    /// Program that owned the clipboard when it was read.
    pub source_program: String,
    /// Vocabulary candidates extracted from `text`.
    pub terms: Vec<String>,
    /// Instant the payload was ingested, in the caller's clock.
    pub ingested_at: Instant,
}

/// Optional clipboard reader, injectable so the engine stays testable and
/// so the compositor call lives behind one trait.
pub trait ClipboardProvider {
    /// Returns the current clipboard text, or `None` when unavailable.
    fn read_text(&self) -> Option<String>;
}

/// `wl-paste` backed provider for Wayland sessions.
#[derive(Debug, Default, Clone, Copy)]
pub struct WlPasteProvider;

impl ClipboardProvider for WlPasteProvider {
    fn read_text(&self) -> Option<String> {
        run_capture("wl-paste", &["--no-newline"], Duration::from_millis(250))
            .filter(|text| !text.trim().is_empty())
    }
}

/// Best-effort clipboard reader for the host desktop platform.
///
/// Windows uses the Win32 clipboard API directly; macOS uses `pbpaste`; Unix
/// desktops try Wayland and X11 command-line providers in order. Every backend
/// is optional and failure degrades to `None`.
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemClipboardProvider;

impl ClipboardProvider for SystemClipboardProvider {
    fn read_text(&self) -> Option<String> {
        platform_clipboard_text().filter(|text| !text.trim().is_empty())
    }
}

#[cfg(target_os = "windows")]
fn platform_clipboard_text() -> Option<String> {
    windows_clipboard::read_text()
}

#[cfg(target_os = "macos")]
fn platform_clipboard_text() -> Option<String> {
    run_capture("pbpaste", &[], Duration::from_millis(250))
}

#[cfg(all(unix, not(target_os = "macos")))]
fn platform_clipboard_text() -> Option<String> {
    if std::env::var_os("WAYLAND_DISPLAY").is_some()
        && let Some(text) = run_capture("wl-paste", &["--no-newline"], Duration::from_millis(250))
    {
        return Some(text);
    }
    run_capture(
        "xclip",
        &["-o", "-selection", "clipboard"],
        Duration::from_millis(250),
    )
    .or_else(|| run_capture("xsel", &["-ob"], Duration::from_millis(250)))
}

#[cfg(not(any(windows, target_os = "macos", all(unix, not(target_os = "macos")))))]
fn platform_clipboard_text() -> Option<String> {
    None
}

#[cfg(target_os = "windows")]
#[allow(unsafe_code)]
mod windows_clipboard {
    use std::ffi::c_void;

    type Bool = i32;
    type Uint = u32;
    type Handle = *mut c_void;
    const CF_UNICODETEXT: Uint = 13;

    #[link(name = "user32")]
    unsafe extern "system" {
        fn OpenClipboard(hwnd_new_owner: Handle) -> Bool;
        fn CloseClipboard() -> Bool;
        fn GetClipboardData(format: Uint) -> Handle;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalLock(mem: Handle) -> *mut c_void;
        fn GlobalUnlock(mem: Handle) -> Bool;
        fn GlobalSize(mem: Handle) -> usize;
    }

    pub(super) fn read_text() -> Option<String> {
        // SAFETY: all handles are checked before use, the clipboard is opened
        // and closed on every path, and the UTF-16 slice is read only while the
        // global object is locked.
        unsafe {
            if OpenClipboard(std::ptr::null_mut()) == 0 {
                return None;
            }
            let result = (|| {
                let handle = GetClipboardData(CF_UNICODETEXT);
                if handle.is_null() {
                    return None;
                }
                let data = GlobalLock(handle).cast::<u16>();
                if data.is_null() {
                    return None;
                }
                let max_len = GlobalSize(handle) / std::mem::size_of::<u16>();
                let mut len = 0usize;
                while len < max_len && *data.add(len) != 0 {
                    len += 1;
                }
                let text = String::from_utf16_lossy(std::slice::from_raw_parts(data, len));
                let _ = GlobalUnlock(handle);
                Some(text)
            })();
            let _ = CloseClipboard();
            result
        }
    }
}

/// RAM-only ring buffer of filtered clipboard terms.
#[derive(Debug)]
pub struct ClipboardContext {
    enabled: bool,
    ttl: Duration,
    max_items: usize,
    items: VecDeque<ClipboardItem>,
}

impl Default for ClipboardContext {
    fn default() -> Self {
        Self {
            enabled: false,
            ttl: Duration::from_secs(300),
            max_items: 16,
            items: VecDeque::new(),
        }
    }
}

impl ClipboardContext {
    /// Longest retained snippet, in characters.
    pub const MAX_TEXT_CHARS: usize = 512;
    /// Term count cap per payload.
    const MAX_TERMS_PER_ITEM: usize = 16;

    /// Creates a disabled context: opt-in is explicitly the default.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether clipboard biasing is currently active.
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Enables or disables biasing. Disabling wipes the buffer.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.items.clear();
        }
    }

    /// Overrides the TTL (default 300 s).
    pub fn with_ttl(mut self, ttl: Duration) -> Self {
        self.ttl = ttl;
        self
    }

    /// Overrides the ring buffer capacity (default 16 items).
    pub fn with_max_items(mut self, max_items: usize) -> Self {
        self.max_items = max_items.max(1);
        self
    }

    /// TTL applied to every item.
    pub fn ttl(&self) -> Duration {
        self.ttl
    }

    /// Number of retained items, expired or not.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Whether the buffer holds no items.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Retained items, oldest first.
    pub fn items(&self) -> impl Iterator<Item = &ClipboardItem> {
        self.items.iter()
    }

    /// Ingests `text`, rejecting secrets and payloads without vocabulary.
    ///
    /// Returns whether an item was stored.
    pub fn ingest(&mut self, text: &str, source_program: &str, now: Instant) -> bool {
        if !self.enabled {
            return false;
        }
        if PrivacyGuard::is_sensitive(source_program, false, text) {
            return false;
        }
        let terms = candidate_terms(text);
        if terms.is_empty() {
            return false;
        }
        let text: String = text.trim().chars().take(Self::MAX_TEXT_CHARS).collect();
        self.items.push_back(ClipboardItem {
            text,
            source_program: source_program.to_owned(),
            terms,
            ingested_at: now,
        });
        while self.items.len() > self.max_items {
            self.items.pop_front();
        }
        true
    }

    /// Reads once from `provider` and ingests the result.
    pub fn ingest_from_provider(
        &mut self,
        provider: &dyn ClipboardProvider,
        source_program: &str,
        now: Instant,
    ) -> bool {
        if !self.enabled {
            return false;
        }
        provider
            .read_text()
            .is_some_and(|text| self.ingest(&text, source_program, now))
    }

    /// Drops items older than the TTL.
    pub fn purge_expired(&mut self, now: Instant) {
        let ttl = self.ttl;
        self.items
            .retain(|item| now.saturating_duration_since(item.ingested_at) < ttl);
    }

    /// Purges stale items and returns the surviving vocabulary, deduplicated.
    pub fn extract_terms(&mut self, now: Instant) -> Vec<String> {
        self.purge_expired(now);
        let mut seen = Vec::new();
        for item in &self.items {
            for term in &item.terms {
                if !seen.contains(term) {
                    seen.push(term.clone());
                }
            }
        }
        seen
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CharClass {
    Ident,
    Japanese,
}

/// Hiragana particles separate Japanese terms the same way whitespace does.
const TERM_PARTICLES: &[char] = &[
    'は', 'が', 'を', 'に', 'で', 'と', 'も', 'の', 'へ', 'や', 'か', 'ね', 'よ',
];

fn class_of(ch: char) -> Option<CharClass> {
    if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-') {
        Some(CharClass::Ident)
    } else if matches!(ch, '\u{3041}'..='\u{30ff}' | '\u{3400}'..='\u{9fff}')
        && !TERM_PARTICLES.contains(&ch)
    {
        Some(CharClass::Japanese)
    } else {
        None
    }
}

const TERM_STOPWORDS: &[&str] = &[
    "です", "ます", "これ", "それ", "あれ", "して", "から", "まで",
];

/// Extracts identifiers, proper nouns and short Japanese snippets.
fn candidate_terms(text: &str) -> Vec<String> {
    let mut terms: Vec<String> = Vec::new();
    let mut run = String::new();
    let mut current: Option<CharClass> = None;
    for ch in text.chars() {
        let class = class_of(ch);
        if class.is_some() && class == current {
            run.push(ch);
            continue;
        }
        push_term(&mut run, current, &mut terms);
        current = class;
        if class.is_some() {
            run.push(ch);
        }
    }
    push_term(&mut run, current, &mut terms);
    terms
}

fn push_term(run: &mut String, class: Option<CharClass>, out: &mut Vec<String>) {
    if run.is_empty() {
        return;
    }
    let term = std::mem::take(run);
    let Some(class) = class else {
        return;
    };
    let length = term.chars().count();
    let useful = match class {
        CharClass::Ident => {
            (2..=40).contains(&length)
                && term.chars().any(|ch| ch.is_ascii_alphabetic())
                && !term.chars().all(|ch| ch.is_ascii_digit())
        }
        CharClass::Japanese => {
            (2..=24).contains(&length) && !TERM_STOPWORDS.contains(&term.as_str())
        }
    };
    if useful && !out.contains(&term) && out.len() < ClipboardContext::MAX_TERMS_PER_ITEM {
        out.push(term);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    struct FixedProvider(&'static str);
    impl ClipboardProvider for FixedProvider {
        fn read_text(&self) -> Option<String> {
            Some(self.0.to_owned())
        }
    }

    struct CountingProvider<'a>(&'a Cell<usize>);
    impl ClipboardProvider for CountingProvider<'_> {
        fn read_text(&self) -> Option<String> {
            self.0.set(self.0.get() + 1);
            Some("ミーティングの議事録".to_owned())
        }
    }

    #[test]
    fn rejects_password_managers() {
        for program in [
            "1password",
            "1Password",
            "bitwarden",
            "keepass",
            "keepassxc",
            "pass",
            "gopass",
            "enpass",
            "dashlane",
            "lastpass",
            "gnome-keyring",
            "org.keepassxc.KeePassXC",
            "/usr/bin/pass",
        ] {
            assert!(
                PrivacyGuard::is_password_manager(program),
                "{program} must be blocked"
            );
            assert!(PrivacyGuard::is_sensitive(program, false, "anything"));
        }
        for program in ["kitty", "code", "firefox", "compass", "passport"] {
            assert!(
                !PrivacyGuard::is_password_manager(program),
                "{program} must not be blocked"
            );
        }
    }

    #[test]
    fn password_field_is_a_hard_block() {
        assert!(PrivacyGuard::is_sensitive("kitty", true, "hello"));
        assert!(PrivacyGuard::is_sensitive("", true, ""));
        assert!(!PrivacyGuard::is_sensitive(
            "kitty",
            false,
            "こんにちは、今日はよろしく"
        ));
    }

    #[test]
    fn rejects_api_keys() {
        for text in [
            "sk-proj-abcdefghijklmnopqrstuvwxyz",
            "export GITHUB_TOKEN=ghp_0123456789abcdefghij",
            "gho_0123456789abcdefghij",
            "github_pat_11ABCDEFG0123456789",
            "AKIAIOSFODNN7EXAMPLE",
            "AIzaSyD-0123456789abcdefghijklmnopqrstu",
            "xoxb-1234-5678-abcdefghijkl",
            "xoxp-1234-5678-abcdefghijkl",
        ] {
            assert!(
                PrivacyGuard::text_is_sensitive(text),
                "{text} must be blocked"
            );
        }
        assert!(!PrivacyGuard::text_is_sensitive("task-management is fine"));
        assert!(!PrivacyGuard::text_is_sensitive("リスク管理の話"));
    }

    #[test]
    fn rejects_jwts_pem_and_cards() {
        assert!(PrivacyGuard::text_is_sensitive(
            "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.c2lnbmF0dXJl"
        ));
        assert!(PrivacyGuard::text_is_sensitive(
            "-----BEGIN PRIVATE KEY-----"
        ));
        assert!(PrivacyGuard::text_is_sensitive("4111111111111111"));
        assert!(PrivacyGuard::text_is_sensitive("4111 1111 1111 1111"));
        assert!(PrivacyGuard::text_is_sensitive("4111-1111-1111-1111"));
        assert!(!PrivacyGuard::text_is_sensitive("2024年1月1日の資料"));
        assert!(!PrivacyGuard::text_is_sensitive("1234"));
    }

    #[test]
    fn rejects_high_entropy_tokens() {
        for text in [
            "dGhpcy1pcy1hLXNlY3JldC1wYXNzd29yZA==",
            "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
            "Zx9Qm3Lp7Rt2Vw5Yb8Nc4Kd6Jh1Gf0",
        ] {
            assert!(
                PrivacyGuard::text_is_sensitive(text),
                "{text} must be blocked"
            );
        }
        assert!(!PrivacyGuard::text_is_sensitive(
            "supercalifragilisticexpialidocious"
        ));
        assert!(!PrivacyGuard::text_is_sensitive(
            "会議は15時からです。資料は共有フォルダに置きました"
        ));
    }

    #[test]
    fn normal_urls_are_not_secrets_or_card_numbers() {
        for text in [
            "https://github.com/example/kotoha-test/commit/a1cb63af3e52cd0450768af8d15875efc618b0a4",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://x.com/user/status/1847293847293847293",
            "HTTP://example.com/a/b/c/2026-12-09-post?foo=bar",
        ] {
            assert!(
                !PrivacyGuard::text_is_sensitive(text),
                "{text} is a normal URL"
            );
        }
    }

    #[test]
    fn explicit_credentials_inside_urls_still_block() {
        assert!(PrivacyGuard::text_is_sensitive(
            "https://example.com/callback?token=sk-1234567890abcdef1234567890"
        ));
        assert!(PrivacyGuard::text_is_sensitive(
            "https://example.com/ghp_0123456789abcdefghij"
        ));
        assert!(PrivacyGuard::text_is_sensitive(
            "https://example.com/callback?jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.c2lnbmF0dXJl"
        ));
    }

    #[test]
    fn clipboard_is_disabled_until_enabled() {
        let mut context = ClipboardContext::new();
        let now = Instant::now();
        assert!(!context.enabled());
        assert!(!context.ingest("プロジェクト名はKotoha", "kitty", now));
        assert!(context.is_empty());

        context.set_enabled(true);
        assert!(context.ingest("プロジェクト名はKotoha", "kitty", now));
        assert_eq!(context.len(), 1);
        assert!(context.extract_terms(now).contains(&"Kotoha".to_owned()));

        // Disabling must wipe the buffer, not merely stop adding to it.
        context.set_enabled(false);
        assert!(context.is_empty());
        assert!(context.extract_terms(now).is_empty());
    }

    #[test]
    fn secrets_never_enter_the_buffer() {
        let mut context = ClipboardContext::new();
        context.set_enabled(true);
        let now = Instant::now();
        assert!(!context.ingest("sk-proj-abcdefghijklmnopqrstuvwxyz", "firefox", now));
        assert!(!context.ingest("4111 1111 1111 1111", "firefox", now));
        assert!(!context.ingest("password123", "1password", now));
        assert!(context.is_empty());
    }

    #[test]
    fn items_expire_after_ttl() {
        let mut context = ClipboardContext::new().with_ttl(Duration::from_secs(300));
        context.set_enabled(true);
        let now = Instant::now();
        assert!(context.ingest("Kotoha の設計メモ", "kitty", now));
        assert!(context.ingest("SnapDragon の話", "kitty", now));
        assert_eq!(context.len(), 2);

        let almost = now + Duration::from_secs(299);
        context.purge_expired(almost);
        assert_eq!(context.len(), 2);

        let expired = now + Duration::from_secs(301);
        context.purge_expired(expired);
        assert!(context.is_empty());
        assert!(context.extract_terms(expired).is_empty());
    }

    #[test]
    fn ring_buffer_drops_oldest_items() {
        let mut context = ClipboardContext::new().with_max_items(2);
        context.set_enabled(true);
        let now = Instant::now();
        assert!(context.ingest("FirstItem のメモ", "kitty", now));
        assert!(context.ingest("SecondItem のメモ", "kitty", now));
        assert!(context.ingest("ThirdItem のメモ", "kitty", now));
        let terms = context.extract_terms(now);
        assert!(!terms.contains(&"FirstItem".to_owned()));
        assert!(terms.contains(&"ThirdItem".to_owned()));
    }

    #[test]
    fn provider_is_not_read_while_disabled() {
        let reads = Cell::new(0);
        let provider = CountingProvider(&reads);
        let mut context = ClipboardContext::new();
        assert!(!context.ingest_from_provider(&provider, "kitty", Instant::now()));
        assert_eq!(reads.get(), 0);

        context.set_enabled(true);
        assert!(context.ingest_from_provider(&provider, "kitty", Instant::now()));
        assert_eq!(reads.get(), 1);
    }

    #[test]
    fn fixed_provider_path_round_trip() {
        let mut context = ClipboardContext::new();
        context.set_enabled(true);
        let now = Instant::now();
        let provider = FixedProvider("チケット KOTOHA-42 を確認");
        assert!(context.ingest_from_provider(&provider, "firefox", now));
        let terms = context.extract_terms(now);
        assert!(terms.contains(&"KOTOHA-42".to_owned()), "{terms:?}");
    }

    #[test]
    fn extracts_identifiers_and_proper_nouns() {
        let terms = candidate_terms("ContextManager と Hyprland の SnapshotBuilder を確認する");
        assert!(terms.contains(&"ContextManager".to_owned()));
        assert!(terms.contains(&"Hyprland".to_owned()));
        assert!(terms.contains(&"SnapshotBuilder".to_owned()));
        assert!(terms.contains(&"確認".to_owned()) || terms.contains(&"確認する".to_owned()));
    }

    #[test]
    fn clipboard_module_touches_no_filesystem() {
        // A source-level assertion: the module cannot persist because it never
        // imports filesystem APIs.
        let source = include_str!("clipboard.rs");
        let fs_module = ["std", "fs"].join("::");
        let file_create = ["File", "create"].join("::");
        let open_options = ["Open", "Options"].concat();
        assert!(!source.contains(&fs_module));
        assert!(!source.contains(&file_create));
        assert!(!source.contains(&open_options));
    }
}
